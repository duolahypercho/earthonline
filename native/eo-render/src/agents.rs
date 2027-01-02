//! Moving things on the GPU: the simulated cars and people and the player.
//!
//! The agent library (`eo_agents::library::Library`: every traffic body's
//! LODs and every civilian tier in one vertex and one index buffer, a mesh
//! table, a model table, materials, atlases and baked joint matrices) is
//! written once. Per frame the CPU writes the instance array (64 bytes an
//! agent, built off the render thread by `eo_agents::feed`) and two small
//! uniforms; everything else is GPU-driven, like the static city:
//!
//! 1. one compute pass (`agents_cull.wgsl`): frustum cull, the distance tier
//!    per agent with the JS tier caps applied nearest first, a coarser caster
//!    tier per sun cascade, and one `DrawIndexedIndirect` per (view, mesh)
//!    whose instances are the agents in that bucket;
//! 2. the cascades the look refreshed this frame get the agents' casters with
//!    ONE `multi_draw_indexed_indirect` each, after the city's own casters
//!    (so moving things cast sun shadows);
//! 3. in the city pass, after the opaque city list: ONE multi-draw for the
//!    agents' opaque parts (people skinned in the vertex shader from the baked
//!    matrices, wheels spun and steered), lit by the city's `look_light`
//!    (sun with the cascaded shadow, so they also receive shadows), and after
//!    the city's transparent list ONE multi-draw for their glass and lenses.

use crate::camera::{Camera, frustum_planes};
use crate::look::LookGpu;
use crate::{DEPTH_FORMAT, DRAW_ARGS_BYTES, GpuContext, IDS_FORMAT};
use anyhow::{Result, anyhow};
use bytemuck::{Pod, Zeroable};
use eo_agents::library::Library;
use eo_agents::rail::lrv4 as rail_lrv4;
use eo_agents::{AgentVertex, GpuAgent, LODS};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;

/// Stable actor behind a moving surface card. Kept on the CPU across pose and LOD selection.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CardActor {
    Vehicle(u64),
    Walker(u64),
}

struct AgentUpload<'a> {
    agents: std::borrow::Cow<'a, [GpuAgent]>,
    actors: &'a [Option<CardActor>],
}

impl<'a> AgentUpload<'a> {
    fn new(agents: &'a [GpuAgent], claimed: &[u32], actors: &'a [Option<CardActor>]) -> Self {
        let n = agents.len().min(AGENT_CAPACITY as usize);
        // Validate the original list before truncation. A stale list may happen to match the cap.
        let actors = if actors.len() == agents.len() { &actors[..n] } else { &[] };
        let mut agents = std::borrow::Cow::Borrowed(&agents[..n]);
        if !claimed.is_empty() && n != 0 {
            let marked = agents.to_mut();
            for &idx in claimed {
                if let Some(a) = marked.get_mut(idx as usize) {
                    a.flags |= eo_agents::AGENT_HERO_CLAIMED;
                }
            }
        }
        Self { agents, actors }
    }

    fn vehicle(&self, index: usize) -> Option<CardActor> {
        self.actors.get(index).copied().flatten().filter(|a| matches!(a, CardActor::Vehicle(_)))
    }

    fn walker(&self, index: usize) -> Option<CardActor> {
        self.actors.get(index).copied().flatten().filter(|a| matches!(a, CardActor::Walker(_)))
    }
}

// The clip driver and uploads share one render thread. Observe only saved
// ticks, with no staging copy or second traversal on ordinary frames.
#[derive(Default)]
struct PrimaryCapture {
    armed: AtomicBool,
    latest: Mutex<Option<(usize, String)>>,
}

impl PrimaryCapture {
    fn begin(&self) {
        *self.latest.lock().unwrap() = None;
        self.armed.store(true, Ordering::Relaxed);
    }

    fn observe(&self, rows: &[GpuAgent]) {
        if self.armed.load(Ordering::Relaxed) {
            let digest = eo_assets::glb::sha256_hex(bytemuck::cast_slice(rows));
            *self.latest.lock().unwrap() = Some((rows.len(), digest));
        }
    }

    fn finish(&self) -> Option<(usize, String)> {
        self.armed.store(false, Ordering::Relaxed);
        self.latest.lock().unwrap().take()
    }
}

/// Agents the buffers hold.
pub const AGENT_CAPACITY: u32 = 32_768;
/// Views: the camera and three cascades.
pub const VIEWS: u64 = 4;
/// Command lists: camera opaque, camera transparent, cascades 0..2.
pub const LISTS: u64 = 5;
const BINS: u64 = 512;
/// Creature tiers (`Tiers::cre_radius`, at the reference body radius 0.2 m):
/// the finest within 8 m, then 25 m, 60 m, culled past 90 m; a dog of about
/// twice the radius keeps them twice as far.
pub const CREATURE_RADIUS: [f32; 4] = [8.0, 25.0, 60.0, 90.0];
/// Creature caps per tier (the nearest first): a flock or two of pigeons and
/// the dogs around the camera.
pub const CREATURE_CAP: [u32; 4] = [8, 32, 96, 160];
/// Counter words of the stats buffer: per view (instances, triangles), then
/// agents submitted per class (vehicles, people, creatures), pad.
pub const STATS_WORDS: usize = 12;
/// Timestamps this module writes per frame: cull begin/end, casters begin/end.
pub const QUERIES_PER_FRAME: u32 = 4;

// ag.misc.z carries independent culling and carriage lighting controls.
const NEAR_CASTERS: u32 = 1 << 16;
const RAIL_INTERIOR: u32 = 1 << 17;

fn scene_flags(near: bool, interior: bool) -> u32 {
    (u32::from(near) * NEAR_CASTERS) | (u32::from(interior) * RAIL_INTERIOR)
}

#[test]
fn rail_lamps_and_near_shadows_are_independent() {
    use crate::wgsl_cpu::{Shader, V};
    let source = physical_materials_test_source();
    let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source))));
    for near in [false, true] {
        for lamps in [false, true] {
            let flags = scene_flags(near, lamps);
            assert_eq!(flags & NEAR_CASTERS != 0, near);
            assert_eq!(flags & RAIL_INTERIOR != 0, lamps);
            assert_eq!(shader.call("ag_rail_interior", vec![V::U(flags)]), Some(V::B(lamps)));
        }
    }
}

/// The draw module's label. On Metal, a label carrying the vendored wgpu-hal's
/// mark `[relaxed-math]` (native/vendor/wgpu-hal/EARTH-ONLINE.md) compiles the
/// module in the relaxed math mode instead of fast math: with fast math,
/// Apple's compiler miscompiled this shader (the clearcoat's sun colour lost
/// red: cyan speckles on car paint) once the cinematic look, grime, the
/// ambient volume, lamp shadows, far shadows and the cascade blend were all
/// compiled in. Other backends ignore the mark.
pub const DRAW_MODULE_LABEL: &str = "agents_draw.wgsl [relaxed-math]";
/// The label as before (`eo-app --no-agents-relaxed-math`: Metal's fast math).
pub const DRAW_MODULE_LABEL_FAST_MATH: &str = "agents_draw.wgsl";
mod caliper;
mod rotor;
mod people_ranges;
mod opaque_coverage;
#[path = "agents_page_cull.rs"]
pub(crate) mod page_cull; // (`--posed-page-cull`) the sun pages' own people lists
pub mod depth_first; // (`--agents-depth-first`)
pub(crate) mod people_receiver;
pub use people_receiver::SWITCHES as PEOPLE_RECEIVER_SWITCHES;
pub(crate) mod by_kind; // (`--agent-shaders-by-kind`)
pub use by_kind::{SWITCHES as BY_KIND_SWITCHES, accepts as accepts_by_kind};

static RELAXED_MATH: AtomicBool = AtomicBool::new(true);

/// Whether the agents' draw module made after this call is compiled in
/// Metal's relaxed math mode (default true; `eo-app --no-agents-relaxed-math`
/// sets false).
pub fn set_relaxed_math(on: bool) {
    RELAXED_MATH.store(on, Ordering::Relaxed);
}

pub fn relaxed_math() -> bool {
    RELAXED_MATH.load(Ordering::Relaxed)
}

/// The draw module's label for the features compiled in now: the mark only
/// with the cinematic look, whose car-paint clearcoat is what went wrong
/// (without it the module compiles exactly as before).
pub fn draw_module_label() -> &'static str {
    draw_module_label_for(relaxed_math(), crate::look::shader_features().cinematic)
}

pub fn draw_module_label_for(relaxed: bool, cinematic: bool) -> &'static str {
    if relaxed && cinematic { DRAW_MODULE_LABEL } else { DRAW_MODULE_LABEL_FAST_MATH }
}

/// `--people-shading`: the people's skin, cloth and hair shading
/// (agents_draw.wgsl `pp_person`) compiled into the agents' pipelines made
/// after this is set (eo-app sets it before the library attaches); off, the
/// code is compiled out and the frame is as before.
static PEOPLE_SHADING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_people_shading(on: bool) {
    PEOPLE_SHADING.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn people_shading() -> bool {
    PEOPLE_SHADING.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--people-bounce`: the ground round a person's feet lights them from
/// below (agents_draw.wgsl `pb_person`) in place of the rig's ground lobe,
/// compiled into the agents' pipelines made after this is set; off, compiled
/// out and the frame is as before.
static PEOPLE_BOUNCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_people_bounce(on: bool) {
    PEOPLE_BOUNCE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn people_bounce() -> bool {
    PEOPLE_BOUNCE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--people-contact` (default on; `--no-people-contact` turns it off): the ground
/// round each person occluded by their body (people_contact.wgsl, its own pipeline
/// after the agents' opaque list; the library's contact anchors, eo-agents
/// `people::add_contact_anchors`), made with the agents' pipelines after this is
/// set; off, nothing of it is compiled, made or drawn.
static PEOPLE_CONTACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Distance reach (m) of the soft contact shadow pass (`people_contact.wgsl`):
/// tight `45 m` on `low`/`medium` (`< 0.3 ms` budget), `90 m` on `high`/`hyper`.
pub const PEOPLE_CONTACT_REACH_MEDIUM_M: f32 = 45.0;
pub const PEOPLE_CONTACT_REACH_HIGH_M: f32 = 90.0;

pub fn set_people_contact(on: bool) {
    PEOPLE_CONTACT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn people_contact() -> bool {
    PEOPLE_CONTACT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Effective draw reach (m) for `people_contact.wgsl`: `45 m` on `low`/`medium`, `90 m` on `high+`.
pub fn people_contact_reach_m() -> f32 {
    let f = crate::look::shader_features();
    if f.cinematic || f.aaa_buildings != 0 || f.lx_bits != 0 {
        PEOPLE_CONTACT_REACH_HIGH_M
    } else {
        PEOPLE_CONTACT_REACH_MEDIUM_M
    }
}

/// `--people-capsules`: the ground round each person darkened by their whole
/// body as capsules, for the sky and for each street lamp and headlamp
/// (people_capsules.wgsl, in people_contact.wgsl's place and pipeline; the
/// library's capsules, eo-agents `people::add_capsule_anchors`), made with
/// the agents' pipelines after this is set; off, nothing of it is compiled,
/// made or drawn and `--people-contact` draws as before.
static PEOPLE_CAPSULES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_people_capsules(on: bool) {
    PEOPLE_CAPSULES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn people_capsules() -> bool {
    PEOPLE_CAPSULES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The people's ground pass (its own pipeline after the agents' opaque list):
/// with `--people-capsules` or `--people-contact`.
pub fn people_ground_pass() -> bool {
    people_capsules() || people_contact()
}

/// `--people-depth-contact` (opt-in; with `--people-capsules`): the capsules'
/// darkening of the ground round each person reckoned on the surface the
/// depth shows (people_contact_depth.wgsl), in the contact pass after the city
/// pass (agents_contact.rs), in place of the city pass's ground quad, which
/// z-fights a sloping walk and floats over a kerb's drop. Off: nothing of it
/// is compiled, made or drawn and the frame is as before.
static PEOPLE_DEPTH_CONTACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_people_depth_contact(on: bool) {
    PEOPLE_DEPTH_CONTACT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the depth contact is drawn (its switch and the capsules both on).
pub fn people_depth_contact() -> bool {
    PEOPLE_DEPTH_CONTACT.load(std::sync::atomic::Ordering::Relaxed) && people_capsules()
}

/// (`--people-depth-contact`) frames its pass drew, and frames it skipped
/// because the depth or the target could not be read (agents_contact.rs).
pub fn people_depth_frames() -> (u64, u64) {
    crate::agents_contact::people_depth_frames()
}

/// (`--people-depth-contact`) the depth contact's shader, appended after
/// `people_contact_wgsl()` and agents_contact.wgsl; empty without it.
pub fn people_depth_contact_wgsl() -> String {
    if people_depth_contact() {
        crate::look::sf_select(crate::wgsl!("people_contact_depth.wgsl"))
    } else {
        String::new()
    }
}

/// `--people-lamps`: the street lamps', headlamps' and shop windows' skin,
/// cloth and hair terms on the people (agents_draw.wgsl `pl_person`),
/// compiled into the agents' pipelines made after this is set; off, compiled
/// out and the frame is as before.
static PEOPLE_LAMPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_people_lamps(on: bool) {
    PEOPLE_LAMPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn people_lamps() -> bool {
    PEOPLE_LAMPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--npc-fade` (enabled with `--npc-life`, `--no-npc-fade` turns it off):
/// screen-space dither fade-in/out for newly materialized NPCs, building portal
/// transitions and their handheld props (agents_draw.wgsl `SF_NPC_FADE` +
/// agents_shadow.wgsl); off, compiled out and the frame is as before.
static NPC_FADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_npc_fade(on: bool) {
    NPC_FADE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn npc_fade() -> bool {
    NPC_FADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--npc-realism` (opt-in, default `false`, exact off-parity): living character
/// skin physiology (capillary hemoglobin flush + exertion sweat), physical rain
/// wetness & porous cloth darkening (umbrella/awning dry-preserving), crisp corneal
/// catchlights & tear-line meniscus, close-range skin/cloth micro-breakup, and
/// foot-to-pavement sole contact occlusion across both crowd (`agents_draw.wgsl`)
/// and hero (`people_hero_*.wgsl`) pipelines.
static NPC_REALISM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NPC_REALISM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn set_npc_realism(on: bool) {
    NPC_REALISM.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The switch: the resident lab's toggle `npc_realism` for the side being drawn
/// (`earth_ab --toggle npc_realism=true` / `EO_LAB_NPC_REALISM`), else the process's
/// (`--npc-realism`, default `false`).
pub fn npc_realism() -> bool {
    crate::lab::toggle_bool("npc_realism", NPC_REALISM.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `body` with `npc_realism` temporarily set (serialized for deterministic tests).
pub fn with_npc_realism<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let _guard = NPC_REALISM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = NPC_REALISM.load(std::sync::atomic::Ordering::Relaxed);
    set_npc_realism(on);
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
    set_npc_realism(prev);
    match out {
        Ok(v) => v,
        Err(e) => std::panic::resume_unwind(e),
    }
}

#[cfg(test)]
pub(crate) fn with_npc_realism_test_lock<R>(body: impl FnOnce() -> R) -> R {
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    body()
}

/// Crowd person realism flag bits packed into `GpuAgent::flags` bits 8..=14
/// (`Feeder` zeroes `FLAG_LEVEL_MASK | FLAG_PARTY_SLOT_MASK | FLAG_PARTY` on walkers;
/// strictly disjoint from walker state bits 0..7 and `AGENT_HERO_CLAIMED` bit 15+).
pub const AGENT_PERSON_SHELTERED: u32 = 1 << 8;
pub const AGENT_PERSON_FLUSH_SHIFT: u32 = 9;
pub const AGENT_PERSON_SWEAT_SHIFT: u32 = 11;
pub const AGENT_PERSON_WET_SHIFT: u32 = 13;
pub const AGENT_PERSON_REALISM_MASK: u32 = 0x7f00;

/// Extended non-bore crowd realism channels packed into `GpuAgent::flags` bits 20..=23
/// ONLY when `AGENT_IN_BORE` is clear (zero collision with tunnel `BORE_DEPTH`).
pub const AGENT_PERSON_PALLOR_SHIFT: u32 = 20;
pub const AGENT_PERSON_MOUTH_AO_SHIFT: u32 = 22;
pub const AGENT_PERSON_EXT_MASK: u32 = 0xf << AGENT_PERSON_PALLOR_SHIFT;

const _: () = assert!(
    AGENT_PERSON_REALISM_MASK
        & (0x00ff
            | eo_agents::AGENT_HERO_CLAIMED
            | eo_agents::AGENT_PLAYER
            | eo_agents::AGENT_BLINK_ON
            | eo_agents::AGENT_IN_BORE
            | eo_agents::AGENT_CORRIDOR
            | (eo_agents::BORE_DEPTH_MAX_Q << eo_agents::BORE_DEPTH_SHIFT))
        == 0
);
const _: () = assert!(
    AGENT_PERSON_EXT_MASK
        & (0x00ff
            | AGENT_PERSON_REALISM_MASK
            | eo_agents::AGENT_HERO_CLAIMED
            | eo_agents::AGENT_PLAYER
            | eo_agents::AGENT_BLINK_ON
            | eo_agents::AGENT_IN_BORE
            | eo_agents::AGENT_CORRIDOR)
        == 0
);

/// Pack per-person crowd physiological & rain-wetness state into `GpuAgent::flags`
/// bits 8..=14 without inflating `GpuAgent`'s 64-byte layout.
/// Negative `flush` (`-1.0..0.0`) encodes adrenaline fear pallor in bits 20..=21 when
/// `AGENT_IN_BORE` is clear (preserving tunnel bore depth whenever `AGENT_IN_BORE` is set).
/// Ignored by shaders unless `npc_realism()` is enabled.
#[inline]
pub fn pack_crowd_person_realism(
    agent: &mut eo_agents::GpuAgent,
    flush: f32,
    sweat_exertion: f32,
    sheltered: bool,
    wetness_override: Option<f32>,
) {
    let q_flush = (flush.clamp(0.0, 1.0) * 3.0).round() as u32;
    let q_pallor = ((-flush).clamp(0.0, 1.0) * 3.0).round() as u32;
    let q_sweat = (sweat_exertion.clamp(0.0, 1.0) * 3.0).round() as u32;
    let q_wet = wetness_override.map_or(0u32, |w| {
        let clamped = w.clamp(0.0, 1.0);
        if clamped <= 0.01 { 0 } else { ((clamped * 3.0).round() as u32).clamp(1, 3) }
    });
    let mut flags = agent.flags & !AGENT_PERSON_REALISM_MASK;
    if sheltered {
        flags |= AGENT_PERSON_SHELTERED;
    }
    flags |= (q_flush & 3) << AGENT_PERSON_FLUSH_SHIFT;
    flags |= (q_sweat & 3) << AGENT_PERSON_SWEAT_SHIFT;
    flags |= (q_wet & 3) << AGENT_PERSON_WET_SHIFT;
    if (flags & eo_agents::AGENT_IN_BORE) == 0 {
        flags = (flags & !(3u32 << AGENT_PERSON_PALLOR_SHIFT)) | ((q_pallor & 3) << AGENT_PERSON_PALLOR_SHIFT);
    }
    agent.flags = flags;
}

/// Extended crowd person realism packer supporting bi-directional vascular response
/// (`vascular` in `-1.0..=1.0`: `< 0` adrenaline fear pallor, `> 0` anger/brawl/exertion flush)
/// and dynamic mouth-open cavity AO (`mouth_open_ao` in `0.0..=1.0`), alongside exertion sweat,
/// umbrella/awning shelter, and optional rain wetness override.
/// Preserves `GpuAgent`'s 64-byte layout; extended bits 20..=23 are written only when `AGENT_IN_BORE` is clear.
#[inline]
pub fn pack_crowd_person_realism_ext(
    agent: &mut eo_agents::GpuAgent,
    vascular: f32,
    sweat_exertion: f32,
    sheltered: bool,
    wetness_override: Option<f32>,
    mouth_open_ao: f32,
) {
    pack_crowd_person_realism(agent, vascular, sweat_exertion, sheltered, wetness_override);
    if (agent.flags & eo_agents::AGENT_IN_BORE) == 0 {
        let q_mouth = (mouth_open_ao.clamp(0.0, 1.0) * 3.0).round() as u32;
        agent.flags = (agent.flags & !(3u32 << AGENT_PERSON_MOUTH_AO_SHIFT))
            | ((q_mouth & 3) << AGENT_PERSON_MOUTH_AO_SHIFT);
    }
}

/// Specialize `agents_draw.wgsl` with `SF_NPC_REALISM = true` and the flat per-vertex anatomical
/// role varying when enabled. Location 10 carries rest positions for car damage
/// or sample roles for the people receiver. Both can run with NPC shading.
pub(crate) fn specialize_npc_realism(src: String) -> String {
    if !npc_realism() {
        return src;
    }
    src.replacen("const SF_NPC_REALISM: bool = false;", "const SF_NPC_REALISM: bool = true;", 1)
        .replacen("// NPC_REALISM_OUT", "@location(11) @interpolate(flat) person_role: u32,", 1)
        .replacen(
            "fn ag_person_vrole(in: AgOut) -> u32 { return 0u; }",
            "fn ag_person_vrole(in: AgOut) -> u32 { return in.person_role; }",
            1,
        )
        .replacen("// NPC_REALISM_VERTEX", "out.person_role = (tag >> 24u) & 15u;", 1)
}

/// `--car-rt`: traced reflections on the near cars' lacquer, glass and bare
/// metal (agents_rt.wgsl), read by `ShaderFeatures::of` (look.rs `car_rt`;
/// eo-app sets it before the features are chosen). Off (the default): nothing
/// of it is compiled, made or drawn, and the frame is as before.
static CAR_RT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_car_rt(on: bool) {
    CAR_RT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn car_rt() -> bool {
    CAR_RT.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--muni-livery` (off by default, in every tier and the play look): the
/// city bus (the `cityBus` body) drawn in the Muni livery measured on a real
/// Muni bus (agents_draw.wgsl `ag_muni_albedo`): `AgParams::cam.w` carries its
/// model index + 1, read when the library is uploaded (`AgentsGpu::new`). Off:
/// `cam.w` 0, as before, and every bus keeps its paint.
static MUNI_LIVERY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_muni_livery(on: bool) {
    MUNI_LIVERY.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn muni_livery() -> bool {
    MUNI_LIVERY.load(std::sync::atomic::Ordering::Relaxed)
}

/// The body `--muni-livery` paints.
pub const MUNI_LIVERY_BODY: &str = "cityBus";

/// `--bus-sign` (off by default, in every tier and the play look): the city
/// bus's front destination sign drawn as an LED dot matrix (agents_draw.wgsl
/// `ag_bus_sign`) showing a route's names from the operator's feed, read at
/// run time (eo-landmarks `transit_schedule::route_sign`). The packed text
/// rides in `AgParams::sign`; without the switch it is all zero, and the sign
/// keeps the model's own lettering as before.
static BUS_SIGN: std::sync::Mutex<Option<[u32; 20]>> = std::sync::Mutex::new(None);

/// Set (or clear) the text `--bus-sign` draws: `pack_bus_sign`'s words.
pub fn set_bus_sign(words: Option<[u32; 20]>) {
    *BUS_SIGN.lock().unwrap_or_else(|e| e.into_inner()) = words;
}

pub fn bus_sign() -> Option<[u32; 20]> {
    *BUS_SIGN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The body `--bus-sign` letters.
pub const BUS_SIGN_BODY: &str = "cityBus";

/// The sign font's characters in glyph order (agents_draw.wgsl `AG_SIGN_GLYPHS`);
/// index 0, the space, is also "nothing here".
pub const BUS_SIGN_CHARS: &str = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-&/.'+";
/// Characters of the route number (`AG_SIGN_ROUTE_N`), and of each text line (`AG_SIGN_LINE_N`).
pub const BUS_SIGN_ROUTE_N: usize = 3;
pub const BUS_SIGN_LINE_N: usize = 22;

/// A character's glyph in `BUS_SIGN_CHARS`: upper case; the feed's backtick
/// apostrophe ("Fisherman`s") as the apostrophe; any other as a space.
pub fn sign_glyph(c: char) -> u8 {
    let c = if c == '`' { '\'' } else { c.to_ascii_uppercase() };
    BUS_SIGN_CHARS.find(c).map_or(0, |i| i as u8)
}

/// The sign's text as `AgParams::sign` carries it, one glyph a byte (little
/// end first): bytes 0..3 the route number, 4..26 the first line (the
/// route's long name), 26..48 and 48..70 the second line for direction 0
/// and 1 (their headsigns); each cut at its length. Word 19 is left for the
/// bus's model index + 1 (`AgentsGpu::new`).
pub fn pack_bus_sign(route: &str, long: &str, headsigns: [&str; 2]) -> [u32; 20] {
    let mut b = [0u8; 80];
    let mut put = |at: usize, n: usize, s: &str| {
        for (k, c) in s.trim().chars().take(n).enumerate() {
            b[at + k] = sign_glyph(c);
        }
    };
    put(0, BUS_SIGN_ROUTE_N, route);
    put(4, BUS_SIGN_LINE_N, long);
    put(4 + BUS_SIGN_LINE_N, BUS_SIGN_LINE_N, headsigns[0]);
    put(4 + 2 * BUS_SIGN_LINE_N, BUS_SIGN_LINE_N, headsigns[1]);
    let mut w = [0u32; 20];
    for (i, c) in b.chunks(4).enumerate() {
        w[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    w
}

/// `--car-rt-maps` (needs `--car-rt`; the maps are off by default, in every tier and in the
/// play look, which turns `--car-rt` itself on with `--no-car-rt-maps`, play.rs):
/// the near cars' paint reads its reflection from each car's own traced environment map
/// (agents_car_rt.rs, agents_rt_probe.wgsl, agents_rt_maps.wgsl) instead of `--car-rt`'s
/// mirror ray per pixel; glass and bare metal trace one ray per pixel as `--car-rt`'s do.
/// Read when the cars' pipelines are made (`AgentsGpu::new`). Off: `--car-rt` exactly as
/// before (`car_rt_source`), and nothing of the maps is compiled, made or dispatched.
static CAR_RT_MAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_car_rt_maps(on: bool) {
    CAR_RT_MAPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn car_rt_maps() -> bool {
    CAR_RT_MAPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--car-rt-maps`) the near cars' traced environment maps.
#[path = "agents_car_rt.rs"]
mod car_rt_maps;
pub const CAR_MAPS_IN_VIEW_SWITCHES: [&str; 2] = ["--car-rt-maps-in-view", "--no-car-rt-maps-in-view"];
pub const CAR_MAPS_SEALED_SWITCHES: [&str; 2] = ["--car-rt-maps-sealed", "--no-car-rt-maps-sealed"];

/// None keeps the live mirror setting in control.
pub fn car_maps_in_view_in(args: &[String]) -> Option<bool> {
    crate::facade::given_switch(args, CAR_MAPS_IN_VIEW_SWITCHES[0], CAR_MAPS_IN_VIEW_SWITCHES[1])
}

pub fn car_maps_sealed_in(args: &[String]) -> bool {
    crate::facade::given_switch(args, CAR_MAPS_SEALED_SWITCHES[0], CAR_MAPS_SEALED_SWITCHES[1]).unwrap_or(false)
}

/// (`--car-split`) the cars' pipelines compiled for the materials each one draws.
#[path = "agents_car_split.rs"]
pub mod car_split;
pub use car_split::{car_split, set_car_split};

/// (`--car-paint-master`) the cars' layered paint (CM4).
#[path = "agents_car_paint.rs"]
pub mod car_paint;
pub use car_paint::{car_paint_master, set_car_paint_master};

// The same exclusions as rt_composite's vehicle hook. Cars compile
// without supermarket shading, including when the city has a wash tunnel.
// Only garage enclosures zero their diffuse response.
const CAR_DI_COVERAGE: &str = r#"ag_trace_diffuse = !lk_rt_is_glass && !(glass && (m.flags & F_THIN_GLASS) != 0u)
        && frame.copy_step.z < 0.5 && look.ao_params.z < 9.5;
// sf:GARAGE_LIGHTS+
    ag_trace_diffuse = ag_trace_diffuse && !(GL_ENCLOSURE && gl_e < 0.99);
// sf:end
"#;

// The lean vehicle and people shaders strip the short interior diffuser
// branch from lk_di_support. Restore only that exception in their opaque
// handoff and the matching clustered reference.
pub(crate) const DI_LAMP_SUPPORT: &str = "lk_di_support(li.kind, li.range, li.intensity, li.cos_outer, li.pad)";

pub(crate) fn receiver_di_support(f: crate::look::ShaderFeatures) -> std::borrow::Cow<'static, str> {
    let support = DI_LAMP_SUPPORT;
    if f.rt_interior_emitters_active() {
        format!("({support} || ((li.kind == 4u || li.kind == 11u) && li.cos_outer < 0. && li.range > 0. && li.intensity > 0.))").into()
    } else {
        support.into()
    }
}

fn receiver_lamp_gate(f: crate::look::ShaderFeatures) -> String {
    let support = receiver_di_support(f);
    format!("if (ag_trace_diffuse && {support}) {{\n                diffuse = vec3f(0.);\n            }}")
}

/// The opaque vehicle receiver carries six extra outputs. Evaluate the
/// cluster loop before accumulating sun and indirect lighting so these
/// values need not survive the loop on Metal. Move the existing AO and
/// garage code with it, leaving every composition step in its old order.
/// Other shader permutations keep the original order.
fn car_lamps_first(src: &str, garage: bool) -> Option<String> {
    // Check the actual agent module, not the city's requested features.
    // Only SF_GLASS_RT can set lk_rt_is_glass in this module. Interior
    // tubes and full BRDF DI have their own local-light inputs.
    for required in [
        "const AG_PIPE: u32 = 1u;",
        "const SF_GLASS_RT: bool = false;",
        "const SF_INTERIOR_VOLUMES: bool = false;",
        "const SF_RESTIR_DI: bool = false;",
        "const SF_AAA_BUILDINGS: bool = false;",
    ] {
        if !src.contains(required) {
            return None;
        }
    }
    let start = src.find("\nfn look_light(")?;
    let (body, _) = src[start..].split_once("\n}\n")?;
    if garage != body.contains("    let gl_e = select(") {
        return None;
    }
    let at = |marker: &str| body.find(marker).map(|i| start + i);
    let insert = at("    let kind = objects[object].kind")?;
    let ao = at("    var ao4 = vec4<f32>(")?..at("    var ao_d = vec3<f32>(ao);")?;
    let deck = if garage {
        at("    let gl_e = select(")?..at("    rim = rim * gl_e;")?
    } else {
        ao.start..ao.start
    };
    let setup = at("    var rough_loc = rough;")?;
    let call = at("    var local_lit = sky_local_lights_ao(world, n, v, diffuse, f0, rough_loc, ao);")?;
    let end = call + src[call..].find('\n')? + 1;
    let inputs = src.get(setup..call)?;
    if !inputs.contains("ag_trace_diffuse = !lk_rt_is_glass && ") || inputs.contains("sky_restir_direct_scale") {
        return None;
    }
    let inputs = inputs.replacen("ag_trace_diffuse = !lk_rt_is_glass && ", "ag_trace_diffuse = ", 1);
    // The AO diagnostic returns before the normal loop, including its
    // private clearcoat-light accumulation. Preserve that bypass.
    Some([
        &src[..insert],
        src.get(deck.clone())?,
        src.get(ao.clone())?,
        &inputs,
        "    var local_lit = vec3f(0.);\n    if (!(look.ao_params.z > 0.5 && look.ao_params.z < 9.5)) {\n        ",
        src[call..end].strip_prefix("    var ")?,
        "    }\n",
        src.get(insert..deck.start)?,
        src.get(deck.end..ao.start)?,
        src.get(ao.end..setup)?,
        &src[end..],
    ].concat())
}

/// The forward shader is shared with glass and untraced frames. Only
/// specialize the opaque receiver. A blocked lamp returns zero DI, so
/// ownership depends on coverage, never on the irradiance sample.
pub(crate) fn opaque_receiver_source(cars: &str, input: &str, shade: &str) -> String {
    dress_receiver(crate::rt_reflect::mirror::coat(crate::rt_composite::receiver_source(cars, input, shade)))
}

/// `opaque_receiver_source` for the people's own module: no vehicle is drawn with it, so the
/// cars' sharp reflections (`rt_mirror::coat`, their lacquer's) leave its text alone.
pub(crate) fn people_opaque_receiver_source(people: &str, input: &str, shade: &str) -> String {
    dress_receiver(crate::rt_composite::receiver_source(people, input, shade))
}

fn dress_receiver(mut src: String) -> String {
    let f = crate::look::shader_features();
    if f.restir_di && !f.pt_restir_di {
        let coverage = crate::look::sf_select(CAR_DI_COVERAGE);
        let lamp = receiver_lamp_gate(f);
        // Only cabin-capable variants have a forward share. Lamp eligibility
        // and the coverage gate stay identical for both loop schedules.
        let lamp = if src.contains(SEAT_RECEIVER_KEEP_AT) {
            let suppress = "diffuse = vec3f(0.);";
            assert_eq!(lamp.matches(suppress).count(), 1, "expected one agent diffuse handoff");
            lamp.replacen(suppress, "diffuse *= ag_dg_lamp;", 1)
        } else {
            lamp
        };
        for (marker, code) in [
            ("// CAR_DI_COVERAGE", coverage.trim_end()),
            ("// CAR_DI_LAMP", lamp.as_str()),
        ] {
            assert_eq!(src.matches(marker).count(), 1, "expected one vehicle hook {marker}");
            src = src.replacen(marker, code, 1);
        }
        src.push_str("\nvar<private> ag_trace_diffuse: bool;\n");
        src = car_lamps_first(&src, f.garage_lights).unwrap_or(src);
    }
    receiver_keeps_the_scale(src)
}

/// (`--car-glass-master`, `--car-day-glass`) A cabin's light is scaled to what its windows let in
/// after `look_light` wrote down what the traced passes take out of a surface's colour and what
/// they put in (rt_composite.rs `HOOK`). Both are scaled as the colour was: taken out whole, the
/// sky left a cabin with less than no blue, or no red. Unchanged without the switches' lines.
fn receiver_keeps_the_scale(mut src: String) -> String {
    let sun = if src.contains("var<private> ag_dg_sun: f32") { "ag_dg_sun" } else { "0.0" };
    let cabin = "select(vec3<f32>(1.0), ag_cf_cabin, car.fx.y > 0.0)";
    let silver = if src.contains("var<private> ag_silver: vec3<f32>") {
        "        if (ag_silver.x > 0.0) { rtg_d = vec4<f32>(ag_silver * (1.0 - lk_fog_out), rtg_d.a); }\n"
    } else {
        ""
    };
    let f = crate::look::shader_features();
    let panel = if !f.pt_restir_di && src.contains(CAR_DIFFUSE_GAIN_AT) {
        // Compact A/B cannot store the lifted gain on a bright panel.
        let compact = crate::rt_composite::compact_diffuse_gbuf(f.rt_gi || f.path_trace, f.rt_reflect || f.glass_rt || f.path_trace, f);
        assert_eq!(src.matches(CAR_DIFFUSE_GAIN_AT).count(), 1);
        src = src.replacen(CAR_DIFFUSE_GAIN_AT, &format!("    panel_gain = ag_dg_panel_gain(car.cg, cg_in, seat_day, under_lid, {compact});\n"), 1);
        src.push_str(PANEL_DIFFUSE);
        if f.restir_di && crate::restir_di::evidence::enabled() {
            eprintln!("car-day-glass: nearby mixed panels keep forward diffuse with a window minimum, brightness cap or compact receiver (compact={compact})");
        }
        "        if (panel_gain != 1.0) { ag_receiver_diffuse(panel_gain); }\n"
    } else {
        ""
    };
    let calls = [
        (CAR_RECEIVER_KEEP_AT, format!("    if (car_on) {{\n        ag_receiver_scale(max(car.cg, 0.0) * {cabin}, (max(car.cg, 0.0) + {sun}) * {cabin});\n{panel}{silver}    }}\n")),
        (SEAT_RECEIVER_KEEP_AT, "    if (in_cabin > 0.0) {\n        ag_receiver_scale(vec3<f32>(seat.x), vec3<f32>(seat.x + seat.y));\n    }\n".to_owned()),
    ];
    let mut scaled = false;
    for (at, call) in calls {
        if src.contains(at) {
            assert_eq!(src.matches(at).count(), 1, "expected one place to scale a cabin's receiver");
            src = src.replacen(at, &call, 1);
            scaled = true;
        }
    }
    if scaled {
        src.push_str(RECEIVER_SCALE);
    }
    src
}

const CAR_DIFFUSE_GAIN_AT: &str = "    // CAR_DIFFUSE_GAIN\n";
const CAR_RECEIVER_KEEP_AT: &str = "    // CAR_RECEIVER_KEEP\n";
const SEAT_RECEIVER_KEEP_AT: &str = "    // SEAT_RECEIVER_KEEP\n";
// Scale the GI removed and the GI and DI returned by the same amount.
// A forward fallback keeps its GI, with no deferred debit or second lamp.
// The reflection and sun outputs retain their own response.
const PANEL_DIFFUSE: &str = r#"
fn ag_receiver_diffuse(gain: f32) {
    rtg_a = vec4f(rtg_a.rgb * gain, rtg_a.a);
    rtg_b = vec4f(rtg_b.rgb * gain, rtg_b.a);
}
"#;
/// What a surface keeps of its light, and of the sun's own.
const RECEIVER_SCALE: &str = r#"
fn ag_receiver_scale(kept: vec3<f32>, sun: vec3<f32>) {
    rtg_a = vec4<f32>(rtg_a.rgb * kept, rtg_a.a);
    rtg_b = vec4<f32>(rtg_b.rgb * kept, rtg_b.a);
    rtg_c = vec4<f32>(rtg_c.rgb * kept, rtg_c.a);
    rtg_d = vec4<f32>(rtg_d.rgb * kept, rtg_d.a);
    rtg_k = vec4<f32>(rtg_k.rgb * sun, rtg_k.a);
}
"#;

/// (`--car-rt`) Where `car_rt_source` splices the traced reflections into the
/// cars' module: before the one `look_light` (agents_draw.wgsl `ag_shade`), the
/// base layer's indirect specular, the lacquer's environment and the base layer's
/// environment before its scale and occlusion (look_light.wgsl).
const CAR_RT_TRACE_AT: &str = "    // AG_CAR_RT_TRACE (`--car-rt`: agents.rs `car_rt_source` splices the cars' traced reflections in here, in their own pipelines only)\n";
const CAR_RT_BASE_AT: &str = "    var indirect_s = sky_sr_spec(rad_e, ssr, fss, spec_occ); // (`--screen-reflect`) the occlusion on what the trace did not find\n";
const CAR_RT_COAT_AT: &str = "        rad_c = mix(rad_ce, ssr.rgb, ssr.a); // the street it stands on, where the reflection finds it\n";
const CAR_RT_COAT_OCC_AT: &str = "        let coat_occ = select(ao, mix(mix(0.32, 1.0, spec_occ), 1.0, ssr.a), SF_REF_LOOKDEV);\n        lit = lit * (1.0 - sky_coat * fcc) + sky_coat * (rad_c * (0.04 * dfg_c.x + dfg_c.y) * coat_occ + cc_dir + coat_l);\n";
const CAR_RT_ENV_AT: &str = "    var rad_e = rad;\n";
const CAR_RT_SSR_AT: &str = "    if (!lk_satin_wheel && !kitchen && !lk_rt_opaque_cov && !(SF_GLASS_RT && (glass || n.y < 0.6))) {\n";
const CAR_RT_SSR_IV_AT: &str = "    if (!lk_satin_wheel && !iv_thin_glass_ssr && !kitchen && !lk_rt_opaque_cov && !(SF_GLASS_RT && (glass || n.y < 0.6))) {\n";

/// (`--car-rt`) The cars' colour module `cars` (the agents' module, `AG_PIPE` 1)
/// with the traced reflections in: the ray-query extension, the three calls
/// spliced in (`CAR_RT_*_AT`), the traced scene at group 3 (rt_scene.rs
/// `blend_trace_wgsl`) with what the cars are compiled without
/// (`common_left_out`), and agents_rt.wgsl. None when a splice point is not
/// found (a shader changed under it): the cars then keep their pipelines.
pub fn car_rt_source(cars: &str) -> Option<String> {
    let ssr_at = if cars.matches(CAR_RT_SSR_AT).count() == 1 {
        CAR_RT_SSR_AT
    } else if cars.matches(CAR_RT_SSR_IV_AT).count() == 1 {
        CAR_RT_SSR_IV_AT
    } else {
        return None;
    };
    if [CAR_RT_TRACE_AT, CAR_RT_BASE_AT, CAR_RT_COAT_AT, CAR_RT_COAT_OCC_AT, CAR_RT_ENV_AT].iter().any(|at| cars.matches(at).count() != 1) {
        return None;
    }
    let ssr_repl = ssr_at
        .replacen("    if (", "    if (!(ag_rt_mode != 0u && ag_rt_w >= 0.99) && ", 1)
        .replacen("{\n", "{ // (`--car-rt`) skip wasted SSR on hoods/roofs fully covered by RT\n", 1);
    let s = cars
        .replacen(CAR_RT_TRACE_AT, "    if (car_on && ag_is_car) {\n        ag_rt_prepare(in, g, car, (g.m.flags & AG_M_PAINT) != 0u || car.role == AG_ROLE_LIVERY); // (`--car-rt`)\n    }\n", 1)
        .replacen(ssr_at, &ssr_repl, 1)
        .replacen(CAR_RT_ENV_AT, &format!("    rad = ag_rt_base_env(rad, r, rough); // (`--car-rt`)\n{CAR_RT_ENV_AT}"), 1)
        .replacen(CAR_RT_BASE_AT, &format!("{CAR_RT_BASE_AT}    indirect_s = ag_rt_base(indirect_s, rad * env_s, rad_e, fss, spec_occ); // (`--car-rt`)\n"), 1)
        .replacen(CAR_RT_COAT_AT, "        rad_c = ag_rt_coat(mix(rad_ce, ssr.rgb, ssr.a), rad_c * env_s); // (`--car-rt`) the street it stands on as the trace finds it\n", 1)
        .replacen(CAR_RT_COAT_OCC_AT, "        let coat_occ = ag_rt_coat_occ(select(ao, mix(mix(0.32, 1.0, spec_occ), 1.0, ssr.a), SF_REF_LOOKDEV), spec_occ);\n        let f0_c = ag_rt_coat_f0();\n        let fcc_rt = f0_c + (1.0 - f0_c) * pow(1.0 - nvc, 5.0);\n        lit = lit * (1.0 - sky_coat * fcc_rt) + sky_coat * (rad_c * (f0_c * dfg_c.x + dfg_c.y) * coat_occ + cc_dir * (f0_c / 0.04) + coat_l);\n", 1);
    let traced = crate::rt_scene::blend_trace_wgsl(3);
    Some(format!(
        "enable wgpu_ray_query;\n{s}\n{}const RT_PASS_GI: bool = false;\n{traced}\n{}",
        common_left_out(&traced, &s),
        crate::look::sf_select(crate::wgsl!("agents_rt.wgsl"))
    ))
}

/// (`--car-rt-maps`) The cars' colour module `cars` with the maps' variant of the traced
/// reflections in (agents_rt_maps.wgsl over agents_rt_common.wgsl, the maps' shape from
/// agents_car_rt.rs): the paint's lacquer and base coat from the car's own map, glass and
/// bare metal along one traced ray. Three splice points (`CAR_RT_TRACE_AT`, `CAR_RT_BASE_AT`,
/// `CAR_RT_COAT_AT`); the paint's base coat reads its map across its own roughness, so
/// `CAR_RT_ENV_AT` and `CAR_RT_SSR_AT` are left as they are. None when a splice point is
/// not found: the cars then keep their pipelines.
pub fn car_rt_maps_source(cars: &str) -> Option<String> {
    if [CAR_RT_TRACE_AT, CAR_RT_BASE_AT, CAR_RT_COAT_AT, CAR_RT_COAT_OCC_AT].iter().any(|at| cars.matches(at).count() != 1) {
        return None;
    }
    let s = cars
        .replacen(CAR_RT_TRACE_AT, "    if (car_on && ag_is_car) {\n        ag_rt_prepare(in, g, car, (g.m.flags & AG_M_PAINT) != 0u || car.role == AG_ROLE_LIVERY); // (`--car-rt-maps`)\n    }\n", 1)
        .replacen(CAR_RT_BASE_AT, &format!("{CAR_RT_BASE_AT}    indirect_s = ag_rt_base(indirect_s, rad * env_s, rough, fss, spec_occ); // (`--car-rt-maps`)\n"), 1)
        .replacen(CAR_RT_COAT_AT, "        rad_c = ag_rt_coat(mix(rad_ce, ssr.rgb, ssr.a), rad_c * env_s); // (`--car-rt-maps`) the street it stands on as the map finds it\n", 1)
        .replacen(CAR_RT_COAT_OCC_AT, "        let coat_occ = ag_rt_coat_occ(select(ao, mix(mix(0.32, 1.0, spec_occ), 1.0, ssr.a), SF_REF_LOOKDEV), spec_occ);\n        let f0_c = ag_rt_coat_f0();\n        let fcc_rt = f0_c + (1.0 - f0_c) * pow(1.0 - nvc, 5.0);\n        lit = lit * (1.0 - sky_coat * fcc_rt) + sky_coat * (rad_c * (f0_c * dfg_c.x + dfg_c.y) * coat_occ + cc_dir * (f0_c / 0.04) + coat_l);\n", 1);
    Some(format!(
        "{s}\n{}\n{}",
        car_rt_maps::probe_constants_wgsl(),
        crate::look::sf_select(crate::wgsl!("agents_rt_maps.wgsl"))
    ))
}

/// Where the maps' variant reads a window's reflection, and the parts of the two traced files the
/// window's own ray takes (agents_rt_glass.wgsl).
const CAR_RT_PANE_AT: &str = "        let s = ag_rt_map_hi(slot, ag_rt_above(reflect(-v, ng), ng));\n";

fn between<'a>(text: &'a str, from: &str, to: &str) -> &'a str {
    let at = text.find(from).expect("a traced file's part");
    &text[at..at + text[at..].find(to).expect("the end of a traced file's part")]
}

/// The functions of look_common.wgsl that the traced scene calls and the cars' module `cars` is
/// compiled without: a car has no shop's lamps of its own (`agents_city_source_for`), what it
/// mirrors has.
fn common_left_out(traced: &str, cars: &str) -> String {
    let common = crate::look::sf_select(crate::wgsl!("look_common.wgsl"));
    let mut out = String::new();
    loop {
        let more: String = common
            .split("\nfn ")
            .skip(1)
            .filter_map(|f| {
                let (call, defined) = (&f[..=f.find('(')?], format!("fn {}", &f[..=f.find('(')?]));
                let wanted = (traced.contains(call) || out.contains(call)) && ![cars, traced, &out].iter().any(|t| t.contains(&defined));
                let end = f.lines().next().filter(|l| l.ends_with('}')).map_or_else(|| f.find("\n}").map(|at| at + 2), |l| Some(l.len()))?;
                wanted.then(|| format!("fn {}\n", &f[..end]))
            })
            .collect();
        if more.is_empty() {
            return out;
        }
        out.push_str(&more);
    }
}

/// (`--car-sharp-reflections`) The glass list's module with the maps in (`car_rt_maps_source`),
/// and a window's reflection from one ray a pixel in place of its map. The traced scene is at
/// group 3. None when a splice point is not found: the windows then keep their maps.
pub fn car_rt_glass_source(cars: &str) -> Option<String> {
    let maps = car_rt_maps_source(cars)?;
    if maps.matches(CAR_RT_PANE_AT).count() != 1 {
        return None;
    }
    let maps = maps.replacen(CAR_RT_PANE_AT, "        let s = ag_rt_pane(in, g, ng, dist);\n", 1);
    let traced = crate::rt_scene::blend_trace_wgsl(3);
    Some(format!(
        "enable wgpu_ray_query;\n{maps}\n{}const RT_PASS_GI: bool = false;\n{traced}\n{}\n{}\n{}",
        common_left_out(&traced, &maps),
        between(crate::wgsl!("agents_rt_common.wgsl"), "// The rays reach as far", "// The car's body box across"),
        between(crate::wgsl!("agents_rt.wgsl"), "const AG_RT_FLANK_M: f32", "// Before look_light: the car's layer"),
        crate::look::sf_select(crate::wgsl!("agents_rt_glass.wgsl"))
    ))
}

/// Where the cars' module asks for the far shadow map before the lamps light the lacquer: the
/// lamps near it (sky_light.wgsl), those farther off (agents_draw.wgsl `ag_car_far_lights`), and
/// what the lacquer takes from the sun it lets through.
const COAT_LAMPS_AT: [&str; 3] = [
    "if (LK_GLASS_COAT && LK_COAT && SKY_CINE_FULL && sky_coat > 0.0) {",
    "if (!SF_CAR_REFLECTIONS || !SKY_CINE_FULL || !sky_on(skyu.flags.x, SKY_LIGHTS)",
    ", SKY_CINE_FULL && sky_coat > 0.0);",
];

/// (`--car-sharp-reflections`) The cars' module with every lamp mirrored in the lacquer. The look's
/// street code is compiled with the far shadow map (`SKY_CINE_FULL`), and with tunnels and garages
/// the cars have only the near maps (`agents_city_source_for`): their lacquer then showed no lamp
/// at all, near or far. It needs no far map, so the cars' three places ask for the look alone.
fn coat_lamps(mut src: String) -> String {
    for at in COAT_LAMPS_AT {
        if src.matches(at).count() != 1 {
            eprintln!("car-sharp-reflections: the lamps stay out of the lacquer: a line is not found once in the cars' shader");
            return src;
        }
    }
    for at in COAT_LAMPS_AT {
        src = src.replacen(at, &at.replace("SKY_CINE_FULL", "(SF_CINEMATIC && LK_SHADOW_CASCADES)"), 1);
    }
    src
}

/// The people's module (`make_people_module`), with `shading` its three constants.
fn people_source(f: crate::look::ShaderFeatures, shading: impl std::fmt::Display, interior_volumes: bool, people: bool, has_rail: bool) -> String {
    let person = crate::look::ShaderFeatures { car_materials: false, car_reflections: false, car_lamps: false, car_wet: false, car_finish: false, car_signals: false, ..f };
    let drl = crate::car_records::drl_cd_m2() / eo_sky::photometry::lux_per_unit();
    let mut src = format!(
        "{}\n{shading}\nconst SF_CAR_PANELS: bool = false;\nconst AG_CAR_DRL_DAY: f32 = {drl:.6};\n{}\n{}\n{}\n{}",
        crate::look::with_shader_features(f, || agents_city_source_for(interior_volumes, true)),
        crate::wgsl!("agents_types.wgsl"),
        crate::wgsl!("agents_common.wgsl"),
        crate::look::with_shader_features(person, || rail_variant(draw_source_of(people, false), has_rail)),
        crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
    );
    if npc_fade() {
        src = src.replacen("const SF_NPC_FADE: bool = false;", "const SF_NPC_FADE: bool = true;", 1);
    }
    let src = specialize_npc_realism(src);
    src.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 2u;", 1)
}

// Libraries are immutable once installed. A library without rail meshes
// cannot receive either rolling stock or riders. Let Metal eliminate the
// station lighting and reflection paths before it inlines the city shader.
fn rail_variant(src: String, has_rail: bool) -> String {
    if has_rail {
        src
    } else {
        src.replacen("const AG_HAS_RAIL: bool = true;", "const AG_HAS_RAIL: bool = false;", 1)
    }
}

/// The mixed draw module used by the game and by offline backend checks.
/// The flags reflect the loaded library, including whether it contains rails.
fn mixed_draw_source(draw_features: crate::look::ShaderFeatures, people: bool, has_rail: bool, contact_on: bool, dents_on: bool) -> String {
    let mut draw_src = crate::look::with_shader_features(draw_features, || format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}{}\n{}\n{}",
        // the city's full set but the single probe's lookups (their frame never names one; lighting: room for the probe grid)
        agents_city_source(),
        people_shading_wgsl(), // (`--people-shading`, `--people-bounce`) compiled out without them
        car_wgsl(), // (`--car-panels`, `--car-lamps`) the vehicles' generated constants
        crate::wgsl!("agents_types.wgsl"),
        crate::wgsl!("agents_common.wgsl"),
        rail_variant(draw_source(people), has_rail),
        crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")), // sky
        if contact_on { format!("\n{}", crate::look::sf_select(crate::wgsl!("agents_contact.wgsl"))) } else { String::new() }, // (`--car-contact`) only with it
        people_contact_wgsl(), // (`--people-contact`) only with it
        people_depth_contact_wgsl() // (`--people-depth-contact`) only with it
    ));
    if npc_fade() {
        draw_src = draw_src.replacen("const SF_NPC_FADE: bool = false;", "const SF_NPC_FADE: bool = true;", 1);
    }
    draw_src = specialize_npc_realism(draw_src);
    crate::car_wear::module(crate::agents_dents::splice_if(draw_src, dents_on))
}

// Only the people and mixed pipelines need the fitted atlas and wardrobe.
fn draw_source(people: bool) -> String {
    draw_source_of(people, true)
}

/// (`--car-hud`) The lines of agents_draw.wgsl the displays replace, and with what
/// (car_screen.wgsl).
fn car_screen_calls() -> [(&'static str, &'static str); 4] {
    [
        ("marks = ag_dial_face(in.uv * 2. - 1., par,", "marks = ag_dial_marks(in.uv * 2. - 1., par,"),
        (
            "(*g).m.emissive = vec4f((vec3f(marks.x) + red * 2. * marks.y) * lit, 0.);",
            "(*g).m.emissive = vec4f(ag_dial_light(in.uv * 2. - 1., par, marks, a, parked, d.px / 0.045), 0.);",
        ),
        (
            "(*g).m.emissive = vec4f(ag_cockpit_screen(in.uv, a, f, smoothstep(-0.05, 0.12, look.sun.y)) * glow * 2.5, 0.);",
            "(*g).m.emissive = vec4f(ag_screen_light(ag_cockpit_screen(in.uv, a, f, smoothstep(-0.05, 0.12, look.sun.y))), 0.);",
        ),
        (
            "var bind_pos = pos;",
            "var bind_pos = pos;\n    if (((tag >> 16u) & 254u) == 30u) { bind_pos = ag_nav_turn(pos, (tag >> 16u) & 255u, ag_visible[inst] & 0x0fffffffu); }",
        ),
    ]
}

/// (`--car-hud`) The car's centre screen shows the streets round it (car_screen.wgsl): the call is
/// put into the screen's picture and the code after the cars' draw source. Off, the text is as before.
fn with_car_screen(on: bool, source: String) -> String {
    const AT: &str = "    // the map:";
    if !on {
        return source;
    }
    if source.matches(AT).count() != 1 {
        eprintln!("car-hud: the cars' module has no place for the centre screen; drawn without");
        return source;
    }
    let mut out = source.replacen(AT, &format!("    if (ag_nav_ready(a.pos.xz)) {{ return ag_nav_screen(uv, f, light); }}\n{AT}"), 1);
    // (HUD) the displays' light in cd/m2 (on the lamps' units per cd/m2, `--car-lamp-master`), the
    // dials' tell-tales and the fuel and temperature needles
    let lit = out.contains("fn ag_lm_units(");
    if lit {
        for (from, to) in car_screen_calls() {
            if out.matches(from).count() == 1 {
                out = out.replacen(from, to, 1);
            } else {
                eprintln!("car-hud: the cars' module lacks {from:?}; drawn without");
            }
        }
    }
    out.push_str(crate::wgsl!("car_screen.wgsl"));
    // (without the lamps' units nothing calls the displays' light; the file still has to read)
    out.push_str(if lit { "\nfn ag_screen_unit() -> f32 { return ag_lm_units(); }\n" } else { "\nfn ag_screen_unit() -> f32 { return 1.0; }\n" });
    out
}

/// Slots past the agents' own for the centre screen's rows (car_screen.wgsl `ag_nav_row`).
const CAR_SCREEN_SLOTS: u64 = 56;

/// `vehicles` false: the people's own module. No vehicle is drawn with it (`AG_PIPE` 2), so the
/// cars' switches leave its text alone. Apple's compiler refuses some texts of the people's
/// receiver, and how people look must not hang on how cars do.
fn draw_source_of(people: bool, vehicles: bool) -> String {
    let raw = || crate::look::sf_select(crate::shader_src::live_wgsl!("agents_draw.wgsl"));
    let mut src = depth_first::position(if vehicles {
        // (`--car-wear`) the masks' code with the switch alone (car_wear.rs)
        with_car_screen(eo_data::drive_next::on("car-hud"), crate::car_windscreen::splice(crate::car_wear::source(crate::car_records::apply(raw()))))
    } else {
        crate::car_lamp_master::with_car_lamp_master(false, || crate::car_records::apply_records(raw()))
    });
    // (`--people-city-light`) declared in agents_draw.wgsl, so every module
    // that holds the draw text holds it; on, it is turned here.
    if people_city_light() {
        src = src.replacen("const SF_PEOPLE_CITY_LIGHT: bool = false;", "const SF_PEOPLE_CITY_LIGHT: bool = true;", 1);
    }
    src = crate::animal_coats::source(src, crate::animal_coats::on());
    src = crate::people_surface::draw(src, crate::people_surface::on());
    if people {
        src = src.replace("// FITTED_MATERIAL", r#"
        let code = ~a.color & 0xffffffu;
        let dist = distance(frame.cam_pos.xyz, in.world);
        let role = person_material_role(m.flags);
        if (role != 0u) {
            s.albedo = alb.rgb;
            // RESIDENT_CLOTH_DYE
            // SKIN_REAL_FRAGMENT
            // (`--people-unique`) this person's own hair colour and skin tone
            if (UNIQUE_PEOPLE && a.color != 0u) {
                if (role == 6u || role == 7u) { s.albedo = unique_hair(alb.rgb, code); }
                else if (role >= 1u && role <= 3u) { s.albedo = unique_skin(s.albedo, code); }
            }
            if (CLOSET_HAIR_BREAK && role == 6u && (m.flags & AG_FITTED_HEAD) == 0u) {
                let bands = fitted_fibres(in.uv, duvx, duvy);
                s.albedo *= bands.x;
                s.rough = clamp(s.rough - bands.y, 0.45, 1.0);
            }
            if (AG_PORTRAIT_PIGMENT && (m.flags & AG_FITTED_HEAD) != 0u && (role == 6u || role == 7u)) {
                if (role == 7u) {
                    // The thin brow and lash ribbons share the scalp swatch.
                    // A skin-facing root has no exposed sky-facing sheen.
                    s.rough = 1.0;
                    s.ao *= 0.64;
                    s.albedo *= 0.78;
                } else {
                    let bands = fitted_fibres(in.uv, duvx, duvy);
                    s.albedo *= bands.x;
                    s.rough = clamp(0.88 - bands.y, 0.73, 1.0);
                    s.ao *= 0.87;
                    fitted_axis = fitted_hair_axis(duvx, duvy, dpx, dpy, s.n);
                }
            }
        }"#);
        src = src.replace("// FITTED_SKIN_VISIBILITY", r#"
    let person_role = person_material_role(g.m.flags);
    let soft_skin = is_person && person_role >= 1u && person_role <= 3u;
    if (soft_skin) { lk_vis_wrap = 0.48; }
    let cornea = is_person && person_role == 5u;
    if (cornea) {
        // Filter the specular lobe over the projected corneal curvature.
        g.s.rough = clamp(sqrt(0.013 + 0.14 * aaa_dn), 0.115, 0.35);
    }"#);
        src = src.replace("// FITTED_HAIR_LOBES", r#"
        if (AG_PORTRAIT_PIGMENT && (g.m.flags & AG_FITTED_HEAD) != 0u) {
            let role = person_material_role(g.m.flags);
            if (role == 7u) { return vec3f(0.0); }
            if (role == 6u) {
                return fitted_hair_light(fitted_axis, v, l, nl, key, g.s.albedo);
            }
        }"#);
        src = src.replace("// FITTED_SKIN_LIGHT", r#"
    if (is_person && AG_PORTRAIT_PIGMENT && (g.m.flags & AG_FITTED_HEAD) != 0u
        && (person_role == 6u || person_role == 7u)) {
        // The opaque ribbon is an aggregate of partially occluded fibres.
        // Attenuate its broad reflection and preserve the city's fog.
        let keep = select(0.66, 0.52, person_role == 7u);
        c = vec4f(mix(look.fog_color.xyz * lk_fog_out, c.rgb, keep), c.a);
        if (!person && person_role == 6u && lk_key_vis > 0.0) {
            let l = look.key_dir.xyz;
            let key = look.key.xyz * (lk_key_vis * (1.0 - lk_fog_out));
            c = vec4f(c.rgb + fitted_hair_light(fitted_axis, g.v, l, dot(g.s.n, l), key, g.s.albedo), c.a);
        }
    } else if (soft_skin && lk_key_vis > 0.0) {
        c = vec4(skin_diffusion(c.rgb, g.s, lk_key_vis * (1.0 - lk_fog_out)), c.a);
    } else if (cornea && !fitted_eye) {
        // The tear film reflects the current environment. Direct highlights
        // still come from the shadowed key in look_light.
        let view_cos = clamp(dot(g.s.n, g.v), 0.0, 1.0);
        let fresnel = 0.021 + 0.979 * pow(1.0 - view_cos, 5.0);
        let reflected = ag_aaa_glass_env(reflect(-g.v, g.s.n), g.s.rough);
        let film = mix(reflected, look.fog_color.xyz, lk_fog_out);
        let exposed = 1.0 - 0.72*smoothstep(1.659, 1.663, in.local.y);
        c = vec4(mix(c.rgb, film, 0.30 * exposed * fresnel), c.a);
    }"#);
        if crate::people_hero::hero_features().people_wardrobe {
            src = src.replace("// RESIDENT_CLOTH_DYE", &format!(r#"
            if (role == 9u && (m.flags & {}u) != 0u && a.color != 0u) {{
                s.albedo = resident_fabric(alb.rgb, code, in.uv, in.local, dist);
            }}"#, eo_agents::M_RESIDENT_DYE));
        }
        src.push_str(&format!("\nconst AG_PORTRAIT_PIGMENT: bool = {};\n",
            crate::people_hero::hero_features().people_portrait));
        src.push_str(&format!("\nconst AG_FITTED_HEAD: u32 = {}u;\nvar<private> fitted_axis: vec3f;\n",
            eo_agents::M_HERO_HEAD));
        src = src.replace("// FITTED_SURFACE", r#"
    if (AG_PORTRAIT_PIGMENT && is_person && (g.m.flags & AG_FITTED_HEAD) != 0u) {
        let role = person_material_role(g.m.flags);
        // The fitted cornea already has its filtered wet lobe in look_light.
        // Do not add a second sky or sun after the shared visibility tests.
        fitted_eye = role == 4u || role == 5u;
        var fitted = g.s;
        ag_fitted_surface(&fitted, role, g.n, g.v, ag_dx, ag_dy, aaa_dn_x, aaa_dn_y);
        g.s = fitted;
    }"#);
        src.push_str(&city_wardrobe(crate::wgsl!("wardrobe.wgsl").to_string(), eo_agents::people_variety::on()));
        if eo_data::drive_next::on("skin-real") {
            src = specialize_skin_real(src);
        }
    }
    src
}

/// (`--people-variety`) `source` with the wardrobe's city colours in.
pub(crate) fn city_wardrobe(source: String, on: bool) -> String {
    let source = if on {
        hair_break(source.replace("CLOSET_CITY: bool = false;", "CLOSET_CITY: bool = true;"))
    } else {
        source
    };
    crate::people_surface::wardrobe(source, crate::people_surface::on())
}

/// (`--hair-break`, with `--people-variety`; off by default) the crowd's hair in
/// locks, not one smooth cap.
fn hair_break(source: String) -> String {
    let on = std::env::args().rev().find(|a| a == "--hair-break" || a == "--no-hair-break").is_some_and(|a| a == "--hair-break");
    if crate::lab::toggle_bool("hair_break", on) { source.replace("CLOSET_HAIR_BREAK: bool = false;", "CLOSET_HAIR_BREAK: bool = true;") } else { source }
}

/// (`--people-city-light`, off by default) People take the light the ground and
/// walls beside them take: no lamp, ground-bounce or station-rider light of
/// their own on top, and the far streets' lamp pools as the ground has them.
pub fn people_city_light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::args().rev().find(|a| a == "--people-city-light" || a == "--no-people-city-light").is_some_and(|a| a == "--people-city-light"));
    crate::lab::toggle_bool("people_city_light", on)
}

/// Use the cook's explicit surface roles. The fitted maps keep their pigment and
/// already encode the lips, so a generated atlas swatch must never select them.
fn specialize_skin_real(mut src: String) -> String {
    src.push_str(crate::wgsl!("agents_skin_real.wgsl"));
    src = src.replacen("// SKIN_REAL_FRAGMENT", r#"
            let footprint = max(length(dpx), length(dpy));
            if (role >= 1u && role <= 3u) {
                s = skin_real(s, in.local, footprint, orm.g);
            } else if (role == 6u) {
                s = skin_real_hair(s, in.local, footprint);
            }"#, 1);
    // the light that spreads under the skin past where a lamp reaches: on a neck, an arm and the back of
    // a hand (35 mm round), not a nose (15), whose band ran deep red over half a neck in a headlight
    src = src.replacen("PP_SKIN_MFP_MM / PP_SKIN_FEATURE_MM", "PP_SKIN_MFP_MM / 35.0", 1);
    // the player's hands keep their nails and knuckles (`ag_dg_hand`), now that they are skin
    src = src.replacen("let hand = person_class == PP_NONE &&", "let hand = (person_class == PP_NONE || person_class == PP_SKIN) &&", 1);
    src.replacen("if ((person_class == PP_SKIN || swatch) && away < 2.5)", "if ((person_class == PP_SKIN || swatch) && !hand && away < 2.5)", 1)
}

/// The generated constants agents_draw.wgsl reads (`SF_PEOPLE_SHADING`,
/// `SF_PEOPLE_BOUNCE`, `SF_PEOPLE_LAMPS`).
pub fn people_shading_wgsl() -> String {
    format!("const SF_PEOPLE_SHADING: bool = {};\nconst SF_PEOPLE_BOUNCE: bool = {};\nconst SF_PEOPLE_LAMPS: bool = {};", people_shading(), people_bounce(), people_lamps())
}

/// `--car-panels`: the cars' panels cooked taut (eo-agents
/// `vehicles::filter_panel_normals`) and their badges drawn as pressed chrome
/// emblems (agents_draw.wgsl `ag_car_badge`, role `ROLE_BADGE`), compiled into
/// the agents' pipelines made after this is set (eo-app sets it before the
/// library attaches, and cooks the library with it); off, the code is compiled
/// out, the library is cooked as before and the frame is as before.
static CAR_PANELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_car_panels(on: bool) {
    CAR_PANELS.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// (tests) `--car-panels` on this thread alone: other tests compile the same text meanwhile.
    static CAR_PANELS_SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub fn car_panels() -> bool {
    #[cfg(test)]
    if let Some(on) = CAR_PANELS_SCOPED.get() {
        return on;
    }
    CAR_PANELS.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--car-glass-master`, CM5 of Docs/CAR-MATERIALS-PLAN.md) The windows' glass by
/// position and body type (agents_draw.wgsl `// sf:CAR_GLASS+`, look.rs `CAR_GLASS`, with
/// `--car-materials`), compiled into the agents' pipelines made after this is set; off,
/// compiled out and the frame as before. The models' glass frames (group 2 binding 21,
/// eo-agents `automotive::glass::frames`) are bound with `--car-materials` either way.
static CAR_GLASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_car_glass_master(on: bool) {
    CAR_GLASS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The switch: the resident lab's toggle `car_glass_master` for the side being drawn
/// (`earth_ab --toggle car_glass_master=1`), else the process's.
pub fn car_glass_master() -> bool {
    crate::lab::toggle_bool("car_glass_master", CAR_GLASS.load(std::sync::atomic::Ordering::Relaxed))
}

/// (`--car-day-glass`) The windows by day (agents_draw.wgsl `// sf:CAR_DAY_GLASS+`, with
/// `--car-materials`): a cabin lit only by what comes in through its glass, the same at every
/// level of detail; both faces of a pane reflecting; and with `--car-sharp-reflections` a
/// window's mirror ray shown as it is, with no open sky mixed over what it met. It takes in
/// `--car-glass-master`'s panes, on or off itself. Off, the shader and the vertices are as before.
static CAR_DAY_GLASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_car_day_glass(on: bool) {
    CAR_DAY_GLASS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The switch, or the lab's toggle `car_day_glass` for the side being drawn (the shader alone:
/// the parts inside a cabin are marked when the cars load, with the switch).
pub fn car_day_glass() -> bool {
    #[cfg(test)]
    if let Some(on) = CAR_LOOK_SCOPED.get()[0] {
        return on;
    }
    crate::lab::toggle_bool("car_day_glass", CAR_DAY_GLASS.load(std::sync::atomic::Ordering::Relaxed))
}

/// (`--seated-light`) The windows' light on a person seated in a car (agents_draw.wgsl
/// `// sf:SEATED_LIGHT`), by day and night, in the people's own module and the mixed one. It is
/// not a car switch: how people look does not hang on how cars do. Off, the shader is as before.
static SEATED_LIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_seated_light(on: bool) {
    SEATED_LIGHT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn seated_light() -> bool {
    #[cfg(test)]
    if let Some(on) = SEATED_LIGHT_SCOPED.get() {
        return on;
    }
    SEATED_LIGHT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static SEATED_LIGHT_SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// (tests) `body` with `--seated-light` as given, on this thread alone.
#[cfg(test)]
pub(crate) fn with_seated_light<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SEATED_LIGHT_SCOPED.set(self.0);
        }
    }
    let _restore = Restore(SEATED_LIGHT_SCOPED.replace(Some(on)));
    body()
}

/// Whether the windows' panes are drawn by position: either switch's.
pub(crate) fn car_glass_panes() -> bool {
    car_glass_master() || car_day_glass()
}

/// (`--car-fleet-finish`) Which ordinary cars are metallic (agents_draw.wgsl
/// `// sf:CAR_FLEET_FINISH+`, with `--car-materials`): the fleet's share from the records
/// (car-paint.json `car/paint/fleet-flakes`, editable in the running game with
/// `--car-live-look`), and any car's own finish, `automotive::PaintChoice` on its `GpuAgent`.
/// Off, the shader is as before; on, a car without a finish is drawn as before by the shipped records.
static CAR_FLEET_FINISH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_car_fleet_finish(on: bool) {
    CAR_FLEET_FINISH.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The switch, or the lab's toggle `car_fleet_finish` for the side being drawn.
pub fn car_fleet_finish() -> bool {
    #[cfg(test)]
    if let Some(on) = CAR_LOOK_SCOPED.get()[1] {
        return on;
    }
    crate::lab::toggle_bool("car_fleet_finish", CAR_FLEET_FINISH.load(std::sync::atomic::Ordering::Relaxed))
}

/// (`--bus-livery`) Whether the city bus's paint schemes (eo-agents `bus_livery`) are compiled
/// in (agents_draw.wgsl `// sf:BUS_LIVERY+`, with `--car-materials`): the launch's choice, or the
/// lab's toggle `bus_livery` for the side being drawn. The toggle takes the code out and in; a
/// run launched without the switch has no schemes in its library, so there it changes no pixel.
pub fn bus_livery() -> bool {
    #[cfg(test)]
    if let Some(on) = BUS_LIVERY_SCOPED.get() {
        return on;
    }
    crate::lab::toggle_bool("bus_livery", eo_agents::bus_livery::chosen().is_some())
}

#[cfg(test)]
thread_local! {
    /// (tests) `--bus-livery` on this thread alone.
    pub(crate) static BUS_LIVERY_SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// (tests) `--car-day-glass` and `--car-fleet-finish` on this thread alone.
    pub(crate) static CAR_LOOK_SCOPED: std::cell::Cell<[Option<bool>; 2]> = const { std::cell::Cell::new([None; 2]) };
}

/// (tests) `body` with `--car-day-glass` and `--car-fleet-finish` as given.
#[cfg(test)]
pub(crate) fn with_car_look<R>(day_glass: bool, fleet_finish: bool, body: impl FnOnce() -> R) -> R {
    struct Restore([Option<bool>; 2]);
    impl Drop for Restore {
        fn drop(&mut self) {
            CAR_LOOK_SCOPED.set(self.0);
        }
    }
    let _restore = Restore(CAR_LOOK_SCOPED.replace([Some(day_glass), Some(fleet_finish)]));
    body()
}

/// (tests) Whether the agents attached from now on bind the glass frames (binding 21) with
/// `--car-materials`: on, as a run does; off, the layouts as before the switch existed.
static CAR_GLASS_FRAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_car_glass_frames(on: bool) {
    CAR_GLASS_FRAMES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// (`--car-glass-master`) Group 2 binding 21: each model's glass frame (eo-agents
/// `automotive::glass::frames`), `FRAMES_WIDE` models a row, read by agents_draw.wgsl
/// `ag_cg_frame`; None without `--car-materials` (the layouts as before).
fn car_glass_frames(d: &wgpu::Device, q: &wgpu::Queue, lib: &eo_agents::library::Library, car_materials: bool) -> Option<wgpu::TextureView> {
    use eo_agents::automotive::glass;
    if !car_materials || !CAR_GLASS_FRAMES.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let rules = glass::FrameRules::from_records().unwrap_or_else(|e| panic!("car glass records: {e:#}"));
    let mut frames = glass::frames(lib, rules);
    let wide = glass::FRAMES_WIDE as usize;
    let rows = frames.len().div_ceil(wide).max(1);
    frames.resize(rows * wide, [0.0; 4]);
    let size = wgpu::Extent3d { width: wide as u32, height: rows as u32, depth_or_array_layers: 1 };
    let tex = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("agent-car-glass-frames"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    q.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&frames),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16 * wide as u32), rows_per_image: Some(rows as u32) },
        size,
    );
    Some(tex.create_view(&Default::default()))
}

/// The vehicles' generated constants agents_draw.wgsl reads: `SF_CAR_PANELS`
/// (`--car-panels`), and (`--car-lamps`) a daytime running lamp's luminance in
/// the rig's radiance units (its intensity over its lens, from the car records:
/// `car_records::drl_cd_m2`; eo-sky `photometry::cd_m2`'s scale).
pub fn car_wgsl() -> String {
    let drl = crate::car_records::drl_cd_m2() / eo_sky::photometry::lux_per_unit();
    // (`--car-lamp-master`) the lamps' generated part, item 6 (nothing without the switch)
    format!("const SF_CAR_PANELS: bool = {};\nconst AG_CAR_DRL_DAY: f32 = {:.6};\n", car_panels() && crate::look::shader_features().car_materials, drl) + &crate::car_lamp_master::wgsl() + &crate::car_surfaces::wgsl()
}

/// The people's ground occlusion's shader, appended to the agents' colour
/// shader with `--people-contact` (default on; empty with `--no-people-contact`);
/// with `--people-capsules` the capsules' shader in its place.
pub fn people_contact_wgsl() -> String {
    crate::people_surface::contact(people_ground_wgsl(), crate::people_surface::on())
}

fn people_ground_wgsl() -> String {
    // Evaluate `// sf:INTERIOR_VOLUMES+` against `f.interior_volumes` (matching
    // `agents_city_source()` where city-only `station`/`supermarket`/`interior_pbr`
    // are cleared so `--subway-art --no-interior-volumes` strips `iv_eval` cleanly).
    let mut f = crate::look::shader_features();
    f.station = false;
    f.supermarket = false;
    f.interior_pbr = false;
    f.house_cycles_pbr = false;
    if people_capsules() {
        crate::look::with_shader_features(f, || crate::look::sf_select(crate::wgsl!("people_capsules.wgsl")))
    } else if people_contact() {
        crate::look::with_shader_features(f, || crate::look::sf_select(crate::wgsl!("people_contact.wgsl"))).replacen(
            "const PC_REACH_M: f32 = 45.0;",
            &format!("const PC_REACH_M: f32 = {:.1};", people_contact_reach_m()),
            1,
        )
    } else {
        String::new()
    }
}

/// (`--car-lamps`) A tail lamp's luminous intensity on its axis, cd: UN ECE R7
/// holds a rear position lamp to 4-17 cd, FMVSS 108 a tail lamp to 2-18 cd;
/// an LED tail lamp sits near the middle.
pub const TAIL_LAMP_CD: f64 = 8.0;
/// (`--car-lamps`) A stop lamp's, cd: UN ECE R7 60-185 cd (S1), FMVSS 108
/// 80-300 cd; on the low side of both, as a single LED lamp.
pub const STOP_LAMP_CD: f64 = 100.0;
/// (`--car-lamps`) The rear lamps' photometric field: a lobe about the body's
/// axis, wider across than up and down, as FMVSS 108 and UN ECE R7 shape a
/// tail or stop lamp's test points (a third of the axis value at 20 degrees
/// left or right; up and down the lamp is made for the following driver's
/// eye, a third to a half of the axis value at 10 degrees: two fifths here,
/// an eighth at 15, so the road a few metres behind the car, 10 to 20 degrees
/// below the lamp, takes only the lobe's edge), over the lens's own diffuse
/// emission into the whole rear half-space (an LED light guide's lens glows
/// from every side it faces). The lobe is
/// exp(-(tan h / tan H)^2 - (tan v / tan V)^2) for the angles h across and v
/// up or down; the floor is this share of the axis value times the cosine off
/// the axis. The floor is what lights the bumper and the street right behind
/// the lamp (a faint glow from the bumper, gone within a metre or two), the
/// lobe the car behind and the wet street's streak; neither has an edge.
/// Degrees, and the floor's share.
pub const REAR_LAMP_SPREAD_H_DEG: f64 = 20.0;
pub const REAR_LAMP_SPREAD_V_DEG: f64 = 10.5;
pub const REAR_LAMP_FLOOR: f64 = 0.06;
/// (`--car-lamps`) The cone the light list's record carries for a reader
/// that shapes it as a spot (none does: every one reads `sf_rear_lamp_shape`):
/// its lobe's reach. Degrees.
pub const REAR_LAMP_FULL_DEG: f64 = 5.0;
pub const REAR_LAMP_EDGE_DEG: f64 = 40.0;
// (`--car-lamps`) A daytime running lamp's intensity on its axis (UN ECE R87: 400-1200 cd)
// and its lit lens (a 30 x 2 cm LED light guide) are car records now (CM2:
// car/master/emissive `drl_cd`, `drl_lens_m2`; `car_records::drl_cd_m2`): a moving car's
// running lamps by day at their luminance (~1.2e5 cd/m^2, a bright strip in sunlight;
// agents_draw.wgsl `ag_lamp`).

/// (`--car-lamps`) A rear lamp's lit lens, m^2 (a 25 x 5 cm LED light guide).
pub const REAR_LAMP_LENS_M2: f64 = 0.0125;
/// (`--car-lamps`) A rear lamp lights the clusters out to where it gives this
/// much, lux (a sixteenth of the unlit night ground's `NIGHT_UNLIT_GROUND_LUX`).
pub const REAR_LAMP_REACH_LUX: f64 = 0.25;
/// (`--car-lamps`) The rear lamps' kind in the frame's light list (after the
/// shop windows' 4, the lamps' bounce 5 and the night track's signal lenses 6
/// and rear lamps 7, sky.rs `SIGNAL_LIGHT_KIND`, `REAR_LIGHT_KIND`: shaded as a
/// spot of its cone, its lobe widened by its lens). (Round 2 integration: 6 was
/// taken by both tracks; the vehicles track's moved to 8.)
pub const REAR_LAMP_KIND: u32 = 8;

/// (`--car-lamps`) A rear lamp's emission toward the unit direction `d` (from
/// the lamp) over its axis's (`REAR_LAMP_SPREAD_*`, `REAR_LAMP_FLOOR`), as
/// WGSL: `{prefix}_rear_lamp_shape(d, axis)`. The look's modules carry it as
/// `sf_` (look.rs `ShaderFeatures::wgsl`, every module that reads the light
/// list: the clusters, the streaks, the lit fog, the cars' far lights, the
/// contact pass), the gather as `lt_` (its streak pick).
pub fn rear_lamp_shape_fn(prefix: &str) -> String {
    let th = REAR_LAMP_SPREAD_H_DEG.to_radians().tan();
    let tv = REAR_LAMP_SPREAD_V_DEG.to_radians().tan();
    format!(
        "\n// generated by agents.rs rear_lamp_shape_fn (`--car-lamps`): a car's rear lamp's field\nfn {prefix}_rear_lamp_shape(d: vec3<f32>, axis: vec3<f32>) -> f32 {{\n    let z = dot(d, axis);\n    if (z <= 0.0) {{\n        return 0.0;\n    }}\n    let up = normalize(vec3<f32>(0.0, 1.0, 0.0) - axis * axis.y + vec3<f32>(0.0, 1e-4, 0.0));\n    let y = dot(d, up);\n    let x2 = max(1.0 - z * z - y * y, 0.0);\n    let lobe = exp(-(x2 * {:.6} + y * y * {:.6}) / max(z * z, 1e-4));\n    return max(lobe, {:?} * z);\n}}\n",
        1.0 / (th * th),
        1.0 / (tv * tv),
        REAR_LAMP_FLOOR as f32,
    )
}

/// (`--car-lamps`) The look's modules' share of it (look.rs `ShaderFeatures::wgsl`
/// appends it to every set, as the penumbra's constants: declared either way,
/// read only behind `SF_CAR_LAMPS`): the rear lamps' kind and their shape.
pub fn rear_lamp_look_wgsl() -> String {
    format!("const SF_REAR_LAMP_KIND: u32 = {REAR_LAMP_KIND}u;\n{}{}", rear_lamp_shape_fn("sf"), crate::head_lamp::wgsl())
}

/// Locked live vehicle signal & incident flag bits in `GpuAgent::flags` (coordinated with `eo-sim` / `eo-agents`).
pub const FLAG_BRAKING: u32 = 1 << 0;
pub const FLAG_STOPPED: u32 = 1 << 1;
pub const FLAG_TURN_LEFT: u32 = 1 << 2;
pub const FLAG_TURN_RIGHT: u32 = 1 << 3;
pub const FLAG_REVERSE: u32 = 1 << 4;
pub const FLAG_HEADLAMPS: u32 = 1 << 5;
pub const FLAG_FAR: u32 = 1 << 6;
pub const FLAG_CORNERING: u32 = 1 << 7;
pub const FLAG_STROBE_PHASE: u32 = 1 << 8;
pub const FLAG_STROBE_KIND_SHIFT: u32 = 9;
pub const FLAG_STROBE_KIND_MASK: u32 = 0x3 << FLAG_STROBE_KIND_SHIFT;
pub const FLAG_INCIDENT_SMOKE: u32 = 1 << 11;
pub const FLAG_INCIDENT_DEBRIS: u32 = 1 << 12;
pub const FLAG_EMERGENCY_STROBE: u32 = 1 << 13;
pub const FLAG_PARKED: u32 = 1 << 14;
pub const FLAG_HORN: u32 = 1 << 15;

/// The light gather's constants and code for the cars' rear lamps and live signals
/// (`--car-lamps`, `--car-signals`, agents_lamps.wgsl; sky.rs `cine_lamps_wgsl` appends it):
/// `LT_CAR_LAMPS` and `LT_CAR_SIGNALS` false (switches off) compile them out.
pub fn car_lamps_wgsl() -> String {
    let f = crate::look::shader_features();
    let on = f.car_lamps;
    let signals = f.car_signals;
    // the tail lamps' LED red (agents_draw.wgsl AG_CAR_LED_RED) at unit luminance, as the frame's lights carry colour
    let unit_lum = |c: [f64; 3]| {
        let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(1e-4);
        [c[0] / lum, c[1] / lum, c[2] / lum]
    };
    // (`--car-lamp-master`) the records' rear set and colour (car_lamp_master.rs, items 2 and 3)
    let rear = crate::car_lamp_master::rear(crate::car_lamp_master::Rear {
        tail_cd: TAIL_LAMP_CD,
        stop_cd: STOP_LAMP_CD,
        lens_m2: REAR_LAMP_LENS_M2,
        red: unit_lum([1.0, 0.012, 0.004]),
    });
    let red = rear.red;
    // an emergency strobe's red is not a FMVSS 108 lamp's: as before either way
    let strobe_red = unit_lum([1.0, 0.012, 0.004]);
    let blue = unit_lum([0.04, 0.24, 1.0]);
    let amber = unit_lum([1.0, 0.34, 0.01]);
    let white = unit_lum([0.92, 0.97, 1.08]);
    format!(
        "\n// generated by agents.rs car_lamps_wgsl (`--car-lamps`, `--car-signals`)\n\
const LT_CAR_LAMPS: bool = {on};\n\
const LT_CAR_SIGNALS: bool = {signals};\n\
const LT_FLAG_BRAKING: u32 = {FLAG_BRAKING}u;\n\
const LT_FLAG_STOPPED: u32 = {FLAG_STOPPED}u;\n\
const LT_FLAG_TURN_LEFT: u32 = {FLAG_TURN_LEFT}u;\n\
const LT_FLAG_TURN_RIGHT: u32 = {FLAG_TURN_RIGHT}u;\n\
const LT_FLAG_REVERSE: u32 = {FLAG_REVERSE}u;\n\
const LT_FLAG_HEADLAMPS: u32 = {FLAG_HEADLAMPS}u;\n\
const LT_FLAG_STROBE_PHASE: u32 = {FLAG_STROBE_PHASE}u;\n\
const LT_FLAG_STROBE_KIND_SHIFT: u32 = {FLAG_STROBE_KIND_SHIFT}u;\n\
const LT_FLAG_EMERGENCY_STROBE: u32 = {FLAG_EMERGENCY_STROBE}u;\n\
const LT_FLAG_PARKED: u32 = {FLAG_PARKED}u;\n\
const LT_AGENT_BLINK_ON: u32 = {}u;\n\
const LT_AGENT_IN_BORE: u32 = {}u;\n\
const LT_TAIL_LAMP_CD: f32 = {:?};\n\
const LT_STOP_LAMP_CD: f32 = {:?};\n\
const LT_LOW_BEAM_PEAK_CD: f32 = {:?};\n\
const LT_REAR_RED: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n\
const LT_STROBE_RED: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n\
const LT_STROBE_BLUE: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n\
const LT_STROBE_AMBER: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n\
const LT_STROBE_WHITE: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n\
const LT_REAR_REACH_LUX: f32 = {REAR_LAMP_REACH_LUX:?};\n\
const LT_REAR_COS_OUTER: f32 = {:.6};\n\
const LT_REAR_COS_INNER: f32 = {:.6};\n\
const LT_REAR_KIND: u32 = {REAR_LAMP_KIND}u;\n\
const LT_REAR_LENS_M2: f32 = {:?};\n\
// a body without its own lamps: above the rear axle by this, behind it by this (m)\n\
const LT_REAR_STAND_IN: vec3<f32> = vec3<f32>(0.0, 0.55, 0.95);\n\
// the light leaves this far behind the body's tail (m)\n\
const LT_REAR_OUT_M: f32 = 0.05;\n\
// a low beam's lens floor toward the street behind it (sky_light.wgsl SKY_CINE_STREAK_HEAD_LENS)\n\
const LT_HEAD_LENS_SHARE: f32 = 0.06;\n{}{}",
        eo_agents::AGENT_BLINK_ON,
        eo_agents::AGENT_IN_BORE,
        rear.tail_cd,
        rear.stop_cd,
        eo_sky::photometry::LOW_BEAM_PEAK_CD,
        red[0], red[1], red[2],
        strobe_red[0], strobe_red[1], strobe_red[2],
        blue[0], blue[1], blue[2],
        amber[0], amber[1], amber[2],
        white[0], white[1], white[2],
        REAR_LAMP_EDGE_DEG.to_radians().cos(),
        REAR_LAMP_FULL_DEG.to_radians().cos(),
        rear.lens_m2,
        rear_lamp_shape_fn("lt"),
        // (`--car-lamp-master`, item 9) the turn, hazard and reversing lights from the records
        crate::car_lamp_master::signal_lights_wgsl(crate::wgsl!("agents_lamps.wgsl"))
    )
}

/// The city's shader source the agents' module is made on: the full set but the
/// single probe's lookups. The sun's penumbra (`--soft-shadows`, look.rs
/// `shadow_wgsl` `LK_SHADOW_SOFT`) is looked up once at the top of the agents'
/// fragment (`LK_SUN_PRE`, agents_draw.wgsl `ag_shade`), not inside look_light's
/// key branch: there, with the cars' materials, Apple's compiler aborted the
/// agents' opaque pipeline (XPC_ERROR_CONNECTION_INTERRUPTED: an LLVM fatal
/// error in MTLCompilerService's instruction emission). r2i2 bisect on the
/// round's switch set: not its size (fewer taps, no loads, no filter all
/// failed); the same lookup hoisted out of that divergent branch builds, and a
/// divergent test put back round it (the sub-pixel skip) failed again, so the
/// agents' module keeps the penumbra's branch uniform. The occluder light
/// (`--occluder-light`): the cars and people take what hides the sky as the
/// city does, but the street's own sky from the volume they read at the point
/// itself (`AMB_OL_STREET` off, ambient.wgsl `amb_sample`), not from the
/// separate reads under it (`amb_sample_ground`), with which the opaque
/// pipeline aborted Apple's compiler with the cars' materials (r2i1, r2i2, its
/// reads hoisted too), and with the walls' or a deck's exitance worked out per
/// pixel in any shape tried (r2i3): what hides the sky is lit by a stand-in set
/// first thing in the fragment (`AMB_OL_PRE`, ambient.wgsl `amb_ol_pre`: the
/// ground lobe x eo-look `occluder::AGENTS_OCCLUDER`), the rest of the model as
/// the city's. Until r2i3 they kept the whole stand-in (the occluder light
/// compiled out: the full ground lobe below them, the sunlit street's bounce
/// under a deck), brighter than a deck's shade round them.
pub(crate) fn agents_city_source() -> String {
    agents_city_source_for(crate::look::shader_features().interior_volumes, false)
}

/// A smaller specialization of the same agent and city shaders. Keep
/// geometry, rigging, the material buffers and the lighting bind layout.
/// The city and the rest of the frame keep their selected features.
pub(crate) fn compact_agent_source(people: bool, cars_only: bool) -> String {
    use crate::look::{ShaderFeatures, ShadowLevels, with_shader_features};
    with_shader_features(ShaderFeatures::NONE, || {
        let mut src = [
            crate::look::agent_shader_source(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false),
            "const SF_PEOPLE_SHADING: bool = false;\nconst SF_PEOPLE_BOUNCE: bool = false;\nconst SF_PEOPLE_LAMPS: bool = false;".to_owned(),
            car_wgsl(),
            crate::wgsl!("agents_types.wgsl").to_string(),
            crate::shader_src::live_wgsl!("agents_common.wgsl").to_string(),
            // A play library includes the rail network even far from a station.
            // Keep its geometry and rigging, but use ordinary agent materials
            // so the platform, saloon and display branches stay out of Metal IR.
            rail_variant(draw_source(people && !cars_only), false),
            crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
        ].join("\n");
        if cars_only {
            src = src.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
        }
        crate::car_wear::module(src)
    })
}

/// Glass needs the colour pass's exact coverage, including UV cutouts and
/// damage. Keep it on the ordinary material layout for depth. A lookup in
/// the shared city atlas reads the feedback table even without a vote.
pub(crate) fn film_depth_source(draw: impl FnOnce() -> String) -> Option<String> {
    use crate::pbr_pipeline::{BIT_VIRTUAL_TEXTURES, mask, with_mask};
    crate::virtual_texture::shared_city().then(|| with_mask(mask() & !BIT_VIRTUAL_TEXTURES, draw))
}

#[cfg(test)]
pub(crate) fn physical_materials_test_source() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}",
        agents_city_source(),
        people_shading_wgsl(),
        car_wgsl(),
        crate::wgsl!("agents_types.wgsl"),
        crate::wgsl!("agents_common.wgsl"),
        rail_variant(draw_source(false), true),
        crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
    )
}

fn agents_city_source_for(with_interior_volumes: bool, strip_car_features: bool) -> String {
    let f = crate::look::shader_features();
    // Building-only `// sf:AAA_BUILDINGS+` blocks in `look_light.wgsl` (roof roughness,
    // skyline-field shadows/reflections, facade bounce) never apply to vehicles or people;
    // stripping them keeps `agent-opaque` below Apple Metal's MTLCompilerService IR limit
    // under `--play` (`--quality high --structures --tunnels --car-finish`) while buildings,
    // skyline, and HLOD keep full `AAA_ALL`.
    let mut ag_f = f;
    ag_f.interior_volumes = with_interior_volumes;
    if strip_car_features {
        ag_f.car_materials = false;
        ag_f.car_reflections = false;
        ag_f.car_lamps = false;
        ag_f.car_wet = false;
        ag_f.car_finish = false;
        ag_f.car_signals = false;
    }
    ag_f.aaa_buildings = 0;
    ag_f.unified_reflect = false;
    ag_f.window_sunlight = false;
    ag_f.street_pbr = false;
    ag_f.street = 0;
    ag_f.structure_weather = false;
    ag_f.street_life = false;
    ag_f.facade_clutter = false;
    ag_f.shop_light = false;
    ag_f.facade_glass = false;
    ag_f.far_facades = false;
    ag_f.facade_weather = false;
    ag_f.canyon_glass = false;
    ag_f.office_floors = false;
    ag_f.room_depth = false;
    ag_f.lit_rooms = false;
    ag_f.house = false;
    ag_f.seabed = false;
    ag_f.cove_sediment = false;
    ag_f.station = false;
    ag_f.park_materials = false;
    ag_f.park_margins = false;
    ag_f.park_aerial_ground = false;
    ag_f.park_upper_track = false;
    ag_f.park_upper_wear = false;
    ag_f.park_turf_fibres = false;
    ag_f.park_aaa = false;
    // Direct UV0 maps belong to registered hero/park/market materials, never to a car or a person.
    ag_f.uv0_maps = false;
    ag_f.supermarket = false;
    ag_f.interior_pbr = false;
    ag_f.house_cycles_pbr = false;
    ag_f.escalators = false;
    ag_f.lift_car = false;
    ag_f.far_city = false;
    ag_f.far_relief = false;
    ag_f.facade_patina = false;
    ag_f.window_depth = false;
    ag_f.window_glass = false;
    ag_f.hybrid_rooms = false;
    ag_f.glass_rt = false;
    // Keep the base module free of city-only outputs. The vehicle receiver
    // specializes this same source after the city branches have been folded,
    // keeping the people, glass and fallback pipelines within Metal's IR limit.
    // Resolve the previous-frame producer contract before removing the
    // agent module's own ray declarations. The AO receiver still reads
    // the combined view's light field and producer extent.
    let forward_phase = f.lf_phase_correct_active();
    ag_f.rt_gi = false;
    ag_f.rt_reflect = false;
    ag_f.path_trace = false;
    ag_f.restir_di = false;
    ag_f.sharc = false;
    ag_f.restir_gi = false;
    ag_f.pt_specular = false;
    ag_f.pt_reference = false;
    ag_f.rt_refine = false;
    ag_f.rt_shadows = false;
    // The shared object shader selector applies the Metal sun-page limit
    // to agents and rocks before specializing their material code.
    ag_f.rt_contact = false;
    ag_f.turf_sward = false;
    ag_f.natural_ground = false;
    ag_f.nature = 0;
    ag_f.grime = false;
    ag_f.air_lens = false;
    ag_f.cinematic_shaders = false;
    ag_f.game_cinematic = false;
    ag_f.dof = false;
    ag_f.motion_blur = false;
    ag_f.bloom_karis = false;
    ag_f.taa_polish = false;
    ag_f.rcas = false;
    ag_f.auto_exposure_v2 = false;
    ag_f.photo_mode = false;
    ag_f.wire_light = false;
    let heavy_extra = f.tunnels || f.interior_volumes || (f.car_finish && (f.car_signals || f.garage_lights));
    let metal_ir_guard = (f.car_finish || f.car_signals || f.garage_lights || (with_interior_volumes && (people_shading() || people_bounce() || people_lamps()))) && heavy_extra;
    let ambient = if ((f.car_finish && (f.car_signals || f.garage_lights || f.interior_volumes))
        || (with_interior_volumes && (people_shading() || people_bounce() || people_lamps())))
        && heavy_extra
    {
        crate::ambient::ShaderLevels::Plane
    } else {
        crate::ambient::ShaderLevels::Full
    };
    let shadows = if (f.car_signals
        || f.garage_lights
        || (f.car_finish && f.interior_volumes)
        || (with_interior_volumes && (people_shading() || people_bounce() || people_lamps())))
        && heavy_extra
    {
        crate::look::ShadowLevels::Near
    } else {
        crate::look::ShadowLevels::Full
    };
    let mut src = crate::look::with_shader_features(ag_f, || {
        crate::look::agent_shader_source(ambient, shadows, forward_phase)
    });
    // (`--car-paint-master`, CM4) the paint's lobes in the cars' copy of the light alone
    if car_paint::cars_light(&f, strip_car_features) {
        src = car_paint::splice(src);
    }
    // Keep `SF_INTERIOR_VOLUMES` & `iv_eval` available for people (`people_contact.wgsl`,
    // `people_capsules.wgsl`, `agent-opaque-people`) whenever `with_interior_volumes` is true,
    // while cars (`AG_PIPE = 1u`, `with_interior_volumes = false`) omit the `iv_eval` loop
    // so `agent-opaque` stays strictly below Apple AGX's MTLCompilerService IR limit.
    if with_interior_volumes {
        src = src.replacen("const SF_INTERIOR_VOLUMES: bool = false;", "const SF_INTERIOR_VOLUMES: bool = true;", 1);
        if !src.contains("fn iv_eval(") {
            src.push('\n');
            src.push_str(&crate::interior_volumes::WGSL);
        }
    }
    if metal_ir_guard {
        // (round 2 integration + Phase 4A) the cars' finish (`--car-finish`) or live
        // signals (`--car-signals`) with the bores (`--tunnels`) and the light track's
        // agents' code (the penumbra looked up first, the occluder light, far shadow
        // horizon rings past 160 m) was more than Apple's compiler takes (agent-opaque,
        // XPC_ERROR_CONNECTION_INTERRUPTED, deterministic): there the cars and people
        // keep full 3-cascade near shadows (`ShadowLevels::Near`), the tent and the
        // occluder light's stand-in (the city keeps all of them), and leave `SF_AAA_BRDF` /
        // `SF_AAA_CLOUD_REFL` off in `agents_draw.wgsl`.
        return src
            .replacen("const LK_SHADOW_SOFT: bool = true;", "const LK_SHADOW_SOFT: bool = false;", 1)
            .replacen("const SF_OCCLUDER_LIGHT: bool = true;", "const SF_OCCLUDER_LIGHT: bool = false;", 1)
            .replacen("const GL_ENCLOSURE: bool = true;", "const GL_ENCLOSURE: bool = false;", 1)
            .replacen("const GL_ENCLOSURE_EYE: bool = false;", "const GL_ENCLOSURE_EYE: bool = true;", 1);
    }
    if f.aaa_buildings & crate::look::AAA_BRDF != 0 {
        src = src.replacen("const SF_AAA_BRDF: bool = false;", "const SF_AAA_BRDF: bool = true;", 1);
    }
    if f.aaa_buildings & crate::look::AAA_CLOUD_REFL != 0 {
        src = src.replacen("const SF_AAA_CLOUD_REFL: bool = false;", "const SF_AAA_CLOUD_REFL: bool = true;", 1);
    }
    if f.unified_reflect {
        src = src.replacen("const SF_UNIFIED_REFLECT: bool = false;", "const SF_UNIFIED_REFLECT: bool = true;", 1);
    }
    if f.soft_shadows {
        src = src.replacen("const LK_SUN_PRE: bool = false;", "const LK_SUN_PRE: bool = true;", 1);
    }
    if f.occluder_light {
        src = src.replacen("const AMB_OL_STREET: bool = true;", "const AMB_OL_STREET: bool = false;", 1).replacen("const AMB_OL_PRE: bool = false;", "const AMB_OL_PRE: bool = true;", 1);
    }
    src
}

/// Distance tiers and caps (`HERO_OVERLAY` / the crowd's bands and budget), metres.
#[derive(Clone, Copy, Debug)]
pub struct Tiers {
    pub veh_radius: [f32; 4],
    pub veh_cap: [u32; 4],
    pub ped_radius: [f32; 4],
    pub ped_cap: [u32; 4],
    /// Creatures (eo-agents `CLASS_CREATURE`): the tiers' radii for a body of
    /// the reference radius (agents_types.wgsl `AG_CRE_REF_R`, 0.2 m: a pigeon;
    /// a larger body keeps each tier further out in proportion) and their caps.
    pub cre_radius: [f32; 4],
    pub cre_cap: [u32; 4],
}

impl Tiers {
    /// The JS values: vehicles LOD0 within `nearRadius` (22 m, at most
    /// `nearMax` 2), LOD1 within `radius` (60 m, at most `max` 10), LOD2 (no
    /// cap here: the JS draws the bodies past its 40 overlay slots as the
    /// procedural lofted fleet, which is not ported) to 160 m, the box to 400 m;
    /// hero tier within 6 m (`civilianTierForDistance`), near (skinned
    /// band) within 34 m and the hero + near tiers at most `CROWD_BUDGET.skinned`
    /// 24, mid (instanced band) within 145 m at most 104, far within 240 m at most 320.
    pub fn from_js(js: &eo_agents::catalog::AgentsJs) -> Self {
        let h = js.hero_overlay;
        let c = &js.crowd;
        Tiers {
            veh_radius: [h.near_radius as f32, h.radius as f32, 160.0, 400.0],
            veh_cap: [h.near_max, h.max, u32::MAX / 2, u32::MAX / 2],
            ped_radius: [6.0, c.band_distances.skinned as f32, c.band_distances.instanced as f32, c.band_distances.far as f32],
            ped_cap: [c.budget.skinned, c.budget.skinned, c.budget.instanced, c.budget.far],
            cre_radius: CREATURE_RADIUS,
            cre_cap: CREATURE_CAP,
        }
    }

    /// The vehicle tiers under `--car-detail LEVEL` (0: as `from_js`, the
    /// browser build's overlay budget of 2 full bodies and 10 LOD 1 bodies).
    /// The JS caps were set for a browser's draw budget; the native renderer
    /// draws the agents with one multi-draw per list, so the nearest cars can
    /// keep their full body further out and more of them at once. Level 1:
    /// LOD 0 within 30 m (at most 6), LOD 1 within 90 m (at most 24), LOD 2 to
    /// 220 m, the far body to 400 m; level 2: 40 m (12), 120 m (40), 260 m,
    /// 400 m. The far slot is the simplified body (eo-agents `far_body`) the
    /// library cooks under the same switch. People are as before.
    pub fn with_car_detail(self, level: u8) -> Self {
        let (veh_radius, near) = match level {
            0 => return self,
            1 => ([30.0, 90.0, 220.0, 400.0], [6, 24]),
            _ => ([40.0, 120.0, 260.0, 400.0], [12, 40]),
        };
        Tiers { veh_radius, veh_cap: [near[0], near[1], u32::MAX / 2, u32::MAX / 2], ..self }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AgParams {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    counts: [u32; 4],
    veh_radius: [f32; 4],
    veh_cap: [u32; 4],
    ped_radius: [f32; 4],
    ped_cap: [u32; 4],
    clip_frames: [u32; 4],
    clip_base: [u32; 4],
    lamp_tail: [f32; 4],
    lamp_head: [f32; 4],
    lamp_misc: [f32; 4],
    /// x the views a cull dispatch serves (bit 0 camera, bits 1..3 cascades).
    misc: [u32; 4],
    /// the camera's view-projection (the pyramid test).
    view_proj: [[f32; 4]; 4],
    cre_radius: [f32; 4],
    cre_cap: [u32; 4],
    /// (`--bus-sign`) the sign's glyphs (`pack_bus_sign`), word 19 the bus's model + 1; all 0 without it.
    sign: [[u32; 4]; 5],
}

/// draw.wgsl's `Frame`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AgFrame {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    copy_step: [f32; 4],
}

/// Previous-frame per-agent pose uploaded for `sky_velocity.wgsl` (`--taa-polish` / `--motion-blur`).
/// Matches `struct AgPrevAgent` in `sky_velocity.wgsl` (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, Debug)]
struct AgPrevAgent {
    pos: [f32; 3],
    valid: u32,
    rot: [f32; 4],
    anim: f32,
    steer: f32,
    clip_phase: f32,
    clip: u32,
    speed: f32,
    scale: f32,
    /// Zero for a valid live pose, u32::MAX for rigid-body motion.
    prev_live_base: u32,
    _pad: u32,
}
const _: () = assert!(std::mem::size_of::<AgPrevAgent>() == 64);

impl AgPrevAgent {
    fn from_agent(a: &GpuAgent) -> Self {
        Self {
            pos: a.pos,
            valid: 1,
            rot: a.rot,
            anim: a.anim,
            steer: a.steer,
            clip_phase: a.clip_phase,
            clip: a.clip,
            speed: a.speed,
            scale: a.scale,
            prev_live_base: u32::MAX,
            _pad: 0,
        }
    }
}

/// Preserve the previous live pose regardless of upload order and stop
/// emitting residual limb motion on held frames.
#[derive(Default)]
struct LivePaletteHistory {
    cur_hero: Vec<[f32; 4]>,
    prev_hero: Vec<[f32; 4]>,
    hero_valid: bool,
    hero_uploaded_this_frame: bool,
}

impl LivePaletteHistory {
    fn record_hero(&mut self, rows: &[[f32; 4]]) -> &[[f32; 4]] {
        // (a second upload before a frame is drawn: the previous pose stays the drawn one)
        if self.hero_uploaded_this_frame {
            self.cur_hero.clear();
            self.cur_hero.extend_from_slice(rows);
            return &self.prev_hero;
        }
        if self.cur_hero.is_empty() {
            // Frame 0: mirror current pose into prev so newly spawned player emits zero limb smear.
            self.prev_hero.clear();
            self.prev_hero.extend_from_slice(rows);
        } else {
            self.prev_hero.clear();
            self.prev_hero.extend_from_slice(&self.cur_hero);
        }
        self.cur_hero.clear();
        self.cur_hero.extend_from_slice(rows);
        self.hero_valid = true;
        self.hero_uploaded_this_frame = true;
        &self.prev_hero
    }

    /// Return true when a held pose must be copied into the previous buffer.
    fn sync_held(&mut self) -> bool {
        let mut hero_dirty = false;
        if !self.hero_uploaded_this_frame && !self.cur_hero.is_empty() && self.prev_hero != self.cur_hero {
            self.prev_hero.clear();
            self.prev_hero.extend_from_slice(&self.cur_hero);
            hero_dirty = true;
        }
        self.hero_uploaded_this_frame = false;
        hero_dirty
    }
}

/// Tracks previous-frame agent poses across reorders, spawns, and despawns using an O(1)
/// same-index fast path plus an 8 m XZ spatial hash fallback keyed by `(model, cell_x, cell_z)`.
#[derive(Default)]
struct PrevAgentTracker {
    /// The agents of the last frame drawn: what a motion vector is measured from, however
    /// many times the list is uploaded before the next one.
    prev: Vec<GpuAgent>,
    /// The newest upload; `frame_drawn` makes it `prev`.
    next: Vec<GpuAgent>,
    pending: bool,
    out: Vec<AgPrevAgent>,
    claimed: Vec<bool>,
    grid: std::collections::HashMap<(u32, i32, i32), Vec<usize>>,
}

impl PrevAgentTracker {
    const CELL_M: f32 = 8.0;

    fn cell(p: [f32; 3]) -> (i32, i32) {
        ((p[0] / Self::CELL_M).floor() as i32, (p[2] / Self::CELL_M).floor() as i32)
    }

    fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        dx * dx + dy * dy + dz * dz
    }

    fn compatible(cur: &GpuAgent, prev: &GpuAgent, models: &[(bool, bool)]) -> Option<f32> {
        if cur.model != prev.model {
            return None;
        }
        // The driver's bore tag belongs to illumination, not painted identity.
        // Other vehicles and the player's fading body retain exact alpha checks.
        if cur.color != prev.color {
            if !models.get(cur.model as usize).is_some_and(|m| m.0)
                || cur.flags & prev.flags & eo_agents::AGENT_PLAYER == 0 {
                return None;
            }
            let paint = |a: &GpuAgent| {
                if a.flags & eo_agents::AGENT_IN_BORE != 0
                    && eo_agents::feed::vehicle_lamp_flags(a.flags, a.color) & crate::lamp_beams::DRIVEN != 0
                {
                    a.color | 0xff00_0000
                } else {
                    a.color
                }
            };
            if paint(cur) != paint(prev) { return None; }
        }
        if (cur.scale - prev.scale).abs() > 0.15 * cur.scale.max(0.1) {
            return None;
        }
        let max_step = (cur.speed.max(prev.speed) * 0.25 + 2.5).min(12.0);
        let d2 = Self::dist_sq(cur.pos, prev.pos);
        (d2 <= max_step * max_step).then_some(d2)
    }

    #[cfg(test)]
    fn update(&mut self, cur: &[GpuAgent]) -> &mut [AgPrevAgent] {
        self.update_with_models(cur, &[])
    }

    fn update_with_models(&mut self, cur: &[GpuAgent], models: &[(bool, bool)]) -> &mut [AgPrevAgent] {
        let n = cur.len();
        self.out.clear();
        self.out.resize(n, AgPrevAgent::default());
        self.next.clear();
        self.next.extend_from_slice(cur);
        self.pending = true;
        if self.prev.is_empty() || n == 0 {
            // nothing to move from: the first list, or one retired
            self.prev.clear();
            self.prev.extend_from_slice(cur);
            return &mut self.out;
        }
        self.claimed.clear();
        self.claimed.resize(self.prev.len(), false);
        let mut any_miss = false;
        for (i, a) in cur.iter().enumerate() {
            if let Some(p) = self.prev.get(i) {
                if !self.claimed[i] && Self::compatible(a, p, models).is_some() {
                    self.claimed[i] = true;
                    self.out[i] = AgPrevAgent::from_agent(p);
                    continue;
                }
            }
            any_miss = true;
        }
        if any_miss {
            for bucket in self.grid.values_mut() {
                bucket.clear();
            }
            for (pi, p) in self.prev.iter().enumerate() {
                if self.claimed[pi] {
                    continue;
                }
                let (cx, cz) = Self::cell(p.pos);
                self.grid.entry((p.model, cx, cz)).or_default().push(pi);
            }
            for (i, a) in cur.iter().enumerate() {
                if self.out[i].valid != 0 {
                    continue;
                }
                let (cx, cz) = Self::cell(a.pos);
                let mut best: Option<(f32, usize)> = None;
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        let Some(bucket) = self.grid.get(&(a.model, cx + dx, cz + dz)) else { continue };
                        for &pi in bucket {
                            if self.claimed[pi] {
                                continue;
                            }
                            if let Some(d2) = Self::compatible(a, &self.prev[pi], models) {
                                if best.is_none_or(|(bd, _)| d2 < bd) {
                                    best = Some((d2, pi));
                                }
                            }
                        }
                    }
                }
                if let Some((_, pi)) = best {
                    self.claimed[pi] = true;
                    self.out[i] = AgPrevAgent::from_agent(&self.prev[pi]);
                }
            }
        }
        &mut self.out
    }

    /// Once a drawn frame.
    fn frame_drawn(&mut self) {
        if std::mem::take(&mut self.pending) {
            std::mem::swap(&mut self.prev, &mut self.next);
        }
    }
}

/// (`--car-rt`) What the cars' traced pipelines are made from (`AgentsGpu::enable_car_rt`):
/// the cars' module source and the agents' groups 0, 1 and 2; with `--car-rt-maps` group 2
/// carries the cars' maps (bindings 6-8: agents_rt_maps.wgsl), with its bind group and the maps.
struct CarRtInit {
    cars: String,
    /// (`--car-split`) the glass list's own module source (`cars` is then the opaque list's).
    glass: Option<String>,
    layouts: [wgpu::BindGroupLayout; 3],
    maps: Option<CarRtMaps>,
}

/// (`--car-rt-maps`) The cars' group 2 with their maps, and the maps.
struct CarRtMaps {
    data_bg: wgpu::BindGroup,
    probes: car_rt_maps::CarProbes,
}

/// Forward cars use their traced opaque pipeline when the receiver cannot own
/// the mapped paint. The glass pass always needs its own pipeline.
struct CarRtDraws<T> {
    receiver: bool,
    opaque: Option<T>,
    glass: Option<T>,
}

impl<T> CarRtDraws<T> {
    fn build(mapped: bool, receiver: bool, opaque: impl FnOnce() -> Option<T>, glass: impl FnOnce() -> Option<T>) -> Option<Self> {
        let receiver = mapped && receiver;
        let opaque = if receiver { None } else { opaque() };
        let glass = glass();
        (opaque.is_some() || glass.is_some()).then_some(Self { receiver, opaque, glass })
    }

    fn ready(&self) -> bool {
        (self.receiver || self.opaque.is_some()) && self.glass.is_some()
    }
}

#[test]
fn car_rt_receiver_owns_mapped_paint_only() {
    let mapped = CarRtDraws::build(true, true, || panic!("the receiver already draws paint"), || Some("glass")).unwrap();
    assert!(mapped.ready());
    assert_eq!(mapped.opaque, None);
    assert_eq!(mapped.glass, Some("glass"));
    assert!(CarRtDraws::<()>::build(true, true, || panic!("redundant forward pipeline"), || None).is_none());

    // Forward-only mapped cars, per-pixel workshop cars and the per-pixel
    // control all retain both pipelines, even with a receiver installed.
    for (maps, receiver) in [(true, false), (false, false), (false, true)] {
        let direct = CarRtDraws::build(maps, receiver, || Some("paint"), || Some("glass")).unwrap();
        assert!(direct.ready());
        assert_eq!(direct.opaque, Some("paint"));
        assert_eq!(direct.glass, Some("glass"));
    }
}

#[test]
fn car_rt_forward_and_glass_refusals_are_independent() {
    for mapped in [false, true] {
        let only_glass = CarRtDraws::build(mapped, false, || None, || Some("glass")).unwrap();
        assert!(!only_glass.ready());
        assert_eq!(only_glass.opaque, None);
        assert_eq!(only_glass.glass, Some("glass"));
        let only_paint = CarRtDraws::build(mapped, false, || Some("paint"), || None).unwrap();
        assert!(!only_paint.ready());
        assert_eq!(only_paint.opaque, Some("paint"));
        assert_eq!(only_paint.glass, None);
        assert!(CarRtDraws::<()>::build(mapped, false, || None, || None).is_none());
    }
}

// A failed specialization must leave other draws and their bindings usable.
// Live rebuilds already own an outer error scope for the whole replacement.
fn car_rt_part<T>(device: &wgpu::Device, scoped: bool, name: &str, make: impl FnOnce() -> T) -> Option<T> {
    if !scoped { return Some(make()); }
    crate::pipeline_threads::checked(device, || Ok(make()))
        .map_err(|e| eprintln!("car-rt: {name} unavailable: {e:#}")).ok()
}

/// (`--car-rt`) The cars' traced draws and (`--car-rt-maps`) the maps' compute pipeline.
struct CarRtPipes {
    draw: CarRtDraws<wgpu::RenderPipeline>,
    maps: Option<wgpu::ComputePipeline>,
    /// (`--car-sharp-reflections`) the glass with a ray a pixel on the windows; it needs group 3.
    glass_rays: Option<wgpu::RenderPipeline>,
}

/// Every pipeline the agents draw a frame with that their WGSL makes (the draw module and the
/// cars' source the traced cars and bores are made from with them), built together: at start
/// and, in the resident lab, again from the shader sources in force (`AgentsGpu::lab_draws_build`).
pub(crate) struct LabAgentDraws {
    module: wgpu::ShaderModule,
    film_module: Option<wgpu::ShaderModule>,
    cars_src: Option<String>,
    /// (`--car-split`) the glass list's own module source (`cars_src` is then the opaque list's).
    cars_glass_src: Option<String>,
    opaque: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    receiver: Option<wgpu::RenderPipeline>,
    /// (`--agent-shaders-by-kind`) the car receiver compiled for its draws' bodies
    receiver_by_kind: Option<by_kind::Pair>,
    people_receiver: Option<people_receiver::Receiver>,
    people_pipes: Option<(u32, wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    split_alt: Option<SplitAlt>,
    solid_depth: Option<wgpu::RenderPipeline>,
    receiver_depth: Option<wgpu::RenderPipeline>,
    contact: Option<crate::agents_contact::Contact>,
    velocity: Option<wgpu::RenderPipeline>,
    velocity_glass: Option<wgpu::RenderPipeline>,
    people_contact: Option<wgpu::RenderPipeline>,
    shadow: wgpu::RenderPipeline,
    shadow_sloped: wgpu::RenderPipeline,
    cull: [wgpu::ComputePipeline; 5],
    cull_c: [wgpu::ComputePipeline; 3],
    /// (lab only) the bores' and the traced cars' pipelines, when the running agents have them.
    bore: Option<[wgpu::RenderPipeline; 2]>,
    car_rt: Option<CarRtPipes>,
    /// (lab only) the hero people's pipelines, when the agents have them.
    hero: Option<crate::people_hero::HeroPipes>,
}

/// (the resident lab) The agents' draw builder, kept: the variant the renderer ended up with
/// (compact lighting after a Metal interrupt), the shader features it was built under, and the
/// builder (`compact`, `scoped`: catch the opaque pair's errors itself, as at start).
type LabAgentBuild = (bool, crate::look::ShaderFeatures, Box<dyn Fn(bool, bool) -> Result<LabAgentDraws> + Send + Sync>);

// The glass list keeps the opaque list's mesh indices. The cull writes zero
// instances for every mesh without glass, so its empty suffix never needs a
// draw, even on frames where every agent is visible.
fn glass_draw_end(meshes: &[eo_agents::GpuMesh]) -> u32 {
    meshes.iter().rposition(|m| m.glass_count != 0).map_or(0, |i| (i + 1) as u32)
}

/// Asset identities from the library used to build the current GPU buffers.
/// These describe registration. Which mesh was uploaded is a per-frame decision.
pub struct PortraitRegistration {
    pub name: String,
    pub hair: Option<eo_agents::PortraitHair>,
    pub speech_rig: bool,
    pub near_mesh: Option<u32>,
    pub manifest_sha256: String,
    pub fit_sha256: Option<String>,
    pub stature_m: Option<f32>,
    pub model: u32,
    pub base_vertex: u32,
    pub vertices: u32,
    pub trace_skin_vertices: [Option<u32>; 2],
}

pub struct AgentsGpu {
    pub(crate) software_vehicles: crate::ambient::VehicleFeed,
    pub(crate) preview_variant: (bool, bool),
    enabled: AtomicBool,
    active: AtomicBool,
    sampled_car_slots: std::sync::OnceLock<AtomicU32>,
    sampled_people_slots: std::sync::OnceLock<[AtomicU32; 2]>,
    count: AtomicU32,
    pub mesh_count: u32,
    glass_end: u32,
    pub model_count: u32,
    /// (`--muni-livery`) the city bus's model index + 1 (`AgParams::cam.w`); 0 without the switch.
    pub muni_model: u32,
    /// (`--bus-sign`) the sign's words with the bus's model + 1 in word 19; all 0 without the switch.
    pub bus_sign: [u32; 20],
    tiers: Tiers,
    clip_frames: [u32; 4],
    clip_base: [u32; 4],
    lamps: ([f32; 4], [f32; 4], f32),
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    agents: wgpu::Buffer,
    pub(crate) reference_pose: crate::rt_scene::fixed_reference::PoseInputs,
    primary_capture: PrimaryCapture,
    bones: wgpu::Buffer,
    hero_palette_offset: Option<u64>,
    hero_palette_bytes: u64,
    hero_player_model: Option<u32>,
    hero_player_joints: u32,
    params: wgpu::Buffer,
    frame: wgpu::Buffer,
    counts: wgpu::Buffer,
    hist: wgpu::Buffer,
    cmds: wgpu::Buffer,
    stats: wgpu::Buffer,
    player_probe: Option<crate::rt_match::player::Probe>,
    camera_scatter: Option<wgpu::Buffer>,
    #[cfg(test)]
    pub(crate) test_visible: wgpu::Buffer,
    cull_bg: wgpu::BindGroup,
    page_cull: Option<page_cull::PeopleCull>,
    camera_spans: Option<page_cull::CameraCull>,
    cull: [wgpu::ComputePipeline; 5],
    /// the camera view's cull after the pyramid (assign, offsets, scatter)
    /// with its own parameters (`params_c`: the camera view only).
    params_c: wgpu::Buffer,
    cull_bg_c: wgpu::BindGroup,
    cull_c: [wgpu::ComputePipeline; 3],
    camera_late: AtomicBool,
    draw_bg: wgpu::BindGroup,
    draw_parts: crate::props::DrawParts,
    /// (materials_live.rs) What `draw_parts.materials` holds of the records a game can edit.
    live_materials: std::sync::Mutex<crate::materials_live::LiveMaterials>,
    draw_bg_cc0: std::sync::OnceLock<wgpu::BindGroup>,
    cc0_run: AtomicU32,
    data_bg: wgpu::BindGroup,
    view_bg: wgpu::BindGroup,
    shadow_atlas: Option<wgpu::BindGroup>,
    opaque: wgpu::RenderPipeline,
    /// Vehicle prefix, followed optionally by proven opaque person ranges.
    receiver: Option<wgpu::RenderPipeline>,
    receiver_by_kind: Option<by_kind::Pair>,
    people_receiver: Option<people_receiver::Receiver>,
    glass: wgpu::RenderPipeline,
    /// (`--car-finish`) the people's own opaque and glass pipelines and the
    /// first of their meshes (`person_mesh_split`): the cars' (`opaque`,
    /// `glass`, `AG_PIPE` 1) and the people's (`AG_PIPE` 2) each compiled
    /// without the other's code, the two ranges of the one command list drawn
    /// one after the other. None (the switch off, or a library without people):
    /// `opaque` and `glass` draw every mesh, as before.
    people_pipes: Option<(u32, wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    /// (perf lab `agent_split` 1, built only under `EO_LAB_DIR`) the split pipelines for a
    /// library whose split the dog's ground marks broke.
    split_alt: Option<SplitAlt>,
    /// (`agent_solid`) The depth, a hair behind the surface (`SOLID_DEPTH_BIAS`), of the opaque
    /// triangles no fragment of which can be discarded (agents_draw.wgsl `ag_holes`), drawn before
    /// `opaque`. Its shader can discard, which turns the GPU's hidden-surface removal off, so every
    /// layer of a car's body, cabin and underbody would be lit; with this depth under it the hidden
    /// ones fail the depth test first. The nearest surface still passes `Greater`, and of two at one
    /// depth the first drawn stays: the picture is the one without it, byte for byte (tests/agent_solid.rs).
    solid_depth: Option<wgpu::RenderPipeline>,
    /// (`--agents-depth-first`) The same for the cars drawn with the traced light's targets (`receiver`).
    receiver_depth: Option<wgpu::RenderPipeline>,
    /// (`--tunnels`) the agents in a tunnel's bore drawn by pipelines of their
    /// own (agents_draw.wgsl `agent_bore_fs`: opaque, glass), made by
    /// `enable_bores` when the world has bores; and whether this frame's
    /// agents hold one (eo_agents `AGENT_IN_BORE`, `upload`). None and false
    /// without bores: nothing more is drawn.
    bore: std::sync::OnceLock<[wgpu::RenderPipeline; 2]>,
    bore_live: AtomicBool,
    /// (`--car-rt`) the cars' module source and the agents' three group layouts the traced
    /// pipelines are made from (None without the switch, or without the cars' own pipelines),
    /// and those pipelines (opaque, glass; `enable_car_rt`, None if they could not be made).
    car_rt_init: Option<CarRtInit>,
    car_rt: std::sync::OnceLock<Option<CarRtPipes>>,
    film_module: Option<wgpu::ShaderModule>,
    film_depth: std::sync::OnceLock<wgpu::RenderPipeline>,
    /// (the resident lab) the draw builder and the traced scene's layout the cars' traced
    /// pipelines were made with; None / empty outside the lab.
    lab_build: Option<LabAgentBuild>,
    lab_rt_bgl: std::sync::OnceLock<wgpu::BindGroupLayout>,
    pipes: AgentPipes,
    /// the velocity pipeline (single-sample renderers) and the model table the light gather reads.
    velocity: Option<wgpu::RenderPipeline>,
    /// (`--taa-polish`, `--motion-blur`) glass/lens velocity pipeline, previous-frame pose buffer,
    /// and previous-frame live-palette joint buffer (`ag_prev_live_bones`, `None` on `medium`).
    velocity_glass: Option<wgpu::RenderPipeline>,
    vel_prev_buf: Option<wgpu::Buffer>,
    vel_prev_live_bones_buf: Option<wgpu::Buffer>,
    vel_prev_bg: Option<wgpu::BindGroup>,
    prev_tracker: Mutex<PrevAgentTracker>,
    pub(crate) parked_casters: crate::light_shadow::ParkedCasters,
    live_palette_hist: Mutex<LivePaletteHistory>,
    /// (`--car-contact`) the cars' occlusion of the street round them (agents_contact.rs); None without the switch.
    contact: Option<crate::agents_contact::Contact>,
    models_buf: wgpu::Buffer,
    shadow: wgpu::RenderPipeline,
    shadow_sloped: wgpu::RenderPipeline,
    /// (`--people-contact`) the people's ground occlusion (None without it).
    people_contact: Option<wgpu::RenderPipeline>,
    /// (`--npc-hero`) the near-field hero renderer (people_hero.rs): skin,
    /// subsurface, eyes, hair, morphs and live poses on the people nearest the camera.
    /// None without them: no shader module, buffer or pass of its own.
    hero: Option<crate::people_hero::PeopleHeroGpu>,
    timing: Mutex<Option<(wgpu::QuerySet, u32)>>,
    /// (lighting) the buffers and group 2 the lamp and headlight shadow maps' agent casters read.
    pub(crate) casters: crate::light_shadow::Casters,
    /// (`--car-damage`) the dent weights and the dented cars, group 2 bindings 15 and 16
    /// (agents_dents.rs); None without the library's dent weights.
    pub(crate) dents: Option<crate::agents_dents::DentGpu>,
    /// (`--dented-car-rays`) the dented cars' traced copies (agents_dents_rays.rs).
    dented_rays: Option<crate::agents_dents_rays::DentedRays>,
    /// (`--rt-reflect`, `--rt-gi`, `--rt-shadows`, `--glass-rt`) cooked vehicle body models for `RtScene::set_agent_library` (None when RT off).
    compact_pipeline: Option<&'static str>,
    portraits: Box<[PortraitRegistration]>,
    residents: Box<[PortraitRegistration]>,
    has_rail: bool,
    /// (`--wheel-blur`) the wheels that turn, for the motion blur.
    pub(crate) turning: Option<crate::wheel_blur::Turning>,
    rt_lib: Option<crate::rt_scene::RtDynLibrary>,
    rt_vehicle_models: Vec<bool>,
    /// By model: vehicle class, carries lamps. Also available without ray queries.
    rt_lamp_models: Vec<(bool, bool)>,
    rt_rail_doors: Vec<Option<[Option<u32>; 4]>>,
    rt_vehicles: Mutex<Vec<crate::rt_scene::RtAgentInstance>>,
    /// (`--rt-reflect`, `--rt-gi`, `--rt-shadows`, `--glass-rt`) pre-skinned pedestrian models for `RtScene::set_person_library` (None when RT off).
    rt_person_lib: Option<crate::rt_scene::RtDynLibrary>,
    rt_person_models: Vec<bool>,
    rt_wardrobe: rt_wardrobe::Wardrobe,
    rt_walk_styles: u32,
    rt_sit_ranges: Vec<(u32, f32, f32)>,
    rt_people: Mutex<Vec<crate::rt_scene::RtPersonInstance>>,
    /// (`--rt-scene-match`) what the traced scene's skin pass can pose, and this frame's agents it
    /// could pose (None and empty without the switch's skin part).
    rt_skin_src: Option<crate::rt_match::SkinSources>,
    rt_skin_cands: Mutex<Vec<crate::rt_match::SkinCand>>,
    /// GPU bytes allocated here.
    pub bytes: u64,
    /// (`--car-wear`, car_wear.rs) the fleet bodies' baked masks, made ready as their cars come near.
    pub(crate) wear: crate::car_wear::WearGpu,
    /// (`--car-decals`, car_decals.rs) the sticker atlas and its table (group 2's slots 12 to 14).
    pub(crate) decals: crate::car_decals::DecalsGpu,
    /// (`--car-wear`, CM3, car_age.rs) each car's age and dirt: the state table and the
    /// imperfection textures (group 2's slots 25 and 26).
    pub(crate) age: crate::car_age::AgeGpu,
}

/// What the agents' draw pipelines are made of (agent-opaque, agent-glass;
/// and, on demand, the bores' pair).
pub(crate) struct AgentPipes {
    device: wgpu::Device,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    sample_count: u32,
    debug_ids: bool,
    /// (`--glass-early-tests`, in the lab) both forms of the glass pipelines.
    glass_pairs: crate::early_tests::GlassPairs,
}

impl AgentPipes {
    pub(crate) const ATTRS: [wgpu::VertexAttribute; 6] = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 12, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm16x2, offset: 16, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8x4, offset: 20, shader_location: 3 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 24, shader_location: 4 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 28, shader_location: 5 },
    ];

    /// A camera pipeline over the agent vertices with fragment entry `fs` (`blend`: the glass list's).
    fn make(&self, label: &str, fs: &str, blend: bool) -> wgpu::RenderPipeline {
        self.make_with_module(&self.module, label, fs, blend)
    }

    /// A blended glass pipeline of `module`, whose WGSL is `wgsl`
    /// (`--glass-early-tests`: a module of its own with the mark, so a hidden
    /// pane does not run).
    fn make_glass(&self, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, wgsl: &str, label: &str, fs: &str) -> wgpu::RenderPipeline {
        self.glass_pairs.build(|marked| {
            if !marked {
                return self.make_with_layout(layout, module, label, fs, true);
            }
            let name = crate::early_tests::label(draw_module_label(), true);
            let module = crate::pipeline_threads::module(&self.device, Some(&name), wgsl);
            self.make_with_layout(layout, &module, label, fs, true)
        })
    }

    /// `make` using a specialized WGSL `ShaderModule` (e.g. compile-time `const AG_PIPE`/`AG_PASS`).
    fn make_with_module(&self, module: &wgpu::ShaderModule, label: &str, fs: &str, blend: bool) -> wgpu::RenderPipeline {
        self.make_with_layout(&self.layout, module, label, fs, blend)
    }

    /// `make_with_module` over another layout (`--car-rt`: the traced scene at group 3).
    fn make_with_layout(&self, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, label: &str, fs: &str, blend: bool) -> wgpu::RenderPipeline {
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: if blend { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL } };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
        self.make_for_targets(layout, module, label, fs, blend, if self.debug_ids { &targets_ids } else { &targets })
    }

    fn make_for_targets(&self, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, label: &str, fs: &str, blend: bool, targets: &[Option<wgpu::ColorTargetState>]) -> wgpu::RenderPipeline {
        self.make_for_depth(layout, module, label, fs, blend, Default::default(), targets)
    }

    /// (`--agent-shaders-by-kind`) A receiver over `src` and its solid depth; None keeps the
    /// whole receiver (an interrupted compile, or a source that does not build).
    fn make_receiver_by_kind(&self, layout: &wgpu::PipelineLayout, src: &str, label: &str) -> Option<by_kind::Pair> {
        let build = crate::pipeline_threads::checked(&self.device, || {
            let module = crate::pipeline_threads::module(&self.device, Some(draw_module_label()), src);
            let pipe = self.make_for_targets(layout, &module, label, "fs_rtg", false, &crate::rt_composite::receiver_targets());
            let depth = depth_first::wanted().then(|| self.make_solid_depth(layout, src, "agent-receiver-by-kind-depth"));
            Ok(by_kind::Pair { pipe, depth })
        });
        build.map_err(|e| eprintln!("{}: {label} keeps the whole shader: {e:#}", by_kind::SWITCHES[0])).ok()
    }

    /// (`--agents-depth-first`) The depth of the solid part of what the receiver `src` draws, in its pass.
    fn make_solid_depth(&self, layout: &wgpu::PipelineLayout, src: &str, label: &str) -> wgpu::RenderPipeline {
        let module = crate::pipeline_threads::module(&self.device, Some(draw_module_label()), &depth_first::source(src));
        let targets = depth_first::unwritten(&crate::rt_composite::receiver_targets());
        self.make_for_depth(layout, &module, label, "agent_fs_depth", false, SOLID_DEPTH_BIAS, &targets)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_for_depth(&self, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, label: &str, fs: &str, blend: bool, bias: wgpu::DepthBiasState, targets: &[Option<wgpu::ColorTargetState>]) -> wgpu::RenderPipeline {
        let d = &self.device;
        let stride = std::mem::size_of::<AgentVertex>() as u64;
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("agent_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &Self::ATTRS })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(!blend),
                depth_compare: Some(if blend { wgpu::CompareFunction::GreaterEqual } else { wgpu::CompareFunction::Greater }),
                stencil: Default::default(),
                bias,
            }),
            multisample: wgpu::MultisampleState { count: self.sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState { module, entry_point: Some(fs), compilation_options: Default::default(), targets }),
            multiview_mask: None,
            cache: None,
        })
    }
}

// Use the same nominal head height for baked and live portraits.
const PORTRAIT_HEAD_M: f32 = 0.24;

/// (`--car-finish`) The first person (or creature) mesh, where every
/// vehicle's meshes lie before it and every person's and creature's from it
/// (the library cooks the bodies before the people and appends the creatures
/// after them): the people's pipelines, which sample the atlases, draw the
/// command list from there. None when the library has neither or does not
/// hold them apart. The helper bodies appended after the people (the selfie's
/// phone slab, the ground contact patch, the handheld props with their detailed
/// phone, and the companion dog) are not vehicles here: they are drawn in the
/// people's range. Counted as vehicles, they lost the split whenever the props
/// were installed (`--subway`, `--npc-life`), and every agent fell back to the
/// one pipeline with all the code.
pub fn person_mesh_split(lib: &Library) -> Option<u32> {
    person_mesh_split_with(lib, false)
}

/// (`agent_solid`) How far behind its surface the depth of the solid part lies, in steps of the
/// depth format at that depth (reversed: less is farther): microns at street distance.
const SOLID_DEPTH_BIAS: wgpu::DepthBiasState = wgpu::DepthBiasState { constant: -32, slope_scale: 0.0, clamp: 0.0 };

/// (perf lab) `AgentsGpu::split_alt`: the cars' opaque and glass, the people's split and pipelines.
struct SplitAlt {
    opaque: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    people: (u32, wgpu::RenderPipeline, wgpu::RenderPipeline),
}

/// (perf lab `agent_split`) The agents' pipelines as the library asks for them: 0 as before;
/// 1 the cars' and the people's own modules with every agent still drawn after the composite
/// (no receiver, no traced cars: the frame drawn as with 0, by smaller pipelines); 2 the split
/// with the receiver and the traced cars, as the library drew before the dog's ground marks
/// (`install_creatures`, appended after the people) took it away (`--npc-daily`, #171).
pub fn agent_split_mode() -> u32 {
    crate::lab::toggle_u32("agent_split", 0)
}

/// Whether the dog's ground marks stay in the people's range (`person_mesh_split_with`): with
/// `--car-split`, the lab's `agent_split` or `--car-sharp-reflections`, whose cars need a receiver.
fn marks_split(split_mode: u32) -> bool {
    split_mode != 0 || car_split::car_split() || crate::rt_reflect::mirror::enabled()
}

/// `person_mesh_split`; `marks_helpers`: the dog's ground marks are helpers for every library
/// (they are vehicle-class static props after the people), not only the workshop's.
pub fn person_mesh_split_with(lib: &Library, marks_helpers: bool) -> Option<u32> {
    let helper = |i: u32| {
        lib.models[i as usize].skeleton == eo_agents::rail::RAIL
            || Some(i) == lib.meta.phone_model
            || Some(i) == lib.meta.contact_model
            || Some(i) == lib.meta.dog_model
            // The workshop appends a real vehicle to a cache that also
            // contains static ground marks stored as vehicle-class props.
            || ((marks_helpers || lib.meta.workshop_id.is_some())
                && (Some(i) == lib.meta.dog_puddle_model || Some(i) == lib.meta.dog_poop_model))
            || lib.meta.handheld_prop_models.contains(&i)
            || lib.meta.model_names.get(i as usize).is_some_and(|n| n == eo_agents::library::PHONE_SLAB_NAME)
    };
    let meshes = |vehicles: bool| {
        lib.models
            .iter()
            .enumerate()
            .filter(move |(i, m)| (m.class == eo_agents::CLASS_VEHICLE) == vehicles && !helper(*i as u32))
            .flat_map(|(_, m)| m.meshes.iter().copied().filter(|&k| k != eo_agents::NO_MESH))
    };
    let first_person = meshes(false).min()?;
    let last_body = meshes(true).max().unwrap_or(0);
    (last_body < first_person && first_person < lib.meshes.len() as u32).then_some(first_person)
}

fn lin_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn pack_snorm8x4(n: glam::Vec3) -> u32 {
    let n = if n.length_squared() > 1e-10 { n.normalize() } else { glam::Vec3::Y };
    let b = |v: f32| (v * 127.0).round().clamp(-127.0, 127.0) as i8 as u8;
    u32::from_le_bytes([b(n.x), b(n.y), b(n.z), 0])
}

/// Build a compact dynamic RT model library for every vehicle body (LOD1 preferred, fallback LOD2/LOD0)
/// plus a fast `model_id -> is_vehicle` mask for `AgentsGpu::upload`.
/// Excludes non-vehicle helper models (selfie phone, ground contact patch, `--npc-life` handheld props & companion dog).
/// Partition the sliding leaves: four groups (side, then direction) for each
/// kind of door in `lrv4::SLIDES`. The same part codes and side test drive
/// ag_rail_door in agents_common.wgsl.
fn rail_door_group(vertex: &eo_agents::AgentVertex) -> Option<usize> {
    let part = ((vertex.tag >> 16) & 255).wrapping_sub(rail_lrv4::DOOR_PART) as usize;
    (part < 2 * RAIL_DOOR_KINDS).then(|| 4 * (part / 2) + 2 * usize::from(vertex.pos[0] > 0.) + part % 2)
}

fn rail_door_offset(group: usize, phase: f32) -> glam::Vec3 {
    let side = if group % 4 >= 2 { 1. } else { -1. };
    if side * phase <= 0. { return glam::Vec3::ZERO; }
    let smooth = |lo: f32, hi: f32| {
        let x = ((phase.abs() - lo) / (hi - lo)).clamp(0., 1.);
        x * x * (3. - 2. * x)
    };
    let reach = rail_lrv4::SLIDES[group / 4];
    let slide = if group % 2 == 0 { reach } else { -reach };
    glam::Vec3::new(side * 0.064 * smooth(0., 0.18), 0., slide * smooth(0.12, 1.))
}

fn rail_leaf(instance: crate::rt_scene::RtAgentInstance, model: u32, offset: glam::Vec3, lamp_owners: bool) -> crate::rt_scene::RtAgentInstance {
    crate::rt_scene::RtAgentInstance {
        model,
        pos: (glam::Vec3::from(instance.pos) + offset).to_array(),
        // The body owns both the lights and the card. Leaves only contribute geometry.
        flags: instance.flags | if lamp_owners { FLAG_PARKED } else { 0 },
        card_actor: None,
        ..instance
    }
}

const RAIL_DOOR_KINDS: usize = rail_lrv4::SLIDES.len();

/// The descriptor of one map of a rail material (gltf_maps.wgsl `pbr_core`).
fn rail_map(lib: &Library, material: usize, kind: eo_assets::material_extensions::MapKind) -> Option<&eo_agents::AgentMaterial> {
    let second = Some(-lib.materials.get(material)?.emissive[3]).filter(|link| *link >= 1.)? as usize;
    let count = (-1 - lib.materials.get(second)?.layer).max(0) as usize;
    lib.materials.get(second + 1..=second + count)?.iter().find(|m| m.emissive[3] == kind as u32 as f32)
}

/// The texel under a vertex of a mapped rail material (linear base colour, or
/// occlusion, roughness and metal). None without that map.
fn rail_texel(lib: &Library, v: &eo_agents::AgentVertex, kind: eo_assets::material_extensions::MapKind) -> Option<[f32; 3]> {
    let map = rail_map(lib, (v.tag & 0xffff) as usize, kind)?;
    let image = lib.gltf_maps.images.get(map.params[0] as usize)?;
    let [u, w] = [v.joints, v.weights].map(f32::from_le_bytes);
    let at = |row: [f32; 2], offset: f32, size: u32| {
        let t = row[0] * u + row[1] * w + offset;
        ((t - t.floor()) * size as f32).min(size as f32 - 1.) as usize
    };
    let x = at([map.base[0], map.base[1]], map.emissive[0], image.width);
    let y = at([map.base[2], map.base[3]], map.emissive[1], image.height);
    let texel = image.rgba.get(4 * (y * image.width as usize + x)..)?;
    Some(std::array::from_fn(|k| {
        let c = f32::from(texel[k]) / 255.;
        if image.srgb { eo_agents::srgb_to_linear(c) } else { c }
    }))
}

/// Returns the bodies, which models are drawn, and the leaf bodies of the rail
/// cars: a block of one row a model for each kind of door.
fn build_vehicle_rt_library(lib: &Library) -> (Option<crate::rt_scene::RtDynLibrary>, Vec<bool>, Vec<Option<[Option<u32>; 4]>>) {
    build_vehicle_rt_library_from(lib, None)
}

/// The same, and into `sources` where each road vehicle's traced vertices came from.
fn build_vehicle_rt_library_from(lib: &Library, mut sources: Option<&mut Vec<crate::agents_dents_rays::Source>>) -> (Option<crate::rt_scene::RtDynLibrary>, Vec<bool>, Vec<Option<[Option<u32>; 4]>>) {
    use crate::rt_scene::{
        RT_DYN_PART_GLASS, RT_DYN_PART_OPAQUE, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_HEADLIGHT, RT_DYN_VTAG_OPAQUE, RT_DYN_VTAG_TAILLIGHT, RT_DYN_VTAG_VEHICLE_PAINT, RtDynLibrary, RtDynModel,
    };
    use crate::scene::Vertex;
    use std::collections::HashMap;

    let surface_lighting = crate::look::shader_features().surface_lighting;
    let mut is_vehicle = vec![false; lib.models.len()];
    let mut doors = vec![None; RAIL_DOOR_KINDS * lib.models.len()];
    let mut models = Vec::new();
    for (model_id, m) in lib.models.iter().enumerate() {
        let mid = model_id as u32;
        let rail_car = eo_agents::rail::is_rolling_stock(m);
        if rail_car {
            for kind in 0..RAIL_DOOR_KINDS { doors[kind * lib.models.len() + model_id] = Some([None; 4]); }
        }
        if m.class != eo_agents::CLASS_VEHICLE
            || (m.skeleton == eo_agents::rail::RAIL && !rail_car)
            || Some(mid) == lib.meta.phone_model
            || Some(mid) == lib.meta.contact_model
            || Some(mid) == lib.meta.dog_model
            || lib.meta.handheld_prop_models.contains(&mid)
        {
            continue;
        }
        // Prefer LOD1 (clean silhouette + separate windshield glass), fallback LOD2 then LOD0.
        let mut chosen = None;
        for &slot in &[1usize, 2, 0] {
            let mesh_i = m.meshes[slot];
            if mesh_i == eo_agents::NO_MESH {
                continue;
            }
            if let Some(gm) = lib.meshes.get(mesh_i as usize) {
                if gm.index_count >= 3 || gm.glass_count >= 3 {
                    chosen = Some((mesh_i, gm));
                    break;
                }
            }
        }
        let Some((mesh, gm)) = chosen else { continue };
        for component in 0usize..if rail_car { 1 + 4 * RAIL_DOOR_KINDS } else { 1 } {
            let group = component.checked_sub(1usize);
            let mut remap: HashMap<u32, u32> = HashMap::new();
            let mut verts: Vec<Vertex> = Vec::new();
            let mut push_range = |first: u32, count: u32, is_glass: bool| -> Vec<u32> {
                let f = first as usize;
                let c = (count / 3 * 3) as usize;
                let Some(slice) = lib.indices.get(f..f + c) else { return Vec::new() };
                let mut out = Vec::with_capacity(c);
                for tri in slice.chunks_exact(3) {
                    if rail_car {
                        let Some(v) = lib.vertices.get((gm.base_vertex + tri[0] as i32) as usize) else { return Vec::new() };
                        if rail_door_group(v) != group { continue; }
                        // Traced triangles have no cut-outs: leave the lettering to its panel.
                        let base = rail_map(lib, (v.tag & 0xffff) as usize, eo_assets::material_extensions::MapKind::BaseColor);
                        if base.is_some_and(|map| map.rough_flatten >= 0.) { continue; }
                    }
                    for &raw in tri {
                        let abs_v = gm.base_vertex + raw as i32;
                        if abs_v < 0 || (abs_v as usize) >= lib.vertices.len() {
                            return Vec::new();
                        }
                        let key = ((abs_v as u32) << 1) | u32::from(is_glass);
                        let local = *remap.entry(key).or_insert_with(|| {
                            let av = lib.vertices[abs_v as usize];
                            let mat_i = (av.tag & 0xffff) as usize;
                            let mat = lib.materials.get(mat_i);
                            let mut rgb = [180u8, 180, 180];
                            let mut vtag = if is_glass { RT_DYN_VTAG_GLASS } else { RT_DYN_VTAG_OPAQUE };
                            if let Some(mat) = mat {
                                if (mat.flags & (eo_agents::M_HEAD | eo_agents::M_DRL)) != 0 {
                                    rgb = [240, 240, 232];
                                    vtag = RT_DYN_VTAG_HEADLIGHT;
                                } else if (mat.flags & (eo_agents::M_TAIL | eo_agents::M_BRAKE)) != 0 {
                                    rgb = [190, 24, 18];
                                    vtag = RT_DYN_VTAG_TAILLIGHT;
                                } else if is_glass || (mat.flags & eo_agents::F_GLASS) != 0 {
                                    rgb = [45, 58, 72];
                                    vtag = RT_DYN_VTAG_GLASS;
                                } else if !rail_car && (mat.flags & eo_agents::M_PAINT) != 0 {
                                    rgb = [255, 255, 255];
                                    vtag = RT_DYN_VTAG_VEHICLE_PAINT;
                                } else {
                                    use eo_assets::material_extensions::MapKind;
                                    let texel = |kind| if rail_car { rail_texel(lib, &av, kind) } else { None }.unwrap_or([1.; 3]);
                                    let base = texel(MapKind::BaseColor);
                                    rgb = std::array::from_fn(|k| lin_to_srgb_u8(mat.base[k] * base[k]));
                                    if surface_lighting {
                                        let [_, rough, metal] = texel(MapKind::MetallicRoughness);
                                        vtag = crate::rt_scene::opaque_material_tag(mat.params[0] * rough, mat.params[1] * metal);
                                    }
                                }
                            }
                            let idx = verts.len() as u32;
                            verts.push(Vertex {
                                pos: av.pos,
                                // (`--muni-lrv4`) the spare byte is the raster's alone.
                                normal: u32::from_le_bytes(std::array::from_fn(|k| if rail_car && k == 3 { 0 } else { av.normal[k] as u8 })),
                                color: u32::from_le_bytes([rgb[0], rgb[1], rgb[2], vtag]),
                            });
                            idx
                        });
                        out.push(local);
                    }
                }
                out
            };
            let op_idx = push_range(gm.first_index, gm.index_count, false);
            // (`--interior-light`) the light rail car is a room: its panes are left out of the
            // rays, as a house's clear glass is, or no daylight comes in
            let gl_idx = if crate::room_base::asked() && Some(mid) == eo_agents::rail::lrv4::id(lib) { Vec::new() } else { push_range(gm.glass_first, gm.glass_count, true) };
            let mut parts = Vec::new();
            if op_idx.len() >= 3 {
                parts.push((op_idx, RT_DYN_PART_OPAQUE));
            }
            if gl_idx.len() >= 3 {
                parts.push((gl_idx, RT_DYN_PART_GLASS));
            }
            if !parts.is_empty() && !verts.is_empty() {
                let id = if let Some(group) = group {
                    let row = group / 4 * lib.models.len() + model_id;
                    let id = (lib.models.len() + 4 * row + group % 4) as u32;
                    doors[row].as_mut().unwrap()[group % 4] = Some(id);
                    id
                } else {
                    is_vehicle[model_id] = true;
                    if let Some(sources) = sources.as_deref_mut().filter(|_| !rail_car) {
                        let mut from = vec![0; verts.len()];
                        for (&key, &local) in &remap {
                            from[local as usize] = key >> 1;
                        }
                        sources.push(crate::agents_dents_rays::Source { model: mid, mesh, from });
                    }
                    mid
                };
                models.push(RtDynModel { model_id: id, vertices: verts, parts, radius: m.radius.max(1.5) });
            }
        }
    }
    if models.is_empty() { (None, is_vehicle, doors) } else { (Some(RtDynLibrary { models }), is_vehicle, doors) }
}

/// Pick one of the 5 quantized RT pedestrian poses (`RT_PERSON_POSE_*`) from a live agent's
/// ground speed, walk phase, and standing clip.
pub fn select_person_rt_pose(speed: f32, anim: f32, clip: u32) -> u32 {
    select_person_rt_pose_with(speed, anim, clip, 0.0, 0, &[])
}

fn select_person_rt_pose_with(
    speed: f32,
    anim: f32,
    clip: u32,
    clip_phase: f32,
    walk_styles: u32,
    sit_ranges: &[(u32, f32, f32)],
) -> u32 {
    use crate::rt_scene::{
        RT_PERSON_POSE_IDLE, RT_PERSON_POSE_SIT, RT_PERSON_POSE_TALK, RT_PERSON_POSE_WALK_L, RT_PERSON_POSE_WALK_R,
    };
    if speed >= 0.25 {
        let frac = anim.rem_euclid(1.0);
        // When `MotionMeta` packs `walk_styles` back-to-back in slot 0, recover the intra-cycle stride phase.
        let u = if walk_styles > 1 { (frac * walk_styles as f32).rem_euclid(1.0) } else { frac };
        return if u < 0.5 { RT_PERSON_POSE_WALK_L } else { RT_PERSON_POSE_WALK_R };
    }
    let cp = clip_phase.rem_euclid(1.0);
    if sit_ranges.iter().any(|&(slot, a, b)| slot == clip && cp >= a && cp <= b) || clip >= 4 {
        return RT_PERSON_POSE_SIT;
    }
    if clip == eo_agents::CLIP_TALK || clip == eo_agents::CLIP_PHONE {
        return RT_PERSON_POSE_TALK;
    }
    RT_PERSON_POSE_IDLE
}

fn extract_sit_clip_ranges(lib: &Library) -> Vec<(u32, f32, f32)> {
    use eo_agents::motion::Family;
    let mo = &lib.meta.motion;
    let mut out = Vec::new();
    for slot in 1..eo_agents::CLIPS {
        let total = mo.slot_frames[slot].max(1) as f32;
        for lp in &mo.loops[slot] {
            if matches!(lp.family, Family::Sit | Family::SitChair | Family::SitTable) {
                let a = (lp.first as f32) / total;
                let b = ((lp.first + lp.frames + 1) as f32) / total;
                out.push((slot as u32, a, b));
            }
        }
    }
    out
}

/// Decode a compact (~128 px) sRGB RGBA8 mip of a person's albedo atlas for fast per-vertex RT color baking.
fn decode_person_albedo_mip(lib: &Library, layer: usize) -> Option<(u32, Vec<u8>)> {
    let a = lib.atlases.get(layer)?;
    let res = lib.meta.atlas_res.max(a.res);
    if res == 0 {
        return None;
    }
    if !a.bc[0].is_empty() && a.bc_levels > 0 {
        let mut at = 0usize;
        for mip in 0..a.bc_levels {
            let r = (res >> mip).max(4);
            let n = eo_agents::skeleton::bc_level_bytes(0, r);
            let level = a.bc[0].get(at..at + n)?;
            at += n;
            if r <= 128 || mip + 1 == a.bc_levels {
                return Some((r, eo_agents::skeleton::bc_level_rgba(0, level, r)));
            }
        }
    }
    if a.maps[0].len() >= (a.res as usize) * (a.res as usize) * 4 && a.res > 0 {
        return Some((a.res, a.maps[0].clone()));
    }
    None
}

fn sample_rgba_srgb(res: u32, rgba: &[u8], uv: [u16; 2]) -> [u8; 3] {
    if res == 0 || rgba.len() < (res as usize) * (res as usize) * 4 {
        return [168, 168, 168];
    }
    let u = (uv[0] as f32 / 65535.0).clamp(0.0, 1.0);
    let v = (uv[1] as f32 / 65535.0).clamp(0.0, 1.0);
    let max_i = (res - 1) as usize;
    let x = ((u * max_i as f32).round() as usize).min(max_i);
    let y = ((v * max_i as f32).round() as usize).min(max_i);
    let px = (y * res as usize + x) * 4;
    [rgba[px], rgba[px + 1], rgba[px + 2]]
}

#[path = "rt_wardrobe.rs"]
pub(crate) mod rt_wardrobe;

/// One agent vertex's baked sRGB colour for the traced scene: its atlas material's albedo at the
/// vertex's uv (a compact mip, decoded once a layer into `atlas_cache`), else the material's base
/// colour, else neutral grey.
fn person_vertex_srgb(lib: &Library, av: &AgentVertex, atlas_cache: &mut std::collections::HashMap<usize, Option<(u32, Vec<u8>)>>) -> [u8; 3] {
    let Some(mat) = lib.materials.get((av.tag & 0xffff) as usize) else { return [168, 168, 168] };
    let base = || [lin_to_srgb_u8(mat.base[0]), lin_to_srgb_u8(mat.base[1]), lin_to_srgb_u8(mat.base[2])];
    if (mat.flags & eo_agents::M_ATLAS) != 0 && mat.layer >= 0 {
        let layer = mat.layer as usize;
        let decoded = atlas_cache.entry(layer).or_insert_with(|| decode_person_albedo_mip(lib, layer));
        if let Some((res, rgba)) = decoded.as_ref() {
            return sample_rgba_srgb(*res, rgba, av.uv);
        }
    }
    base()
}

/// (`--rt-scene-match`) What the traced scene's skin pass can pose (`rt_match::SkinSources`):
/// every person and animal the raster draws (not the phone, the contact patch or a handheld
/// prop) at LOD0 and LOD1, each level its mesh's contiguous vertex range and that range's baked
/// colours (`person_vertex_srgb`, the traced people's bake). A level whose indices reach far past
/// its own vertices (not contiguous) is left to the quantized poses. None without any.
fn build_skin_sources(lib: &Library, wardrobe: &rt_wardrobe::Wardrobe) -> Option<crate::rt_match::SkinSources> {
    use crate::rt_match::{SkinKey, SkinSources};
    use std::collections::{HashMap, HashSet};
    let mut src = SkinSources {
        player: crate::rt_match::player::Source::new(lib),
        radius: lib.models.iter().map(|m| m.radius).collect(),
        creature: lib.models.iter().map(|m| m.class == eo_agents::CLASS_CREATURE).collect(),
        ..Default::default()
    };
    let mut atlas_cache: HashMap<usize, Option<(u32, Vec<u8>)>> = HashMap::new();
    let mut by_mesh: HashMap<u32, SkinKey> = HashMap::new();
    for (model_id, m) in lib.models.iter().enumerate() {
        let mid = model_id as u32;
        let posed = m.class == eo_agents::CLASS_PERSON || m.class == eo_agents::CLASS_CREATURE;
        if !posed || Some(mid) == lib.meta.phone_model || Some(mid) == lib.meta.contact_model || lib.meta.handheld_prop_models.contains(&mid) {
            continue;
        }
        for lod in 0..2u32 {
            let mesh_i = m.meshes[lod as usize];
            if mesh_i == eo_agents::NO_MESH {
                continue;
            }
            if let Some(k) = by_mesh.get(&mesh_i) {
                src.keys.insert((mid, lod), *k);
                continue;
            }
            let Some(gm) = lib.meshes.get(mesh_i as usize) else { continue };
            let count = (gm.index_count / 3 * 3) as usize;
            let Some(slice) = lib.indices.get(gm.first_index as usize..gm.first_index as usize + count) else { continue };
            if count < 3 {
                continue;
            }
            let abs = |raw: u32| gm.base_vertex as i64 + raw as i64;
            if slice.iter().any(|&r| abs(r) < 0 || abs(r) as usize >= lib.vertices.len()) {
                continue;
            }
            let lo = slice.iter().map(|&r| abs(r)).min().unwrap_or(0) as u32;
            let hi = slice.iter().map(|&r| abs(r)).max().unwrap_or(0) as u32;
            let vcount = hi - lo + 1;
            let unique = slice.iter().collect::<HashSet<_>>().len();
            if vcount as usize > unique * 2 + 64 {
                continue;
            }
            let col_off = src.colors.len() as u32;
            let uses_tiles = wardrobe.mesh_uses_tiles(mesh_i);
            for v in lo..=hi {
                let av = &lib.vertices[v as usize];
                let rgb = person_vertex_srgb(lib, av, &mut atlas_cache);
                let tag = rt_wardrobe::vertex_tag(lib, av, uses_tiles);
                src.colors.push(u32::from_le_bytes([rgb[0], rgb[1], rgb[2], tag]));
            }
            let key = SkinKey { src_first: lo, vcount, first_index: gm.first_index, index_count: count as u32, index_shift: gm.base_vertex - lo as i32, col_off };
            by_mesh.insert(mesh_i, key);
            src.keys.insert((mid, lod), key);
        }
    }
    if crate::pbr_pipeline::metahuman_trace_pose()
        && let Some(cast) = lib.meta.metahuman_actor.as_ref()
        && let Some(&model) = cast.models.first()
        && let Some(local) = cast.actor_lod1_sources(model)
        && let Some(mesh) = lib.meta.hero_models.iter().find(|m| m.model == model)
    {
        src.map_fitted_actor(model, mesh.base_vertex, mesh.vertex_count, local);
        if let Some((count, map)) = cast.reduced_trace(model)
            && let Some(near) = cast.portrait_mesh.and_then(|id| lib.meshes.get(id as usize))
            && let Ok(base) = u32::try_from(near.base_vertex)
            && (base as usize + count as usize) <= lib.vertices.len()
        {
            src.map_reduced_actor(model, base, count, map);
        }
    }
    (!src.keys.is_empty()).then_some(src)
}

/// The portrait's low 24 bits select fabric swatches. Applying them as
/// RGB would stain the skin and eyes in both static and skinned traces.
fn rt_person_tint(color: u32, model: u32, portrait: Option<u32>) -> [f32; 3] {
    if portrait == Some(model) || color == 0 || color == 0xffff_ffff {
        [1.0, 1.0, 1.0]
    } else {
        [
            eo_agents::srgb_to_linear((color & 255) as f32 / 255.0),
            eo_agents::srgb_to_linear(((color >> 8) & 255) as f32 / 255.0),
            eo_agents::srgb_to_linear(((color >> 16) & 255) as f32 / 255.0),
        ]
    }
}

/// Evaluate one pose's joint skinning palette (`[row0, row1, row2]` per joint) on the CPU,
/// mirroring `agents_common.wgsl::ag_joint_rows` and `eo_agents::rig::joint_rows`.
fn eval_person_palette(
    lib: &Library,
    base: usize,
    joints: usize,
    live_palette: bool,
    walk_anim: f32,
    clip: u32,
    clip_phase: f32,
    walk_weight: f32,
) -> Option<Vec<[glam::Vec4; 3]>> {
    if joints == 0 || lib.bones.is_empty() {
        return None;
    }
    if live_palette {
        let mut pal = Vec::with_capacity(joints);
        for j in 0..joints {
            let at = (base + j) * 3;
            let r0 = glam::Vec4::from(*lib.bones.get(at)?);
            let r1 = glam::Vec4::from(*lib.bones.get(at + 1)?);
            let r2 = glam::Vec4::from(*lib.bones.get(at + 2)?);
            pal.push([r0, r1, r2]);
        }
        return Some(pal);
    }
    let meta = &lib.meta;
    let wn = meta.clip_frames[0].max(1) as usize;
    let wb = meta.clip_base[0] as usize;
    let wf = walk_anim.rem_euclid(1.0) * wn as f32;
    let wf0 = (wf.floor() as usize) % wn;
    let wf1 = (wf0 + 1) % wn;
    let wt = wf - wf.floor();

    let c = (clip as usize).min(eo_agents::CLIPS - 1);
    let cn = meta.clip_frames[c].max(1) as usize;
    let cb = meta.clip_base[c] as usize;
    let cf = clip_phase.rem_euclid(1.0) * cn as f32;
    let cf0 = cb + (cf.floor() as usize) % cn;
    let cf1 = cb + (cf.floor() as usize + 1) % cn;
    let ct = cf - cf.floor();

    let row = |frame: usize, j: usize, k: usize| lib.bones.get((base + frame * joints + j) * 3 + k).map(|r| glam::Vec4::from(*r));
    let mut pal = Vec::with_capacity(joints);
    for j in 0..joints {
        let mut rows = [glam::Vec4::ZERO; 3];
        for (k, out) in rows.iter_mut().enumerate() {
            let (w0, w1, c0, c1) = (row(wb + wf0, j, k)?, row(wb + wf1, j, k)?, row(cf0, j, k)?, row(cf1, j, k)?);
            *out = c0.lerp(c1, ct).lerp(w0.lerp(w1, wt), walk_weight);
        }
        pal.push(rows);
    }
    Some(pal)
}

/// Build a compact dynamic RT model library for every pedestrian avatar (`CLASS_PERSON`):
/// 5 quantized non-T-pose pre-skinned poses (`idle`, `walk-L`, `walk-R`, `sit`, `talk/phone`)
/// using the avatar's compact LOD (prefer LOD3 >= 180 indices, else LOD2/1/0) with baked
/// clothing/skin/hair vertex colors sampled from its albedo atlas.
fn build_person_rt_library(lib: &Library, wardrobe: &rt_wardrobe::Wardrobe) -> (Option<crate::rt_scene::RtDynLibrary>, Vec<bool>) {
    use crate::rt_scene::{
        RT_DYN_PART_OPAQUE, RT_PERSON_POSE_IDLE, RT_PERSON_POSE_SIT, RT_PERSON_POSE_TALK, RT_PERSON_POSE_WALK_L, RT_PERSON_POSE_WALK_R, RtDynLibrary, RtDynModel,
        person_rt_model_id,
    };
    use crate::scene::Vertex;
    use eo_agents::motion::Family;
    use std::collections::HashMap;

    let mut is_person = vec![false; lib.models.len()];
    let mut models = Vec::new();
    let mut atlas_cache: HashMap<usize, Option<(u32, Vec<u8>)>> = HashMap::new();

    // Resolve the 5 canonical pose specs from `MotionMeta` (when cooked with 100STYLE),
    // falling back cleanly to simple clip indices for synthetic or minimal libraries.
    let mo = &lib.meta.motion;
    let neutral_style = mo.style_index("Neutral").unwrap_or(0);
    let (idle_clip, idle_phase) = mo
        .pick_loop(Family::Idle, "rt-idle")
        .map(|(s, l)| (s as u32, mo.clip_phase(s, l, 0.25)))
        .unwrap_or((eo_agents::CLIP_IDLE, 0.25));
    let walk_l_anim = mo.walk_anim(neutral_style, 0.12);
    let walk_r_anim = mo.walk_anim(neutral_style, 0.62);
    let sit_baked = mo
        .pick_loop(Family::SitChair, "rt-sit")
        .or_else(|| mo.pick_loop(Family::SitTable, "rt-sit"))
        .or_else(|| mo.pick_loop(Family::Sit, "rt-sit"))
        .map(|(s, l)| (s as u32, mo.clip_phase(s, l, 0.35)));
    let (talk_clip, talk_phase) = mo
        .pick_loop(Family::Call, "rt-talk")
        .or_else(|| mo.pick_loop(Family::Talk, "rt-talk"))
        .map(|(s, l)| (s as u32, mo.clip_phase(s, l, 0.35)))
        .unwrap_or_else(|| {
            let c = if lib.meta.clip_frames[eo_agents::CLIP_PHONE as usize] > 0 { eo_agents::CLIP_PHONE } else { eo_agents::CLIP_TALK };
            (c, 0.35)
        });

    let pose_specs: [(u32, f32, u32, f32, f32, bool); 5] = [
        (RT_PERSON_POSE_IDLE, 0.0, idle_clip, idle_phase, 0.0, false),
        (RT_PERSON_POSE_WALK_L, walk_l_anim, idle_clip, idle_phase, 1.0, false),
        (RT_PERSON_POSE_WALK_R, walk_r_anim, idle_clip, idle_phase, 1.0, false),
        match sit_baked {
            Some((sc, sp)) => (RT_PERSON_POSE_SIT, 0.0, sc, sp, 0.0, false),
            None => (RT_PERSON_POSE_SIT, 0.0, idle_clip, idle_phase, 0.0, true),
        },
        (RT_PERSON_POSE_TALK, 0.0, talk_clip, talk_phase, 0.0, false),
    ];

    for (model_id, m) in lib.models.iter().enumerate() {
        let mid = model_id as u32;
        if m.class != eo_agents::CLASS_PERSON
            || Some(mid) == lib.meta.phone_model
            || Some(mid) == lib.meta.contact_model
            || Some(mid) == lib.meta.dog_model
            || lib.meta.handheld_prop_models.contains(&mid)
        {
            continue;
        }
        // Prefer compact far tier (LOD3, ~900 tris) when present, falling back to LOD2, LOD1, LOD0.
        let mut chosen = None;
        for &slot in &[3usize, 2, 1, 0] {
            let mesh_i = m.meshes[slot];
            if mesh_i == eo_agents::NO_MESH {
                continue;
            }
            if let Some(gm) = lib.meshes.get(mesh_i as usize) {
                let min_idx = if slot == 3 { 180 } else { 3 };
                if gm.index_count >= min_idx {
                    chosen = Some(gm);
                    break;
                }
            }
        }
        let Some(gm) = chosen else { continue };
        let f = gm.first_index as usize;
        let c = (gm.index_count / 3 * 3) as usize;
        let Some(slice) = lib.indices.get(f..f + c) else { continue };

        // Remap referenced vertices once and bake per-vertex clothing/skin sRGB color from the avatar's atlas.
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut src_verts: Vec<AgentVertex> = Vec::new();
        let mut vert_colors: Vec<u32> = Vec::new();
        let mut local_indices: Vec<u32> = Vec::with_capacity(c);
        let mut valid = true;
        for &raw in slice {
            let abs_v = gm.base_vertex + raw as i32;
            if abs_v < 0 || (abs_v as usize) >= lib.vertices.len() {
                valid = false;
                break;
            }
            let local = *remap.entry(abs_v as u32).or_insert_with(|| {
                let av = lib.vertices[abs_v as usize];
                let rgb = person_vertex_srgb(lib, &av, &mut atlas_cache);
                let tag = rt_wardrobe::vertex_tag(lib, &av, wardrobe.uses_tiles(mid));
                let idx = src_verts.len() as u32;
                src_verts.push(av);
                vert_colors.push(u32::from_le_bytes([rgb[0], rgb[1], rgb[2], tag]));
                idx
            });
            local_indices.push(local);
        }
        if !valid || local_indices.len() < 3 || src_verts.is_empty() {
            continue;
        }

        let skel_base = gm.pad[0] as usize;
        let joints = if gm.pad[1] > 0 { gm.pad[1] as usize } else { m.joints as usize };
        let live_palette = gm.pad[2] != 0;

        let mut pushed_any = false;
        for &(pose_id, walk_anim, clip, clip_phase, walk_weight, proc_sit) in &pose_specs {
            let pal = eval_person_palette(lib, skel_base, joints, live_palette, walk_anim, clip, clip_phase, walk_weight);
            let mut verts = Vec::with_capacity(src_verts.len());
            for (vi, av) in src_verts.iter().enumerate() {
                let mut p = glam::Vec3::from(av.pos);
                let mut n = glam::Vec3::new(av.normal[0] as f32 / 127.0, av.normal[1] as f32 / 127.0, av.normal[2] as f32 / 127.0);
                if let Some(ref pal) = pal {
                    let p4 = glam::Vec4::new(p.x, p.y, p.z, 1.0);
                    let n4 = glam::Vec4::new(n.x, n.y, n.z, 0.0);
                    let mut sp = glam::Vec3::ZERO;
                    let mut sn = glam::Vec3::ZERO;
                    let mut wsum = 0.0f32;
                    for i in 0..4 {
                        let w = av.weights[i] as f32 / 255.0;
                        if w > 0.0 {
                            if let Some(r) = pal.get(av.joints[i] as usize) {
                                sp += w * glam::Vec3::new(r[0].dot(p4), r[1].dot(p4), r[2].dot(p4));
                                sn += w * glam::Vec3::new(r[0].dot(n4), r[1].dot(n4), r[2].dot(n4));
                                wsum += w;
                            }
                        }
                    }
                    if wsum > 1e-4 {
                        p = sp / wsum;
                        n = sn;
                    }
                }
                if proc_sit {
                    // Fallback seated silhouette when no baked `Sit*` loop exists in the library.
                    if p.y > 0.85 {
                        p.y -= 0.36;
                    } else if p.y > 0.42 {
                        let t = ((p.y - 0.42) / 0.43).clamp(0.0, 1.0);
                        p.y = 0.42 + t * 0.07;
                        p.z += (1.0 - t) * 0.32;
                    } else {
                        p.z += 0.32;
                    }
                }
                verts.push(Vertex {
                    pos: p.to_array(),
                    normal: pack_snorm8x4(n),
                    color: vert_colors[vi],
                });
            }
            models.push(RtDynModel {
                model_id: person_rt_model_id(mid, pose_id),
                vertices: verts,
                parts: vec![(local_indices.clone(), RT_DYN_PART_OPAQUE)],
                radius: m.radius.max(0.95),
            });
            pushed_any = true;
        }
        if pushed_any {
            is_person[model_id] = true;
        }
    }
    if models.is_empty() { (None, is_person) } else { (Some(RtDynLibrary { models }), is_person) }
}

// The model and material tables are immutable. Rail cars can be appended
// after the people, so specialize by the actual indirect draw range. Keep
// tagged materials in every range because instances can share a palette.
fn agent_material_features(lib: &Library, range: std::ops::Range<u32>, mut f: crate::look::ShaderFeatures) -> (crate::look::ShaderFeatures, bool) {
    let rail = lib.models.iter().any(|m| {
        m.skeleton == eo_agents::rail::RAIL && m.meshes.iter().any(|mesh| range.contains(mesh))
    });
    f.brushed_metal &= rail || lib.materials.iter().any(|m| m.thin_absorption <= eo_assets::glb::BRUSHED_FINISH);
    (f, rail)
}

/// Whether the library holds a model the people's pipelines must draw (a
/// person or a creature: they sample the atlases).
fn has_atlas_side(lib: &Library) -> bool {
    !lib.meta.people_models.is_empty() || lib.models.iter().any(|m| m.class == eo_agents::CLASS_CREATURE)
}

// create_buffer_init copies into its mapping and unmaps before returning.
// Borrow the source directly, retaining a nonempty binding for empty streams.
fn agent_upload_contents(bytes: &[u8]) -> &[u8] {
    if bytes.is_empty() { &[0; 16] } else { bytes }
}

#[cfg(test)]
#[test]
fn agent_upload_borrows_the_exact_source_span_or_binds_sixteen_zero_bytes() {
    let bytes = [255, 0, 31, 128, 9, 42];
    for source in [&bytes[..], &bytes[1..5], &bytes[4..5]] {
        let contents = agent_upload_contents(source);
        assert_eq!(contents, source);
        assert_eq!(contents.as_ptr(), source.as_ptr());
    }
    assert_eq!(agent_upload_contents(&[]), &[0; 16]);
}

impl AgentsGpu {
    /// `late_bgl`: the occlusion pyramid's bind group layout (`OcclusionGpu::late_bgl`).
    /// `car_detail`: the vehicle tiers' level (`Tiers::with_car_detail`, `--car-detail`; 0 as before).
    pub fn new(ctx: &GpuContext, look: &LookGpu, lib: &Library, sample_count: u32, debug_ids: bool, late_bgl: &wgpu::BindGroupLayout, car_detail: u8) -> Result<Self> {
        let d = &ctx.device;
        let q = &ctx.queue;
        // Assembled appearances reuse target textures, but each mesh has
        // its own vertices and morph ranges. Check whole-buffer bindings
        // against this device before allocating the upload buffers.
        if lib.meta.metahuman_actor.is_some() || lib.meta.metahuman_crowd.is_some() {
            let limits = d.limits();
            let cap = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
            for (name, bytes) in [
                ("vertices", std::mem::size_of_val(lib.vertices.as_slice())),
                ("indices", std::mem::size_of_val(lib.indices.as_slice())),
                ("hero attributes", std::mem::size_of_val(lib.hero_extra.as_slice())),
                ("morph headers", std::mem::size_of_val(lib.morph_headers.as_slice())),
                ("morph deltas", std::mem::size_of_val(lib.morph_deltas.as_slice())),
            ] {
                if bytes as u64 > cap {
                    return Err(anyhow!("MetaHuman actor {name}: {bytes} B exceeds device storage limit {cap} B"));
                }
            }
            if lib.atlases.len().max(lib.hd_heads.len()) > limits.max_texture_array_layers as usize {
                return Err(anyhow!("MetaHuman actor exceeds device texture layer limit"));
            }
        }
        let js = eo_agents::catalog::AgentsJs::load()?;
        let mesh_count = lib.meshes.len() as u32;
        if mesh_count > 511 || (mesh_count == 0 && !lib.models.is_empty()) {
            // the cull keeps the mesh in 9 bits of its record (511, was 255).
            return Err(anyhow!("agent library has {mesh_count} meshes (1..=511 supported for a nonempty library)"));
        }
        let init = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let contents = agent_upload_contents(bytes);
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let empty = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false })
        };
        use wgpu::BufferUsages as U;
        // (also read as storage by the lamp and headlight shadow maps' casters, light_shadow.rs,
        // and as BLAS input when hardware RT is enabled)
        let rt_on = crate::rt_scene::wanted() && d.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let blas_input = if rt_on { U::BLAS_INPUT } else { U::empty() };
        // (`--car-glass-master`) on, the draw's vertex copy carries each glass pane's class
        // in tag bits 24..27 (eo-agents automotive/glass.rs `tag_vertices`); off, the library's
        // vertices upload as before. `--car-day-glass` needs the classes too, and marks the parts
        // inside each cabin in the same bits (`tag_cabin`).
        // `--car-sharp-reflections` gives each pane the normals of one smooth sheet (`smooth_sheets`).
        let mut tagged_vertices: Vec<eo_agents::AgentVertex> = Vec::new();
        let (tag_panes, smooth_panes) = (car_glass_panes(), crate::rt_reflect::mirror::enabled());
        let vertex_bytes: &[u8] = if look.options.car_materials > 0 && (tag_panes || smooth_panes) {
            use eo_agents::automotive::glass;
            tagged_vertices = lib.vertices.clone();
            if tag_panes {
                let rules = glass::FrameRules::from_records().unwrap_or_else(|e| panic!("car glass records: {e:#}"));
                glass::tag_vertices(&mut tagged_vertices, lib, rules);
                if car_day_glass() {
                    let space = glass::CabinRules::from_records().unwrap_or_else(|e| panic!("car glass records: {e:#}"));
                    glass::tag_cabin(&mut tagged_vertices, lib, rules, space);
                }
            }
            if smooth_panes {
                glass::smooth_sheets(&mut tagged_vertices, lib, glass::SheetRules::from_records().unwrap_or_else(|e| panic!("car glass records: {e:#}")));
            }
            bytemuck::cast_slice(&tagged_vertices)
        } else {
            bytemuck::cast_slice(&lib.vertices)
        };
        let vbuf = init("agent-vertices", vertex_bytes, U::VERTEX | U::STORAGE | blas_input);
        drop(tagged_vertices);
        let live_rig = lib.hero_locomotion.as_ref().map(|r| [r.model, r.palette, r.joints])
            .or_else(|| lib.player_live_rig.as_ref().map(|r| [r.model, r.palette, r.joints]));
        let per_page = mesh_count != 0 && crate::props_page_cull::for_shadow_views(look.shadow_view_buffer());
        let skin_table = (per_page || (mesh_count != 0 && look.cluster_views)).then(|| {
            let skins = page_cull::Skins {
                models: &lib.models, meshes: &lib.meshes, indices: &lib.indices, vertices: &lib.vertices,
                bones: &lib.bones, clip_base: lib.meta.clip_base, clip_frames: lib.meta.clip_frames,
            };
            page_cull::SkinTable::new(d, &skins, look.cluster_views, live_rig)
        });
        let index_usage = U::INDEX | U::STORAGE | blas_input;
        let ibuf = skin_table.as_ref().and_then(|t| t.index_buffer(d, &lib.indices, index_usage))
            .unwrap_or_else(|| init("agent-indices", bytemuck::cast_slice(&lib.indices), index_usage));
        let dent_words = lib.dents.as_ref().filter(|_| rt_on && crate::agents_dents_rays::enabled());
        let mut rt_sources = Vec::new();
        let (rt_lib, rt_vehicle_models, rt_rail_doors) = if rt_on { build_vehicle_rt_library_from(lib, dent_words.map(|_| &mut rt_sources)) } else { (None, Vec::new(), Vec::new()) };
        let dented_rays = dent_words.and_then(|dents| crate::agents_dents_rays::DentedRays::new(dents, &rt_sources, |mesh| lib.meshes[mesh as usize].base_vertex));
        let rt_wardrobe = if rt_on { rt_wardrobe::Wardrobe::new(lib) } else { Default::default() };
        let (rt_person_lib, rt_person_models) = if rt_on { build_person_rt_library(lib, &rt_wardrobe) } else { (None, Vec::new()) };
        let rt_walk_styles = if lib.meta.motion.styled() { lib.meta.motion.styles.len() as u32 } else { 0 };
        let rt_sit_ranges = if rt_on { extract_sit_clip_ranges(lib) } else { Vec::new() };
        let rt_skin_src = if rt_on && crate::rt_match::skin() { build_skin_sources(lib, &rt_wardrobe) } else { None };
        let meshes = init("agent-meshes", bytemuck::cast_slice(&lib.meshes), U::STORAGE);
        // (`--car-lamps`) each body's rear lamps in its spare words, for the light gather (agents_lamps.wgsl)
        let models = {
            let mut data = if crate::look::shader_features().car_lamps {
                std::borrow::Cow::Owned(lib.models_with_rear_lamps())
            } else {
                std::borrow::Cow::Borrowed(lib.models.as_slice())
            };
            let features = crate::people_hero::hero_features();
            let portraits = features.people_portrait && features.live_pose;
            let mut solid = depth_first::wanted().then(depth_first::FittedLayers::default);
            for cast in lib.meta.metahuman_actor.iter().chain(&lib.meta.metahuman_crowd) {
                // Only the uploaded model uses this marker. Person contact anchors use pad.xy.
                let models = data.to_mut();
                for &id in &cast.models {
                    let model = &mut models[id as usize];
                    model.pad[3] = u32::from_le_bytes(*b"EOH1");
                    model.pad[2] = solid.as_mut().and_then(|layers| layers.layer(lib, model.meshes[0]))
                        .map_or(0, |layer| layer + 1);
                    // LOD0 also holds the full facial controls. A bystander
                    // outside the live slots only needs it above 1/8 screen.
                    if portraits && models[id as usize].meshes[1..].iter().all(|&i| {
                        lib.meshes.get(i as usize).is_some_and(|m| m.index_count > 0)
                    }) {
                        models[id as usize].wheel[0][3] = PORTRAIT_HEAD_M / (2.0 / 8.0);
                    }
                }
            }
            init("agent-models", bytemuck::cast_slice(data.as_ref()), U::STORAGE)
        };
        let palette = eo_agents::occupants::openings::reserve(eo_agents::wheel_grip::with_lock(eo_agents::cockpit::bones_with_table(lib)));
        let bones = init("agent-bones", bytemuck::cast_slice(&palette), U::STORAGE | U::COPY_DST);
        let (live_materials, material_bytes, writable) = crate::materials_live::LiveMaterials::new(lib);
        let materials = init("agent-materials", &material_bytes, if writable { U::STORAGE | U::COPY_DST } else { U::STORAGE });
        drop(material_bytes);
        // One object entry: the look's material class "painted" (draw.wgsl kind 0).
        let objects = init("agent-object", &[0u8; 64], U::STORAGE);
        let n = AGENT_CAPACITY as u64;
        let m = mesh_count as u64;
        let agents = empty("agents", (n + CAR_SCREEN_SLOTS) * 64, U::STORAGE | U::COPY_DST);
        let params = empty("agent-params", std::mem::size_of::<AgParams>() as u64, U::UNIFORM | U::COPY_DST);
        let params_c = empty("agent-params-camera", std::mem::size_of::<AgParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = empty("agent-frame", std::mem::size_of::<AgFrame>() as u64, U::UNIFORM | U::COPY_DST);
        let probe = rt_skin_src.as_ref().is_some_and(|s| s.player.is_some()) && crate::rt_match::player::witness();
        let records = empty("agent-records", n * VIEWS * 4, if probe { U::STORAGE | U::COPY_SRC } else { U::STORAGE });
        // Clips can inspect the existing camera list after the timed submission.
        // No copies or extra GPU allocations on ordinary play frames.
        let clip = std::env::args_os().any(|arg| arg == "--clip");
        let visible = empty("agent-visible", page_cull::visible_words(n * VIEWS, per_page) * 4, if probe || clip { U::STORAGE | U::COPY_SRC } else { U::STORAGE });
        let player_probe = probe.then(|| crate::rt_match::player::Probe::new(d, &records, &visible, lib));
        let counts = empty("agent-counts", m * VIEWS * 2 * 4, U::STORAGE | U::COPY_DST);
        let hist = empty("agent-hist", (3 * BINS + 12) * 4, U::STORAGE | U::COPY_DST);
        let cmds = empty("agent-draws", m * LISTS * DRAW_ARGS_BYTES, U::STORAGE | U::INDIRECT | U::COPY_SRC);
        let stats = empty("agent-stats", (STATS_WORDS * 4) as u64, U::STORAGE | U::COPY_DST | U::COPY_SRC);

        // Atlases: albedo (sRGB), normal, ORM; one layer per civilian family.
        // or the cooked BC chains (BC3 sRGB, BC5, BC1), decoded to RGBA8
        // on a device without BC textures.
        let res = lib.meta.atlas_res.max(1);
        let layers = (lib.atlases.len() as u32).max(1);
        let bc_levels = lib.atlases.first().filter(|a| !a.bc[0].is_empty()).map(|a| a.bc_levels);
        let bc_native = bc_levels.is_some() && d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let mips = bc_levels.unwrap_or(if res > 1 { res.ilog2() + 1 } else { 1 });
        let mut tex_bytes = 0u64;
        let formats = if bc_native {
            [wgpu::TextureFormat::Bc3RgbaUnormSrgb, wgpu::TextureFormat::Bc5RgUnorm, wgpu::TextureFormat::Bc1RgbaUnorm]
        } else {
            [wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rgba8Unorm]
        };
        let textures: Vec<wgpu::Texture> = formats
            .iter()
            .enumerate()
            .map(|(k, fmt)| {
                let t = d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(["agent-atlas-albedo", "agent-atlas-normal", "agent-atlas-orm"][k]),
                    size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layers },
                    mip_level_count: mips,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: *fmt,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                if bc_levels.is_some() {
                    // the cooked chains, level by level.
                    for (layer, a) in lib.atlases.iter().enumerate() {
                        let mut at = 0usize;
                        for mip in 0..mips {
                            let r = (res >> mip).max(4);
                            let n = eo_agents::skeleton::bc_level_bytes(k, r);
                            let Some(level) = a.bc[k].get(at..at + n) else { break };
                            at += n;
                            let origin = wgpu::Origin3d { x: 0, y: 0, z: layer as u32 };
                            let size = wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 };
                            if bc_native {
                                let blocks = r.div_ceil(4);
                                q.write_texture(wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip, origin, aspect: wgpu::TextureAspect::All }, level, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(blocks * (n as u32 / (blocks * blocks))), rows_per_image: Some(blocks) }, size);
                            } else {
                                let rgba = eo_agents::skeleton::bc_level_rgba(k, level, r);
                                q.write_texture(wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip, origin, aspect: wgpu::TextureAspect::All }, &rgba, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) }, size);
                            }
                        }
                    }
                    tex_bytes += (0..mips).map(|mp| if bc_native { eo_agents::skeleton::bc_level_bytes(k, (res >> mp).max(4)) as u64 } else { ((res >> mp).max(4) as u64).pow(2) * 4 }).sum::<u64>() * layers as u64;
                    return t;
                }
                for (layer, a) in lib.atlases.iter().enumerate() {
                    let chain = if k != 0 && eo_assets::cc0::rough_mips() {
                        let (normal, orm) = crate::authored::mip_chain_normal_orm(&a.maps[1], &a.maps[2], res as usize);
                        if k == 1 { normal } else { orm }
                    } else if k == 2 && crate::look::shader_features().physical_materials {
                        crate::authored::filtered_mips(&a.maps[k], res as usize, crate::authored::MipFilter::Orm)
                    } else {
                        crate::authored::mip_chain(&a.maps[k], res as usize, k == 0)
                    };
                    for (mip, level) in chain.iter().enumerate().take(mips as usize) {
                        let r = (res >> mip).max(1);
                        q.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                            level,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
                            wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
                        );
                    }
                }
                tex_bytes += (0..mips).map(|mp| ((res >> mp).max(1) as u64).pow(2) * 4).sum::<u64>() * layers as u64;
                t
            })
            .collect();
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("agent-atlas-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let cs = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }

        // Cull (its pipelines are made with the draws', `build_draws`).
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agent-cull-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, sbuf(true)),
                entry(2, cs, sbuf(true)),
                entry(3, cs, sbuf(true)),
                entry(4, cs, sbuf(false)),
                entry(5, cs, sbuf(false)),
                entry(6, cs, sbuf(false)),
                entry(7, cs, sbuf(false)),
                entry(8, cs, sbuf(false)),
                entry(9, cs, sbuf(false)),
                entry(10, cs, ubuf),
            ],
        });
        let cull_bg_for = |p: &wgpu::Buffer, label: &str| d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &cull_bgl,
            entries: &[
                bge(0, p),
                bge(1, &agents),
                bge(2, &models),
                bge(3, &meshes),
                bge(4, &records),
                bge(5, &visible),
                bge(6, &counts),
                bge(7, &hist),
                bge(8, &cmds),
                bge(9, &stats),
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: look.shadow_view_buffer(), offset: 0, size: Some(std::num::NonZeroU64::new(768).unwrap()) }),
                },
            ],
        });
        let cull_bg = cull_bg_for(&params, "agent-cull-bg");
        let cull_bg_c = cull_bg_for(&params_c, "agent-cull-bg-camera");
        let cull_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("agent-cull-layout"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        // the late camera cull binds the pyramid as group 1.
        let hzb_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("agent-cull-hzb-layout"), bind_group_layouts: &[Some(&cull_bgl), Some(late_bgl)], immediate_size: 0 });

        // The optional three body maps come first, then enamel, then steel.
        // Each brake layer is shared across the fleet, including vehicles
        // without an authored body atlas.
        let caliper_enabled = look.options.caliper_pbr && lib.materials.iter().any(|m| {
            use eo_agents::vehicles::{ROLE_BRAKE, role_of_flags};
            m.params[3] == -5. && role_of_flags(m.flags) == ROLE_BRAKE
        });
        let rotor_enabled = look.options.rotor_pbr && lib.materials.iter().any(|m| m.params[3] == -4.);
        let maps = lib.coupe_maps.as_ref().map(|a| a.as_slice()).unwrap_or_default();
        let layers = maps.len() + usize::from(caliper_enabled) + usize::from(rotor_enabled);
        let coupe_view = if layers > 0 {
            use crate::authored::{MipFilter, filtered_mips};
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("coupe-base-normal-orm"),
                size: wgpu::Extent3d { width: 4096, height: 4096, depth_or_array_layers: layers as u32 },
                mip_level_count: 13,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let filters = [MipFilter::Color, MipFilter::Linear, MipFilter::Orm];
            for layer in 0..layers {
                let w = rotor::SIZE as u32;
                let chain = if let Some(png) = maps.get(layer) {
                    let (width, height, rgba) = eo_agents::packed_glb::decode_png_rgba(png)?;
                    anyhow::ensure!((width, height) == (w, w), "expected a 4K coupe atlas");
                    filtered_mips(&rgba, rotor::SIZE, filters[layer])
                } else if caliper_enabled && layer == maps.len() {
                    filtered_mips(&caliper::bake(), rotor::SIZE, MipFilter::Linear)
                } else {
                    // (`--car-wheel-master`) the oxide raw: the shader clears its own track per axle
                    filtered_mips(&rotor::bake_with(crate::car_wheel_master::car_wheel_master()), rotor::SIZE, MipFilter::Linear)
                };
                for (mip, bytes) in chain.iter().enumerate() {
                    let side = w >> mip;
                    let origin = wgpu::Origin3d { x: 0, y: 0, z: layer as u32 };
                    q.write_texture(
                        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip as u32, origin, aspect: wgpu::TextureAspect::All },
                        bytes,
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * side), rows_per_image: Some(side) },
                        wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                    );
                    tex_bytes += bytes.len() as u64;
                }
            }
            view(&tex)
        } else {
            view(&textures[0])
        };
        let coupe_slot = entry(9, fs, wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false,
        });
        let coupe_binding = wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&coupe_view) };
        // (`--car-wear`, car_wear.rs) slots 10 and 11: the masks and their corner table (1 x 1 stand-ins here)
        let wear_slots = crate::car_wear::layout_entries();
        let wear_stand_in = crate::car_wear::WearGpu::stand_ins(d);
        let wear_bindings = [10, 11].map(|b| wgpu::BindGroupEntry { binding: b, resource: wgpu::BindingResource::TextureView(&wear_stand_in[b as usize - 10]) });
        // (`--car-glass-master`) binding 21, the models' glass frames, with `--car-materials`
        let glass_frames = car_glass_frames(d, q, lib, look.options.car_materials > 0);
        let glass_slot = entry(21, fs, wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
        });
        let glass_binding = glass_frames.as_ref().map(|v| wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(v) });
        // (`--car-wheel-master`, CM7) the tyres' maps and table at 23 and 24 with `--car-materials`,
        // the switch on or off (the lab turns it on live); no binding without materials
        let wheel_maps = crate::car_wheel_master::wheel_maps(d, q, lib, look.options.car_materials > 0);
        tex_bytes += wheel_maps.as_ref().map_or(0, |w| w.bytes);
        let wheel_slots: Vec<_> = wheel_maps.iter().flat_map(|_| crate::car_wheel_master::WheelMaps::layout_entries()).collect();
        let wheel_binds: Vec<_> = wheel_maps.iter().flat_map(|w| w.entries()).collect();
        // (`--car-decals`, car_decals.rs) slots 12 to 14: the sticker atlas and its table (stand-ins without it)
        let decals = crate::car_decals::DecalsGpu::new(d, q, lib);
        let decal_slots = crate::car_decals::layout_entries();
        let decal_bindings = [12, 13, 14].map(|b| wgpu::BindGroupEntry { binding: b, resource: wgpu::BindingResource::TextureView(&decals.views()[b as usize - 12]) });
        // (`--car-lamp-master`) binding 17, the bodies' lit lens areas, with `--car-materials`
        let lamp_areas = crate::car_lamp_master::area_view(d, q, lib, look.options.car_materials > 0);
        let lamp_slot: Vec<_> = lamp_areas.iter().map(|_| crate::car_lamp_master::area_layout_entry()).collect();
        let lamp_binding: Vec<_> = lamp_areas.iter().map(|v| wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(v) }).collect();
        // (`--car-surfaces`, car_surfaces.rs) slots 27 and 28 with `--car-materials` (a flat texel without it)
        let surfaces = (look.options.car_materials > 0).then(|| crate::car_surfaces::SurfaceGpu::new(d, q));
        tex_bytes += surfaces.as_ref().map_or(0, |s| s.bytes);
        let surface_slots: Vec<_> = surfaces.iter().flat_map(|_| crate::car_surfaces::SurfaceGpu::layout_entries()).collect();
        let surface_binds: Vec<_> = surfaces.iter().flat_map(|s| s.entries()).collect();
        // (`--car-wear`, CM3, car_age.rs) slots 25 and 26: the cars' state table and the imperfection textures (stand-ins without it)
        let age = crate::car_age::AgeGpu::new(d, lib);
        let age_slots = crate::car_age::layout_entries();
        let age_bindings = [25, 26].map(|b| wgpu::BindGroupEntry { binding: b, resource: wgpu::BindingResource::TextureView(&age.views()[b as usize - 25]) });
        // Agent data (group 2 of the colour and shadow pipelines).
        let vs = wgpu::ShaderStages::VERTEX;
        // (`--car-damage`) bindings 15 and 16 (agents_dents.rs) only with the library's dent weights.
        let dents = crate::agents_dents::DentGpu::new(d, q, lib.dents.as_ref(), lib.meshes.len(), AGENT_CAPACITY);
        let dent_layout = dents.as_ref().map(|_| crate::agents_dents::DentGpu::layout_entries());
        let dent_binds = dents.as_ref().map(|g| g.bind_entries());
        let data_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agent-data-bgl"),
            // Bindings 3..=5 (`ag_meshes`, `ag_bones`, `ag_visible`) are vertex-only; keeping them
            // out of FRAGMENT preserves headroom for `agent-car-rt-layout` under Metal's 29-buffer cap.
            entries: &[&[entry(0, vf, ubuf), entry(1, vf, sbuf(true)), entry(2, vf, sbuf(true)), entry(3, vs, sbuf(true)), entry(4, vs, sbuf(true)), entry(5, vs, sbuf(true)), coupe_slot, wear_slots[0], wear_slots[1], decal_slots[0], decal_slots[1], decal_slots[2], age_slots[0], age_slots[1]][..], glass_frames.as_ref().map(|_| glass_slot).as_slice(), &wheel_slots[..], &lamp_slot[..], &surface_slots[..]].concat().into_iter().chain(dent_layout.iter().flatten().cloned()).collect::<Vec<_>>(),
        });
        let data_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("agent-data-bg"),
            layout: &data_bgl,
            entries: &[&[bge(0, &params), bge(1, &agents), bge(2, &models), bge(3, &meshes), bge(4, &bones), bge(5, &visible), coupe_binding.clone(), wear_bindings[0].clone(), wear_bindings[1].clone(), decal_bindings[0].clone(), decal_bindings[1].clone(), decal_bindings[2].clone(), age_bindings[0].clone(), age_bindings[1].clone()][..], glass_binding.clone().as_slice(), &wheel_binds[..], &lamp_binding[..], &surface_binds[..]].concat().into_iter().chain(dent_binds.iter().flatten().cloned()).collect::<Vec<_>>(),
        });
        // Group 0 in draw.wgsl's layout, with the agents' own resources.
        let tex = |binding| {
            entry(binding, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false })
        };
        let (draw_features, gltf_maps) = crate::prepare_gltf_materials(ctx, bytemuck::cast_slice(&lib.materials), Some(&lib.gltf_maps))?;
        let layer_stub = empty("agent-cc0-layers-stand-in", 160, wgpu::BufferUsages::STORAGE);
        let table = crate::props::InstanceTable::new(d, &layer_stub);
        let mut draw_entries = vec![
            entry(0, vf, ubuf),
            entry(1, vf, sbuf(true)),
            entry(2, vf, sbuf(true)), // (the vertex stage: `agent_solid`'s parts, a fitted person's face)
            tex(3),
            tex(4),
            tex(5),
            entry(6, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            // look_light names the scene probe; agents keep the analytic sky
            // (their frame says no probe), so a 1 x 1 stand-in is bound.
            tex(14),
            entry(15, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            table.layout(),
            // Scanned surfaces on rail sections. The same slots as the street props.
            tex(17),
            tex(18),
            tex(19),
            entry(20, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            entry(22, fs, sbuf(true)),
        ];
        if let Some(view) = &gltf_maps {
            draw_entries.push(tex(42));
            tex_bytes += crate::gltf_map_bytes(view);
        }
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agent-draw-bgl"),
            entries: &draw_entries,
        });
        let probe_stand_in = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("agent-probe-stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let probe_view = view(&probe_stand_in); // facade
        let draw_parts = crate::props::DrawParts {
            gltf_maps,
            layout: draw_bgl.clone(),
            frame: frame.clone(),
            objects: objects.clone(),
            materials: materials.clone(),
            kit: [view(&textures[0]), view(&textures[1]), view(&textures[2])],
            sampler: sampler.clone(),
            // Until the scans are resident reuse the placeholder array and zeroed
            // storage buffer. The frame advertises no CC0 sets during this interval.
            cc0_tex: probe_view.clone(),
            cc0_layers: layer_stub,
            probe: probe_view,
            table,
        };
        let draw_bg = draw_parts.bind(d, "agent-draw-bg", None);
        let has_rail = lib.models.iter().any(|m| m.skeleton == eo_agents::rail::RAIL);
        let (draw_features, _) = agent_material_features(lib, 0..mesh_count, draw_features);
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("agent-draw-layout"),
            bind_group_layouts: &[Some(&draw_bgl), Some(look.main_bind_group_layout()), Some(&data_bgl)],
            immediate_size: 0,
        });
        let attrs = AgentPipes::ATTRS;
        let stride = std::mem::size_of::<AgentVertex>() as u64;
        // (`--car-finish`, `--car-signals`) keep cars and people in separate compile-time
        // WGSL `const` modules (`AG_PIPE` 1 vs 2) so naga/Metal fold dead branches before
        // AIR lowering and stay well within Apple Metal's compiler IR limits.
        let sf = crate::look::shader_features();
        let receive = ctx.ray_query && !debug_ids && sample_count == 1 && crate::rt_composite::receivers_enabled();
        let split_pipes = sf.car_finish || sf.car_signals || receive || (sf.car_rt && lib.meta.workshop_id.is_some());
        let split_mode = agent_split_mode();
        // (`--car-split`) the opt-in split keeps the dog's ground marks in the people's
        // range too, so the play look's library builds the car-only module, the receiver
        // and the traced car pipelines; the default path stays as before.
        let split = if split_pipes { person_mesh_split_with(lib, marks_split(split_mode)) } else { None };
        eprintln!("agents: person split {split:?} (mode {split_mode}, plain {:?}, meshes {mesh_count})", person_mesh_split(lib));
        let fs = if debug_ids { "agent_fs_ids" } else { "agent_fs" };
        let people = lib.models.iter().any(|m| m.class == eo_agents::CLASS_PERSON);
        let atlas_side = has_atlas_side(lib);
        // With the optional cast absent, even the shared forward module
        // can drop the people atlas and skin branches before Metal lowers
        // the vehicle material and virtual shadow code. The mixed module
        // still selects the rail, film, wear and contact features as usual.
        let vehicles_only = !people && !atlas_side && lib.atlases.is_empty()
            && lib.models.iter().all(|m| m.class == eo_agents::CLASS_VEHICLE);
        let workshop = lib.meta.workshop_id.is_some();
        let cars = if split_pipes && (split.is_some() || !atlas_side) { 1u32 } else { 0u32 };
        // what the builder reads of the library: the people's features from their first mesh
        // (AG_HAS_RAIL also controls subway rider lighting, even if the train meshes themselves
        // are all in the vehicle range), the cars' rail
        let people_features = |k: u32| {
            let mut f = agent_material_features(lib, k..mesh_count, sf).0;
            // (`--muni-lrv4`) the one mapped body drawn in the people's range
            if rail_lrv4::id(lib).is_some() { f.pbr = draw_features.pbr; }
            (k, f)
        };
        let people_split = split.map(people_features);
        // An eligible library is immutable over a shader rebuild. Check its
        // mesh and material ownership here, outside the per-frame draw.
        let opaque_people = split.filter(|_| receive && split_mode != 1 && !workshop
            && people_receiver::supports(&sf)
            && people_receiver::enabled())
            .and_then(|k| people_ranges::plan(lib, k, mesh_count))
            .map(std::sync::Arc::new);
        // (perf lab, `EO_LAB_DIR`) the split the dog's ground marks took away (`split_alt`).
        let alt_split = (crate::lab::enabled() && split_mode == 0 && split.is_none() && split_pipes).then(|| person_mesh_split_with(lib, true)).flatten().map(people_features);
        let (_, car_rail) = agent_material_features(lib, 0..split.unwrap_or(mesh_count), draw_features);
        // the agents' screen motion for the temporal resolve (single-sample, no ids).
        let prev_vel_on = sf.taa_polish || sf.motion_blur || sf.metalfx;
        let vel_on = sample_count == 1 && !debug_ids;
        let prev_bgl = (vel_on && prev_vel_on).then(|| {
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("agent-vel-prev-bgl"),
                entries: &[entry(0, wgpu::ShaderStages::VERTEX, sbuf(true)), entry(1, wgpu::ShaderStages::VERTEX, sbuf(true))],
            })
        });
        // Shadow casters' view.
        let view_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agent-shadow-view-bgl"),
            entries: &[entry(0, wgpu::ShaderStages::VERTEX, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None })],
        });
        // Reuse the colour pass's material records, albedo array and
        // sampler. The shadow pass has no use for its other bindings.
        let shadow_atlas_layout = (sf.virtual_shadow_maps && !lib.atlases.is_empty() && atlas_side).then(|| {
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("agent-shadow-atlas-layout"),
                entries: &[entry(0, wgpu::ShaderStages::FRAGMENT, sbuf(true)), tex(1),
                    entry(2, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering))],
            })
        });
        let shadow_atlas = shadow_atlas_layout.as_ref().map(|layout| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("agent-shadow-atlas"),
                layout,
                entries: &[bge(0, &materials),
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&draw_parts.kit[0]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) }],
            })
        });
        // (`--car-contact`) the cars' occlusion of the street, appended only with the switch on.
        let cars_contact_on = look.options.car_contact > 0;
        // (`--people-depth-contact`) the people's ground contact in the same pass, on its depth
        let people_depth_on = people_depth_contact();
        let contact_on = cars_contact_on || people_depth_on;
        // (`--car-split`) what each list's draws hold (agents_car_split.rs), for the car-only
        // module (the vehicles' meshes) and for the mixed module (every mesh). The builder reads
        // `car_split()` itself, so the resident lab builds each side with its own `car_split`.
        let car_kinds = car_split::list_kinds(lib, 0..split.unwrap_or(mesh_count));
        let mixed_kinds = car_split::list_kinds(lib, 0..mesh_count);
        // (`--agent-shaders-by-kind`) what each receiver's draws hold (agents/by_kind.rs)
        let car_facts = by_kind::wanted().then(|| by_kind::facts(lib, 0..split.unwrap_or(mesh_count))).flatten();
        let people_facts = opaque_people.as_ref().filter(|_| by_kind::wanted()).and_then(|plan| by_kind::range_facts(lib, &plan.early));
        // Every pipeline made of the agents' WGSL, from the sources in force when called (the
        // resident lab keeps it: `lab_draws_build`). `compact`: the reduced lighting; `scoped`:
        // the opaque pair's errors caught here (start-up's Metal fallback), else left to the caller.
        let dents_on = dents.is_some(); // (`--car-damage`) every agent vertex stage follows the dents
        let glass_pairs = crate::early_tests::GlassPairs::default(); // (`--glass-early-tests`)
        let build_draws = {
            let lamp_taps = look.lamp_receivers.is_some();
            let glass_pairs = glass_pairs.clone();
            let (d, draw_bgl, main_bgl, data_bgl, draw_layout, prev_bgl, view_bgl, cull_layout, hzb_layout) =
                (d.clone(), draw_bgl.clone(), look.main_bind_group_layout().clone(), data_bgl.clone(), draw_layout.clone(), prev_bgl.clone(), view_bgl.clone(), cull_layout.clone(), hzb_layout.clone());
            move |compact: bool, scoped: bool| -> Result<LabAgentDraws> {
                crate::look::with_shader_features(sf, || {
                    let d = &d;
                    let draw_source_for_pass = || {
                        let src = mixed_draw_source(draw_features, people, has_rail, contact_on, dents_on);
                        if vehicles_only && cars == 0 {
                            src.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1)
                        } else {
                            src
                        }
                    };
                    let draw_src = crate::light_samples::lamp_receivers::people(draw_source_for_pass(), lamp_taps);
                    let film_module = film_depth_source(draw_source_for_pass)
                        .map(|src| crate::pipeline_threads::module(d, Some(draw_module_label()), &src));
                    let draw_module = crate::pipeline_threads::module(&d, Some(draw_module_label()), &draw_src);
                    let pipes = AgentPipes { device: d.clone(), module: draw_module.clone(), layout: draw_layout.clone(), sample_count, debug_ids, glass_pairs: glass_pairs.clone() };
                    // Cars (`AG_PIPE = 1u`) never enter subway stations or interior-volume buildings (garages
                    // use `GL_ENCLOSURE_EYE` and tunnels use the separate `bore` pipelines) and never draw
                    // people. Build the car-only module without `InteriorVolume`, people shading/bounce/lamps,
                    // or ground-contact entry points so `agent-opaque` and `agent-opaque-car-rt` stay well
                    // under Apple AGX's MTLCompilerService IR limit.
                    let make_cars_src = || {
                        // Keep the original rail branch layout in the forward pipeline.
                        // Removing it from mixed libraries can abort Metal compilation.
                        let mut car_sf = draw_features;
                        car_sf.interior_volumes = false;
                        car_sf.station = false;
                        car_sf.supermarket = false;
                        car_sf.interior_pbr = false;
                        car_sf.house_cycles_pbr = false;
                        let mut src = format!(
                            "{}\nconst SF_PEOPLE_SHADING: bool = false;\nconst SF_PEOPLE_BOUNCE: bool = false;\nconst SF_PEOPLE_LAMPS: bool = false;\n{}\n{}\n{}\n{}\n{}",
                            crate::look::with_shader_features(draw_features, || agents_city_source_for(false, false)),
                            car_wgsl(),
                            crate::wgsl!("agents_types.wgsl"),
                            crate::wgsl!("agents_common.wgsl"),
                            crate::look::with_shader_features(car_sf, || rail_variant(depth_first::position(with_car_screen(eo_data::drive_next::on("car-hud"), crate::car_wear::source(crate::car_records::apply(crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")))))), has_rail)),
                            crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                        );
                        if npc_fade() {
                            src = src.replacen("const SF_NPC_FADE: bool = false;", "const SF_NPC_FADE: bool = true;", 1);
                        }
                        if crate::rt_reflect::mirror::enabled() {
                            src = coat_lamps(src);
                        }
                        // (`--car-wear`) the masks' code and its `enable` with the switch alone (car_wear.rs), over the dents' splice
                        crate::car_wear::module(crate::agents_dents::splice_if(src.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1), dents_on))
                    };
                    let cars_draw_src = (cars == 1).then(make_cars_src);
                    // (`--car-split`) the cars' module per list, compiled for the materials that list's
                    // draws hold (agents_car_split.rs): (opaque list, glass list). None: one module as before.
                    let car_split_src = cars_draw_src.as_ref().filter(|_| car_split::car_split()).and_then(|cars| {
                        let (opaque, glass) = car_kinds;
                        match (car_split::specialise(cars, opaque), car_split::specialise(cars, glass)) {
                            (Some((o, no)), Some((g, ng))) => {
                                eprintln!(
                                    "car split: on: opaque list ({}; {no} look_light tests read through its kinds; {} KB of WGSL), glass list ({}; {ng} tests; {} KB), one module {} KB before",
                                    opaque.describe(), o.len() / 1024, glass.describe(), g.len() / 1024, cars.len() / 1024
                                );
                                Some((o, g))
                            }
                            _ => {
                                eprintln!("car split: off: a constant or look_light is missing from the cars' shader (one module as before)");
                                None
                            }
                        }
                    });
                    // (`--car-split`) without a car-only module the mixed module draws every agent's two
                    // lists (meshes 0..mesh_count); its colour pipelines are compiled per list the same way.
                    // The velocity, contact and bore pipelines keep the one module.
                    let mixed_split_src = (cars_draw_src.is_none() && car_split::car_split()).then(|| {
                        let (opaque, glass) = mixed_kinds;
                        match (car_split::specialise(&draw_src, opaque), car_split::specialise(&draw_src, glass)) {
                            (Some((o, no)), Some((g, ng))) => {
                                eprintln!(
                                    "car split: on (no car-only module: the mixed module per list): opaque list ({}; {no} look_light tests read through its kinds; {} KB of WGSL), glass list ({}; {ng} tests; {} KB), one module {} KB before",
                                    opaque.describe(), o.len() / 1024, glass.describe(), g.len() / 1024, draw_src.len() / 1024
                                );
                                Some((o, g))
                            }
                            _ => {
                                eprintln!("car split: off: a constant or look_light is missing from the mixed shader (one module as before)");
                                None
                            }
                        }
                    }).flatten();
                    // People (`AG_PIPE = 2u`) never draw vehicle paint/signals/lamps/panels; strip dead car
                    // code and ground-contact entry points from `agent-opaque-people` while keeping 100%
                    // `InteriorVolume` + `people_shading` + `people_bounce` + `people_lamps` active.
                    let make_people_module = |people_features: crate::look::ShaderFeatures| {
                        let src = people_source(people_features, people_shading_wgsl(), sf.interior_volumes, people, has_rail);
                        let src = crate::light_samples::lamp_receivers::people(src, lamp_taps);
                        (crate::pipeline_threads::module(&d, Some(draw_module_label()), &src), src)
                    };
                    // An interrupted Metal compiler can return a pipeline handle that
                    // invalidates every later submit. Detect it before publishing the
                    // pipeline (`scoped`). Propagate unrelated errors and any failed recovery.
                    let scopes = scoped.then(|| (d.push_error_scope(wgpu::ErrorFilter::Validation), d.push_error_scope(wgpu::ErrorFilter::Internal)));
                    let reduced = compact.then(|| crate::agents_dents::splice_if(compact_agent_source(people, cars == 1 || !atlas_side), dents_on));
                    let module = reduced.as_ref().or(cars_draw_src.as_ref()).map(|src| d.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(draw_module_label()), source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
                    }));
                    let module = module.as_ref().unwrap_or(&draw_module);
                    // (`--car-split`) each list from its own module (the compact retry keeps one)
                    let lists = car_split_src.as_ref().or(mixed_split_src.as_ref()).filter(|_| !compact).map(|(o, g)| {
                        let make = |src: &String| d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(draw_module_label()), source: wgpu::ShaderSource::Wgsl(src.as_str().into()) });
                        (make(o), make(g))
                    });
                    let (opaque_module, glass_module) = lists.as_ref().map_or((module, module), |(o, g)| (o, g));
                    // the glass module's text (`make_glass`)
                    let glass_wgsl = lists.is_some().then(|| car_split_src.as_ref().or(mixed_split_src.as_ref()).map(|(_, g)| g)).flatten()
                        .or(reduced.as_ref()).or(cars_draw_src.as_ref()).unwrap_or(&draw_src);
                    let (opaque, glass) = (pipes.make_with_module(opaque_module, "agent-opaque", fs, false), pipes.make_glass(&pipes.layout, glass_module, glass_wgsl, "agent-glass", fs));
                    if let Some((validation, internal)) = scopes {
                        let errors = [pollster::block_on(internal.pop()), pollster::block_on(validation.pop())];
                        if let Some(err) = errors.into_iter().flatten().next() {
                            return Err(anyhow!("agent pipeline: {err}"));
                        }
                    }
                    // (`agent_solid`) the depth of the mixed list's solid part, by the list's own vertex stage
                    let solid_depth = (depth_first::wanted() && people_split.is_none() && !debug_ids).then(|| {
                        let src = reduced.as_ref().or(car_split_src.as_ref().or(mixed_split_src.as_ref()).filter(|_| !compact).map(|(o, _)| o)).or(cars_draw_src.as_ref()).unwrap_or(&draw_src);
                        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(draw_module_label()), source: wgpu::ShaderSource::Wgsl(depth_first::source(src).into()) });
                        let none = [Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() })];
                        pipes.make_for_depth(&pipes.layout, &module, "agent-solid-depth", "agent_fs_depth", false, SOLID_DEPTH_BIAS, &none)
                    });
                    // The opaque receiver uses the untraced car module. Tracing here
                    // as well as in the composite would count a reflection twice.
                    // Workshop mirrors need the off-screen ray from each glass sample.
                    // Keep traced cars in the forward pass instead of drawing their
                    // opaque surfaces first with the untraced composite receiver.
                    let trace_workshop = workshop && sf.car_rt && !compact && !car_rt_maps();
                    // (`--car-split`) it draws the opaque list: that list's module
                    let mut receiver_depth = None;
                    let mut receiver_by_kind = None;
                    let receiver = car_split_src.as_ref().map(|(o, _)| o).or(cars_draw_src.as_ref()).filter(|_| receive && !trace_workshop && split_mode != 1).map(|cars| {
                        // The additional G-buffer outputs increase register pressure.
                        // Keep station shading out of this pipeline if every train is
                        // drawn in the separate range after the first person mesh.
                        let (input, shade) = crate::car_wear::receiver_entry(); // (`--car-wear`) the masks in `fs_rtg` too
                        let src = rail_variant(opaque_receiver_source(cars, input, shade), car_rail);
                        if let Some(by) = car_facts.and_then(|f| by_kind::cars(&src, f)) {
                            receiver_by_kind = pipes.make_receiver_by_kind(&draw_layout, &by, "agent-car-receiver");
                        }
                        // (`--agents-depth-first`) the cars' solid depth, by the receiver's own vertex stage
                        receiver_depth = depth_first::wanted().then(|| pipes.make_solid_depth(&draw_layout, &src, "agent-car-receiver-depth"));
                        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(draw_module_label()),
                            source: wgpu::ShaderSource::Wgsl(src.into()),
                        });
                        pipes.make_for_targets(&draw_layout, &module, "agent-car-receiver", "fs_rtg", false, &crate::rt_composite::receiver_targets())
                    });
                    let mut people_receiver = None;
                    let people_pipes = people_split.map(|(k, f)| {
                        let (m, src) = make_people_module(f);
                        if let Some(plan) = opaque_people.as_ref().filter(|_| !compact && receiver.is_some()) {
                            people_receiver = people_receiver::Receiver::build(&pipes, &src, plan, people_facts);
                        }
                        (k, pipes.make_with_module(&m, "agent-opaque-people", fs, false), pipes.make_glass(&pipes.layout, &m, &src, "agent-glass-people", fs))
                    });
                    // (perf lab, `EO_LAB_DIR`) the split the dog's ground marks took away, as a second set of
                    // pipelines the lab picks per frame (`agent_split` 1): the cars' and the people's own
                    // modules, every agent still drawn after the composite, no receiver, no traced cars.
                    let split_alt = match alt_split.filter(|_| !compact) {
                        Some((k, f)) => {
                            let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
                            let internal = d.push_error_scope(wgpu::ErrorFilter::Internal);
                            let cars_mod = crate::pipeline_threads::module(&d, Some(draw_module_label()), &make_cars_src());
                            let (people_mod, _) = make_people_module(f);
                            let set = SplitAlt {
                                opaque: pipes.make_with_module(&cars_mod, "agent-opaque-alt", fs, false),
                                glass: pipes.make_with_module(&cars_mod, "agent-glass-alt", fs, true),
                                people: (k, pipes.make_with_module(&people_mod, "agent-opaque-people-alt", fs, false), pipes.make_with_module(&people_mod, "agent-glass-people-alt", fs, true)),
                            };
                            let errors = [pollster::block_on(internal.pop()), pollster::block_on(validation.pop())];
                            match errors.into_iter().flatten().next() {
                                Some(err) => {
                                    eprintln!("agents: lab split set not built ({err})");
                                    None
                                }
                                None => {
                                    eprintln!("agents: lab split set built (first person mesh {k})");
                                    Some(set)
                                }
                            }
                        }
                        None => None,
                    };
                    let contact = contact_on.then(|| crate::agents_contact::Contact::new(d, &draw_module, [&draw_bgl, &main_bgl, &data_bgl], cars_contact_on, people_depth_on));
                    // the agents' screen motion (single-sample, no ids).
                    let make_vel = |layout: &wgpu::PipelineLayout, label: &str, fs_entry: &str, bias: wgpu::DepthBiasState| {
                        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some(label),
                            layout: Some(layout),
                            vertex: wgpu::VertexState {
                                module: &draw_module,
                                entry_point: Some("agent_vel_vs"),
                                compilation_options: Default::default(),
                                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                            },
                            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                            depth_stencil: Some(wgpu::DepthStencilState {
                                format: DEPTH_FORMAT,
                                depth_write_enabled: Some(false),
                                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                                stencil: Default::default(),
                                bias,
                            }),
                            multisample: Default::default(),
                            fragment: Some(wgpu::FragmentState {
                                module: &draw_module,
                                entry_point: Some(fs_entry),
                                compilation_options: Default::default(),
                                targets: &[Some(wgpu::ColorTargetState { format: crate::sky::vel_format(), blend: None, write_mask: wgpu::ColorWrites::ALL })],
                            }),
                            multiview_mask: None,
                            cache: None,
                        })
                    };
                    let opaque_bias = wgpu::DepthBiasState { constant: 4, slope_scale: 1.0, clamp: 0.0 };
                    let (velocity, velocity_glass) = match (vel_on, &prev_bgl) {
                        (true, Some(prev_bgl)) => {
                            let vel_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                                label: Some("agent-vel-layout"),
                                bind_group_layouts: &[Some(&draw_bgl), Some(&main_bgl), Some(&data_bgl), Some(prev_bgl)],
                                immediate_size: 0,
                            });
                            (Some(make_vel(&vel_layout, "agent-velocity", "agent_vel_fs", opaque_bias)), Some(make_vel(&vel_layout, "agent-velocity-glass", "agent_vel_glass_fs", Default::default())))
                        }
                        (true, None) => (Some(make_vel(&draw_layout, "agent-velocity", "agent_vel_fs", opaque_bias)), None),
                        (false, _) => (None, None),
                    };
                    // (`--people-contact`) the people's ground occlusion: a quad on the
                    // ground round each person within reach, multiplying the lit frame
                    // (dst x src), depth-tested and not written, after the opaque agents.
                    // (`--people-depth-contact`: drawn in the contact pass on the depth instead)
                    let people_contact = (people_ground_pass() && !people_depth_on).then(|| {
                        let color = wgpu::ColorTargetState {
                            format: crate::look::HDR_FORMAT,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
                                alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        };
                        let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() };
                        let targets_ids = [Some(color.clone()), Some(ids)];
                        let targets = [Some(color)];
                        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some("agent-contact"),
                            layout: Some(&draw_layout),
                            vertex: wgpu::VertexState { module: &draw_module, entry_point: Some("agent_contact_vs"), compilation_options: Default::default(), buffers: &[] },
                            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                            depth_stencil: Some(wgpu::DepthStencilState {
                                format: DEPTH_FORMAT,
                                depth_write_enabled: Some(false),
                                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                                stencil: Default::default(),
                                bias: Default::default(),
                            }),
                            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                            fragment: Some(wgpu::FragmentState {
                                module: &draw_module,
                                entry_point: Some(if debug_ids { "agent_contact_fs_ids" } else { "agent_contact_fs" }),
                                compilation_options: Default::default(),
                                targets: if debug_ids { &targets_ids } else { &targets },
                            }),
                            multiview_mask: None,
                            cache: None,
                        })
                    });
                    // Shadow casters.
                    let mut shadow_src = format!("{}\n{}\n{}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::wgsl!("agents_shadow.wgsl"));
                    if npc_fade() {
                        shadow_src = shadow_src.replacen("const SF_NPC_FADE: bool = false;", "const SF_NPC_FADE: bool = true;", 1);
                    }
                    let shadow_src = crate::agents_dents::splice_if(shadow_src, dents_on); // (`--car-damage`) the cascades follow the dents
                    let shadow_module = crate::pipeline_threads::module(&d, Some("agents_shadow.wgsl"), &shadow_src);
                    let shadow_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("agent-shadow-layout"),
                        bind_group_layouts: &[Some(&view_bgl), shadow_atlas_layout.as_ref(), Some(&data_bgl)],
                        immediate_size: 0,
                    });
                    let shadow_with = |label: &str, bias: wgpu::DepthBiasState| {
                        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some(label),
                            layout: Some(&shadow_layout),
                            vertex: wgpu::VertexState {
                                module: &shadow_module,
                                entry_point: Some(if shadow_atlas_layout.is_some() { "agent_shadow_atlas_vs" } else { "agent_shadow_vs" }),
                                compilation_options: Default::default(),
                                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                            },
                            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                            depth_stencil: Some(wgpu::DepthStencilState {
                                format: crate::look::SHADOW_FORMAT,
                                depth_write_enabled: Some(true),
                                depth_compare: Some(wgpu::CompareFunction::Less),
                                stencil: Default::default(),
                                bias,
                            }),
                            multisample: Default::default(),
                            fragment: shadow_atlas_layout.as_ref().map(|_| wgpu::FragmentState {
                                module: &shadow_module,
                                entry_point: Some("agent_shadow_atlas_fs"),
                                compilation_options: Default::default(),
                                targets: &[],
                            }),
                            multiview_mask: None,
                            cache: None,
                        })
                    };
                    let shadow = shadow_with("agent-shadow", Default::default());
                    let shadow_sloped = shadow_with(
                        "agent-shadow (slope bias)",
                        wgpu::DepthBiasState { constant: 1, slope_scale: crate::look::SLOPE_BIAS_SCALE, clamp: crate::look::SLOPE_BIAS_CLAMP },
                    );
                    // Cull.
                    // (`--npc-hero`) the heroes' claim on the camera view (`// sf:NPC_HERO+` blocks), compiled in only with it.
                    let cull_wgsl = crate::look::sf_select(crate::wgsl!("agents_cull.wgsl"));
                    let cull_src = format!("{}\n{}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", crate::wgsl!("agents_types.wgsl"), cull_wgsl);
                    // the camera view after the pyramid (occlusion.wgsl's `hzb_occluded`).
                    let hzb_src = format!(
                        "{}\n{}\nstruct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return hzb_occluded(mn, mx, ag.view_proj, hzb_info.screen.xy); }}\n",
                        crate::wgsl!("agents_types.wgsl"),
                        cull_wgsl,
                        crate::occlusion::OCCLUSION_WGSL
                    );
                    let cull_module = crate::pipeline_threads::module(&d, Some("agents_cull.wgsl"), &cull_src);
                    let hzb_module = crate::pipeline_threads::module(&d, Some("agents_cull.wgsl (hzb)"), &hzb_src);
                    let compute = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, e: &str| {
                        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(layout), module, entry_point: Some(e), compilation_options: Default::default(), cache: None })
                    };
                    let cull = ["classify", "cutoffs", "assign", "offsets", "scatter"].map(|e| compute(&cull_layout, &cull_module, e));
                    let cull_c = ["assign", "offsets", "scatter"].map(|e| compute(&hzb_layout, &hzb_module, e));
                    // (`--car-split`) the traced cars are made from the opaque list's module and the glass list's
                    let (cars_src, cars_glass_src) = match car_split_src {
                        Some((o, g)) => (Some(o), Some(g)),
                        None => (cars_draw_src, None),
                    };
                    Ok(LabAgentDraws {
                        module: draw_module,
                        film_module,
                        cars_src,
                        cars_glass_src,
                        opaque,
                        glass,
                        receiver,
                        receiver_by_kind,
                        people_receiver,
                        people_pipes,
                        split_alt,
                        solid_depth,
                        receiver_depth,
                        contact,
                        velocity,
                        velocity_glass,
                        people_contact,
                        shadow,
                        shadow_sloped,
                        cull,
                        cull_c,
                        bore: None,
                        car_rt: None,
                        hero: None,
                    })
                })
            }
        };
        let require_full = std::env::var("EO_REQUIRE_FULL_AGENT_PIPELINES").as_deref() == Ok("1");
        let mut compact = std::env::var("EO_COMPACT_AGENT_PIPELINES").as_deref() == Ok("1");
        anyhow::ensure!(!require_full || !compact, "full agent pipeline required but compact pipeline requested");
        let mut compact_pipeline = compact.then_some("requested by EO_COMPACT_AGENT_PIPELINES");
        // Only the inner opaque/glass scope can request compact lighting.
        // The receiver, people and remaining draws must succeed in either mode.
        // Live reload calls build_draws directly under the outer lab scopes.
        let draws = crate::pipeline_threads::checked(d, || match build_draws(compact, true) {
            Err(e) if !require_full && !compact && e.to_string().contains("XPC_ERROR_CONNECTION_INTERRUPTED") => {
                compact = true;
                compact_pipeline = Some("Metal interrupted full agent pipeline compilation; the shader features are off: car materials, and with them --car-paint-master, --car-glass-master and --car-wheel-master, and the lamps' measured lens areas");
                eprintln!("gpu: Metal interrupted agent pipeline compilation, retrying with compact agent lighting: its shader features are off, so the cars draw without their own materials, and without --car-paint-master, --car-glass-master, --car-wheel-master and the lamps' measured lens areas where those were on");
                build_draws(true, true)
            }
            result => result,
        })?;
        eprintln!("agents: car receiver ready={}, eligible={receive}, restir_di={}, compact={compact}", draws.receiver.is_some(), sf.restir_di);
        let lab_build: Option<LabAgentBuild> = crate::lab::enabled().then(|| (compact, sf, Box::new(build_draws) as _));
        let LabAgentDraws { module: draw_module, film_module, cars_src: cars_draw_src, cars_glass_src, opaque, glass, receiver, receiver_by_kind, people_receiver, people_pipes, split_alt, solid_depth, receiver_depth, contact, velocity, velocity_glass, people_contact: people_contact_pipe, shadow, shadow_sloped, cull, cull_c, .. } = draws;
        let pipes = AgentPipes { device: d.clone(), module: draw_module, layout: draw_layout, sample_count, debug_ids, glass_pairs };
        // (`--car-rt`) the cars' own module (`AG_PIPE` 1) kept for their traced pipelines (`enable_car_rt`).
        // With `--car-rt-maps`, the cars' maps (agents_car_rt.rs) and the cars' group 2 with them (bindings 6-8).
        if lib.meta.workshop_id.is_some() {
            eprintln!("workshop mirrors: requested={}, ray queries={}, car shader={}, maps={}, compact={}, vehicle range={:?}",
                sf.car_rt, ctx.ray_query, cars, car_rt_maps(), compact, split);
        }
        let car_rt_init = (!compact && sf.car_rt && cars == 1 && split_mode != 1).then(|| {
            // (the car-only module above: no `InteriorVolume` or people code, below the Apple AGX IR limit)
            // (`--car-split`) the opaque list's module, and the glass list's for the glass
            let (cars_src, glass) = (cars_draw_src.expect("cars == 1 builds the car-only module"), cars_glass_src);
            if !car_rt_maps() {
                return CarRtInit { cars: cars_src, glass, layouts: [draw_bgl.clone(), look.main_bind_group_layout().clone(), data_bgl.clone()], maps: None };
            }
            let probes = car_rt_maps::CarProbes::new(d, &agents, &models, &lib.models);
            let tex = |binding, sample_type| entry(binding, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false });
            let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
            let maps_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("agent-data-car-rt-maps-bgl"),
                // 3..=5 vertex-only as in `agent-data-bgl` (Metal's 29-buffer fragment cap)
                // (`--car-glass-master`) and 21, the glass frames, as in `agent-data-bgl`
                // (`--car-lamp-master`) and 17, the lit lens areas, as in `agent-data-bgl`
                entries: &[&[entry(0, vf, ubuf), entry(1, vf, sbuf(true)), entry(2, vf, sbuf(true)), entry(3, vs, sbuf(true)), entry(4, vs, sbuf(true)), entry(5, vs, sbuf(true)), tex(6, wgpu::TextureSampleType::Uint), tex(7, unfiltered), tex(8, unfiltered), coupe_slot, wear_slots[0], wear_slots[1], decal_slots[0], decal_slots[1], decal_slots[2], age_slots[0], age_slots[1]][..], glass_frames.as_ref().map(|_| glass_slot).as_slice(), &wheel_slots[..], &lamp_slot[..], &surface_slots[..]].concat().into_iter().chain(dent_layout.iter().flatten().cloned()).collect::<Vec<_>>(),
            });
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            let data_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("agent-data-car-rt-maps-bg"),
                layout: &maps_bgl,
                entries: &[&[bge(0, &params), bge(1, &agents), bge(2, &models), bge(3, &meshes), bge(4, &bones), bge(5, &visible), view(6, &probes.slots_view), view(7, &probes.hi_view), view(8, &probes.lo_view), coupe_binding, wear_bindings[0].clone(), wear_bindings[1].clone(), decal_bindings[0].clone(), decal_bindings[1].clone(), decal_bindings[2].clone(), age_bindings[0].clone(), age_bindings[1].clone()][..], glass_binding.as_slice(), &wheel_binds[..], &lamp_binding[..], &surface_binds[..]].concat().into_iter().chain(dent_binds.iter().flatten().cloned()).collect::<Vec<_>>(),
            });
            CarRtInit { cars: cars_src, glass, layouts: [draw_bgl.clone(), look.main_bind_group_layout().clone(), maps_bgl], maps: Some(CarRtMaps { data_bg, probes }) }
        });
        // (`--car-wear`) group 2 made again with the masks once a body's are ready: the agents'
        // own layout (target 0) and, with `--car-rt-maps`, the cars' (target 1)
        let wear = {
            use crate::car_wear::{Res, Target};
            let mut base: Vec<(u32, Res)> = [&params, &agents, &models, &meshes, &bones, &visible].into_iter().enumerate().map(|(i, b)| (i as u32, Res::Buffer(b.clone()))).collect();
            base.push((9, Res::View(coupe_view.clone())));
            base.extend(glass_frames.iter().map(|v| (21, Res::View(v.clone())))); // (`--car-glass-master`) with `--car-materials`
            base.extend(dents.iter().flat_map(|g| [(15, Res::Buffer(g.weights.clone())), (16, Res::Buffer(g.cars.clone()))])); // (`--car-damage`) as in `agent-data-bg`
            base.extend(wheel_maps.iter().flat_map(|w| w.views().map(|(b, v)| (b, Res::View(v))))); // (`--car-wheel-master`) as in `agent-data-bg`
            base.extend(decals.views().iter().zip(12..).map(|(v, b)| (b, Res::View(v.clone())))); // (`--car-decals`)
            base.extend(lamp_areas.iter().map(|v| (17, Res::View(v.clone())))); // (`--car-lamp-master`) with `--car-materials`
            base.extend(age.views().iter().zip(25..).map(|(v, b)| (b, Res::View(v.clone())))); // (`--car-wear`, CM3)
            base.extend(surfaces.iter().flat_map(|s| s.wear_base())); // (`--car-surfaces`) with `--car-materials`
            let mut targets = vec![Target { layout: data_bgl.clone(), base: base.clone(), label: "agent-data-bg-wear" }];
            if let Some((layout, m)) = car_rt_init.as_ref().and_then(|i| Some((i.layouts[2].clone(), i.maps.as_ref()?))) {
                base.extend([(6, &m.probes.slots_view), (7, &m.probes.hi_view), (8, &m.probes.lo_view)].map(|(b, v)| (b, Res::View(v.clone()))));
                targets.push(Target { layout, base, label: "agent-data-car-rt-maps-bg-wear" });
            }
            crate::car_wear::WearGpu::new(d, lib, targets)
        };
        let hero_player_model = live_rig.map(|r| r[0]);
        let hero_player_joints = live_rig.map_or(0, |r| r[2]);

        // the previous poses the velocity pipelines read (`--taa-polish`, `--motion-blur`).
        let (vel_prev_buf, vel_prev_live_bones_buf, vel_prev_bg) = match &prev_bgl {
            Some(prev_bgl) => {
                let prev_buf = d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("agent-prev-poses"),
                    size: AGENT_CAPACITY as u64 * std::mem::size_of::<AgPrevAgent>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let total_live_joints = hero_player_joints.max(1);
                let prev_live_bones_buf = d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("agent-prev-live-bones"),
                    size: u64::from(total_live_joints) * 48,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let prev_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("agent-vel-prev-bg"),
                    layout: prev_bgl,
                    entries: &[bge(0, &prev_buf), bge(1, &prev_live_bones_buf)],
                });
                (Some(prev_buf), Some(prev_live_bones_buf), Some(prev_bg))
            }
            None => (None, None, None),
        };

        let view_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("agent-shadow-view-bg"),
            layout: &view_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: look.shadow_view_buffer(), offset: 0, size: Some(std::num::NonZeroU64::new(80).unwrap()) }),
            }],
        });
        // (`--npc-hero`) the hero renderer, made only with them.
        let hero = if crate::people_hero::hero_features().any_enabled() && lib.models.iter().any(|m| m.class == eo_agents::CLASS_PERSON) {
            let atlas_views = [view(&textures[0]), view(&textures[1]), view(&textures[2])];
            Some(crate::people_hero::PeopleHeroGpu::new(ctx, look, lib, &vbuf, &ibuf, &bones, &materials, atlas_views, &view_bgl, sample_count, debug_ids)?)
        } else {
            None
        };
        let hero_bytes = hero.as_ref().map_or(0, |h| h.bytes);

        let lamp = |k: &str| js.hero_lamp.get(k).map(|l| (l.day as f32, l.night as f32)).unwrap_or((0.0, 0.0));
        let (tail, brake, head, ind) = (lamp("tail"), lamp("brake"), lamp("head"), lamp("indicator"));
        let bytes = [&vbuf, &ibuf, &meshes, &models, &bones, &materials, &objects, &agents, &params, &params_c, &frame, &records, &visible, &counts, &hist, &cmds, &stats].iter().map(|b| b.size()).sum::<u64>()
            + vel_prev_buf.as_ref().map_or(0, |b| b.size())
            + vel_prev_live_bones_buf.as_ref().map_or(0, |b| b.size())
            + tex_bytes
            + draw_parts.table.page_bytes()
            + hero_bytes
            + player_probe.as_ref().map_or(0, |p| p.bytes())
            + dents.as_ref().map_or(0, |g| g.bytes().0 + g.bytes().1);
        // (lighting) what the lamp and headlight shadow maps draw the agents with.
        let casters = crate::light_shadow::Casters { vertices: vbuf.clone(), indices: ibuf.clone(), instances: agents.clone(), models: models.clone(), meshes: meshes.clone(), data_bgl: data_bgl.clone(), data_bg: data_bg.clone() };
        // The clustered camera and optional virtual pages share one animation sweep.
        let (page_cull, camera_spans) = if let Some(table) = skin_table {
            let pages = per_page.then(|| page_cull::PeopleCull::new(
                d, &table, &agents, &cmds, &visible, look.shadow_view_buffer(), mesh_count, (n * VIEWS) as u32,
            ));
            let spans = page_cull::CameraCull::new(d, table, &agents, &cmds, &visible, &params, &stats);
            (pages, spans)
        } else {
            (None, None)
        };
        let register = |cast: &eo_agents::library::metahuman::Installed| -> Box<[PortraitRegistration]> {
            cast.models.iter().zip(&cast.names).filter_map(|(&model, name)| {
                let mesh = lib.meta.hero_models.iter().find(|h| h.model == model)?;
                Some(PortraitRegistration {
                    name: name.clone(),
                    hair: cast.portrait_hair_for(model),
                    speech_rig: cast.speech_rig_for(model),
                    near_mesh: cast.portrait_mesh_for(model),
                    manifest_sha256: cast.manifest_sha256.clone(),
                    fit_sha256: cast.fit_sha256.clone(),
                    stature_m: cast.stature_for(model),
                    model,
                    base_vertex: mesh.base_vertex,
                    vertices: mesh.vertex_count,
                    trace_skin_vertices: [0, 1].map(|lod| rt_skin_src.as_ref()
                        .and_then(|s| s.keys.get(&(model, lod))).map(|k| k.vcount)),
                })
            }).collect()
        };
        Ok(Self {
            software_vehicles: crate::ambient::VehicleFeed::new(ctx, look, &agents, lib),
            page_cull,
            camera_spans,
            enabled: AtomicBool::new(true),
            active: AtomicBool::new(false),
            player_probe,
            camera_scatter: clip.then(|| visible.clone()),
            #[cfg(test)]
            test_visible: visible,
            sampled_car_slots: std::sync::OnceLock::new(),
            sampled_people_slots: std::sync::OnceLock::new(),
            count: AtomicU32::new(0),
            mesh_count,
            glass_end: glass_draw_end(&lib.meshes),
            model_count: lib.models.len() as u32,
            // (a bus with `--bus-livery`'s schemes wears those)
            muni_model: if muni_livery() { lib.model(MUNI_LIVERY_BODY).filter(|&m| eo_agents::bus_livery::first_row(&lib.models[m as usize]).is_none()).map_or(0, |m| m + 1) } else { 0 },
            bus_sign: match (bus_sign(), lib.model(BUS_SIGN_BODY)) {
                (Some(mut w), Some(m)) => {
                    w[19] = m + 1;
                    w
                }
                _ => [0; 20],
            },
            tiers: Tiers::from_js(&js).with_car_detail(car_detail),
            clip_frames: lib.meta.clip_frames.map(|frames| frames.max(1)),
            clip_base: lib.meta.clip_base,
            reference_pose: Default::default(),
            primary_capture: Default::default(),
            lamps: ([tail.0, tail.1, brake.0, brake.1], [head.0, head.1, ind.0, ind.1], js.hero_lamp_day_running_floor as f32),
            vbuf,
            ibuf,
            agents,
            bones,
            hero_palette_offset: live_rig.map(|r| u64::from(r[1]) * 48),
            hero_palette_bytes: u64::from(hero_player_joints) * 48,
            hero_player_model,
            hero_player_joints,
            params,
            frame,
            counts,
            hist,
            cmds,
            stats,
            cull_bg,
            cull,
            params_c,
            cull_bg_c,
            cull_c,
            camera_late: AtomicBool::new(false),
            draw_bg,
            draw_parts,
            live_materials: std::sync::Mutex::new(live_materials),
            draw_bg_cc0: std::sync::OnceLock::new(),
            cc0_run: AtomicU32::new(0),
            data_bg,
            view_bg,
            shadow_atlas,
            preview_variant: (people, !atlas_side),
            opaque,
            receiver,
            receiver_by_kind,
            people_receiver,
            glass,
            people_pipes,
            split_alt,
            solid_depth,
            receiver_depth,
            bore: std::sync::OnceLock::new(),
            bore_live: AtomicBool::new(false),
            car_rt_init,
            car_rt: std::sync::OnceLock::new(),
            film_module,
            film_depth: std::sync::OnceLock::new(),
            lab_build,
            lab_rt_bgl: std::sync::OnceLock::new(),
            pipes,
            velocity,                // sky
            velocity_glass,
            vel_prev_buf,
            vel_prev_live_bones_buf,
            vel_prev_bg,
            prev_tracker: Mutex::new(PrevAgentTracker::default()),
            parked_casters: crate::light_shadow::ParkedCasters::new(&lib.models, look.options.lighting.light_shadows > 0),
            live_palette_hist: Mutex::new(LivePaletteHistory::default()),
            contact,
            models_buf: models.clone(), // sky
            shadow,
            shadow_sloped,
            people_contact: people_contact_pipe,
            hero,
            timing: Mutex::new(None),
            casters,
            dents,
            dented_rays,
            compact_pipeline,
            portraits: lib.meta.metahuman_actor.as_ref().map(register).unwrap_or_default(),
            residents: lib.meta.metahuman_crowd.as_ref().map(register).unwrap_or_default(),
            has_rail,
            turning: crate::wheel_blur::enabled().then(|| crate::wheel_blur::Turning::new(lib)),
            rt_lib,
            rt_vehicle_models,
            rt_lamp_models: lib.models.iter().map(|m| (m.class == eo_agents::CLASS_VEHICLE, m.carries_lamps())).collect(),
            rt_rail_doors,
            rt_vehicles: Mutex::new(Vec::new()),
            rt_person_lib,
            rt_wardrobe,
            rt_person_models,
            rt_walk_styles,
            rt_sit_ranges,
            rt_people: Mutex::new(Vec::new()),
            rt_skin_src,
            rt_skin_cands: Mutex::new(Vec::new()),
            bytes,
            wear,
            decals,
            age,
        })
    }

    /// (`--car-wear`) The masks' GPU bytes now, the masked bodies loaded, and those the library holds.
    pub fn car_wear_loaded(&self) -> (u64, usize, usize) {
        self.wear.loaded()
    }

    /// (`--car-wear`) Every masked body's masks now, on this thread (tests, captures); the
    /// bodies that failed, with why.
    pub fn car_wear_preload(&self, queue: &wgpu::Queue) -> Vec<String> {
        self.wear.preload(queue)
    }

    /// (`--car-decals`) The sticker atlas' and table's bytes on the GPU, and whether the atlas is in.
    pub fn car_decals_loaded(&self) -> (u64, bool) {
        self.decals.loaded()
    }

    /// (`--car-wear`, CM3) The cars' state table's and imperfection textures' bytes on the GPU,
    /// and whether the textures are in.
    pub fn car_age_loaded(&self) -> (u64, bool) {
        self.age.loaded()
    }

    /// (`--car-wear`, CM3) The textures and the table now, on this thread (tests, captures); why not, if not.
    pub fn car_age_preload(&self, queue: &wgpu::Queue) -> Option<String> {
        self.age.preload(queue)
    }

    /// (`--car-decals`) The atlas now, on this thread (tests, captures); why not, if not.
    pub fn car_decals_preload(&self, queue: &wgpu::Queue) -> Option<String> {
        self.decals.preload(queue)
    }

    /// (tests) Whether the cars' opaque surfaces have the G-buffer receiver's pipeline
    /// (rt_composite.rs `fs_rtg`), which draws them when the traced composite runs.
    pub fn car_receiver_ready(&self) -> bool {
        self.receiver.is_some()
    }

    pub(super) fn bind_cc0(&self, d: &wgpu::Device, scans: &crate::cc0::Bind, sampler: &wgpu::Sampler) {
        self.draw_bg_cc0.get_or_init(|| self.draw_parts.bind(d, "agent-draw-bg-cc0", Some((scans, sampler))));
    }

    /// Put the material records' edits since the last call on the GPU (materials_live.rs).
    /// None: no edit since.
    pub fn update_materials(&self, queue: &wgpu::Queue) -> Option<crate::materials_live::Written> {
        self.live_materials.lock().unwrap_or_else(|e| e.into_inner()).update(queue, &self.draw_parts.materials)
    }

    /// Only an edit or loading a saved finish writes this range. It never
    /// changes shared model data or the mesh bindings used by traffic.
    pub fn vehicle_profile(&self, queue: &wgpu::Queue, index: usize, rows: &eo_agents::automotive::Profile) {
        use eo_agents::automotive::PROFILE_COUNT;
        let buffer = &self.draw_parts.materials;
        if index < PROFILE_COUNT && buffer.usage().contains(wgpu::BufferUsages::COPY_DST) {
            let offset = buffer.size() - ((index + 1) * std::mem::size_of_val(rows)) as u64;
            queue.write_buffer(buffer, offset, bytemuck::cast_slice(rows));
        }
    }

    /// (`--bus-livery`) A model's schemes with edited colours (eo-agents `bus_livery::table`), from
    /// its first row on.
    pub fn bus_livery_table(&self, queue: &wgpu::Queue, first: u32, rows: &[eo_agents::AgentMaterial]) {
        let buffer = &self.draw_parts.materials;
        if buffer.usage().contains(wgpu::BufferUsages::COPY_DST) {
            queue.write_buffer(buffer, u64::from(first) * std::mem::size_of::<eo_agents::AgentMaterial>() as u64, bytemuck::cast_slice(rows));
        }
    }

    pub(super) fn set_cc0_run(&self, bits: u32) {
        self.cc0_run.store(if self.draw_bg_cc0.get().is_some() { bits } else { 0 }, Ordering::Relaxed);
    }

    /// (`--rt-scene-match`) What the traced scene's skin pass reads (None without the switch's skin part).
    pub fn rt_skin_inputs(&self) -> Option<crate::rt_match::SkinInputs<'_>> {
        let sources = self.rt_skin_src.as_ref()?;
        Some(crate::rt_match::SkinInputs {
            params: &self.params,
            agents: &self.agents,
            models: &self.models_buf,
            meshes: &self.casters.meshes,
            bones: &self.bones,
            vertices: &self.vbuf,
            indices: &self.ibuf,
            hero_vertices: sources.portrait.and_then(|_| self.hero()).map(|h| h.skinned_vertex_buffer()),
            sources,
        })
    }

    /// (`--rt-scene-match`) This frame's agents the skin pass could pose (`upload`).
    pub fn rt_skin_candidates(&self, out: &mut Vec<crate::rt_match::SkinCand>) {
        out.clear();
        out.extend_from_slice(&self.rt_skin_cands.lock().unwrap());
    }

    pub(crate) fn begin_player_trace(&self) {
        if let Some(probe) = &self.player_probe { probe.begin_frame(); }
    }

    pub(crate) fn rt_player(&self) -> Option<crate::rt_match::SkinCand> {
        self.rt_skin_cands.lock().unwrap().iter().find(|c| c.player_center.is_some()).copied()
    }

    /// AgParams.misc.w, above the corridor bit. The live source validates
    /// both close palettes. Its camera candidate excludes cabin and hero
    /// claims and refers to the current upload, independent of BLAS pressure.
    fn player_caster(&self) -> u32 {
        const { assert!(AGENT_CAPACITY <= 1 << 15); };
        let Some(source) = self.rt_skin_src.as_ref().and_then(|s| s.player).filter(|p| p.enabled)
            else { return 0 };
        let Some(body) = self.rt_player() else { return 0 };
        if body.model != source.model || body.model >= u16::MAX as u32 {
            return 0;
        }
        ((body.model + 1) << 16) | (body.agent << 1)
    }

    pub(crate) fn player_observer(&self) -> Option<&crate::rt_match::player::Probe> {
        self.player_probe.as_ref()
    }

    pub(crate) fn sample_player_trace(&self, enc: &mut wgpu::CommandEncoder, scene: &crate::rt_scene::RtScene) {
        let Some(probe) = &self.player_probe else { return };
        if !self.active.load(Ordering::Relaxed) { return }
        let Some(inputs) = self.rt_skin_inputs() else { return };
        if let Some(record) = scene.player_trace(&inputs) {
            probe.encode(enc, &self.cmds, record, self.camera_spans.as_ref());
        }
    }

    /// Most recent completed GPU sample. The scene frame identifies its age.
    pub fn player_trace_sample(&self) -> Option<serde_json::Value> {
        self.player_probe.as_ref().map(|p| p.report())
    }

    /// Why the agent draw pipeline was reduced, if it was.
    pub fn compact_pipeline_reason(&self) -> Option<&'static str> {
        self.compact_pipeline
    }

    pub fn portrait(&self) -> Option<&PortraitRegistration> {
        self.portraits.first()
    }

    pub fn portraits(&self) -> &[PortraitRegistration] {
        &self.portraits
    }

    pub fn residents(&self) -> &[PortraitRegistration] {
        &self.residents
    }

    fn portrait_model(&self, model: u32) -> Option<u32> {
        self.portraits.iter().chain(&self.residents).any(|p| p.model == model).then_some(model)
    }

    /// Whether the full rail reflection shader was compiled for this library.
    pub fn rail_reflection_shader(&self) -> bool {
        self.has_rail && self.compact_pipeline.is_none()
    }

    /// Whether the scene registered all parts of a model's traced geometry.
    pub fn model_ray_tracing(&self, scene: &crate::rt_scene::RtScene, model: u32) -> bool {
        use crate::rt_scene::{RT_DYN_KIND_PERSON, RT_DYN_KIND_VEHICLE, RT_PERSON_POSE_IDLE, person_rt_model_id};
        if self.rt_vehicle_models.get(model as usize).copied().unwrap_or(false) {
            return std::iter::once(model).chain(self.rail_leaves(model).map(|(_, id)| id))
                .all(|id| scene.dynamic_model_registered(RT_DYN_KIND_VEHICLE, id));
        }
        self.rt_person_models.get(model as usize).copied().unwrap_or(false)
            && scene.dynamic_model_registered(RT_DYN_KIND_PERSON, person_rt_model_id(model, RT_PERSON_POSE_IDLE))
    }

    /// The traced leaves of a rail car with their groups (`rail_door_group`).
    fn rail_leaves(&self, model: u32) -> impl Iterator<Item = (usize, u32)> + '_ {
        let rows = self.rt_vehicle_models.len();
        (0..RAIL_DOOR_KINDS).flat_map(move |kind| {
            let row = self.rt_rail_doors.get(kind * rows + model as usize).copied().flatten().unwrap_or([None; 4]);
            row.into_iter().enumerate().filter_map(move |(k, id)| Some((4 * kind + k, id?)))
        })
    }

    /// Cooked dynamic RT vehicle models for `RtScene::set_agent_library` (`None` when RT is off).
    pub fn rt_library(&self) -> Option<crate::rt_scene::RtDynLibrary> {
        self.rt_lib.clone()
    }

    /// Cooked pre-skinned pedestrian models for `RtScene::set_person_library` (`None` when RT is off or no people loaded).
    pub fn rt_person_library(&self) -> Option<crate::rt_scene::RtDynLibrary> {
        self.rt_person_lib.clone()
    }

    /// Zero-allocation read-only visitor over the current frame's RT vehicle instances.
    pub fn visit_rt_vehicles<R>(&self, f: impl FnOnce(&[crate::rt_scene::RtAgentInstance]) -> R) -> R {
        if self.rt_lib.is_none() {
            return f(&[]);
        }
        let guard = self.rt_vehicles.lock().unwrap();
        f(&guard)
    }

    /// Snapshot the nearest moving and parked vehicles within `radius_m` of `eye` for `RtScene`.
    pub fn rt_vehicles_snapshot(&self, eye: glam::Vec3, radius_m: f32, max_count: usize, out: &mut Vec<crate::rt_scene::RtAgentInstance>) {
        out.clear();
        if self.rt_lib.is_none() || max_count == 0 {
            return;
        }
        let r2 = radius_m * radius_m;
        let guard = self.rt_vehicles.lock().unwrap();
        // (`--dented-car-rays`) a dented car asks for its own copy (rt_scene/dented.rs)
        let dented = self.dented_rays.as_ref().map(|r| r.placed()).unwrap_or_default();
        let own = |at: usize| dented.iter().find(|d| d.0 as usize == at).map(|d| d.1);
        let mut ranked: Vec<(f32, crate::rt_scene::RtAgentInstance)> = guard
            .iter()
            .enumerate()
            .filter_map(|(at, v)| {
                let d2 = (glam::Vec3::from(v.pos) - eye).length_squared();
                (d2 <= r2).then(|| (d2, crate::rt_scene::RtAgentInstance { model: own(at).unwrap_or(v.model), ..*v }))
            })
            .collect();
        drop(guard);
        if ranked.len() > max_count {
            ranked.select_nth_unstable_by(max_count, |a, b| a.0.total_cmp(&b.0));
            ranked.truncate(max_count);
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.extend(ranked.into_iter().map(|(_, v)| v));
    }

    /// Snapshot the nearest pedestrians within `radius_m` of `eye` for `RtScene`.
    pub fn rt_people_snapshot(&self, eye: glam::Vec3, radius_m: f32, max_count: usize, out: &mut Vec<crate::rt_scene::RtPersonInstance>) {
        out.clear();
        if self.rt_person_lib.is_none() || max_count == 0 {
            return;
        }
        let r2 = radius_m * radius_m;
        let guard = self.rt_people.lock().unwrap();
        let mut ranked: Vec<(f32, crate::rt_scene::RtPersonInstance)> = guard
            .iter()
            .filter_map(|p| {
                let d2 = (glam::Vec3::from(p.pos) - eye).length_squared();
                (d2 <= r2).then_some((d2, *p))
            })
            .collect();
        drop(guard);
        if ranked.len() > max_count {
            ranked.select_nth_unstable_by(max_count, |a, b| a.0.total_cmp(&b.0));
            ranked.truncate(max_count);
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.extend(ranked.into_iter().map(|(_, p)| p));
    }

    /// The distance tiers and caps in use (`--car-detail` for the vehicles).
    pub fn tiers(&self) -> Tiers {
        self.tiers
    }

    /// Agents on or off (off: no pass runs, nothing is drawn).
    pub fn set_enabled(&self, on: bool) {
        if on != self.enabled() { self.begin_player_trace(); }
        self.enabled.store(on, Ordering::Relaxed);
    }

    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn upload_instruments(&self, queue: &wgpu::Queue, pose: &eo_agents::library::local_coupe::instruments::Pose) -> usize {
        let bytes = bytemuck::cast_slice(&pose.rows);
        let _write = self.reference_pose.changing();
        queue.write_buffer(&self.bones, (pose.first_row * 16) as u64, bytes);
        bytes.len()
    }

    /// (`--car-hud`) The centre screen's rows, past the last agent.
    pub fn upload_car_screen(&self, queue: &wgpu::Queue, rows: &[[f32; 4]]) {
        let rows = &rows[..rows.len().min((CAR_SCREEN_SLOTS * 4) as usize)];
        if !rows.is_empty() {
            let _write = self.reference_pose.changing();
            queue.write_buffer(&self.agents, AGENT_CAPACITY as u64 * 64, bytemuck::cast_slice(rows));
        }
    }

    /// (`--car-openings`) This frame's open doors and lids (eo-agents occupants/openings.rs).
    pub fn upload_openings(&self, queue: &wgpu::Queue, rows: &[[f32; 4]]) -> usize {
        let Some(first) = eo_agents::occupants::openings::first_row().filter(|_| !rows.is_empty()) else { return 0 };
        let _write = self.reference_pose.changing();
        queue.write_buffer(&self.bones, first as u64 * 16, bytemuck::cast_slice(rows));
        std::mem::size_of_val(rows)
    }

    /// (`--hero-locomotion`) Upload this frame's 55-joint live player skinning rows (2.6 KB).
    pub fn upload_hero_player(&self, queue: &wgpu::Queue, rows: &[[f32; 4]]) -> usize {
        let Some(offset) = self.hero_palette_offset else { return 0 };
        let bytes = bytemuck::cast_slice(rows);
        if !bytes.is_empty() && bytes.len() as u64 == self.hero_palette_bytes {
            let _write = self.reference_pose.changing();
            debug_assert!(offset + bytes.len() as u64 <= self.bones.size());
            queue.write_buffer(&self.bones, offset, bytes);
            if let Some(spans) = &self.camera_spans {
                spans.upload_pose(queue, rows);
            }
            if let Some(probe) = &self.player_probe { probe.pose_changed(); }
            if let Some(prev_buf) = &self.vel_prev_live_bones_buf {
                let n = rows.len().min(self.hero_player_joints as usize * 3);
                if n > 0 {
                    let mut hist = self.live_palette_hist.lock().unwrap();
                    let prev_rows = hist.record_hero(&rows[..n]);
                    queue.write_buffer(prev_buf, 0, bytemuck::cast_slice(prev_rows));
                }
            }
            return bytes.len();
        }
        0
    }

    /// (`--car-damage`) This frame's dented cars, by their index in the list `upload` took last
    /// (agents_dents.rs `DentGpu::set`); nothing without the library's dent weights.
    pub fn set_dents(&self, queue: &wgpu::Queue, cars: &[crate::agents_dents::DentDraw<'_>]) {
        if let Some(g) = &self.dents {
            g.set(queue, cars);
        }
        if let Some(r) = &self.dented_rays {
            r.set(cars, &self.rt_vehicles.lock().unwrap());
        }
    }

    /// (`--dented-car-rays`) The dented cars that want a traced copy, nearest first, and the most
    /// vertices such a copy has; None without the switch.
    pub(crate) fn dented_cars(&self) -> Option<(Vec<crate::agents_dents_rays::Listed>, u32)> {
        self.dented_rays.as_ref().map(|r| (r.cars(), r.largest() as u32))
    }

    /// (`--dented-car-rays`) The copy `id`'s vertices, dented.
    pub(crate) fn dented_vertices(&self, id: u32) -> Option<Vec<crate::scene::Vertex>> {
        let rays = self.dented_rays.as_ref()?;
        let model = rays.cars().iter().find(|c| c.id == id)?.model;
        rays.bent(id, &self.rt_lib.as_ref()?.models.iter().find(|m| m.model_id == model)?.vertices)
    }

    /// (`--car-wear`) The cars with a dirt and an age of their own, for the next `update`
    /// (car_age.rs `OwnWear`).
    pub fn set_own_wear(&self, own: &[crate::car_age::OwnWear]) {
        self.age.set_own(own);
    }

    /// (`--car-damage`) Whether the library's dent weights are on the GPU (bindings 15 and 16).
    pub fn dents_on(&self) -> bool {
        self.dents.is_some()
    }

    /// A replacement simulation may reuse the same models, IDs and poses
    /// before the next draw. Clear draw lists and both velocity trackers.
    pub fn retire_simulation(&self, queue: &wgpu::Queue) {
        self.upload(queue, &[]);
        if let Some(hero) = &self.hero {
            hero.retire_simulation(queue);
        }
    }

    /// Wardrobe codes in this upload. The scene can still cull these agents before tracing.
    pub fn rt_wardrobe_upload(&self) -> serde_json::Value {
        let baked = self.rt_people.lock().unwrap().iter().filter(|p| p.color_flags[3] > 0.).count();
        let candidates = self.rt_skin_cands.lock().unwrap().iter().filter(|p| p.color_flags[3] > 0.).count();
        serde_json::json!({
            "requested": crate::pbr_pipeline::rt_wardrobe(),
            "baked_candidates": baked, "current_candidates": candidates,
        })
    }

    /// Arm one locked clip draw. The primary buffer is independent of
    /// hero palettes, previous-frame velocities and per-view culling.
    pub fn begin_primary_capture(&self) {
        self.primary_capture.begin();
    }

    /// Count and SHA-256 of the last submitted primary span since arming.
    /// A published empty span is distinct from an upload that never ran.
    pub fn finish_primary_capture(&self) -> Option<(usize, String)> {
        self.primary_capture.finish()
    }

    /// This frame's agents (at most `AGENT_CAPACITY`; the rest are dropped).
    pub fn upload(&self, queue: &wgpu::Queue, agents: &[GpuAgent]) -> usize {
        self.upload_identified(queue, agents, &[])
    }

    /// Optional actor identities follow the full input order. An empty or misaligned list binds none.
    pub fn upload_identified(&self, queue: &wgpu::Queue, agents: &[GpuAgent], actors: &[Option<CardActor>]) -> usize {
        self.upload_claimed(queue, agents, &[], actors)
    }

    fn upload_claimed(&self, queue: &wgpu::Queue, agents: &[GpuAgent], claimed: &[u32], actors: &[Option<CardActor>]) -> usize {
        let upload = AgentUpload::new(agents, claimed, actors);
        let agents = upload.agents.as_ref();
        let n = agents.len();
        if let Some(g) = &self.dents {
            g.invalidate(); // (`--car-damage`) no car dented until `set_dents` names this list's
        }
        // (`--tunnels`) agents in a bore: drawn by the bores' pipelines when they exist; without
        // them (never enabled) the bit is taken off, so agent-opaque draws them as before.
        let bored = agents[..n].iter().any(|a| a.flags & eo_agents::AGENT_IN_BORE != 0);
        if n > 0 {
            let plain: Vec<GpuAgent>;
            let rows = if bored && self.bore.get().is_none() {
                plain = agents[..n].iter().map(|a| {
                    if self.rt_lamp_models.get(a.model as usize).is_some_and(|m| m.0) {
                        let mut car = *a;
                        eo_agents::feed::vehicle_bore(&mut car, None);
                        return car;
                    }
                    let flags = if a.flags & eo_agents::AGENT_IN_BORE != 0 {
                        a.flags & !(eo_agents::AGENT_IN_BORE | (eo_agents::BORE_DEPTH_MAX_Q << eo_agents::BORE_DEPTH_SHIFT))
                    } else {
                        a.flags
                    };
                    GpuAgent { flags, ..*a }
                }).collect();
                plain.as_slice()
            } else {
                &agents[..n]
            };
            self.primary_capture.observe(rows);
            self.parked_casters.upload(rows);
            let _write = self.reference_pose.changing();
            queue.write_buffer(&self.agents, 0, bytemuck::cast_slice(rows));
        } else {
            self.primary_capture.observe(&[]);
        }
        self.count.store(n as u32, Ordering::Relaxed);
        if let Some(m) = self.car_rt_init.as_ref().and_then(|i| i.maps.as_ref()) {
            m.probes.assign(queue, &agents[..n]); // (`--car-rt-maps`) which cars trace a map this frame
        }
        self.wear.see(&agents[..n]); // (`--car-wear`) where the masked bodies' cars are
        if let Some(t) = &self.turning {
            t.see(&agents[..n]); // (`--wheel-blur`)
        }
        self.bore_live.store(bored && self.bore.get().is_some(), Ordering::Relaxed);
        if let Some(prev_buf) = &self.vel_prev_buf {
            let hero_valid = self.live_palette_hist.lock().unwrap().hero_valid;
            let mut tracker = self.prev_tracker.lock().unwrap();
            let prev_poses = tracker.update_with_models(&agents[..n], &self.rt_lamp_models);
            for (i, a) in agents[..n].iter().enumerate() {
                if prev_poses[i].valid != 0 {
                    if self.hero_player_model == Some(a.model) && hero_valid {
                        prev_poses[i].prev_live_base = 0;
                    } else {
                        prev_poses[i].prev_live_base = u32::MAX;
                    }
                }
            }
            if !prev_poses.is_empty() {
                queue.write_buffer(prev_buf, 0, bytemuck::cast_slice(prev_poses));
            }
        }
        if self.rt_lib.is_some() || self.rt_person_lib.is_some() {
            let mut rt_v = self.rt_vehicles.lock().unwrap();
            rt_v.clear();
            let mut rt_p = self.rt_people.lock().unwrap();
            rt_p.clear();
            // (`--dented-car-rays`) which agent each traced vehicle is
            let mut rt_of = self.dented_rays.as_ref().map(|_| Vec::new());
            let has_v = self.rt_lib.is_some();
            let lamp_owners = crate::true_sources::lamp_owners();
            let has_p = self.rt_person_lib.is_some();
            for (agent_i, a) in agents[..n].iter().enumerate() {
                if a.scale <= 0.0 {
                    continue;
                }
                if has_v && self.rt_vehicle_models.get(a.model as usize).copied().unwrap_or(false) {
                    let rail = self.rt_rail_doors.get(a.model as usize).is_some_and(Option::is_some);
                    let mut rt_flags = a.flags;
                    if rail && a.anim > 0. {
                        rt_flags |= eo_agents::AGENT_IN_BORE;
                    }
                    // Normalize kerb-parked cars (`flags == FLAG_STOPPED && speed == 0 && anim == 0`) to `FLAG_PARKED`
                    // matching `agents_draw.wgsl::ag_sig_parked` so parked vehicles never glow lamps in RT.
                    if !rail && ((a.flags & FLAG_PARKED) != 0 || ((a.flags & !eo_agents::AGENT_IN_BORE) == FLAG_STOPPED && a.speed == 0.0 && a.anim == 0.0)) {
                        rt_flags |= FLAG_PARKED;
                    }
                    // a bicycle is traced as a vehicle and has no headlamps (`GpuModel::carries_lamps`)
                    if lamp_owners && !self.rt_lamp_models.get(a.model as usize).is_some_and(|m| m.1) {
                        rt_flags |= FLAG_PARKED;
                    }
                    let instance = crate::rt_scene::RtAgentInstance {
                        pos: a.pos,
                        rot: a.rot,
                        scale: a.scale,
                        model: a.model,
                        color: if rail { 0xffffffff } else { a.color },
                        flags: rt_flags,
                        card_actor: upload.vehicle(agent_i),
                    };
                    rt_v.push(instance);
                    if rail {
                        let rotation = glam::Quat::from_array(a.rot);
                        for (group, model) in self.rail_leaves(a.model) {
                            let offset = rotation * rail_door_offset(group, a.clip_phase) * a.scale;
                            rt_v.push(rail_leaf(instance, model, offset, lamp_owners));
                        }
                    }
                    if let Some(of) = &mut rt_of {
                        of.resize(rt_v.len(), agent_i as u32);
                    }
                } else if has_p && self.rt_person_models.get(a.model as usize).copied().unwrap_or(false) {
                    let pose = select_person_rt_pose_with(a.speed, a.anim, a.clip, a.clip_phase, self.rt_walk_styles, &self.rt_sit_ranges);
                    rt_p.push(crate::rt_scene::RtPersonInstance {
                        pos: a.pos,
                        rot: a.rot,
                        scale: a.scale,
                        model: a.model,
                        pose,
                        color_flags: self.rt_wardrobe.color_flags(a.color, a.model, self.portrait_model(a.model)),
                        flags: a.flags,
                        agent: agent_i as u32,
                        card_actor: upload.walker(agent_i),
                    });
                }
            }
            if let (Some(rays), Some(of)) = (&self.dented_rays, rt_of) {
                rays.list(of);
            }
        }
        // (`--rt-scene-match`) the people and animals the skin pass could pose this frame.
        if let Some(src) = &self.rt_skin_src {
            let mut cands = self.rt_skin_cands.lock().unwrap();
            cands.clear();
            for (agent_i, a) in agents[..n].iter().enumerate() {
                if a.scale > 0.0 && (src.keys.contains_key(&(a.model, 0)) || src.keys.contains_key(&(a.model, 1))) {
                    let color_flags = self.rt_wardrobe.color_flags(a.color, a.model, self.portrait_model(a.model));
                    let player_center = src.player.and_then(|p| p.camera_center(a));
                    let card_actor = upload.walker(agent_i).filter(|_| src.creature.get(a.model as usize) == Some(&false));
                    cands.push(crate::rt_match::SkinCand {
                        player_center, agent: agent_i as u32, model: a.model, pos: a.pos, scale: a.scale, color_flags, card_actor,
                    });
                }
            }
            if let Some(probe) = &self.player_probe {
                // Read the same valid history rows just uploaded for this batch.
                let tracker = self.prev_tracker.lock().unwrap();
                probe.upload(&agents[..n], &cands, |i| {
                    self.vel_prev_buf.as_ref()?;
                    let p = tracker.out.get(i).filter(|p| p.valid != 0)?;
                    Some((GpuAgent {
                        pos: p.pos, rot: p.rot, anim: p.anim, steer: p.steer,
                        clip_phase: p.clip_phase, clip: p.clip, speed: p.speed, scale: p.scale,
                        ..agents[i]
                    }, p.prev_live_base))
                });
            }
        }
        n
    }

    /// (`--npc-hero`) The hero renderer (None without them).
    pub fn hero(&self) -> Option<&crate::people_hero::PeopleHeroGpu> {
        self.hero.as_ref()
    }

    /// Respect the same visibility switch as the opaque and subsurface passes,
    /// including when a previously uploaded groom is still resident.
    pub(crate) fn resolved_scalp(&self) -> Option<&crate::people_hero::PeopleHeroGpu> {
        self.hero.as_ref().filter(|h| self.enabled() && h.has_resolved_scalp())
    }

    /// (`--npc-hero`) The hero instances, their 67 morph weights and live joint matrices alone.
    pub fn upload_heroes(&self, queue: &wgpu::Queue, frame: crate::people_hero::HeroFrameUpload<'_>) -> usize {
        self.hero.as_ref().map_or(0, |h| h.upload_frame(queue, frame))
    }

    /// (`--npc-hero`) This frame's agents with its heroes: each person the hero renderer
    /// draws is marked `AGENT_HERO_CLAIMED`, so the crowd's cull leaves it out of the
    /// camera view and the first cascade (the hero draws both) and keeps the far cascades.
    /// Returns the agents uploaded and the heroes. Without the hero renderer: `upload`.
    pub fn upload_with_heroes(&self, queue: &wgpu::Queue, agents: &[GpuAgent], hero_frame: crate::people_hero::HeroFrameUpload<'_>) -> (usize, usize) {
        self.upload_with_heroes_identified(queue, agents, hero_frame, &[])
    }

    fn upload_with_heroes_identified(
        &self, queue: &wgpu::Queue, agents: &[GpuAgent], hero_frame: crate::people_hero::HeroFrameUpload<'_>, actors: &[Option<CardActor>],
    ) -> (usize, usize) {
        let Some(h) = &self.hero else {
            return (self.upload_identified(queue, agents, actors), 0);
        };
        let nh = h.upload_crowd_frame(queue, hero_frame, agents);
        (self.upload_claimed(queue, agents, &h.claimed_agent_indices(), actors), nh)
    }

    /// (`--npc-hero`) `upload_with_heroes` with no new hero frame: the agents marked with the
    /// heroes' claims as the last frame wrote them, the heroes' own buffers left as they are
    /// (nothing of theirs changed). Without the hero renderer: `upload`.
    pub fn upload_keeping_heroes(&self, queue: &wgpu::Queue, agents: &[GpuAgent]) -> usize {
        self.upload_keeping_heroes_identified(queue, agents, &[])
    }

    /// Refresh this frame's identities while retaining the previous hero claims.
    pub fn upload_keeping_heroes_identified(&self, queue: &wgpu::Queue, agents: &[GpuAgent], actors: &[Option<CardActor>]) -> usize {
        match &self.hero {
            Some(h) => self.upload_claimed(queue, agents, &h.claimed_agent_indices(), actors),
            None => self.upload_identified(queue, agents, actors),
        }
    }

    /// (`--npc-hero`) Whether the drawn camera now shows another set of `hero`'s people than the
    /// hero renderer holds (then the frame is written again, else `upload_keeping_heroes`).
    pub fn hero_selection_changed(&self, hero: &eo_agents::HeroFrameOutput) -> bool {
        self.hero.as_ref().is_some_and(|h| h.selection_changed(&hero.instances))
    }

    /// (`--npc-hero`) `upload_with_heroes` from the feed's own output.
    pub fn upload_hero_output(&self, queue: &wgpu::Queue, agents: &[GpuAgent], hero: &eo_agents::HeroFrameOutput) -> (usize, usize) {
        self.upload_hero_output_identified(queue, agents, hero, &[])
    }

    /// Attach actor identities to a newly selected hero frame and its crowd.
    pub fn upload_hero_output_identified(
        &self, queue: &wgpu::Queue, agents: &[GpuAgent], hero: &eo_agents::HeroFrameOutput, actors: &[Option<CardActor>],
    ) -> (usize, usize) {
        self.upload_with_heroes_identified(queue, agents, crate::people_hero::HeroFrameUpload::from_output(hero), actors)
    }

    /// (`--npc-hero`) Bind the hero probe's street reflection cube and its SH9 bounce.
    pub fn bind_hero_probe(&self, cube_view: wgpu::TextureView, sh_buf: wgpu::Buffer) {
        if let Some(h) = &self.hero {
            h.bind_hero_probe(cube_view, sh_buf);
        }
    }

    /// (`--npc-hero`) Attach or replace the hero's static buffers (`HeroVertexExtra`, the morph tables, the HD head layers).
    pub fn attach_hero_static(&self, queue: &wgpu::Queue, lib: &Library, data: crate::people_hero::HeroStaticData<'_>) {
        if let Some(h) = &self.hero {
            h.attach_static_data(queue, lib, data);
        }
    }

    /// (`--strand-hair`) Upload `.eohair` strand grooms as `StrandGroomInput` records.
    pub fn upload_strand_grooms(&self, grooms: &[crate::people_strands::StrandGroomInput]) {
        if let Some(h) = &self.hero {
            h.upload_strand_grooms(grooms);
        }
    }

    /// (`--strand-hair`) Upload the cooked `.eohair` strand grooms.
    pub fn upload_hero_strand_grooms(&self, grooms: &[eo_agents::HeroStrandGroom]) {
        if let Some(h) = &self.hero {
            h.upload_hero_strand_grooms(grooms);
        }
    }

    /// (`--npc-hero`) The hero renderer's frame: its camera, the look's light and the
    /// world's clock (`seconds`: its hair and cloth sway, its blinks), after `update`.
    pub fn update_hero(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, seconds: f64, temporal: [f32; 2]) {
        if let Some(h) = &self.hero {
            h.update_with_look(queue, cam, look, seconds, temporal);
        }
    }

    /// (`--npc-hero`) How far the nearest hero's eyes are from `cam_eye` (the portrait focus).
    pub fn nearest_hero_eye_dist(&self, cam_eye: glam::Vec3) -> Option<f32> {
        self.hero.as_ref().and_then(|h| h.nearest_hero_eye_dist(cam_eye))
    }

    /// (`--npc-hero`) Set the runtime hero draw radius and maximum visible hero slot cap
    /// (`eo-app` uses 16 m / 12 slots on non-hyper and 22 m / 64 slots on hyper).
    pub fn set_hero_draw_budget(&self, radius_m: f32, max_slots: usize) {
        if let Some(h) = &self.hero {
            h.set_draw_budget(radius_m, max_slots);
        }
    }

    /// (`--npc-hero`) The nearest hero's eye-height point within close-up eye range (the hero probe's place).
    pub fn hero_probe_anchor(&self, cam_eye: glam::Vec3) -> Option<glam::Vec3> {
        self.hero.as_ref().and_then(|h| h.hero_probe_anchor(cam_eye))
    }

    /// (`--tunnels`) The pipelines that draw the agents in a tunnel's bore
    /// (once; the app calls it when its world has bores). Until then, and
    /// without bores, nothing of them is made or drawn.
    pub fn enable_bores(&self) {
        self.bore.get_or_init(|| {
            let fs = if self.pipes.debug_ids { "agent_bore_fs_ids" } else { "agent_bore_fs" };
            [self.pipes.make("agent-bore-opaque", fs, false), self.pipes.make("agent-bore-glass", fs, true)]
        });
    }

    /// (`--car-rt`) Make the cars' traced pipelines (their module with agents_rt.wgsl and
    /// the traced scene at group 3, `rt_bgl` its layout: rt_scene.rs `bind_group_layout`).
    /// A refused specialization keeps its ordinary draw. Refused maps
    /// leave both draws on the original pipelines.
    pub fn enable_car_rt(&self, rt_bgl: &wgpu::BindGroupLayout) {
        let Some(init) = &self.car_rt_init else { return };
        if crate::lab::enabled() {
            let _ = self.lab_rt_bgl.set(rt_bgl.clone());
        }
        self.car_rt.get_or_init(|| {
            let made = self.car_rt_make(init, &init.cars, init.glass.as_deref(), rt_bgl, self.receiver.is_some(), true);
            if made.is_none() { eprintln!("car-rt: off: no traced car draw available"); }
            made
        });
    }

    /// Build from the candidate sources and receiver. Initial setup can
    /// keep a working subset. The lab accepts a complete replacement only.
    fn car_rt_make(&self, init: &CarRtInit, cars: &str, glass: Option<&str>, rt_bgl: &wgpu::BindGroupLayout, receiver: bool, scoped: bool) -> Option<CarRtPipes> {
        let t0 = std::time::Instant::now();
        let [draw_bgl, look_bgl, data_bgl] = &init.layouts;
        let d = &self.pipes.device;
        let mapped = init.maps.is_some();
        // Never bind a map without the matching probe pipeline. Layout errors
        // affect both consumers, unlike a Metal failure in one draw pipeline.
        let (layout, maps) = car_rt_part(d, scoped, "shared layout or maps", || {
            let mut groups = vec![Some(draw_bgl), Some(look_bgl), Some(data_bgl)];
            if !mapped { groups.push(Some(rt_bgl)); }
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("agent-car-rt-layout"),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            let maps = init.maps.as_ref().map(|m| {
                let src = car_rt_maps::probe_module_source();
                let module = crate::pipeline_threads::module(d, Some("agents_rt_probe.wgsl"), &src);
                let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("agent-car-rt-maps-layout"),
                    bind_group_layouts: &[Some(rt_bgl), Some(&m.probes.bgl)],
                    immediate_size: 0,
                });
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("agent-car-rt-maps"),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some("ag_rt_probe"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            (layout, maps)
        })?;
        let compile = |base: &str, label: &str| {
            let Some(src) = (if mapped { car_rt_maps_source(base) } else { car_rt_source(base) }) else {
                eprintln!("car-rt: {label} unavailable: missing reflection shader splice");
                return None;
            };
            let module = car_rt_part(d, scoped, label, || crate::pipeline_threads::module(d, Some(draw_module_label()), &src))?;
            crate::perf_log::log_shader(label, &src, t0.elapsed().as_secs_f64() * 1e3);
            Some((src, module))
        };
        // A single source serves both draws without --car-split. Keep this
        // cell local to initialization. No pipeline is compiled during a draw.
        let common = std::cell::OnceCell::new();
        let shared = || common.get_or_init(|| compile(cars, "agent-car-rt")).as_ref();
        let fs = if self.pipes.debug_ids { "agent_fs_ids" } else { "agent_fs" };
        let draw = CarRtDraws::build(mapped, receiver, || {
            let (_, module) = shared()?;
            car_rt_part(d, scoped, "forward paint", || {
                self.pipes.make_with_layout(&layout, module, "agent-opaque-car-rt", fs, false)
            })
        }, || {
            let own;
            let (src, module) = if let Some(base) = glass {
                own = compile(base, "agent-glass-car-rt")?;
                &own
            } else {
                shared()?
            };
            car_rt_part(d, scoped, "glass", || {
                self.pipes.make_glass(&layout, module, src, "agent-glass-car-rt", fs)
            })
        })?;
        if !scoped && !draw.ready() { return None; }
        let paint = if draw.receiver { "G-buffer" } else if draw.opaque.is_some() { "traced" } else { "ordinary" };
        let windows = if draw.glass.is_some() { "traced" } else { "ordinary" };
        let mode = if draw.ready() { "on" } else { "partial" };
        eprintln!("car-rt: {mode} (prepared paint={paint}, glass={windows}, maps={mapped})");
        let glass_rays = if mapped && draw.glass.is_some() && crate::rt_reflect::mirror::enabled() {
            self.car_rt_glass_make(init, glass.unwrap_or(cars), rt_bgl)
        } else { None };
        Some(CarRtPipes { draw, maps, glass_rays })
    }

    /// (`--car-sharp-reflections`) The glass pipeline with the windows' own rays, from the glass
    /// list's source. None, with one line saying why, when the device refuses it.
    fn car_rt_glass_make(&self, init: &CarRtInit, cars: &str, rt_bgl: &wgpu::BindGroupLayout) -> Option<wgpu::RenderPipeline> {
        let t0 = std::time::Instant::now();
        let Some(src) = car_rt_glass_source(cars) else {
            eprintln!("car-sharp-reflections: the windows keep their maps: a splice point is missing from the glass list's shader");
            return None;
        };
        let d = &self.pipes.device;
        let made = crate::pipeline_threads::checked(d, || {
            let module = crate::pipeline_threads::module(d, Some(draw_module_label()), &src);
            let [draw_bgl, look_bgl, data_bgl] = &init.layouts;
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("agent-car-glass-rays-layout"),
                bind_group_layouts: &[Some(draw_bgl), Some(look_bgl), Some(data_bgl), Some(rt_bgl)],
                immediate_size: 0,
            });
            let fs = if self.pipes.debug_ids { "agent_fs_ids" } else { "agent_fs" };
            Ok(self.pipes.make_glass(&layout, &module, &src, "agent-glass-car-rays", fs))
        });
        let made = match made {
            Ok(made) => made,
            Err(e) => {
                eprintln!("car-sharp-reflections: the windows keep their maps: {e:#}");
                return None;
            }
        };
        crate::perf_log::log_shader("agent-glass-car-rays", &src, t0.elapsed().as_secs_f64() * 1e3);
        eprintln!("car-sharp-reflections: the near cars' windows trace a ray a pixel (pipeline made in {:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        Some(made)
    }

    /// (the resident lab) Every pipeline the agents draw with, built again from the shader
    /// sources in force, in the variant the renderer runs (compact lighting or not), with the
    /// bores' and the traced cars' when it has them. Errors go to the caller's error scope; a
    /// traced cars' splice point gone from the sources panics (the lab reports it). None
    /// outside the lab.
    pub(crate) fn lab_draws_build(&self) -> Option<LabAgentDraws> {
        let (compact, sf, build) = self.lab_build.as_ref()?;
        let t0 = std::time::Instant::now();
        let mut p = build(*compact, false).expect("an unscoped agents build returns its errors to the caller's scope");
        crate::look::with_shader_features(*sf, || {
            if self.bore.get().is_some() {
                let fs = if self.pipes.debug_ids { "agent_bore_fs_ids" } else { "agent_bore_fs" };
                p.bore = Some([self.pipes.make_with_module(&p.module, "agent-bore-opaque", fs, false), self.pipes.make_with_module(&p.module, "agent-bore-glass", fs, true)]);
            }
            if let (Some(Some(_)), Some(init), Some(rt_bgl), Some(cars)) = (self.car_rt.get(), &self.car_rt_init, self.lab_rt_bgl.get(), &p.cars_src) {
                let made = self.car_rt_make(init, cars, p.cars_glass_src.as_deref(), rt_bgl, p.receiver.is_some(), false);
                p.car_rt = Some(made.expect("the cars' traced pipelines: a splice point is missing from the agents' shader"));
            }
        });
        p.hero = self.hero.as_ref().and_then(|h| h.lab_pipes_build());
        eprintln!("lab: agents' pipelines built in {:.0} ms (compact {compact})", t0.elapsed().as_secs_f64() * 1e3);
        Some(p)
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_draws_swap(&mut self, p: LabAgentDraws) -> LabAgentDraws {
        use std::mem::replace as r;
        // (`--car-split`) the glass list's source goes with the cars' (None: one module)
        let cars_glass_src = match (self.car_rt_init.as_mut(), &p.cars_src) {
            (Some(init), Some(_)) => r(&mut init.glass, p.cars_glass_src),
            _ => p.cars_glass_src,
        };
        let cars_src = match (self.car_rt_init.as_mut(), p.cars_src) {
            (Some(init), Some(src)) => Some(r(&mut init.cars, src)),
            (_, src) => src,
        };
        let bore = p.bore.map(|b| r(&mut self.bore, std::sync::OnceLock::from(b)).into_inner().expect("a bore set is built only when the agents have one"));
        let car_rt = p.car_rt.map(|c| r(&mut self.car_rt, std::sync::OnceLock::from(Some(c))).into_inner().flatten().expect("traced cars rebuilt only when the agents have them"));
        self.film_depth.take();
        LabAgentDraws {
            module: r(&mut self.pipes.module, p.module),
            film_module: r(&mut self.film_module, p.film_module),
            cars_src,
            cars_glass_src,
            opaque: r(&mut self.opaque, p.opaque),
            glass: r(&mut self.glass, p.glass),
            receiver: r(&mut self.receiver, p.receiver),
            receiver_by_kind: r(&mut self.receiver_by_kind, p.receiver_by_kind),
            people_receiver: r(&mut self.people_receiver, p.people_receiver),
            people_pipes: r(&mut self.people_pipes, p.people_pipes),
            split_alt: r(&mut self.split_alt, p.split_alt),
            solid_depth: r(&mut self.solid_depth, p.solid_depth),
            receiver_depth: r(&mut self.receiver_depth, p.receiver_depth),
            contact: r(&mut self.contact, p.contact),
            velocity: r(&mut self.velocity, p.velocity),
            velocity_glass: r(&mut self.velocity_glass, p.velocity_glass),
            people_contact: r(&mut self.people_contact, p.people_contact),
            shadow: r(&mut self.shadow, p.shadow),
            shadow_sloped: r(&mut self.shadow_sloped, p.shadow_sloped),
            cull: r(&mut self.cull, p.cull),
            cull_c: r(&mut self.cull_c, p.cull_c),
            bore,
            car_rt,
            hero: match (p.hero, self.hero.as_mut()) {
                (Some(n), Some(h)) => Some(h.lab_pipes_swap(n)),
                (n, _) => n,
            },
        }
    }
    /// Whether all the traced draws this configuration needs are available.
    /// A partial fallback still uses whichever specialization succeeded.
    pub fn car_rt_ready(&self) -> bool {
        self.car_rt.get().and_then(Option::as_ref).is_some_and(|p| p.draw.ready())
    }

    /// Prepared traced forward paint and glass pipelines, respectively.
    /// A G-buffer receiver owns mapped paint independently of these draws.
    pub fn car_rt_draws_ready(&self) -> [bool; 2] {
        self.car_rt.get().and_then(Option::as_ref).map_or([false; 2], |p| {
            [p.draw.opaque.is_some(), p.draw.glass.is_some()]
        })
    }

    /// (`--car-rt`) The cars' traced pipelines, their group 2 (the agents' own, or with
    /// `--car-rt-maps` the one with the maps) and the traced scene's group, when the pipelines
    /// exist and the traced scene is bound this frame.
    fn car_rt_pipes<'a>(&'a self, rt_bg: Option<&'a wgpu::BindGroup>, glass: bool) -> Option<(&'a wgpu::RenderPipeline, &'a wgpu::BindGroup, Option<&'a wgpu::BindGroup>)> {
        let init = self.car_rt_init.as_ref()?;
        let bg = rt_bg?;
        let draw = &self.car_rt.get()?.as_ref()?.draw;
        let pipe = (if glass { &draw.glass } else { &draw.opaque }).as_ref()?;
        let data = init.maps.as_ref().map_or(&self.data_bg, |m| &m.data_bg);
        let group3 = init.maps.is_none().then_some(bg);
        Some((pipe, data, group3))
    }

    /// (`--car-rt-maps`) This frame's cars' traced maps, before the city pass (`rt_bg`: the
    /// traced scene's group, built for this view). Nothing without the switch.
    pub fn encode_car_rt_maps(&self, enc: &mut wgpu::CommandEncoder, rt_bg: &wgpu::BindGroup) {
        let (Some(init), Some(Some(p))) = (&self.car_rt_init, self.car_rt.get()) else { return };
        let (Some(m), Some(pipe)) = (&init.maps, &p.maps) else { return };
        if self.active.load(Ordering::Relaxed) {
            m.probes.encode(enc, pipe, rt_bg);
        }
    }

    /// Whether the bores' pipelines exist and this frame's agents hold one in a bore.
    pub fn bores_drawn(&self) -> bool {
        self.bore.get().is_some() && self.bore_live.load(Ordering::Relaxed)
    }

    pub fn count(&self) -> u32 {
        self.count.load(Ordering::Relaxed)
    }

    /// Timestamps for the coming encode (bench): a query set and the first of `QUERIES_PER_FRAME` slots.
    pub fn set_timestamps(&self, ts: Option<(wgpu::QuerySet, u32)>) {
        *self.timing.lock().unwrap() = ts;
    }

    pub fn stats_buffer(&self) -> &wgpu::Buffer {
        &self.stats
    }

    /// The camera's uniforms (after the look's update, which fitted this frame's cascades).
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, seconds: f64) {
        if let Some(spans) = &self.camera_spans {
            spans.upload_pages(queue, &self.ibuf);
        }
        // (`--car-wear`) the masks of the bodies whose cars are within the second level's range
        self.wear.update(queue, cam.eye, self.tiers.veh_radius[1]);
        self.decals.update(queue); // (`--car-decals`) the atlas once its thread has it
        self.age.update(queue); // (`--car-wear`, CM3) the cars' state on the game's date; the textures once cooked
        let vp = cam.view_proj();
        let planes = frustum_planes(vp);
        if let Some(m) = self.car_rt_init.as_ref().and_then(|i| i.maps.as_ref()) {
            m.probes.look_from(queue, cam.eye, &planes, look.sky.underground_roof_cut_y()); // (`--car-rt-maps`)
        }
        let planes = planes.map(|p| p.to_array());
        let alt = look.frame().model.sun.altitude_deg as f32;
        // Day / night lamp state from the sun (not the JS's own lamp clock): night below -6 deg, day above 6 deg.
        let night = ((6.0 - alt) / 12.0).clamp(0.0, 1.0);
        let t = self.tiers;
        let p = AgParams {
            planes,
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, self.muni_model as f32], // w: (`--muni-livery`) the bus's model + 1
            counts: [self.count(), self.mesh_count, AGENT_CAPACITY, self.model_count],
            veh_radius: t.veh_radius,
            veh_cap: t.veh_cap,
            ped_radius: t.ped_radius,
            ped_cap: t.ped_cap,
            clip_frames: self.clip_frames,
            clip_base: self.clip_base,
            lamp_tail: self.lamps.0,
            lamp_head: self.lamps.1,
            lamp_misc: [night, self.lamps.2, seconds.rem_euclid(3600.0) as f32, if look.options.car_signals { 1.0 } else { 0.0 }],
            // before the shadows only the cascades refreshed this frame, and the camera only
            // without an occlusion pass this frame.
            // y: (`--car-materials`) the cars' materials' level (agents_draw.wgsl `ag_car_on`; 0 as before).
            // z: bit 0 `--car-lamps`, bit 1 `--car-wet`, bit 2 `--car-finish`, bit 3 `--car-signals`, bit 4 `injury_fx` (`!no_injury_fx`), bit 5 `--stable-car-shadows`.
            // z continued: bit 6 hero, bits 7/8 rail lighting/finish, bit 9 coupe reflections, bit 10 coupe metallic paint, bit 11 lamp covers, bit 12 world shadows, bit 13 wheel finish.
            // bit 16 the first cascade's casters at the camera's own level (`--near-shadows`, `--car-cabin-shadows`).
            // w: bit 0 corridor boxes, bits 1..15 player row, bits 16..31 player model + 1 (zero disables).
            misc: [
                ((look.encoded_shadow_mask() & 0b111) << 1) | if self.camera_late.load(Ordering::Relaxed) { 0 } else { 1 },
                look.options.car_materials as u32,
                (look.options.car_lamps > 0) as u32
                    | ((look.options.car_wet > 0) as u32) << 1
                    | ((look.options.car_finish > 0) as u32) << 2
                    | (look.options.car_signals as u32) << 3
                    | (look.options.injury_fx as u32) << 4
                    | (look.options.stable_car_shadows as u32) << 5
                    | (self.hero.as_ref().is_some_and(|h| h.active_count() > 0) as u32) << 6
                    | (look.options.rail_lighting as u32) << 7
                    | ((look.options.rail_lighting && look.options.rail_finish) as u32) << 8
                    | (look.options.coupe_reflections as u32) << 9
                    | (look.options.coupe_metallic as u32) << 10
                    | (look.options.coupe_lens_glass as u32) << 11
                    | (look.options.wheel_finish as u32) << 13
                    | (look.options.rotor_pbr as u32) << 14
                    | (look.options.caliper_pbr as u32) << 15
                    | scene_flags(eo_look::shadow::near_casters(), crate::room_base::asked())
                    | self.dents.as_ref().map_or(0, |g| crate::agents_dents::MISC_DENTS_LIVE * g.live() as u32), // bit 24 (`--car-damage`): a drawn car is dented
                1 | self.player_caster(),
            ],
            view_proj: vp.to_cols_array_2d(),
            cre_radius: t.cre_radius,
            cre_cap: t.cre_cap,
            sign: bytemuck::cast(self.bus_sign),
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let pc = AgParams { misc: [0b0001, p.misc[1], p.misc[2], 1], ..p }; // after the pyramid, the camera (w: corridor boxes to the far plane)
        queue.write_buffer(&self.params_c, 0, bytemuck::bytes_of(&pc));
        let f = AgFrame {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).to_array(),
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 0.0],
            ambient_sky: [0.0; 4],
            ambient_ground: [0.0; 4],
            // y: the weathering level's switch bits only (`--grime`; 0 by default), read by agents_draw.wgsl's cars.
            copy_step: [0.0, crate::facade::grime_bits(look.options.grime) as f32, 0.0, self.cc0_run.load(Ordering::Relaxed) as f32],
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&f));
        self.prev_tracker.lock().unwrap().frame_drawn();
        if let Some(prev_buf) = &self.vel_prev_live_bones_buf {
            let mut hist = self.live_palette_hist.lock().unwrap();
            if hist.sync_held() {
                queue.write_buffer(prev_buf, 0, bytemuck::cast_slice(&hist.prev_hero));
            }
        }
    }

    /// The compute pass and the casters into the cascades the look refreshed
    /// this frame (after `LookGpu::encode_shadows`, before the city pass).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu) {
        self.encode_with(enc, look, true);
    }

    /// `encode`; without `casters` the caller draws them (`draw_shadow_view`)
    /// in a pass of its own (`--merge-caster-passes`).
    pub(crate) fn encode_with(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, casters: bool) {
        let n = self.count();
        let on = self.enabled() && n > 0;
        self.active.store(on, Ordering::Relaxed);
        // (`--npc-hero`) the heroes' morphed and skinned vertices and hoisted per-hero ground bounce.
        if let Some(h) = self.hero.as_ref().filter(|_| self.enabled()) {
            h.encode_morph_and_ground_bounce(enc, Some(look));
        }
        if !on {
            return;
        }
        let ts = self.timing.lock().unwrap().clone();
        let mask = look.encoded_shadow_mask();
        let list: Vec<usize> = (0..3).filter(|c| mask & (1 << c) != 0).collect();
        let cam_late = self.camera_late.load(Ordering::Relaxed);
        enc.clear_buffer(&self.counts, 0, None);
        enc.clear_buffer(&self.hist, 0, None);
        enc.clear_buffer(&self.stats, 0, None);
        if let Some(spans) = &self.camera_spans { spans.begin(enc); }
        // The histograms and their tier cutoffs (`classify`, `cutoffs`) run on
        // every frame: the camera's `assign` reads the cutoffs, here or, with
        // the camera late, in `cull_camera`, which has no stages of its own for
        // them. With the camera late and no cascade refreshed this frame
        // (`encoded_shadow_mask` 0: shadows off, or the sun at or under the
        // horizon with no moon for the key) only those two run; the per-view
        // stages would serve no view. (They were skipped too: the cutoffs read
        // 0 and every agent but the player fell past the last tier, so no
        // person, car or animal was drawn, while the player and the contact
        // patches, which take no cutoff, were.)
        let stages = if list.is_empty() && cam_late { &self.cull[..2] } else { &self.cull[..] };
        {
            let tw = ts.as_ref().map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(*b), end_of_pass_write_index: Some(*b + 1) });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("agents-cull"), timestamp_writes: tw });
            pass.set_bind_group(0, &self.cull_bg, &[]);
            let groups = n.div_ceil(64);
            for (k, p) in stages.iter().enumerate() {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(if k == 1 || k == 3 { 1 } else { groups }, 1, 1);
            }
            if !cam_late && let Some(spans) = &self.camera_spans {
                spans.encode(&mut pass, self.mesh_count);
            }
        }
        let layers = look.shadow_layer_views();
        if list.is_empty() || !casters {
            if let Some((q, b)) = &ts {
                // Keep the query pair written.
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("agents-casters (none this frame)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(*b + 2), end_of_pass_write_index: Some(*b + 3) }),
                });
            }
            return;
        }
        for (k, &c) in list.iter().enumerate() {
            let tw = ts.as_ref().and_then(|(q, b)| {
                let begin = (k == 0).then_some(*b + 2);
                let end = (k == list.len() - 1).then_some(*b + 3);
                (begin.is_some() || end.is_some()).then_some(wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: begin, end_of_pass_write_index: end })
            });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("agents-casters"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &layers[c],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: tw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw_shadow_view(&mut pass, c, c, look);
        }
    }

    pub(crate) fn shadow_atlas_active(&self) -> bool {
        self.shadow_atlas.is_some() && self.active.load(Ordering::Relaxed)
    }

    pub(crate) fn draw_shadow_view(&self, pass: &mut wgpu::RenderPass<'_>, c: usize, view: usize, look: &LookGpu) {
        self.draw_shadow_list(pass, c, view, look, None);
    }

    /// (`--posed-page-cull`) As `draw_shadow_view` of cascade 0, from page
    /// `slot`'s own lists when `encode_page_cull` made them.
    pub(crate) fn draw_page_shadow(&self, pass: &mut wgpu::RenderPass<'_>, slot: Option<usize>, view: usize, look: &LookGpu) {
        self.draw_shadow_list(pass, 0, view, look, slot);
    }

    /// Before the sun pages are drawn, after this frame's cascade cull. False:
    /// not asked for, off, or no agents.
    pub(crate) fn encode_page_cull(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, pages: u32) -> bool {
        let Some(cull) = self.page_cull.as_ref().filter(|_| crate::props_page_cull::on() && self.active.load(Ordering::Relaxed)) else { return false };
        cull.encode(queue, enc, pages);
        true
    }

    pub(crate) fn page_cull_counts(&self) -> Option<Vec<serde_json::Value>> {
        self.page_cull.as_ref().map(page_cull::PeopleCull::pages)
    }

    pub(crate) fn skin_camera_status(&self) -> Option<serde_json::Value> {
        self.camera_spans.as_ref().filter(|_| self.active.load(Ordering::Relaxed))
            .map(page_cull::CameraCull::status)
    }

    fn draw_shadow_list(&self, pass: &mut wgpu::RenderPass<'_>, c: usize, view: usize, look: &LookGpu, page: Option<usize>) {
        if !self.active.load(Ordering::Relaxed) { return; }
        let m = self.mesh_count as u64;
        let shadow_pipe = if look.options.shadow_slope_bias || look.options.stable_car_shadows || look.options.z_stabilize { &self.shadow_sloped } else { &self.shadow };
        pass.set_pipeline(shadow_pipe);
        pass.set_bind_group(0, &self.view_bg, &[(view as u64 * 256) as u32]);
        if let Some(atlas) = &self.shadow_atlas { pass.set_bind_group(1, atlas, &[]); }
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        match (page, &self.page_cull) {
            (Some(slot), Some(cull)) => cull.issue(pass, slot),
            _ => pass.multi_draw_indexed_indirect(&self.cmds, (2 + c as u64) * m * DRAW_ARGS_BYTES, self.mesh_count),
        }
        // (`--npc-hero`) the heroes cast into the first cascade themselves (the crowd left them out of it).
        if let Some(h) = self.hero.as_ref().filter(|_| c == 0) {
            h.draw_shadow(pass, &self.view_bg, look.options.z_stabilize, view);
        }
    }

    /// whether the coming frames test the camera view against the
    /// occlusion pyramid (`cull_camera`, inside the pyramid pass) instead of
    /// in `encode`. Set before `update`.
    pub fn set_camera_late(&self, on: bool) {
        self.camera_late.store(on, Ordering::Relaxed);
    }

    /// inside the occlusion compute pass, after the pyramid: the camera
    /// view's tiers and commands, an agent the pyramid hides left out
    /// (`hzb_bg`: `OcclusionGpu::late_bgl`'s group). The casters were assigned
    /// in `encode`, before the shadow passes, as they must be: a car hidden
    /// from the camera still casts a shadow the camera sees.
    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        if !self.active.load(Ordering::Relaxed) || !self.camera_late.load(Ordering::Relaxed) {
            return;
        }
        let groups = self.count().div_ceil(64);
        pass.set_bind_group(0, &self.cull_bg_c, &[]);
        pass.set_bind_group(1, hzb_bg, &[]);
        for (k, p) in self.cull_c.iter().enumerate() {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(if k == 1 { 1 } else { groups }, 1, 1);
        }
        if let Some(spans) = &self.camera_spans { spans.encode(pass, self.mesh_count); }
    }

    /// Inside the city pass, after the opaque city list. Leaves the agent
    /// vertex and index buffers bound: the caller binds its own again.
    pub fn draw_opaque(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        self.draw_opaque_rt(pass, look, None);
    }

    pub(crate) fn preview_layouts(&self) -> [wgpu::BindGroupLayout; 3] {
        std::array::from_fn(|i| self.opaque.get_bind_group_layout(i as u32))
    }

    pub(crate) fn draw_preview(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, pipe: &wgpu::RenderPipeline, glass: bool) {
        if !self.active.load(Ordering::Relaxed) { return; }
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        let wear = self.wear.group(0); // (`--car-wear`) with the masks once a body's are ready
        pass.set_bind_group(2, wear.as_ref().unwrap_or(&self.data_bg), &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        let offset = if glass { self.mesh_count as u64 * DRAW_ARGS_BYTES } else { 0 };
        pass.multi_draw_indexed_indirect(&self.cmds, offset, self.mesh_count);
    }

    /// Forward opaque cars use their traced pipeline with a live scene
    /// binding. Views without a scene or forward specialization keep the
    /// ordinary draw. Mapped receiver views use draw_receivers and draw_rest.
    pub fn draw_opaque_rt(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, rt_bg: Option<&wgpu::BindGroup>) {
        self.draw_color(pass, look, rt_bg, true, false);
    }

    pub fn people_receiver_ready(&self) -> bool {
        self.people_receiver.is_some()
    }

    /// Actual indirect slots in the last main view, including zero-instance commands.
    pub fn people_receiver_slots(&self) -> u32 {
        self.people_receiver.as_ref().map_or(0, |r| r.submitted.load(Ordering::Relaxed))
    }

    pub(crate) fn begin_people_view(&self) {
        if let Some(r) = &self.people_receiver { r.submitted.store(0, Ordering::Relaxed); }
    }

    /// The frame's encoded opaque command ranges. A zero count is not a visibility test.
    pub fn sampled_people_paths(&self, draw: impl FnOnce()) -> [u32; 2] {
        let taps = self.sampled_people_slots.get_or_init(Default::default);
        for tap in taps { tap.store(0, Ordering::Relaxed); }
        draw();
        taps.each_ref().map(|t| t.load(Ordering::Relaxed))
    }

    /// (`--agent-shaders-by-kind`) whether the cars' and the people's receivers have a
    /// version compiled for their bodies.
    pub fn receivers_by_kind(&self) -> [bool; 2] {
        [self.receiver_by_kind.is_some(), self.people_receiver.as_ref().is_some_and(|r| r.by_kind.is_some())]
    }

    pub fn people_receiver_ranges(&self) -> &[std::ops::Range<u32>] {
        self.people_receiver.as_ref().map_or(&[], |r| r.ranges.early.as_slice())
    }

    /// Vehicle command slots and whether the opaque people ranges were submitted.
    pub(crate) fn draw_receivers(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, people: bool) -> (u32, bool) {
        let Some(pipe) = &self.receiver else { return (0, false) };
        if !self.active.load(Ordering::Relaxed) { return (0, false); }
        let first = depth_first::whose(!self.residents.is_empty());
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        let wear = self.wear.group(0); // (`--car-wear`) with the masks once a body's are ready
        pass.set_bind_group(2, wear.as_ref().unwrap_or(&self.data_bg), &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        let vehicles =self.people_pipes.as_ref().map_or(self.mesh_count, |(k, _, _)| *k);
        // (`--agent-shaders-by-kind`) the same draws with the receivers compiled for their bodies
        let by_kind = by_kind::drawn();
        let cars = self.receiver_by_kind.as_ref().filter(|_| by_kind);
        let (pipe, car_depth) = cars.map_or((pipe, self.receiver_depth.as_ref()), |p| (&p.pipe, p.depth.as_ref()));
        // every solid depth before anything is lit: a person behind a car is not lit either
        if let Some(depth) = car_depth.filter(|_| first & depth_first::CARS != 0) {
            pass.set_pipeline(depth);
            pass.multi_draw_indexed_indirect(&self.cmds, 0, vehicles);
        }
        let people = self.people_receiver.as_ref().filter(|_| people
            && (!crate::lab::enabled() || crate::lab::toggle_bool("people_receivers", true)));
        let people_of = |r: &'_ people_receiver::Receiver| -> (wgpu::RenderPipeline, Option<wgpu::RenderPipeline>) {
            r.by_kind.as_ref().filter(|_| by_kind).map_or_else(
                || (r.pipe.clone(), r.depth.clone()), |p| (p.pipe.clone(), p.depth.clone()))
        };
        let people_pipes = people.map(people_of);
        if let Some((r, depth)) = people.zip(people_pipes.as_ref().and_then(|p| p.1.as_ref())).filter(|_| first & depth_first::PEOPLE != 0) {
            pass.set_pipeline(depth);
            people_receiver::draw(pass, &self.cmds, &r.ranges.early);
        }
        pass.set_pipeline(pipe);
        pass.multi_draw_indexed_indirect(&self.cmds, 0, vehicles);
        if let Some(slots) = self.sampled_car_slots.get() {
            slots.store(vehicles, Ordering::Relaxed);
        }
        let Some(r) = people else { return (vehicles, false) };
        pass.set_pipeline(&people_pipes.as_ref().expect("with the receiver").0);
        let n = people_receiver::draw(pass, &self.cmds, &r.ranges.early);
        r.submitted.store(n, Ordering::Relaxed);
        if let Some(taps) = self.sampled_people_slots.get() {
            taps[0].fetch_add(n, Ordering::Relaxed);
        }
        (vehicles, true)
    }

    /// The camera's opaque command prefix actually encoded by this draw.
    /// One owner draws the still. A missing receiver or fallback records zero.
    pub fn sample_car_receiver(&self, draw: impl FnOnce()) -> u32 {
        let slots = self.sampled_car_slots.get_or_init(|| AtomicU32::new(0));
        slots.store(0, Ordering::Relaxed);
        draw();
        slots.load(Ordering::Relaxed)
    }

    /// A library with interleaved people and vehicles keeps the ordinary draw.
    /// Bores, contact patches and heroes always draw after the composite.
    pub(crate) fn draw_rest(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, rt_bg: Option<&wgpu::BindGroup>, people_drawn: bool) {
        self.draw_color(pass, look, rt_bg, self.receiver.is_none(), people_drawn);
    }

    /// The opaque, glass and people pipelines this frame draws with: the lab's split set
    /// (`agent_split` 1) when it was built, else the library's own.
    fn draw_set(&self) -> (&wgpu::RenderPipeline, &wgpu::RenderPipeline, Option<&(u32, wgpu::RenderPipeline, wgpu::RenderPipeline)>) {
        match &self.split_alt {
            Some(a) if agent_split_mode() == 1 => (&a.opaque, &a.glass, Some(&a.people)),
            _ => (&self.opaque, &self.glass, self.people_pipes.as_ref()),
        }
    }

    fn draw_color(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, rt_bg: Option<&wgpu::BindGroup>, vehicles: bool, people_drawn: bool) {
        if self.active.load(Ordering::Relaxed) {
            let (set_opaque, _, set_people) = self.draw_set();
            let rt = if vehicles { self.car_rt_pipes(rt_bg, false) } else { None };
            pass.set_pipeline(rt.map_or(set_opaque, |(p, _, _)| p));
            pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
            look.bind_main(pass);
            // (`--car-rt-maps`) the cars' group 2 differs from the agents' own: bound back after their draw
            let data = rt.map_or(&self.data_bg, |(_, data, _)| data);
            let rebind = !std::ptr::eq(data, &self.data_bg);
            // (`--car-wear`) each group with the masks once a body's are ready (target 1: the cars' maps')
            let wear = self.wear.group(0);
            let wear_cars = if rebind { self.wear.group(1) } else { None };
            let own = wear.as_ref().unwrap_or(&self.data_bg);
            pass.set_bind_group(2, if rebind { wear_cars.as_ref().unwrap_or(data) } else { own }, &[]);
            if let Some((_, _, Some(bg))) = rt {
                pass.set_bind_group(3, bg, &[]);
            }
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            if let Some((k, people, _)) = set_people {
                // (`--car-finish`) the cars' meshes, then the people's in their own pipeline
                if vehicles {
                    pass.multi_draw_indexed_indirect(&self.cmds, 0, *k);
                }
                pass.set_pipeline(people);
                if rebind {
                    pass.set_bind_group(2, &self.data_bg, &[]);
                }
                // A forward-only view, a failed specialization and a lab rollback
                // all draw the original suffix, including empty mesh slots.
                let n = if let Some(r) = self.people_receiver.as_ref().filter(|_| people_drawn) {
                    people_receiver::draw(pass, &self.cmds, &r.ranges.late)
                } else {
                    pass.multi_draw_indexed_indirect(&self.cmds, *k as u64 * DRAW_ARGS_BYTES, self.mesh_count - k);
                    self.mesh_count - k
                };
                if let Some(taps) = self.sampled_people_slots.get() {
                    taps[1].fetch_add(n, Ordering::Relaxed);
                }
            } else if vehicles {
                if let Some(depth) = self.solid_depth.as_ref().filter(|_| rt.is_none() && depth_first::whose(false) != 0) {
                    pass.set_pipeline(depth);
                    pass.multi_draw_indexed_indirect(&self.cmds, 0, self.mesh_count);
                    pass.set_pipeline(set_opaque);
                }
                pass.multi_draw_indexed_indirect(&self.cmds, 0, self.mesh_count);
                if rebind {
                    pass.set_bind_group(2, &self.data_bg, &[]);
                }
            }
            // (`--tunnels`) the same list again for the agents in a bore (the first draw discarded them).
            if let Some(b) = self.bore.get().filter(|_| self.bore_live.load(Ordering::Relaxed)) {
                pass.set_pipeline(&b[0]);
                pass.multi_draw_indexed_indirect(&self.cmds, 0, self.mesh_count);
            }
            // (`--people-contact`) the ground round each person, occluded by them (same groups bound).
            if let Some(p) = &self.people_contact {
                pass.set_pipeline(p);
                pass.draw(0..6, 0..self.count());
            }
        }
        // (`--npc-hero`) the heroes: skin, the opaque eyes, the wet cornea, then the hair.
        if let Some(h) = self.hero.as_ref().filter(|_| self.enabled()) {
            h.draw_opaque(pass, look);
        }
    }

    /// (`--car-contact`) Whether the cars' occlusion of the street will read this depth after the city pass.
    pub fn contact_reads(&self, depth: &wgpu::TextureView) -> bool {
        self.contact.is_some() && crate::agents_contact::Contact::reads(depth)
    }

    /// (`--npc-hero`) Whether the heroes' subsurface pass will read this depth after the city pass.
    pub fn hero_reads_depth(&self, depth: &wgpu::TextureView) -> bool {
        self.enabled() && self.hero.as_ref().is_some_and(|h| h.reads_depth(depth))
    }

    /// (`--npc-hero`) After the city pass: the separable subsurface blur on the heroes' skin.
    pub fn encode_hero_ssss(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView) {
        if let Some(h) = self.hero.as_ref().filter(|_| self.enabled()) {
            h.encode_ssss(enc, look, hdr, depth);
        }
    }

    /// DRS-aware variant of [`Self::encode_hero_ssss`].
    pub fn encode_hero_ssss_active(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, active_size: (u32, u32)) {
        if let Some(h) = self.hero.as_ref().filter(|_| self.enabled()) {
            h.encode_ssss_active(enc, look, hdr, depth, active_size);
        }
    }

    /// (`--car-contact`) After the city pass: the street round each car near
    /// the eye multiplied by what its body leaves of the light (agents_contact.wgsl).
    /// Nothing without the switch or without agents this frame.
    pub fn encode_contact(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let Some(c) = &self.contact else { return };
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        c.encode(&self.pipes.device, enc, &self.draw_bg, &self.data_bg, look, hdr, depth, self.count());
    }

    /// DRS-aware variant of [`Self::encode_contact`].
    pub fn encode_contact_active(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, active_size: (u32, u32)) {
        let Some(c) = &self.contact else { return };
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        c.encode_active(&self.pipes.device, enc, &self.draw_bg, &self.data_bg, look, hdr, depth, self.count(), active_size);
    }

    /// The shared palette containing this frame's door and lid transforms.
    pub(crate) fn opening_bones(&self) -> &wgpu::Buffer {
        &self.bones
    }

    /// the agent instances, the model table and how many agents are live (the lights' gather reads them).
    pub fn sky_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, u32) {
        let n = if self.active.load(Ordering::Relaxed) { self.count.load(Ordering::Relaxed) } else { 0 };
        (&self.agents, &self.models_buf, n)
    }

    /// True when the velocity pipeline is compiled and at least one moving agent is live.
    pub fn has_live_velocity(&self) -> bool {
        self.velocity.is_some() && self.active.load(Ordering::Relaxed) && self.count.load(Ordering::Relaxed) > 0
    }

    /// the camera's visible agents again, into the velocity target (after the city pass).
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if self.active.load(Ordering::Relaxed)
            && let Some(p) = &self.velocity
        {
            pass.set_pipeline(p);
            pass.set_bind_group(0, &self.draw_bg, &[]);
            look.bind_main(pass);
            pass.set_bind_group(2, &self.data_bg, &[]);
            if let Some(prev_bg) = &self.vel_prev_bg {
                pass.set_bind_group(3, prev_bg, &[]);
            }
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.multi_draw_indexed_indirect(&self.cmds, 0, self.mesh_count);
            if let Some(probe) = &self.player_probe {
                let hist = self.live_palette_hist.lock().unwrap();
                probe.velocity(self.vel_prev_bg.is_some(), &hist.cur_hero, &hist.prev_hero);
            }
            if let Some(pg) = &self.velocity_glass && self.glass_end != 0 {
                pass.set_pipeline(pg);
                pass.multi_draw_indexed_indirect(&self.cmds, self.mesh_count as u64 * DRAW_ARGS_BYTES, self.glass_end);
            }
        }
        // (`--npc-hero`) LOD0 hero characters write their own morphed + live-skinned motion vectors.
        if let Some(h) = self.hero.as_ref().filter(|_| self.enabled()) {
            h.draw_velocity(pass, look);
        }
    }

    /// Inside the city pass, after the city's transparent list: glass and lenses.
    pub fn draw_glass(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        self.draw_glass_rt(pass, look, None);
    }

    /// A fully opaque patch must hide later draws, including the glass
    /// and lamps of cars behind it. The normal glass pass accepts equal depth.
    pub(crate) fn draw_film_depth(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if self.glass_end == 0 || !self.active.load(Ordering::Relaxed) || !look.opaque_agent_film() {
            return;
        }
        let pipeline = self.film_depth.get_or_init(|| {
            let p = &self.pipes;
            let masked = |format| Some(wgpu::ColorTargetState {
                format, blend: None, write_mask: wgpu::ColorWrites::empty(),
            });
            let targets = [masked(crate::look::HDR_FORMAT), masked(IDS_FORMAT)];
            let module = self.film_module.as_ref().unwrap_or(&p.module);
            p.make_for_targets(&p.layout, module, "agent-film-depth", "agent_film_depth",
                false, &targets[..1 + usize::from(p.debug_ids)])
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        pass.multi_draw_indexed_indirect(&self.cmds, self.mesh_count as u64 * DRAW_ARGS_BYTES, self.glass_end);
    }

    /// `draw_glass`, and (`--car-rt`) the cars' glass in their traced pipeline (as `draw_opaque_rt`).
    pub fn draw_glass_rt(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, rt_bg: Option<&wgpu::BindGroup>) {
        if self.glass_end == 0 || !self.active.load(Ordering::Relaxed) {
            return;
        }
        let (_, set_glass, set_people) = self.draw_set();
        let rt = self.car_rt_pipes(rt_bg, true);
        // (`--car-sharp-reflections`) the windows' own rays; the lab's `car_glass_rays` 0: their maps
        let rays = rt.and(self.car_rt.get()).and_then(|p| p.as_ref()?.glass_rays.as_ref())
            .filter(|_| crate::rt_reflect::mirror::active() && crate::lab::toggle_bool("car_glass_rays", true));
        // (`--glass-early-tests`; the lab toggle picks the other form)
        pass.set_pipeline(&self.pipes.glass_pairs.pick(rays.unwrap_or(rt.map_or(set_glass, |(p, _, _)| p))));
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, rt.map_or(&self.data_bg, |(_, data, _)| data), &[]);
        if let Some(bg) = rt.and_then(|(_, _, bg)| bg).or(rays.and(rt_bg)) {
            pass.set_bind_group(3, bg, &[]);
        }
        // (`--car-rt-maps`) the cars' group 2 differs from the agents' own: bound back after their draw
        let rebind = rt.is_some_and(|(_, data, _)| !std::ptr::eq(data, &self.data_bg));
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        if let Some((k, _, people)) = set_people.filter(|(k, ..)| *k < self.glass_end) {
            // (`--car-finish`) the cars' glass and lenses, then the people's in their own pipeline
            pass.multi_draw_indexed_indirect(&self.cmds, self.mesh_count as u64 * DRAW_ARGS_BYTES, *k);
            pass.set_pipeline(&self.pipes.glass_pairs.pick(people));
            if rebind {
                pass.set_bind_group(2, &self.data_bg, &[]);
            }
            pass.multi_draw_indexed_indirect(&self.cmds, (self.mesh_count + k) as u64 * DRAW_ARGS_BYTES, self.glass_end - k);
        } else {
            pass.multi_draw_indexed_indirect(&self.cmds, self.mesh_count as u64 * DRAW_ARGS_BYTES, self.glass_end);
            if rebind {
                pass.set_bind_group(2, &self.data_bg, &[]);
            }
        }
        if let Some(b) = self.bore.get().filter(|_| self.bore_live.load(Ordering::Relaxed)) {
            pass.set_pipeline(&b[1]);
            pass.multi_draw_indexed_indirect(&self.cmds, self.mesh_count as u64 * DRAW_ARGS_BYTES, self.glass_end);
        }
    }

    /// Camera scatter only, excluding the three cascade lists and page scratch.
    /// The caller must restrict the result to nonempty camera command ranges.
    pub fn camera_scatter_readback(&self, ctx: &GpuContext) -> Result<Option<Vec<u32>>> {
        let Some(visible) = &self.camera_scatter else { return Ok(None) };
        let size = u64::from(AGENT_CAPACITY) * 4;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agent-camera-scatter-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(visible, 0, &staging, 0, size);
        ctx.queue.submit([enc.finish()]);
        Ok(Some(bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &staging)?)))
    }

    /// The command lists as the last cull wrote them (tests; blocks): camera
    /// opaque, camera transparent, cascades 0..2, `mesh_count` commands each.
    pub fn commands_readback(&self, ctx: &GpuContext) -> Result<Vec<[u32; 5]>> {
        let size = self.cmds.size();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("agent-cmds-readback"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.cmds, 0, &staging, 0, size);
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &staging)?);
        Ok(words.chunks_exact(5).take(self.mesh_count as usize * LISTS as usize).map(|c| [c[0], c[1], c[2], c[3], c[4]]).collect())
    }

    /// The stats words of the last cull (tests; blocks): see `STATS_WORDS`.
    pub fn stats_readback(&self, ctx: &GpuContext) -> Result<Vec<u32>> {
        let size = self.stats.size();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("agent-stats-readback"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.stats, 0, &staging, 0, size);
        ctx.queue.submit([enc.finish()]);
        Ok(bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &staging)?))
    }

    /// Slots per model (vehicles: LOD0-2 + box; hero, near, mid, far).
    pub const LOD_SLOTS: usize = LODS;
}

#[cfg(test)]
#[path = "enclosed_agent_tests.rs"]
mod enclosed_agent_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn primary_capture_uses_final_claims_and_cannot_reuse_an_old_draw() {
        let capture = super::PrimaryCapture::default();
        let rows = [eo_agents::GpuAgent::default()];
        capture.observe(&rows);
        assert_eq!(capture.finish(), None);
        capture.begin();
        capture.observe(&rows);
        let claimed = super::AgentUpload::new(&rows, &[0], &[]);
        capture.observe(&claimed.agents);
        let (count, hash) = capture.finish().unwrap();
        assert_eq!(count, 1);
        assert_eq!(hash, eo_assets::glb::sha256_hex(bytemuck::cast_slice(&claimed.agents)));
        assert_ne!(hash, eo_assets::glb::sha256_hex(bytemuck::cast_slice(&rows)));
        capture.begin();
        assert_eq!(capture.finish(), None);
        capture.begin();
        capture.observe(&[]);
        assert_eq!(capture.finish(), Some((0, eo_assets::glb::sha256_hex(&[]))));
        capture.begin();
        capture.observe(&rows);
        capture.begin();
        assert_eq!(capture.finish(), None);
    }

    #[test]
    fn card_actor_upload_keeps_original_rows_across_claims_and_capacity() {
        use super::{AGENT_CAPACITY, AgentUpload, CardActor};
        let cap = AGENT_CAPACITY as usize;
        let agents = vec![eo_agents::GpuAgent::default(); cap + 1];
        let mut actors = vec![None; agents.len()];
        actors[0] = Some(CardActor::Vehicle(0));
        actors[cap - 1] = Some(CardActor::Walker(u64::MAX));
        let claimed = [cap as u32 - 1, cap as u32];
        for claims in [&[][..], &claimed[..]] {
            let upload = AgentUpload::new(&agents, claims, &actors);
            assert_eq!(upload.agents.len(), cap);
            assert_eq!(upload.vehicle(0), actors[0]);
            assert_eq!(upload.walker(cap - 1), actors[cap - 1]);
            assert_eq!(upload.walker(0), None);
            assert_eq!(upload.vehicle(cap - 1), None);
            assert_eq!(upload.walker(1), None);
            assert_eq!(upload.walker(cap), None);
            let marked = upload.agents[cap - 1].flags & eo_agents::AGENT_HERO_CLAIMED != 0;
            assert_eq!(marked, !claims.is_empty());
            for invalid in [&[][..], &actors[..cap]] {
                let unbound = AgentUpload::new(&agents, claims, invalid);
                assert_eq!(unbound.vehicle(0), None);
                assert_eq!(unbound.walker(cap - 1), None);
            }
            assert_eq!(AgentUpload::new(&agents[..cap], claims, &actors).vehicle(0), None);
        }
        assert_eq!(agents[cap - 1].flags & eo_agents::AGENT_HERO_CLAIMED, 0);
    }

    #[test]
    fn card_actor_rail_leaves_do_not_duplicate_the_vehicle() {
        let body = crate::rt_scene::RtAgentInstance {
            card_actor: Some(super::CardActor::Vehicle(91)), model: 7, flags: 0, color: 0,
            pos: [1., 2., 3.], rot: [0., 0., 0., 1.], scale: 1.,
        };
        for lamps in [true, false] {
            let leaf = super::rail_leaf(body, 8, glam::Vec3::X, lamps);
            assert_eq!(leaf.card_actor, None);
            assert_eq!(leaf.pos, [2., 2., 3.]);
            assert_eq!(leaf.model, 8);
            assert_eq!(leaf.flags & super::FLAG_PARKED != 0, lamps);
        }
    }

    #[test]
    fn people_room_light_shaders() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::people_hero::{HeroPeopleFeatures, hero_shader_sources};

        let shading = "const SF_PEOPLE_SHADING: bool = true;\nconst SF_PEOPLE_BOUNCE: bool = false;\nconst SF_PEOPLE_LAMPS: bool = true;";
        for (interior_volumes, sources) in [(false, true), (true, false), (true, true)] {
            let features = ShaderFeatures { interior_volumes, ..ShaderFeatures::NONE };
            with_shader_features(features, || {
                let people = super::people_source(features, shading, interior_volumes, true, false);
                let hero = hero_shader_sources(HeroPeopleFeatures::ALL, false);
                let strands = crate::people_strands::draw_shader_source(HeroPeopleFeatures::ALL, false);
                for shader in [people, hero.hair, hero.skin, hero.eye, hero.fur, strands] {
                    crate::cache_visibility_test::validate(&crate::true_sources::enforced(shader, sources));
                }
            });
        }
    }

    #[test]
    fn people_room_light_portals_gpu() {
        use crate::interior_volumes::{IV_SEAL_SKY, InteriorVolume, WGSL};

        // Adjacent rooms with facing doorways across the middle half of the wall.
        let room = |x: f64, side: usize| {
            let mut v = InteriorVolume::from_basis(
                [x, 0.], [1., 0.], [0., 1.], [4., 4.], 0., 3.,
                IV_SEAL_SKY | crate::room_base::IV_ROOM_BASE,
            ).unwrap().with_portal(0., 0., 1u32 << side, 0.);
            v.haze_params[side] = ((1024 << 12) | 3071) as f32;
            v.probe_box_max[3] = 4095.;
            v
        };
        let rooms = [room(0., 3), room(4.5, 2)];
        let src = format!(r#"{}
var<private> look: Look;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@group(0) @binding(1) var<storage, read> lx_interiors: array<InteriorVolume>;
{WGSL}
@compute @workgroup_size(1)
fn furnace() {{
    look.lx[20].w = 2.;
    look.lx[21].w = 1.;
    let p = vec3f(2., 1., 2.);
    let local = vec3f(2., 2., 2.);
    let across = vec3f(6., 2., 2.);
    let street = vec3f(-2., 1., 2.);
    let inside = iv_light_receiver(p, true);
    let outside = iv_light_receiver(street, true);
    let wall = iv_light_receiver(vec3f(2., 1., .25), true);
    results[0] = vec4f(vec4<bool>(
        iv_receives_lamp(inside, local, true),
        iv_receives_lamp(wall, vec3f(6., 2., .25), true),
        iv_receives_lamp(inside, across, true),
        iv_receives_lamp(outside, local, true)));
    let legacy = iv_light_receiver(p, false);
    look.lx[21].w = 0.;
    let disabled = iv_light_receiver(p, true);
    look.lx[21].w = 1.;
    look.lx[20].w = 0.;
    let empty = iv_light_receiver(p, true);
    results[1] = vec4f(vec4<bool>(
        iv_receives_lamp(outside, street, false),
        iv_receives_lamp(legacy, street, false),
        iv_receives_lamp(disabled, street, false),
        iv_receives_lamp(empty, street, false)));
}}"#, crate::look::look_common_source());
        let Some(rows) = crate::metal_energy_tests::read_grid_with_input(
            src, 1, 1, Some((1, bytemuck::cast_slice(&rooms))),
        ) else { return };
        assert_eq!(rows[0], [1., 0., 1., 0., 1., 1., 1., 1.]);
    }

    #[test]
    fn glass_draws_reach_the_last_transparent_mesh_even_after_a_gap() {
        use super::glass_draw_end;
        let mut meshes = [eo_agents::GpuMesh::default(); 12];
        assert_eq!(glass_draw_end(&meshes), 0);
        for i in [0, 2, 9, 11] {
            meshes[i].glass_count = 3;
            assert_eq!(glass_draw_end(&meshes), i as u32 + 1);
        }
    }

    /// The people's switches (`set_people_contact`, `set_people_capsules`, ...) are process-wide:
    /// the tests that flip them hold this so they do not flip them under one another.
    static PEOPLE_SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());

    // WGSL validation alone accepted references to fields of AgSurf that
    // failed during Vulkan code generation, before the first character draw.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn fitted_mixed_draw_translates_both_stages_to_spirv() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::people_hero::{HeroPeopleFeatures, with_hero_features};
        use wgpu::naga::{ShaderStage, back::{pipeline_constants, spv}, front::wgsl, valid};

        let _guard = PEOPLE_SWITCHES.lock().unwrap();
        let mut features = ShaderFeatures::NONE;
        features.npc_hero = true;
        for full in [false, true] {
            features.brushed_metal = full;
            let text = with_shader_features(features, || with_hero_features(HeroPeopleFeatures::ALL, || {
                super::with_npc_realism(full, || super::mixed_draw_source(features, true, full, full, false))
            }));
            assert!(text.contains("ag_fitted_surface("));
            let module = wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
            let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
                .validate(&module).unwrap();
            for (stage, name) in [(ShaderStage::Vertex, "agent_vs"), (ShaderStage::Fragment, "agent_fs")] {
                let (m, i) = pipeline_constants::process_overrides(&module, &info, Some((stage, name)), &Default::default()).unwrap();
                let opts = spv::Options { lang_version: (1, 3), fake_missing_bindings: true, ..Default::default() };
                let pipeline = spv::PipelineOptions { shader_stage: stage, entry_point: name.into() };
                let words = spv::write_vec(&m, &i, &opts, Some(&pipeline)).unwrap();
                assert_eq!(words[0], 0x0723_0203);
            }
        }
    }

    /// The fields of `struct <name> { ... };` in `src`, comments dropped.
    fn wgsl_fields(src: &str, name: &str) -> Vec<String> {
        let start = src.find(&format!("struct {name} {{")).unwrap_or_else(|| panic!("no struct {name}"));
        let body = &src[start..];
        let body = &body[body.find('{').unwrap() + 1..body.find("};").unwrap()];
        body.lines().map(|l| l.split("//").next().unwrap().trim()).filter(|l| !l.is_empty()).map(|l| l.replace(' ', "")).collect()
    }

    /// Every shader that binds the agent model buffer reads it with
    /// agents_types.wgsl's `AgModel` layout (eo-agents `GpuModel`): a mirror
    /// that misses a field reads every model past the first at the wrong stride.
    #[test]
    fn every_model_mirror_is_the_agent_model() {
        let ag = wgsl_fields(crate::wgsl!("agents_types.wgsl"), "AgModel");
        assert_eq!(ag.len(), 10, "AgModel fields: {ag:?}");
        assert_eq!(wgsl_fields(crate::wgsl!("light_shadow.wgsl"), "LsAgModel"), ag, "light_shadow.wgsl LsAgModel");
        assert_eq!(wgsl_fields(crate::wgsl!("sky_lights.wgsl"), "LtModel"), ag, "sky_lights.wgsl LtModel");
        assert_eq!(std::mem::size_of::<eo_agents::GpuModel>(), 144);
    }

    /// The cull (with and without the pyramid) and the sun shadow pass
    /// validate on the CPU, so the class tiers need no GPU to check; and the
    /// shaders' class numbers and the creature tiers' uniform are eo-agents'
    /// and `AgParams`'.
    #[test]
    fn the_cull_and_shadow_shaders_validate_with_three_classes() {
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };
        let types = crate::wgsl!("agents_types.wgsl");
        for npc_hero in [false, true] {
            let f = crate::look::ShaderFeatures { npc_hero, ..crate::look::ShaderFeatures::NONE };
            crate::look::with_shader_features(f, || {
                let cull = crate::look::sf_select(crate::wgsl!("agents_cull.wgsl"));
                validate(&format!("cull (npc_hero={npc_hero})"), &format!("{types}\n{cull}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n"));
                validate(
                    &format!("cull (hzb, npc_hero={npc_hero})"),
                    &format!(
                        "{types}\n{cull}\nstruct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return hzb_occluded(mn, mx, ag.view_proj, hzb_info.screen.xy); }}\n",
                        crate::occlusion::OCCLUSION_WGSL
                    ),
                );
            });
        }
        validate("shadow", &format!("{types}\n{}\n{}", crate::wgsl!("agents_common.wgsl"), crate::wgsl!("agents_shadow.wgsl")));
        for (name, class) in [("AG_VEHICLE", eo_agents::CLASS_VEHICLE), ("AG_PERSON", eo_agents::CLASS_PERSON), ("AG_CREATURE", eo_agents::CLASS_CREATURE)] {
            assert!(types.contains(&format!("const {name}: u32 = {class}u;")), "{name}");
        }
        assert!(types.contains(&format!("const AG_CREATURE_STRETCH: u32 = {}u;", eo_agents::CREATURE_STRETCH)), "AG_CREATURE_STRETCH");
        // planes, twelve vec4 rows, the view-projection, the creature tiers' two rows.
        assert_eq!(std::mem::size_of::<super::AgParams>(), 6 * 16 + 12 * 16 + 64 + 2 * 16 + 5 * 16, "AgParams = agents_types.wgsl's");
    }

    /// (`--bus-sign`) The sign's text packs one glyph a byte at the places the
    /// shader reads (route 0..3, lines from 4, 22 each), upper case, the feed's
    /// backtick as the apostrophe; the shader's glyph table and sizes are agents.rs'.
    #[test]
    fn the_bus_signs_text_packs_where_the_shader_reads_it() {
        let w = super::pack_bus_sign("49", "Van Ness-Mission", ["City College", "Fisherman`s Wharf 1234567890"]);
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let text = |at: usize, n: usize| b[at..at + n].iter().map(|&g| super::BUS_SIGN_CHARS.as_bytes()[g as usize] as char).collect::<String>();
        assert_eq!(text(0, 3), "49 ");
        assert_eq!(text(4, 22), "VAN NESS-MISSION      ");
        assert_eq!(text(26, 22), "CITY COLLEGE          ");
        assert_eq!(text(48, 22), "FISHERMAN'S WHARF 1234", "cut at the line's length");
        assert_eq!(w[19], 0, "word 19 is the model's, set by AgentsGpu::new");
        assert_eq!(super::sign_glyph('?'), 0, "a character the font lacks is a space");
        let src = crate::wgsl!("agents_draw.wgsl");
        let n = super::BUS_SIGN_CHARS.chars().count();
        assert!(src.contains(&format!("const AG_SIGN_GLYPHS: array<vec2<u32>, {n}>")), "one glyph per character");
        assert!(src.contains(&format!("const AG_SIGN_ROUTE_N: u32 = {}u;", super::BUS_SIGN_ROUTE_N)));
        assert!(src.contains(&format!("const AG_SIGN_LINE_N: u32 = {}u;", super::BUS_SIGN_LINE_N)));
        assert!(src.contains(&format!("g >= {n}u")), "the glyph bound is the table's");
    }

    /// A body casts from a coarser level than it is drawn at, but round the player in the fine first
    /// cascade, where the coarse one's flat faces shaded a sleeve and hands in blocks.
    #[test]
    fn near_the_player_a_body_casts_from_the_level_it_is_drawn_at() {
        use crate::wgsl_cpu::{Shader, V};
        let cull = crate::look::sf_select(crate::wgsl!("agents_cull.wgsl"));
        let src = format!("{}\n{cull}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", crate::wgsl!("agents_types.wgsl"));
        let floors = |z: u32| {
            let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
            let V::L(mut ag) = s.zeros("AgParams") else { unreachable!() };
            ag[s.member("AgParams", "misc")] = V::L([0, 0, z, 1].map(V::U).to_vec());
            s.store(&s.global("ag"), V::L(ag));
            let of = |class: u32, c: u32, mine: bool| s.call("ag_caster_floor", vec![V::U(class), V::U(c), V::B(mine), V::B(false)]).unwrap().u();
            let (person, car) = (eo_agents::CLASS_PERSON, eo_agents::CLASS_VEHICLE);
            [person, car].map(|class| [false, true].map(|mine| [0, 1, 2].map(|c| of(class, c, mine))))
        };
        assert_eq!(floors(0), [[[2, 3, 3], [2, 3, 3]], [[1, 2, 3], [1, 2, 3]]], "as before");
        assert_eq!(floors(1 << 16), [[[0, 3, 3], [0, 3, 3]], [[1, 2, 3], [0, 2, 3]]], "people near, and one's own car");
        assert_eq!(floors(1 << 6), [[[2, 3, 3], [2, 3, 3]], [[1, 2, 3], [0, 2, 3]]], "a hero in the picture");
        assert!(src.contains(&format!("const AG_NEAR_CASTERS: u32 = {}u;", 1 << 16)));
    }

    /// agents_draw.wgsl's bore constants are eo-agents' (`AGENT_IN_BORE`, the depth's shift and steps).
    #[test]
    fn the_shaders_bore_flags_are_the_feeds() {
        let src = crate::wgsl!("agents_draw.wgsl");
        assert!(src.contains(&format!("const AG_IN_BORE: u32 = {}u;", eo_agents::AGENT_IN_BORE)), "AG_IN_BORE");
        assert!(src.contains(&format!("const AG_BORE_DEPTH_SHIFT: u32 = {}u;", eo_agents::BORE_DEPTH_SHIFT)), "AG_BORE_DEPTH_SHIFT");
        assert!(src.contains(&format!("const AG_BORE_DEPTH_QUANT: f32 = {:.1};", eo_agents::BORE_DEPTH_QUANT)), "AG_BORE_DEPTH_QUANT");
        assert_eq!(eo_agents::AGENT_IN_BORE & (eo_agents::AGENT_PLAYER | eo_agents::AGENT_BLINK_ON | 0xffff), 0, "a bit of its own");
    }

    /// (`--car-materials`) agents_draw.wgsl's material roles are eo-agents' (`vehicles::M_ROLE_SHIFT`, `ROLE_*`).
    #[test]
    fn the_shaders_car_roles_are_the_cooks() {
        use eo_agents::vehicles as v;
        let src = crate::wgsl!("agents_draw.wgsl");
        assert!(src.contains(&format!("const AG_ROLE_SHIFT: u32 = {}u;", v::M_ROLE_SHIFT)), "AG_ROLE_SHIFT");
        for (name, role) in [
            ("GLASS", v::ROLE_GLASS),
            ("GLASS_TINT", v::ROLE_GLASS_TINT),
            ("TYRE", v::ROLE_TYRE),
            ("PLATE", v::ROLE_PLATE),
            ("CHROME", v::ROLE_CHROME),
            ("LENS", v::ROLE_LENS),
            ("INTERIOR", v::ROLE_INTERIOR),
            ("WHEEL", v::ROLE_WHEEL),
            ("TRIM", v::ROLE_TRIM),
            ("REFLECTOR", v::ROLE_REFLECTOR),
            ("EMERGENCY", v::ROLE_EMERGENCY),
            ("BRAKE", v::ROLE_BRAKE),
            ("LIVERY", v::ROLE_LIVERY),
            ("BADGE", v::ROLE_BADGE),
        ] {
            assert!(src.contains(&format!("const AG_ROLE_{name}: u32 = {role}u;")), "AG_ROLE_{name}");
        }
        // the role field sits above every agent and draw.wgsl flag the shaders read.
        assert_eq!(v::M_ROLE_MASK & (eo_agents::M_RIM | (eo_agents::M_RIM - 1)), 0, "a field of its own");
    }

    /// Texture filtering, compression and wetness must never reclassify a surface.
    #[test]
    fn the_people_classes_follow_explicit_roles_across_all_roughness_codes() {
        check_person_classes(crate::wgsl!("agents_draw.wgsl"));
    }

    fn check_person_classes(src: &str) {
        use eo_agents::{
            M_PERSON_ROLE_MASK, M_PERSON_ROLE_SHIFT, M_ROLE_BODY_SKIN, M_ROLE_BROW_LASH,
            M_ROLE_CLOTH, M_ROLE_FACE_SKIN, M_ROLE_HAIR, M_ROLE_LIPS,
        };
        assert!(src.contains(&format!("return (flags >> {M_PERSON_ROLE_SHIFT}u) & 15u;")));
        assert!(src.contains("person_class = PP_CLASS_BY_ROLE[person_vrole];"));
        assert!(!src.contains("pp_class(g.s.rough"));
        let table = src.split_once("const PP_CLASS_BY_ROLE = array<u32, 16>(").unwrap().1
            .split_once(");").unwrap().0.split(',').map(str::trim)
            .filter(|s| !s.is_empty()).collect::<Vec<_>>();
        assert_eq!(table.len(), 16);
        for role in 0u32..16 {
            let want = match role {
                M_ROLE_FACE_SKIN | M_ROLE_BODY_SKIN | M_ROLE_LIPS => "PP_SKIN",
                M_ROLE_HAIR | M_ROLE_BROW_LASH => "PP_HAIR",
                M_ROLE_CLOTH => "PP_CLOTH",
                _ => "PP_NONE",
            };
            let flags = (role << M_PERSON_ROLE_SHIFT) | !M_PERSON_ROLE_MASK;
            assert_eq!(table[((flags >> M_PERSON_ROLE_SHIFT) & 15) as usize], want, "role {role}");
        }
    }

    /// (`--people-shading`, `--people-bounce`, `--people-contact`,
    /// `--people-capsules`, `--people-lamps`) the agents' colour shader validates with each of
    /// the people's switches compiled in and out, the constants say which,
    /// and the ground pass's shader is there only with one of its switches
    /// (the capsules' in the contact's place).
    #[test]
    fn the_people_shading_compiles_in_and_out() {
        let _switches = PEOPLE_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        let prev_contact = super::people_contact();
        for mask in 0..32u32 {
            let (shading, bounce, contact, capsules, lamps) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0, mask & 16 != 0);
            super::set_people_shading(shading);
            super::set_people_bounce(bounce);
            super::set_people_contact(contact);
            super::set_people_capsules(capsules);
            super::set_people_lamps(lamps);
            let konst = super::people_shading_wgsl();
            assert_eq!(konst, format!("const SF_PEOPLE_SHADING: bool = {shading};\nconst SF_PEOPLE_BOUNCE: bool = {bounce};\nconst SF_PEOPLE_LAMPS: bool = {lamps};"));
            assert_eq!(super::people_contact_wgsl().contains("fn agent_contact_vs"), contact || capsules);
            assert_eq!(super::people_contact_wgsl().contains("fn pk_sky"), capsules);
            assert_eq!(super::people_ground_pass(), contact || capsules);
            let src = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false),
                konst,
                super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::wgsl!("sky_velocity.wgsl"),
                super::people_contact_wgsl()
            );
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("people {mask}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("people {mask}: {e:?}"));
        }
        super::set_people_shading(false);
        super::set_people_bounce(false);
        super::set_people_contact(prev_contact);
        super::set_people_capsules(false);
        super::set_people_lamps(false);
    }

    /// (`--people-depth-contact`) the depth contact's shader is there only with its switch and
    /// the capsules, and the agents' module with the cars' contact (its depth) and the capsules
    /// validates with it, at the play look's features; off, the capsules' module is as before.
    #[test]
    fn the_people_depth_contact_compiles_in_and_out() {
        let _switches = PEOPLE_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        let (prev_contact, prev_capsules) = (super::people_contact(), super::people_capsules());
        for (capsules, depth) in [(false, false), (false, true), (true, false), (true, true)] {
            super::set_people_contact(true);
            super::set_people_capsules(capsules);
            super::set_people_depth_contact(depth);
            assert_eq!(super::people_depth_contact(), capsules && depth);
            let wgsl = super::people_depth_contact_wgsl();
            assert_eq!(wgsl.contains("fn people_depth_contact_fs"), capsules && depth);
            for features in [crate::look::ShaderFeatures::NONE, crate::look::ShaderFeatures::ALL] {
                crate::look::with_shader_features(features, || {
                    let src = format!(
                        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                        super::agents_city_source(),
                        super::people_shading_wgsl(),
                        super::car_wgsl(),
                        crate::wgsl!("agents_types.wgsl"),
                        crate::wgsl!("agents_common.wgsl"),
                        crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                        crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                        crate::look::sf_select(crate::wgsl!("agents_contact.wgsl")),
                        super::people_contact_wgsl(),
                        super::people_depth_contact_wgsl(),
                    );
                    let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("depth contact {capsules}/{depth}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("depth contact {capsules}/{depth}: {e:?}"));
                });
            }
        }
        super::set_people_depth_contact(false);
        super::set_people_contact(prev_contact);
        super::set_people_capsules(prev_capsules);
    }

    #[test]
    fn continuous_surface_agent_and_prop_modules_validate() {
        use crate::look::{with_shader_features, ShaderFeatures};
        use wgpu::naga;
        for continuous_surfaces in [false, true] {
            let features = ShaderFeatures { continuous_surfaces, ..ShaderFeatures::NONE };
            with_shader_features(features, || {
                let validate = |src: String, call: &str| {
                    assert_eq!(src.contains(call), continuous_surfaces, "{call}");
                    let module = naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                };
                validate(crate::props::prop_draw_source(), "let nm = uv_relief(");
                for people in [false, true] {
                    let src = [
                        super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(),
                        crate::wgsl!("agents_types.wgsl").into(), crate::wgsl!("agents_common.wgsl").into(),
                        super::draw_source(people), crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                        super::people_contact_wgsl(),
                    ].join("\n");
                    assert_eq!(src.contains("fn ag_fitted_surface("), people);
                    validate(src, "let nm0 = uv_relief(");
                }
            });
        }
    }

    /// (`--car-hud`) The centre screen's code goes into the cars' draw source and validates.
    #[test]
    fn the_cars_source_validates_with_the_centre_screen() {
        // with the lamp master (the play look's cars) the displays' light goes in too
        for lamps in [false, true] {
            crate::car_lamp_master::with_car_lamp_master(lamps, || {
                let drawn = super::with_car_screen(true, super::draw_source(false));
                assert!(drawn.contains("return ag_nav_screen(uv, f, light);"));
                assert_eq!(drawn.contains("fn ag_lm_units("), lamps, "the lamps' units with the lamp master alone");
                for (from, to) in super::car_screen_calls() {
                    assert_eq!(drawn.contains(to), lamps, "{from}");
                }
                let src = [
                    super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl").into(), crate::wgsl!("agents_common.wgsl").into(),
                    drawn, crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")), super::people_contact_wgsl(),
                ].join("\n");
                let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            });
        }
    }

    #[test]
    fn resident_clothes_compile_on_the_crowd_path() {
        let features = crate::people_hero::HeroPeopleFeatures::ALL;
        let resident = crate::people_hero::with_hero_features(features, || super::draw_source(true));
        assert!(resident.contains("s.albedo = resident_fabric("));
        assert!(!super::draw_source(false).contains("dress_cloth"));
        let src = [
            super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(),
            crate::wgsl!("agents_types.wgsl").into(), crate::wgsl!("agents_common.wgsl").into(),
            resident, crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")), super::people_contact_wgsl(),
        ].join("\n");
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap();
    }

    #[test]
    fn marker_lamps_and_commercial_finish_have_distinct_shader_flags() {
        use eo_agents::automotive::{M_COMMERCIAL, M_MARKER};
        let source = crate::wgsl!("agents_draw.wgsl");
        for (name, flag) in [("MARKER", M_MARKER), ("COMMERCIAL", M_COMMERCIAL)] {
            assert!(source.contains(&format!("const AG_M_{name}: u32 = {flag}u;")));
        }
        assert_eq!(super::car_split::LAMP_FLAGS & M_COMMERCIAL, 0);
        assert_ne!(super::car_split::LAMP_FLAGS & M_MARKER, 0);
    }

    /// (`--skin-real`) every one of its places is found, and the module validates with it.
    #[test]
    fn the_real_skin_compiles_in() {
        use wgpu::naga;
        for seated in [false, true] {
            super::with_seated_light(seated, || {
                let off = super::draw_source(true);
                let on = super::specialize_skin_real(off.clone());
                for (enabled, shader) in [(false, off), (true, on)] {
                    check_person_classes(&shader);
                    // Connect the role to the call, independent of line breaks.
                    let code: String = shader.lines().map(|line| line.split("//").next().unwrap())
                        .flat_map(str::split_whitespace).collect();
                    for call in [
                        "if(role>=1u&&role<=3u){s=skin_real(s,in.local,footprint,orm.g);}",
                        "elseif(role==6u){s=skin_real_hair(s,in.local,footprint);}",
                        "PP_SKIN_MFP_MM/35.0",
                    ] {
                        assert_eq!(code.contains(call), enabled, "{call}");
                    }
                    assert_eq!(code.matches("s=skin_real(").count(), usize::from(enabled));
                    assert_eq!(code.matches("s=skin_real_hair(").count(), usize::from(enabled));
                    for call in ["&&!hand&&away<2.5", "(person_class==PP_NONE||person_class==PP_SKIN)&&"] {
                        assert_eq!(code.contains(call), enabled && seated, "{call}");
                    }
                    let src = [
                        super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(),
                        crate::wgsl!("agents_types.wgsl").into(), crate::wgsl!("agents_common.wgsl").into(),
                        shader, crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")), super::people_contact_wgsl(),
                    ].join("\n");
                    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module).unwrap();
                }
            });
        }
    }

    #[test]
    fn the_npc_fade_compiles_in_and_out() {
        for on in [false, true] {
            let mut draw_src = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false),
                super::people_shading_wgsl(),
                super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::wgsl!("sky_velocity.wgsl"),
            );
            let mut shadow_src = format!(
                "{}\n{}\n{}",
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::wgsl!("agents_shadow.wgsl"),
            );
            if on {
                draw_src = draw_src.replacen("const SF_NPC_FADE: bool = false;", "const SF_NPC_FADE: bool = true;", 1);
                shadow_src = shadow_src.replacen("const SF_NPC_FADE: bool = false;", "const SF_NPC_FADE: bool = true;", 1);
            }
            for (label, src) in [("draw", &draw_src), ("shadow", &shadow_src)] {
                let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("npc_fade={on} {label}: {}", e.emit_to_string(src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("npc_fade={on} {label}: {e:?}"));
            }
        }
    }

    #[test]
    fn pack_crowd_person_realism_is_disjoint_and_roundtrips() {
        let mut a = eo_agents::GpuAgent {
            flags: 0x30u32 // walker low state bits (FLAG_CROSSING | FLAG_KERB_WAIT)
                | eo_agents::AGENT_HERO_CLAIMED
                | eo_agents::AGENT_PLAYER
                | eo_agents::bore_flags(24.0),
            ..Default::default()
        };
        let preserved = a.flags & !super::AGENT_PERSON_REALISM_MASK;
        super::pack_crowd_person_realism(&mut a, 0.7, 1.0, true, Some(0.67));
        assert_eq!(a.flags & !super::AGENT_PERSON_REALISM_MASK, preserved);
        assert_ne!(a.flags & super::AGENT_PERSON_SHELTERED, 0);
        assert_eq!((a.flags >> super::AGENT_PERSON_FLUSH_SHIFT) & 3, 2);
        assert_eq!((a.flags >> super::AGENT_PERSON_SWEAT_SHIFT) & 3, 3);
        assert_eq!((a.flags >> super::AGENT_PERSON_WET_SHIFT) & 3, 2);

        super::pack_crowd_person_realism(&mut a, 0.0, 0.0, false, None);
        assert_eq!(a.flags & super::AGENT_PERSON_REALISM_MASK, 0);
        assert_eq!(a.flags, preserved);
    }

    #[test]
    fn pack_crowd_person_realism_ext_roundtrips_pallor_mouth_ao_and_protects_bore_depth() {
        assert_eq!(std::mem::size_of::<eo_agents::GpuAgent>(), 64);

        // Outdoor pedestrian (AGENT_IN_BORE clear): fear pallor (<0) and mouth_open_ao pack cleanly in bits 20..=23.
        let base_outdoor = 0x30u32 | eo_agents::AGENT_PLAYER;
        let mut outdoor = eo_agents::GpuAgent { flags: base_outdoor, ..Default::default() };
        super::pack_crowd_person_realism_ext(&mut outdoor, -0.85, 0.34, false, Some(0.95), 0.70);
        assert_eq!(outdoor.flags & !(super::AGENT_PERSON_REALISM_MASK | super::AGENT_PERSON_EXT_MASK), base_outdoor);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_FLUSH_SHIFT) & 3, 0);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_PALLOR_SHIFT) & 3, 3);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_MOUTH_AO_SHIFT) & 3, 2);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_SWEAT_SHIFT) & 3, 1);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_WET_SHIFT) & 3, 3);

        // Switching to anger flush (+1.0) clears pallor bits cleanly while keeping mouth_open_ao updated.
        super::pack_crowd_person_realism_ext(&mut outdoor, 1.0, 0.67, true, None, 1.0);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_FLUSH_SHIFT) & 3, 3);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_PALLOR_SHIFT) & 3, 0);
        assert_eq!((outdoor.flags >> super::AGENT_PERSON_MOUTH_AO_SHIFT) & 3, 3);
        assert_ne!(outdoor.flags & super::AGENT_PERSON_SHELTERED, 0);

        // Clearing back to neutral restores exact base flags.
        super::pack_crowd_person_realism_ext(&mut outdoor, 0.0, 0.0, false, None, 0.0);
        assert_eq!(outdoor.flags, base_outdoor);

        // In-bore pedestrian: bore depth bits 20..=31 MUST remain untouched even when pallor/mouth_ao are non-zero.
        let bore = eo_agents::bore_flags(48.0);
        let mut in_bore = eo_agents::GpuAgent { flags: 0x10u32 | bore, ..Default::default() };
        super::pack_crowd_person_realism_ext(&mut in_bore, -1.0, 0.5, false, None, 1.0);
        assert_eq!(eo_agents::bore_depth_of_flags(in_bore.flags), Some(48.0));
        assert_eq!((in_bore.flags >> super::AGENT_PERSON_FLUSH_SHIFT) & 3, 0);
    }

    #[test]
    fn npc_realism_defaults_false_and_respects_setter_and_lab_toggle() {
        use std::collections::HashMap;
        super::with_npc_realism_test_lock(|| {
            struct Restore(bool);
            impl Drop for Restore {
                fn drop(&mut self) {
                    crate::lab::set_toggles(None);
                    super::set_npc_realism(self.0);
                }
            }
            let prev = super::NPC_REALISM.load(std::sync::atomic::Ordering::Relaxed);
            let _restore = Restore(prev);

            // Default is false (exact off-parity) across both crowd and hero switches.
            assert!(!prev, "NPC_REALISM static must default to false");
            assert!(!super::npc_realism(), "npc_realism() must default to false");
            assert!(!crate::people_hero::npc_realism(), "people_hero::npc_realism() must default to false");

            // Process setter round-trips cleanly when lab toggles are inactive.
            super::set_npc_realism(true);
            assert!(super::npc_realism());
            assert!(crate::people_hero::npc_realism());
            super::set_npc_realism(false);
            assert!(!super::npc_realism());
            assert!(!crate::people_hero::npc_realism());

            // Lab toggle `npc_realism=true` (and truthy aliases) overrides process `false`
            // for both crowd shader specialization and hero WGSL constants.
            let raw = crate::look::sf_select(crate::wgsl!("agents_draw.wgsl"));
            assert_eq!(super::specialize_npc_realism(raw.clone()), raw);
            for truthy in ["true", "1", "on", "yes"] {
                crate::lab::set_toggles(Some(HashMap::from([("npc_realism".to_string(), truthy.to_string())])));
                let _ = crate::lab::take_asked();
                assert!(super::npc_realism(), "lab toggle npc_realism={truthy} must enable npc_realism()");
                assert!(crate::people_hero::npc_realism(), "people_hero must mirror lab toggle npc_realism={truthy}");
                assert!(crate::lab::take_asked().contains("npc_realism"), "lab must record npc_realism as asked");
                let spec = super::specialize_npc_realism(raw.clone());
                assert!(spec.contains("const SF_NPC_REALISM: bool = true;"));
                assert!(crate::people_hero::HeroPeopleFeatures::ALL.wgsl_consts().contains("const HF_NPC_REALISM: bool = true;"));
            }

            // Lab toggle `npc_realism=false` / `0` overrides process `true` back to off-parity.
            super::set_npc_realism(true);
            for falsy in ["false", "0"] {
                crate::lab::set_toggles(Some(HashMap::from([("npc_realism".to_string(), falsy.to_string())])));
                assert!(!super::npc_realism(), "lab toggle npc_realism={falsy} must override process true");
                assert!(!crate::people_hero::npc_realism());
                assert_eq!(super::specialize_npc_realism(raw.clone()), raw);
                assert!(crate::people_hero::HeroPeopleFeatures::ALL.wgsl_consts().contains("const HF_NPC_REALISM: bool = false;"));
            }

            // When lab is active without an `npc_realism` entry, falls back to process setting.
            crate::lab::set_toggles(Some(HashMap::new()));
            assert!(super::npc_realism(), "unset lab key must fall back to process true");
            super::set_npc_realism(false);
            assert!(!super::npc_realism(), "unset lab key must fall back to process false");

            // Clean restoration leaves lab inactive and switch back at default false.
            crate::lab::set_toggles(None);
            let _ = crate::lab::take_asked();
            assert!(!super::npc_realism(), "restored npc_realism() must be false");
            assert!(!crate::people_hero::npc_realism());
        });
    }

    #[test]
    fn the_npc_realism_compiles_in_and_out_with_exact_off_parity() {
        let _switches = PEOPLE_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        super::with_npc_realism_test_lock(|| {
            assert!(!super::npc_realism(), "npc_realism must default to false");

            let base_raw = crate::look::sf_select(crate::wgsl!("agents_draw.wgsl"));
            // Exact off-parity: when npc_realism is false, specialize_npc_realism is a strict identity
            // and leaves SF_NPC_REALISM = false with zero extra varyings.
            assert_eq!(super::specialize_npc_realism(base_raw.clone()), base_raw);
            assert!(base_raw.contains("const SF_NPC_REALISM: bool = false;"));
            assert!(!base_raw.contains("@location(10)"));
            assert!(!base_raw.contains("@location(11)"));

            for on in [false, true] {
                super::with_npc_realism(on, || {
                    for features in [crate::look::ShaderFeatures::NONE, crate::look::ShaderFeatures::ALL] {
                        crate::look::with_shader_features(features, || {
                            for people in [false, true] {
                                let draw_base = format!(
                                    "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                                    super::agents_city_source(),
                                    super::people_shading_wgsl(),
                                    super::car_wgsl(),
                                    crate::wgsl!("agents_types.wgsl"),
                                    crate::wgsl!("agents_common.wgsl"),
                                    super::draw_source(people),
                                    crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                                );
                                let draw_src = super::specialize_npc_realism(draw_base);
                                assert_eq!(draw_src.contains("const SF_NPC_REALISM: bool = true;"), on);
                                assert_eq!(draw_src.contains("@location(11) @interpolate(flat) person_role: u32,"), on);

                                let people_src = draw_src.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 2u;", 1);
                                let damaged = crate::agents_dents::splice(&draw_src).expect("mixed agent shader supports car damage");
                                for (label, src) in [("mixed", &draw_src), ("people", &people_src), ("mixed with damage", &damaged)] {
                                    let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                                        panic!("npc_realism={on} people={people} {label}: {}", e.emit_to_string(src))
                                    });
                                    let info = wgpu::naga::valid::Validator::new(
                                        wgpu::naga::valid::ValidationFlags::all(),
                                        wgpu::naga::valid::Capabilities::all(),
                                    )
                                    .validate(&module)
                                    .unwrap_or_else(|e| panic!("npc_realism={on} people={people} {label}: {e:?}"));
                                    #[cfg(target_os = "macos")]
                                    {
                                        let msl_opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                                        let pipe_opts = wgpu::naga::back::msl::PipelineOptions::default();
                                        wgpu::naga::back::msl::write_string(&module, &info, &msl_opts, &pipe_opts)
                                            .unwrap_or_else(|e| panic!("MSL npc_realism={on} people={people} {label}: {e:?}"));
                                    }
                                    let _ = info;
                                }
                            }
                        });
                    }
                });
            }
            assert!(!super::npc_realism(), "with_npc_realism must restore false");
        });
    }

    /// (`--car-panels`, `--car-lamps`) the agents' colour shader validates with the panels compiled in
    /// and out, the constant says which, and a running lamp by day is a bright strip in sunlight
    /// (several times the white of a sunlit card, under a headlamp's core).
    #[test]
    fn the_car_panels_compile_in_and_out() {
        for on in [false, true] {
            super::CAR_PANELS_SCOPED.set(Some(on));
            let konst = super::car_wgsl();
            let want = on && crate::look::shader_features().car_materials;
            assert!(konst.contains(&format!("const SF_CAR_PANELS: bool = {want};")), "{konst}");
            let src = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false),
                super::people_shading_wgsl(),
                konst,
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::wgsl!("sky_velocity.wgsl"),
            );
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("panels {on}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("panels {on}: {e:?}"));
        }
        super::CAR_PANELS_SCOPED.set(None);
        // a white card in the noon sun (90 klx) is ~2.9e4 cd/m^2; a running lamp's strip four times that
        let drl = crate::car_records::drl_cd_m2();
        let card = 90_000.0 / std::f64::consts::PI;
        assert!(drl > 3.0 * card && drl < 1e6, "{drl:.0} cd/m^2");
    }

    /// agents_draw.wgsl with its `// sf:CAR_GLASS` blocks taken out as text: what the
    /// shader was before `--car-glass-master` (cm5/tools/off_text.py checks it against the
    /// commit the step started from). `on`: the switch's blocks kept (and its `-` blocks
    /// dropped), whatever the switch says, by their markers' negation.
    fn car_glass_text(on: bool) -> String {
        let raw = crate::wgsl!("agents_draw.wgsl");
        if on {
            return raw.replace("// sf:CAR_GLASS+", "// sf:!CAR_GLASS+").replace("// sf:CAR_GLASS-", "// sf:!CAR_GLASS-");
        }
        let mut out = String::new();
        let mut drop = false;
        let mut after_drop = false;
        for line in raw.split_inclusive('\n') {
            let t = line.trim();
            if t.starts_with("// sf:") {
                let was = std::mem::replace(&mut after_drop, false);
                drop = false;
                if t == "// sf:CAR_GLASS+" {
                    drop = true;
                    after_drop = true;
                    continue;
                }
                if t == "// sf:CAR_GLASS-" || (was && t == "// sf:end") {
                    continue;
                }
            }
            if !drop {
                out.push_str(line);
            }
        }
        out
    }

    /// (`--car-glass-master`) Off, the shader is its text without the switch's blocks (the
    /// sf-selected texts agree byte for byte, in the play look's features and the cars-only
    /// module's); on, it validates (the cars' module and the mixed one, and the traced maps'
    /// variant) and every constant it reads is the glass records'.
    #[test]
    fn the_car_glass_compiles_in_and_out() {
        let f = crate::look::ShaderFeatures { car_materials: true, car_reflections: true, car_finish: true, car_lamps: true, car_wet: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            assert!(!super::car_glass_master(), "off by default");
            let shipped = crate::look::sf_select(crate::wgsl!("agents_draw.wgsl"));
            assert_eq!(shipped, crate::look::sf_select(&car_glass_text(false)), "off: the shader as it was");
            assert!(!shipped.contains("ag_cg_") && !shipped.contains("@binding(21)"), "off: none of it compiled in");
            for pipe in ["0u", "1u"] {
                let draw = crate::car_records::apply(crate::look::sf_select(&car_glass_text(true)));
                let src = format!(
                    "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    super::agents_city_source(),
                    super::people_shading_wgsl(),
                    super::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    draw,
                    crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                )
                .replacen("const AG_PIPE: u32 = 0u;", &format!("const AG_PIPE: u32 = {pipe};"), 1);
                assert!(src.contains("ag_cg_pane(g, &k, in, a, md, hs, d)") && src.contains("@group(2) @binding(21) var ag_cg_frames"));
                let validate = |what: &str, src: &str| {
                    let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("car glass ({what}): {}", e.emit_to_string(src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("car glass ({what}): {e:?}"));
                };
                validate(&format!("AG_PIPE {pipe}"), &src);
                if pipe == "1u" {
                    let maps = super::car_rt_maps_source(&src).expect("the maps' splice points with the glass in");
                    validate("car-rt maps", &maps);
                }
            }
        });
        let glass = eo_agents::automotive::glass::records().unwrap();
        let raw = car_glass_text(true);
        for (name, _, _) in glass.shader_constants() {
            assert!(raw.contains(&format!("\nconst {name}:")), "{name}: declared in the switch's block");
        }
    }

    #[test]
    fn agent_ao_matches_the_producer_phase_when_ray_code_is_reduced() {
        use crate::look::{ShaderFeatures, with_shader_features};
        // Compare the compiled functions with the producer view. Existing
        // phase tests cover their numerical alignment at even/odd pixels.
        fn fetch(source: &str) -> &str {
            let start = source.find("fn ao_fetch(").unwrap();
            &source[start..][..source[start..].find("\n}").unwrap()]
        }
        for drs in [false, true] {
            for rt_gi in [false, true] {
                for phase in [false, true] {
                    let f = ShaderFeatures {
                        drs, rt_gi, lf_phase_correct: phase, light_field: true,
                        gi_visibility: true, radiance_cache: true,
                        ..ShaderFeatures::NONE
                    };
                    with_shader_features(f, || {
                        let view = crate::look::sf_select(crate::wgsl!("surfaces_ao_use.wgsl"));
                        for person in [false, true] {
                            let source = super::agents_city_source_for(false, person);
                            assert_eq!(fetch(&source), fetch(&view),
                                "person={person} phase={phase} rt_gi={rt_gi} drs={drs}");
                        }
                    });
                }
            }
        }
    }

    #[test]
    fn car_receiver_direct_lighting_permutations() {
        use crate::look::{ShaderFeatures, with_shader_features};
        // Forward, diffuse DI, compact diffuse buffers, full BRDF DI and
        // realtime PT. Use the same agent exclusions as the car-only build.
        for (restir_di, pt_restir_di, path_trace, rt_gi, garage_lights) in [
            (false, false, false, true, false),
            (true, false, false, true, true),
            (true, false, false, false, false),
            (false, true, false, false, false),
            (false, true, true, true, true),
        ] {
            let f = ShaderFeatures {
                car_materials: true, car_finish: true, physical_materials: true,
                rt_gi, rt_reflect: true, rt_shadows: true, restir_di, garage_lights,
                pt_restir_di, path_trace, pt_specular: path_trace, restir_gi: path_trace,
                sharc: path_trace, supermarket: true, interior_pbr: true,
                ..ShaderFeatures::ALL
            };
            let cars = with_shader_features(ShaderFeatures { supermarket: false, interior_pbr: false, ..f }, || {
                super::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1)
            });
            with_shader_features(f, || {
                let (opaque, _) = super::car_split::specialise(&cars, super::car_split::Kinds::ALL).unwrap();
                let receiver = super::opaque_receiver_source(&opaque, "AgOut", "ag_shade(in)");
                crate::cache_visibility_test::validate(&receiver);
                super::depth_first::check(&receiver);
                if !restir_di {
                    assert!(receiver == crate::rt_composite::receiver_source(&opaque, "AgOut", "ag_shade(in)"));
                }
            });
        }
    }

    #[test]
    fn car_receiver_lamp_order_permutations() {
        use super::car_split::{Kinds, specialise};
        use crate::look::{ShaderFeatures, with_shader_features};
        let fleet = Kinds::of(&eo_agents::AgentMaterial { flags: eo_agents::M_PAINT | eo_agents::M_HEAD, ..Default::default() });
        for garage_lights in [false, true] {
            let f = ShaderFeatures {
                car_materials: true, car_finish: true, car_wet: true, physical_materials: true, garage_lights,
                rt_gi: true, rt_reflect: true, rt_shadows: true, restir_di: true, glass_rt: true,
                pt_restir_di: false, interior_volumes: false, supermarket: false, interior_pbr: false,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                let cars = super::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
                let (opaque, _) = specialise(&cars, fleet).unwrap();
                for module in [&cars, &opaque] {
                    let original = crate::rt_composite::receiver_source(module, "AgOut", "ag_shade(in)")
                        .replacen("// CAR_DI_COVERAGE", crate::look::sf_select(super::CAR_DI_COVERAGE).trim_end(), 1)
                        .replacen("// CAR_DI_LAMP", &super::receiver_lamp_gate(f), 1)
                        + "\nvar<private> ag_trace_diffuse: bool;\n";
                    let receiver = super::opaque_receiver_source(module, "AgOut", "ag_shade(in)");
                    crate::cache_visibility_test::validate(&receiver);
                    assert!(receiver != original, "expected early lamps, garage={garage_lights}");
                    for guard in ["SF_GLASS_RT", "SF_INTERIOR_VOLUMES", "SF_RESTIR_DI"] {
                        let guarded = original.replacen(&format!("const {guard}: bool = false;"), &format!("const {guard}: bool = true;"), 1);
                        assert!(super::car_lamps_first(&guarded, garage_lights).is_none(), "{guard}");
                    }
                    assert!(super::car_lamps_first(&original, !garage_lights).is_none());
                }
            });
        }
    }

    fn receiver_lamp_support_fixture() -> String {
        let common = crate::look::sf_select(crate::wgsl!("look_common.wgsl"));
        format!("{}\n}}", super::between(&common, "fn lk_di_support(", "\n}"))
    }

    #[test]
    fn car_receiver_early_lamps_preserve_debug_and_diffuse_ownership() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let f = ShaderFeatures {
            car_materials: true, car_finish: true, garage_lights: true, physical_materials: true,
            rt_gi: true, rt_reflect: true, rt_shadows: true, restir_di: true,
            ..ShaderFeatures::NONE
        };
        let receiver = with_shader_features(f, || {
            let cars = super::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
            super::opaque_receiver_source(&cars, "AgOut", "ag_shade(in)")
        });
        let (_, light) = receiver.split_once("\nfn look_light(").unwrap();
        let setup = &light[light.find("    var rough_loc = rough;").unwrap()..light.find("    let kind = objects[object].kind").unwrap()];
        let lamp = super::receiver_lamp_gate(f);
        let support = receiver_lamp_support_fixture();
        // Run the scheduled block with one lamp. Its side effect exposes
        // a duplicate evaluation or a missed AO diagnostic bypass.
        let probe = format!(r#"
struct Frame {{ copy_step: vec3f }}
struct Look {{ ao_params: vec3f }}
struct Material {{ flags: u32 }}
struct Light {{ kind: u32, range: f32, intensity: f32, cos_outer: f32, pad: f32 }}
{support}
const F_THIN_GLASS = 1u;
const GL_ENCLOSURE = true;
var<private> ag_trace_diffuse: bool;
var<private> calls: f32;
fn sky_local_lights_ao(world: vec3f, n: vec3f, v: vec3f, pigment: vec3f, f0: vec3f, rough: f32, ao: f32) -> vec3f {{
    calls += 1.;
    let li = Light(u32(world.x), world.y, 1., 0., 0.);
    var diffuse = pigment;
    {lamp}
    return vec3f(diffuse.x, rough, ao);
}}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    let frame = Frame(vec3f(select(0., 1., i == 1u)));
    let look = Look(vec3f(select(select(0., 1., i == 2u), 10., i == 3u)));
    let glass = i == 4u;
    let m = Material(F_THIN_GLASS);
    let gl_e = select(1., 0.5, i == 5u);
    let world = vec3f(select(0., 5., i == 6u), select(4., 0.1, i == 7u), 0.);
    let n = vec3f(0., 1., 0.);
    let v = n;
    let f0 = vec3f(0.04);
    let diffuse = vec3f(0.25);
    let rough = 0.5;
    let ao = 0.75;
    {setup}
    results[2u * i] = vec4f(local_lit, calls);
    results[2u * i + 1u] = vec4f(0.);
}}
"#);
        let Some(rows) = crate::metal_energy_tests::read_grid(probe, 8, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            let expected = match i {
                0 => [0., 0.5, 0.75, 1.], // traced diffuse, raster specular
                2 => [0.; 4], // AO only
                _ => [0.25, 0.5, 0.75, 1.],
            };
            assert_eq!(row[..4], expected, "lamp case {i}");
        }
    }

    #[test]
    fn car_receiver_cabin_diffuse_has_one_owner() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::wgsl_cpu::{Shader, V};
        let source = |restir_di| {
            let f = ShaderFeatures {
                car_materials: true, car_finish: true, physical_materials: true,
                rt_gi: true, rt_reflect: true, rt_shadows: true, restir_di,
                ..ShaderFeatures::NONE
            };
            super::with_car_look(true, false, || with_shader_features(f, || {
                let cars = super::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
                super::opaque_receiver_source(&cars, "AgOut", "ag_shade(in)")
            }))
        };
        // Run the assembled agent lamp gate, including the clustered-only
        // variant. The green channel is black even behind a lit opening.
        let probe = |mut src: String| {
            let (_, after) = src.split_once("var diffuse = pigment;").unwrap();
            let (gate, _) = after.split_once("if (transport_enabled(1u))").unwrap();
            let body = format!(r#"
struct CabinTestLight {{ kind: u32, range: f32, cos_outer: f32, intensity: f32, pad: f32 }}
fn cabin_test_lamp(kind: u32, fraction: f32) -> vec3f {{
    let li = CabinTestLight(kind, 4., 0., 1., 0.);
    ag_dg_lamp = fraction;
    var diffuse = vec3f(1., 0., 0.25);
    {gate}
    return diffuse;
}}
"#);
            src.push_str(&body);
            crate::cache_visibility_test::validate(&src);
            Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap())
        };
        let s = probe(source(true));
        let raster = probe(source(false));
        s.store(&s.global("ag_trace_diffuse"), V::B(true));
        let lamp = |shader: &Shader, kind, fraction| {
            shader.call("cabin_test_lamp", vec![V::U(kind), V::F(fraction)]).unwrap().floats()
        };
        let check = |fraction, total: f32, traced: f32, sheltered: f32| {
            let forward = lamp(&s, 0, fraction);
            let reference = lamp(&raster, 0, fraction);
            assert_eq!(reference, [1., 0., 0.25]);
            assert!((0.0..=1.0).contains(&fraction));
            assert_eq!(lamp(&s, 5, fraction), reference, "synthetic lamp stays clustered");
            for (lit, raw) in forward.into_iter().zip(reference) {
                // A blocked ray contributes nothing. Only the sheltered
                // part survives. A clear ray restores exactly the reference.
                assert!((lit * total - raw * sheltered).abs() < 1e-6, "blocked, {fraction} of {total}");
                assert!((lit * total + raw * traced - raw * total).abs() < 1e-6, "lit, {fraction} of {total}");
            }
        };
        for (within, cg, lid, sheltered) in [
            (0., 1., false, 0.), (0., 1., true, 1.), (1., 0.12, false, 0.12),
            (0.5, 0.6, false, 0.1), (0.5, 0.3, false, 0.), (1., 0., false, 0.),
        ] {
            s.store(&s.global("ag_dg_in"), V::F(within));
            let fraction = s.call("ag_dg_car_lamp", vec![V::F(cg), V::B(lid)]).unwrap().f();
            let exterior = s.call("ag_dg_traced", vec![V::F(cg)]).unwrap().f();
            check(fraction, cg, if lid { 0. } else { exterior }, sheltered);
        }
        for (within, transmission, day, sheltered) in [
            (1., 0.2, 0., 0.2), (1., 0.2, 1., 0.), (0.5, 0.2, 0.5, 0.05),
            (0., 0.2, 0., 0.), (1., 0., 0., 0.),
        ] {
            let fraction = s.call("ag_dg_seat_lamp", vec![V::F(within), V::F(transmission), V::F(day)]).unwrap().f();
            check(fraction, 1. - within + sheltered, 1. - within, sheltered);
        }
        s.store(&s.global("ag_trace_diffuse"), V::B(false));
        assert_eq!(lamp(&s, 0, 0.25), lamp(&raster, 0, 0.25), "uncovered receiver");
    }

    #[test]
    fn car_receiver_panel_lift_preserves_diffuse_replacement() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::wgsl_cpu::{Shader, V};
        for (early, seated, compact, cap) in [
            (true, false, false, false), (false, false, false, false),
            (true, true, false, false), (false, true, false, false),
            (true, false, true, false), (false, false, false, true),
        ] {
            let f = ShaderFeatures {
                car_materials: true, car_finish: true, physical_materials: true,
                rt_gi: !compact, rt_reflect: true, rt_shadows: true, restir_di: true,
                aaa_buildings: if cap { crate::look::AAA_BRDF } else { 0 },
                ..ShaderFeatures::NONE
            };
            let mut src = super::with_seated_light(seated, || super::with_car_look(true, false, || with_shader_features(f, || {
                let targets = crate::rt_composite::receiver_targets();
                let b = targets[2].as_ref().unwrap().format;
                assert_eq!(b, if compact { wgpu::TextureFormat::Rgba8Unorm } else { wgpu::TextureFormat::Rgba16Float });
                let mut cars = super::physical_materials_test_source();
                if early {
                    cars = cars.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
                }
                super::opaque_receiver_source(&cars, "AgOut", "ag_shade(in)")
            })));
            let between = |a: &str, b: &str| src.split_once(a).unwrap().1.split_once(b).unwrap().0;
            let schedule = between("\nfn look_light(", "\n}\n");
            assert_eq!(schedule.find("ag_trace_diffuse = ").unwrap() < schedule.find("let kind = objects[object].kind").unwrap(), early);
            // Exercise the generated route, per-lamp gate and receiver writes together.
            // R is a lamp, G the GI replaced by the composite and B a self-lit screen.
            let test = format!(r#"
struct PanelLight {{ kind: u32, range: f32, cos_outer: f32, intensity: f32, pad: f32 }}
fn panel_test(seat_day: f32, floor_light: f32, shadow: f32) -> vec3f {{
    let car_on = true;
    var car: AgCar;
    car.cg = 0.6;
    // The interpreter reuses private storage across fragment calls.
    ag_dg_sun = 0.0;
    ag_dg_in = 0.5;
    ag_dg_vis = 0.2;
    ag_trace_diffuse = true;
    let under_lid = false;
    let cg_in = ag_dg_kept(car.cg);
    var panel_gain = 1.0;
    {choose}
    let li = PanelLight(0u, 4., 0., 1., 0.);
    var diffuse = vec3f(shadow, 0., 0.);
    {lamp}
    let own = vec3f(0., 0., 0.125);
    let gi = vec3f(0., 0.25, 0.);
    let lit = own + (gi + diffuse) * car.cg;
    rtg_a = vec4f(gi, 0.7);
    rtg_b = vec4f(1., 1., 0., 0.8);
    rtg_c = vec4f(1.);
    rtg_d = vec4f(1.);
    rtg_k = vec4f(1.);
    car.cg = ag_dg_traced(car.cg);
    {receiver}
    return ag_dg_adapt(lit, own, vec3f(floor_light, 0., 0.), seat_day);
}}
"#, choose = between("var panel_gain = 1.0;", "var share = vec2<f32>(0.0);"),
                lamp = between("var diffuse = pigment;", "if (transport_enabled(1u))"),
                receiver = between("car.cg = ag_dg_traced(car.cg);", "c = vec4<f32>(c.rgb + cg_direct * cg_sun,"));
            src.push_str(&test);
            crate::cache_visibility_test::validate(&src);
            let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
            let get = |name| s.load(&s.global(name)).floats();
            for day in [0., 0.5, 1.] {
                let sky = s.named("AG_CG_SEAT_SKY").f();
                let fallback = day > 0. && ((seated && sky > 0.) || compact || cap);
                let lift = 1. + day * (s.named("AG_CG_SEAT_LIFT").f() - 1.);
                let traced = if fallback { 0. } else { 0.5 * lift };
                let near = |got: f32, want: f32| assert!((got - want).abs() < 1e-6,
                    "got {got}, want {want}, early={early} seat={seated} compact={compact} cap={cap} day={day}");
                for (lamp, floor) in [(1., 0.), (0., 0.), (1., if seated { 2. } else { 0. })] {
                    let lit = s.call("panel_test", vec![V::F(day), V::F(floor), V::F(lamp)]).unwrap().floats();
                    let (a, b) = (get("rtg_a"), get("rtg_b"));
                    let minimum = floor * sky * day;
                    near(lit[0] + lamp * b[0], (0.6 * lift * lamp).max(minimum));
                    near(lit[0], ((0.6 * lift - traced) * lamp).max(minimum));
                    near(lit[1] - a[1] + b[1] * 0.25, 0.6 * lift * 0.25);
                    near(lit[2], 0.125);
                    near(a[1], 0.25 * traced);
                    near(b[0], traced);
                    near(b[1], traced);
                    near(a[3], 0.7);
                    near(b[3], 0.8);
                    for channel in ["rtg_c", "rtg_d", "rtg_k"] {
                        near(get(channel)[0], if channel == "rtg_k" { 0.6 } else { 0.5 });
                    }
                }
            }
        }
    }

    #[test]
    fn clustered_reference_keeps_the_car_and_passenger_light_that_reaches_the_eye() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::wgsl_cpu::{Shader, V};
        let f = ShaderFeatures {
            car_materials: true, car_finish: true, physical_materials: true,
            rt_gi: true, rt_reflect: true, rt_shadows: true,
            ..ShaderFeatures::NONE
        };
        let reference = |person| {
            let mut src = super::with_seated_light(true, || super::with_car_look(true, false, || with_shader_features(f, || {
                let raw = if person {
                    let people = super::people_source(f, super::people_shading_wgsl(), false, true, false);
                    super::people_opaque_receiver_source(&people, "AgOut", "ag_shade(in)")
                } else {
                    let cars = super::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
                    super::opaque_receiver_source(&cars, "AgOut", "ag_shade(in)")
                };
                crate::light_samples::clustered::instrument(raw, 3)
            })));
            // Replay one actual operand through the same receiver and colour
            // blocks used in the instrumented draw. The source has no other light.
            let body = if person {
                let at = src.find("c = vec4<f32>(mix(c.rgb, ag_dg_person(").unwrap();
                let seat = src[at..].split_once("if (skyu.spare.r").unwrap().0;
                format!(r#"
    var lit_g: AgSurf;
    let share = ag_dg_seat();
    let roof = vec3f(0.);
    let turn = vec4f(0., 0., 0., 1.);
    let in_cabin = amount;
    {seat}
    return c.rgb;"#)
            } else {
                let glass = src.split_once("let cg_sun = ag_dg_sun;").unwrap().1.split_once("car.cg = ag_dg_traced(car.cg);").unwrap().0;
                format!(r#"
    var car: AgCar;
    car.cg = amount;
    car.fx.y = 1.;
    let car_on = true;
    var g: AgSurf;
    ag_cf_cabin = tint;
    c = ag_cf_light(c, car, vec3f(0.), vec3f(0.), g, 1.);
    let cg_fog = vec3f(0.);
    let cg_direct = vec3f(0.);
    let cg_sun = 0.;
    {glass}
    return ag_dg_adapt(c.rgb, vec3f(0.), vec3f(minimum), day);"#)
            };
            src.push_str(&format!(r#"
fn cabin_reference(amount: f32, tint: vec3f, day: f32, minimum: f32, eligible: bool) -> vec3f {{
    cl_base = vec3f(0.);
    cl_terms = 0u;
    cl_scale = 0.5;
    cl_inside = true;
    cl_submitted = true;
    let power = vec3f(2., 1., 0.5);
    let diffuse = cl_operand(vec3f(1.), power, false, eligible);
    var c = vec4f(diffuse * power * cl_scale, 1.);
    {body}
}}
"#));
            crate::cache_visibility_test::validate(&src);
            let mut s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
            if person {
                for name in ["ag_dg_direct", "ag_dg_bounce", "ag_dg_openings"] {
                    s.stub(name, V::vec(&[0.; 3]));
                }
            } else {
                s.stub("ag_car_fog", V::F(0.));
            }
            s
        };
        let check = |s: &Shader, amount, tint: [f32; 3], day, minimum, eligible, accepted| {
            let lit = s.call("cabin_reference", vec![V::F(amount), V::vec(&tint), V::F(day), V::F(minimum), V::B(eligible)]).unwrap().floats();
            let read = |name| s.load(&s.global(name));
            assert_eq!(read("cl_terms"), V::U(u32::from(eligible)));
            assert_eq!(read("cl_submitted"), V::B(accepted));
            if accepted {
                for (sample, actual) in read("cl_base").floats().into_iter().zip(lit) {
                    let want = if eligible { actual } else { 0. };
                    assert!((sample * read("cl_scale").f() - want).abs() < 1e-6, "amount={amount}, day={day}, tint={tint:?}");
                }
            }
        };
        let car = reference(false);
        check(&car, 1., [1.; 3], 0., 0., true, true);
        check(&car, 0.6, [1., 0., 0.5], 1., 0., true, true);
        check(&car, 0., [1.; 3], 0., 0., true, true);
        check(&car, 0.6, [1.; 3], 1., 0.1, true, false);
        check(&car, 1., [1.; 3], 0., 0., false, true);
        let mut person = reference(true);
        for (amount, day) in [(0., 0.), (0.5, 0.5), (1., 0.), (1., 1.)] {
            person.stub("ag_dg_seat_day", V::F(day));
            check(&person, amount, [1.; 3], day, 0., true, true);
        }
    }

    #[test]
    fn car_receiver_diffuse_has_one_source_even_when_lamp_blocked() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let coverage = with_shader_features(ShaderFeatures { garage_lights: true, ..ShaderFeatures::NONE },
            || crate::look::sf_select(super::CAR_DI_COVERAGE));
        let lamp = super::receiver_lamp_gate(ShaderFeatures::NONE);
        let support = receiver_lamp_support_fixture();
        // Run the actual coverage and per-light gates with unit raster
        // irradiance. Only cases 0 and 1 have a traced lamp, visible or blocked.
        let probe = format!(r#"
struct Frame {{ copy_step: vec3f }}
struct Look {{ ao_params: vec3f }}
struct Light {{ kind: u32, range: f32, intensity: f32, cos_outer: f32, pad: f32 }}
{support}
struct Material {{ flags: u32 }}
const F_THIN_GLASS = 1u;
var<private> ag_trace_diffuse: bool;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    let frame = Frame(vec3f(select(0., 1., i == 2u)));
    let look = Look(vec3f(select(0., 10., i == 3u)));
    let m = Material(F_THIN_GLASS);
    let glass = i == 4u;
    let lk_rt_is_glass = i == 5u;
    let GL_ENCLOSURE = true;
    let gl_e = select(1., 0.5, i == 6u);
    {coverage}
    let pigment = vec3f(0.25, 0.5, 0.75);
    var kinds = array(0u, 1u, 0u, 0u, 0u, 0u, 0u, 5u, 6u, 10u, 3u);
    let li = Light(kinds[i], select(4., 0.1, i == 10u), 1., 0., 0.);
    var diffuse = pigment;
    {lamp}
    let resolved = diffuse + select(vec3f(0.), pigment, i == 0u);
    results[2u * i] = vec4f(resolved, 1.);
    results[2u * i + 1u] = vec4f(0.);
}}
"#);
        let Some(rows) = crate::metal_energy_tests::read_grid(probe, 11, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            let expected = if i == 1 { [0.; 3] } else { [0.25, 0.5, 0.75] };
            assert_eq!(row[..3], expected, "lamp case {i}");
        }
    }

    /// (`--car-rt`) the cars' traced module: every splice point found once, the module
    /// validating in the play look's set (the cars' finish with the bores, the traced glass,
    /// the cinematic look), and none of it in the agents' own module.
    #[test]
    fn the_car_rt_module_splices_in_and_validates() {
        for refine in [false, true] {
            let f = crate::look::ShaderFeatures {
                car_materials: true,
                car_reflections: true,
                car_finish: true,
                structures: true,
                tunnels: true,
                glass_rt: true,
                rt_reflect: true,
                unified_reflect: true,
                window_sunlight: true,
                rt_shadows: true,
                rt_refine: refine,
                aaa_buildings: crate::look::AAA_ALL,
                car_rt: true,
                ..crate::look::ShaderFeatures::ALL
            };
            let cars = || {
                let mut parts = [super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl()].to_vec();
                parts.extend([crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl")].map(|s| s.to_string()));
                parts.extend([crate::wgsl!("agents_draw.wgsl"), crate::wgsl!("sky_velocity.wgsl")].map(crate::look::sf_select));
                parts.join("\n").replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1)
            };
            // (`--car-sharp-reflections`) the lamps in the lacquer of cars with near shadows alone: play's, by its garages
            crate::look::with_shader_features(crate::look::ShaderFeatures { garage_lights: true, ..f }, || {
                let cars = cars();
                assert!(cars.contains("const LK_SHADOW_FAR: bool = false;"), "SKY_CINE_FULL is off");
                let lamps = super::coat_lamps(cars.clone());
                assert_eq!(lamps.matches("(SF_CINEMATIC && LK_SHADOW_CASCADES)").count(), 3, "every line found");
                assert_eq!(lamps.replace("(SF_CINEMATIC && LK_SHADOW_CASCADES)", "SKY_CINE_FULL"), cars, "and nothing else changed");
                crate::cache_visibility_test::validate(&lamps);
                assert!(super::car_rt_maps_source(&lamps).is_some() && super::car_rt_glass_source(&lamps).is_some(), "the traced cars' splices still find their lines");
            });
            crate::look::with_shader_features(f, || {
                let cars = cars();
                assert!(!cars.contains("ag_rt_") && !cars.contains("wgpu_ray_query"), "the agents' own module carries none of it");
                let receivers = crate::rt_composite::receiver_source(&cars, "AgOut", "ag_shade(in)");
                crate::cache_visibility_test::validate(&receivers);
                let src = super::car_rt_source(&cars).expect("every splice point found");
                for call in ["ag_rt_prepare(in, g, car,", "indirect_s = ag_rt_base(", "rad_c = ag_rt_coat(", "rad = ag_rt_base_env("] {
                    assert_eq!(src.matches(call).count(), 1, "{call}");
                }
                let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("car-rt (refine {refine}): {}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("car-rt (refine {refine}): {e:?}"));
                assert!(super::car_rt_source(&cars.replacen(super::CAR_RT_COAT_AT, "", 1)).is_none(), "a missing splice point leaves the cars as they were");
                assert!(!src.contains("ag_rt_map_") && !src.contains("ag_rt_probe"), "--car-rt alone: none of the maps' code");
                // (`--car-rt-maps`) the cars' module with the maps' variant, and the maps' compute module
                let maps_src = super::car_rt_maps_source(&cars).expect("every splice point found (maps)");
                for call in ["ag_rt_prepare(in, g, car,", "indirect_s = ag_rt_base(", "rad_c = ag_rt_coat(", "fn ag_rt_map_hi("] {
                    assert_eq!(maps_src.matches(call).count(), 1, "maps: {call}");
                }
                assert!(!maps_src.contains("ag_rt_base_env("), "maps: the base coat reads its map, not the lobe's sky taps");
                assert!(!maps_src.contains("enable wgpu_ray_query") && !maps_src.contains("rayQuery"), "maps: fragment shader reads pre-traced maps with zero inline ray queries");
                let module = wgpu::naga::front::wgsl::parse_str(&maps_src).unwrap_or_else(|e| panic!("car-rt maps variant (refine {refine}): {}", e.emit_to_string(&maps_src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("car-rt maps variant (refine {refine}): {e:?}"));
                assert!(super::car_rt_maps_source(&cars.replacen(super::CAR_RT_COAT_AT, "", 1)).is_none(), "maps: a missing splice point leaves the cars as they were");
                // (`--car-sharp-reflections`) the glass list's module with the windows' own rays
                let rays = super::car_rt_glass_source(&cars).expect("every splice point found (windows)");
                assert_eq!(rays.matches("ag_rt_pane(in, g, ng, dist)").count(), 1);
                assert!(!rays.contains("// sf:RT_REFINE"));
                crate::cache_visibility_test::validate(&rays);
                let probe = super::car_rt_maps::probe_module_source();
                let module = wgpu::naga::front::wgsl::parse_str(&probe).unwrap_or_else(|e| panic!("car-rt maps compute (refine {refine}): {}", e.emit_to_string(&probe)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("car-rt maps compute (refine {refine}): {e:?}"));
            });
        }
    }

    /// (`--soft-shadows`, `--occluder-light`) the agents' module keeps the penumbra,
    /// looked up at the top of the fragment (`LK_SUN_PRE`), and takes the
    /// occluder light with the street's sky from its own sample (`AMB_OL_STREET`
    /// off), with or without the cars' materials; the stand-in as before without it.
    #[test]
    fn the_agents_look_the_sun_up_first_and_read_the_street_sky_where_they_stand() {
        let none = crate::look::ShaderFeatures::NONE;
        let src = |f: crate::look::ShaderFeatures| crate::look::with_shader_features(f, super::agents_city_source);
        let soft = |s: &str| s.contains("const LK_SHADOW_SOFT: bool = true;");
        let pre = |s: &str| s.contains("const LK_SUN_PRE: bool = true;");
        let ol = |s: &str| s.contains("const SF_OCCLUDER_LIGHT: bool = true;");
        let street = |s: &str| s.contains("const AMB_OL_STREET: bool = true;");
        let first = |s: &str| s.contains("const AMB_OL_PRE: bool = true;");
        let occ = |s: &str| s.contains(&format!("const AMB_OCCLUDER: f32 = {:.6};", crate::ambient::OCCLUDER_OVER_GROUND));
        for cars in [false, true] {
            let s = src(crate::look::ShaderFeatures { soft_shadows: true, occluder_light: true, car_materials: cars, ..none });
            assert!(soft(&s) && pre(&s) && ol(&s) && !street(&s) && first(&s) && occ(&s), "cars' materials {cars}: the penumbra first, the occluder light from the point's own sample, worked out first");
        }
        let s = src(crate::look::ShaderFeatures { soft_shadows: true, car_materials: true, ..none });
        assert!(occ(&s) && !ol(&s), "without the occluder light, the stand-in as before");
        let s = src(crate::look::ShaderFeatures { car_materials: true, ..none });
        assert!(soft(&s) && !pre(&s), "(the constants are declared either way; the lookup in place without the penumbra)");
        // the city's own source looks the sun up in place and reads the street's sky apart.
        let city = crate::look::with_shader_features(crate::look::ShaderFeatures { soft_shadows: true, occluder_light: true, ..none }, || crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false));
        assert!(city.contains("const LK_SUN_PRE: bool = false;") && street(&city) && !first(&city));
        let plane = crate::look::with_shader_features(crate::look::ShaderFeatures { occluder_light: true, ..none }, || crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false));
        let far = crate::look::with_shader_features(crate::look::ShaderFeatures { occluder_light: true, ..none }, crate::look::city_shader_source_far);
        assert!(!ol(&plane) && !ol(&far), "the props and the far layer keep the stand-in (their pipelines do not build with it)");
        // (round 2 integration) the cars' finish with the bores: the tent and the stand-in in the agents' module alone
        let fb = crate::look::ShaderFeatures { soft_shadows: true, occluder_light: true, car_materials: true, car_finish: true, structures: true, tunnels: true, ..none };
        let s = src(fb);
        assert!(!soft(&s) && !pre(&s) && !ol(&s), "finish and bores: the tent, the stand-in");
        let city = crate::look::with_shader_features(fb, || crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false));
        assert!(soft(&city) && ol(&city), "the city keeps the penumbra and the occluder light");
        let s = src(crate::look::ShaderFeatures { tunnels: false, structures: true, ..fb });
        assert!(soft(&s) && pre(&s) && ol(&s), "without the bores the finish keeps the light track's agents' code");
        // (`--aaa-buildings`) building-only AAA blocks are stripped from `agents_city_source`;
        // under `car_finish && tunnels`, `SF_AAA_BRDF` / `SF_AAA_CLOUD_REFL` stay off on agents
        // while the city keeps full `AAA_ALL`.
        let fb_aaa = crate::look::ShaderFeatures { aaa_buildings: crate::look::AAA_ALL, ..fb };
        let s_aaa = src(fb_aaa);
        assert!(s_aaa.contains("const SF_AAA_BUILDINGS: bool = false;") && s_aaa.contains("const SF_AAA_BRDF: bool = false;") && s_aaa.contains("const SF_AAA_CLOUD_REFL: bool = false;"));
        let city_aaa = crate::look::with_shader_features(fb_aaa, crate::look::city_shader_source);
        assert!(city_aaa.contains("const SF_AAA_BUILDINGS: bool = true;") && city_aaa.contains("const SF_AAA_BRDF: bool = true;") && city_aaa.contains("const SF_AAA_SKYLINE_FIELD: bool = true;"));
        // (`--no-night-indigo`) its own bit in AAA_ALL: on in the tier's city; (`--shade-fill`) its
        // own bit, out of AAA_ALL since 2026-11-29: off in the tier's city, on when asked.
        assert!(city_aaa.contains("const SF_AAA_SHADE_FILL: bool = false;") && city_aaa.contains("const SF_AAA_NIGHT_INDIGO: bool = true;"));
        let fill = crate::look::with_shader_features(crate::look::ShaderFeatures { aaa_buildings: crate::look::AAA_ALL | crate::look::AAA_SHADE_FILL, ..fb }, crate::look::city_shader_source);
        assert!(fill.contains("const SF_AAA_SHADE_FILL: bool = true;") && fill.contains("const SF_AAA_BRDF: bool = true;"));
        let s_no_bore = src(crate::look::ShaderFeatures { tunnels: false, ..fb_aaa });
        assert!(s_no_bore.contains("const SF_AAA_BRDF: bool = true;") && s_no_bore.contains("const SF_AAA_CLOUD_REFL: bool = true;") && s_no_bore.contains("const SF_AAA_SKYLINE_FIELD: bool = false;"));
    }

    /// (`--people-capsules`) the shader's joints are eo-agents' capsule joints, in order.
    #[test]
    fn the_capsule_joints_are_the_libraries() {
        let src = crate::wgsl!("people_capsules.wgsl");
        let j = eo_agents::people::CAPSULE_JOINTS;
        let list = j.iter().map(|j| format!("{j}u")).collect::<Vec<_>>().join(", ");
        assert!(src.contains(&format!("const PK_JOINTS: array<u32, {}> = array<u32, {}>({list});", j.len(), j.len())), "PK_JOINTS");
        assert!(src.contains(&format!("const PK_PARTS: u32 = {}u;", j.len())), "PK_PARTS");
        assert!(src.contains(&format!("var<private> pk_a: array<vec4<f32>, {}>;", j.len())), "pk_a");
        // two packed ends a capsule and a radius byte each fit the eight flat words' 32
        assert!(2 * j.len() + j.len().div_ceil(4) <= 32);
    }

    /// (`--people-capsules`) the closed form the shader's `pk_sky` evaluates
    /// (the share of the cosine-weighted sky a capsule hides from a ground
    /// point) against a brute-force integral over the hemisphere: a standing
    /// body, a thigh, a shoe, at distances from beside it to 1.2 m.
    #[test]
    fn the_capsules_sky_share_is_the_hemisphere_integral() {
        use glam::Vec3;
        // the shader's closed form, transcribed
        let prim = |t: f32, c: f32| t / (c * (t * t + c * c)) + (t / c).atan() / (c * c);
        let closed = |g: Vec3, a: Vec3, b: Vec3, r: f32| {
            let ab = b - a;
            let len = ab.length();
            let u = if len > 1e-4 { ab / len } else { Vec3::Y };
            let ext = std::f32::consts::FRAC_PI_4 * r;
            let p0 = a - u * ext - g;
            let t0 = p0.dot(u);
            let t1 = t0 + len + 2.0 * ext;
            let perp = p0 - u * t0;
            let c = perp.length().max(r);
            let h = perp.y;
            let f = |t: f32| h * prim(t, c) - u.y * c / (t * t + c * c);
            (r / std::f32::consts::PI * (f(t1) - f(t0))).clamp(0.0, 1.0)
        };
        // the capsule's hit along a ray from g
        let hit = |g: Vec3, d: Vec3, a: Vec3, b: Vec3, r: f32| {
            let n = 400;
            (0..n).any(|i| {
                let s = (i as f32 + 0.5) / n as f32 * 3.0;
                let p = g + d * s;
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
                (p - (a + ab * t)).length() < r
            })
        };
        let brute = |g: Vec3, a: Vec3, b: Vec3, r: f32| {
            // cosine-weighted directions on a stratified grid (Malley: a disc lifted onto the hemisphere)
            let k = 160;
            let mut hidden = 0usize;
            let mut all = 0usize;
            for i in 0..k {
                for j in 0..k {
                    let (x, z) = ((i as f32 + 0.5) / k as f32 * 2.0 - 1.0, (j as f32 + 0.5) / k as f32 * 2.0 - 1.0);
                    if x * x + z * z >= 1.0 {
                        continue;
                    }
                    all += 1;
                    let d = Vec3::new(x, (1.0 - x * x - z * z).sqrt(), z);
                    if hit(g, d, a, b, r) {
                        hidden += 1;
                    }
                }
            }
            hidden as f32 / all as f32
        };
        let body = (Vec3::new(0.0, 0.2, 0.0), Vec3::new(0.0, 1.5, 0.0), 0.16);
        let thigh = (Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.05, 0.9, 0.08), 0.07);
        let shoe = (Vec3::new(0.0, 0.045, -0.08), Vec3::new(0.0, 0.045, 0.12), 0.045);
        for (name, (a, b, r)) in [("body", body), ("thigh", thigh), ("shoe", shoe)] {
            for d in [0.25f32, 0.4, 0.6, 0.9, 1.2] {
                let g = Vec3::new(d, 0.0, 0.03);
                let (c, f) = (closed(g, a, b, r), brute(g, a, b, r));
                eprintln!("{name} at {d} m: closed {c:.4}, integral {f:.4}");
                assert!((c - f).abs() < 0.005 + 0.1 * f, "{name} at {d} m: closed {c:.4}, integral {f:.4}");
            }
        }
        // a standing body hides a soft halo: about a tenth of the sky half a metre out, a few hundredths at a metre
        let at = |d: f32| closed(Vec3::new(d, 0.0, 0.0), body.0, body.1, body.2);
        assert!((0.05..0.2).contains(&at(0.5)) && at(1.0) < 0.06 && at(0.3) > at(0.5), "{} {} {}", at(0.3), at(0.5), at(1.0));
    }

    /// (`--people-contact`) the shader's joints are eo-agents' contact joints, in order.
    #[test]
    fn the_contact_joints_are_the_libraries() {
        let src = crate::wgsl!("people_contact.wgsl");
        let list = eo_agents::people::CONTACT_JOINTS.iter().map(|j| format!("{j}u")).collect::<Vec<_>>().join(", ");
        assert!(src.contains(&format!("const PC_JOINTS: array<u32, {}> = array<u32, {}>({list});", eo_agents::people::CONTACT_JOINTS.len(), eo_agents::people::CONTACT_JOINTS.len())), "PC_JOINTS");
        assert!(src.contains(&format!("const PC_PARTS: u32 = {}u;", eo_agents::people::CONTACT_JOINTS.len())), "PC_PARTS");
    }

    /// (`--people-contact`, `--people-capsules`, `--interior-volumes`) Both ground shadow
    /// shaders validate through Naga with and without `INTERIOR_VOLUMES` across medium,
    /// station, supermarket, and `car_finish + tunnels` Metal IR guard permutations,
    /// scaling `PC_REACH_M` (`45 m` medium / `90 m` high+) and keeping `iv_eval` strictly
    /// gated behind `INTERIOR_VOLUMES`.
    #[test]
    fn people_contact_and_capsules_compose_with_and_without_interior_volumes() {
        use crate::look::{AAA_ALL, ShaderFeatures, with_shader_features};
        let _switches = PEOPLE_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        let prev_contact = super::people_contact();
        let prev_capsules = super::people_capsules();
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };

        let cases = [
            ("medium/off", ShaderFeatures::NONE, false, super::PEOPLE_CONTACT_REACH_MEDIUM_M),
            ("station/no-iv", ShaderFeatures { station: true, interior_volumes: false, ..ShaderFeatures::NONE }, false, super::PEOPLE_CONTACT_REACH_MEDIUM_M),
            ("medium/iv", ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE }, true, super::PEOPLE_CONTACT_REACH_MEDIUM_M),
            ("high+station/iv", ShaderFeatures { interior_volumes: true, station: true, escalators: true, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL }, true, super::PEOPLE_CONTACT_REACH_HIGH_M),
            (
                "play+market+tunnels/iv",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    supermarket: true,
                    interior_pbr: true,
                    car_finish: true,
                    structures: true,
                    tunnels: true,
                    aaa_buildings: AAA_ALL,
                    ..ShaderFeatures::ALL
                },
                true,
                super::PEOPLE_CONTACT_REACH_HIGH_M,
            ),
        ];

        for (label, f, expect_iv, expect_reach) in cases {
            with_shader_features(f, || {
                assert_eq!(super::people_contact_reach_m(), expect_reach, "{label}: reach");
                for capsules in [false, true] {
                    super::set_people_contact(true);
                    super::set_people_capsules(capsules);
                    let contact_wgsl = super::people_contact_wgsl();
                    let mode = if capsules { "capsules" } else { "contact" };
                    assert!(!contact_wgsl.contains("// sf:INTERIOR_VOLUMES"), "{label}/{mode}: unresolved sf marker");
                    assert_eq!(contact_wgsl.contains("iv_eval(g)"), expect_iv, "{label}/{mode}: iv_eval gate");
                    if !capsules {
                        assert!(
                            contact_wgsl.contains(&format!("const PC_REACH_M: f32 = {expect_reach:.1};")),
                            "{label}/{mode}: expected PC_REACH_M = {expect_reach:.1}"
                        );
                        assert!(contact_wgsl.contains("fn pc_in_frustum("), "{label}/{mode}: frustum cull");
                        assert!(contact_wgsl.contains("fn pc_lamp_sphere("), "{label}/{mode}: dominant local light shadow");
                    } else {
                        assert!(contact_wgsl.contains("fn pk_in_frustum("), "{label}/{mode}: frustum cull");
                    }
                    let src = format!(
                        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                        super::agents_city_source(),
                        super::people_shading_wgsl(),
                        super::car_wgsl(),
                        crate::wgsl!("agents_types.wgsl"),
                        crate::wgsl!("agents_common.wgsl"),
                        crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                        crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                        contact_wgsl,
                    );
                    assert_eq!(src.contains("fn iv_eval("), expect_iv, "{label}/{mode}: agents_city_source iv_eval");
                    assert_eq!(src.matches("fn iv_eval(").count(), usize::from(expect_iv), "{label}/{mode}: no duplicate iv_eval");
                    validate(&format!("{label}/{mode}"), &src);
                }
            });
        }

        // Kill-switch restores empty WGSL and disables ground pass.
        super::set_people_contact(false);
        super::set_people_capsules(false);
        assert!(!super::people_ground_pass());
        assert!(super::people_contact_wgsl().is_empty());

        super::set_people_contact(prev_contact);
        super::set_people_capsules(prev_capsules);
    }

    /// (`--car-lamps`) the light gather composes with the cars' rear lamps compiled in and out; its
    /// lamps' kind is a kind of its own and the streak pick's low-beam floor is the street's.
    #[test]
    fn the_rear_lamps_compile_in_and_out_of_the_gather() {
        let none = crate::look::ShaderFeatures::NONE;
        // (round 2 integration) with the night track's rear lamps and signals and the reflect
        // track's lamp streaks beside them: the cars' rear lamps lit once, streaked once.
        let all_rear = crate::look::ShaderFeatures { car_materials: true, car_lamps: true, cinematic: true, rear_lamps: true, signal_spill: true, lamp_units: true, lamp_streaks: true, ..none };
        for (on, f) in [(false, none), (true, crate::look::ShaderFeatures { car_materials: true, car_lamps: true, cinematic: true, ..none }), (false, crate::look::ShaderFeatures { cinematic: true, ..none }), (true, all_rear), (false, crate::look::ShaderFeatures { car_lamps: false, ..all_rear })] {
            crate::look::with_shader_features(f, || {
                // as sky.rs composes the gather's module (the night track's units, lenses and rear lamps with it)
                let src = format!("{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}", crate::wgsl!("sky_common.wgsl"), crate::sky::sea_wgsl(), crate::shop_lights::wgsl() + &crate::sky::cine_lamps_wgsl(f.cinematic) + &crate::sky::night_photometry_wgsl() + &crate::sky::lamp_bounce_wgsl() + &crate::sky::lamp_units_wgsl(), crate::look::sf_select(crate::wgsl!("sky_lights.wgsl")));
                assert!(src.contains(&format!("const LT_CAR_LAMPS: bool = {on};")), "the constant follows the feature");
                use wgpu::naga;
                let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("the gather ({on}): {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("the gather ({on}): {}", e.emit_to_string(&src)));
            });
        }
        assert!(![0, 1, 3, crate::shop_lights::SHOP_LIGHT_KIND, crate::sky::BOUNCE_LIGHT_KIND, crate::sky::SIGNAL_LIGHT_KIND, crate::sky::REAR_LIGHT_KIND, crate::sky_reflect::LAMP_KIND].contains(&super::REAR_LAMP_KIND), "a kind of its own");
        assert!(crate::wgsl!("sky_light.wgsl").contains("const SKY_CINE_STREAK_HEAD_LENS: f32 = 0.06;"), "LT_HEAD_LENS_SHARE");
        assert!(super::car_lamps_wgsl().contains("const LT_HEAD_LENS_SHARE: f32 = 0.06;"));
        assert!(super::REAR_LAMP_FULL_DEG < super::REAR_LAMP_EDGE_DEG && super::TAIL_LAMP_CD < super::STOP_LAMP_CD);
        assert!(super::REAR_LAMP_SPREAD_V_DEG < super::REAR_LAMP_SPREAD_H_DEG && super::REAR_LAMP_FLOOR > 0.0 && super::REAR_LAMP_FLOOR < 0.2);
    }

    #[test]
    fn car_lamp_master_shaders_validate() {
        // (`--car-lamp-master`, CM6 item 6) the cars' draw text with the switch: the lit
        // lens areas bound with `--car-materials` (`CAR_LAMP_AREAS`), the fallback without,
        // with and without `--car-signals`
        use crate::look::{ShaderFeatures, with_shader_features};
        let none = ShaderFeatures::NONE;
        for (label, f) in [
            ("materials", ShaderFeatures { car_materials: true, car_lamps: true, car_finish: true, ..none }),
            ("materials-signals", ShaderFeatures { car_signals: true, car_materials: true, car_lamps: true, car_finish: true, tunnels: true, structures: true, cinematic: true, ..none }),
            ("no-materials", ShaderFeatures { car_lamps: true, ..none }),
        ] {
            let src = crate::car_lamp_master::with_car_lamp_master(true, || {
                with_shader_features(f, || {
                    let s = format!("{}\n{}\n{}\n{}\n{}\n{}\n{}", super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(), crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")), crate::wgsl!("sky_velocity.wgsl"));
                    crate::car_records::apply(s)
                })
            });
            assert!(src.contains("fn ag_lm_emit") && src.contains("fn ag_lm_cd"), "{label}");
            assert_eq!(src.contains("@binding(17) var ag_lm_areas"), f.car_materials, "{label}: binding 17 with --car-materials only");
            assert!(!src.contains("ag_wear_state"), "{label}: no CM3 car state without it");
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        }
        // (item 10) with CM3's car state compiled (`CAR_LAMP_AGE`, `--car-wear`): its block in
        // place of the stand-in build year, against a stand-in of car_age.wgsl's
        // `ag_wear_state` with CM3's field layout (vehicles/car-materials-sh-surface 4a92b2233)
        let draw = crate::wgsl!("agents_draw.wgsl").replace("// sf:CAR_LAMP_AGE+", "// sf:CAR_LAMP_MASTER+").replace("// sf:CAR_LAMP_MASTER&!CAR_LAMP_AGE+", "// sf:CAR_LAMP_AGE_TEST_OFF+");
        let wear = "struct AgWearState { lv0: vec4<f32>, lv1: vec4<f32>, lv2: vec4<f32>, coat: vec3<f32>, dings: u32, scuffs: u32, seed: u32, days_since_wash: f32, age_years: f32, model_year: f32 };\nfn ag_wear_state(a: AgAgent) -> AgWearState { return AgWearState(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec3<f32>(0.0), 0u, 0u, a.model, 0.0, 0.0, 2005.0); }\n";
        let f = ShaderFeatures { car_materials: true, car_lamps: true, car_finish: true, ..none };
        let src = crate::car_lamp_master::with_car_lamp_master(true, || {
            with_shader_features(f, || {
                let s = format!("{}\n{}\n{}\n{}\n{}\n{}\n{}\n{wear}", super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(), crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::look::sf_select(&draw), crate::wgsl!("sky_velocity.wgsl"));
                crate::car_records::apply(s)
            })
        });
        assert!(src.contains("let st = ag_wear_state(a);") && !src.contains("1990.0 + f32("), "the car state's year and haze in place of the stand-in");
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("with the car state: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("with the car state: {e:?}"));
        // (item 9) the light gather's module, its turn and reversing lights from the records
        let f = ShaderFeatures { car_materials: true, car_lamps: true, car_signals: true, cinematic: true, rear_lamps: true, lamp_units: true, ..none };
        let src = crate::car_lamp_master::with_car_lamp_master(true, || {
            with_shader_features(f, || {
                format!("{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}", crate::wgsl!("sky_common.wgsl"), crate::sky::sea_wgsl(), crate::shop_lights::wgsl() + &crate::sky::cine_lamps_wgsl(f.cinematic) + &crate::sky::night_photometry_wgsl() + &crate::sky::lamp_bounce_wgsl() + &crate::sky::lamp_units_wgsl(), crate::look::sf_select(crate::wgsl!("sky_lights.wgsl")))
            })
        });
        assert!(src.contains("const LT_LM_AMBER") && src.contains("l.color = LT_LM_WHITE;"), "the gather takes the records' lights");
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("the gather: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("the gather: {}", e.emit_to_string(&src)));
    }

    #[test]
    fn car_signals_flags_and_shaders_validate() {
        use crate::look::{ShaderFeatures, with_shader_features};
        // Verify locked traffic signal & incident flag bits match WGSL declarations.
        let types_wgsl = crate::wgsl!("agents_types.wgsl");
        for (name, val) in [
            ("AG_FLAG_BRAKING", super::FLAG_BRAKING),
            ("AG_FLAG_STOPPED", super::FLAG_STOPPED),
            ("AG_FLAG_TURN_LEFT", super::FLAG_TURN_LEFT),
            ("AG_FLAG_TURN_RIGHT", super::FLAG_TURN_RIGHT),
            ("AG_FLAG_REVERSE", super::FLAG_REVERSE),
            ("AG_FLAG_HEADLAMPS", super::FLAG_HEADLAMPS),
            ("AG_FLAG_FAR", super::FLAG_FAR),
            ("AG_FLAG_CORNERING", super::FLAG_CORNERING),
            ("AG_FLAG_STROBE_PHASE", super::FLAG_STROBE_PHASE),
            ("AG_FLAG_STROBE_KIND_SHIFT", super::FLAG_STROBE_KIND_SHIFT),
            ("AG_FLAG_INCIDENT_SMOKE", super::FLAG_INCIDENT_SMOKE),
            ("AG_FLAG_INCIDENT_DEBRIS", super::FLAG_INCIDENT_DEBRIS),
            ("AG_FLAG_EMERGENCY_STROBE", super::FLAG_EMERGENCY_STROBE),
            ("AG_FLAG_PARKED", super::FLAG_PARKED),
            ("AG_FLAG_HORN", super::FLAG_HORN),
        ] {
            assert!(types_wgsl.contains(&format!("const {name}: u32 = {val}u;")), "missing {name} = {val}");
        }
        assert!(crate::wgsl!("agents_draw.wgsl").contains("return SF_CAR_SIGNALS && (ag.misc.z & 16u) != 0u;"), "--no-injury-fx runtime bit 4 gate");
        assert!(crate::wgsl!("agents_draw.wgsl").contains("if (SF_CAR_SIGNALS && ag_car_signals_on() && ag_pipe_cars())"), "ag_sig_lamp_eval must be gated to car pipelines");

        let sb = ShaderFeatures { soft_shadows: true, occluder_light: true, car_signals: true, structures: true, tunnels: true, ..ShaderFeatures::NONE };
        let sb_src = with_shader_features(sb, super::agents_city_source);
        assert!(sb_src.contains("const LK_SHADOW_SOFT: bool = false;") && sb_src.contains("const SF_OCCLUDER_LIGHT: bool = false;"), "car_signals + tunnels must trigger the Metal IR guard in agents_city_source");
        let sb_no_tunnels = with_shader_features(ShaderFeatures { tunnels: false, ..sb }, super::agents_city_source);
        assert!(sb_no_tunnels.contains("const LK_SHADOW_SOFT: bool = true;") && sb_no_tunnels.contains("const SF_OCCLUDER_LIGHT: bool = true;"), "car_signals without tunnels keeps soft shadows and occluder light");
        let sb_iv_no_tunnels = with_shader_features(ShaderFeatures { tunnels: false, interior_volumes: true, ..sb }, super::agents_city_source);
        assert!(sb_iv_no_tunnels.contains("const LK_SHADOW_SOFT: bool = false;") && sb_iv_no_tunnels.contains("const SF_OCCLUDER_LIGHT: bool = false;") && sb_iv_no_tunnels.contains("const SF_INTERIOR_VOLUMES: bool = true;"), "car_signals + interior_volumes without tunnels must trigger the Metal IR guard while keeping SF_INTERIOR_VOLUMES");

        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };
        let none = ShaderFeatures::NONE;
        for (label, f) in [
            ("off", none),
            ("signals-only", ShaderFeatures { car_signals: true, ..none }),
            ("signals-full", ShaderFeatures { car_signals: true, car_materials: true, car_lamps: true, car_finish: true, tunnels: true, structures: true, cinematic: true, ..none }),
        ] {
            with_shader_features(f, || {
                let draw_src = format!(
                    "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    super::agents_city_source(),
                    super::people_shading_wgsl(),
                    super::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                    crate::wgsl!("sky_velocity.wgsl"),
                );
                assert_eq!(draw_src.contains("fn ag_sig_lamp_eval"), f.car_signals, "draw strip mismatch for {label}");
                validate(&format!("agents-draw-{label}"), &draw_src);
                let city_only = super::rail_variant(draw_src, false);
                assert!(city_only.contains("const AG_HAS_RAIL: bool = false;"));
                validate(&format!("agents-draw-without-rail-{label}"), &city_only);

                let gather_src = format!(
                    "{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}",
                    crate::wgsl!("sky_common.wgsl"),
                    crate::sky::sea_wgsl(),
                    crate::shop_lights::wgsl()
                        + &crate::sky::cine_lamps_wgsl(f.cinematic)
                        + &crate::sky::night_photometry_wgsl()
                        + &crate::sky::lamp_bounce_wgsl()
                        + &crate::sky::lamp_units_wgsl(),
                    crate::look::sf_select(crate::wgsl!("sky_lights.wgsl"))
                );
                assert!(gather_src.contains(&format!("const LT_CAR_SIGNALS: bool = {};", f.car_signals)), "gather const for {label}");
                validate(&format!("sky-lights-{label}"), &gather_src);
            });
        }
    }

    #[test]
    fn brushed_agent_ranges_keep_rail_and_tagged_materials() {
        use crate::look::ShaderFeatures;
        use eo_agents::{AgentMaterial, GpuModel, NO_MESH};
        let mut lib = eo_agents::library::Library::default();
        lib.models.push(GpuModel {
            skeleton: eo_agents::rail::RAIL,
            meshes: [2, NO_MESH, NO_MESH, NO_MESH],
            ..Default::default()
        });
        let on = ShaderFeatures { physical_materials: true, brushed_metal: true, ..ShaderFeatures::NONE };
        let check = |lib: &eo_agents::library::Library, range, features| {
            let (f, rail) = super::agent_material_features(lib, range, features);
            (f.brushed_metal_active(), rail)
        };
        assert_eq!(check(&lib, 0..1, on), (false, false));
        assert_eq!(check(&lib, 1..3, on), (true, true));
        assert_eq!(check(&lib, 0..3, on), (true, true));
        assert_eq!(check(&lib, 0..3, ShaderFeatures { brushed_metal: false, ..on }), (false, true));
        lib.materials.push(AgentMaterial { thin_absorption: eo_assets::glb::BRUSHED_FINISH, ..Default::default() });
        assert_eq!(check(&lib, 0..1, on), (true, false));
    }

    /// The handheld props and the companion dog, appended after the people as
    /// static vehicle bodies, keep the cars' and the people's pipelines apart.
    #[test]
    fn person_mesh_split_holds_with_props_and_dog_after_the_people() {
        use eo_agents::{CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH};
        let mut lib = eo_agents::library::Library::default();
        let mesh = GpuMesh { first_index: 0, index_count: 3, glass_first: 3, glass_count: 0, base_vertex: 0, pad: [0; 3] };
        let model = |k: u32, class| GpuModel { meshes: [k, k, NO_MESH, NO_MESH], radius: 2.0, class, ..Default::default() };
        lib.meshes = vec![mesh; 6];
        // a car (mesh 0), a person (1), the phone slab (2), then a prop (3), the detailed phone (4) and the dog (5)
        lib.models = vec![model(0, CLASS_VEHICLE), model(1, CLASS_PERSON), model(2, CLASS_VEHICLE), model(3, CLASS_VEHICLE), model(4, CLASS_VEHICLE), model(5, CLASS_VEHICLE)];
        lib.meta.model_names = vec!["sedan".into(), "person".into(), eo_agents::library::PHONE_SLAB_NAME.into(), "prop".into(), "prop-phone".into(), "dog".into()];
        lib.meta.phone_model = Some(2);
        lib.models.truncate(3);
        assert_eq!(super::person_mesh_split(&lib), Some(1), "the slab alone");
        // the props installed: the phone model now the detailed one, the slab left behind
        lib.models = vec![model(0, CLASS_VEHICLE), model(1, CLASS_PERSON), model(2, CLASS_VEHICLE), model(3, CLASS_VEHICLE), model(4, CLASS_VEHICLE), model(5, CLASS_VEHICLE)];
        lib.meta.phone_model = Some(4);
        assert_eq!(super::person_mesh_split(&lib), None, "vehicle bodies after the people break the split");
        lib.meta.handheld_prop_models = vec![3, 4];
        lib.meta.dog_model = Some(5);
        assert_eq!(super::person_mesh_split(&lib), Some(1));
        lib.meta.workshop_id = Some("test".into());
        for k in 6..8 {
            lib.meshes.push(mesh);
            lib.models.push(model(k, CLASS_VEHICLE));
        }
        lib.meta.dog_puddle_model = Some(6);
        lib.meta.dog_poop_model = Some(7);
        assert_eq!(super::person_mesh_split(&lib), Some(1), "ground marks keep the workshop mirror pass");
        // a real vehicle after the people still breaks it
        lib.meta.model_names[2] = "van".into();
        assert_eq!(super::person_mesh_split(&lib), None, "a vehicle after the people");
    }

    /// Under `--car-sharp-reflections` the dog's ground marks after the people keep the cars'
    /// module, and without it the split stays as it was. A real vehicle there still breaks it.
    #[test]
    fn car_sharp_reflections_keep_the_split_with_dog_marks_after_the_people() {
        use crate::rt_reflect::mirror::with_enabled;
        use eo_agents::{CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH};
        let mut lib = eo_agents::library::Library::default();
        let mesh = GpuMesh { first_index: 0, index_count: 3, glass_first: 3, glass_count: 0, base_vertex: 0, pad: [0; 3] };
        let model = |k: u32, class| GpuModel { meshes: [k, k, NO_MESH, NO_MESH], radius: 2.0, class, ..Default::default() };
        lib.meshes = vec![mesh; 4];
        lib.models = vec![model(0, CLASS_VEHICLE), model(1, CLASS_PERSON), model(2, CLASS_VEHICLE), model(3, CLASS_VEHICLE)];
        lib.meta.model_names = vec!["sedan".into(), "person".into(), "dog-puddle".into(), "dog-poop".into()];
        lib.meta.dog_puddle_model = Some(2);
        lib.meta.dog_poop_model = Some(3);
        let split = |lib: &_| super::person_mesh_split_with(lib, super::marks_split(0));
        assert_eq!(with_enabled(false, || split(&lib)), None, "off: as before");
        assert_eq!(with_enabled(true, || split(&lib)), Some(1), "on: the marks draw with the people");
        lib.meta.dog_poop_model = None;
        assert_eq!(with_enabled(true, || split(&lib)), None, "a vehicle after the people");
    }

    /// `--npc-daily`'s dogs without the workshop: the real `install_creatures` appends the
    /// animals, the leash and the dog's two ground marks (vehicle-class static props) after
    /// the people. The split the fix draws with (`person_mesh_split_with(.., true)`) must hold.
    #[test]
    fn person_mesh_split_holds_with_the_creatures_installed_and_no_workshop() {
        use eo_agents::{CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join(eo_agents::creatures::DIR).join("dog-puddle.glb").is_file() {
            eprintln!("SKIP: no animal assets");
            return;
        }
        let mut lib = eo_agents::library::Library::default();
        let mesh = GpuMesh { first_index: 0, index_count: 3, glass_first: 3, glass_count: 0, base_vertex: 0, pad: [0; 3] };
        let model = |k: u32, class| GpuModel { meshes: [k, k, NO_MESH, NO_MESH], radius: 2.0, class, ..Default::default() };
        lib.meshes = vec![mesh; 2];
        lib.models = vec![model(0, CLASS_VEHICLE), model(1, CLASS_PERSON)];
        lib.meta.model_names = vec!["sedan".into(), "person".into()];
        assert_eq!(super::person_mesh_split(&lib), Some(1), "the split before the creatures");
        lib.install_creatures(&root);
        assert!(lib.meta.dog_puddle_model.is_some() && lib.meta.dog_poop_model.is_some(), "the dog's marks installed");
        assert!(lib.meta.workshop_id.is_none());
        println!("plain person_mesh_split with the creatures installed: {:?}", super::person_mesh_split(&lib));
        assert_eq!(super::person_mesh_split_with(&lib, true), Some(1), "the creatures and the dog's marks drawn in the people's range");
    }

    #[test]
    fn opaque_material_tags_vehicle_proxy_preserves_paint_lamps_and_glass() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::rt_scene::{RT_DYN_VTAG_GLASS, RT_DYN_VTAG_HEADLIGHT, RT_DYN_VTAG_TAILLIGHT, RT_DYN_VTAG_VEHICLE_PAINT};
        use eo_agents::{AgentMaterial, AgentVertex, CLASS_VEHICLE, F_GLASS, GpuMesh, GpuModel, M_HEAD, M_PAINT, M_TAIL};

        let mut lib = eo_agents::library::Library::default();
        for flags in [0, M_PAINT, F_GLASS, M_HEAD, M_TAIL] {
            let tag = lib.materials.len() as u32;
            lib.materials.push(AgentMaterial { base: [0.8, 0.2, 0.1, 1.0], params: [0.2, 1.0, 0.0, 0.0], flags, ..Default::default() });
            for pos in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
                lib.indices.push(lib.vertices.len() as u32);
                lib.vertices.push(AgentVertex { pos, tag, ..Default::default() });
            }
        }
        // The same vertex range is also used by the glass submesh.
        lib.indices.extend([0, 1, 2]);
        lib.meshes.push(GpuMesh { first_index: 0, index_count: 15, glass_first: 15, glass_count: 3, base_vertex: 0, pad: [0; 3] });
        lib.models.push(GpuModel { meshes: [0; 4], class: CLASS_VEHICLE, ..Default::default() });
        let cook = |surface_lighting| {
            let features = ShaderFeatures { surface_lighting, ..ShaderFeatures::NONE };
            with_shader_features(features, || super::build_vehicle_rt_library(&lib).0.unwrap().models.remove(0))
        };
        let off = cook(false);
        let on = cook(true);
        assert_eq!(off.parts, on.parts);
        assert_eq!(on.vertices.len(), 18);
        // (`--dented-car-rays`) where each came from: the first three once more in the glass part
        let mut sources = Vec::new();
        assert_eq!(super::build_vehicle_rt_library_from(&lib, Some(&mut sources)).0.unwrap().models[0].vertices.len(), 18);
        assert_eq!((sources.len(), sources[0].model, sources[0].mesh), (1, 0, 0));
        assert_eq!(sources[0].from, (0..15).chain(0..3).collect::<Vec<u32>>());
        // Roughness 3/15, metalness 14/14. Other roles keep their existing tags and colours.
        let expected = [235, RT_DYN_VTAG_VEHICLE_PAINT, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_HEADLIGHT, RT_DYN_VTAG_TAILLIGHT, RT_DYN_VTAG_GLASS];
        for (i, (a, b)) in off.vertices.iter().zip(&on.vertices).enumerate() {
            let (before, after) = (a.color.to_le_bytes(), b.color.to_le_bytes());
            assert_eq!(before[..3], after[..3]);
            assert_eq!(before[3], if i < 3 { 0 } else { expected[i / 3] });
            assert_eq!(after[3], expected[i / 3]);
        }
    }

    #[test]
    fn rail_rolling_stock_inherits_traced_geometry_and_door_pose() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut lib = eo_agents::library::Library::default();
        let fleets = eo_agents::rail::install(&mut lib, &root, None, false).unwrap();
        let (rt, enrolled, doors) = super::build_vehicle_rt_library(&lib);
        let rt = rt.unwrap();
        for fleet in fleets {
            assert!(!enrolled[fleet.hall as usize]);
            for id in [fleet.cab, fleet.coach] {
                assert!(enrolled[id as usize]);
                let leaves = doors[id as usize].unwrap();
                assert!(leaves.iter().all(Option::is_some));
                let ids = std::iter::once(id).chain(leaves.into_iter().flatten());
                let triangles: usize = ids.map(|part| {
                    rt.models.iter().find(|model| model.model_id == part).unwrap()
                        .parts.iter().map(|(indices, _)| indices.len()).sum::<usize>()
                }).sum();
                let mesh = &lib.meshes[lib.models[id as usize].meshes[1] as usize];
                assert_eq!(triangles, (mesh.index_count + mesh.glass_count) as usize);
            }
        }
        use glam::Vec3;
        assert_eq!(super::rail_door_offset(0, 0.), Vec3::ZERO);
        assert_eq!(super::rail_door_offset(0, 1.), Vec3::ZERO);
        assert_eq!(super::rail_door_offset(2, -1.), Vec3::ZERO);
        assert_eq!(super::rail_door_offset(0, -1.), Vec3::new(-0.064, 0., 0.68));
        assert_eq!(super::rail_door_offset(3, 1.), Vec3::new(0.064, 0., -0.68));
        assert!(super::rail_door_offset(2, 0.5).z > 0.);
        assert!(super::rail_door_offset(2, 0.5).z < 0.68);
    }

    #[test]
    fn rt_vehicle_library_excludes_handheld_props_and_dog() {
        use eo_agents::{AgentMaterial, AgentVertex, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH};
        let mut lib = eo_agents::library::Library::default();
        lib.materials.push(AgentMaterial { base: [0.8, 0.2, 0.1, 1.0], flags: eo_agents::M_PAINT, ..Default::default() });
        lib.vertices = vec![
            AgentVertex { pos: [0.0, 0.0, 0.0], normal: [0, 127, 0, 0], tag: 0, ..Default::default() },
            AgentVertex { pos: [1.0, 0.0, 0.0], normal: [0, 127, 0, 0], tag: 0, ..Default::default() },
            AgentVertex { pos: [0.0, 1.0, 0.0], normal: [0, 127, 0, 0], tag: 0, ..Default::default() },
        ];
        lib.indices = vec![0, 1, 2];
        lib.meshes.push(GpuMesh { first_index: 0, index_count: 3, glass_first: 3, glass_count: 0, base_vertex: 0, pad: [0; 3] });
        let m = GpuModel { meshes: [0, 0, NO_MESH, NO_MESH], radius: 2.0, class: CLASS_VEHICLE, ..Default::default() };
        lib.models = vec![m, m, m];
        lib.meta.handheld_prop_models = vec![1];
        lib.meta.dog_model = Some(2);

        let (rt_lib, mask, _) = super::build_vehicle_rt_library(&lib);
        assert_eq!(mask, vec![true, false, false]);
        let rt_lib = rt_lib.expect("vehicle RT library");
        assert_eq!(rt_lib.models.len(), 1);
        assert_eq!(rt_lib.models[0].model_id, 0);
    }

    #[test]
    fn traced_actor_keeps_atlas_colour_regardless_of_fabric_or_fade() {
        use super::rt_person_tint;
        for color in [0xff35_29f5, 0x8035_29f5, 0x0035_29f5, 0x00fe_0000] {
            assert_eq!(rt_person_tint(color, 47, Some(47)), [1.; 3]);
            let other = rt_person_tint(color, 48, Some(47));
            assert_eq!(other, rt_person_tint(color, 48, None));
            assert_ne!(other, [1.; 3]);
        }
        assert_eq!(rt_person_tint(0xffff_ffff, 1, None), [1.; 3]);
    }

    #[test]
    fn rt_person_library_builds_five_distinct_skinned_poses_with_atlas_colors() {
        use crate::rt_scene::{
            RT_DYN_VTAG_PERSON, RT_PERSON_POSE_IDLE, RT_PERSON_POSE_SIT, RT_PERSON_POSE_TALK, RT_PERSON_POSE_WALK_L, RT_PERSON_POSE_WALK_R, person_rt_model_id,
        };
        use eo_agents::people::Atlas;
        use eo_agents::{AgentMaterial, AgentVertex, CLASS_PERSON, GpuMesh, GpuModel, M_ATLAS, NO_MESH};

        let mut lib = eo_agents::library::Library::default();
        lib.meta.atlas_res = 2;
        lib.meta.clip_frames = [2, 1, 1, 1];
        lib.meta.clip_base = [0, 2, 3, 4];
        // 2x2 sRGB atlas: top-left bright red shirt, bottom-right denim blue.
        lib.atlases.push(Atlas {
            res: 2,
            maps: [
                vec![220, 40, 30, 255, 220, 40, 30, 255, 30, 60, 190, 255, 30, 60, 190, 255],
                vec![],
                vec![],
            ],
            bc: [vec![], vec![], vec![]],
            bc_levels: 0,
        });
        lib.materials.push(AgentMaterial { base: [1.0; 4], layer: 0, flags: M_ATLAS, ..Default::default() });
        lib.vertices = vec![
            AgentVertex { pos: [0.0, 1.2, 0.0], normal: [0, 0, 127, 0], uv: [0, 0], joints: [0, 0, 0, 0], weights: [255, 0, 0, 0], tag: 0 },
            AgentVertex { pos: [0.3, 1.2, 0.0], normal: [0, 0, 127, 0], uv: [0, 0], joints: [0, 0, 0, 0], weights: [255, 0, 0, 0], tag: 0 },
            AgentVertex { pos: [0.0, 0.2, 0.0], normal: [0, 0, 127, 0], uv: [65535, 65535], joints: [0, 0, 0, 0], weights: [255, 0, 0, 0], tag: 0 },
        ];
        lib.indices = vec![0, 1, 2];
        // 5 single-joint frames (3 vec4 rows each): walk0, walk1, idle, talk, phone with distinct translations.
        let frame_rows = |tx: f32, ty: f32, tz: f32| [[1.0, 0.0, 0.0, tx], [0.0, 1.0, 0.0, ty], [0.0, 0.0, 1.0, tz]];
        for rows in [
            frame_rows(0.0, 0.0, 0.25),  // walk frame 0
            frame_rows(0.0, 0.0, -0.25), // walk frame 1
            frame_rows(0.0, 0.0, 0.0),   // idle
            frame_rows(0.15, 0.0, 0.0),  // talk
            frame_rows(-0.15, 0.05, 0.0), // phone
        ] {
            lib.bones.extend_from_slice(&rows);
        }
        lib.meshes.push(GpuMesh { first_index: 0, index_count: 3, glass_first: 3, glass_count: 0, base_vertex: 0, pad: [0, 1, 0] });
        lib.models.push(GpuModel { meshes: [0, NO_MESH, NO_MESH, NO_MESH], radius: 0.9, class: CLASS_PERSON, skeleton: 0, joints: 1, ..Default::default() });

        let (rt_lib, mask) = super::build_person_rt_library(&lib, &Default::default());
        assert_eq!(mask, vec![true]);
        let rt_lib = rt_lib.expect("person RT library");
        assert_eq!(rt_lib.models.len(), 5);
        for pose in 0..5u32 {
            let m = &rt_lib.models[pose as usize];
            assert_eq!(m.model_id, person_rt_model_id(0, pose));
            let c0 = m.vertices[0].color.to_le_bytes();
            let c2 = m.vertices[2].color.to_le_bytes();
            assert_eq!(c0, [220, 40, 30, RT_DYN_VTAG_PERSON], "shirt atlas color");
            assert_eq!(c2, [30, 60, 190, RT_DYN_VTAG_PERSON], "pants atlas color");
        }
        let pos_of = |pose: u32| rt_lib.models[pose as usize].vertices[0].pos;
        assert_ne!(pos_of(RT_PERSON_POSE_WALK_L), pos_of(RT_PERSON_POSE_WALK_R), "walk-L and walk-R must differ");
        assert_ne!(pos_of(RT_PERSON_POSE_IDLE), pos_of(RT_PERSON_POSE_SIT), "sit must lower torso relative to idle");
        assert_ne!(pos_of(RT_PERSON_POSE_IDLE), pos_of(RT_PERSON_POSE_TALK), "talk/phone pose must differ from idle");
        assert!(pos_of(RT_PERSON_POSE_SIT)[1] < pos_of(RT_PERSON_POSE_IDLE)[1] - 0.25);

        // Pose selector checks (default + multi-style walk + sit loop ranges).
        assert_eq!(super::select_person_rt_pose(0.0, 0.0, eo_agents::CLIP_IDLE), RT_PERSON_POSE_IDLE);
        assert_eq!(super::select_person_rt_pose(1.2, 0.15, eo_agents::CLIP_IDLE), RT_PERSON_POSE_WALK_L);
        assert_eq!(super::select_person_rt_pose(1.2, 0.75, eo_agents::CLIP_IDLE), RT_PERSON_POSE_WALK_R);
        assert_eq!(super::select_person_rt_pose(0.0, 0.0, eo_agents::CLIP_TALK), RT_PERSON_POSE_TALK);
        assert_eq!(super::select_person_rt_pose(0.0, 0.0, eo_agents::CLIP_PHONE), RT_PERSON_POSE_TALK);
        assert_eq!(super::select_person_rt_pose_with(0.0, 0.0, eo_agents::CLIP_PHONE, 0.85, 0, &[(3, 0.80, 0.95)]), RT_PERSON_POSE_SIT);
        // Style 1 out of 4 styles (0.25..0.50): phase 0.30 is first quarter of style 1 -> WALK_L; phase 0.45 -> WALK_R.
        assert_eq!(super::select_person_rt_pose_with(1.3, 0.30, eo_agents::CLIP_IDLE, 0.0, 4, &[]), RT_PERSON_POSE_WALK_L);
        assert_eq!(super::select_person_rt_pose_with(1.3, 0.45, eo_agents::CLIP_IDLE, 0.0, 4, &[]), RT_PERSON_POSE_WALK_R);
    }

    #[test]
    fn prev_agent_tracker_matches_turns_reorders_and_spawns() {
        use eo_agents::GpuAgent;
        let mk = |pos: [f32; 3], rot: [f32; 4], model: u32, color: u32, anim: f32, steer: f32, speed: f32| GpuAgent {
            pos,
            model,
            rot,
            color,
            flags: 0,
            anim,
            steer,
            speed,
            scale: 1.0,
            clip_phase: 0.25,
            clip: 1,
        };
        let mut tracker = super::PrevAgentTracker::default();
        let a0 = mk([10.0, 0.0, 20.0], [0.0, 0.0, 0.0, 1.0], 2, 0xff112233, 1.2, 0.1, 8.0);
        let b0 = mk([50.0, 0.0, -10.0], [0.0, 0.3, 0.0, 0.9539], 5, 0xff445566, 0.4, 0.0, 1.4);
        // First frame: no prior poses, every agent falls back (`valid == 0`).
        let p0 = tracker.update(&[a0, b0]);
        assert_eq!(p0.len(), 2);
        assert_eq!(p0[0].valid, 0);
        assert_eq!(p0[1].valid, 0);
        tracker.frame_drawn();

        // Second frame: agents reorder (b before a), a turns & advances, plus a newly spawned agent c.
        let b1 = mk([50.3, 0.0, -9.8], [0.0, 0.35, 0.0, 0.9367], 5, 0xff445566, 0.55, 0.0, 1.4);
        let a1 = mk([10.4, 0.0, 20.6], [0.0, 0.12, 0.0, 0.9928], 2, 0xff112233, 1.6, 0.22, 8.2);
        let c1 = mk([200.0, 0.0, 300.0], [0.0, 0.0, 0.0, 1.0], 2, 0xff112233, 0.0, 0.0, 5.0);
        let p1 = tracker.update(&[b1, a1, c1]);
        assert_eq!(p1.len(), 3);
        assert_eq!(p1[0].valid, 1);
        assert_eq!(p1[0].pos, b0.pos);
        assert_eq!(p1[0].anim, b0.anim);
        assert_eq!(p1[1].valid, 1);
        assert_eq!(p1[1].pos, a0.pos);
        assert_eq!(p1[1].rot, a0.rot);
        assert_eq!(p1[1].steer, a0.steer);
        assert_eq!(p1[2].valid, 0, "newly spawned agent far away must fall back cleanly");
        // the same list uploaded again before the frame is drawn: the motion is still from
        // the last drawn frame, not from the upload a moment ago (a ridden car would have
        // none through the world, and so streak with the street)
        let p2 = tracker.update(&[b1, a1, c1]);
        assert_eq!((p2[1].valid, p2[1].pos), (1, a0.pos));
        tracker.frame_drawn();
        assert_eq!(tracker.update(&[b1, a1, c1])[1].pos, a1.pos);
    }

    /// A clip pumps twice for one drawn frame (the feed's step is waited for): the previous
    /// pose stays the last drawn frame's, for whatever moves.
    #[test]
    fn prev_agent_tracker_two_uploads_in_one_frame_keep_last_frames_pose() {
        // a car, a person, a train car, a bus: (model, m/s)
        let kinds = [(2u32, 11.0f32), (5, 1.4), (7, 14.0), (9, 8.0)];
        let at = |t: f32| -> Vec<super::GpuAgent> {
            kinds
                .iter()
                .enumerate()
                .map(|(i, &(model, speed))| super::GpuAgent { pos: [40.0 * i as f32 + speed * t, 0.0, 0.0], rot: [0.0, 0.0, 0.0, 1.0], model, speed, scale: 1.0, ..bytemuck::Zeroable::zeroed() })
                .collect()
        };
        let mut tracker = super::PrevAgentTracker::default();
        tracker.update(&at(0.0));
        tracker.frame_drawn();
        for frame in 1..4 {
            let (now, last) = (at(frame as f32 / 60.0), at((frame - 1) as f32 / 60.0));
            for _upload in 0..2 {
                let prev = tracker.update(&now);
                for (p, l) in prev.iter().zip(&last) {
                    assert_eq!((p.valid, p.pos), (1, l.pos), "frame {frame}");
                }
            }
            tracker.frame_drawn();
        }
    }

    #[test]
    fn prev_agent_tracker_keeps_controlled_car_velocity_through_the_portal() {
        use crate::lamp_beams::{BROKEN_SHIFT, DRIVEN, HIGH, SIDE};
        let mut tracker = super::PrevAgentTracker::default();
        let models = [(true, true), (false, false)];
        let car = super::GpuAgent {
            flags: eo_agents::AGENT_PLAYER | DRIVEN | SIDE | HIGH, scale: 1., color: 0xff132034,
            ..Default::default()
        };
        let mut prior = car;
        tracker.update_with_models(&[car], &models);
        tracker.frame_drawn();
        for (depth, damage) in [(Some(0.25), 0), (Some(30.), 3), (None, 3)] {
            let mut next = car;
            next.flags |= damage << BROKEN_SHIFT;
            next.pos[0] = prior.pos[0] + 0.5;
            eo_agents::feed::vehicle_bore(&mut next, depth);
            let p = tracker.update_with_models(&[next], &models)[0];
            assert_eq!((p.valid, p.pos), (1, prior.pos));
            assert!(super::PrevAgentTracker::compatible(
                &super::GpuAgent { color: next.color ^ 1, ..next }, &prior, &models
            ).is_none());
            if prior.color != next.color {
                assert!(super::PrevAgentTracker::compatible(
                    &super::GpuAgent { model: 1, ..next }, &super::GpuAgent { model: 1, ..prior }, &models
                ).is_none());
            }
            tracker.frame_drawn();
            prior = next;
        }
    }

    #[test]
    fn previous_pedestrian_pose_replays_explicit_gait_across_lods() {
        use crate::wgsl_cpu::{Shader, V};
        let prev = crate::wgsl!("sky_velocity.wgsl").split_once("struct AgVelOut").unwrap().0;
        let src = format!("{}\n{}\n{prev}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"));
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap();
        let stage = Shader::new(module);
        let record = |ty: &str, fields: &[(&str, V)]| {
            let V::L(mut values) = stage.zeros(ty) else { unreachable!() };
            for (name, value) in fields {
                values[stage.member(ty, name)] = value.clone();
            }
            V::L(values)
        };
        let params = record("AgParams", &[
            ("clip_frames", V::L(vec![V::U(2); 4])),
            ("clip_base", V::L([0, 2, 4, 6].map(V::U).to_vec())),
        ]);
        stage.store(&stage.global("ag"), params);
        let model = record("AgModel", &[
            ("model_class", stage.named("AG_PERSON")),
            ("meshes", V::L([0, 1, 2, 3].map(V::U).to_vec())),
        ]);
        stage.store(&stage.global("ag_models"), V::L(vec![model]));
        let mesh = record("AgMesh", &[("joints", V::U(1))]);
        stage.store(&stage.global("ag_meshes"), V::L(vec![mesh; 4]));
        // One joint, moving along x in the walk and still in the standing clips.
        let bones = [0.0, 0.2, 0., 0., 0., 0., 0., 0.].into_iter().flat_map(|x| [
            V::vec(&[1., 0., 0., x]), V::vec(&[0., 1., 0., 0.]), V::vec(&[0., 0., 1., 0.]),
        ]);
        stage.store(&stage.global("ag_bones"), V::L(bones.collect()));
        let point = V::vec(&[0.1, 1., 0.]);
        let joints = V::L(vec![V::U(0); 4]);
        let weights = V::vec(&[1., 0., 0., 0.]);
        for (speed, steer) in [(0., 1.5), (1.2, 1.25), (0.38, 0.)] {
            let fields = [
                ("rot", V::vec(&[0., 0., 0., 1.])), ("scale", V::F(1.)), ("clip", V::U(1)),
                ("speed", V::F(speed)), ("steer", V::F(steer)), ("anim", V::F(0.25)),
            ];
            let agent = record("AgAgent", &fields);
            let mut old = fields.to_vec();
            old.push(("valid", V::U(1)));
            stage.store(&stage.global("ag_prev"), V::L(vec![record("AgPrevAgent", &old)]));
            for lod in 0..4 {
                stage.store(&stage.global("ag_agents"), V::L(vec![agent.clone()]));
                let entry = V::U(lod << 28);
                let pose = stage.call("ag_pose", vec![
                    entry.clone(), point.clone(), V::vec(&[0., 1., 0.]), joints.clone(), weights.clone(), V::U(0),
                ]).unwrap();
                let world = &pose.list()[stage.member("AgPose", "world")];
                let replay = stage.call("ag_prev_world", vec![
                    entry, point.clone(), joints.clone(), weights.clone(), V::U(0), world.clone(), point.clone(),
                ]).unwrap();
                assert_eq!(&replay, world, "a held frame must have zero motion at LOD {lod}, speed {speed}, steer {steer}");
                // The same rig at a new distance must still use the previous blend.
                let current = record("AgAgent", &[("speed", V::F(1.4)), ("steer", V::F(2.))]);
                stage.store(&stage.global("ag_agents"), V::L(vec![current]));
                let changed = stage.call("ag_prev_world", vec![
                    V::U(((lod + 1) % 4) << 28), point.clone(), joints.clone(), weights.clone(), V::U(0), point.clone(), point.clone(),
                ]).unwrap();
                assert_eq!(&changed, world, "the previous blend must survive a change of tier");
            }
        }
    }

    #[test]
    fn sky_velocity_validates_with_and_without_prev_pose() {
        use wgpu::naga;
        assert_eq!(std::mem::size_of::<super::AgPrevAgent>(), 64);
        for (label, f, expect_prev) in [
            ("medium/default", crate::look::ShaderFeatures::NONE, false),
            ("all/default", crate::look::ShaderFeatures::ALL, false),
            ("taa_polish", crate::look::ShaderFeatures { taa_polish: true, ..crate::look::ShaderFeatures::ALL }, true),
            ("motion_blur", crate::look::ShaderFeatures { motion_blur: true, ..crate::look::ShaderFeatures::ALL }, true),
        ] {
            let src = crate::look::with_shader_features(f, || {
                format!(
                    "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    super::agents_city_source(),
                    super::people_shading_wgsl(),
                    super::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                    crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                )
            });
            assert_eq!(src.contains("struct AgPrevAgent"), expect_prev, "{label}");
            assert_eq!(src.contains("ag_prev_live_bones"), expect_prev, "{label}");
            assert_eq!(src.contains("fn agent_vel_glass_fs"), expect_prev, "{label}");
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            if expect_prev {
                let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("AgPrevAgent")).expect("AgPrevAgent");
                let naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
                assert_eq!(span as usize, std::mem::size_of::<super::AgPrevAgent>(), "{label} struct span");
                #[cfg(target_os = "macos")]
                {
                    let msl_opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                    let pipe_opts = naga::back::msl::PipelineOptions::default();
                    let (msl, _) = naga::back::msl::write_string(&m, &info, &msl_opts, &pipe_opts)
                        .unwrap_or_else(|e| panic!("{label} MSL: {e:?}"));
                    assert!(msl.contains("agent_vel_vs") && msl.contains("agent_vel_fs"));
                }
            }
            let _ = info;
        }
        // Verify `--car-rt` + `--taa-polish` (both using `@group(3)` on disjoint entry points) validates cleanly.
        let car_rt_taa = crate::look::ShaderFeatures {
            car_materials: true,
            car_wet: true,
            car_finish: true,
            car_rt: true,
            taa_polish: true,
            ..crate::look::ShaderFeatures::ALL
        };
        crate::look::with_shader_features(car_rt_taa, || {
            let cars = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                super::agents_city_source(),
                super::people_shading_wgsl(),
                super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
            )
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
            let src = super::car_rt_source(&cars).expect("car_rt_source with taa_polish");
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("car-rt+taa_polish: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("car-rt+taa_polish validate: {e:?}"));
        });
    }

    /// The velocity pass is depth-tested against the picture's own depth, so it has to project as
    /// the picture does. From world coordinates a cabin kilometres from the origin lands far
    /// further off than the pass's bias allows, lost its velocity and smeared at speed.
    #[test]
    fn the_velocity_stage_draws_where_the_picture_drew() {
        const AS_DRAWN: &str = "frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 8u, 0u);";
        assert!(crate::wgsl!("agents_draw.wgsl").contains(&format!("out.clip = zstab_project(pose.world, {AS_DRAWN}")));
        assert!(crate::wgsl!("sky_velocity.wgsl").contains(&format!("out.clip = zstab_project(drawn, {AS_DRAWN}")));
        assert!(!crate::wgsl!("sky_velocity.wgsl").contains("out.clip = frame.view_proj *"));
        for (source, out) in [(crate::wgsl!("agents_draw.wgsl"), "AgOut"), (crate::wgsl!("sky_velocity.wgsl"), "AgVelOut")] {
            assert!(source.contains(&format!("struct {out} {{\n    @builtin(position) @invariant clip")), "{out}");
        }
        // a mirror's silvered glass takes no lamp of its own (`sky_silvered`, set before its light)
        let draw = crate::wgsl!("agents_draw.wgsl");
        assert!(draw.find("sky_silvered = ag_silver.x > 0.0;").expect("set") < draw.find("var c = look_light(g.s").expect("lit"));
        // the two projections at a driver's eye on a San Francisco street
        let mut camera = crate::camera::Camera::new(glam::Vec3::new(-6532.13, 60.02, 2663.61), -0.07, -0.04, 16.0 / 9.0);
        camera.near = 0.035;
        let (absolute, relative) = (camera.view_proj(), camera.view_proj_rel());
        let mut worst = 0.0f32;
        for i in 0..200 {
            let along = 0.45 + i as f32 * 0.003;
            let p = camera.eye + camera.forward() * along + glam::Vec3::new(0.13, -0.21, 0.0) * (i % 7) as f32 / 7.0;
            let a = absolute * p.extend(1.0);
            let r = relative * (p - camera.eye).extend(1.0);
            worst = worst.max(((a.z / a.w) / (r.z / r.w) - 1.0).abs());
        }
        // the opaque velocity pipeline's constant bias: 4 steps of a 32-bit float depth
        let bias = 4.0 * f32::EPSILON;
        assert!(worst > 20.0 * bias, "the two projections now agree ({worst:e}): the stages may share either");
    }

    #[test]
    fn live_palette_history_tracks_prev_frame_and_zeros_held_frames() {
        let pose = |tx: f32| [[1.0, 0.0, 0.0, tx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let mut hist = super::LivePaletteHistory::default();
        assert!(!hist.hero_valid);

        // Frame 0: first upload mirrors cur -> prev (zero frame-0 limb smear).
        let p0 = pose(0.0);
        assert_eq!(hist.record_hero(&p0), &p0);
        assert!(hist.hero_valid);
        // End-of-frame update must NOT clobber freshly uploaded history.
        assert!(!hist.sync_held());

        // Frame 1: limb moves to +0.25 -> prev holds Frame 0 (0.0), cur holds Frame 1 (0.25).
        let p1 = pose(0.25);
        assert_eq!(hist.record_hero(&p1), &p0);
        assert_eq!(hist.cur_hero, p1);
        assert!(!hist.sync_held());

        // Frame 2 (held: upload_hero_player NOT called): sync_held promotes cur -> prev once.
        assert!(hist.sync_held());
        assert_eq!(hist.prev_hero, p1);
        // Frame 3 (held again): already synced -> zero redundant upload.
        assert!(!hist.sync_held());
    }

    #[test]
    fn live_palette_player_velocity_gpu_and_medium_default_parity() {
        use crate::camera::Camera;
        use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
        use crate::people_hero::{HeroPeopleFeatures, with_hero_features};
        use crate::scene::{GpuObject, ObjectKind, Vertex};
        use crate::{GpuContext, GpuOptions, Renderer, Targets, read_mapped};
        use eo_agents::cmu_retarget::{CorePose, FEATURE_DIM, MotionDatabase};
        use eo_agents::library::{HeroLocomotionAssets, Library};
        use eo_agents::people::Atlas;
        use eo_agents::{AGENT_PLAYER, AgentMaterial, AgentVertex, CLASS_PERSON, GpuAgent, GpuMesh, GpuModel, M_ATLAS, NO_MESH};
        use glam::Vec3;

        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP live-palette velocity GPU test: {e}");
                return;
            }
            Err(e) => panic!("GPU context: {e}"),
        };

        const W: u32 = 160;
        const H: u32 = 120;

        // Minimal ground slab.
        let mut verts = Vec::new();
        let mut idx = Vec::new();
        let mut objs = Vec::new();
        for i in 0..8 {
            let p = [
                if i & 1 != 0 { 40.0 } else { -40.0 },
                if i & 2 != 0 { 0.0 } else { -1.0 },
                if i & 4 != 0 { 40.0 } else { -40.0 },
            ];
            verts.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
        }
        for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
            idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
        }
        objs.push(GpuObject::new(ObjectKind::Terrain, [-40.0, -1.0, -40.0], [40.0, 0.0, 40.0], 0, 36, 0));

        // Synthetic Library containing a 2-joint live-palette player (`hero_locomotion`):
        // - Left quad (x in [-1.1, -0.5]): torso skinned 100% to joint 0 (stationary)
        // - Right quad (x in [+0.2, +0.8]): arm/limb skinned 100% to joint 1 (animated!)
        let mut lib = Library::default();
        let mut atlas = Atlas { res: 4, ..Default::default() };
        for k in 0..3 {
            atlas.maps[k] = [200u8, 160, 140, 255].repeat(16);
        }
        lib.atlases.push(atlas);
        lib.meta.atlas_res = 4;
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_base = [0, 1, 2, 3];
        lib.materials.push(AgentMaterial { base: [0.8, 0.6, 0.5, 1.0], layer: 0, flags: M_ATLAS, ..Default::default() });

        let palette_joint_base = 0u32;
        for _ in 0..2 {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }
        let mut add_quad = |x0: f32, x1: f32, y0: f32, y1: f32, joint: u8| {
            let base = lib.vertices.len() as u32;
            for p in [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]] {
                lib.vertices.push(AgentVertex {
                    pos: p,
                    normal: [0, 0, 127, 0],
                    uv: [32768, 32768],
                    joints: [joint, 0, 0, 0],
                    weights: [255, 0, 0, 0],
                    tag: 0,
                });
            }
            lib.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        add_quad(-1.1, -0.5, 1.1, 1.9, 0); // torso (joint 0)
        add_quad(0.2, 0.8, 1.1, 1.9, 1);   // limb  (joint 1)
        lib.meshes.push(GpuMesh {
            first_index: 0,
            index_count: lib.indices.len() as u32,
            glass_first: lib.indices.len() as u32,
            glass_count: 0,
            base_vertex: 0,
            pad: [palette_joint_base, 2, 1], // pad[2] = 1 -> mesh.live_palette != 0
        });
        lib.models.push(GpuModel {
            meshes: [0, 0, 0, NO_MESH],
            center: [0.0, 1.5, 0.0],
            radius: 2.0,
            class: CLASS_PERSON,
            skeleton: palette_joint_base,
            joints: 2,
            ..Default::default()
        });
        lib.meta.people_models = vec![0];
        lib.hero_locomotion = Some(HeroLocomotionAssets {
            model: 0,
            palette: palette_joint_base,
            joints: 2,
            db: MotionDatabase {
                version: 1,
                fps: 60.0,
                clips: vec![],
                poses: vec![],
                meta: vec![],
                search_features: vec![],
                search_frames: vec![],
                regime_buckets: std::array::from_fn(|_| Vec::new()),
                feat_mean: [0.0; FEATURE_DIM],
                feat_inv_std: [1.0; FEATURE_DIM],
                idle_pose: CorePose::default(),
                bind: vec![[0.0; 3]; 2],
            },
            bind: vec![[0.0; 3]; 2],
        });

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cam = Camera::new(Vec3::new(0.0, 1.5, 0.0), 0.0, 0.0, W as f32 / H as f32);
        let vp = cam.view_proj();
        let project_uv = |p: Vec3| -> [f32; 2] {
            let c = vp * p.extend(1.0);
            [c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5]
        };

        // Part 1: Live-palette limb motion vectors with `--taa-polish`.
        with_shader_features(ShaderFeatures { taa_polish: true, motion_vectors: true, ..ShaderFeatures::NONE }, || {
            with_hero_features(HeroPeopleFeatures::NONE, || {
                let mut r = Renderer::from_parts(&ctx, &verts, &idx, &objs, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                let mut lopts = LookOptions::default();
                lopts.sky.taa = true;
                lopts.sky.taa_polish = true;
                lopts.sky.motion_vectors = true;
                r.look.set_options(&ctx.device, lopts);
                r.attach_agents(&ctx, &lib).unwrap();
                let ag = r.agents.get().unwrap();
                assert!(ag.vel_prev_live_bones_buf.is_some());

                let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let ov = out.create_view(&Default::default());
                let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);

                let vel_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("live-palette-vel-tex"),
                    size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::sky::vel_format(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let vel_view = vel_tex.create_view(&Default::default());
                let row = (W * 4).div_ceil(256) * 256;
                let vel_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("live-palette-vel-rb"),
                    size: (row * H) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let f16_to_f32 = |h: u16| -> f32 {
                    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
                    let e = ((h >> 10) & 31) as i32;
                    let m = (h & 1023) as f32;
                    s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
                };

                let step_vel = |r: &Renderer, ag: &super::AgentsGpu| -> Vec<[f32; 2]> {
                    r.update(&ctx.queue, &cam);
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    {
                        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("live-palette-vel-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &vel_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: crate::sky::VEL_NONE,
                                        g: crate::sky::VEL_NONE,
                                        b: 0.0,
                                        a: 0.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: &targets.depth,
                                depth_ops: None,
                                stencil_ops: None,
                            }),
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        ag.draw_velocity(&mut pass, &r.look);
                    }
                    enc.copy_texture_to_buffer(
                        vel_tex.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &vel_buf,
                            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) },
                        },
                        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                    );
                    ctx.queue.submit([enc.finish()]);
                    let raw = read_mapped(&ctx, &vel_buf).unwrap();
                    let mut out_v = Vec::with_capacity((W * H) as usize);
                    for y in 0..H as usize {
                        for x in 0..W as usize {
                            let o = y * row as usize + x * 4;
                            out_v.push([
                                f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]])),
                                f16_to_f32(u16::from_le_bytes([raw[o + 2], raw[o + 3]])),
                            ]);
                        }
                    }
                    out_v
                };

                let sample_at = |vel: &[[f32; 2]], p: Vec3| -> [f32; 2] {
                    let uv = project_uv(p);
                    let px = ((uv[0] * W as f32).floor() as u32).min(W - 1);
                    let py = ((uv[1] * H as f32).floor() as u32).min(H - 1);
                    vel[(py * W + px) as usize]
                };

                let player = GpuAgent {
                    pos: [0.0, 0.0, -4.0],
                    rot: [0.0, 0.0, 0.0, 1.0],
                    model: 0,
                    color: 0xffff_ffff,
                    flags: AGENT_PLAYER,
                    speed: 0.0,
                    scale: 1.0,
                    ..Default::default()
                };
                let rows_for = |limb_dx: f32, limb_dy: f32| -> [[f32; 4]; 6] {
                    [
                        // Joint 0 (torso): stationary identity
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        // Joint 1 (limb): translated by (limb_dx, limb_dy, 0)
                        [1.0, 0.0, 0.0, limb_dx],
                        [0.0, 1.0, 0.0, limb_dy],
                        [0.0, 0.0, 1.0, 0.0],
                    ]
                };

                // Frame 0: upload() BEFORE upload_hero_player() (exact eo-app call order).
                ag.upload(&ctx.queue, &[player]);
                assert_eq!(ag.upload_hero_player(&ctx.queue, &rows_for(0.0, 0.0)), 2 * 48);
                let v0 = step_vel(&r, ag);
                let torso_p = Vec3::new(-0.8, 1.5, -4.0);
                let limb_p0 = Vec3::new(0.5, 1.5, -4.0);
                let s_t0 = sample_at(&v0, torso_p);
                let s_l0 = sample_at(&v0, limb_p0);
                assert!(s_t0[0].abs() < 1e-3 && s_t0[1].abs() < 1e-3, "Frame 0 torso MV={s_t0:?}");
                assert!(s_l0[0].abs() < 1e-3 && s_l0[1].abs() < 1e-3, "Frame 0 limb MV={s_l0:?}");

                // Frame 1: root is 100% stationary, joint 1 swings (+0.35 X, +0.20 Y)!
                ag.upload(&ctx.queue, &[player]);
                assert_eq!(ag.upload_hero_player(&ctx.queue, &rows_for(0.35, 0.20)), 2 * 48);
                let v1 = step_vel(&r, ag);
                let limb_p1 = Vec3::new(0.5 + 0.35, 1.5 + 0.20, -4.0);
                let uv_prev = project_uv(limb_p0);
                let uv_cur = project_uv(limb_p1);
                let want_limb = [uv_cur[0] - uv_prev[0], uv_cur[1] - uv_prev[1]];
                let got_torso = sample_at(&v1, torso_p);
                let got_limb = sample_at(&v1, limb_p1);
                assert!(
                    got_torso[0].abs() < 1e-3 && got_torso[1].abs() < 1e-3,
                    "Stationary torso joint 0 must emit 0 velocity, got {got_torso:?}"
                );
                assert!(
                    (got_limb[0] - want_limb[0]).abs() < 2e-3 && (got_limb[1] - want_limb[1]).abs() < 2e-3,
                    "Animated limb joint 1 MV mismatch: got {got_limb:?}, want {want_limb:?}"
                );
                assert!(got_limb[0] > 0.02 && got_limb[1] < -0.01, "expected +u/-v limb MV, got {got_limb:?}");

                // Frame 2 (held frame: upload() called, upload_hero_player() NOT called): limb MV -> 0!
                ag.upload(&ctx.queue, &[player]);
                let v2 = step_vel(&r, ag);
                let held_limb = sample_at(&v2, limb_p1);
                assert!(
                    held_limb[0].abs() < 1e-3 && held_limb[1].abs() < 1e-3,
                    "Held live-palette limb must emit 0 velocity, got {held_limb:?}"
                );
            });
        });

        // Part 2: `medium` default (`ShaderFeatures::NONE` + `HeroPeopleFeatures::NONE`):
        // 0 extra buffers, 0 hero renderer, 0 validation errors, 100% legacy parity.
        with_shader_features(ShaderFeatures::NONE, || {
            with_hero_features(HeroPeopleFeatures::NONE, || {
                crate::facade::with_aniso_16x(false, || {
                    let r = Renderer::from_parts(&ctx, &verts, &idx, &objs, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                    r.attach_agents(&ctx, &lib).unwrap();
                    let ag = r.agents.get().unwrap();
                    assert!(ag.hero().is_none(), "medium default must not build PeopleHeroGpu");
                    assert!(ag.vel_prev_buf.is_none(), "medium default must not allocate vel_prev_buf");
                    assert!(ag.vel_prev_live_bones_buf.is_none(), "medium default must not allocate vel_prev_live_bones_buf");
                    assert!(ag.vel_prev_bg.is_none(), "medium default must not allocate vel_prev_bg");

                    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let ov = out.create_view(&Default::default());
                    let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                    ag.upload(&ctx.queue, &[GpuAgent { pos: [0.0, 0.0, -4.0], rot: [0.0, 0.0, 0.0, 1.0], model: 0, flags: AGENT_PLAYER, scale: 1.0, ..Default::default() }]);
                    r.update(&ctx.queue, &cam);
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                });
            });
        });

        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("Live-palette / medium-parity GPU validation error: {e}");
        }
    }

    #[test]
    fn stable_car_shadows_shaders_validate() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };
        for npc_hero in [false, true] {
            with_shader_features(ShaderFeatures { npc_hero, ..ShaderFeatures::NONE }, || {
                let cull = crate::look::sf_select(crate::wgsl!("agents_cull.wgsl"));
                let cull_src = format!("{}\n{cull}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", crate::wgsl!("agents_types.wgsl"));
                validate(&format!("agents-cull (npc_hero={npc_hero})"), &cull_src);
                let hzb_src = format!(
                    "{}\n{cull}\nstruct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn ag_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return hzb_occluded(mn, mx, ag.view_proj, hzb_info.screen.xy); }}\n",
                    crate::wgsl!("agents_types.wgsl"),
                    crate::occlusion::OCCLUSION_WGSL
                );
                validate(&format!("agents-cull-hzb (npc_hero={npc_hero})"), &hzb_src);
            });
        }
        let shadow_src = format!("{}\n{}\n{}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::wgsl!("agents_shadow.wgsl"));
        validate("agents-shadow", &shadow_src);
        for soft in [false, true] {
            let f = ShaderFeatures { soft_shadows: soft, car_materials: true, car_wet: true, car_finish: true, cinematic: true, ..ShaderFeatures::NONE };
            with_shader_features(f, || {
                let draw_contact_src = format!(
                    "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    super::agents_city_source(),
                    super::people_shading_wgsl(),
                    super::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                    crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                    crate::look::sf_select(crate::wgsl!("agents_contact.wgsl")),
                );
                validate(&format!("agents-draw-contact-soft-{soft}"), &draw_contact_src);
            });
        }
    }
}

#[cfg(test)]
#[path = "advanced_pbr_tests.rs"]
mod advanced_pbr_tests;

#[cfg(test)]
mod rail_lrv4_tests;
