//! (`--house-plans`) The sound of walk-in houses with a `fixed` plan: the floor under
//! the feet, the street muffled by the shell and its doors, moving parts and the
//! items' own sounds. This reads the plan and the game; eo-audio `house` plays.
//! With no such house near, nothing here touches the mix.
//!
//! The game's side calls [`scene`], [`doors`] and [`part`]; the audio's side calls
//! [`sound_sets`], [`surface`] and [`HouseSounds::frame`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use eo_assets::material_live::scoped_revision;
use eo_audio::Engine;
use eo_audio::bank::{Bank, Manifest};
use eo_audio::city::{Director, Surface};
use eo_audio::house::{self, HouseAudio, Rules, Scene, Settings, Shot, Steady};
use eo_kit::house_plans::{Face, HousePlan, Motion, PartSpec};
use eo_player::world::point_in_ring;
use eo_render::enterable::{FloorMaterial, KitEntry, PlanRoom};
use glam::DVec3;

use crate::house_interact::HouseInteraction;
use crate::kit_doors::KitDoors;

/// Movements kept for the next audio frame (a run without sound never takes them).
const MOVES_KEPT: usize = 64;
/// A point this near a room's rectangle is on its floor (a doorway through a partition).
const DOORWAY_M: f64 = 0.3;
/// A house whose door is farther off than this makes no sound here (m).
const HEARD_M: f64 = 24.0;

/// One movement leaving or reaching a rest.
struct Move {
    building: u32,
    part: String,
    placement: Option<String>,
    drives: Vec<String>,
    motion: &'static str,
    opening: bool,
    start: bool,
    pos: [f32; 3],
}

#[derive(Default)]
struct Shared {
    houses: Vec<Arc<KitEntry>>,
    moves: Vec<Move>,
    /// How open each front door and each moved part stands, 0..1.
    front: BTreeMap<u32, f32>,
    parts: BTreeMap<(u32, String), f32>,
    /// The plan effects on now: (building, name, where).
    effects: Vec<(u32, String, [f32; 3])>,
}

static SHARED: OnceLock<Mutex<Shared>> = OnceLock::new();

fn shared() -> MutexGuard<'static, Shared> {
    SHARED.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(Rules::embedded)
}

fn plan_of(e: &KitEntry) -> Option<&'static HousePlan> {
    let id = e.interior.template?;
    eo_kit::house_plans::all().iter().find(|p| p.id == id)
}

fn key(building: u32, thing: &str) -> u64 {
    thing.bytes().fold(u64::from(building) ^ 0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

fn motion_name(motion: &Motion, of_an_item: bool) -> &'static str {
    match motion {
        Motion::Hinge { .. } if of_an_item => "cupboard",
        Motion::Hinge { .. } => "door",
        Motion::Slide { .. } => "drawer",
        Motion::Press { .. } => "press",
        Motion::Turn { .. } => "knob",
        Motion::Raise { .. } => "blind",
        Motion::Track { .. } => "none",
    }
}

/// The rests a step from `prev` to `next` leaves or reaches: (opening, it starts).
fn rests(prev: f64, next: f64) -> impl Iterator<Item = (bool, bool)> {
    let opening = next > prev;
    let left = if opening { prev <= 0.0 } else { prev >= 1.0 };
    let reached = if opening { next >= 1.0 } else { next <= 0.0 };
    let moved = next != prev;
    [(moved && left).then_some((opening, true)), (moved && reached).then_some((opening, false))].into_iter().flatten()
}

fn push(s: &mut Shared, m: Move) {
    if s.moves.len() < MOVES_KEPT {
        s.moves.push(m);
    }
}

/// A plan part steps from `prev` to `next` (0 closed, 1 open), its handle at `at`.
pub fn part(building: u32, spec: &PartSpec, prev: f64, next: f64, at: DVec3) {
    let mut s = shared();
    s.parts.insert((building, spec.id.clone()), next as f32);
    for (opening, start) in rests(prev, next) {
        let motion = motion_name(&spec.motion, spec.placement.is_some());
        let pos = at.as_vec3().to_array();
        push(&mut s, Move { building, part: spec.id.clone(), placement: spec.placement.clone(), drives: spec.drives.clone(), motion, opening, start, pos });
    }
}

/// The front doors of the open houses, once a step.
pub fn doors(kd: &KitDoors) {
    let mut s = shared();
    let mut front = BTreeMap::new();
    for e in kd.open_entries() {
        if e.interior.plan_pose.is_none() {
            continue;
        }
        let Some((angle, _, _)) = kd.front_door_state(e.building) else { continue };
        let open = (angle.abs() / std::f64::consts::FRAC_PI_2).clamp(0.0, 1.0);
        let was = s.front.get(&e.building).copied();
        if let Some(was) = was {
            let pos = [e.leaf_mid[0] as f32, (e.sill + 1.0) as f32, e.leaf_mid[1] as f32];
            for (opening, start) in rests(f64::from(was), f64::from(open as f32)) {
                push(&mut s, Move { building: e.building, part: "front_door".into(), placement: None, drives: vec![], motion: "door", opening, start, pos });
            }
        }
        front.insert(e.building, open as f32);
    }
    s.front = front;
}

/// The houses with a plan in play round the player, and the effects on in them.
pub fn scene(round: &[(Arc<KitEntry>, f64)], hi: Option<&HouseInteraction>) {
    let mut s = shared();
    let houses: Vec<Arc<KitEntry>> = round.iter().filter(|(e, metres)| *metres < HEARD_M && e.interior.plan_pose.is_some()).map(|(e, _)| e.clone()).collect();
    let mut effects = vec![];
    for e in &houses {
        let (Some(hi), Some(plan), Some(pose)) = (hi, plan_of(e), &e.interior.plan_pose) else { continue };
        for spec in &plan.parts {
            for name in spec.drives.iter().filter_map(|d| d.strip_prefix("effect:")) {
                if !hi.effect_on(e.building, name) || effects.iter().any(|x: &(u32, String, [f32; 3])| x.0 == e.building && x.1 == name) {
                    continue;
                }
                // the handle in its item's frame, or in the plan
                let item = spec.placement.as_ref().and_then(|id| plan.placements.iter().find(|p| p.id == *id));
                let (level, at) = item.map_or((spec.level, spec.handle), |p| (p.level, p.frame().apply(spec.handle)));
                effects.push((e.building, name.to_string(), pose.to_world(level, at).map(|v| v as f32)));
            }
        }
    }
    s.parts.retain(|(b, _), _| houses.iter().any(|e| e.building == *b));
    s.houses = houses;
    s.effects = effects;
}

/// The clips to add to the bank when a `fixed` plan is in play: the house pack
/// (`public/assets/sounds/house`), and its list of clips the sound bank already has.
/// Without the folder there is none, and the house's items are silent.
pub fn sound_sets(repo: &Path) -> Vec<(Manifest, PathBuf)> {
    let asked = eo_kit::house_plans::asked_plan();
    if eo_kit::house_plans::fixed_in_play(eo_kit::house_plans::all(), asked.as_deref()).is_empty() {
        return vec![];
    }
    let dir = repo.join("public").join("assets").join("sounds").join("house");
    let mut out = vec![];
    for (file, root) in [("house-sounds.json", Some(dir.clone())), ("house-sounds-bank.json", Bank::root_from_env())] {
        let (Some(root), Ok(text)) = (root, std::fs::read_to_string(dir.join(file))) else { continue };
        match serde_json::from_str::<Manifest>(&text) {
            Ok(m) => out.push((m, root)),
            Err(e) => eprintln!("audio: {file}: {e}"),
        }
    }
    out
}

/// The room at (s, w) on the storey `y` stands on: its floor.
fn floor_under(rooms: &[PlanRoom], s: f64, w: f64, y: f64) -> Option<Surface> {
    let away = |r: &PlanRoom| (r.rect[0] - s).max(s - r.rect[1]).max(0.0).hypot((r.rect[2] - w).max(w - r.rect[3]).max(0.0));
    rooms
        .iter()
        .filter(|r| r.floor_y <= y + 0.4 && y < r.floor_y + 3.2 && away(r) <= DOORWAY_M)
        // the highest storey under the feet, then the nearest room
        .max_by(|a, b| a.floor_y.total_cmp(&b.floor_y).then(away(b).total_cmp(&away(a))))
        .map(|r| match r.floor_mat {
            FloorMaterial::OakHardwood | FloorMaterial::FirHardwood => Surface::Wood,
            FloorMaterial::CeramicTile | FloorMaterial::KitchenTile | FloorMaterial::QuarryTile => Surface::Tile,
            FloorMaterial::SealedConcrete => Surface::Concrete,
        })
}

/// The plan's outdoor area `p` stands in: its id and the face it is measured from.
fn area_at(e: &KitEntry, p: DVec3) -> Option<(&'static str, Face)> {
    let (plan, pose) = (plan_of(e)?, e.interior.plan_pose.as_ref()?);
    let b = pose.basis;
    let depth = e.ring.iter().map(|q| -((q[0] - b.origin[0]) * b.n[0] + (q[1] - b.origin[1]) * b.n[1])).fold(0.0, f64::max);
    let q = pose.to_plan(0, p.to_array());
    let area = plan.areas.iter().find(|a| {
        let out = a.out(depth, q[1]);
        q[2].abs() < 6.0 && q[0] >= a.rect[0] && q[0] <= a.rect[2] && out >= a.rect[1] && out <= a.rect[3]
    })?;
    Some((area.id.as_str(), area.from))
}

fn within(e: &KitEntry, p: DVec3) -> bool {
    let low = e.interior.floors.first().map_or(e.sill, |f| f.0.min(e.sill)) - 0.5;
    let high = e.interior.floors.last().map_or(e.sill, |f| f.0) + 3.5;
    p.y > low && p.y < high && point_in_ring(p.x, p.z, &e.ring)
}

/// The ground under `feet`: a room's floor, an outdoor area's ground, else `probe`.
pub fn surface(feet: DVec3, probe: Surface) -> Surface {
    let s = shared();
    for e in &s.houses {
        if point_in_ring(feet.x, feet.z, &e.ring) {
            let b = e.door.basis;
            let (dx, dz) = (feet.x - b.origin[0], feet.z - b.origin[1]);
            let here = floor_under(&e.interior.rooms, dx * b.u[0] + dz * b.u[1], dx * b.n[0] + dz * b.n[1], feet.y);
            return here.unwrap_or(probe);
        }
    }
    for e in &s.houses {
        // a way out's steps are not the ground
        let on_step = e.interior.exits.iter().flat_map(|x| &x.steps).any(|b| {
            let (dx, dz) = (feet.x - b.basis.origin[0], feet.z - b.basis.origin[1]);
            let (u, n) = (dx * b.basis.u[0] + dz * b.basis.u[1], dx * b.basis.n[0] + dz * b.basis.n[1]);
            u > b.s0 && u < b.s1 && n > b.w0 && n < b.w1
        });
        if !on_step
            && let Some((id, _)) = area_at(e, feet)
            && let Some(ground) = rules().areas.get(id).and_then(|a| house::surface_named(a))
        {
            return ground;
        }
    }
    probe
}

/// What this frame hears, for a listener at `ear`.
fn hear(s: &mut Shared, ear: DVec3, threshold_m: f64) -> Scene {
    let mut out = Scene::default();
    let inside = s.houses.iter().find(|e| within(e, ear)).cloned();
    let open_of = |s: &Shared, e: &KitEntry| {
        let front = s.front.get(&e.building).copied().unwrap_or(0.0);
        e.interior.exits.iter().filter_map(|x| s.parts.get(&(e.building, x.part.clone()))).copied().fold(front, f32::max)
    };
    let near = |e: &&Arc<KitEntry>| (e.mouth[0] - ear.x).hypot(e.mouth[1] - ear.z);
    if let Some(e) = inside.as_ref().or_else(|| s.houses.iter().min_by(|a, b| near(a).total_cmp(&near(b)))) {
        out.open = open_of(s, e);
    }
    if let Some(e) = &inside {
        // past the front leaf, inward
        let past = -((ear.x - e.leaf_mid[0]) * e.normal[0] + (ear.z - e.leaf_mid[1]) * e.normal[1]);
        out.indoors = (past / threshold_m.max(0.01)).clamp(0.0, 1.0) as f32;
    } else if s.houses.iter().any(|e| area_at(e, ear).is_some_and(|a| a.1 == Face::Back)) {
        out.yard = 1.0;
    }
    let rules = rules();
    // the house stood in, else any near one through its shell
    for e in s.houses.iter().filter(|e| inside.as_ref().is_none_or(|i| i.building == e.building)) {
        let (Some(plan), Some(pose)) = (plan_of(e), &e.interior.plan_pose) else { continue };
        for p in plan.placements.iter().filter(|p| p.state != "waiting") {
            let Some(item) = rules.items.get(p.asset.strip_prefix("items/").unwrap_or(&p.asset)) else { continue };
            let Some(role) = &item.steady else { continue };
            let mut pos = pose.to_world(p.level, p.at).map(|v| v as f32);
            pos[1] += item.height_m as f32;
            out.steady.push(Steady { key: key(e.building, &p.id), role: role.clone(), pos });
        }
        for (building, name, pos) in s.effects.iter().filter(|x| x.0 == e.building) {
            let Some(role) = rules.effects.get(name).and_then(|x| x.steady.as_ref()) else { continue };
            // one tap's two valves are one stream
            out.steady.push(Steady { key: key(*building, name), role: role.clone(), pos: *pos });
        }
    }
    for m in std::mem::take(&mut s.moves) {
        let Some(e) = s.houses.iter().find(|e| e.building == m.building) else { continue };
        let asset = m.placement.as_ref().and_then(|id| plan_of(e)?.placements.iter().find(|p| p.id == *id));
        let asset = asset.map(|p| p.asset.strip_prefix("items/").unwrap_or(&p.asset));
        let thing = key(m.building, m.placement.as_deref().unwrap_or(&m.part));
        for role in rules.part(m.motion, asset, m.opening, m.start) {
            out.shots.push(Shot { key: thing, role: role.clone(), pos: m.pos });
        }
        if m.opening && m.start {
            for role in m.drives.iter().filter_map(|d| rules.effects.get(d.strip_prefix("effect:")?)?.once.as_ref()) {
                out.shots.push(Shot { key: thing, role: role.clone(), pos: m.pos });
            }
        }
    }
    out
}

/// The audio side's state (`AudioRuntime` holds one).
#[derive(Default)]
pub struct HouseSounds {
    audio: HouseAudio,
    settings: Settings,
    tuned: Option<u64>,
    /// A house is near, or the mix is still coming back from one.
    on: bool,
}

impl HouseSounds {
    /// The settings as the running game has them, read again only after an edit.
    fn tune(&mut self) {
        let at = scoped_revision();
        if self.tuned == Some(at) {
            return;
        }
        self.tuned = Some(at);
        let Ok(mut s) = crate::scoped_settings::store() else { return };
        s.set_drawn(house::RECORD);
        // without the record in the table the built-in numbers stand
        if let Ok(v) = Settings::of(&s) {
            self.settings = v;
        }
    }

    /// Once a frame, before the director's. `ear` is the listener.
    pub fn frame(&mut self, engine: &mut Engine, director: &mut Director, ear: [f32; 3], dt: f32) {
        let near = !shared().houses.is_empty();
        if !near && !self.on {
            return;
        }
        self.tune();
        let scene = hear(&mut shared(), glam::Vec3::from(ear).as_dvec3(), f64::from(self.settings.threshold_m));
        self.audio.frame(engine, director, rules(), &self.settings, dt, &scene);
        self.on = near || self.audio.steady() > 0 || director.street != Default::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn room(rect: [f64; 4], floor_y: f64, floor_mat: FloorMaterial) -> PlanRoom {
        PlanRoom { storey: 0, id: "r".into(), kind: "r".into(), rect, floor_y, ceiling_y: floor_y + 2.6, floor_mat, wall_rgb: 0, ceiling_rgb: 0, trim_rgb: 0, trim_height_m: 0.0 }
    }

    #[test]
    fn the_floor_is_the_room_underfoot() {
        let rooms = [
            room([0.0, 4.0, 0.0, 4.0], 0.0, FloorMaterial::SealedConcrete),
            room([0.0, 2.0, 0.0, 4.0], 2.6, FloorMaterial::OakHardwood),
            room([2.1, 4.0, 0.0, 4.0], 2.6, FloorMaterial::CeramicTile),
        ];
        assert_eq!(floor_under(&rooms, 1.0, 1.0, 0.05), Some(Surface::Concrete));
        assert_eq!(floor_under(&rooms, 1.0, 1.0, 2.62), Some(Surface::Wood));
        assert_eq!(floor_under(&rooms, 3.0, 1.0, 2.62), Some(Surface::Tile));
        // in the partition's doorway, the nearer room
        assert_eq!(floor_under(&rooms, 2.08, 1.0, 2.62), Some(Surface::Tile));
        assert_eq!(floor_under(&rooms, 9.0, 1.0, 2.62), None);
    }

    #[test]
    fn a_movement_sounds_where_it_leaves_and_reaches_a_rest() {
        let got = |a, b| rests(a, b).collect::<Vec<_>>();
        assert_eq!(got(0.0, 0.1), [(true, true)]);
        assert_eq!(got(0.4, 0.5), []);
        assert_eq!(got(0.9, 1.0), [(true, false)]);
        assert_eq!(got(1.0, 0.9), [(false, true)]);
        assert_eq!(got(0.1, 0.0), [(false, false)]);
        assert_eq!(got(0.0, 0.0), []);
        assert_eq!(got(0.0, 1.0), [(true, true), (true, false)]);
    }

    #[test]
    fn with_no_house_the_ground_is_the_probes_and_nothing_is_heard() {
        // no other test fills the houses
        assert_eq!(surface(DVec3::ZERO, Surface::Asphalt), Surface::Asphalt);
        let heard = hear(&mut Shared::default(), DVec3::ZERO, 1.0);
        assert!(heard.indoors == 0.0 && heard.yard == 0.0 && heard.steady.is_empty() && heard.shots.is_empty());
    }
}
