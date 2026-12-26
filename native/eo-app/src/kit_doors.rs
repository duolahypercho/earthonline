//! (`--enterable-houses`, `--play`) Walking into the kit's houses. A house
//! whose entry the player comes near is opened: its footprint prism is set
//! aside for the shell eo-render `enterable::kit_entry` builds from its plan
//! (walls open across the entry recess, the recess and its steps, the floor
//! inside at the door's sill), with its front door's leaf a box. Walking up to
//! the leaf swings it in (0.45 s, a quarter turn about its hinge, as the
//! Beaver Street door swings), its drawn vertices turned with it
//! (`KitRuntime::door_span`), and the player plays the door clip. A house the
//! player has left far behind is closed again (its door shut, its prism back).

use eo_kit::house_plans::Moved;
use eo_player::world::{BoxPose, CollisionWorld, MovableBox};
use eo_render::enterable::KitEntry;
use eo_render::kit::KitRuntime;
use eo_render::scene::Vertex;
use glam::{DQuat, DVec3, Quat, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// A house opens when its entry's mouth is this near the player (m)...
pub(crate) const OPEN_M: f64 = 9.0;
/// ...and closes when it is this far and the player is not inside it (m).
const CLOSE_M: f64 = 18.0;
/// Houses whose outline's middle is this near are looked at (m).
const LOOK_M: f64 = 24.0;
/// The leaf starts to swing when the player's feet come this near its middle
/// in plan (m: a capsule's radius and a step) and within this of its sill in height.
const TOUCH_M: f64 = 1.0;
/// From inside, where the leaf swings to, it starts this far off, clear of its sweep.
const TOUCH_INSIDE_M: f64 = 1.35;
const TOUCH_RISE_M: f64 = 0.9;
/// This near a door of an open house the camera is as close to walls as indoors (m).
const DOORWAY_M: f64 = 2.5;
/// A leaf shut by hand opens by itself again once the player has been this far from it (m).
const AWAY_M: f64 = 2.4;
/// The swing's length (s), as the Beaver Street door's.
const SWING_S: f64 = 0.45;
/// The body is in a room once its feet are this far past the leaf's plane (m:
/// through the doorway), and up to this far over the top floor (m: a storey).
const ROOM_PAST_LEAF_M: f64 = 0.3;
const ROOM_ABOVE_TOP_FLOOR_M: f64 = 3.0;

struct OpenHouse {
    entry: Arc<KitEntry>,
    leaf: Option<MovableBox>,
    fraction: f64,
    opening: bool,
    /// the leaf waits for the body in its way
    blocked: bool,
    /// shut by hand: it stays shut until the player has stepped away from it
    held_shut: bool,
    /// (`--walk-in-shops`) held open by name (`set_front_door_open`): a shop's closer leaves it
    held_open: bool,
    /// (`--walk-in-shops`) a shop closed for the day, and the player outside it: only from inside
    /// does its door still open
    locked: bool,
    /// Admission policy for each resident, independent of where the player is.
    shop_shut: bool,
    resident: Option<eo_sim::interaction::DoorRequest>,
    /// the kit's door generation the leaf was last written for (None: never)
    written: Option<u64>,
    dirty: bool,
}

#[derive(Default)]
pub struct KitDoors {
    entries: HashMap<u32, Option<Arc<KitEntry>>>,
    open: HashMap<u32, OpenHouse>,
    /// Houses just closed whose leaf is still drawn open (shut at the next upload).
    closing: Vec<OpenHouse>,
    /// Optional per-building extra barrier triangles (e.g., placed interior furniture solids).
    extra_barriers: HashMap<u32, Vec<[[f64; 3]; 3]>>,
    /// Buildings whose front door stays closed until explicitly toggled (click / `E` / script).
    manual_only: std::collections::HashSet<u32>,
    /// Every house's front door stays closed until it is asked for by name, also one whose house
    /// opens this frame (a scripted walker's pictures). A shop's door keeps its closer.
    pub only_by_name: bool,
    /// The door clip to play this frame (a leaf started to swing).
    pub started: bool,
    /// The way (unit, level) the player should step back from a front door it is waiting on.
    pub give_way: Option<DVec3>,
    /// The exit leaves' moves (building, part, its own frame, the move in it), from the part states.
    exit_moves: Vec<(u32, String, Moved, Moved)>,
    /// (`--walk-in-shops`) Shops planned since they were last asked for (`take_shops`), and the
    /// people round the player, for whom a shop's door opens too.
    new_shops: Vec<Arc<KitEntry>>,
    pub walkers: Vec<DVec3>,
    /// The plans' items, solid while their house is open.
    pub items: Option<Arc<crate::house_items::HouseItems>>,
}

/// Whether the closer wants the leaf open. Physical sweep obstruction is
/// checked separately before advancing the actual angle or collision box.
fn shop_target(
    manual: Option<bool>,
    shut: bool,
    player_touch: bool,
    resident: Option<eo_sim::interaction::DoorRequest>,
    near: bool,
    already_open: bool,
) -> bool {
    if let Some(open) = manual {
        return open;
    }
    if player_touch || (already_open && near) {
        return true;
    }
    resident.map_or(!shut && near, |r| r.open && (!shut || r.staff || r.egress))
}

fn angle(fraction: f64) -> f64 {
    fraction * fraction * (3.0 - 2.0 * fraction) * std::f64::consts::FRAC_PI_2
}

pub(crate) fn inside(ring: &[[f64; 2]], x: f64, z: f64) -> bool {
    eo_player::world::point_in_ring(x, z, ring)
}

/// How far `feet` are from the house's nearest way in: the front mouth or an exit.
pub(crate) fn door_distance(e: &KitEntry, feet: DVec3) -> f64 {
    let front = (e.mouth[0] - feet.x).hypot(e.mouth[1] - feet.z);
    e.interior.exits.iter().map(|x| (x.basis.origin[0] - feet.x).hypot(x.basis.origin[1] - feet.z)).fold(front, f64::min)
}

/// Metres from `feet` to the wall from `a` to `b`, across the ground.
fn off_edge(a: [f64; 2], b: [f64; 2], feet: DVec3) -> f64 {
    let (d, q) = ([b[0] - a[0], b[1] - a[1]], [feet.x - a[0], feet.z - a[1]]);
    let t = ((q[0] * d[0] + q[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-9)).clamp(0.0, 1.0);
    (q[0] - d[0] * t).hypot(q[1] - d[1] * t)
}

/// New house entries planned in one `KitDoors::update` at most.
const ENTRIES_PER_FRAME: usize = 1;

impl KitDoors {
    /// Sample exact physical visual stair tread heights around `feet` along `facing_yaw`
    /// (`[-2, -1, 0, +1, +2]` treads) across open houses for millimeter-accurate foot locking.
    pub fn stair_tread_frame(&self, feet: DVec3, facing_yaw: f64) -> Option<eo_agents::player_rig::StairTreadFrame> {
        let fwd = DVec3::new(facing_yaw.sin(), 0.0, facing_yaw.cos());
        let mut hit = None;
        for h in self.open.values() {
            for off in [0.0, 0.26, -0.26, 0.52] {
                let p = feet + fwd * off;
                if let Some(s) = h.entry.stair_tread_at(p.x, p.z, feet.y) {
                    hit = Some((&h.entry, s));
                    break;
                }
            }
            if hit.is_some() {
                break;
            }
        }
        let (entry, sample) = hit?;
        let td = sample.tread_depth.clamp(0.22, 0.34);
        let mut tread_y = [None; 5];
        for (slot, k) in (-2..=2).enumerate() {
            let p = feet + fwd * (k as f64 * td);
            if let Some(s) = entry.stair_tread_at(p.x, p.z, feet.y) {
                tread_y[slot] = Some(s.tread_y as f32);
            }
        }
        Some(eo_agents::player_rig::StairTreadFrame {
            tread_depth: td as f32,
            riser_height: sample.riser_h as f32,
            tread_y,
        })
    }

    /// Register additional solid barrier boxes (such as furnished interior pieces) for building `b`.
    pub fn set_extra_boxes(&mut self, building: u32, boxes: &[eo_player::solids::SolidBox]) {
        self.extra_barriers.insert(building, box_tris(boxes));
    }
}

/// The walls and tops of `boxes` as barrier triangles.
fn box_tris(boxes: &[eo_player::solids::SolidBox]) -> Vec<[[f64; 3]; 3]> {
    let mut tris = Vec::with_capacity(boxes.len() * 12);
    for bx in boxes {
        let rot = DQuat::from_rotation_y(bx.yaw);
        let c = DVec3::from_array(bx.center);
        let h = DVec3::from_array(bx.half);
        let corner = |sx: f64, sy: f64, sz: f64| -> [f64; 3] {
            (c + rot * DVec3::new(h.x * sx, h.y * sy, h.z * sz)).to_array()
        };
        let v = [
            corner(-1.0, -1.0, -1.0),
            corner(1.0, -1.0, -1.0),
            corner(1.0, -1.0, 1.0),
            corner(-1.0, -1.0, 1.0),
            corner(-1.0, 1.0, -1.0),
            corner(1.0, 1.0, -1.0),
            corner(1.0, 1.0, 1.0),
            corner(-1.0, 1.0, 1.0),
        ];
        for [a, b, c, d] in [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]] {
            tris.push([v[a], v[b], v[c]]);
            tris.push([v[a], v[c], v[d]]);
        }
    }
    tris
}

impl KitDoors {
    /// Prevent proximity auto-open on `building`'s front door so it remains closed until clicked
    /// or toggled via `toggle_front_door` / `set_front_door_open`.
    pub fn set_manual_only(&mut self, building: u32, manual: bool) {
        if manual {
            self.manual_only.insert(building);
        } else {
            self.manual_only.remove(&building);
        }
    }

    /// Explicitly command `building`'s front door open (`true`) or closed (`false`).
    /// Returns `true` if the target state changed.
    pub fn set_front_door_open(&mut self, building: u32, open: bool) -> bool {
        let Some(h) = self.open.get_mut(&building) else {
            return false;
        };
        h.held_open = open;
        if open {
            h.held_shut = false;
        }
        if h.opening == open {
            return false;
        }
        h.opening = open;
        h.dirty = true;
        if open {
            self.started = true;
        }
        true
    }

    /// Toggle `building`'s front door between open and closed. Returns the new target state.
    pub fn toggle_front_door(&mut self, building: u32) -> Option<bool> {
        let h = self.open.get_mut(&building)?;
        if !h.opening && h.locked {
            return Some(false);
        }
        h.opening = !h.opening;
        h.held_shut = !h.opening;
        h.held_open &= h.opening;
        h.dirty = true;
        if h.opening {
            self.started = true;
        }
        Some(h.opening)
    }

    /// Current front-door state for `building`: `(signed_angle_rad, target_open, is_moving)`.
    pub fn front_door_state(&self, building: u32) -> Option<(f64, bool, bool)> {
        let h = self.open.get(&building)?;
        let a = angle(h.fraction) * h.entry.swing;
        let moving = (h.opening && h.fraction < 1.0) || (!h.opening && h.fraction > 0.0);
        Some((a, h.opening, moving))
    }

    /// Whether `building`'s enterable shell is currently open in the collision world.
    pub fn is_house_open(&self, building: u32) -> bool {
        self.open.contains_key(&building)
    }

    /// The open houses' entries, by building.
    pub fn open_entries(&self) -> Vec<Arc<KitEntry>> {
        let mut all: Vec<Arc<KitEntry>> = self.open.keys().filter_map(|b| self.entries.get(b).cloned().flatten()).collect();
        all.sort_by_key(|e| e.building);
        all
    }

    /// The houses near `feet`: open the near ones' shells, close the far ones,
    /// swing a leaf the player walks up to and advance the ones swinging.
    /// Resolve the same planned entry used for walking and collision. An observer
    /// can load its interior without making a nearby pedestrian open the door.
    pub(crate) fn observer_entry(&mut self, kit:&KitRuntime, building:u32)->Option<Arc<KitEntry>> {
        if let Some(e)=self.entries.get(&building){return e.clone()}
        let kc=kit.kit_city()?;
        let sw=kit.set.streets.as_ref()?;
        let e=self.items.as_ref().and_then(|i|i.entry(building))
            .unwrap_or_else(||eo_render::enterable::kit_entry(&kc,sw,building).map(Arc::new));
        self.new_shops.extend(e.iter().filter(|e|crate::shops::is_shop(e)).cloned());
        self.entries.insert(building,e.clone());
        e
    }

    pub fn update(&mut self, dt: f64, feet: DVec3, cw: &mut CollisionWorld, kit: &KitRuntime) {
        self.update_observed(dt,feet,cw,kit,None);
    }

    pub(crate) fn update_observed(&mut self, dt:f64, feet:DVec3, cw:&mut CollisionWorld, kit:&KitRuntime, observer:Option<DVec3>) {
        self.started = false;
        let (Some(kc), Some(sw)) = (kit.kit_city(), kit.set.streets.clone()) else { return };
        // the houses round the player (kit tiles of 128 m), their entries planned once
        let mut near: Vec<Arc<KitEntry>> = vec![];
        // at most one house's entry planned a frame (a template's fit is ~1.5 ms; a block coming
        // into range would plan a dozen in one frame): the rest wait for the frames after
        let mut planned_now = 0;
        for feet in std::iter::once(feet).chain(observer) {
            let (tx, tz) = ((feet.x / eo_render::kit::KIT_TILE_M).floor() as i32, (feet.z / eo_render::kit::KIT_TILE_M).floor() as i32);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let Some(&t) = kit.set.tile_of_key.get(&(tx + dx, tz + dz)) else { continue };
                    for &b in &kit.set.tiles[t as usize].buildings {
                        let poly = &kc.records[b as usize].polygon;
                        if poly.is_empty() {
                            continue;
                        }
                        let n = poly.len() as f64;
                        let (cx, cz) = poly.iter().fold((0.0, 0.0), |a, p| (a.0 + p.x / n, a.1 + p.z / n));
                        // a deep building's middle can be far from the door the player stands at
                        let by_wall = || poly.iter().zip(poly.iter().cycle().skip(1)).any(|(a, b)| off_edge([a.x, a.z], [b.x, b.z], feet) <= OPEN_M);
                        if (cx - feet.x).hypot(cz - feet.z) > LOOK_M && !by_wall() {
                            continue;
                        }
                        if let Some(e) = self.items.as_ref().filter(|_| !self.entries.contains_key(&b)).and_then(|i| i.entry(b)) {
                            self.new_shops.extend(e.iter().filter(|e| crate::shops::is_shop(e)).cloned());
                            self.entries.insert(b, e);
                        }
                        if !self.entries.contains_key(&b) {
                            if planned_now >= ENTRIES_PER_FRAME {
                                continue;
                            }
                            planned_now += 1;
                            let e = eo_render::enterable::kit_entry(&kc, &sw, b).map(Arc::new);
                            self.new_shops.extend(e.iter().filter(|e| crate::shops::is_shop(e)).cloned());
                            self.entries.insert(b, e);
                        }
                        if let Some(Some(e)) = self.entries.get(&b) {
                            near.push(e.clone());
                        }
                    }
                }
            }
        }
        for e in near {
            let d = door_distance(&e, feet).min(observer.map_or(f64::INFINITY, |p| door_distance(&e,p)));
            if d <= OPEN_M && !self.open.contains_key(&e.building) {
                let mut barrier = e.barrier.clone();
                if let Some(extra) = self.extra_barriers.get(&e.building) {
                    barrier.extend_from_slice(extra);
                }
                if let (Some(items), Some(id), Some(pose)) = (&self.items, e.interior.template, &e.interior.plan_pose)
                    && eo_render::enterable::furnished_building() != Some(e.building)
                    && let Some(plan) = items.plan(id)
                {
                    barrier.extend(box_tris(&items.walking_colliders(plan, &e.id, pose)));
                }
                cw.open_building(e.building, &e.ring, &e.walk, &barrier);
                let leaf = MovableBox::new(cw, DVec3::from_array(e.leaf_half), DVec3::from_array(e.leaf_centre), e.leaf_yaw);
                self.open.insert(e.building, OpenHouse { entry: e, leaf: Some(leaf), fraction: 0.0, opening: false, blocked: false, held_shut: false, held_open: false, locked: false, shop_shut: false, resident: None, written: None, dirty: false });
            }
        }
        // close the houses left behind (the player outside them)
        let far: Vec<u32> = self
            .open
            .iter()
            .filter(|(_, h)| door_distance(&h.entry, feet) > CLOSE_M && !inside(&h.entry.ring, feet.x, feet.z)
                && observer.is_none_or(|p|door_distance(&h.entry,p)>CLOSE_M && !inside(&h.entry.ring,p.x,p.z)))
            .map(|(&b, _)| b)
            .collect();
        for b in far {
            if let Some(mut h) = self.open.remove(&b) {
                if let Some(leaf) = h.leaf.take() {
                    leaf.remove(cw);
                }
                cw.close_building(b);
                let swung = self.exit_moves.iter().any(|m| m.0 == b);
                self.exit_moves.retain(|m| m.0 != b);
                if h.fraction > 0.0 || swung {
                    // shut, drawn closed again
                    h.fraction = 0.0;
                    h.dirty = true;
                    self.closing.push(h);
                }
            }
        }
        // the leaf the player walks up to swings in (unless manual-only); all swinging leaves advance
        let mut started = false;
        self.give_way = None;
        for h in self.open.values_mut() {
            let e = &h.entry;
            h.held_shut &= (e.leaf_mid[0] - feet.x).hypot(e.leaf_mid[1] - feet.z) < AWAY_M;
            let shop = crate::shops::is_shop(e);
            h.shop_shut = shop && crate::shops::shut(&e.id);
            h.locked = h.shop_shut && depth_inside(e, feet) <= 0.0;
            if !h.opening && !h.held_shut && !h.locked && !self.only_by_name && !self.manual_only.contains(&e.building) {
                let reach = if depth_inside(e, feet) > 0.0 { TOUCH_INSIDE_M } else { TOUCH_M };
                let touch = (e.leaf_mid[0] - feet.x).hypot(e.leaf_mid[1] - feet.z) < reach && (feet.y - e.sill).abs() < TOUCH_RISE_M;
                if touch {
                    h.opening = true;
                    started = true;
                }
            }
            if shop {
                // a shop's door has a closer: open while somebody is at it, then shut
                let at = |p: &DVec3| (e.leaf_mid[0] - p.x).hypot(e.leaf_mid[1] - p.z) < TOUCH_M && (p.y - e.sill).abs() < TOUCH_RISE_M;
                // A resident must take the latch before a stationary door can
                // move. Once started, keep the leaf clear of the entire group.
                let near = self.walkers.iter().any(|p| {
                    at(p) && (!h.shop_shut || depth_inside(e, *p) > 0.0)
                });
                let manual = if h.held_shut { Some(false) } else { h.held_open.then_some(true) };
                h.opening = shop_target(
                    manual, h.shop_shut, !h.locked && at(&feet), h.resident, near, h.fraction > 0.0,
                );
            }
            let by = if h.opening { dt } else { -dt } / SWING_S;
            let next = (h.fraction + by).clamp(0.0, 1.0);
            let pose = |f: f64| {
                let a = angle(f) * e.swing;
                let hinge = DVec3::from_array(e.hinge);
                let centre = hinge + DQuat::from_rotation_y(a) * (DVec3::from_array(e.leaf_centre) - hinge);
                BoxPose { centre, half: DVec3::from_array(e.leaf_half), yaw: e.leaf_yaw + a }
            };
            h.blocked = next != h.fraction && (pose(next).enters(&pose(h.fraction), feet)
                || h.resident.is_some() && self.walkers.iter().any(|&p| pose(next).enters(&pose(h.fraction), p)));
            if h.blocked && h.opening {
                self.give_way = Some(pose(h.fraction).away(feet));
            }
            if next != h.fraction && !h.blocked {
                h.fraction = next;
                if let Some(leaf) = &h.leaf {
                    let p = pose(next);
                    leaf.move_to(cw, p.centre, p.yaw);
                }
                h.dirty = true;
            }
        }
        self.started = started;
    }

    /// (`--walk-in-shops`) The shops planned since this was last asked.
    pub(crate) fn exchange_shop_doors(&mut self, mut update: impl FnMut(&str, eo_sim::interaction::DoorLeaf)
        -> Option<eo_sim::interaction::DoorRequest>) {
        for h in self.open.values_mut() {
            let e=&h.entry;
            if !crate::shops::is_shop(e) { continue; }
            let (leaf, point) = Self::leaf_pose(e, h.fraction);
            let (_, rest) = Self::leaf_pose(e, 0.);
            let normal = DQuat::from_rotation_y(leaf.yaw) * DVec3::Z;
            let (_, swung) = Self::leaf_pose(e, 1.);
            let out=e.door.basis.n;
            let pulls_out=(swung.x-rest.x)*out[0]+(swung.z-rest.z)*out[1]>0.;
            let clearance = 2. * leaf.half.x * (1. - angle(h.fraction).cos()) - leaf.half.z;
            h.resident = update(&e.id, eo_sim::interaction::DoorLeaf {
                latch:point.to_array(), closed_latch:rest.to_array(), normal:normal.to_array(),
                pulls_out, clearance:clearance.max(0.), locked:h.shop_shut || h.held_shut, blocked:h.blocked,
            });
        }
    }

    pub fn take_shops(&mut self) -> Vec<Arc<KitEntry>> {
        std::mem::take(&mut self.new_shops)
    }

    /// Whether `feet` stand in a room of an open house: inside its outline,
    /// past its front door's leaf (not in the entry recess nor on its steps)
    /// and on a floor inside (the player's camera is the eye there, as in the
    /// hand-built houses: a boom has no room between a room's walls).
    pub fn room_at(&self, feet: DVec3) -> bool {
        self.open.values().any(|h| {
            let e = &h.entry;
            // from the lowest floor inside (a garage under the entry storey) to a storey over the top one
            let bottom = e.interior.floors.first().map_or(e.sill, |f| f.0.min(e.sill)) - 0.5;
            let top = e.interior.floors.last().map_or(e.sill, |f| f.0) + ROOM_ABOVE_TOP_FLOOR_M;
            inside(&e.ring, feet.x, feet.z) && depth_inside(e, feet) > ROOM_PAST_LEAF_M && feet.y > bottom && feet.y < top
        })
    }

    /// Whether `feet` stand in an open house or at one of its doors: the walls are close there.
    pub fn close_quarters(&self, feet: DVec3) -> bool {
        self.open.values().any(|h| inside(&h.entry.ring, feet.x, feet.z) || door_distance(&h.entry, feet) < DOORWAY_M)
    }

    /// Whether a leaf is swinging now (the player waits for it, playing the door clip).
    pub fn swinging(&self) -> bool {
        self.open.values().any(|h| h.opening && !h.blocked && h.fraction < 1.0)
    }

    /// Whether any front leaf is on its way, open or shut.
    pub fn moving(&self) -> bool {
        self.open.values().any(|h| !h.blocked && h.fraction != if h.opening { 1.0 } else { 0.0 })
    }

    /// An open house's front leaf where it now stands, its handle, and whether it is open or opening.
    pub fn front_leaf(&self, building: u32) -> Option<(BoxPose, DVec3, bool)> {
        let h = self.open.get(&building)?;
        let (pose, point) = Self::leaf_pose(&h.entry, h.fraction);
        Some((pose, point, h.opening))
    }

    fn leaf_pose(e: &KitEntry, fraction: f64) -> (BoxPose, DVec3) {
        let hinge = DVec3::from_array(e.hinge);
        let turn = DQuat::from_rotation_y(angle(fraction) * e.swing);
        let arm = turn * (DVec3::from_array(e.leaf_centre) - hinge);
        let pose = BoxPose { centre: hinge + arm, half: DVec3::from_array(e.leaf_half), yaw: e.leaf_yaw + angle(fraction) * e.swing };
        // by the free edge, a metre up
        let free = hinge + DVec3::new(arm.x, 0.0, arm.z) * 1.85;
        (pose, DVec3::new(free.x, e.sill + 1.0, free.z))
    }

    /// The buildings whose front door stands open.
    pub fn open_fronts(&self) -> Vec<u32> {
        self.open.iter().filter(|(_, h)| h.fraction > 0.0).map(|(&b, _)| b).collect()
    }

    pub fn set_exit_moves(&mut self, moves: Vec<(u32, String, Moved, Moved)>) {
        if moves != self.exit_moves {
            for h in self.open.values_mut().filter(|h| moves.iter().any(|m| m.0 == h.entry.building)) {
                h.dirty = true;
            }
            self.exit_moves = moves;
        }
    }

    /// Write the swung leaves' vertices (and a leaf again after its pack reloaded).
    pub fn upload(&mut self, kit: &KitRuntime, renderer: &eo_render::Renderer, queue: &eo_render::wgpu::Queue) {
        let generation = kit.door_generation;
        for h in self.open.values_mut().chain(self.closing.iter_mut()) {
            if h.fraction == 0.0 && h.written.is_none() && !h.dirty {
                continue;
            }
            if !h.dirty && h.written == Some(generation) {
                continue;
            }
            let Some(span) = kit.door_span(h.entry.building) else {
                h.written = None;
                continue;
            };
            let a = (angle(h.fraction) * h.entry.swing) as f32;
            let rotation = Quat::from_rotation_y(a);
            let pivot = DVec3::from_array(h.entry.hinge).as_vec3();
            let exits: Vec<_> = h
                .entry
                .interior
                .exits
                .iter()
                .filter_map(|x| {
                    let m = self.exit_moves.iter().find(|m| m.0 == h.entry.building && m.1 == x.part)?;
                    Some((x, m.2, m.3))
                })
                .collect();
            let live: Vec<Vertex> = span
                .closed
                .iter()
                .map(|rest| {
                    let mut v = *rest;
                    let at = DVec3::from_array(rest.pos.map(f64::from));
                    // an exit's leaf shares the door's vertex range and moves by its own part
                    if let (Some(pose), Some(x)) = (&h.entry.interior.plan_pose, h.entry.interior.exits.iter().find(|x| x.holds_leaf(at.to_array()))) {
                        if let Some(&(_, placed, moved)) = exits.iter().find(|m| m.0.part == x.part) {
                            let go = |q: DVec3| {
                                let p = placed.apply(moved.apply(placed.undo(pose.to_plan(x.level, q.to_array()))));
                                DVec3::from_array(pose.to_world(x.level, p))
                            };
                            let n = eo_assets::glb::unpack_normal(rest.normal);
                            let turned = (go(at + n.as_dvec3()) - go(at)).as_vec3().normalize_or(n);
                            v.pos = go(at).as_vec3().to_array();
                            v.normal = (rest.normal & 0xff00_0000) | eo_assets::glb::pack_normal(turned);
                        }
                        return v;
                    }
                    if a != 0.0 {
                        v.pos = (pivot + rotation * (Vec3::from_array(rest.pos) - pivot)).to_array();
                        v.normal = (rest.normal & 0xff00_0000) | eo_assets::glb::pack_normal(rotation * eo_assets::glb::unpack_normal(rest.normal));
                    }
                    v
                })
                .collect();
            renderer.write_moved(queue, span.first as u32, &live);
            h.written = Some(generation);
            h.dirty = false;
        }
        self.closing.clear();
    }
}

/// The stucco row the walk-in path and its test enter: of the houses with a
/// stair porch within 60 m of the middle of 37th Avenue's block (Outer Sunset,
/// Noriega to Ortega), the one whose entry is nearest that middle.
pub fn walk_in_house(kc: &eo_kit::city::KitCity, city: &eo_data::City, sw: &eo_street::StreetWorld) -> Option<KitEntry> {
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    (0..kc.records.len())
        .filter(|&b| !kc.excluded.contains(&b) && kc.records[b].polygon.iter().all(|p| (p.x - cx).abs() < 60.0 && (p.z - cz).abs() < 60.0))
        .filter_map(|b| eo_render::enterable::kit_entry(kc, sw, b as u32))
        .filter(|e| e.sill - e.floor > 2.0)
        .min_by(|a, b| (a.mouth[0] - cx).hypot(a.mouth[1] - cz).total_cmp(&(b.mouth[0] - cx).hypot(b.mouth[1] - cz)))
}

/// Where the walk-in path starts (the walk, 4 m out from the recess's mouth,
/// on the leaf's line) and the yaw facing in (forward = (sin yaw, cos yaw)).
pub fn walk_in_start(e: &KitEntry) -> ([f64; 2], f64) {
    let d = &e.door;
    let mouth_w = (e.mouth[0] - d.basis.origin[0]) * d.basis.n[0] + (e.mouth[1] - d.basis.origin[1]) * d.basis.n[1];
    let (x, z) = d.basis.at((d.s0 + d.s1) / 2.0, mouth_w + 4.0);
    ([x, z], (-d.basis.n[0]).atan2(-d.basis.n[1]))
}

/// Planned interior walkthrough route: world `(x, z)` waypoints, optional living-room standing
/// showcase waypoint index & facing yaw, and destination storey floor `y`.
pub struct TourRoute {
    pub waypoints: Vec<[f64; 2]>,
    pub stand_index: Option<usize>,
    pub stand_yaw: f64,
    pub dest_y: f64,
}

/// The way from inside the door through the fitted rooms (living room first when present) and
/// down/up the interior flight to the next storey; world x, z waypoints and the destination floor y.
/// Falls back to a direct flight route for open-plan houses (`--no-house-plans`).
pub fn stair_route(e: &KitEntry) -> Option<(Vec<[f64; 2]>, f64)> {
    tour_route(e, &[]).map(|r| (r.waypoints, r.dest_y))
}

/// Obstacle-aware interior walkthrough route avoiding placed furniture solids and open interior
/// door leaves, with an open living-room standing pause spot so the player showcases standing
/// cleanly on the floor/rug.
pub fn tour_route(e: &KitEntry, obstacles: &[eo_player::solids::SolidBox]) -> Option<TourRoute> {
    if !e.interior.rooms.is_empty() && !e.interior.doors.is_empty() && !e.interior.flights.is_empty() {
        let mut all_obs: Vec<eo_player::solids::SolidBox> = Vec::with_capacity(obstacles.len() + e.interior.leaves.len());
        all_obs.extend_from_slice(obstacles);
        for leaf in &e.interior.leaves {
            let (cx, cz) = leaf.basis.at((leaf.s0 + leaf.s1) * 0.5, (leaf.w0 + leaf.w1) * 0.5);
            let yaw = (-leaf.basis.u[1]).atan2(leaf.basis.u[0]);
            all_obs.push(eo_player::solids::SolidBox {
                center: [cx, (leaf.y0 + leaf.y1) * 0.5, cz],
                half: [((leaf.s1 - leaf.s0).abs() * 0.5).max(0.05), ((leaf.y1 - leaf.y0).abs() * 0.5).max(0.5), ((leaf.w1 - leaf.w0).abs() * 0.5).max(0.05)],
                yaw,
                support: false,
            });
        }
        if let Some(routed) = templated_tour_route(e, &all_obs) {
            return Some(routed);
        }
    }
    let fl = &e.interior.floors;
    let k = fl.iter().position(|f| (f.0 - e.sill).abs() < 0.3)?;
    let flight_from = |j: usize| -> Option<([f64; 2], [f64; 2], [f64; 2])> {
        let mut flight: Vec<&eo_render::enterable::BasisBox> = e.interior.steps.iter().filter(|st| (st.y0 - fl[j].0).abs() < 1e-6).collect();
        flight.sort_by(|a, b| a.y1.total_cmp(&b.y1));
        let centre = |st: &eo_render::enterable::BasisBox| {
            let (x, z) = st.basis.at((st.s0 + st.s1) / 2.0, (st.w0 + st.w1) / 2.0);
            [x, z]
        };
        let (a, b) = (centre(flight.first()?), centre(flight.last()?));
        let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-6);
        Some((a, b, [(b[0] - a[0]) / l, (b[1] - a[1]) / l]))
    };
    if k + 1 < fl.len() {
        if let Some((a, b, u)) = flight_from(k) {
            return Some(TourRoute {
                waypoints: vec![[a[0] - u[0] * 0.7, a[1] - u[1] * 0.7], a, [b[0] + u[0], b[1] + u[1]]],
                stand_index: None,
                stand_yaw: 0.0,
                dest_y: fl[k + 1].0,
            });
        }
    }
    let (a, b, u) = flight_from(k.checked_sub(1)?)?;
    Some(TourRoute {
        waypoints: vec![[b[0] + u[0], b[1] + u[1]], b, a, [a[0] - u[0] * 0.8, a[1] - u[1] * 0.8]],
        stand_index: None,
        stand_yaw: 0.0,
        dest_y: fl[k - 1].0,
    })
}

fn obstacle_clearance(x: f64, z: f64, y: f64, obstacles: &[eo_player::solids::SolidBox]) -> f64 {
    let mut best = f64::INFINITY;
    for bx in obstacles {
        if (y + 0.85 - bx.center[1]).abs() > bx.half[1] + 0.90 {
            continue;
        }
        let dx = x - bx.center[0];
        let dz = z - bx.center[2];
        let c = bx.yaw.cos();
        let s = bx.yaw.sin();
        // World -> local box coordinates (inverse of rotation_y(yaw)).
        let lx = c * dx - s * dz;
        let lz = s * dx + c * dz;
        let ox = lx.abs() - bx.half[0];
        let oz = lz.abs() - bx.half[2];
        let d = if ox > 0.0 || oz > 0.0 {
            ox.max(0.0).hypot(oz.max(0.0))
        } else {
            ox.max(oz)
        };
        best = best.min(d);
    }
    best
}

fn segment_clear(a: [f64; 2], b: [f64; 2], y: f64, obstacles: &[eo_player::solids::SolidBox], pad: f64) -> bool {
    if obstacles.is_empty() {
        return true;
    }
    for k in 0..=12 {
        let t = k as f64 / 12.0;
        let x = a[0] + (b[0] - a[0]) * t;
        let z = a[1] + (b[1] - a[1]) * t;
        if obstacle_clearance(x, z, y, obstacles) < pad {
            return false;
        }
    }
    true
}

fn open_spot_in_room(
    r: [f64; 4],
    y: f64,
    pref_s: f64,
    pref_w: f64,
    bs: eo_kit::frame::Basis,
    obstacles: &[eo_player::solids::SolidBox],
) -> [f64; 2] {
    let margin = 0.52f64.min((r[1] - r[0]) * 0.35).min((r[3] - r[2]) * 0.35);
    let (s0, s1) = (r[0] + margin, r[1] - margin);
    let (w0, w1) = (r[2] + margin, r[3] - margin);
    let mut best_pt = {
        let (x, z) = bs.at((r[0] + r[1]) * 0.5, (r[2] + r[3]) * 0.5);
        [x, z]
    };
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..=8 {
        let s = s0 + (s1 - s0) * (i as f64 / 8.0);
        for j in 0..=8 {
            let w = w0 + (w1 - w0) * (j as f64 / 8.0);
            let (x, z) = bs.at(s, w);
            let clr = obstacle_clearance(x, z, y, obstacles);
            let dist_pref = (s - pref_s).hypot(w - pref_w);
            let score = if clr >= 0.56 {
                100.0 + clr.min(1.0) * 1.2 - dist_pref * 0.85
            } else {
                clr * 20.0 - dist_pref * 0.2
            };
            if score > best_score {
                best_score = score;
                best_pt = [x, z];
            }
        }
    }
    best_pt
}

fn route_within_room(
    waypoints: &mut Vec<[f64; 2]>,
    to: [f64; 2],
    r: [f64; 4],
    y: f64,
    bs: eo_kit::frame::Basis,
    obstacles: &[eo_player::solids::SolidBox],
) {
    let Some(&from) = waypoints.last() else {
        waypoints.push(to);
        return;
    };
    if obstacles.is_empty() || segment_clear(from, to, y, obstacles, 0.56) {
        waypoints.push(to);
        return;
    }
    // The narrow aisle behind a sofa can be only slightly wider than
    // the capsule. Allow the same 0.40 m clearance as the perimeter route.
    let m = 0.40f64.min((r[1] - r[0]) * 0.32).min((r[3] - r[2]) * 0.32);
    let (s0, s1, ms) = (r[0] + m, r[1] - m, (r[0] + r[1]) * 0.5);
    let (w0, w1, mw) = (r[2] + m, r[3] - m, (r[2] + r[3]) * 0.5);
    let to_xz = |s: f64, w: f64| {
        let (x, z) = bs.at(s, w);
        [x, z]
    };
    let mut cands = vec![
        to_xz(s0, w0),
        to_xz(s1, w0),
        to_xz(s0, w1),
        to_xz(s1, w1),
        to_xz(ms, w0),
        to_xz(ms, w1),
        to_xz(s0, mw),
        to_xz(s1, mw),
    ];
    // Furniture can block both the corners and the midpoint of a wall.
    // Fill in the gaps at sixths along each edge.
    for i in [1, 2, 4, 5] {
        let t = i as f64 / 6.0;
        let s = s0 + (s1 - s0) * t;
        let w = w0 + (w1 - w0) * t;
        cands.extend([to_xz(s, w0), to_xz(s, w1), to_xz(s0, w), to_xz(s1, w)]);
    }
    let dist = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    // 1-hop detour around coffee/dining table
    let mut best_1: Option<([f64; 2], f64)> = None;
    for pad in [0.50, 0.42] {
        for &mid in &cands {
            if segment_clear(from, mid, y, obstacles, pad) && segment_clear(mid, to, y, obstacles, pad) {
                let len = dist(from, mid) + dist(mid, to);
                if best_1.is_none_or(|b| len < b.1) {
                    best_1 = Some((mid, len));
                }
            }
        }
        if best_1.is_some() {
            break;
        }
    }
    if let Some((mid, _)) = best_1 {
        waypoints.push(mid);
        waypoints.push(to);
        return;
    }
    // 2-hop perimeter detour when passing diagonally across a furnished room
    let mut best_2: Option<([f64; 2], [f64; 2], f64)> = None;
    for &m1 in &cands {
        if !segment_clear(from, m1, y, obstacles, 0.40) {
            continue;
        }
        for &m2 in &cands {
            if segment_clear(m1, m2, y, obstacles, 0.40) && segment_clear(m2, to, y, obstacles, 0.40) {
                let len = dist(from, m1) + dist(m1, m2) + dist(m2, to);
                if best_2.is_none_or(|b| len < b.2) {
                    best_2 = Some((m1, m2, len));
                }
            }
        }
    }
    if let Some((m1, m2, _)) = best_2 {
        waypoints.push(m1);
        waypoints.push(m2);
    }
    waypoints.push(to);
}

/// Shortest-path doorway-graph route for templated houses (`--house-plans`):
/// Entry landing -> foyer -> living room (open standing showcase stop!) -> dining/hall -> interior flight -> other storey.
fn templated_tour_route(e: &KitEntry, obstacles: &[eo_player::solids::SolidBox]) -> Option<TourRoute> {
    use std::collections::{BTreeMap, VecDeque};
    const RADIUS: f64 = 0.42;
    let inner = &e.interior;
    let d = &e.door;
    let bs = d.basis;
    let w_leaf = (d.w0 + d.w1) * 0.5;
    let head = d.y1 + 0.2;
    let floors: Vec<f64> = inner.floors.iter().map(|f| f.0).collect();
    let in_recess = |s: f64, w: f64, k: usize| floors[k] < head && w > w_leaf - 0.05 && s > d.recess_s0 - 0.2 && s < d.recess_s1 + 0.2;
    type Node = (usize, String);
    let mut rooms: BTreeMap<Node, (String, [f64; 4])> = BTreeMap::new();
    for r in &inner.rooms {
        if r.kind == "stair" {
            continue;
        }
        let (ms, mw) = ((r.rect[0] + r.rect[1]) * 0.5, (r.rect[2] + r.rect[3]) * 0.5);
        let (x, z) = bs.at(ms, mw);
        if !in_recess(ms, mw, r.storey) && inside(&e.ring, x, z) {
            rooms.insert((r.storey, r.id.clone()), (r.kind.clone(), r.rect));
        }
    }
    let clamp = |key: &Node, s: f64, w: f64| -> (f64, f64) {
        let r = rooms[key].1;
        let (cs, cw) = ((r[0] + r[1]) * 0.5, (r[2] + r[3]) * 0.5);
        let (lo_s, hi_s) = if r[1] - r[0] > 2.0 * RADIUS { (r[0] + RADIUS, r[1] - RADIUS) } else { (cs, cs) };
        let (lo_w, hi_w) = if r[3] - r[2] > 2.0 * RADIUS { (r[2] + RADIUS, r[3] - RADIUS) } else { (cw, cw) };
        (s.clamp(lo_s, hi_s), w.clamp(lo_w, hi_w))
    };
    let to_xz = |s: f64, w: f64| -> [f64; 2] {
        let (x, z) = bs.at(s, w);
        [x, z]
    };
    let mut adj: BTreeMap<Node, Vec<(Node, Vec<[f64; 2]>)>> = BTreeMap::new();
    for dr in &inner.doors {
        let a = (dr.storey, dr.from.clone());
        let b = (dr.storey, dr.to.clone());
        if !rooms.contains_key(&a) || !rooms.contains_key(&b) || in_recess(dr.at[0], dr.at[1], dr.storey) {
            continue;
        }
        let pm = to_xz(dr.at[0], dr.at[1]);
        let approach = |key: &Node| {
            let r = rooms[key].1;
            let [s, w] = dr.at;
            let side = if dr.along_s { (r[0] + r[1]) * 0.5 - s } else { (r[2] + r[3]) * 0.5 - w };
            let g = side.signum() * 0.85;
            let lane = |offset: f64| {
                let (cs, cw) = if dr.along_s { clamp(key, s + g, w + offset) } else { clamp(key, s + offset, w + g) };
                to_xz(cs, cw)
            };
            let centre = lane(0.0);
            // Tables and sofas can leave different sides of a wide arch free
            // in the adjoining rooms. Check each approach separately.
            let reach = dr.width * 0.5 - RADIUS;
            if reach > 0.10 && !segment_clear(centre, pm, floors[dr.storey], obstacles, RADIUS) {
                for pad in [0.52, RADIUS] {
                    for i in 1..=8 {
                        let offset = reach * i as f64 / 8.0;
                        for shift in [offset, -offset] {
                            let candidate = lane(shift);
                            if segment_clear(candidate, pm, floors[dr.storey], obstacles, pad) {
                                return candidate;
                            }
                        }
                    }
                }
            }
            centre
        };
        let pa = approach(&a);
        let pb = approach(&b);
        adj.entry(a.clone()).or_default().push((b.clone(), vec![pa, pm, pb]));
        adj.entry(b).or_default().push((a, vec![pb, pm, pa]));
    }
    for f in &inner.flights {
        let a = (f.lo, f.bottom.clone());
        let b = (f.hi, f.top.clone());
        if !rooms.contains_key(&a) || !rooms.contains_key(&b) {
            continue;
        }
        let pf = to_xz(f.foot[0], f.foot[1]);
        let ph = to_xz(f.head[0], f.head[1]);
        adj.entry(a.clone()).or_default().push((b.clone(), vec![pf, ph]));
        adj.entry(b).or_default().push((a, vec![ph, pf]));
    }
    let bfs_hops = |start: &Node, goal: &Node| -> Option<Vec<(Node, Vec<[f64; 2]>)>> {
        let mut prev: BTreeMap<Node, (Node, Vec<[f64; 2]>)> = BTreeMap::new();
        let mut q = VecDeque::new();
        q.push_back(start.clone());
        let mut visited = std::collections::BTreeSet::new();
        visited.insert(start.clone());
        while let Some(cur) = q.pop_front() {
            if &cur == goal {
                let mut hops = Vec::new();
                let mut at = cur;
                while &at != start {
                    let (p, pts) = prev.remove(&at)?;
                    hops.push((p.clone(), pts));
                    at = p;
                }
                hops.reverse();
                return Some(hops);
            }
            if let Some(nexts) = adj.get(&cur) {
                for (nxt, pts) in nexts {
                    if visited.insert(nxt.clone()) {
                        prev.insert(nxt.clone(), (cur.clone(), pts.clone()));
                        q.push_back(nxt.clone());
                    }
                }
            }
        }
        None
    };
    let append_hops = |waypoints: &mut Vec<[f64; 2]>, hops: Vec<(Node, Vec<[f64; 2]>)>| {
        for (from_node, pts) in hops {
            if let Some((&first, rest)) = pts.split_first() {
                let r = rooms[&from_node].1;
                route_within_room(waypoints, first, r, floors[from_node.0], bs, obstacles);
                waypoints.extend_from_slice(rest);
            }
        }
    };

    let entry = floors.iter().enumerate().min_by(|p, q| (p.1 - e.sill).abs().total_cmp(&(q.1 - e.sill).abs())).map_or(0, |p| p.0);
    let sm = (d.s0 + d.s1) * 0.5;
    let start_node = rooms
        .iter()
        .filter(|(k, _)| k.0 == entry)
        .min_by(|p, q| {
            let dist = |r: &[f64; 4]| {
                ((r[0] + r[1]) * 0.5 - sm).hypot((r[2] + r[3]) * 0.5 - (w_leaf - 0.5))
                    - if r[0] <= sm && sm <= r[1] && r[2] <= w_leaf - 0.5 && w_leaf - 0.5 <= r[3] { 100.0 } else { 0.0 }
            };
            dist(&p.1.1).total_cmp(&dist(&q.1.1))
        })?
        .0
        .clone();

    let flight = inner
        .flights
        .iter()
        .find(|f| f.hi == entry && rooms.contains_key(&(f.lo, f.bottom.clone())) && rooms.contains_key(&(f.hi, f.top.clone())))
        .or_else(|| inner.flights.iter().find(|f| f.lo == entry && rooms.contains_key(&(f.lo, f.bottom.clone())) && rooms.contains_key(&(f.hi, f.top.clone()))))?;
    let dest_node = if flight.hi == entry {
        (flight.lo, flight.bottom.clone())
    } else {
        (flight.hi, flight.top.clone())
    };
    let dest_y = floors[dest_node.0];

    let mut waypoints = Vec::new();
    let mut cur = start_node.clone();
    let mut stand_index = None;
    let mut stand_yaw = 0.0;

    for want_kind in ["living", "dining"] {
        if let Some(target) = rooms.iter().find(|(k, (kind, _))| k.0 == entry && kind == want_kind).map(|(k, _)| k.clone()) {
            if let Some(hops) = bfs_hops(&cur, &target) {
                append_hops(&mut waypoints, hops);
                let r = rooms[&target].1;
                let span_s = r[1] - r[0];
                let (pref_s, pref_w) = if want_kind == "living" {
                    if span_s >= 4.5 {
                        // First step cleanly into the open rear-living entry gallery (avoiding the
                        // fireplace hearth corner on the +s wall) before gliding onto the woven rug!
                        let entry_wp = open_spot_in_room(r, floors[target.0], r[0] + span_s * 0.72, r[2] + 0.82, bs, obstacles);
                        route_within_room(&mut waypoints, entry_wp, r, floors[target.0], bs, obstacles);
                        // Stand in the open sunlit heart of the Moroccan rug between coffee table and
                        // fireplace hearth, ~3.9 m ahead of the rear-right gallery camera!
                        (r[0] + span_s * 0.73, r[3] - 2.02)
                    } else {
                        ((r[0] + r[1]) * 0.5 + 0.12, (r[2] + r[3]) * 0.5 + 0.18)
                    }
                } else {
                    ((r[0] + r[1]) * 0.5, (r[2] + r[3]) * 0.5)
                };
                let spot = open_spot_in_room(r, floors[target.0], pref_s, pref_w, bs, obstacles);
                route_within_room(&mut waypoints, spot, r, floors[target.0], bs, obstacles);
                if want_kind == "living" {
                    stand_index = Some(waypoints.len() - 1);
                    // Face gently toward the rear-right gallery camera so standing posture & shoes read clearly.
                    let (cx, cz) = if span_s >= 4.5 {
                        bs.at(r[0] + 0.80, r[2] + 0.28)
                    } else {
                        room_camera_corner(e, &r, target.0, &target.1, want_kind)
                    };
                    stand_yaw = (cx - spot[0]).atan2(cz - spot[1]);
                }
                cur = target;
            }
        }
    }
    let final_hops = bfs_hops(&cur, &dest_node)?;
    append_hops(&mut waypoints, final_hops);
    if let Some(garage) = rooms.iter().find(|(k, (kind, _))| k.0 == dest_node.0 && kind == "garage").map(|(k, _)| k.clone()) {
        if let Some(g_hops) = bfs_hops(&dest_node, &garage) {
            append_hops(&mut waypoints, g_hops);
            let r = rooms[&garage].1;
            // Stand cleanly in the wide concrete aisle right beside the parked coupe's driver door,
            // framing character + glossy coupe + wide-open sunlit garage door onto 37th Avenue!
            let door_s = e.interior.garage_opening.as_ref().map_or((r[0] + r[1]) * 0.5, |g| (g.s0 + g.s1) * 0.5);
            let aisle_side = if r[1] - door_s >= door_s - r[0] { 1.0 } else { -1.0 };
            let pref_s = (door_s + aisle_side * 1.55).clamp(r[0] + 0.55, r[1] - 0.55);
            let pref_w = (r[2] + 3.05).min(r[3] - 1.55);
            let spot = open_spot_in_room(r, floors[garage.0], pref_s, pref_w, bs, obstacles);
            route_within_room(&mut waypoints, spot, r, floors[garage.0], bs, obstacles);
        }
    } else {
        let r = rooms[&dest_node].1;
        let spot = open_spot_in_room(r, floors[dest_node.0], (r[0] + r[1]) * 0.5, (r[2] + r[3]) * 0.5, bs, obstacles);
        route_within_room(&mut waypoints, spot, r, floors[dest_node.0], bs, obstacles);
    }
    Some(TourRoute { waypoints, stand_index, stand_yaw, dest_y })
}

/// Deterministic best eye-level architectural camera corner `(x, z)` for a room:
/// - In the living room, shoots from the back/dining-side corner looking diagonally FORWARD toward
///   the sunlit front bay window (+w), framing real outdoor sky, golden sunbeams slashing across the
///   satin oak floor, the flax Roman blind, sofa, coffee table, glowing sideboard lamp, and character!
/// - In other rooms, shoots from the clearest corner farthest from doorways & open door leaves.
fn room_camera_corner(e: &KitEntry, rect: &[f64; 4], storey: usize, room_id: &str, room_kind: &str) -> (f64, f64) {
    let bs = e.door.basis;
    let inset_s = 0.28f64.min((rect[1] - rect[0]) * 0.22);
    let inset_w = 0.28f64.min((rect[3] - rect[2]) * 0.22);
    let corners = [
        (rect[0] + inset_s, rect[2] + inset_w),
        (rect[1] - inset_s, rect[2] + inset_w),
        (rect[0] + inset_s, rect[3] - inset_w),
        (rect[1] - inset_s, rect[3] - inset_w),
    ];
    let doors: Vec<&eo_render::enterable::PlanDoor> = e
        .interior
        .doors
        .iter()
        .filter(|d| d.storey == storey && (d.from == room_id || d.to == room_id))
        .collect();
    let floor_y = e.interior.floors.get(storey).map_or(e.sill, |f| f.0);
    let &(cs, cw) = corners
        .iter()
        .max_by(|a, b| {
            let score = |c: &(f64, f64)| {
                let d_doors = if doors.is_empty() {
                    0.0
                } else {
                    doors.iter().map(|d| (c.0 - d.at[0]).hypot(c.1 - d.at[1])).sum::<f64>() / doors.len() as f64
                };
                let leaf_penalty = e
                    .interior
                    .leaves
                    .iter()
                    .filter(|l| (l.y0 - floor_y).abs() < 0.5)
                    .map(|l| {
                        let ls = (l.s0 + l.s1) * 0.5;
                        let lw = (l.w0 + l.w1) * 0.5;
                        if (c.0 - ls).hypot(c.1 - lw) < 1.35 { 8.0 } else { 0.0 }
                    })
                    .fold(0.0f64, f64::max);
                let w_norm = (c.1 - rect[2]) / (rect[3] - rect[2]).max(0.5);
                let s_norm = (c.0 - rect[0]) / (rect[1] - rect[0]).max(0.5);
                if room_kind == "living" {
                    // Strongly prefer the back-right corner (low w, high s) looking diagonally FORWARD
                    // toward the sunlit East-facing front bay window, Roman blind, sofa & sunbeams!
                    (1.0 - w_norm) * 3.8 + s_norm * 1.4 - leaf_penalty
                } else if room_kind == "garage" {
                    // Shoot from the rear of the garage (low w) looking FORWARD past the character and
                    // parked sports coupe straight out the wide open garage door onto sunlit 37th Avenue!
                    (1.0 - w_norm) * 4.2 + s_norm * 0.9 - leaf_penalty
                } else {
                    d_doors + w_norm * 0.65 + s_norm * 0.25 - leaf_penalty
                }
            };
            score(a).total_cmp(&score(b))
        })
        .unwrap();
    bs.at(cs, cw)
}

/// Dynamic eye-level cinematic camera for `house_walk_in`:
/// - On 37th Avenue: opens wide showing the full Sunset stucco-row facade, open garage with parked
///   sports coupe, and transparent upper bay window, then glides smoothly behind her up the porch stairs.
/// - In the living room: eye-level 38mm dolly-sweep (`stand_t`: 0..1) looking diagonally forward through
///   the sunlit transparent bay window onto 37th Avenue while smoothly orbiting past her and the furnishings.
/// - On the stairs & in the garage: smooth stairwell tracking into an eye-level shot beside her parked
///   coupe looking straight out the open sunlit garage door onto 37th Avenue.
pub fn showcase_camera(
    e: &KitEntry,
    feet: DVec3,
    inside_house: bool,
    stand_t: f64,
    aspect: f32,
    far: f32,
) -> (eo_render::camera::Camera, i32, DVec3, DVec3) {
    let bs = e.door.basis;
    let d = &e.door;
    let s_of = |p: DVec3| (p.x - bs.origin[0]) * bs.u[0] + (p.z - bs.origin[1]) * bs.u[1];
    let w_of = |p: DVec3| (p.x - bs.origin[0]) * bs.n[0] + (p.z - bs.origin[1]) * bs.n[1];
    let (fs, fw) = (s_of(feet), w_of(feet));

    let (eye, target, fov_y_deg, zone) = if !inside_house {
        let mouth_w = (e.mouth[0] - bs.origin[0]) * bs.n[0] + (e.mouth[1] - bs.origin[1]) * bs.n[1];
        let w_leaf = (d.w0 + d.w1) * 0.5;
        let sm = (d.s0 + d.s1) * 0.5;
        let garage_side = e
            .interior
            .garage_opening
            .as_ref()
            .map_or(sm - 2.4, |g| (g.s0 + g.s1) * 0.5);

        // One C1-smooth Steadicam architectural camera track (zero snaps, zero lintel or cheek-wall clipping):
        // 1. Opens wide on sunlit 37th Avenue framing the full 25-ft Doelger barrel-bay facade,
        //    recessed garage, and tall 2.68 m arched tunnel portal + swinging wrought-iron gate.
        // 2. Smoothly centers into the 1.65 m arched portal before crossing the mouth, staying cleanly
        //    below the 2.68 m vestibule ceiling across the flat 2.15 m sheltered tile vestibule.
        // 3. Once inside the open-air stair lightwell (`cam_w < stair_start_w`), glides smoothly up
        //    behind her along the sunlit steps to the top terrazzo landing & front door.
        let (stair_start_w, stair_end_w) = if d.steps.len() >= 2 {
            let hi = d.steps.iter().map(|s| s.w1).fold(f64::NEG_INFINITY, f64::max);
            let lo = d.steps.iter().map(|s| s.w1).fold(f64::INFINITY, f64::min);
            (hi.min(mouth_w), lo.max(w_leaf))
        } else {
            (mouth_w, w_leaf)
        };
        let street_t = ((mouth_w + 4.4 - fw) / 4.4).clamp(0.0, 1.0);
        let st = street_t * street_t * (3.0 - 2.0 * street_t);
        let climb_t = ((mouth_w - 0.10 - fw) / (mouth_w - w_leaf - 0.10).max(1.0)).clamp(0.0, 1.0);
        let cs = climb_t * climb_t * (3.0 - 2.0 * climb_t);

        let street_w = mouth_w + 7.8 - 4.6 * st;
        let inside_w = (fw + 2.10).min(mouth_w + 2.8);
        let cam_w = street_w * (1.0 - cs) + inside_w * cs;

        // Center cleanly inside the 1.65 m portal before `cam_w` crosses `mouth_w + 0.55` so neither
        // the arched cheek walls nor the swung-open wrought-iron gate ever clip the camera.
        let portal_t = ((mouth_w + 2.8 - cam_w) / 2.2).clamp(0.0, 1.0);
        let ps = portal_t * portal_t * (3.0 - 2.0 * portal_t);
        let half_clear = ((d.recess_s1 - d.recess_s0) * 0.5 - 0.42).clamp(0.0, 0.22);
        let portal_side_off = (garage_side - sm).signum() * half_clear;
        let street_s = sm + (garage_side - sm).clamp(-2.8, 2.8) * (1.0 - st) + portal_side_off * st;
        let cam_s = street_s * (1.0 - ps) + (sm + portal_side_off * 0.25) * ps;

        // Track actual stair elevation (flat across any tunnel vestibule, rising smoothly on the steps).
        let smooth_stair_frac = ((stair_start_w - fw) / (stair_start_w - stair_end_w).max(0.5)).clamp(0.0, 1.0);
        let smooth_feet_y = e.floor + (e.sill - e.floor) * smooth_stair_frac;
        // Keep `cam_y` cleanly under the 2.68 m arched tunnel portal & vestibule ceiling until `cam_w`
        // passes into the open-air stair lightwell (`stair_start_w - 0.18`), then glide smoothly up.
        let stair_rise_start = (stair_start_w - 0.18).min(mouth_w - 0.32);
        let cam_in_frac = ((stair_rise_start - cam_w) / (stair_rise_start - w_leaf).max(0.8)).clamp(0.0, 1.0);
        let cam_in_s = cam_in_frac * cam_in_frac * (3.0 - 2.0 * cam_in_frac);
        let street_cam_y = e.floor + 1.56 + (1.0 - st) * 0.64 * (1.0 - ps * 0.65);
        let stair_cam_y = e.floor + 1.56 + cam_in_s * (e.sill - e.floor) * 0.86;
        let cam_y = street_cam_y * (1.0 - cam_in_s) + stair_cam_y * cam_in_s;
        let (ex, ez) = bs.at(cam_s, cam_w);

        let (hx, hz) = bs.at((sm + garage_side) * 0.5, mouth_w);
        let house_mid = DVec3::new(hx, e.floor + 2.48, hz);
        let look_blend = ((street_t / 0.80).clamp(0.0, 1.0)).powf(1.2);
        let look_s = look_blend * look_blend * (3.0 - 2.0 * look_blend);
        let body_aim = DVec3::new(feet.x, smooth_feet_y + 1.04, feet.z);
        let look_at = house_mid.lerp(body_aim, look_s);
        let fov = (50.0 + 4.5 * st + 1.5 * ps * (1.0 - cam_in_s)) as f32;
        (DVec3::new(ex, cam_y, ez), look_at, fov, -1)
    } else {
        let nearest_floor_dy = e
            .interior
            .floors
            .iter()
            .map(|f| (feet.y - f.0).abs())
            .fold(f64::INFINITY, f64::min);
        let in_stair_room = e.interior.rooms.iter().any(|r| {
            r.kind == "stair"
                && fs >= r.rect[0] - 0.10
                && fs <= r.rect[1] + 0.10
                && fw >= r.rect[2] - 0.10
                && fw <= r.rect[3] + 0.10
        });
        if (nearest_floor_dy > 0.24 || (in_stair_room && nearest_floor_dy > 0.08)) && !e.interior.flights.is_empty() {
            let fl = e
                .interior
                .flights
                .iter()
                .min_by(|a, b| {
                    let da = (((a.foot[0] + a.head[0]) * 0.5) - fs).hypot(((a.foot[1] + a.head[1]) * 0.5) - fw);
                    let db = (((b.foot[0] + b.head[0]) * 0.5) - fs).hypot(((b.foot[1] + b.head[1]) * 0.5) - fw);
                    da.total_cmp(&db)
                })
                .unwrap();
            let ds = fl.head[0] - fl.foot[0];
            let dw = fl.head[1] - fl.foot[1];
            let len = ds.hypot(dw).max(0.5);
            let (us, uw) = (ds / len, dw / len);
            let t_along = (((fs - fl.foot[0]) * us + (fw - fl.foot[1]) * uw) / len).clamp(0.0, 1.0);
            let lo_y = e.interior.floors.get(fl.lo).map_or(e.floor, |f| f.0);
            let hi_y = e.interior.floors.get(fl.hi).map_or(e.sill, |f| f.0);
            // Smooth C1 pullback: stay cleanly inside the white-walled stairwell shaft (offset +0.34,
            // zero dark doorway header at the top!) for the upper 65% of descent, then glide gently
            // back into the lower landing on the bottom steps while aiming at smooth ramp-projected height.
            let pull_s = (1.0 - t_along).powf(2.4);
            let offset_along = 0.34 - pull_s * 0.82;
            let (ps, pw) = (-uw, us);
            let mut cam_s = fl.foot[0] + us * offset_along + ps * 0.12;
            let mut cam_w = fl.foot[1] + uw * offset_along + pw * 0.12;
            if offset_along < 0.0 {
                if let Some(bot) = e.interior.rooms.iter().find(|r| r.storey == fl.lo && r.id == fl.bottom) {
                    let m = 0.24f64.min((bot.rect[1] - bot.rect[0]) * 0.25).min((bot.rect[3] - bot.rect[2]) * 0.25);
                    cam_s = cam_s.clamp(bot.rect[0] + m, bot.rect[1] - m);
                    cam_w = cam_w.clamp(bot.rect[2] + m, bot.rect[3] - m);
                }
            }
            let cam_y = (lo_y + 1.30 - pull_s * 0.06).min(hi_y + 0.85);
            let smooth_y = lo_y + (hi_y - lo_y) * t_along;
            let (ex, ez) = bs.at(cam_s, cam_w);
            (DVec3::new(ex, cam_y, ez), DVec3::new(feet.x, smooth_y + 0.96, feet.z), 56.0f32, -2)
        } else {
            let best_room = e
                .interior
                .rooms
                .iter()
                .enumerate()
                .filter(|(_, r)| r.kind != "stair" && (feet.y - r.floor_y).abs() < 1.1)
                .min_by(|(_, a), (_, b)| {
                    let score = |r: &eo_render::enterable::PlanRoom| {
                        let inside_r = fs >= r.rect[0] - 0.12 && fs <= r.rect[1] + 0.12 && fw >= r.rect[2] - 0.12 && fw <= r.rect[3] + 0.12;
                        let dist = ((r.rect[0] + r.rect[1]) * 0.5 - fs).hypot((r.rect[2] + r.rect[3]) * 0.5 - fw);
                        if inside_r { dist - 100.0 } else { dist }
                    };
                    score(a).total_cmp(&score(b))
                });
            if let Some((idx, r)) = best_room {
                let (ex, ez) = if r.kind == "living" {
                    // Smooth eye-level architectural dolly-sweep along the rear gallery of the living room
                    // (~3.8-4.3 m from the standing figure so she reads full head-to-toe at ~45% frame height
                    // with full 9'0" ceiling headroom, all sunlit front bay windows, and all furnishings!).
                    let u = stand_t.clamp(0.0, 1.0);
                    let u = u * u * (3.0 - 2.0 * u);
                    let span_s = r.rect[1] - r.rect[0];
                    let (s_start, s_end) = if span_s >= 4.5 {
                        // Keep camera strictly outside the dining archway lane (s >= 1.40) so the
                        // avatar never walks into the lens when transitioning to the dining room, while
                        // smoothly revealing fireplace, full front bay windows, sofa, olive tree & credenza!
                        (r.rect[0] + 1.08, r.rect[0] + 0.44)
                    } else {
                        (r.rect[1] - 0.56, r.rect[0] + 0.52)
                    };
                    let cam_s = s_start + (s_end - s_start) * u;
                    let cam_w = r.rect[2] + 0.24 + 0.12 * (u * std::f64::consts::PI).sin();
                    bs.at(cam_s, cam_w)
                } else if r.kind == "garage" {
                    // Dedicated eye-level rear-aisle dolly sweep (~3.2 m behind standing character so full
                    // head-to-toe figure, glossy sports coupe & sunlit open garage door frame together!).
                    let u = stand_t.clamp(0.0, 1.0);
                    let u = u * u * (3.0 - 2.0 * u);
                    let door_s = e.interior.garage_opening.as_ref().map_or((r.rect[0] + r.rect[1]) * 0.5, |g| (g.s0 + g.s1) * 0.5);
                    let side = if r.rect[1] - door_s >= door_s - r.rect[0] { 1.0 } else { -1.0 };
                    let s_a = (door_s + side * 2.30).clamp(r.rect[0] + 0.40, r.rect[1] - 0.40);
                    let s_b = (door_s + side * 1.45).clamp(r.rect[0] + 0.40, r.rect[1] - 0.40);
                    let cam_s = s_a + (s_b - s_a) * u;
                    let cam_w = r.rect[2] + 0.30 + 0.22 * u;
                    bs.at(cam_s, cam_w)
                } else {
                    room_camera_corner(e, &r.rect, r.storey, &r.id, &r.kind)
                };
                let cam_y = (r.floor_y + 1.38).min(r.ceiling_y - 0.35);
                // Match authentic 22-24 mm real-life house-tour vlog lenses (58-60 deg vertical FOV
                // at chest-eye height 1.38 m) so floor, 9'0" ceiling, tall bay windows, hero furnishings
                // and full head-to-toe avatar read with true architectural proportion and spaciousness.
                let fov = if r.kind == "garage" {
                    58.0f32
                } else if matches!(r.kind.as_str(), "living" | "dining") {
                    60.0f32
                } else {
                    56.0f32
                };
                // Blend aim gently toward the sunlit front bay windows (living) or wide-open garage doorway
                // onto 37th Avenue (garage) so the outdoor connection anchors the composition.
                let target = if r.kind == "living" {
                    let (wx, wz) = bs.at((r.rect[0] + r.rect[1]) * 0.5, r.rect[3]);
                    let win_mid = DVec3::new(wx, r.floor_y + 1.34, wz);
                    (feet + DVec3::Y * 1.04).lerp(win_mid, 0.34)
                } else if r.kind == "garage" {
                    let door_s = e.interior.garage_opening.as_ref().map_or((r.rect[0] + r.rect[1]) * 0.5, |g| (g.s0 + g.s1) * 0.5);
                    let (gx, gz) = bs.at(door_s, r.rect[3]);
                    let door_mid = DVec3::new(gx, r.floor_y + 1.14, gz);
                    (feet + DVec3::Y * 0.96).lerp(door_mid, 0.42)
                } else {
                    feet + DVec3::Y * 1.08
                };
                (DVec3::new(ex, cam_y, ez), target, fov, idx as i32)
            } else {
                let (ex, ez) = bs.at(fs, fw + 1.4);
                (DVec3::new(ex, feet.y + 1.55, ez), feet + DVec3::Y * 0.96, 52.0f32, -3)
            }
        }
    };

    let fwd = (target - eye).normalize_or(DVec3::Z);
    let cyaw = fwd.x.atan2(-fwd.z) as f32;
    let cpitch = fwd.y.clamp(-1.0, 1.0).asin() as f32;
    let cam = eo_render::camera::Camera {
        fov_y_deg,
        far,
        ..eo_render::camera::Camera::new(Vec3::new(eye.x as f32, eye.y as f32, eye.z as f32), cyaw, cpitch, aspect)
    };
    (cam, zone, eye, target)
}

/// How far behind the leaf's plane `p` stands (m, positive inside).
pub fn depth_inside(e: &KitEntry, p: DVec3) -> f64 {
    let d = &e.door;
    let w = (p.x - d.basis.origin[0]) * d.basis.n[0] + (p.z - d.basis.origin[1]) * d.basis.n[1];
    (d.w0 + d.w1) / 2.0 - w
}

#[cfg(test)]
mod tests {
    use eo_player::world::{BuildingSet, CollisionWorld};
    use eo_player::{Player, StepInput};
    use glam::DVec3;
    use std::sync::Arc;

    #[test]
    fn shop_egress_is_independent_of_player_side_and_respects_a_held_leaf() {
        use eo_sim::interaction::DoorRequest;
        let entry = DoorRequest { actor: Some(7), open: true, ..Default::default() };
        let exit = DoorRequest { egress: true, ..entry };
        let staff = DoorRequest { staff: true, ..entry };
        for player_touch in [false, true] {
            assert!(super::shop_target(None, true, player_touch, Some(exit), false, false));
            assert!(!super::shop_target(Some(false), true, player_touch, Some(exit), true, true));
            assert!(!super::shop_target(Some(false), true, player_touch, Some(staff), true, true));
        }
        // An exterior passer-by or a stale request cannot force a closed door.
        assert!(!super::shop_target(None, true, false, Some(entry), true, false));
        assert!(!super::shop_target(None, true, false, None, true, false));
        assert!(!super::shop_target(None, true, false, Some(DoorRequest { open: false, ..exit }), true, false));
        assert!(super::shop_target(None, true, false, Some(staff), false, false));
        assert!(super::shop_target(None, true, false, None, true, true));
        assert!(super::shop_target(None, false, false, Some(entry), false, false));
        assert!(super::shop_target(None, false, false, None, true, false));
    }

    /// A body walks from the walk in front of a stucco row on 37th Avenue
    /// (Outer Sunset) up its stair porch and through its open front door, and
    /// stands inside at the sill; with the house closed the same walk stops at
    /// its wall. The switches are not touched (the shell, the opening and the
    /// world's own separate prisms take no process-wide switch).
    #[test]
    fn a_body_walks_up_the_stair_porch_into_a_stucco_row() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = Arc::new(eo_data::City::load(&paths).unwrap());
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
        let _flags = crate::house_furnishings::house_plan_guard();
        let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        let o = eo_street::StreetOptions::load().unwrap();
        let lift = o.open_ground_lift;
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let sw = Arc::new(eo_street::StreetWorld::build(o, eo_street::StreetCity::load().unwrap(), eo_street::Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
        let e = super::walk_in_house(&kc, &city, &sw).expect("a stucco row with a stair porch near the block's middle");
        let d = &e.door;
        let (sm, wl) = ((d.s0 + d.s1) / 2.0, (d.w0 + d.w1) / 2.0);
        let w_of = |p: DVec3| (p.x - d.basis.origin[0]) * d.basis.n[0] + (p.z - d.basis.origin[1]) * d.basis.n[1];
        let mouth_w = (e.mouth[0] - d.basis.origin[0]) * d.basis.n[0] + (e.mouth[1] - d.basis.origin[1]) * d.basis.n[1];
        let (sx, sz) = d.basis.at(sm, mouth_w + 2.5);
        // facing in: forward is (sin yaw, cos yaw) = -n
        let yaw = (-d.basis.n[0]).atan2(-d.basis.n[1]);
        let construction = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        let walk_in = |open: bool| -> DVec3 {
            let buildings = Arc::new(BuildingSet::from_city(&city, construction).with_separate_prisms(true));
            let ground: Arc<dyn eo_player::world::GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(sw.clone(), None));
            let mut cw = CollisionWorld::new(ground, buildings, 2);
            let start = DVec3::new(sx, 0.0, sz);
            cw.load_blocking(start, 160.0);
            if open {
                cw.open_building(e.building, &e.ring, &e.walk, &e.barrier);
            }
            let y = cw.arrival_y(sx, sz);
            let mut p = Player::new(DVec3::new(sx, y + 0.05, sz), yaw);
            for _ in 0..30 {
                p.fixed_step(&mut cw, &StepInput::default());
            }
            for _ in 0..(12 * 60) {
                p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
                if w_of(p.position(&cw)) < wl - 1.2 {
                    break;
                }
            }
            p.position(&cw)
        };
        let inside = walk_in(true);
        let (st, sy) = super::walk_in_start(&e);
        eprintln!("walk-in start: --spawn {:.2},{:.2},{:.4}", st[0], st[1], sy);
        eprintln!(
            "{}: sill {:.2} (floor {:.2}); open: ended {:.2} m behind the leaf at y {:.2}",
            kc.records[e.building as usize].id,
            e.sill,
            e.floor,
            wl - w_of(inside),
            inside.y
        );
        assert!(w_of(inside) < wl - 0.5, "the body stopped {:.2} m short of the leaf's plane (in front of it)", w_of(inside) - wl);
        assert!((inside.y - e.sill).abs() < 0.25, "inside at y {:.2}, the sill is {:.2}", inside.y, e.sill);
        let shut = walk_in(false);
        assert!(w_of(shut) > mouth_w - 0.6, "with the house closed the body walked {:.2} m into its outline", mouth_w - w_of(shut));

        // inside, every floor holds a body and every flight takes it up to the floor above
        let buildings = Arc::new(BuildingSet::from_city(&city, construction).with_separate_prisms(true));
        let ground: Arc<dyn eo_player::world::GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(sw.clone(), None));
        let mut cw = CollisionWorld::new(ground, buildings, 2);
        cw.load_blocking(DVec3::new(sx, 0.0, sz), 160.0);
        cw.open_building(e.building, &e.ring, &e.walk, &e.barrier);
        let settle = |cw: &mut CollisionWorld, at: DVec3, yaw: f64, walk_s: f64| -> DVec3 {
            let mut p = Player::new(at, yaw);
            for f in 0..((1.0 + walk_s) * 60.0) as usize {
                let mv = if f >= 60 { 1.0 } else { 0.0 };
                p.fixed_step(cw, &StepInput { move_y: mv, ..Default::default() });
            }
            p.position(cw)
        };
        let mut held = 0;
        for (y, polys) in &e.interior.floors {
            for poly in polys {
                let n = poly.len() as f64;
                let c = poly.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0] / n, a[1] + q[1] / n]);
                // the middle and half way to each corner (the points that are on this piece)
                for q in std::iter::once(c).chain(poly.iter().map(|v| [(c[0] + v[0]) / 2.0, (c[1] + v[1]) / 2.0])) {
                    if !eo_player::world::point_in_ring(q[0], q[1], poly) || eo_player::world::distance_to_ring(q[0], q[1], poly) < 0.5 {
                        continue;
                    }
                    let end = settle(&mut cw, DVec3::new(q[0], y + 0.05, q[1]), 0.0, 0.0);
                    assert!((end.y - y).abs() < 0.15, "a body set on the floor at {y:.2} ({:.1}, {:.1}) ended at y {:.2}", q[0], q[1], end.y);
                    held += 1;
                }
            }
        }
        let mut climbed = 0;
        let mut bases: Vec<f64> = e.interior.steps.iter().map(|st| st.y0).collect();
        bases.sort_by(f64::total_cmp);
        bases.dedup();
        for base in bases {
            let flight: Vec<_> = e.interior.steps.iter().filter(|st| st.y0 == base).collect();
            let centre = |st: &eo_render::enterable::BasisBox| {
                let (x, z) = st.basis.at((st.s0 + st.s1) / 2.0, (st.w0 + st.w1) / 2.0);
                DVec3::new(x, 0.0, z)
            };
            let first = flight.iter().min_by(|a, b| a.y1.total_cmp(&b.y1)).unwrap();
            let last = flight.iter().max_by(|a, b| a.y1.total_cmp(&b.y1)).unwrap();
            let dir = (centre(last) - centre(first)).normalize();
            let foot = centre(first) - dir * 0.8 + DVec3::Y * (base + 0.05);
            let end = settle(&mut cw, foot, dir.x.atan2(dir.z), 6.0);
            assert!((end.y - last.y1).abs() < 0.2, "the flight from {base:.2} up to {:.2} left the body at y {:.2}", last.y1, end.y);
            climbed += 1;
        }
        eprintln!("{} floors, {held} points held a body; {climbed} flights climbed", e.interior.floors.len());
        assert!(held > 4 && climbed >= 1, "{held} floor points held, {climbed} flights climbed");
    }

    /// The walk-in home's own back wall on the real houses that take it: its two windows stand
    /// where the plan has them and nowhere else, and both back doors are cut. Every other house
    /// of the block is drawn from the same vertices as with no such plan asked for.
    #[test]
    fn a_house_that_takes_the_home_has_its_back_doors_and_no_other_house_changes() {
        use eo_kit::elevation::Part;
        const HOME: &str = "walk-in-stucco-home";
        struct Asked;
        impl Drop for Asked {
            fn drop(&mut self) {
                eo_kit::house_plans::set_asked_plan(None);
            }
        }
        let _flags = crate::house_furnishings::house_plan_guard();
        let _asked = Asked;
        // the play look's houses
        eo_kit::archetypes::stucco_row::set_variety(false);
        eo_kit::archetypes::stucco_row::set_storey_heights(true);
        eo_kit::elevation::set_real_doors(true);
        eo_street::grounding::set_front_walk_floor(true);
        eo_street::grounding::set_front_yards(true);
        eo_kit::pipeline::set_row_front_floor(true);
        eo_render::enterable::set_house_plans(true);
        eo_render::enterable::set_house_interior_detail(true);
        eo_kit::house_plans::set_doelger_blueprint(true);
        eo_render::kit::set_enterable_houses(true); // (turns the open bay windows on)
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = Arc::new(eo_data::City::load(&paths).unwrap());
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
        let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        let o = eo_street::StreetOptions::load().unwrap();
        let lift = o.open_ground_lift;
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let sw = eo_street::StreetWorld::build(o, eo_street::StreetCity::load().unwrap(), eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift }, eo_street::BuildingIndex::new(rings));
        let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
        let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
        let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
        let vertices = |p: &eo_kit::pipeline::Planned| -> Vec<u8> {
            [0, 2].into_iter().flat_map(|rung| format!("{:?}", eo_kit::pipeline::build_rung(p, rung).groups).into_bytes()).collect()
        };
        let plan = |b: usize, floor: f64| eo_kit::pipeline::plan_building(&kc.records[b], &kc.world, b as u32, floor);
        let (mut homes, mut others) = (0, 0);
        for b in 0..kc.records.len() {
            if kc.excluded.contains(&b) || !kc.records[b].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0) {
                continue;
            }
            eo_kit::house_plans::set_asked_plan(Some(HOME));
            let Some(e) = eo_render::enterable::kit_entry(&kc, &sw, b as u32) else { continue };
            let Some(before) = plan(b, e.floor) else { continue };
            let after = eo_render::enterable::with_back_windows(&kc, b as u32, e.floor, plan(b, e.floor).unwrap());
            if !e.interior.template.is_some_and(|id| id.starts_with(HOME)) {
                assert!(vertices(&before) == vertices(&after), "{} changed", e.id);
                others += 1;
                continue;
            }
            homes += 1;
            let hp = eo_kit::house_plans::all().iter().find(|p| Some(p.id.as_str()) == e.interior.template).unwrap();
            let pose = e.interior.plan_pose.as_ref().unwrap();
            let mut doors: Vec<&str> = e.interior.exits.iter().map(|x| x.part.as_str()).collect();
            doors.sort_unstable();
            assert_eq!(doors, ["back_door", "yard_door"], "{}", e.id);
            // panes behind the house, as (level, x) of the plan
            let panes: Vec<(usize, f64)> = after
                .plan
                .parts
                .iter()
                .filter(|p: &&Part| p.kind == "glass")
                .filter_map(|p| {
                    let (x, z) = p.basis.at((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
                    let level = p.storey? as usize;
                    let q = pose.to_plan(level, [x, p.y0, z]);
                    (q[1] > hp.depth_m - 1.0).then_some((level, q[0]))
                })
                .collect();
            let own: Vec<(usize, f64, f64)> =
                hp.levels.iter().enumerate().flat_map(|(k, l)| l.windows.iter().filter(|w| w.wall == "back").map(move |w| (k, w.at[0], w.width_m))).collect();
            assert!(!own.is_empty());
            let in_window = |p: &(usize, f64), w: &(usize, f64, f64)| p.0 == w.0 && (p.1 - w.1).abs() < w.2 / 2.0;
            for w in &own {
                assert!(panes.iter().any(|p| in_window(p, w)), "{}: no pane at {w:?}, panes {panes:?}", e.id);
            }
            for p in &panes {
                assert!(own.iter().any(|w| in_window(p, w)), "{}: a pane at {p:?} that the plan has not", e.id);
            }
            // every wall but the back stays as it was, the street door's among them
            let kept = |p: &eo_kit::pipeline::Planned| -> Vec<String> {
                let stays = |i: usize| p.frame.edges.iter().any(|e| e.index == i && e.role != "back");
                assert!(e.door.edge.is_some_and(stays), "{}: the street door's wall counts as a back wall", e.id);
                p.plan.parts.iter().filter(|q| q.is_box() && q.edge.is_some_and(stays)).map(|q| format!("{:?}", (q.edge, &q.kind, q.s0, q.s1, q.y0, q.y1, q.w0, q.w1))).collect()
            };
            let (old, new) = (kept(&before), kept(&after));
            assert!(old.len() > 20 && old == new, "{}: {} and {} parts, first change {:?}", e.id, old.len(), new.len(), old.iter().zip(&new).find(|(a, b)| a != b));
        }
        eprintln!("back walls: {homes} homes, {others} other houses");
        assert!(homes >= 3 && others >= 30, "{homes} homes, {others} others");
    }

    /// (`--house-plans`) Every room of the walk-in houses on 37th Avenue that took a floor-plan
    /// template is walked to: a body starts just inside the front door and tours the
    /// template's doorways and flights, there and back, depth first, in the game's own
    /// collision. No doorway, leaf or partition may stop it, it arrives on each room's own
    /// floor, and every room the doorways join is reached. `EO_PLAN_WALK_ALL=1`: every house
    /// on the block (else every third).
    #[test]
    fn every_room_of_the_templated_houses_on_37th_avenue_is_walked_to() {
        use eo_render::enterable::KitEntry;
        let _flags = crate::house_furnishings::house_plan_guard();
        // `EO_FRONT_WALK_FLOOR=1`: as the game plays with `--front-walk-floor` (floors raised to the walk)
        if std::env::var_os("EO_FRONT_WALK_FLOOR").is_some() {
            eo_street::grounding::set_front_walk_floor(true);
        }
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = Arc::new(eo_data::City::load(&paths).unwrap());
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
        let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        let o = eo_street::StreetOptions::load().unwrap();
        let lift = o.open_ground_lift;
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let sw = Arc::new(eo_street::StreetWorld::build(o, eo_street::StreetCity::load().unwrap(), eo_street::Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
        let construction = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
        let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
        let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
        let all = std::env::var_os("EO_PLAN_WALK_ALL").is_some();
        let mut houses: Vec<KitEntry> = vec![];
        for b in 0..kc.records.len() {
            if kc.excluded.contains(&b) || !kc.records[b].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0) {
                continue;
            }
            if let Some(e) = eo_render::enterable::kit_entry(&kc, &sw, b as u32).filter(|e| e.interior.template.is_some()) {
                houses.push(e);
            }
        }
        assert!(houses.len() >= 20, "{} templated houses on the block", houses.len());
        let (mut walked, mut rooms_total, mut failures) = (0, 0, vec![]);
        for (hi, e) in houses.iter().enumerate() {
            if !all && hi % 3 != 0 {
                continue;
            }
            let id = &kc.records[e.building as usize].id;
            let (route, reachable) = tour(e);
            let buildings = Arc::new(BuildingSet::from_city(&city, construction).with_separate_prisms(true));
            let ground: Arc<dyn eo_player::world::GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(sw.clone(), None));
            let mut cw = CollisionWorld::new(ground, buildings, 2);
            let start = route[0];
            cw.load_blocking(DVec3::new(start.x, 0.0, start.z), 60.0);
            cw.open_building(e.building, &e.ring, &e.walk, &e.barrier);
            let report = walk(&mut cw, &route);
            if std::env::var("EO_PLAN_DEBUG").is_ok_and(|v| id.ends_with(&v)) {
                let bs = e.door.basis;
                let sw_of = |x: f64, z: f64| ((x - bs.origin[0]) * bs.u[0] + (z - bs.origin[1]) * bs.u[1], (x - bs.origin[0]) * bs.n[0] + (z - bs.origin[1]) * bs.n[1]);
                let d = &e.door;
                eprintln!("DEBUG {id}: door s {:.2}..{:.2} recess {:.2}..{:.2} leaf w {:.2} sill {:.2} floors {:?}", d.s0, d.s1, d.recess_s0, d.recess_s1, (d.w0 + d.w1) / 2.0, e.sill, e.interior.floors.iter().map(|f| f.0).collect::<Vec<_>>());
                for r in &e.interior.rooms {
                    let corner = |s: f64, w: f64| bs.at(s, w);
                    let (c, a, b) = (corner((r.rect[0] + r.rect[1]) / 2.0, (r.rect[2] + r.rect[3]) / 2.0), corner(r.rect[0] + 0.25, r.rect[2] + 0.25), corner(r.rect[1] - 0.25, r.rect[3] - 0.25));
                    eprintln!("  room L{} {} {} s {:.2}..{:.2} w {:.2}..{:.2} world centre ({:.2}, {:.2}) corners ({:.2}, {:.2}) ({:.2}, {:.2}) floor {:.2}", r.storey, r.id, r.kind, r.rect[0], r.rect[1], r.rect[2], r.rect[3], c.0, c.1, a.0, a.1, b.0, b.1, e.interior.floors[r.storey].0);
                }
                for dr in &e.interior.doors {
                    eprintln!("  door L{} {}->{} at s {:.2} w {:.2} along_s {} width {:.2}", dr.storey, dr.from, dr.to, dr.at[0], dr.at[1], dr.along_s, dr.width);
                }
                for f in &e.interior.flights {
                    eprintln!("  flight L{}->L{} {}->{} foot {:.2},{:.2} head {:.2},{:.2}", f.lo, f.hi, f.bottom, f.top, f.foot[0], f.foot[1], f.head[0], f.head[1]);
                }
                for (i, w) in route.iter().enumerate().take(40) {
                    let (s, ww) = sw_of(w.x, w.z);
                    eprintln!("  wp {i}: s {s:.2} w {ww:.2} floor {:.2} room {} land {}", w.floor, w.room, w.land);
                }
                let lowest = e.interior.floors[0].0;
                let mut grid = String::new();
                let mut w = 0.5;
                while w > -9.0 {
                    grid.push_str(&format!("  paving w {w:>5.1}: "));
                    let mut s = (d.recess_s0 - 4.0).floor();
                    while s < d.recess_s1 + 4.0 {
                        let (x, z) = bs.at(s, w);
                        let hit = cw.raycast(DVec3::new(x, lowest + 1.0, z), DVec3::NEG_Y, 1.5, eo_player::world::layer::STREET, None);
                        grid.push(match hit {
                            Some(h) if !cw.physics.colliders[h.collider].collision_groups().memberships.contains(eo_player::world::layer::WORLD) => if h.point.y > lowest + 0.05 { '#' } else { '+' },
                            Some(_) => '.',
                            None => ' ',
                        });
                        s += 0.5;
                    }
                    grid.push('\n');
                    w -= 0.5;
                }
                eprintln!("  street-only surfaces near the ground storey (# above its floor, + at it, . the shell's), s from {:.1} by 0.5 m:\n{grid}", (d.recess_s0 - 4.0).floor());
                for (i, q) in &report.stalls {
                    let (s0, w0) = sw_of(route[i - 1].x, route[i - 1].z);
                    let (s1, w1) = sw_of(route[*i].x, route[*i].z);
                    let (sq, wq) = sw_of(q.x, q.z);
                    eprintln!("  stall to wp {i}: from s {s0:.2} w {w0:.2} to s {s1:.2} w {w1:.2}, body at s {sq:.2} w {wq:.2} y {:.2}", q.y);
                }
                for (name, boxes) in [("wall", &e.interior.walls), ("leaf", &e.interior.leaves), ("step", &e.interior.steps)] {
                    for b in boxes.iter() {
                        eprintln!("  {name} s {:.2}..{:.2} w {:.2}..{:.2} y {:.2}..{:.2}", b.s0, b.s1, b.w0, b.w1, b.y0, b.y1);
                    }
                }
            }
            walked += 1;
            rooms_total += reachable;
            eprintln!(
                "{id} ({}): {} of {} rooms reached, {} waypoints, {:.0} s, {} stuck, {} on a wrong floor",
                e.interior.template.unwrap_or("-"),
                report.rooms,
                reachable,
                route.len(),
                report.seconds,
                report.stuck.len(),
                report.floors.len()
            );
            for m in report.stuck.iter().chain(&report.floors).take(4) {
                eprintln!("    {m}");
            }
            if report.rooms < reachable || !report.stuck.is_empty() || !report.floors.is_empty() {
                failures.push(format!("{id}: {}/{reachable} rooms, {} stuck, {} wrong floors", report.rooms, report.stuck.len(), report.floors.len()));
            }
        }
        eprintln!("{walked} houses walked, {rooms_total} rooms");
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[derive(Clone, Copy)]
    struct Wp {
        x: f64,
        z: f64,
        floor: f64,
        /// A room's centre (counted on arrival).
        room: bool,
        /// Arrival is checked against the floor (room centres, a flight's foot and head).
        land: bool,
    }

    /// The depth-first tour of a templated house from just inside its door, and how many
    /// rooms it should reach.
    fn tour(e: &eo_render::enterable::KitEntry) -> (Vec<Wp>, usize) {
        use std::collections::{BTreeMap, BTreeSet};
        const RADIUS: f64 = 0.36;
        let inner = &e.interior;
        let d = &e.door;
        let bs = d.basis;
        let at = |s: f64, w: f64| bs.at(s, w);
        let w_leaf = (d.w0 + d.w1) / 2.0;
        let head = d.y1 + 0.2;
        let floors: Vec<f64> = inner.floors.iter().map(|f| f.0).collect();
        let ring = &e.ring;
        let in_recess = |s: f64, w: f64, k: usize| floors[k] < head && w > w_leaf - 0.05 && s > d.recess_s0 - 0.2 && s < d.recess_s1 + 0.2;
        // the rooms a body can stand in: not a flight's own room, not in the porch, inside the outline
        let rooms: BTreeMap<(usize, String), [f64; 4]> = inner
            .rooms
            .iter()
            .filter(|r| r.kind != "stair")
            .filter(|r| {
                let (s, w) = ((r.rect[0] + r.rect[1]) / 2.0, (r.rect[2] + r.rect[3]) / 2.0);
                let (x, z) = at(s, w);
                !in_recess(s, w, r.storey) && eo_player::world::point_in_ring(x, z, ring)
            })
            .map(|r| ((r.storey, r.id.clone()), r.rect))
            .collect();
        let clamp = |key: &(usize, String), s: f64, w: f64| -> (f64, f64) {
            let r = rooms[key];
            let (cs, cw) = ((r[0] + r[1]) / 2.0, (r[2] + r[3]) / 2.0);
            let (lo_s, hi_s) = if r[1] - r[0] > 2.0 * RADIUS { (r[0] + RADIUS, r[1] - RADIUS) } else { (cs, cs) };
            let (lo_w, hi_w) = if r[3] - r[2] > 2.0 * RADIUS { (r[2] + RADIUS, r[3] - RADIUS) } else { (cw, cw) };
            (s.clamp(lo_s, hi_s), w.clamp(lo_w, hi_w))
        };
        let wp = |s: f64, w: f64, k: usize, room: bool| {
            let (x, z) = at(s, w);
            Wp { x, z, floor: floors[k], room, land: room }
        };
        let land = |mut w: Wp| {
            w.room = false;
            w.land = true;
            w
        };
        // edges: doorways between two standing rooms, and flights
        let mut edges: Vec<((usize, String), (usize, String), Vec<Wp>)> = vec![];
        for dr in &inner.doors {
            let (a, b) = ((dr.storey, dr.from.clone()), (dr.storey, dr.to.clone()));
            if !rooms.contains_key(&a) || !rooms.contains_key(&b) || in_recess(dr.at[0], dr.at[1], dr.storey) {
                continue;
            }
            let side = |key: &(usize, String)| {
                let r = rooms[key];
                let c = if dr.along_s { (r[0] + r[1]) / 2.0 - dr.at[0] } else { (r[2] + r[3]) / 2.0 - dr.at[1] };
                c.signum()
            };
            // 1.25 m out: past an open leaf's end (0.87 m) and a body's radius, so the way to and
            // from the room's middle goes round a leaf standing beside the doorway
            let approach = |key: &(usize, String)| {
                let g = side(key) * 1.25;
                let (s, w) = if dr.along_s { (dr.at[0] + g, dr.at[1]) } else { (dr.at[0], dr.at[1] + g) };
                clamp(key, s, w)
            };
            let (pa, pb) = (approach(&a), approach(&b));
            let k = dr.storey;
            edges.push((a, b, vec![wp(pa.0, pa.1, k, false), wp(dr.at[0], dr.at[1], k, false), wp(pb.0, pb.1, k, false)]));
        }
        for f in &inner.flights {
            let (a, b) = ((f.lo, f.bottom.clone()), (f.hi, f.top.clone()));
            if !rooms.contains_key(&a) || !rooms.contains_key(&b) {
                continue;
            }
            edges.push((a, b, vec![land(wp(f.foot[0], f.foot[1], f.lo, false)), land(wp(f.head[0], f.head[1], f.hi, false))]));
        }
        // the start: just inside the leaf, in the entry storey's room there
        let entry = floors.iter().enumerate().min_by(|p, q| (p.1 - e.sill).abs().total_cmp(&(q.1 - e.sill).abs())).map_or(0, |p| p.0);
        let sm = (d.s0 + d.s1) / 2.0;
        let start_room = rooms
            .iter()
            .filter(|(k, _)| k.0 == entry)
            .min_by(|p, q| {
                let dist = |r: &[f64; 4]| ((r[0] + r[1]) / 2.0 - sm).hypot((r[2] + r[3]) / 2.0 - (w_leaf - 0.5)) - if r[0] <= sm && sm <= r[1] && r[2] <= w_leaf - 0.5 && w_leaf - 0.5 <= r[3] { 100.0 } else { 0.0 };
                dist(p.1).total_cmp(&dist(q.1))
            })
            .map(|(k, _)| k.clone())
            .expect("a room on the entry storey");
        let mut route = vec![wp(sm, w_leaf - 0.45, entry, false)];
        let mut seen: BTreeSet<(usize, String)> = BTreeSet::new();
        let mut used = vec![false; edges.len()];
        fn visit(
            node: &(usize, String),
            rooms: &BTreeMap<(usize, String), [f64; 4]>,
            edges: &[((usize, String), (usize, String), Vec<Wp>)],
            used: &mut [bool],
            seen: &mut BTreeSet<(usize, String)>,
            route: &mut Vec<Wp>,
            centre: &dyn Fn(&(usize, String)) -> Wp,
        ) {
            seen.insert(node.clone());
            route.push(centre(node));
            for i in 0..edges.len() {
                if used[i] || (&edges[i].0 != node && &edges[i].1 != node) {
                    continue;
                }
                used[i] = true;
                let forward = &edges[i].0 == node;
                let other = if forward { &edges[i].1 } else { &edges[i].0 };
                let mut pts = edges[i].2.clone();
                if !forward {
                    pts.reverse();
                }
                route.extend(pts.iter().copied());
                if !seen.contains(other) {
                    visit(other, rooms, edges, used, seen, route, centre);
                } else {
                    route.push(centre(other));
                }
                route.extend(pts.iter().rev().copied());
                route.push(centre(node));
            }
        }
        let centre = |k: &(usize, String)| {
            let r = rooms[k];
            let (s, w) = clamp(k, (r[0] + r[1]) / 2.0, (r[2] + r[3]) / 2.0);
            wp(s, w, k.0, true)
        };
        visit(&start_room, &rooms, &edges, &mut used, &mut seen, &mut route, &centre);
        (route, seen.len())
    }

    struct WalkReport {
        rooms: usize,
        seconds: f64,
        stuck: Vec<String>,
        floors: Vec<String>,
        /// (waypoint, where the body stood) for each stall.
        stalls: Vec<(usize, DVec3)>,
    }

    /// Walk `route` (yaw at each waypoint in turn, forward): stalls set the body down at the
    /// waypoint and are counted; rooms count once each on arrival on their own floor.
    fn walk(cw: &mut CollisionWorld, route: &[Wp]) -> WalkReport {
        let first = route[0];
        let mut p = Player::new(DVec3::new(first.x, first.floor + 0.05, first.z), 0.0);
        for _ in 0..30 {
            p.fixed_step(cw, &StepInput::default());
        }
        let (mut rooms, mut stuck, mut floors, mut stalls) = (std::collections::BTreeSet::new(), vec![], vec![], vec![]);
        let (mut best, mut since, mut frames) = (f64::MAX, 0, 0usize);
        let mut i = 1;
        while i < route.len() && frames < 60 * 60 * 20 {
            let t = route[i];
            let q = p.position(cw);
            let dist = (t.x - q.x).hypot(t.z - q.z);
            if dist < 0.2 {
                if t.land {
                    if (q.y - t.floor).abs() > 0.06 {
                        let hit = cw.raycast(q + DVec3::Y * 0.5, DVec3::NEG_Y, 1.5, eo_player::world::layer::WORLD | eo_player::world::layer::STREET, None);
                        let what = hit.map(|h| {
                            let c = &cw.physics.colliders[h.collider];
                            format!("hit y {:.2} normal y {:.2} heightfield {} groups {:?}", h.point.y, h.normal.y, c.shape().as_heightfield().is_some(), c.collision_groups().memberships)
                        });
                        floors.push(format!("waypoint {i} at ({:.2}, {:.2}): feet {:.2}, floor {:.2}; floor query {:.2}; under the feet {what:?}", t.x, t.z, q.y, t.floor, cw.floor_y(q.x, q.z)));
                    } else if t.room {
                        rooms.insert(((t.x * 10.0).round() as i64, (t.z * 10.0).round() as i64, (t.floor * 10.0).round() as i64));
                    }
                }
                i += 1;
                best = f64::MAX;
                since = 0;
                continue;
            }
            p.yaw = (t.x - q.x).atan2(t.z - q.z);
            p.fixed_step(cw, &StepInput { move_y: 1.0, ..Default::default() });
            frames += 1;
            if dist < best - 0.02 {
                best = dist;
                since = 0;
            } else {
                since += 1;
            }
            if since > 150 {
                let prev = route[i - 1];
                stuck.push(format!("stuck going to waypoint {i} ({:.2}, {:.2}) from ({:.2}, {:.2}) at ({:.2}, {:.2}, {:.2})", t.x, t.z, prev.x, prev.z, q.x, q.y, q.z));
                stalls.push((i, q));
                p = Player::new(DVec3::new(t.x, t.floor + 0.05, t.z), p.yaw);
                best = f64::MAX;
                since = 0;
            }
        }
        // a room is counted by its (rounded) centre: the tour's centre waypoints are the rooms
        let room_centres: std::collections::BTreeSet<_> = route.iter().filter(|w| w.room).map(|w| ((w.x * 10.0).round() as i64, (w.z * 10.0).round() as i64, (w.floor * 10.0).round() as i64)).collect();
        WalkReport { rooms: rooms.intersection(&room_centres).count(), seconds: frames as f64 / 60.0, stuck, floors, stalls }
    }

    #[test]
    fn a_body_goes_out_of_an_exit_and_back_on_flat_lower_and_higher_yards() {
        // one level of ground: inside the outline the house's own floors carry the body
        struct Yard(f64);
        impl eo_player::world::GroundProvider for Yard {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                self.0
            }
        }
        let basis = eo_kit::frame::Basis { origin: [0.0, -4.0], u: [-1.0, 0.0], n: [0.0, -1.0] };
        let boxed = |s0: f64, s1: f64, y0: f64, y1: f64, w0: f64, w1: f64| eo_render::enterable::BasisBox { basis, s0, s1, y0, y1, w0, w1 };
        for drop in [0.0, 1.2, -0.3_f64] {
            let threshold = (-drop).max(0.0);
            // the stairs `add_plan_exits` builds for this drop (its own test checks their limits)
            let mut walk = vec![
                [[-3.0, 0.0, -4.0], [-3.0, 0.0, 3.0], [3.0, 0.0, 3.0]],
                [[-3.0, 0.0, -4.0], [3.0, 0.0, 3.0], [3.0, 0.0, -4.0]],
            ];
            let mut barrier = vec![];
            let mut steps = vec![];
            if drop > 0.0 {
                let rise = drop / 7.0;
                steps.push(boxed(-0.457, 0.457, -drop - 0.1, 0.0, 0.0, 0.914));
                for i in 1..7 {
                    let from = 0.914 + f64::from(i - 1) * 0.27;
                    steps.push(boxed(-0.457, 0.457, -drop - 0.1, -f64::from(i) * rise, from, from + 0.27));
                }
            } else if drop < 0.0 {
                steps.push(boxed(-0.457, 0.457, 0.0, 0.15, -0.84, -0.57));
                steps.push(boxed(-0.457, 0.457, 0.0, 0.3, -0.57, -0.3));
                steps.push(boxed(-0.457, 0.457, 0.0, 0.3, -0.3, 0.0));
            }
            let way = eo_render::enterable::ExitWay {
                part: "leaf".into(),
                level: 0,
                basis,
                half_w: 0.5,
                y0: threshold,
                y1: threshold + 2.03,
                wall_m: 0.3,
                leaf: boxed(-0.45, 0.45, threshold, threshold + 2.0, -0.17, -0.13),
                knob: [0.39, threshold + 0.914],
                steps,
                guards: vec![],
            };
            let ring = [[-3.0, -4.0], [3.0, -4.0], [3.0, 3.0], [-3.0, 3.0]];
            eo_render::enterable::exit_stairs(&mut walk, &mut barrier, std::slice::from_ref(&way));
            eo_render::enterable::exit_wall(&mut barrier, ring[0], ring[1], -0.3, 3.0, std::slice::from_ref(&way));
            let mut cw = CollisionWorld::new(Arc::new(Yard(-drop)), Arc::new(eo_player::world::BuildingSet::empty()), 1);
            cw.load_blocking(DVec3::ZERO, 78.0);
            cw.open_building(1, &ring, &walk, &barrier);
            cw.step_physics();
            let mut player = Player::new(DVec3::new(0.0, 0.0, -1.0), std::f64::consts::PI);
            let forward = eo_player::StepInput { move_y: 1.0, ..Default::default() };
            let mut go = |yaw: f64, until: &dyn Fn(f64) -> bool, cw: &mut CollisionWorld| {
                player.yaw = yaw;
                for _ in 0..900 {
                    player.fixed_step(cw, &forward);
                    if until(player.position(cw).z) {
                        break;
                    }
                }
                player.position(cw)
            };
            let out = go(std::f64::consts::PI, &|z| z < -7.0, &mut cw);
            assert!(out.z < -7.0 && (out.y + drop).abs() < 0.08, "drop {drop}: out to {out:?}");
            let back = go(0.0, &|z| z > -1.5, &mut cw);
            assert!(back.z > -1.5 && back.y.abs() < 0.08, "drop {drop}: back to {back:?}");
        }
    }
}
