//! Physical targets shared by simulation, pose synthesis and attachments.
//! World positions and grip radius use metres. Y is up. A seat faces
//! (sin(yaw), 0, cos(yaw)). A surface normal points towards its user.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandAction {
    #[default]
    Reach,
    /// Open hand travelling along a supported plane.
    Sweep,
    Grip,
    Press,
    Drink,
    Carry,
    Release,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandTarget {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub up: [f32; 3],
    pub left: bool,
    pub radius_m: f32,
    pub action: HandAction,
    pub weight: f32,
    pub object_id: u64,
}

/// Only a registered, loose placement can move. A ring supports both
/// shoes at its own world elevation, independent of the actor's root.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SeatSupport {
    #[default]
    Fixed,
    Chair(u64),
    Footrest {
        height_m: f32,
        radius_m: f32,
    },
}

/// Travel of an unfastened seat as the user shifts their weight.
pub const CHAIR_TRAVEL_M: f32 = 0.08;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeatTarget {
    pub point: [f32; 3],
    pub yaw: f32,
    pub weight: f32,
    pub support: SeatSupport,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BagTarget {
    pub kind: HeldPropKind,
    pub hand: HandTarget,
    /// Grip point on the floor and the fraction of the weight it supports.
    pub support: Option<([f32; 3], f32)>,
}

impl BagTarget {
    /// A walking resident has no simulation floor height. Only the loose
    /// carry grip is then relative to the drawn feet. A supported bag,
    /// terminal, door and seated grip already use world elevation.
    pub fn on_drawn_floor(mut self, interior_y: f32, feet_y: f32) -> Self {
        if !interior_y.is_finite() && self.support.is_none() && self.hand.action == HandAction::Carry {
            self.hand.point[1] += feet_y;
        }
        self
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InteractionPose {
    pub bag: Option<BagTarget>,
    pub hand: Option<HandTarget>,
    /// The other hand's held item when the primary hand is using a fixture.
    pub carry: Option<HandTarget>,
    pub seat: Option<SeatTarget>,
    pub look_at: Option<[f32; 3]>,
    pub fatigue: f32,
    pub sociability: f32,
    pub age_years: f32,
}

mod door;
use crate::output::ID_NONE;
use crate::venues::{SmartSlotKind as Slot, Venue};
pub use door::{DoorLeaf, DoorRequest};
use std::collections::{BTreeMap, VecDeque};

type Point = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    Open,
    Sit,
    SetDown,
    Collect,
    Handle,
    Pay,
    Carry,
    Read,
    Stand,
    Rest,
}

/// One independently reservable contact. A table has one place per
/// seat, so writing to one place never evicts the neighbour's drink.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Contact {
    pub id: u64,
    pub venue: u32,
    pub action: Use,
    pub point: Point,
    pub normal: Point,
    pub radius_m: f32,
    pub reach_m: f32,
    pub owner: Option<u32>,
    pub occupant: Option<u32>,
    pub reserved: Option<u32>,
    pub waiting: VecDeque<u32>,
    pub suspended: bool,
    #[serde(skip)]
    slot: Option<u32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Claim {
    Ready,
    Queued(usize),
    Unavailable,
    OutOfReach,
}

impl Contact {
    pub fn new(
        id: u64,
        venue: u32,
        action: Use,
        point: Point,
        normal: Point,
        radius_m: f32,
        reach_m: f32,
    ) -> Self {
        Self {
            id,
            venue,
            action,
            point,
            normal,
            radius_m,
            reach_m,
            owner: None,
            occupant: None,
            reserved: None,
            waiting: VecDeque::new(),
            suspended: false,
            slot: None,
        }
    }
    fn accepts(&self, cid: u32) -> bool {
        cid != ID_NONE && self.owner.is_none_or(|o| o == cid)
    }
    pub fn reachable(&self, from: Point) -> bool {
        let [x, y, z] = self.point;
        let [a, b, c] = from;
        (x - a).powi(2) + (y - b).powi(2) + (z - c).powi(2) <= f64::from(self.reach_m).powi(2)
    }
    fn promote(&mut self) {
        if self.reserved.is_none() && self.occupant.is_none() {
            self.reserved = self.waiting.pop_front();
        }
    }
    fn release(&mut self, cid: u32) {
        self.waiting.retain(|&id| id != cid);
        if self.reserved == Some(cid) {
            self.reserved = None;
            self.suspended = false;
        }
        if self.slot.is_none() && self.occupant == Some(cid) {
            self.occupant = None;
        }
        self.promote();
    }
}

const DOOR: u32 = u32::MAX;
const CUP_GRIP_RADIUS_M: f32 = 0.041;
const SURFACE: u32 = 1 << 30;
pub fn fixture(venue: u32, slot: u32) -> u64 {
    (u64::from(venue) << 32) | u64::from(slot)
}
/// A door uses the reserved handle slot in the venue fixture namespace.
pub fn is_door_handle(id: u64) -> bool {
    id as u32 == DOOR && (id >> 32) < u64::from(u32::MAX - 2)
}

pub fn belonging(cid: u32, kind: Use) -> u64 {
    fixture(u32::MAX - 1, cid) | if kind == Use::Read { 1 << 32 } else { 0 }
}
fn ahead(mut point: Point, yaw: f64, d: f64, h: f64) -> Point {
    point[0] += yaw.sin() * d;
    point[1] += h;
    point[2] += yaw.cos() * d;
    point
}

#[derive(Default, Debug, Clone)]
pub struct Interactions {
    objects: BTreeMap<u64, Contact>,
    // One support per item. Ownership survives setting an item down.
    supports: BTreeMap<u64, u64>,
    doorways: BTreeMap<u32, door::Doorway>,
    nearby: std::collections::BTreeSet<u32>,
}

impl Interactions {
    pub fn get(&self, id: u64) -> Option<&Contact> {
        self.objects.get(&id)
    }
    pub fn contacts(&self) -> impl Iterator<Item = &Contact> {
        self.objects.values()
    }
    pub fn on_surface(&self, id: u64) -> Option<u64> {
        self.supports.get(&id).copied()
    }
    pub fn advertise(&mut self, c: Contact) -> bool {
        if !c.point.iter().chain(&c.normal).all(|x| x.is_finite())
            || !c.radius_m.is_finite()
            || c.radius_m < 0.0
            || !c.reach_m.is_finite()
            || c.reach_m <= 0.0
            || c.owner == Some(ID_NONE)
            || self.objects.contains_key(&c.id)
        {
            return false;
        }
        self.objects.insert(c.id, c);
        true
    }
    pub fn request(&mut self, cid: u32, id: u64, action: Use) -> Claim {
        let Some(c) = self.objects.get_mut(&id) else {
            return Claim::Unavailable;
        };
        if !c.accepts(cid) || c.action != action {
            return Claim::Unavailable;
        }
        if c.reserved == Some(cid) || c.occupant == Some(cid) {
            return Claim::Ready;
        }
        if let Some(i) = c.waiting.iter().position(|&id| id == cid) {
            return Claim::Queued(i + 1);
        }
        if c.occupant.is_none() && c.reserved.is_none() {
            c.reserved = Some(cid);
            Claim::Ready
        } else {
            c.waiting.push_back(cid);
            Claim::Queued(c.waiting.len())
        }
    }
    /// Arrival is checked separately from a remote reservation.
    pub fn engage(&mut self, cid: u32, id: u64, from: Point) -> Claim {
        let Some(c) = self.objects.get_mut(&id) else {
            return Claim::Unavailable;
        };
        if !c.accepts(cid)
            || c.suspended
            || c.reserved != Some(cid)
            || c.occupant.is_some_and(|o| o != cid)
        {
            return Claim::Unavailable;
        }
        if !c.reachable(from) {
            return Claim::OutOfReach;
        }
        if c.slot.is_some() && c.occupant != Some(cid) {
            return Claim::Unavailable;
        }
        c.occupant = Some(cid);
        // Picking an object up through the common contact API must also
        // release its surface. A second claimant may already be waiting.
        if let Some(table) = self.supports.remove(&id) {
            self.release(cid, table);
        }
        Claim::Ready
    }
    pub fn release(&mut self, cid: u32, id: u64) {
        // A supported object keeps both halves of the placement until
        // retrieval or cancellation. A waiting user can still walk away.
        if self.supports.contains_key(&id)
            || self.get(id).is_some_and(|o| o.action == Use::SetDown && o.occupant == Some(cid))
                && self.supports.values().any(|&surface| surface == id)
        {
            return;
        }
        if let Some(o) = self.objects.get_mut(&id) {
            o.release(cid);
        }
    }
    pub fn interrupt(&mut self, cid: u32) {
        for o in self
            .objects
            .values_mut()
            .filter(|o| o.reserved == Some(cid))
        {
            o.suspended = true;
        }
    }
    pub fn resume(&mut self, cid: u32) {
        for o in self
            .objects
            .values_mut()
            .filter(|o| o.reserved == Some(cid))
        {
            o.suspended = false;
        }
    }
    pub fn cancel(&mut self, cid: u32) {
        for o in self.objects.values_mut() {
            o.release(cid);
        }
        self.objects
            .retain(|&id, o| o.owner != Some(cid) && id != belonging(cid, Use::Carry));
        self.supports.retain(|id, _| self.objects.contains_key(id));
    }
    pub fn remove_venue(&mut self, vid: u32) {
        self.doorways.remove(&vid);
        self.objects.retain(|_, o| o.venue != vid);
        self.supports
            .retain(|id, table| self.objects.contains_key(id) && self.objects.contains_key(table));
    }
    pub fn place(&mut self, cid: u32, id: u64, table: u64, hand: Point) -> bool {
        let (Some(c), Some(t)) = (self.get(id), self.get(table)) else {
            return false;
        };
        if c.owner != Some(cid)
            || c.occupant != Some(cid)
            || c.suspended
            || c.venue != t.venue
            || !matches!(c.action, Use::Carry | Use::Read)
            || t.action != Use::SetDown
            || !t.accepts(cid)
            || t.suspended
            || t.occupant.is_some_and(|o| o != cid)
            || t.reserved.is_some_and(|o| o != cid)
            || !t.reachable(hand)
            || self.supports.values().any(|&v| v == table)
        {
            return false;
        }
        let point = t.point;
        let c = self.objects.get_mut(&id).unwrap();
        c.occupant = None;
        c.point = point;
        let t = self.objects.get_mut(&table).unwrap();
        t.reserved = Some(cid);
        t.occupant = Some(cid);
        self.supports.insert(id, table);
        true
    }
    pub fn retrieve(&mut self, cid: u32, id: u64, from: Point) -> bool {
        self.supports.contains_key(&id) && self.engage(cid, id, from) == Claim::Ready
    }
    /// Venue owns seating and lane order. Read its claims at the fixed
    /// step boundary instead of letting the animation thread arbitrate.
    pub fn move_handle(&mut self, venue: u32, point: Point, normal: Point) {
        if let Some(handle) = self.objects.get_mut(&fixture(venue, DOOR))
            && point.iter().chain(&normal).all(|x| x.is_finite())
        {
            handle.point = point;
            handle.normal = normal;
        }
    }

    pub fn sync_venue(&mut self, v: &Venue) {
        let [nx, nz] = v.door_normal;
        let mut handle = v.door_center;
        handle[1] = v.floor_y + 1.0;
        self.advertise(Contact::new(
            fixture(v.id, DOOR),
            v.id,
            Use::Open,
            handle,
            [nx, 0., nz],
            0.022,
            0.83,
        ));
        let mut seats = v.cafe.as_ref().into_iter().flat_map(|r| r.seats.iter());
        for s in &v.slots {
            let mut n = [-s.heading.sin(), 0., -s.heading.cos()];
            let id = fixture(v.id, s.id);
            let (action, point, radius) = match s.kind {
                Slot::CafeSeat => {
                    let height = seats.next().map_or(0.45, |s| s[3]);
                    if let Some(t) = v.cafe.as_ref().and_then(|r| r.tables.get(s.group as usize)) {
                        let ledge = ahead(s.pos, s.heading, 0.46, t[3]);
                        self.advertise(Contact::new(
                            fixture(v.id, SURFACE | s.id),
                            v.id,
                            Use::SetDown,
                            ledge,
                            [0., 1., 0.],
                            0.09,
                            0.78,
                        ));
                    }
                    (Use::Sit, ahead(s.pos, s.heading, 0., height), 0.22)
                }
                Slot::CheckoutRegisterShopper => {
                    let point = if let Some((offset, normal)) = v.cafe.as_ref()
                        .and_then(|r| r.counter_geometry.as_ref()).and_then(|g| g.terminal)
                    {
                        n = station_vector(s.heading, normal);
                        station_point(s, offset)
                    } else {
                        counter_contact(v, s, false)
                    };
                    (Use::Pay, point, 0.012)
                }
                Slot::CafePickup if s.group == 0 => {
                    let offset = v.cafe.as_ref().and_then(|r| r.counter_geometry.as_ref())
                        .and_then(|g| g.pickup_offsets.first()).copied().unwrap_or(0.);
                    (Use::Collect, shift_along_counter(counter_contact(v, s, true), s.heading, offset), CUP_RADIUS)
                }
                Slot::CafeCounter if s.group == crate::cafe::Work::Wipe as u16 => {
                    let at = work_surface(v, s).map_or_else(
                        || ahead(s.pos, s.heading, 0.44, 0.98),
                        |surface| surface.center,
                    );
                    (Use::Handle, at, 0.032)
                }
                Slot::CafeCounter => {
                    let (point, radius) = if let Some((offset, normal)) = v.cafe.as_ref()
                        .and_then(|r| r.counter_geometry.as_ref())
                        .and_then(|g| g.work.get(s.group as usize).copied().flatten())
                    {
                        n = station_vector(s.heading, normal);
                        (station_point(s, offset), 0.012)
                    } else {
                        (ahead(s.pos, s.heading, 0.44, 0.98), 0.032)
                    };
                    (Use::Handle, point, radius)
                }
                Slot::CheckoutRegisterCashier
                | Slot::OfficeDesk
                | Slot::CartDispenser
                | Slot::ShelfBrowseSlot => {
                    (Use::Handle, ahead(s.pos, s.heading, 0.44, 0.98), 0.032)
                }
                Slot::HomeBed => (Use::Rest, s.pos, 0.24),
                Slot::HomeDoor => (Use::Open, ahead(s.pos, s.heading, 0.35, 1.0), 0.022),
                _ => (Use::Stand, s.pos, 0.28),
            };
            let c = self
                .objects
                .entry(id)
                .or_insert_with(|| Contact::new(id, v.id, action, point, n, radius, 0.83));
            c.slot = Some(s.id);
            // A room may acquire its verified mesh after the station was
            // registered. Refresh geometry without disturbing its current
            // claimant, interruption state or waiting list.
            if v.cafe.is_some() && matches!(s.kind,
                Slot::CafeCounter | Slot::CheckoutRegisterShopper | Slot::CafePickup)
            {
                c.point = point;
                c.normal = n;
                c.radius_m = radius;
            }
            let prev = c.occupant;
            c.occupant = (!s.is_free()).then_some(s.occupant);
            if let Some(actor) = c.occupant {
                if c.reserved != Some(actor) {
                    c.suspended = false;
                }
                c.reserved = Some(actor);
                c.waiting.retain(|&id| id != actor);
            } else {
                if prev.is_some() && prev == c.reserved {
                    c.reserved = None;
                    c.suspended = false;
                }
                c.promote();
            }
        }
    }
}

use crate::cafe::CafeIntent;
use crate::life::{Citizen, CitizenLeg, LifeSim, VenueStage};
use crate::output::HeldPropKind;

const COUNTER_PLACE: u32 = 1 << 31;
const BREW_SUPPORT: u32 = 1 << 29;
const BAG_SUPPORT: u32 = 1 << 28;
fn bag_id(cid: u32) -> u64 {
    fixture(u32::MAX - 2, cid)
}
const BREW_REACH_S: f64 = 1.65;
const BREW_LIFT_S: f64 = 0.65;
const CUP_RADIUS: f32 = 0.041;

/// Probe the exposed front of a workstation along its own facing axis.
/// The closest intersection at each height wins, so a panel behind a wand
/// or a mug cannot become a target through the nearer geometry.
struct WorkProbe {
    station: Point,
    forward: [f64; 2],
    side: f64,
    top: f64,
    hits: [Option<(Point, Point)>; 21],
}

impl WorkProbe {
    fn new(room: &crate::cafe::CafeRecord, task: crate::cafe::Work, side: f64) -> Option<Self> {
        let [x, z, degrees] = *room.work.get(task.name())?;
        let heading = degrees.to_radians();
        let slab = WorkSurface::ahead_of(
            [x, 0., z], heading, [x, z, degrees], &room.solid, 0.015,
        )?;
        let (sin, cos) = heading.sin_cos();
        Some(Self {
            station: [x, 0., z],
            forward: [sin, cos],
            side,
            top: slab.center[1],
            hits: [None; 21],
        })
    }

    fn observe(&mut self, triangle: [Point; 3]) {
        let [sin, cos] = self.forward;
        let [a, b, c] = triangle.map(|p| {
            let x = p[0] - self.station[0];
            let z = p[2] - self.station[2];
            [(x * cos - z * sin) * self.side, p[1], x * sin + z * cos]
        });
        if a[0].min(b[0]).min(c[0]) > 0. || a[0].max(b[0]).max(c[0]) < 0.
            || a[2].min(b[2]).min(c[2]) > 0.83 || a[2].max(b[2]).max(c[2]) < 0.2
        {
            return;
        }
        let u: Point = std::array::from_fn(|i| b[i] - a[i]);
        let v: Point = std::array::from_fn(|i| c[i] - a[i]);
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        if cross[2].abs() < 1e-8 {
            return;
        }
        let length = cross.iter().map(|c| c * c).sum::<f64>().sqrt();
        let normal = cross.map(|q| -q * cross[2].signum() / length);
        let bottom = a[1].min(b[1]).min(c[1]);
        let top = a[1].max(b[1]).max(c[1]);
        for (i, hit) in self.hits.iter_mut().enumerate() {
            let y = self.top + 0.06 + 0.025 * i as f64;
            if y < bottom || y > top {
                continue;
            }
            let du = (-a[0] * v[1] - (y - a[1]) * v[0]) / cross[2];
            let dv = (u[0] * (y - a[1]) + u[1] * a[0]) / cross[2];
            if du < -1e-7 || dv < -1e-7 || du + dv > 1.0000001 {
                continue;
            }
            let z = a[2] + du * u[2] + dv * v[2];
            if z > 0.2 && hit.is_none_or(|(point, _)| z < point[2]) {
                *hit = Some(([0., y, z], normal));
            }
        }
    }

    fn contact(self) -> Option<(Point, Point)> {
        let score = |p: Point| (p[1] - 1.37).powi(2) + p[2].powi(2);
        self.hits.into_iter().flatten()
            .filter(|(p, n)| {
                n[2] < -0.35 && n[1] >= -0.2 && score(*p) + 0.18f64.powi(2) <= 0.80f64.powi(2)
            })
            .min_by(|(a, _), (b, _)| score(*a).total_cmp(&score(*b)))
    }
}

/// One accessible staging patch near a machine. Project the obstacles onto
/// the tangent only within the strip actually swept by the cup.
struct StagingPatch {
    surface: WorkSurface,
    depth: f64,
    side: f64,
    spans: Vec<[f64; 2]>,
    supported: bool,
}

impl StagingPatch {
    fn new(layout: &crate::cafe::CafeRecord, side: f64) -> Option<Self> {
        let station = *layout.work.get(crate::cafe::Work::Brew.name())?;
        let [x, z, degrees] = station;
        let surface = WorkSurface::ahead_of(
            [x, 0., z], degrees.to_radians(), station, &layout.solid, 0.05,
        )?;
        let depth = (surface.center[0] - x).hypot(surface.center[2] - z);
        Some(Self { surface, depth, side, spans: Vec::new(), supported: false })
    }

    fn observe(&mut self, tri: [Point; 3], low: Point, high: Point) {
        let [x, top, z] = self.surface.center;
        if high[1] < top - 0.005 || low[1] > top + 0.16 {
            return;
        }
        let [cos, _, minus_sin] = self.surface.tangent;
        let local = tri.map(|p| {
            let dx = p[0] - x;
            let dz = p[2] - z;
            [(dx * cos + dz * minus_sin) * self.side, dz * cos - dx * minus_sin]
        });
        let lo = local[0][1].min(local[1][1]).min(local[2][1]);
        let hi = local[0][1].max(local[1][1]).max(local[2][1]);
        if lo > 0.075 || hi < -0.075 {
            return;
        }
        if low[1] >= top - 0.005 && high[1] <= top + 0.002 {
            self.supported |= lo <= 0. && hi >= 0.;
        } else if high[1] > top + 0.002 {
            self.spans.push([
                local[0][0].min(local[1][0]).min(local[2][0]),
                local[0][0].max(local[1][0]).max(local[2][0]),
            ]);
        }
    }

    fn point(self) -> Option<Point> {
        if !self.supported {
            return None;
        }
        let height = self.surface.center[1] + crate::cafe_life::CUP_HALF_M;
        let reach = 0.80f64.powi(2) - (height - 1.37).powi(2) - self.depth.powi(2);
        if reach <= 0. {
            return None;
        }
        let first = (-0.18 - reach.sqrt()).max(-self.surface.half_run);
        let last = (-0.18 + reach.sqrt()).min(self.surface.half_run);
        let x = *clear_lanes(self.spans, first, last, 0.).first()?;
        Some([x, height, self.depth])
    }
}

/// Reserve only lanes with clear space for the cup, plus grasp clearance.
/// This works for lateral movement at handover and for a single staging pad.
fn clear_lanes(mut spans: Vec<[f64; 2]>, first: f64, last: f64, centre: f64) -> Vec<f64> {
    const HALF_WIDTH: f64 = 0.075;
    const SPACING: f64 = 0.15;
    spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut cursor = first;
    let mut lanes = Vec::new();
    for [lo, hi] in spans.into_iter().chain([[last + HALF_WIDTH, last + HALF_WIDTH]]) {
        let end = (lo - HALF_WIDTH).min(last);
        if cursor <= end {
            let start = centre.clamp(cursor, end);
            lanes.push(start);
            for sign in [-1., 1.] {
                let mut x = start + sign * SPACING;
                while x >= cursor && x <= end {
                    lanes.push(x);
                    x += sign * SPACING;
                }
            }
        }
        cursor = cursor.max(hi + HALF_WIDTH);
    }
    lanes.sort_by(|a, b| (a - centre).abs().total_cmp(&(b - centre).abs()));
    lanes.truncate(5);
    lanes
}

/// Measured once when the verified furnishings are placed. Coordinates
/// are relative to the station in metres: right, up, forward. The counter
/// slab alone describes neither its terminal nor the articles on top.
#[derive(Clone, Debug)]
pub struct CounterGeometry {
    pub terminal: Option<(Point, Point)>,
    pub pickup_offsets: Vec<f64>,
    /// Probed controls in the same order as the authored work stations.
    pub work: [Option<(Point, Point)>; crate::cafe::Work::ALL.len()],
    /// The computed depth of the open strip at the worker side of the slab.
    wipe_depth: Option<f64>,
    /// A clear point relative to the brewing station, on the rear counter.
    pub preparation: Option<Point>,
}

impl CounterGeometry {
    /// Input triangles are in the authored room frame (x, height, depth).
    /// Reuse the same handedness as the placed slot, including mirrored rooms.
    pub fn measure(
        layout: &crate::cafe::CafeRecord,
        mirrored: bool,
        triangles: impl IntoIterator<Item = [Point; 3]>,
    ) -> Option<Self> {
        let [left, right, front, back, top] = counter_slab(layout, true)?;
        let [pickup_x, _] = layout.pickup;
        let [till_x, till_z] = layout.till;
        let side = if mirrored { 1. } else { -1. };
        use crate::cafe::Work;
        let mut stations = [Work::Grind, Work::Brew, Work::Steam, Work::Stock, Work::Order]
            .map(|task| (task, WorkProbe::new(layout, task, side)));
        let mut staging = StagingPatch::new(layout, side);
        let mut wiping = layout.work.get(Work::Wipe.name()).and_then(|&station| {
            let [x, z, degrees] = station;
            let yaw = degrees.to_radians();
            WorkSurface::ahead_of([x, 0., z], yaw, station, &layout.solid, 0.02)
                .map(|surface| (surface, yaw, x, z))
        });
        let mut spans = Vec::new();
        let mut best = f64::INFINITY;
        let mut terminal = None;
        let mut has_surface = false;
        for tri in triangles {
            if !tri.iter().flatten().all(|p| p.is_finite()) {
                continue;
            }
            let low: Point = std::array::from_fn(|i| tri[0][i].min(tri[1][i]).min(tri[2][i]));
            let high: Point = std::array::from_fn(|i| tri[0][i].max(tri[1][i]).max(tri[2][i]));
            if let Some(patch) = &mut staging {
                patch.observe(tri, low, high);
            }
            if high[1] > 0.9 && low[1] < 1.55 {
                for (_, probe) in &mut stations {
                    if let Some(probe) = probe
                        && low[0] <= probe.station[0] + 0.83 && high[0] >= probe.station[0] - 0.83
                        && low[2] <= probe.station[2] + 0.83 && high[2] >= probe.station[2] - 0.83
                    {
                        probe.observe(tri);
                    }
                }
            }
            if high[2] < front || low[2] > back || high[0] < left || low[0] > right {
                continue;
            }
            // Require the actual slab. Other installed furniture must
            // not suppress the record fallback when this pack is absent.
            if low[1] >= top - 0.005 && high[1] <= top + 0.002 {
                has_surface |= low[0] <= pickup_x && high[0] >= pickup_x;
                continue;
            }
            if let Some((surface, yaw, _, _)) = wiping
                && high[1] > top + 0.003 && low[1] < top + 0.09
            {
                // Sweep the palm and the extended fingers as a single
                // footprint. The knuckles sit near the edge; the fingers
                // reach farther across the top and must clear the display.
                let (sin, cos) = yaw.sin_cos();
                let local = tri.map(|p| {
                    let x = p[0] - surface.center[0];
                    let z = p[2] - surface.center[2];
                    [cos * x - sin * z, sin * x + cos * z]
                });
                let overlaps = |i: usize, a: f64, b: f64| {
                    local.iter().any(|p| p[i] >= a) && local.iter().any(|p| p[i] <= b)
                };
                if overlaps(0, -0.24, 0.24) && overlaps(1, -0.035, 0.13) {
                    wiping = None;
                }
            }
            // Project the entire triangle, not just its vertices. A thin
            // shelf can span a lane even if both ends lie outside the path.
            if high[1] > top + 0.002 && low[1] < top + 0.16 {
                spans.push([low[0], high[0]]);
            }
            if high[0] < till_x - 0.24 || low[0] > till_x + 0.24 || high[1] < top + 0.12 {
                continue;
            }
            let point: Point = std::array::from_fn(|i| (tri[0][i] + tri[1][i] + tri[2][i]) / 3.);
            let x = (point[0] - till_x) * side;
            let z = point[2] - till_z;
            if x.abs() > 0.24 || point[2] < front || point[2] > back
                || point[1] < top + 0.12 || point[1] > top + 0.50
            {
                continue;
            }
            let a: Point = std::array::from_fn(|i| tri[1][i] - tri[0][i]);
            let b: Point = std::array::from_fn(|i| tri[2][i] - tri[0][i]);
            let cross: Point = std::array::from_fn(|i| {
                a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]
            });
            let area = cross.iter().map(|x| x * x).sum::<f64>().sqrt();
            if area < 0.0002 {
                continue;
            }
            // Mirrored placement reverses winding in the authored frame.
            let sign = if cross[2] > 0. { -1. } else { 1. };
            let normal = cross.map(|q| q * sign / area);
            if normal[2] > -0.35 || normal[1] < -0.1
                || (x + 0.18).powi(2) + (point[1] - 1.37).powi(2) + z * z > 0.80f64.powi(2)
            {
                continue;
            }
            let score = x * x + (point[1] - top - 0.24).powi(2)
                + 0.15 * (point[2] - front).powi(2) + 0.01 * (1. + normal[2]);
            if score < best {
                best = score;
                terminal = Some(([x, point[1], z], [normal[0] * side, normal[1], normal[2]]));
            }
        }
        if !has_surface {
            return None;
        }
        let preparation = staging.and_then(StagingPatch::point);
        let mut work = [None; Work::ALL.len()];
        for (task, probe) in stations {
            work[task as usize] = probe.and_then(WorkProbe::contact);
        }
        let wipe_depth = wiping.map(|(surface, _, x, z)| {
            (surface.center[0] - x).hypot(surface.center[2] - z)
        });
        // The cup rim is 45.5 mm. Allow another 29.5 mm for the gripping
        // fingers and the finite clearance at the two counter edges.
        const HALF_WIDTH: f64 = 0.075;
        // Only offer straight lanes both actors can reach from their
        // authored marks. Mirroring can change which hand has more room.
        let mut first = left + HALF_WIDTH;
        let mut last = right - HALF_WIDTH;
        let [worker_x, worker_z, degrees] = *layout.work.get(crate::cafe::Work::Serve.name())?;
        let yaw = degrees.to_radians();
        let inset = 0.09f64.min((back - front) * 0.5);
        let height = top + crate::cafe_life::CUP_HALF_M;
        for (x, z, contact_z) in [
            (pickup_x - 0.18 * side, layout.pickup[1], front + inset),
            (worker_x - 0.18 * side * yaw.cos(), worker_z + 0.18 * side * yaw.sin(), back - inset),
        ] {
            let room = 0.80f64.powi(2) - (height - 1.37).powi(2) - (contact_z - z).powi(2);
            if room <= 0. {
                return Some(Self { terminal, pickup_offsets: Vec::new(), work, wipe_depth, preparation });
            }
            first = first.max(x - room.sqrt());
            last = last.min(x + room.sqrt());
        }
        let pickup_offsets = clear_lanes(spans, first, last, pickup_x).into_iter()
            .map(|x| (x - pickup_x) * side)
            .collect();
        Some(Self { terminal, pickup_offsets, work, wipe_depth, preparation })
    }
}

/// A reachable patch on an authored solid. The tangent is in world space,
/// the bounds come from the solid in the same coordinates as the station.
#[derive(Clone, Copy)]
struct WorkSurface {
    center: Point,
    tangent: Point,
    half_run: f64,
}

impl WorkSurface {
    fn ahead_of(
        station: Point,
        yaw: f64,
        [x, z, degrees]: [f64; 3],
        solids: &[[f64; 5]],
        pad: f64,
    ) -> Option<Self> {
        let (dx, dz) = degrees.to_radians().sin_cos();
        let ray = |p: f64, dir: f64, low: f64, high: f64| {
            if dir.abs() < 1e-6 {
                return (low <= p && p <= high).then_some((f64::NEG_INFINITY, f64::INFINITY));
            }
            let a = (low - p) / dir;
            let b = (high - p) / dir;
            Some((a.min(b), a.max(b)))
        };
        let mut nearest = f64::INFINITY;
        let mut hit = None;
        for &[left, right, front, back, height] in solids {
            let Some((x0, x1)) = ray(x, dx, left + pad, right - pad) else {
                continue;
            };
            let Some((z0, z1)) = ray(z, dz, front + pad, back - pad) else {
                continue;
            };
            let near = x0.max(z0);
            let far = x1.min(z1);
            if !near.is_finite()
                || near < 0.
                || near >= nearest
                || near > far
                || right - left <= 2. * pad
                || back - front <= 2. * pad
                || height <= 0.
            {
                continue;
            }
            let d = (near + pad).min(far);
            let Some((a, b)) = ray(x + dx * d, dz, left + pad, right - pad) else {
                continue;
            };
            let Some((c, e)) = ray(z + dz * d, -dx, front + pad, back - pad) else {
                continue;
            };
            nearest = near;
            hit = Some(Self {
                center: ahead(station, yaw, d, height),
                tangent: [yaw.cos(), 0., -yaw.sin()],
                half_run: (-a.max(c)).min(b.min(e)).max(0.0),
            });
        }
        hit
    }

    /// The hand sweeps across the support and lifts when the task ends. Task
    /// progress is the simulation clock, including pauses and preemption.
    fn sweep(&self, elapsed: f64, duration: f64, effort: f64, span: f64) -> (Point, f32) {
        let progress = (elapsed / duration).clamp(0., 1.);
        let reach = self.half_run.min(span);
        // Vary the number of strokes, keeping both ends at a natural rest.
        let passes = (duration * effort).max(1.);
        let phase = std::f64::consts::TAU * progress * passes;
        let ramp = |t: f64| {
            let f = (t / 0.45).clamp(0., 1.);
            f * f * (3. - 2. * f)
        };
        let envelope = ramp(elapsed) * ramp(duration - elapsed);
        let travel = reach * (0.8 * phase.sin() - 0.2) * envelope;
        let point = [0, 1, 2].map(|i| self.center[i] + travel * self.tangent[i]);
        (point, envelope as f32)
    }
}

fn work_surface(v: &Venue, s: &crate::venues::SmartObjectSlot) -> Option<WorkSurface> {
    let r = v.cafe.as_ref()?;
    let task = *crate::cafe::Work::ALL.get(s.group as usize)?;
    let station = *r.work.get(task.name())?;
    let Some(geometry) = &r.counter_geometry else {
        return WorkSurface::ahead_of(s.pos, s.heading, station, &r.solid, 0.065);
    };
    let mut surface = WorkSurface::ahead_of(s.pos, s.heading, station, &r.solid, 0.02)?;
    surface.center = ahead(s.pos, s.heading, geometry.wipe_depth?, surface.center[1] - s.pos[1]);
    Some(surface)
}

fn countertop(v: &Venue, pickup: bool) -> Option<[f64; 5]> {
    counter_slab(v.cafe.as_ref()?, pickup)
}

fn counter_slab(layout: &crate::cafe::CafeRecord, pickup: bool) -> Option<[f64; 5]> {
    let [x, z] = if pickup { layout.pickup } else { layout.till };
    layout
        .solid
        .iter()
        .filter(|r| r[0] <= x && x <= r[1] && r[2] >= z && r[2] - z < 0.8)
        .min_by(|a, b| a[2].total_cmp(&b[2]))
        .copied()
}

fn station_vector(yaw: f64, [right, up, forward]: Point) -> Point {
    let (sin, cos) = yaw.sin_cos();
    [right * cos + forward * sin, up, forward * cos - right * sin]
}

fn station_point(slot: &crate::venues::SmartObjectSlot, offset: Point) -> Point {
    let delta = station_vector(slot.heading, offset);
    std::array::from_fn(|i| slot.pos[i] + delta[i])
}

fn shift_along_counter(mut point: Point, heading: f64, offset: f64) -> Point {
    point[0] += heading.cos() * offset;
    point[2] -= heading.sin() * offset;
    point
}

fn counter_contact(v: &Venue, s: &crate::venues::SmartObjectSlot, pickup: bool) -> Point {
    let fallback = ahead(s.pos, s.heading, if pickup { 0.46 } else { 0.44 }, 1.02);
    let Some(layout) = &v.cafe else {
        return fallback;
    };
    let z = if pickup {
        layout.pickup[1]
    } else {
        layout.till[1]
    };
    let Some([_, _, front, back, height]) = countertop(v, pickup) else {
        return fallback;
    };
    // The contact is on the actual near edge. Opposite-side work and
    // guest targets are transformed by the same placed slot.
    let inset = if pickup { 0.09_f64 } else { 0.08_f64 };
    let h = if pickup {
        crate::cafe_life::CUP_HALF_M
    } else {
        0.012
    };
    ahead(
        s.pos,
        s.heading,
        front - z + inset.min((back - front) * 0.5),
        height + h,
    )
}

/// A moving worker can carry a drink, but cannot operate a fixed station.
fn at_work_station(v: &Venue, actor: &Citizen) -> Option<crate::venues::SlotId> {
    let CitizenLeg::InVenue {
        nav_idx,
        ref nav_path,
        slot_id: Some(work),
        ..
    } = actor.leg
    else {
        return None;
    };
    let mark = v.slots.get(work as usize)?;
    if nav_idx < nav_path.len() || actor.speed > 0.08 || (actor.yaw - mark.heading).cos() < 0.99 {
        return None;
    }
    Some(mark.id)
}

// The cup moves from the service edge to an accessible place at pickup.
fn serving_grip(objects: &Interactions, v: &Venue, actor: &Citizen, shoulder: Point) -> Option<Point> {
    at_work_station(v, actor)?;
    let slot = v
        .slots
        .iter()
        .find(|s| s.kind == Slot::CafePickup && s.group == 0)?;
    let [_, _, front, back, height] = countertop(v, true)?;
    let z = v.cafe.as_ref()?.pickup[1];
    let target = ahead(
        slot.pos,
        slot.heading,
        back - z - 0.09f64.min((back - front) * 0.5),
        height + crate::cafe_life::CUP_HALF_M,
    );
    let target = if v.cafe.as_ref()?.counter_geometry.is_some() {
        let (_, offset) = objects.next_pad(v)?;
        shift_along_counter(target, slot.heading, offset)
    } else {
        target
    };
    let distance = target
        .iter()
        .zip(shoulder)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>();
    (distance < 0.80 * 0.80).then_some(target)
}

fn brew_support(v: &Venue) -> Option<Point> {
    let offset = v.cafe.as_ref()?.counter_geometry.as_ref()?.preparation?;
    let station = v.slots.iter().find(|s| {
        s.kind == Slot::CafeCounter && s.group == crate::cafe::Work::Brew as u16
    })?;
    Some(station_point(station, offset))
}

fn making_for(v: &Venue, worker: u32) -> Option<u32> {
    use crate::cafe::Work;
    let counter = v.counter.as_ref()?;
    let preparing = matches!(counter.work, Work::Brew | Work::Steam) && brew_support(v).is_some();
    (counter.barista == worker && (counter.work == Work::Serve || preparing))
        .then_some(counter.making?)
        .filter(|cup| cup.guest != ID_NONE)
        .map(|cup| cup.guest)
}

/// The covered cup is supported while the drink is being prepared. Lift
/// before leaving the machine, so neither recipe spawns a cup in mid-stride.
pub(crate) fn worker_holds_drink(v: &Venue, worker: u32) -> bool {
    use crate::cafe::Work;
    let Some(counter) = &v.counter else { return false };
    making_for(v, worker).is_some()
        && (matches!(counter.work, Work::Serve | Work::Steam)
            || counter.work == Work::Brew && counter.left <= BREW_LIFT_S)
}

impl Interactions {
    /// The preparing worker owns the physical item until it crosses the
    /// counter. Its identity is the order owner, even on the preparation pad.
    fn stage_brew(&mut self, v: &Venue) {
        let Some(counter) = &v.counter else { return };
        if counter.work != crate::cafe::Work::Brew {
            return;
        }
        let Some(guest) = making_for(v, counter.barista) else { return };
        let id = belonging(guest, Use::Carry);
        if self.objects.contains_key(&id) {
            return;
        }
        let Some(point) = brew_support(v) else { return };
        let pad = fixture(v.id, BREW_SUPPORT);
        let mut support = Contact::new(pad, v.id, Use::SetDown, point, [0., 1., 0.], 0.06, 0.82);
        support.reserved = Some(counter.barista);
        support.occupant = Some(counter.barista);
        let mut item = Contact::new(id, v.id, Use::Carry, point, [0., 1., 0.], CUP_RADIUS, 0.8);
        item.owner = Some(counter.barista);
        item.reserved = Some(counter.barista);
        if self.advertise(item) {
            self.objects.insert(pad, support);
            self.supports.insert(id, pad);
        }
    }

    /// Keep the collection mark until the cup has cleared the counter.
    pub(crate) fn pickup_complete(&self, actor: &Citizen, floor: f64) -> bool {
        self.get(belonging(actor.id, Use::Carry)).is_some_and(|cup| {
            cup.occupant == Some(actor.id) && cup.point == grip(actor, floor, false, false)
        })
    }

    /// Use the same clear corridor for the service grip and the pickup pad.
    fn next_pad(&self, v: &Venue) -> Option<(u32, f64)> {
        let room = v.cafe.as_ref()?;
        let offsets = room.counter_geometry.as_ref()
            .map_or(&[0., -0.13, 0.13, -0.26, 0.26][..], |g| g.pickup_offsets.as_slice());
        let space = countertop(v, true).map_or(0., |[lo, hi, _, _, _]| {
            (room.pickup[0] - lo).min(hi - room.pickup[0]) - f64::from(CUP_RADIUS)
        });
        offsets.iter().copied().enumerate().find_map(|(i, offset)| {
            let index = i as u32;
            ((room.counter_geometry.is_some() || offset.abs() <= space.max(0.))
                && self.get(fixture(v.id, COUNTER_PLACE | index))
                .is_none_or(|p| p.occupant.is_none() && p.reserved.is_none()))
                .then_some((index, offset))
        })
    }

    // Reserve a distinct support for each completed order. The stable cup id
    // survives transfer from the person serving it to the customer's hand.
    fn handover(&mut self, v: &Venue, dt: f64) {
        let Some(counter) = &v.counter else { return };
        if counter.ready.is_empty() {
            return;
        }
        let Some(slot) = v
            .slots
            .iter()
            .find(|s| s.kind == Slot::CafePickup && s.group == 0)
        else {
            return;
        };
        let center = counter_contact(v, slot, true);
        for order in &counter.ready {
            let guest = order.guest;
            if guest == ID_NONE {
                continue;
            }
            let id = belonging(guest, Use::Carry);
            if self.on_surface(id).is_none() {
                if self
                    .get(id)
                    .is_some_and(|o| o.owner != Some(counter.barista))
                {
                    continue;
                }
                let Some((index, offset)) = self.next_pad(v) else {
                    continue;
                };
                let pad = fixture(v.id, COUNTER_PLACE | index);
                let dest = shift_along_counter(center, slot.heading, offset);
                let support = self.objects.entry(pad).or_insert_with(|| {
                    Contact::new(pad, v.id, Use::SetDown, dest, [0., 1., 0.], 0.06, 0.82)
                });
                support.occupant = Some(guest);
                support.reserved = Some(guest);
                let prior = self
                    .get(id)
                    .map(|o| o.point)
                    .filter(|p| (p[0] - dest[0]).hypot(p[2] - dest[2]) < 0.8);
                let mut cup = Contact::new(
                    id,
                    v.id,
                    Use::Carry,
                    prior.unwrap_or(dest),
                    [0., 1., 0.],
                    CUP_RADIUS,
                    0.82,
                );
                cup.point[1] = dest[1];
                cup.owner = Some(guest);
                cup.reserved = Some(guest);
                self.objects.insert(id, cup);
                self.supports.insert(id, pad);
                continue;
            }
            let Some(dest) = self
                .on_surface(id)
                .and_then(|p| self.get(p))
                .map(|o| o.point)
            else {
                continue;
            };
            let Some(cup) = self.objects.get_mut(&id) else {
                continue;
            };
            let remaining = (dest[0] - cup.point[0]).hypot(dest[2] - cup.point[2]);
            let fraction = (dt * 0.8 / remaining.max(0.00001)).clamp(0., 1.);
            for (coord, end) in cup.point.iter_mut().zip(dest) {
                *coord += (end - *coord) * fraction;
            }
        }
    }
}

impl LifeSim {
    pub(crate) fn served_cup(&self, c: &Citizen) -> Option<Point> {
        let v = self.venues.get(self.cafe_decision(c.id)?.venue)?;
        let owner = making_for(v, c.id).unwrap_or(c.id);
        let id = belonging(owner, Use::Carry);
        let support = self.interactions.on_surface(id)?;
        if support as u32 & COUNTER_PLACE == 0 && support != fixture(v.id, BREW_SUPPORT) {
            return None;
        }
        let item = self.interactions.get(id)?;
        (item.owner == Some(c.id) && item.occupant.is_none()).then_some(item.point)
    }
}

// The drink is still in the server's hand during the reach. Move the
// physical object through the reach instead of switching immediately
// between the carried socket and the release point on the counter.
fn move_grasp(from: Point, to: Point, distance: f64) -> Point {
    let delta: Point = std::array::from_fn(|i| to[i] - from[i]);
    let length = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    if length <= distance || length <= f64::EPSILON {
        return to;
    }
    std::array::from_fn(|i| from[i] + delta[i] * distance / length)
}

fn reach_base(c: &Citizen, floor: f64, seated: bool) -> f64 {
    if seated && c.y.is_finite() {
        c.y
    } else {
        floor
    }
}

fn grip(c: &Citizen, floor: f64, seated: bool, phone: bool) -> Point {
    let mut p = ahead(
        [c.pos[0], reach_base(c, floor, seated), c.pos[1]],
        c.yaw,
        if phone { 0.34 } else { 0.28 },
        if seated { 0.91 } else { 1.06 } + if phone { 0.16 } else { 0.0 },
    );
    let lateral = if phone { 0.13 } else { 0.21 };
    p[0] -= lateral * c.yaw.cos();
    p[2] += lateral * c.yaw.sin();
    p
}
fn bag_grip(c: &Citizen, left: bool) -> Point {
    let side = if left { 0.36 } else { -0.36 };
    let floor = if c.y.is_finite() { c.y } else { 0. };
    let height = 0.79 - 0.17 * f64::from(crate::cafe_life::seat_fraction(&c.leg));
    let mut point = ahead([c.pos[0], floor, c.pos[1]], c.yaw, 0.05, height);
    point[0] += side * c.yaw.cos();
    point[2] -= side * c.yaw.sin();
    point
}

fn bag_target(c: &Citizen, kind: HeldPropKind, origin: [f64; 2], surface: Option<&Contact>) -> BagTarget {
    let local = |p: Point| [(p[0] - origin[0]) as f32, p[1] as f32, (p[2] - origin[1]) as f32];
    let mut hand = HandTarget {
        point: local(bag_grip(c, true)),
        normal: [0., 1., 0.],
        up: [0., 1., 0.],
        left: true,
        radius_m: 0.024,
        action: HandAction::Carry,
        weight: 1.,
        object_id: bag_id(c.id),
    };
    let support = surface.map(|floor| {
        let point = local(floor.point);
        let t = ((crate::cafe_life::seat_fraction(&c.leg) - 0.45) / 0.40).clamp(0., 1.);
        let rest = t * t * (3. - 2. * t);
        hand.point = std::array::from_fn(|i| hand.point[i] + (point[i] - hand.point[i]) * rest);
        if rest == 1. {
            hand.action = HandAction::Release;
            hand.weight = 0.;
        }
        (point, rest)
    });
    BagTarget { kind, hand, support }
}

impl Interactions {
    fn sync_bag(&mut self, c: &Citizen, v: &Venue, kind: HeldPropKind, slot: Option<u32>) {
        let id = bag_id(c.id);
        let hand = bag_grip(c, true);
        if self.get(id).is_none() {
            let mut item = Contact::new(id, v.id, Use::Carry, hand, [0., 1., 0.], 0.024, 0.8);
            item.owner = Some(c.id);
            self.advertise(item);
            self.request(c.id, id, Use::Carry);
            self.engage(c.id, id, hand);
        }
        let fraction = crate::cafe_life::seat_fraction(&c.leg);
        if self.on_surface(id).is_some() {
            if fraction > 0.45 || !self.retrieve(c.id, id, hand) {
                return;
            }
        }
        if let Some(item) = self.objects.get_mut(&id) {
            item.point = hand;
        }
        if fraction <= 0.45 {
            return;
        }
        let Some(seat) = slot.and_then(|s| v.slots.get(s as usize))
            .filter(|s| s.kind == Slot::CafeSeat && s.occupant == c.id) else {
            return;
        };
        // Try the space outside the chair, then beside the hip. Keep the
        // bag's long axis along the seat and the same clearance at each spot.
        let surface = fixture(v.id, BAG_SUPPORT | seat.id);
        for side in [0.47, 0.36, 0.32] {
            let mut point = ahead(seat.pos, seat.heading, 0.05, 0.);
            point[0] += side * seat.heading.cos();
            point[2] -= side * seat.heading.sin();
            point[1] = v.floor_y + if kind == HeldPropKind::Briefcase { 0.35 } else { 0.36 };
            let floor = Contact::new(surface, v.id, Use::SetDown, point, [0., 1., 0.], 0.22, 0.64);
            let distance = |p: Point| (point[0] - p[0]).hypot(point[2] - p[2]);
            if !floor.reachable(hand)
                || !v.storage_clear([point[0], point[2]], f64::from(floor.radius_m))
                || v.slots.iter().any(|s| s.id != seat.id && distance(s.pos) < 0.48)
                || self.contacts().any(|o| {
                    o.venue == v.id && o.action == Use::SetDown
                        && o.occupant.is_some() && distance(o.point) < 0.44
                })
            {
                continue;
            }
            // A previous occupant may have used a different clear spot.
            if let Some(old) = self.objects.get_mut(&surface) {
                if old.occupant.is_some() || old.reserved.is_some() {
                    return;
                }
                old.point = point;
            } else {
                self.advertise(floor);
            }
            self.place(c.id, id, surface, hand);
            break;
        }
    }
}

impl LifeSim {
    pub(crate) fn sync_interactions(&mut self, dt: f64) {
        let mut objects = std::mem::take(&mut self.interactions);
        let mut seen = std::collections::BTreeSet::new();
        for d in self.active_cafe_decisions() {
            let Some(c) = self.citizens.get(d.actor_index).filter(|c| c.id == d.cid) else {
                continue;
            };
            let Some(v) = self.venues.get(d.venue) else {
                continue;
            };
            if seen.insert(d.venue) {
                objects.sync_venue(v);
                objects.stage_brew(v);
                objects.handover(v, dt);
            }
            if d.interrupted {
                objects.interrupt(c.id);
                continue;
            }
            // The same moving latch that the player can grasp. A second
            // walker can pass through an open door without grabbing it.
            let door = fixture(v.id, DOOR);
            let shoulder = [
                c.pos[0] - 0.18 * c.yaw.cos(),
                v.floor_y + 1.37,
                c.pos[1] + 0.18 * c.yaw.sin(),
            ];
            let reaching = matches!(
                d.intent,
                CafeIntent::Approach | CafeIntent::Enter | CafeIntent::Leave
            ) || d.staff
                && matches!(
                    c.leg,
                    CitizenLeg::InVenue {
                        stage: VenueStage::CafeEnter | VenueStage::ExitVenue,
                        ..
                    }
                );
            if reaching
                && objects.door_leaf(v.id).is_none_or(|leaf| !leaf.passable())
                && let Some(grasp) = objects.get(door).and_then(|o| {
                    let entering = !d.staff && matches!(d.intent, CafeIntent::Approach | CafeIntent::Enter);
                    door::approach_grip(c, v.floor_y, o, entering)
                })
            {
                objects.grasp_door(v, c, d.staff, grasp, dt);
            } else {
                objects.release_door(v.id, c.id);
            }
            let CitizenLeg::InVenue {
                venue_id,
                stage,
                slot_id,
                ..
            } = c.leg
            else {
                continue;
            };
            if venue_id != v.id {
                continue;
            }
            if let Some(kind) = self.cafe_bag(c) {
                objects.sync_bag(c, v, kind, slot_id);
            }
            let seated = matches!(stage, VenueStage::CafeSeated | VenueStage::CafeStandUp);
            let (_, put) = self.manner(c);
            for kind in [Use::Carry, Use::Read] {
                let phone = kind == Use::Read;
                let order = if phone { None } else { making_for(v, c.id) };
                let id = belonging(order.unwrap_or(c.id), kind);
                let held = c.held_prop
                    == if phone {
                        HeldPropKind::Phone
                    } else {
                        HeldPropKind::CoffeeCup
                    };
                let serving = order
                    .filter(|_| v.counter.as_ref().is_some_and(|w| w.work == crate::cafe::Work::Serve))
                    .and_then(|_| serving_grip(&objects, v, c, shoulder));
                let hand = serving.unwrap_or_else(|| grip(c, v.floor_y, seated, phone));
                if held {
                    if objects.get(id).is_none() {
                        let mut item = Contact::new(
                            id,
                            v.id,
                            kind,
                            hand,
                            [0., 1., 0.],
                            if phone { 0.018 } else { CUP_GRIP_RADIUS_M },
                            0.8,
                        );
                        item.owner = Some(c.id);
                        objects.advertise(item);
                    }
                    if objects.on_surface(id).is_some() && !objects.retrieve(c.id, id, hand) {
                        continue;
                    }
                    if let Some(o) = objects.objects.get_mut(&id) {
                        o.point = if order.is_some() {
                            move_grasp(o.point, hand, dt * if serving.is_some() { 0.57 } else { 0.99 })
                        } else if !phone && stage == VenueStage::CafePickup {
                            // Draw the cup clear of the slab before lowering it to the
                            // carry socket. The guest stays at the mark throughout.
                            let mut target = hand;
                            if o.point[0] != hand[0] || o.point[2] != hand[2] {
                                target[1] = target[1].max(o.point[1]);
                            }
                            move_grasp(o.point, target, dt * 0.99)
                        } else {
                            hand
                        };
                        o.venue = v.id;
                    }
                    objects.request(c.id, id, kind);
                    objects.engage(c.id, id, hand);
                } else if let Some(o) = objects.get(id) {
                    if phone {
                        objects.objects.remove(&id);
                        continue;
                    }
                    if o.occupant == Some(c.id)
                        && put.iter().all(|v| v.is_finite())
                        && let Some(s) = slot_id
                    {
                        let surface = fixture(venue_id, SURFACE | s);
                        if let Some(t) = objects.objects.get_mut(&surface) {
                            t.point = put;
                        }
                        objects.place(c.id, id, surface, hand);
                    }
                }
            }
        }
        // Fixture geometry stays sparse. Other venues advertise only while
        // a physical resident is using them, including the final release.
        let mut nearby = std::collections::BTreeSet::new();
        for c in &self.citizens {
            if !c.materialized {
                continue;
            }
            let CitizenLeg::InVenue { venue_id, .. } = c.leg else {
                continue;
            };
            let Some(v) = self.venues.get(venue_id).filter(|v| v.counter.is_none()) else {
                continue;
            };
            if nearby.insert(venue_id) {
                objects.sync_venue(v);
            }
            if self.resident_interrupted(c.id) {
                objects.interrupt(c.id);
            }
        }
        let previous = std::mem::replace(&mut objects.nearby, nearby);
        for vid in previous {
            if !objects.nearby.contains(&vid) && !seen.contains(&vid) {
                objects.remove_venue(vid);
            }
        }
        self.interactions = objects;
    }

    // Ordinary checkout, office, home and retail fixtures use the same
    // occupancy and reach tests as a dining venue. Only engage a fixture once
    // the resident has reached the claimed mark.
    fn fixture_pose(&self, c: &Citizen, origin: [f64; 2]) -> Option<InteractionPose> {
        let CitizenLeg::InVenue {
            venue_id,
            slot_id: Some(slot),
            nav_idx,
            ref nav_path,
            ..
        } = c.leg
        else {
            return None;
        };
        if nav_idx < nav_path.len()
            || !c.materialized
            || c.speed > 0.25 && !crate::cafe_life::on_a_chair(&c.leg)
        {
            return None;
        }
        let v = self.venues.get(venue_id)?;
        let target = self.interactions.get(fixture(venue_id, slot))?;
        let s = v.slots.get(slot as usize)?;
        if s.occupant != c.id
            || target.occupant != Some(c.id)
            || target.suspended && target.action != Use::Sit
            || (c.pos[0] - s.pos[0]).hypot(c.pos[1] - s.pos[2]) > 0.32
        {
            return None;
        }
        let local = |p: Point| {
            [
                (p[0] - origin[0]) as f32,
                p[1] as f32,
                (p[2] - origin[1]) as f32,
            ]
        };
        let mut pose = InteractionPose {
            sociability: c.personality.sociability,
            ..Default::default()
        };
        if let Some(d) = self.cafe_decision(c.id) {
            pose.fatigue = d.fatigue;
            pose.age_years = d.age_years;
        }
        if target.action == Use::Sit {
            pose.seat = Some(SeatTarget {
                point: local(target.point),
                yaw: s.heading as f32,
                weight: crate::cafe_life::seat_fraction(&c.leg),
                ..Default::default()
            });
            return Some(pose);
        }
        let action = match target.action {
            Use::Pay => HandAction::Press,
            Use::Open => HandAction::Grip,
            Use::Handle if s.kind == Slot::CartDispenser => HandAction::Grip,
            Use::Handle => HandAction::Reach,
            _ => return None,
        };
        let shoulder = [
            c.pos[0] - 0.18 * c.yaw.cos(),
            v.floor_y + 1.37,
            c.pos[1] + 0.18 * c.yaw.sin(),
        ];
        if !target.reachable(shoulder) {
            return None;
        }
        let point = local(target.point);
        pose.look_at = Some(point);
        pose.hand = Some(HandTarget {
            point,
            normal: target.normal.map(|n| n as f32),
            up: [0., 1., 0.],
            left: false,
            radius_m: target.radius_m,
            object_id: target.id,
            action,
            weight: 1.,
        });
        Some(pose)
    }

    pub(crate) fn interaction_pose(
        &self,
        c: &Citizen,
        origin: [f64; 2],
    ) -> Option<InteractionPose> {
        if !self.enable_cafe_life {
            return None;
        }
        if !self.cafe_active(c.id) {
            let mut pose = self.fixture_pose(c, origin);
            if let Some(kind) = self.cafe_bag(c) && c.held_prop != kind {
                let pose = pose.get_or_insert_default();
                pose.bag = Some(bag_target(c, kind, origin, None));
            }
            return pose;
        }
        let d = self.cafe_decision(c.id)?;
        if matches!(d.intent, CafeIntent::Consider)
            || d.outcome == crate::cafe::CafeOutcome::Departed
        {
            return None;
        }
        let v = self.venues.get(d.venue)?;
        let local = |p: Point| {
            [
                (p[0] - origin[0]) as f32,
                p[1] as f32,
                (p[2] - origin[1]) as f32,
            ]
        };
        let mut pose = InteractionPose {
            fatigue: d.fatigue,
            sociability: c.personality.sociability,
            age_years: d.age_years,
            ..Default::default()
        };
        if let Some(kind) = self.cafe_bag(c) {
            let support = self.interactions.on_surface(bag_id(c.id))
                .and_then(|id| self.interactions.get(id));
            let mut bag = bag_target(c, kind, origin, support);
            // Choose the free side before the latch is claimed. Keep the
            // same grip through approach, contact and an interrupted reach.
            if matches!(d.intent, CafeIntent::Approach | CafeIntent::Enter | CafeIntent::Pause)
                && !crate::cafe_life::on_a_chair(&c.leg)
                && c.held_prop != HeldPropKind::CoffeeCup
                && self.interactions.get(fixture(v.id, DOOR))
                    .is_some_and(|latch| door::reaching_shoulder(c, v.floor_y, latch).1)
            {
                bag.hand.left = false;
                bag.hand.point = local(bag_grip(c, false));
            }
            pose.bag = Some(bag);
        }
        let mut slot = d.slot;
        if let CitizenLeg::InVenue {
            venue_id, slot_id, ..
        } = c.leg
        {
            if venue_id != v.id {
                let mut previous = self.fixture_pose(c, origin);
                if let Some(kind) = self.cafe_bag(c) {
                    previous.get_or_insert_default().bag = Some(bag_target(c, kind, origin, None));
                }
                return previous;
            }
            slot = slot_id.or(slot);
            let weight = crate::cafe_life::seat_fraction(&c.leg);
            if weight > 0.
                && let Some(s) = slot.and_then(|i| v.slots.get(i as usize))
                && let Some(seat) = self
                    .interactions
                    .get(fixture(v.id, s.id))
                    .filter(|o| o.action == Use::Sit)
            {
                let ordinal = v.slots[..s.id as usize]
                    .iter()
                    .filter(|slot| slot.kind == Slot::CafeSeat)
                    .count();
                let support = v
                    .cafe
                    .as_ref()
                    .and_then(|record| record.seat_support.get(ordinal))
                    .copied()
                    .unwrap_or_default();
                pose.seat = Some(SeatTarget {
                    point: local(seat.point),
                    yaw: s.heading as f32,
                    weight,
                    support,
                });
            }
        }
        if d.interrupted {
            // A wave redirects attention even when the guest still has a
            // table partner. Remote observers already supply eye height.
            pose.look_at = self
                .observer_gaze(c.id)
                .or_else(|| self.player_pos.map(|p| [p[0], p[1] + 1.62, p[2]]))
                .filter(|p| p.iter().all(|v| v.is_finite()))
                .map(local);
            return Some(pose);
        }
        // A companion may have reserved a place while still approaching.
        // Look only at a present partner in the same room and within earshot.
        let inside = |actor: &Citizen| matches!(actor.leg,
            CitizenLeg::InVenue { venue_id, stage, .. }
                if venue_id == v.id && stage != VenueStage::ExitVenue);
        let work = v.counter.as_ref().filter(|task| task.barista == c.id);
        let attending = d.intent == CafeIntent::Work && work.is_some_and(|task| task.attending());
        let at_machine = at_work_station(v, c).is_some_and(|mark| slot == Some(mark));
        if inside(c) {
            let distance = |p: &Citizen| (p.pos[0] - c.pos[0]).hypot(p.pos[1] - c.pos[1]);
            let nearby = |id| {
                if !self.cafe_active(id) { return None; }
                let other = self.cafe_decision(id)?;
                let p = self.citizens.get(other.actor_index)?;
                (other.venue == v.id && other.intent != CafeIntent::Leave
                    && p.id == other.cid && p.materialized && inside(p) && distance(p) <= 3.0)
                    .then_some(p)
            };
            // A conversation takes precedence. Otherwise an attendant
            // follows the nearest present guest, without starting a dialogue
            // or reserving a new partner.
            let partner = d.partner.and_then(nearby).or_else(|| {
                if !attending || !at_machine || c.last_social.look_at_weight > 0.0 {
                    return None;
                }
                v.slots.iter()
                    .filter(|s| s.kind != Slot::CafeCounter && !s.is_free() && s.occupant != c.id)
                    .filter_map(|s| nearby(s.occupant))
                    .min_by(|a, b| distance(a).total_cmp(&distance(b)).then(a.id.cmp(&b.id)))
            });
            if let Some(partner) = partner {
                pose.look_at = Some(local(crate::cafe_life::partner_eye(partner, v.floor_y)));
            }
        }
        let at = |kind| self.interactions.get(belonging(c.id, kind));
        let station = || slot.and_then(|s| self.interactions.get(fixture(v.id, s)));
        let drink = making_for(v, c.id).and_then(|guest| {
            self.interactions.get(belonging(guest, Use::Carry))
        });
        let pickup = drink.filter(|item| {
            at_machine && c.held_prop != HeldPropKind::CoffeeCup
                && work.is_some_and(|task| task.work == crate::cafe::Work::Brew && task.left <= BREW_REACH_S)
                && self.interactions.on_surface(item.id) == Some(fixture(v.id, BREW_SUPPORT))
        });
        // The hand carrying the drink is unavailable for the steam control.
        let steam = d.intent == CafeIntent::Work && at_machine
            && c.held_prop == HeldPropKind::CoffeeCup
            && work.is_some_and(|task| task.work == crate::cafe::Work::Steam)
            && v.cafe.as_ref().and_then(|r| r.counter_geometry.as_ref())
                .is_some_and(|g| g.work[crate::cafe::Work::Steam as usize].is_some());
        if steam && let Some(item) = drink {
            pose.carry = Some(HandTarget {
                point: local(item.point),
                normal: [0., 1., 0.],
                up: [0., 1., 0.],
                left: false,
                radius_m: item.radius_m,
                action: HandAction::Carry,
                weight: 1.,
                object_id: item.id,
            });
        }
        let (contact, action) = match d.intent {
            CafeIntent::Approach | CafeIntent::Enter | CafeIntent::Leave | CafeIntent::Work
                if self
                    .interactions
                    .get(fixture(v.id, DOOR))
                    .is_some_and(|o| o.occupant == Some(c.id)) =>
            {
                (self.interactions.get(fixture(v.id, DOOR)), HandAction::Grip)
            }
            CafeIntent::Order | CafeIntent::Pay if self.terminal_weight(c.id) > 0. => {
                (station(), HandAction::Press)
            }
            CafeIntent::Collect => (at(Use::Carry).or_else(station), HandAction::Grip),
            CafeIntent::Work if pickup.is_some() => (pickup, HandAction::Grip),
            CafeIntent::Work if steam => (station(), HandAction::Reach),
            CafeIntent::Work if c.held_prop == HeldPropKind::CoffeeCup => {
                let hand = if work.is_some_and(|task| task.work == crate::cafe::Work::Serve)
                    && serving_grip(
                    &self.interactions,
                    v,
                    c,
                    [
                        c.pos[0] - 0.18 * c.yaw.cos(),
                        v.floor_y + 1.37,
                        c.pos[1] + 0.18 * c.yaw.sin(),
                    ],
                )
                .is_some()
                {
                    HandAction::Grip
                } else {
                    HandAction::Carry
                };
                (drink, hand)
            }
            CafeIntent::Work if attending => return Some(pose),
            CafeIntent::Work => (station(), HandAction::Reach),
            CafeIntent::Drink => (at(Use::Carry), HandAction::Drink),
            _ if c.held_prop == HeldPropKind::Phone => (at(Use::Read), HandAction::Carry),
            _ if c.held_prop == HeldPropKind::CoffeeCup => (at(Use::Carry), HandAction::Carry),
            _ if d.age_s < 0.65
                && self
                    .interactions
                    .on_surface(belonging(c.id, Use::Carry))
                    .is_some() =>
            {
                (at(Use::Carry), HandAction::Release)
            }
            _ => return Some(pose),
        };
        let Some(o) = contact else { return Some(pose) };
        let seated = pose.seat.is_some();
        let shoulder = [
            c.pos[0] - 0.18 * c.yaw.cos(),
            reach_base(c, v.floor_y, seated) + if seated { 1.03 } else { 1.37 },
            c.pos[1] + 0.18 * c.yaw.sin(),
        ];
        let (shoulder, left) = if o.action == Use::Open {
            door::reaching_shoulder(c, v.floor_y, o)
        } else if steam {
            ([c.pos[0] + 0.18 * c.yaw.cos(), shoulder[1], c.pos[1] - 0.18 * c.yaw.sin()], true)
        } else {
            (shoulder, false)
        };
        if !o.reachable(shoulder) || o.suspended || o.occupant.is_some_and(|other| other != c.id) {
            return Some(pose);
        }
        let mut action = action;
        let mut target = o.point;
        let mut envelope = 1.;
        if pickup.is_some() && let Some(task) = work {
            let t = ((BREW_REACH_S - task.left) / 0.45).clamp(0., 1.) as f32;
            envelope = t * t * (3. - 2. * t);
        }
        let station = slot.and_then(|sid| v.slots.get(sid as usize));
        let work = v.counter.as_ref().filter(|task| {
            task.barista == c.id && station.is_some_and(|s| {
                s.kind == Slot::CafeCounter && s.group == task.work as u16
            })
        });
        let geometry = v.cafe.as_ref().and_then(|r| r.counter_geometry.as_ref());
        if d.intent == CafeIntent::Work && action == HandAction::Reach
            && geometry.is_some() && (work.is_none() || at_work_station(v, c) != slot)
        {
            // An old slot can still be present while walking to another one.
            return Some(pose);
        }
        if d.intent == CafeIntent::Work && action == HandAction::Reach
            && let (Some(task), Some(s)) = (work, station)
        {
            let duration = task.work.seconds();
            let elapsed = (duration - task.left).clamp(0., duration);
            if task.work == crate::cafe::Work::Wipe {
                let Some(surface) = work_surface(v, s) else { return Some(pose) };
                let cadence = 1. - 0.4 * f64::from(d.fatigue);
                let (point, strength) = surface.sweep(elapsed, duration, cadence, 0.18);
                target = point;
                envelope = strength;
                action = HandAction::Sweep;
            } else if geometry.is_some_and(|g| g.work[task.work as usize].is_some())
            {
                // The task clock only runs while the worker is at its station.
                // An interruption or a reassignment releases the contact instead
                // of dragging a hand back to the previous piece of equipment.
                let ramp = |t: f64| {
                    let x = (t / 0.45).clamp(0., 1.);
                    x * x * (3. - 2. * x)
                };
                let hold = duration.min(1.8);
                envelope = (ramp(elapsed) * ramp(hold - elapsed)) as f32;
                if envelope <= 0. {
                    return Some(pose);
                }
                action = HandAction::Press;
            }
        }
        let point = local(target);
        if pose.look_at.is_none() && action != HandAction::Carry || o.action == Use::Read {
            pose.look_at = Some(point);
        }
        let mut weight = (d.age_s / 0.35).clamp(0., 1.) as f32 * envelope;
        if action == HandAction::Release {
            weight = 1. - (d.age_s / 0.65).clamp(0., 1.) as f32;
        }
        if action == HandAction::Press {
            pose.look_at = Some(point);
            if o.action == Use::Pay {
                weight = self.terminal_weight(c.id);
            }
        }
        if action == HandAction::Drink || o.action == Use::Open {
            weight = 1.0;
        }
        let mut normal = if action == HandAction::Sweep {
            [0., 1., 0.]
        } else {
            o.normal
        };
        if o.action == Use::Open
            && (shoulder[0] - o.point[0]) * normal[0] + (shoulder[2] - o.point[2]) * normal[2] < 0.
        {
            normal = normal.map(|x| -x);
        }
        pose.hand = Some(HandTarget {
            point,
            normal: normal.map(|x| x as f32),
            up: [0., 1., 0.],
            left,
            radius_m: o.radius_m,
            action,
            weight,
            object_id: o.id,
        });
        // With a drink, the bag stays on the reaching side. The live
        // pose can hook its handle on the outside fingers during the grasp.
        if left && c.held_prop != HeldPropKind::CoffeeCup && let Some(bag) = &mut pose.bag {
            bag.hand.left = false;
            bag.hand.point = local(bag_grip(c, false));
        }
        if o.action == Use::Open && c.held_prop == HeldPropKind::CoffeeCup {
            // The latch is claimed by the free left hand. The cup remains
            // in the right hand, including on the first visible door frame.
            let id = belonging(c.id, Use::Carry);
            let item = at(Use::Carry).filter(|item| item.occupant == Some(c.id));
            let point = item.map_or_else(|| grip(c, v.floor_y, false, false), |item| item.point);
            pose.carry = Some(HandTarget {
                point: local(point),
                normal: [0., 1., 0.],
                up: [0., 1., 0.],
                left: false,
                radius_m: item.map_or(CUP_GRIP_RADIUS_M, |item| item.radius_m),
                action: HandAction::Carry,
                weight: 1.,
                object_id: id,
            });
        }
        Some(pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measured_counter_keeps_the_press_and_two_handoffs_clear_when_rotated_or_mirrored() {
        let mut room = crate::cafe::tests::record();
        let [left, right, front, back, height] = counter_slab(&room, true).unwrap();
        let [x, _] = room.till;
        let [pickup, _] = room.pickup;
        let z = front + 0.18;
        let y = height + 0.24;
        let faces = [
            [[left, height, front], [right, height, front], [left, height, back]],
            [[x - 0.08, y - 0.06, z], [x + 0.08, y - 0.06, z], [x, y + 0.12, z]],
            // A raised article spans the nominal route, even though no
            // vertex is on the centreline of the moving cup.
            [[pickup - 0.08, height + 0.06, z], [pickup + 0.08, height + 0.06, z],
                [pickup + 0.08, height + 0.08, back - 0.1]],
        ];
        assert!(CounterGeometry::measure(&room, false, []).is_none());
        for mirrored in [false, true] {
            for angle in [0.0f64, 0.81, -1.52] {
                let at = crate::cafe::Placing {
                    origin: [20., 3., -15.],
                    into: [angle.sin(), angle.cos()],
                    mirrored,
                };
                let measured = CounterGeometry::measure(&room, mirrored, faces).unwrap();
                assert!(measured.pickup_offsets.len() >= 2);
                room.counter_geometry = Some(measured);
                let mut v = Venue::from_layout(8, room.layout("test", "shop", &at));
                let mut objects = Interactions::default();
                objects.sync_venue(&v);
                let till = v.slots.iter().find(|s| s.kind == Slot::CheckoutRegisterShopper).unwrap();
                let press = objects.get(fixture(v.id, till.id)).unwrap();
                let mut expected = at.point(x, z);
                expected[1] += y;
                assert!(press.point.into_iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-8));
                assert!((press.normal[0] + at.into[0]).abs() < 1e-8);
                assert!((press.normal[2] + at.into[1]).abs() < 1e-8);
                let shoulder = [
                    till.pos[0] - 0.18 * till.heading.cos(),
                    till.pos[1] + 1.37,
                    till.pos[2] + 0.18 * till.heading.sin(),
                ];
                assert!(press.reachable(shoulder));
                let station = v.slots.iter().find(|s| s.kind == Slot::CafePickup && s.group == 0).unwrap();
                let (sin, cos) = station.heading.sin_cos();
                let side = if mirrored { 1. } else { -1. };
                let counter = v.counter.as_mut().unwrap();
                counter.barista = 39;
                for guest in [8, 17] {
                    let (_, offset) = objects.next_pad(&v).unwrap();
                    let mut launch = at.point(pickup + side * offset, back - 0.09);
                    launch[1] += height + crate::cafe_life::CUP_HALF_M;
                    let mut held = Contact::new(belonging(guest, Use::Carry), v.id, Use::Carry,
                        launch, [0., 1., 0.], CUP_RADIUS, 0.8);
                    held.owner = Some(39);
                    held.occupant = Some(39);
                    assert!(objects.advertise(held));
                    v.counter.as_mut().unwrap().ready.push(crate::cafe::Cup { guest, milk: false });
                    objects.handover(&v, 0.025);
                }
                for tick in 0..50 {
                    objects.handover(&v, 0.025);
                    let point = |guest| objects.get(belonging(guest, Use::Carry)).unwrap().point;
                    let a = point(8);
                    let b = point(17);
                    assert!((a[0] - b[0]).hypot(a[2] - b[2]) >= 0.1499);
                    for p in [a, b] {
                        let lateral = (p[0] - station.pos[0]) * cos - (p[2] - station.pos[2]) * sin;
                        assert!(lateral.abs() >= 0.1549, "tick {tick} crossed the article: {p:?}");
                        assert!((p[1] - at.origin[1] - height - crate::cafe_life::CUP_HALF_M).abs() < 1e-8);
                    }
                    if tick == 49 {
                        for guest in [8, 17] {
                            let id = belonging(guest, Use::Carry);
                            let pad = objects.get(objects.on_surface(id).unwrap()).unwrap();
                            assert_eq!(pad.occupant, Some(guest));
                            assert!(pad.point.into_iter().zip(point(guest)).all(|(a, b)| (a - b).abs() < 1e-8));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn work_surface_uses_the_nearest_support_without_sweeping_past_its_edge() {
        let solids = [
            [-0.25, 0.25, 0.8, 1.4, 1.10],
            [-0.14, 0.14, 0.35, 0.72, 0.91],
        ];
        for heading in [0., 1.6, -0.3] {
            let s = WorkSurface::ahead_of([7., 3., -8.], heading, [0., 0., 0.], &solids, 0.065)
                .unwrap();
            let mut low = 1.;
            let mut high = -1.;
            let mut previous = None::<Point>;
            for i in 0..=720 {
                let (p, w) = s.sweep(i as f64 / 60., 12., 0.85, 0.18);
                let displacement =
                    (p[0] - s.center[0]) * heading.cos() - (p[2] - s.center[2]) * heading.sin();
                let forward = (p[0] - 7.) * heading.sin() + (p[2] + 8.) * heading.cos();
                assert!((p[1] - 3.91).abs() < 1e-8 && (0.415..0.655).contains(&forward));
                assert!(displacement.abs() <= 0.0750001);
                low = f64::min(low, displacement);
                high = f64::max(high, displacement);
                if let Some(last) = previous.replace(p) {
                    assert!((last[0] - p[0]).hypot(last[2] - p[2]) < 0.012);
                }
                if i == 0 || i == 720 {
                    assert_eq!(w, 0.);
                }
            }
            assert!(high - low > 0.11);
        }
        assert!(WorkSurface::ahead_of([0.; 3], 0., [0., 0., 180.], &solids, 0.065).is_none());
    }

    fn contact(id: u64, action: Use) -> Contact {
        Contact::new(id, 3, action, [0., 0., 0.], [0., 1., 0.], 0.04, 0.8)
    }
    #[test]
    fn seated_stool_grip_follows_the_footrest() {
        let (_, life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let floor = life.venues.get(vid).unwrap().floor_y;
        let mut guest = life.citizens[0].clone();
        guest.y = floor + crate::cafe_life::footrest_height(0.75);
        let cup = grip(&guest, floor, true, false);
        let phone = grip(&guest, floor, true, true);
        assert!((cup[1] - guest.y - 0.91).abs() < 1e-6);
        assert!((phone[1] - guest.y - 1.07).abs() < 1e-6);
        assert!((grip(&guest, floor, false, false)[1] - floor - 1.06).abs() < 1e-6);
    }
    #[test]
    fn seated_bag_uses_clear_floor_or_stays_in_hand_at_every_seat() {
        let (_, life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let record = crate::cafe::tests::record();
        let mut c = life.citizens[0].clone();
        for kind in [HeldPropKind::GroceryBag, HeldPropKind::Briefcase] {
            let mut supported = 0;
            for (ordinal, seat) in record.seats.iter().enumerate() {
                let mut v = life.venues.get(vid).unwrap().clone();
                let slot = v.claim_free_slot(Slot::CafeSeat, c.id, ordinal).unwrap();
                let mark = &v.slots[slot as usize];
                c.pos = [mark.pos[0], mark.pos[2]];
                c.y = v.floor_y + crate::cafe_life::footrest_height(seat[3]);
                c.yaw = mark.heading;
                c.leg = CitizenLeg::InVenue {
                    venue_id: vid, place_id: 0, stage: VenueStage::CafeSeated,
                    nav_path: vec![], nav_idx: 0, slot_id: Some(slot), dwell_s: 23.,
                    shelves_left: 0, checkout_lane: None,
                };
                let mut objects = Interactions::default();
                objects.sync_venue(&v);
                objects.sync_bag(&c, &v, kind, Some(slot));
                let id = bag_id(c.id);
                let item = objects.get(id).unwrap();
                assert_eq!(item.owner, Some(c.id));
                if let Some(surface) = objects.on_surface(id) {
                    let floor = objects.get(surface).unwrap();
                    assert_eq!(floor.occupant, Some(c.id));
                    assert!(floor.reachable(bag_grip(&c, true)));
                    let [x, _, z] = floor.point;
                    assert!(v.walk_clear([x, z], [x, z]));
                    assert!(v.slots.iter().all(|s| {
                        s.id == slot || (s.pos[0] - x).hypot(s.pos[2] - z) >= 0.48
                    }));
                    assert!(record.paths.iter().all(|path| {
                        crate::geom::dist_to_polyline(path, x, -z) >= 0.44
                    }));
                    assert!(record.tables.iter().all(|&[cx, cz, r, _]| {
                        (x - cx).hypot(-z - cz) > r + 0.22
                    }));
                    assert!(record.solid.iter().all(|&[left, right, front, back, _]| {
                        let dx = (x - x.clamp(left, right)).abs();
                        let dz = (-z - (-z).clamp(front, back)).abs();
                        dx.hypot(dz) > 0.22
                    }));
                    assert!((x - mark.pos[0]).hypot(z - mark.pos[2]) >= 0.32);
                    supported += 1;
                } else {
                    assert_eq!(item.occupant, Some(c.id));
                    assert_eq!(item.point, bag_grip(&c, true));
                }
            }
            assert!((1..record.seats.len()).contains(&supported), "{kind:?}: {supported}");
        }
    }

    #[test]
    fn seated_bag_keeps_its_owner_through_pause_and_rising() {
        let (_, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &mut life.citizens[0];
        let id = bag_id(c.id);
        let v = life.venues.get_mut(vid).unwrap();
        let seat = v.claim_free_slot(Slot::CafeSeat, c.id, 2).unwrap();
        let s = &v.slots[seat as usize];
        c.pos = [s.pos[0], s.pos[2]];
        c.y = v.floor_y;
        c.yaw = s.heading;
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage: VenueStage::CafeSeated,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(seat),
            dwell_s: 23.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let mut objects = Interactions::default();
        objects.sync_venue(v);
        let kind = HeldPropKind::Briefcase;
        objects.sync_bag(c, v, kind, Some(seat));
        let surface = objects.on_surface(id).unwrap();
        let floor = objects.get(surface).unwrap();
        assert_eq!(floor.occupant, Some(c.id));
        assert_eq!(objects.get(id).unwrap().owner, Some(c.id));
        let target = bag_target(c, kind, [0.; 2], Some(floor));
        assert_eq!(target.support.unwrap().1, 1.);
        let point = floor.point;
        assert!(!objects.retrieve(c.id + 1, id, point));
        objects.interrupt(c.id);
        assert!(!objects.retrieve(c.id, id, bag_grip(c, true)));
        objects.resume(c.id);
        assert_eq!(objects.on_surface(id), Some(surface));
        if let CitizenLeg::InVenue { stage, dwell_s, .. } = &mut c.leg {
            *stage = VenueStage::CafeStandUp;
            *dwell_s = 0.;
        }
        objects.sync_bag(c, v, kind, Some(seat));
        assert_eq!(objects.on_surface(id), None);
        assert_eq!(objects.get(id).unwrap().occupant, Some(c.id));
        assert_eq!(objects.get(surface).unwrap().occupant, None);
        objects.cancel(c.id);
        assert!(objects.get(id).is_none());
    }

    #[test]
    fn reservation_survives_pause_and_preserves_line() {
        let mut w = Interactions::default();
        assert!(w.advertise(contact(0, Use::Pay)));
        assert!(!w.advertise(contact(0, Use::Open)));
        assert_eq!(w.request(7, 0, Use::Sit), Claim::Unavailable);
        assert_eq!(w.request(7, 0, Use::Pay), Claim::Ready);
        assert_eq!(w.engage(7, 0, [1., 0., 0.]), Claim::OutOfReach);
        assert_eq!(w.request(8, 0, Use::Pay), Claim::Queued(1));
        assert_eq!(w.request(9, 0, Use::Pay), Claim::Queued(2));
        w.interrupt(7);
        assert_eq!(w.engage(7, 0, [0.; 3]), Claim::Unavailable);
        assert_eq!(w.engage(8, 0, [0.; 3]), Claim::Unavailable);
        w.resume(7);
        assert_eq!(w.engage(7, 0, [0.; 3]), Claim::Ready);
        w.cancel(8);
        w.release(7, 0);
        assert_eq!(w.engage(9, 0, [0.; 3]), Claim::Ready);
    }
    #[test]
    fn departing_with_bag_and_cup_keeps_a_grip_on_the_moving_latch() {
        for kind in [HeldPropKind::Briefcase, HeldPropKind::GroceryBag] {
            let (_, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
            life.enable_cafe_life = true;
            let v = life.venues.get(vid).unwrap();
            let [x, y, z] = v.door_center;
            let [nx, nz] = v.door_normal;
            let latch = [x + 0.36 * nz, y + 1., z - 0.36 * nx];
            let mut leaf = DoorLeaf {
                latch,
                closed_latch: latch,
                normal: [nx, 0., nz],
                clearance: 0.,
                pulls_out: true,
                locked: false,
                blocked: false,
            };
            life.interactions.sync_venue(v);
            let guest = &mut life.citizens[0];
            let cid = guest.id;
            guest.held_prop = kind;
            guest.pos = [latch[0] - 0.47 * nx, latch[2] - 0.47 * nz];
            guest.y = y;
            guest.yaw = nx.atan2(nz);
            guest.leg = CitizenLeg::InVenue {
                venue_id: vid, place_id: 0, stage: VenueStage::ExitVenue, nav_path: vec![],
                nav_idx: 0, slot_id: None, dwell_s: 0., shelves_left: 0, checkout_lane: None,
            };
            life.arrive_at_cafe(0, vid);
            life.cafe_decisions.leaving_seat(cid);
            life.citizens[0].held_prop = HeldPropKind::CoffeeCup;
            let origin = [31., -18.];
            let local = |p: Point| [
                (p[0] - origin[0]) as f32, p[1] as f32, (p[2] - origin[1]) as f32,
            ];
            for tick in 0..5 {
                leaf.latch[2] = latch[2] + 0.02 * f64::from((tick - 2_i32).max(0));
                if tick == 4 {
                    leaf.clearance = 0.9;
                }
                life.interactions.present_door(vid, Some(leaf));
                life.sync_interactions(0.1);
                let request = life.interactions.door_request(vid).unwrap();
                let pose = life.interaction_pose(&life.citizens[0], origin).unwrap();
                let bag = pose.bag.unwrap();
                assert_eq!(bag.kind, kind);
                assert!(bag.hand.left && bag.support.is_none());
                assert_eq!(bag.hand.object_id, bag_id(cid));
                for item in [bag.hand.object_id, belonging(cid, Use::Carry)] {
                    let object = life.interactions.get(item).unwrap();
                    assert_eq!((object.owner, object.occupant), (Some(cid), Some(cid)));
                }
                if tick == 4 {
                    assert_eq!(request.actor, None);
                    assert_eq!(pose.hand.unwrap().action, HandAction::Carry);
                    assert!(pose.carry.is_none());
                } else {
                    assert_eq!(request.actor, Some(cid));
                    assert_eq!(request.open, tick >= 2);
                    let hand = pose.hand.unwrap();
                    assert!(hand.left && hand.action == HandAction::Grip);
                    assert_eq!(hand.object_id, fixture(vid, DOOR));
                    assert_eq!(hand.point, local(leaf.latch));
                    let cup = pose.carry.unwrap();
                    assert!(!cup.left && cup.action == HandAction::Carry);
                    assert_eq!(cup.object_id, belonging(cid, Use::Carry));
                }
            }
        }
    }

    #[test]
    fn occupied_cafe_latch_keeps_the_cup_in_the_other_hand() {
        let (net, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        let v = life.venues.get(vid).unwrap();
        let [x, y, z] = v.door_center;
        let [nx, nz] = v.door_normal;
        let latch = [x + 0.36 * nz, y + 1., z - 0.36 * nx];
        let leaf = DoorLeaf {
            latch,
            closed_latch: latch,
            normal: [nx, 0., nz],
            clearance: 0.,
            pulls_out: false,
            locked: false,
            blocked: true,
        };
        let fleet = crate::vehicles::Fleet::default();
        for frame in 0..1600 {
            let request = life.interactions.present_door(vid, Some(leaf));
            if let Some(cid) = request.actor.filter(|_| !request.staff) {
                let index = life.cafe_decision(cid).unwrap().actor_index;
                let c = &mut life.citizens[index];
                c.held_prop = HeldPropKind::CoffeeCup;
                let id = belonging(cid, Use::Carry);
                let point = grip(c, y, false, false);
                let mut cup = Contact::new(
                    id,
                    vid,
                    Use::Carry,
                    point,
                    [0., 1., 0.],
                    CUP_GRIP_RADIUS_M,
                    0.8,
                );
                cup.owner = Some(cid);
                assert!(life.interactions.advertise(cup));
                assert_eq!(life.interactions.request(cid, id, Use::Carry), Claim::Ready);
                assert_eq!(life.interactions.engage(cid, id, point), Claim::Ready);
                let origin = [31., -18.];
                let mut out = crate::output::AgentBuffer::default();
                life.write_output(&mut out, origin);
                let rich = out.npc_rich.iter().find(|r| r.citizen_id == cid).unwrap();
                assert_eq!(rich.held_prop, HeldPropKind::CoffeeCup);
                let pose = rich.interaction.unwrap();
                let hand = pose.hand.unwrap();
                let carry = pose.carry.unwrap();
                assert!(hand.left && !carry.left);
                assert_eq!(
                    (hand.action, hand.object_id),
                    (HandAction::Grip, fixture(vid, DOOR))
                );
                assert_eq!((carry.action, carry.object_id), (HandAction::Carry, id));
                let local = |p: Point| {
                    [
                        (p[0] - origin[0]) as f32,
                        p[1] as f32,
                        (p[2] - origin[1]) as f32,
                    ]
                };
                assert_eq!(hand.point, local(latch));
                assert_eq!(carry.point, local(point));
                return;
            }
            let t = frame as f64 * 0.1;
            life.step(&net, &fleet, [0., 0.], 9. + t / 3600., t, 0.1, &[]);
        }
        panic!("no guest reached the closed latch");
    }

    #[test]
    fn served_drink_stays_visible_and_owned_during_an_interruption() {
        let (net, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        let mut order = None;
        let mut paused = false;
        let mut last = None::<Point>;
        let mut at_counter = 0;
        let mut observed_grip = false;
        let mut completed = false;
        let mut max_gap = 0.0f64;
        for tick in 0..5000 {
            let t = tick as f64 * 0.1;
            life.step(
                &net,
                &crate::vehicles::Fleet::default(),
                [0., 0.],
                9. + t / 3600.,
                t,
                0.1,
                &[],
            );
            let venue = life.venues.get(vid).unwrap();
            let worker = venue.counter.as_ref().unwrap().barista;
            if order.is_none() {
                order = making_for(venue, worker);
            }
            let Some(guest) = order else { continue };
            let id = belonging(guest, Use::Carry);
            let item = life
                .interactions
                .get(id)
                .expect("cup disappeared before collection");
            let d = life.cafe_decision(guest).unwrap();
            let c = &life.citizens[d.actor_index];
            let mut out = crate::output::AgentBuffer::default();
            life.write_output(&mut out, [0., 0.]);
            let owner = out.npc_rich.iter().find(|r| r.citizen_id == guest).unwrap();
            let staff = out
                .npc_rich
                .iter()
                .find(|r| r.citizen_id == worker)
                .unwrap();
            if item.owner == Some(worker) {
                assert_eq!(item.occupant, Some(worker));
                assert_eq!(staff.held_prop, HeldPropKind::CoffeeCup);
                assert_ne!(owner.held_prop, HeldPropKind::CoffeeCup);
                assert!(!owner.set_down[0].is_finite());
                if let Some(hand) = staff.interaction.and_then(|i| i.hand) {
                    assert_eq!(hand.object_id, id);
                    observed_grip |= hand.action == HandAction::Grip;
                }
                last = Some(item.point);
            } else if let Some(support) = life.interactions.on_surface(id) {
                assert_eq!(item.owner, Some(guest));
                assert_eq!(item.occupant, None);
                assert_eq!(
                    life.interactions.get(support).unwrap().occupant,
                    Some(guest)
                );
                assert_ne!(staff.held_prop, HeldPropKind::CoffeeCup);
                assert_ne!(owner.held_prop, HeldPropKind::CoffeeCup);
                let p = life.served_cup(c).unwrap();
                assert_eq!(owner.set_down, p.map(|x| x as f32));
                let height = countertop(venue, true).unwrap()[4];
                assert!(
                    (p[1] - venue.floor_y - height - crate::cafe_life::CUP_HALF_M).abs() < 1e-6
                );
                let prev = last.unwrap();
                let jump = p
                    .iter()
                    .zip(prev)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if at_counter == 0 {
                    assert!(jump < 1e-6, "handoff popped {prev:?} to {p:?}");
                }
                max_gap = max_gap.max(jump);
                last = Some(p);
                at_counter += 1;
                if !paused && d.intent == CafeIntent::Collect {
                    assert!(!life.interactions.retrieve(worker, id, p));
                    assert!(life.interrupt_cafe(guest));
                    let origin = [5., -7.];
                    let c = &life.citizens[life.cafe_decision(guest).unwrap().actor_index];
                    let feet = [c.pos[0] - 0.8, c.y, c.pos[1] + 1.0];
                    let old_player = life.player_pos.replace(feet);
                    let pose = life.interaction_pose(c, origin).unwrap();
                    assert_eq!(
                        pose.look_at,
                        Some([
                            (feet[0] - origin[0]) as f32,
                            (feet[1] + 1.62) as f32,
                            (feet[2] - origin[1]) as f32,
                        ])
                    );
                    assert!(pose.hand.is_none());
                    life.player_pos = old_player;
                    paused = true;
                }
            } else {
                assert_eq!(item.owner, Some(guest));
                assert_eq!(item.occupant, Some(guest));
                assert_eq!(owner.held_prop, HeldPropKind::CoffeeCup);
                assert!(!owner.set_down[0].is_finite());
                assert_eq!(life.cafe_diagnostics().resumed, 1);
                completed = true;
                break;
            }
        }
        println!(
            "handoff {order:?} grip={observed_grip} shelf_ticks={at_counter} max_step_m={max_gap:.6} interrupted={paused} collected={completed}"
        );
        assert!(observed_grip && completed && paused && at_counter > 0);
        assert!(max_gap <= 0.080001);
    }
    #[test]
    fn occupied_office_fixture_and_a_player_wave_preserve_the_task() {
        let (_net, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let v = life.venues.get_mut(vid).unwrap();
        v.kind = crate::venues::VenueKind::Office;
        v.cafe = None;
        v.counter = None;
        v.slots.truncate(1);
        let station = &mut v.slots[0];
        station.kind = Slot::OfficeDesk;
        let c = &mut life.citizens[0];
        let cid = c.id;
        station.occupant = cid;
        c.materialized = true;
        c.pos = [station.pos[0], station.pos[2]];
        c.y = v.floor_y;
        c.yaw = station.heading;
        c.speed = 0.;
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage: VenueStage::LeisureSeat,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(station.id),
            dwell_s: 23.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let id = fixture(vid, station.id);
        let (walker, at) = (c.walker_id, [c.pos[0] + 0.2, c.y, c.pos[1] - 0.5]);
        life.enable_cafe_life = true;
        life.sync_cafe_mode(0.);
        life.sync_interactions(0.1);
        let hand = |world: &LifeSim| {
            world
                .interaction_pose(&world.citizens[0], [0., 0.])
                .and_then(|p| p.hand)
        };
        let target = hand(&life).unwrap();
        assert_eq!(target.action, HandAction::Reach);
        assert_eq!(target.object_id, id);
        life.player_wave_at(walker, at, 0.);
        assert!(life.resident_interrupted(cid));
        assert!(!life.interrupt_resident(cid));
        assert!(life.pause_for_player(0, 0.1, 0.1));
        assert!(hand(&life).is_none());
        assert_eq!(life.interactions.get(id).unwrap().occupant, Some(cid));
        life.release_attention(4.);
        assert!(!life.resident_interrupted(cid));
        assert_eq!(hand(&life).unwrap().object_id, id);
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::InVenue { dwell_s: 23., .. }
        ));
        life.citizens[0].pos[0] += 2.;
        assert!(hand(&life).is_none());
        life.citizens[0].materialized = false;
        life.sync_interactions(0.1);
        assert!(life.interactions.get(id).is_none());
    }
    #[test]
    fn taking_a_supported_object_frees_the_surface_for_the_next_resident() {
        let mut w = Interactions::default();
        let mut phone = contact(8, Use::Read);
        phone.owner = Some(7);
        let mut private = contact(9, Use::SetDown);
        private.owner = Some(6);
        for c in [phone, private, contact(10, Use::SetDown)] {
            assert!(w.advertise(c));
        }
        assert_eq!(w.request(7, 8, Use::Read), Claim::Ready);
        assert_eq!(w.engage(7, 8, [0.; 3]), Claim::Ready);
        assert!(!w.place(7, 8, 9, [0.; 3]));
        assert!(w.place(7, 8, 10, [0.; 3]));
        assert_eq!(w.request(6, 10, Use::SetDown), Claim::Queued(1));
        w.interrupt(7);
        assert_eq!(w.engage(7, 8, [0.; 3]), Claim::Unavailable);
        w.resume(7);
        assert_eq!(w.engage(7, 8, [2.; 3]), Claim::OutOfReach);
        assert_eq!(w.on_surface(8), Some(10));
        assert_eq!(w.get(10).unwrap().occupant, Some(7));
        assert_eq!(w.engage(7, 8, [0.; 3]), Claim::Ready);
        assert_eq!(w.get(8).unwrap().occupant, Some(7));
        assert_eq!(w.on_surface(8), None);
        assert_eq!(w.get(10).unwrap().reserved, Some(6));
        assert!(!w.place(7, 8, 10, [0.; 3]));
        assert_eq!(w.engage(6, 10, [0.; 3]), Claim::Ready);
    }

    #[test]
    fn leaving_a_busy_surface_withdraws_only_that_place_in_line() {
        let mut w = Interactions::default();
        let mut bag = contact(12, Use::Carry);
        bag.owner = Some(3);
        assert!(w.advertise(bag));
        assert!(w.advertise(contact(18, Use::SetDown)));
        assert_eq!(w.request(3, 12, Use::Carry), Claim::Ready);
        assert_eq!(w.engage(3, 12, [0.; 3]), Claim::Ready);
        assert!(w.place(3, 12, 18, [0.; 3]));
        assert_eq!(w.request(5, 18, Use::SetDown), Claim::Queued(1));
        assert_eq!(w.request(7, 18, Use::SetDown), Claim::Queued(2));
        w.release(5, 18);
        assert_eq!(w.request(7, 18, Use::SetDown), Claim::Queued(1));
        w.release(3, 12);
        w.release(3, 18);
        assert_eq!(w.get(18).unwrap().occupant, Some(3));
        assert_eq!(w.engage(7, 18, [0.; 3]), Claim::Unavailable);
        assert!(!w.retrieve(5, 12, [0.; 3]));
        assert!(w.retrieve(3, 12, [0.; 3]));
        assert_eq!(w.engage(7, 18, [0.; 3]), Claim::Ready);
    }

    #[test]
    fn simultaneous_use_and_owned_retrieval() {
        let mut w = Interactions::default();
        for id in [1, 2] {
            let mut cup = contact(id, Use::Carry);
            cup.owner = Some(id as u32);
            assert!(w.advertise(cup));
            w.advertise(contact(10 + id, Use::SetDown));
            assert_eq!(w.request(id as u32, id, Use::Carry), Claim::Ready);
            assert_eq!(w.engage(id as u32, id, [0.; 3]), Claim::Ready);
        }
        assert!(w.place(1, 1, 11, [0.; 3]));
        assert!(!w.place(2, 2, 11, [0.; 3]));
        assert!(w.place(2, 2, 12, [0.; 3]));
        assert!(!w.retrieve(1, 2, [0.; 3]));
        assert!(!w.retrieve(2, 2, [0., f64::NAN, 0.]));
        assert!(w.retrieve(2, 2, [0.; 3]));
        assert_eq!(w.on_surface(1), Some(11));
        w.remove_venue(3);
        assert_eq!(w.on_surface(1), None);
        assert_eq!(w.contacts().count(), 0);
    }
}
