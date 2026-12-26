//! Walkable Tier-1 venue interiors: aisle-respecting navmesh + Smart-Object
//! interaction slots + FIFO checkout queues with patience tracking and
//! proximity-triggered sliding entrance doors.
//!
//! Pre-configured for:
//! - Flagship SF Supermarket **"BAY MARKET"** (SF building ID `79377222`,
//!   182 2nd St / corner of 2nd & Howard, matching `@venue-assets` layout).
//! - **21 Beaver Street** house (SF building ID `266146886`, `--beaver-house`).
//! Also accepts custom `VenueLayout` descriptors registered at runtime by `eo-app`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use eo_data::groundscale;

use crate::geom::{self, P2};
use crate::output::ID_NONE;

pub type VenueId = u32;
pub type SlotId = u32;

/// Semantic kind of a Smart-Object interaction slot inside a walkable venue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmartSlotKind {
    CartDispenser,
    ShelfBrowseSlot,
    CheckoutQueueSlot,
    CheckoutRegisterCashier,
    CheckoutRegisterShopper,
    /// Where the barista does one thing (`cafe::Work`, by `group`).
    CafeCounter,
    /// Where a cup is handed over (`group` 0) and where guests wait for theirs (1).
    CafePickup,
    CafeSeat,
    OfficeDesk,
    HomeDoor,
    HomeBed,
}

/// High-level venue archetype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VenueKind {
    Supermarket,
    House,
    Cafe,
    Office,
}

/// One authored Smart-Object slot descriptor (input to `VenueLayout`).
#[derive(Clone, Debug)]
pub struct SlotSpec {
    pub kind: SmartSlotKind,
    /// World coordinates `[x, y, z]` (`y` may be `f64::NAN` to inherit `VenueLayout::floor_y`).
    pub pos: [f64; 3],
    /// Facing heading `atan2(dx, dz)` radians while occupying this slot.
    pub heading: f64,
    /// Checkout lane or room group index.
    pub group: u16,
    /// FIFO position within a queue (`0` = front nearest register, `1..` further back).
    pub queue_order: u8,
    /// Default interaction dwell seconds.
    pub duration_s: f64,
}

/// One walkable waypoint node in a venue's interior navigation graph.
#[derive(Clone, Copy, Debug)]
pub struct InteriorNavNode {
    pub pos: [f64; 3],
}

/// Declarative layout of a walkable venue, supplied either by presets below
/// or exported by `eo-app/src/supermarket.rs` / `house.rs`.
#[derive(Clone, Debug)]
pub struct VenueLayout {
    pub building_id: String,
    pub name: String,
    pub kind: VenueKind,
    /// World floor elevation, metres.
    pub floor_y: f64,
    /// Exterior approach point outside the entrance door `[x, y, z]`.
    pub entrance_outside: [f64; 3],
    /// Interior vestibule point inside the entrance door `[x, y, z]`.
    pub entrance_inside: [f64; 3],
    /// Door center `[x, y, z]` for sliding-door proximity checks.
    pub door_center: [f64; 3],
    /// Outward unit normal at entrance door.
    pub door_normal: P2,
    /// Approximate bounding radius around `door_center` covering the interior.
    pub radius_m: f64,
    /// Smart-Object interaction slots.
    pub slots: Vec<SlotSpec>,
    /// Interior navmesh waypoints.
    pub nav_nodes: Vec<InteriorNavNode>,
    /// Undirected walkable edges `(node_a, node_b)` between `nav_nodes`.
    pub nav_edges: Vec<(usize, usize)>,
    /// The record of a cafe with staff and guests (`cafe.rs`).
    pub cafe: Option<std::sync::Arc<crate::cafe::CafeRecord>>,
}

/// Runtime Smart-Object slot state.
#[derive(Clone, Debug)]
pub struct SmartObjectSlot {
    pub id: SlotId,
    pub kind: SmartSlotKind,
    pub pos: [f64; 3],
    pub heading: f64,
    pub group: u16,
    pub queue_order: u8,
    pub duration_s: f64,
    pub occupant: u32,
}

impl SmartObjectSlot {
    #[inline]
    pub fn is_free(&self) -> bool {
        self.occupant == ID_NONE
    }
}

/// Member standing in a FIFO checkout queue.
#[derive(Clone, Copy, Debug)]
pub struct QueueMember {
    pub citizen_id: u32,
    pub patience_s: f64,
    pub waited_s: f64,
    pub items_count: u8,
    pub slot_id: SlotId,
}

/// Runtime state of one supermarket checkout lane.
#[derive(Clone, Debug)]
pub struct CheckoutLane {
    pub lane_index: u16,
    pub cashier_slot: SlotId,
    pub shopper_slot: SlotId,
    pub cashier_id: u32,
    pub active_shopper_id: u32,
    pub items_remaining: u8,
    pub scan_timer_s: f64,
    /// Ordered front-to-back queue slots (`queue_order` ascending).
    pub queue_slots: Vec<SlotId>,
    /// Ordered FIFO waiting shoppers (`index 0` is next in line).
    pub queue: Vec<QueueMember>,
}

/// Events emitted by `Venue::step` for routine transitions, audio, and social grievances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VenueEvent {
    ItemScanned {
        venue_id: VenueId,
        lane: u16,
        shopper_id: u32,
        pos: [f64; 3],
    },
    ShopperCheckoutComplete {
        venue_id: VenueId,
        lane: u16,
        shopper_id: u32,
        pos: [f64; 3],
    },
    QueueImpatient {
        venue_id: VenueId,
        lane: u16,
        citizen_id: u32,
    },
    QueueCut {
        venue_id: VenueId,
        lane: u16,
        victim_id: u32,
        offender_id: u32,
    },
    SlidingDoorOpened {
        venue_id: VenueId,
        pos: [f64; 3],
    },
}

#[derive(Clone, Copy)]
struct NavOpen {
    f: f64,
    g: f64,
    node: usize,
}
impl PartialEq for NavOpen {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.node == other.node
    }
}
impl Eq for NavOpen {}
impl PartialOrd for NavOpen {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for NavOpen {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.total_cmp(&self.f).then_with(|| other.node.cmp(&self.node))
    }
}

// A walking body needs a narrower footprint than its interpersonal spacing.
// The authored floor paths reserve 20 cm around fixed furniture.
const CAFE_RADIUS: f64 = 0.22;
// The same separation used when reserving a waiting spot or chair.
pub(crate) const SERVICE_CLEARANCE: f64 = 0.75;
type Solid = (f64, f64, f64, f64, f64);

// A person can turn to face a table and step sideways into a bench.
// The capsule's depth is the torso half-depth, its width is the walking
// diameter. Only the transfer uses it. The room graph uses the full disc.
const TORSO_DEPTH: f64 = 0.10;
const CHAIR_REACH: f64 = 0.50;
const APPROACH_M: f64 = 0.70;
const CLEARANCE_M: f64 = 0.001;

#[derive(Clone, Copy, Debug)]
struct BenchTransfer {
    seat: [f64; 3],
    entry: [f64; 3],
    mark: [f64; 3],
    heading: f64,
}

fn xz(p: [f64; 3]) -> P2 {
    [p[0], p[2]]
}

impl BenchTransfer {
    fn segment(&self, from: P2, to: P2) -> bool {
        // Only the explicit seat route can use the narrower footprint.
        // Returning from an interrupted transfer follows the same line.
        let on = |a: P2, b: P2| {
            geom::dist_to_polyline(&[a, b], from[0], from[1]) < 1e-6
                && geom::dist_to_polyline(&[a, b], to[0], to[1]) < 1e-6
        };
        let mark = xz(self.mark);
        on(xz(self.entry), mark) || (from != to && on(mark, xz(self.seat)))
    }
}

#[derive(Clone, Debug, Default)]
struct CafeFloor {
    solids: Vec<Solid>,
    tables: Vec<(P2, f64)>,
    transfers: Vec<BenchTransfer>,
}

fn cafe_floor(layout: &VenueLayout) -> CafeFloor {
    let Some(record) = &layout.cafe else { return CafeFloor::default() };
    let [nx, nz] = layout.door_normal;
    // Recover the handedness from a corresponding local and world station.
    // A door normal alone cannot distinguish a room from its reflection.
    let mirrored = layout.slots.iter().find_map(|s| {
        let x = match s.kind {
            SmartSlotKind::CheckoutRegisterShopper => record.till[0],
            SmartSlotKind::CafePickup if s.group == 0 => record.pickup[0],
            SmartSlotKind::CafeCounter => {
                let work = crate::cafe::Work::ALL.get(s.group as usize)?;
                record.work.get(work.name())?[0]
            }
            _ => return None,
        };
        let offset = x - record.door[0];
        let side = (s.pos[0] - layout.door_center[0]) * nz - (s.pos[2] - layout.door_center[2]) * nx;
        (offset.abs() > 1e-6).then_some(side * offset < 0.)
    }).unwrap_or(false);
    let mut frame = crate::cafe::Placing { origin: [0.; 3], into: [-nx, -nz], mirrored };
    let door = frame.point(record.door[0], record.door[1]);
    frame.origin = std::array::from_fn(|i| layout.door_center[i] - door[i]);
    let yaw = frame.heading(0.);
    let solids = record.solid.iter().map(|&[left, right, front, back, _]| {
        let p = frame.point((left + right) * 0.5, (front + back) * 0.5);
        (p[0], p[2], yaw, back - front, right - left)
    }).collect();
    let tables = record.tables.iter().map(|&[x, z, r, _]| (xz(frame.point(x, z)), r)).collect();
    let mut floor = CafeFloor { solids, tables, transfers: Vec::new() };
    floor.transfers = layout.slots.iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .filter_map(|s| floor.transfer(s))
        .collect();
    floor
}

// A swept sideways capsule is the convex hull of its two shoulder axes
// expanded by the torso depth. The table centre must be outside that hull
// and farther than the combined radii from every edge.
fn clears_table(from: P2, to: P2, axis: P2, center: P2, radius: f64) -> bool {
    let half = CAFE_RADIUS - TORSO_DEPTH;
    let shoulder = |p: P2, side: f64| [p[0] + side * half * axis[0], p[1] + side * half * axis[1]];
    let a = shoulder(from, -1.);
    let hull = [a, shoulder(from, 1.), shoulder(to, 1.), shoulder(to, -1.), a];
    let side = |edge: &[P2]| {
        (edge[1][0] - edge[0][0]) * (center[1] - edge[0][1])
            - (edge[1][1] - edge[0][1]) * (center[0] - edge[0][0])
    };
    let inside = hull.windows(2).all(|e| side(e) > 0.) || hull.windows(2).all(|e| side(e) < 0.);
    !inside && geom::dist_to_polyline(&hull, center[0], center[1]) > radius + TORSO_DEPTH
}

impl CafeFloor {
    /// A queue cast too close to the counter leaves a paying guest no route
    /// past the person behind them. Translate the line toward its entrance,
    /// preserving the authored spacing, only if the whole move fits.
    fn fit_queue(&self, layout: &mut VenueLayout) {
        let Some(record) = layout.cafe.as_ref() else { return };
        let [a, b] = [record.till, record.pickup];
        let span = geom::hypot(b[0] - a[0], b[1] - a[1]);
        if span <= 1e-6 {
            return;
        }
        let Some(&head) = record.queue.first() else { return };
        let gap = geom::dist_to_polyline(&[a, b], head[0], head[1]);
        // Shift parallel to the entrance normal, keeping the line's
        // lateral position in the room. A rail parallel to the entrance
        // normal cannot be cleared by that motion.
        let projection = ((b[0] - a[0]) / span).abs();
        if gap >= SERVICE_CLEARANCE || projection <= 1e-6 {
            return;
        }
        let shift = (SERVICE_CLEARANCE + CLEARANCE_M - gap) / projection;
        let [nx, nz] = layout.door_normal;
        let moved = |p: [f64; 3]| [p[0] + shift * nx, p[1], p[2] + shift * nz];
        let line: Vec<_> = layout.slots.iter()
            .filter(|s| s.kind == SmartSlotKind::CheckoutQueueSlot)
            .map(|s| s.pos)
            .collect();
        let Some(&tail) = line.last() else { return };
        if line.len() != record.queue.len()
            || record.queue.iter().any(|p| p[1] - shift < record.door[1] + CAFE_RADIUS
                || geom::dist_to_polyline(&[a, b], p[0], p[1] - shift) < SERVICE_CLEARANCE)
            || !self.clear(xz(layout.entrance_inside), xz(moved(tail)))
            || geom::hypot(moved(tail)[0] - layout.entrance_inside[0],
                moved(tail)[2] - layout.entrance_inside[2]) < SERVICE_CLEARANCE
        {
            return;
        }
        for (index, &pos) in line.iter().enumerate() {
            let at = xz(moved(pos));
            if !self.clear(at, at)
                || index > 0 && !self.clear(xz(moved(line[index - 1])), at)
                || layout.slots.iter().any(|s| {
                    matches!(s.kind, SmartSlotKind::CafeSeat | SmartSlotKind::CafePickup)
                        && geom::hypot(s.pos[0] - pos[0], s.pos[2] - pos[2]) >= SERVICE_CLEARANCE
                        && geom::hypot(s.pos[0] - at[0], s.pos[2] - at[1]) < SERVICE_CLEARANCE
                })
            {
                return;
            }
        }
        let Some(mut ahead) = layout.slots.iter()
            .find(|s| s.kind == SmartSlotKind::CheckoutRegisterShopper).map(|s| s.pos)
        else { return };
        for slot in &mut layout.slots {
            if slot.kind == SmartSlotKind::CheckoutQueueSlot {
                slot.pos = moved(slot.pos);
                slot.heading = (ahead[0] - slot.pos[0]).atan2(ahead[2] - slot.pos[2]);
                ahead = slot.pos;
            }
        }
        for node in &mut layout.nav_nodes {
            if line.contains(&node.pos) {
                node.pos = moved(node.pos);
            }
        }
        // Keep the fitted local record consistent with the installed marks.
        let record = std::sync::Arc::make_mut(layout.cafe.as_mut().unwrap());
        for path in &mut record.paths {
            for point in path {
                if record.queue.contains(point) {
                    point[1] -= shift;
                }
            }
        }
        for point in &mut record.queue {
            point[1] -= shift;
        }
    }

    fn clear(&self, from: P2, to: P2) -> bool {
        self.tables.iter().all(|&([x, z], r)| {
            geom::dist_to_polyline(&[from, to], x, z) > r + CAFE_RADIUS
        }) && self.solids.iter().all(|&body| {
            let start = geom::obb_signed_clearance(from[0], from[1], body);
            // A seated actor may start inside its bench. Only allow a step that
            // immediately heads out of the solid, never through its far side.
            let allow_escape = start <= CAFE_RADIUS && {
                let delta = [to[0] - from[0], to[1] - from[1]];
                let probe = (0.001 / delta[0].hypot(delta[1]).max(0.001)).min(1.);
                let p = [from[0] + probe * delta[0], from[1] + probe * delta[1]];
                geom::obb_signed_clearance(p[0], p[1], body) > start
            };
            geom::disc_sweep_hit(from, to, CAFE_RADIUS, body, allow_escape).is_none()
        })
    }

    fn front_edge(&self, seat: P2, forward: P2, radius: f64) -> Option<P2> {
        let outer = [seat[0] + forward[0] * APPROACH_M, seat[1] + forward[1] * APPROACH_M];
        let hit = self.solids.iter()
            .filter_map(|&b| geom::disc_sweep_hit(outer, seat, radius, b, false))
            .min_by(f64::total_cmp)?;
        let d = APPROACH_M * (1. - hit) + CLEARANCE_M;
        Some([seat[0] + d * forward[0], seat[1] + d * forward[1]])
    }

    fn transfer(&self, seat: &SlotSpec) -> Option<BenchTransfer> {
        let p = xz(seat.pos);
        let (dx, dz) = seat.heading.sin_cos();
        let bench = self.solids.iter().find(|&&b| geom::obb_signed_clearance(p[0], p[1], b) <= 0.)?;
        let front = self.front_edge(p, [dx, dz], CAFE_RADIUS)?;
        if self.clear(front, front) {
            return None;
        }
        let edge = self.front_edge(p, [dx, dz], TORSO_DEPTH)?;
        let depth = geom::hypot(edge[0] - p[0], edge[1] - p[1]);
        let lateral = ((CHAIR_REACH - CLEARANCE_M).powi(2) - depth.powi(2)).sqrt();
        if !lateral.is_finite() {
            return None;
        }
        for side in [-1., 1.] {
            let axis = [side * dz, -side * dx];
            let offset = |distance: f64| [edge[0] + axis[0] * distance, edge[1] + axis[1] * distance];
            let entry = offset(APPROACH_M);
            let mark = offset(lateral);
            if !self.clear(entry, entry) {
                continue;
            }
            // The only allowed contact is with the designated bench as the
            // resident takes the last step onto the seat.
            let shoulder = CAFE_RADIUS - TORSO_DEPTH;
            let outer = offset(APPROACH_M + shoulder);
            let inner = offset(lateral - shoulder);
            if self.solids.iter().any(|&b| {
                geom::disc_sweep_hit(outer, inner, TORSO_DEPTH, b, false).is_some()
                    || (b != *bench && geom::disc_sweep_hit(mark, p, CAFE_RADIUS, b, false).is_some())
            }) || self.tables.iter().any(|&(center, radius)| {
                !clears_table(entry, mark, axis, center, radius)
                    || !clears_table(mark, p, axis, center, radius)
            }) {
                continue;
            }
            return Some(BenchTransfer {
                seat: seat.pos,
                entry: [entry[0], seat.pos[1], entry[1]],
                mark: [mark[0], seat.pos[1], mark[1]],
                heading: seat.heading,
            });
        }
        None
    }
}

/// A live walkable interior venue with navmesh, Smart Objects, checkout queues, and sliding doors.
#[derive(Clone, Debug)]
pub struct Venue {
    pub id: VenueId,
    pub building_id: String,
    pub name: String,
    pub kind: VenueKind,
    pub floor_y: f64,
    pub entrance_outside: [f64; 3],
    pub entrance_inside: [f64; 3],
    pub door_center: [f64; 3],
    pub door_normal: P2,
    pub radius_m: f64,
    pub slots: Vec<SmartObjectSlot>,
    pub nav_nodes: Vec<InteriorNavNode>,
    nav_adj: Vec<Vec<(usize, f64)>>,
    cafe_floor: CafeFloor,
    pub checkout_lanes: Vec<CheckoutLane>,
    /// A cafe's orders and its barista, for a layout with places to work (`cafe.rs`).
    pub counter: Option<crate::cafe::Counter>,
    pub cafe: Option<std::sync::Arc<crate::cafe::CafeRecord>>,
    /// Sliding entrance door open fraction `[0, 1]`.
    pub door_open: f32,
    door_was_open: bool,
}

impl Venue {
    pub fn from_layout(id: VenueId, mut layout: VenueLayout) -> Self {
        let floor_y = layout.floor_y;
        let cafe_floor = cafe_floor(&layout);
        cafe_floor.fit_queue(&mut layout);
        let slots: Vec<SmartObjectSlot> = layout
            .slots
            .into_iter()
            .enumerate()
            .map(|(i, s)| SmartObjectSlot {
                id: i as SlotId,
                kind: s.kind,
                pos: [s.pos[0], if s.pos[1].is_finite() { s.pos[1] } else { floor_y }, s.pos[2]],
                heading: s.heading,
                group: s.group,
                queue_order: s.queue_order,
                duration_s: s.duration_s,
                occupant: ID_NONE,
            })
            .collect();

        let mut nav_adj = vec![Vec::new(); layout.nav_nodes.len()];
        for &(a, b) in &layout.nav_edges {
            if a < layout.nav_nodes.len() && b < layout.nav_nodes.len() && a != b {
                let pa = layout.nav_nodes[a].pos;
                let pb = layout.nav_nodes[b].pos;
                if !cafe_floor.clear(xz(pa), xz(pb)) || !cafe_floor.clear(xz(pb), xz(pa))
                {
                    continue;
                }
                let d = geom::hypot(pb[0] - pa[0], pb[2] - pa[2]).hypot(pb[1] - pa[1]);
                nav_adj[a].push((b, d));
                nav_adj[b].push((a, d));
            }
        }
        for adj in &mut nav_adj {
            adj.sort_by_key(|&(n, _)| n);
            adj.dedup_by_key(|e| e.0);
        }

        // Assemble checkout lanes from slots grouped by `group`.
        let mut lane_map: HashMap<u16, (Option<SlotId>, Option<SlotId>, Vec<(u8, SlotId)>)> = HashMap::new();
        for s in &slots {
            match s.kind {
                SmartSlotKind::CheckoutRegisterCashier => {
                    lane_map.entry(s.group).or_insert((None, None, Vec::new())).0 = Some(s.id);
                }
                SmartSlotKind::CheckoutRegisterShopper => {
                    lane_map.entry(s.group).or_insert((None, None, Vec::new())).1 = Some(s.id);
                }
                SmartSlotKind::CheckoutQueueSlot => {
                    lane_map.entry(s.group).or_insert((None, None, Vec::new())).2.push((s.queue_order, s.id));
                }
                _ => {}
            }
        }
        let mut lane_keys: Vec<u16> = lane_map.keys().copied().collect();
        lane_keys.sort_unstable();
        let mut checkout_lanes = Vec::new();
        for lane_index in lane_keys {
            let (cashier, shopper, mut q) = lane_map.remove(&lane_index).unwrap();
            if let (Some(cashier_slot), Some(shopper_slot)) = (cashier, shopper) {
                q.sort_by_key(|&(ord, id)| (ord, id));
                checkout_lanes.push(CheckoutLane {
                    lane_index,
                    cashier_slot,
                    shopper_slot,
                    cashier_id: ID_NONE,
                    active_shopper_id: ID_NONE,
                    items_remaining: 0,
                    scan_timer_s: 0.0,
                    queue_slots: q.into_iter().map(|(_, id)| id).collect(),
                    queue: Vec::new(),
                });
            }
        }

        let counter = slots.iter().any(|s| s.kind == SmartSlotKind::CafeCounter).then(Default::default);
        Self {
            id,
            counter,
            cafe: layout.cafe,
            building_id: layout.building_id,
            name: layout.name,
            kind: layout.kind,
            floor_y,
            entrance_outside: layout.entrance_outside,
            entrance_inside: layout.entrance_inside,
            door_center: layout.door_center,
            door_normal: layout.door_normal,
            radius_m: layout.radius_m,
            slots,
            nav_nodes: layout.nav_nodes,
            nav_adj,
            cafe_floor,
            checkout_lanes,
            door_open: 0.0,
            door_was_open: false,
        }
    }

    pub(crate) fn walk_clear(&self, from: P2, to: P2) -> bool {
        self.cafe_floor.clear(from, to) || self.bench_heading(from, to).is_some()
    }

    /// Keep a stationary item clear of the floor solids and the full
    /// width of the walkable routes, including between navigation marks.
    pub(crate) fn storage_clear(&self, pos: P2, radius: f64) -> bool {
        let clearance = CAFE_RADIUS + radius;
        self.cafe_floor.clear(pos, pos)
            && self.nav_nodes.iter().all(|n| {
                let [x, z] = xz(n.pos);
                (x - pos[0]).hypot(z - pos[1]) >= clearance
            })
            && self.nav_adj.iter().enumerate().all(|(i, links)| {
                links.iter().filter(|&&(j, _)| j > i).all(|&(j, _)| {
                    let edge = [xz(self.nav_nodes[i].pos), xz(self.nav_nodes[j].pos)];
                    geom::dist_to_polyline(&edge, pos[0], pos[1]) >= clearance
                })
            })
    }

    pub(crate) fn bench_heading(&self, from: P2, to: P2) -> Option<f64> {
        self.cafe_floor.transfers.iter().find(|t| t.segment(from, to)).map(|t| t.heading)
    }

    /// A built-in bench contains the seat itself. The walking part ends at
    /// its accessible edge. The seat transition takes the last step.
    fn approach(&self, target: [f64; 3]) -> [f64; 3] {
        let point = [target[0], target[2]];
        if self.walk_clear(point, point) {
            return target;
        }
        let Some(seat) = self.slots.iter().find(|s| s.kind == SmartSlotKind::CafeSeat && s.pos == target)
        else { return target };
        let (dx, dz) = seat.heading.sin_cos();
        let Some(edge) = self.cafe_floor.front_edge(point, [dx, dz], CAFE_RADIUS)
        else { return target };
        [edge[0], target[1], edge[1]]
    }

    /// Nearest visible interior navmesh node to world `(x, z)`.
    pub fn nearest_nav_node(&self, pos: P2) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for (i, n) in self.nav_nodes.iter().enumerate() {
            if !self.cafe_floor.clear(pos, xz(n.pos)) {
                continue;
            }
            let d2 = (n.pos[0] - pos[0]).powi(2) + (n.pos[2] - pos[1]).powi(2);
            if best.is_none_or(|(bd, bi)| d2 < bd - 1e-9 || ((d2 - bd).abs() <= 1e-9 && i < bi)) {
                best = Some((d2, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// A departure from the till follows the open strip along the counter.
    /// The shortest graph path otherwise retraces the incoming queue.
    fn counter_passage(&self, from: [f64; 3], to: [f64; 3]) -> Option<Vec<[f64; 3]>> {
        self.cafe.as_ref()?;
        let finish = self.slots.iter().find(|s| s.kind == SmartSlotKind::CafePickup && s.pos == to)?;
        let till = self.slots.iter().find(|s| s.kind == SmartSlotKind::CheckoutRegisterShopper)?.pos;
        let pickup = self.slots.iter().find(|s| s.kind == SmartSlotKind::CafePickup && s.group == 0)?.pos;
        let at = |p: [f64; 3]| geom::hypot(p[0] - from[0], p[2] - from[2]) <= CAFE_RADIUS;
        let leaving_till = at(till);
        if !leaving_till && !(finish.group == 0 && self.slots.iter().any(|s| {
            s.kind == SmartSlotKind::CafePickup && s.group != 0 && at(s.pos)
        })) {
            return None;
        }
        let clear = |a: [f64; 3], b: [f64; 3]| {
            self.cafe_floor.clear(xz(a), xz(b)) && self.slots.iter().all(|s| {
                s.kind != SmartSlotKind::CheckoutQueueSlot
                    || geom::dist_to_polyline(&[xz(a), xz(b)], s.pos[0], s.pos[2]) >= SERVICE_CLEARANCE
            })
        };
        if clear(from, to) {
            return Some(vec![to]);
        }
        if !leaving_till {
            return None;
        }
        let dx = pickup[0] - till[0];
        let dz = pickup[2] - till[2];
        let length_sq = dx * dx + dz * dz;
        if length_sq <= 1e-9 {
            return None;
        }
        let t = (((to[0] - till[0]) * dx + (to[2] - till[2]) * dz) / length_sq).clamp(0., 1.);
        let turn = [till[0] + t * dx, till[1], till[2] + t * dz];
        if !clear(turn, to) {
            return None;
        }
        if clear(from, turn) {
            return Some(vec![turn, to]);
        }
        // A customer may have stopped just short of the till. Step into
        // their own space before turning across the head of the queue.
        (self.cafe_floor.clear(xz(from), xz(till)) && clear(till, turn))
            .then(|| vec![till, turn, to])
    }

    /// Deterministic A* path inside the venue navmesh from `from` to `to` (both world `[x, y, z]`).
    /// Ends at the accessible approach, or returns no route when blocked.
    pub fn find_path(&self, from: [f64; 3], to: [f64; 3]) -> Vec<[f64; 3]> {
        if let Some(path) = self.counter_passage(from, to) {
            return path;
        }
        let transfers = &self.cafe_floor.transfers;
        let exit = transfers.iter().find(|t| t.segment(xz(from), xz(t.mark)));
        let entry = transfers.iter().find(|t| t.seat == to);
        let start = exit.map_or(from, |t| t.entry);
        let goal = entry.map_or_else(|| self.approach(to), |t| t.entry);
        let mut path = self.walk_path(start, goal);
        if path.is_empty() {
            return path;
        }
        if let Some(t) = exit {
            path.insert(0, t.entry);
            if xz(from) != xz(t.mark) && (xz(from) == xz(t.seat) || t.segment(xz(from), xz(t.seat))) {
                path.insert(0, t.mark);
            }
        }
        if let Some(t) = entry {
            path.push(t.mark);
        }
        path
    }

    fn walk_path(&self, from: [f64; 3], to: [f64; 3]) -> Vec<[f64; 3]> {
        if !self.cafe_floor.clear(xz(to), xz(to)) {
            return Vec::new();
        }
        let direct = || {
            if self.cafe_floor.clear(xz(from), xz(to)) { vec![to] } else { Vec::new() }
        };
        let (Some(start), Some(goal)) = (
            self.nearest_nav_node([from[0], from[2]]),
            self.nearest_nav_node([to[0], to[2]]),
        ) else {
            return direct();
        };
        if start == goal {
            return vec![self.nav_nodes[start].pos, to];
        }
        let goal_p = self.nav_nodes[goal].pos;
        let h = |i: usize| {
            let p = self.nav_nodes[i].pos;
            geom::hypot(p[0] - goal_p[0], p[2] - goal_p[2])
        };
        let mut open = BinaryHeap::new();
        let mut g_score = vec![f64::INFINITY; self.nav_nodes.len()];
        let mut parent = vec![usize::MAX; self.nav_nodes.len()];
        g_score[start] = 0.0;
        open.push(NavOpen { f: h(start), g: 0.0, node: start });

        let mut reached = false;
        while let Some(cur) = open.pop() {
            if cur.node == goal {
                reached = true;
                break;
            }
            if cur.g > g_score[cur.node] + 1e-9 {
                continue;
            }
            for &(next, cost) in &self.nav_adj[cur.node] {
                let ng = cur.g + cost;
                if ng + 1e-9 < g_score[next] {
                    g_score[next] = ng;
                    parent[next] = cur.node;
                    open.push(NavOpen { f: ng + h(next), g: ng, node: next });
                }
            }
        }

        if !reached {
            return direct();
        }
        let mut nodes = Vec::new();
        let mut cur = goal;
        while cur != usize::MAX {
            nodes.push(self.nav_nodes[cur].pos);
            if cur == start {
                break;
            }
            cur = parent[cur];
        }
        nodes.reverse();
        nodes.push(to);
        nodes
    }

    /// Claim a deterministic free slot of `kind` (selecting the `prefer_index`-th free slot mod count).
    pub fn claim_free_slot(&mut self, kind: SmartSlotKind, citizen_id: u32, prefer_index: usize) -> Option<SlotId> {
        let free: Vec<SlotId> = self
            .slots
            .iter()
            .filter(|s| s.kind == kind && s.is_free())
            .map(|s| s.id)
            .collect();
        if free.is_empty() {
            return None;
        }
        let chosen = free[prefer_index % free.len()];
        self.slots[chosen as usize].occupant = citizen_id;
        Some(chosen)
    }

    /// Claim the first free slot of `kind` in `group`.
    pub fn claim_in_group(&mut self, kind: SmartSlotKind, group: u16, citizen_id: u32) -> Option<SlotId> {
        let s = self.slots.iter_mut().find(|s| s.kind == kind && s.group == group && s.is_free())?;
        s.occupant = citizen_id;
        Some(s.id)
    }

    /// Release a slot owned by `citizen_id`.
    pub fn release_slot(&mut self, slot_id: SlotId, citizen_id: u32) {
        if let Some(s) = self.slots.get_mut(slot_id as usize) {
            if s.occupant == citizen_id {
                s.occupant = ID_NONE;
            }
        }
    }

    /// Assign a cashier citizen to a checkout lane.
    pub fn assign_cashier(&mut self, lane_idx: usize, citizen_id: u32) -> Option<SlotId> {
        let lane = self.checkout_lanes.get_mut(lane_idx)?;
        lane.cashier_id = citizen_id;
        let slot_id = lane.cashier_slot;
        self.slots[slot_id as usize].occupant = citizen_id;
        Some(slot_id)
    }

    /// Join the shortest open checkout queue (FIFO). Returns `(lane_index, assigned_slot_id)`.
    pub fn join_checkout_queue(
        &mut self,
        citizen_id: u32,
        items_count: u8,
        patience_s: f64,
    ) -> Option<(u16, SlotId)> {
        // Pick lane with fewest active+queued shoppers and at least one free slot.
        let mut best: Option<(usize, usize)> = None;
        for (idx, lane) in self.checkout_lanes.iter().enumerate() {
            let active = usize::from(lane.active_shopper_id != ID_NONE);
            let load = active + lane.queue.len();
            let capacity = 1 + lane.queue_slots.len();
            if load >= capacity {
                continue;
            }
            if best.is_none_or(|(bl, bi)| load < bl || (load == bl && idx < bi)) {
                best = Some((load, idx));
            }
        }
        let (_, lane_idx) = best?;
        let lane = &mut self.checkout_lanes[lane_idx];
        let items = items_count.max(2);

        if lane.active_shopper_id == ID_NONE && lane.queue.is_empty() {
            lane.active_shopper_id = citizen_id;
            lane.items_remaining = items;
            lane.scan_timer_s = 1.1;
            let slot_id = lane.shopper_slot;
            self.slots[slot_id as usize].occupant = citizen_id;
            return Some((lane.lane_index, slot_id));
        }

        let pos_in_queue = lane.queue.len();
        let slot_id = *lane.queue_slots.get(pos_in_queue)?;
        self.slots[slot_id as usize].occupant = citizen_id;
        lane.queue.push(QueueMember {
            citizen_id,
            patience_s: patience_s.max(8.0),
            waited_s: 0.0,
            items_count: items,
            slot_id,
        });
        Some((lane.lane_index, slot_id))
    }

    /// Attempt a rude queue cut by `offender_id` in `lane_idx` (e.g. high volatility / low patience).
    /// Returns the displaced `victim_id` if a cut happened (to register a social grievance!).
    pub fn cut_checkout_queue(&mut self, lane_idx: usize, offender_id: u32) -> Option<(u32, VenueEvent)> {
        let lane = self.checkout_lanes.get_mut(lane_idx)?;
        let pos = lane.queue.iter().position(|m| m.citizen_id == offender_id)?;
        if pos == 0 {
            return None;
        }
        let victim_id = lane.queue[pos - 1].citizen_id;
        lane.queue.swap(pos - 1, pos);
        // Reassign physical queue slots cleanly so bodies never share a slot.
        for (k, member) in lane.queue.iter_mut().enumerate() {
            if let Some(&slot_id) = lane.queue_slots.get(k) {
                member.slot_id = slot_id;
                self.slots[slot_id as usize].occupant = member.citizen_id;
            }
        }
        Some((
            victim_id,
            VenueEvent::QueueCut {
                venue_id: self.id,
                lane: lane.lane_index,
                victim_id,
                offender_id,
            },
        ))
    }

    /// Look up the current assigned target slot for a shopper in checkout (register or queue).
    pub fn checkout_slot_for(&self, citizen_id: u32) -> Option<(u16, SlotId, bool)> {
        for lane in &self.checkout_lanes {
            if lane.active_shopper_id == citizen_id {
                return Some((lane.lane_index, lane.shopper_slot, true));
            }
            if let Some(m) = lane.queue.iter().find(|m| m.citizen_id == citizen_id) {
                return Some((lane.lane_index, m.slot_id, false));
            }
        }
        None
    }

    /// Remove a shopper from any checkout lane (e.g. if they leave early or despawn).
    pub fn leave_checkout(&mut self, citizen_id: u32) {
        for lane in &mut self.checkout_lanes {
            if lane.active_shopper_id == citizen_id {
                self.slots[lane.shopper_slot as usize].occupant = ID_NONE;
                lane.active_shopper_id = ID_NONE;
                lane.items_remaining = 0;
            }
            if let Some(pos) = lane.queue.iter().position(|m| m.citizen_id == citizen_id) {
                let removed = lane.queue.remove(pos);
                if self.slots[removed.slot_id as usize].occupant == citizen_id {
                    self.slots[removed.slot_id as usize].occupant = ID_NONE;
                }
                for (k, m) in lane.queue.iter_mut().enumerate() {
                    if let Some(&sid) = lane.queue_slots.get(k) {
                        m.slot_id = sid;
                        self.slots[sid as usize].occupant = m.citizen_id;
                    }
                }
                if let Some(&last_sid) = lane.queue_slots.get(lane.queue.len()) {
                    self.slots[last_sid as usize].occupant = ID_NONE;
                }
            }
        }
    }

    /// Advance checkout queues, scanning timers, and proximity sliding doors.
    /// `actor_positions` are world `[x, z]` positions of nearby NPCs & player.
    pub fn step(&mut self, dt: f64, actor_positions: &[P2], events: &mut Vec<VenueEvent>) {
        // 1. Proximity sliding entrance door.
        let near_door = actor_positions
            .iter()
            .any(|p| geom::hypot(p[0] - self.door_center[0], p[1] - self.door_center[2]) <= 3.2);
        let rate = (dt as f32) * 1.4;
        if near_door {
            if !self.door_was_open && self.door_open < 0.05 {
                events.push(VenueEvent::SlidingDoorOpened { venue_id: self.id, pos: self.door_center });
            }
            self.door_open = (self.door_open + rate).min(1.0);
            self.door_was_open = true;
        } else {
            self.door_open = (self.door_open - rate * 0.7).max(0.0);
            if self.door_open <= 0.01 {
                self.door_was_open = false;
            }
        }

        // 2. Checkout register scanning & FIFO queue advancement.
        let venue_id = self.id;
        for lane in &mut self.checkout_lanes {
            // a cafe's guest is asked by the barista (`cafe::Counter`), nothing is scanned
            if lane.active_shopper_id != ID_NONE && self.counter.is_none() {
                lane.scan_timer_s -= dt;
                if lane.scan_timer_s <= 0.0 {
                    let pos = self.slots[lane.shopper_slot as usize].pos;
                    if lane.items_remaining > 0 {
                        lane.items_remaining -= 1;
                        lane.scan_timer_s = 1.05;
                        events.push(VenueEvent::ItemScanned {
                            venue_id,
                            lane: lane.lane_index,
                            shopper_id: lane.active_shopper_id,
                            pos,
                        });
                    }
                    if lane.items_remaining == 0 {
                        let finished = lane.active_shopper_id;
                        lane.active_shopper_id = ID_NONE;
                        self.slots[lane.shopper_slot as usize].occupant = ID_NONE;
                        events.push(VenueEvent::ShopperCheckoutComplete {
                            venue_id,
                            lane: lane.lane_index,
                            shopper_id: finished,
                            pos,
                        });
                    }
                }
            }

            // Pull front FIFO member up to register when open.
            if lane.active_shopper_id == ID_NONE && !lane.queue.is_empty() {
                let next = lane.queue.remove(0);
                if self.slots[next.slot_id as usize].occupant == next.citizen_id {
                    self.slots[next.slot_id as usize].occupant = ID_NONE;
                }
                lane.active_shopper_id = next.citizen_id;
                lane.items_remaining = next.items_count;
                lane.scan_timer_s = 1.2;
                self.slots[lane.shopper_slot as usize].occupant = next.citizen_id;

                // Shift remaining queue members forward by one slot.
                for (k, m) in lane.queue.iter_mut().enumerate() {
                    let old_slot = m.slot_id;
                    if self.slots[old_slot as usize].occupant == m.citizen_id {
                        self.slots[old_slot as usize].occupant = ID_NONE;
                    }
                    if let Some(&new_slot) = lane.queue_slots.get(k) {
                        m.slot_id = new_slot;
                        self.slots[new_slot as usize].occupant = m.citizen_id;
                    }
                }
            }

            // Track patience of waiting shoppers.
            for m in &mut lane.queue {
                let prev = m.waited_s;
                m.waited_s += dt;
                if prev < m.patience_s && m.waited_s >= m.patience_s {
                    events.push(VenueEvent::QueueImpatient {
                        venue_id,
                        lane: lane.lane_index,
                        citizen_id: m.citizen_id,
                    });
                }
            }
        }
    }
}

/// Collection of active walkable Tier-1 venues.
#[derive(Clone, Debug, Default)]
pub struct VenueRegistry {
    venues: Vec<Venue>,
    by_building: HashMap<String, VenueId>,
}

impl VenueRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    // Street records can supply a bare key while placed layouts retain
    // their qualified asset ID. Normalize the index in both directions and
    // keep the original ID on the venue for live doors and furnishings.
    fn building_key(id: &str) -> &str {
        id.trim_start_matches("sf-building-")
    }

    pub fn register(&mut self, layout: VenueLayout) -> VenueId {
        if let Some(existing) = self.by_building(&layout.building_id) {
            self.venues[existing as usize] = Venue::from_layout(existing, layout);
            return existing;
        }
        let id = self.venues.len() as VenueId;
        self.by_building.insert(Self::building_key(&layout.building_id).to_owned(), id);
        self.venues.push(Venue::from_layout(id, layout));
        id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.venues.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.venues.is_empty()
    }

    #[inline]
    pub fn all(&self) -> &[Venue] {
        &self.venues
    }

    #[inline]
    pub fn all_mut(&mut self) -> &mut [Venue] {
        &mut self.venues
    }

    #[inline]
    pub fn get(&self, id: VenueId) -> Option<&Venue> {
        self.venues.get(id as usize)
    }

    #[inline]
    pub fn get_mut(&mut self, id: VenueId) -> Option<&mut Venue> {
        self.venues.get_mut(id as usize)
    }

    pub fn by_building(&self, building_id: &str) -> Option<VenueId> {
        self.by_building.get(Self::building_key(building_id)).copied()
    }

    pub fn find_by_kind(&self, kind: VenueKind) -> Option<VenueId> {
        self.venues.iter().find(|v| v.kind == kind).map(|v| v.id)
    }
}

// ---------------------------------------------------------------------------
// Built-in flagship venue presets matching `@venue-assets` & 21 Beaver Street
// ---------------------------------------------------------------------------

/// Flagship Walkable SF Supermarket ("BAY MARKET", SF building ID `79377222`,
/// 182 2nd St / corner of 2nd St & Howard St).
pub const BAY_MARKET_BUILDING_ID: &str = "79377222";

/// 21 Beaver Street walkable house (SF building ID `266146886`).
pub const BEAVER_HOUSE_BUILDING_ID: &str = "266146886";

/// Build the exact Bay Market walkable supermarket `VenueLayout` at `ground_scale`
/// (pass `eo_data::groundscale::scale()` for live SF world, or `1.0` for surveyed 1:1).
pub fn bay_market_layout(ground_scale: f64, floor_y: f64) -> VenueLayout {
    // Surveyed 1:1 ring from building-metadata for 79377222 (positive winding, 24.0 x 24.0 m).
    let r0 = [1823.7 * ground_scale, -988.0 * ground_scale];
    let r1 = [1840.7 * ground_scale, -971.0 * ground_scale];
    let r2 = [1823.6 * ground_scale, -954.2 * ground_scale];

    // Local frame: origin = r1, +X across = (r2 - r1)/24, +Z back = (r0 - r1)/24.
    let ax = (r2[0] - r1[0]) / 24.0;
    let az = (r2[1] - r1[1]) / 24.0;
    let bx = (r0[0] - r1[0]) / 24.0;
    let bz = (r0[1] - r1[1]) / 24.0;

    let to_world = |lx: f64, lz: f64| -> [f64; 3] {
        [r1[0] + ax * lx + bx * lz, floor_y, r1[1] + az * lx + bz * lz]
    };
    let local_dir_heading = |dx: f64, dz: f64| -> f64 {
        let wx = ax * dx + bx * dz;
        let wz = az * dx + bz * dz;
        wx.atan2(wz)
    };
    let n_len = bx.hypot(bz).max(1e-9);
    let door_normal = [-bx / n_len, -bz / n_len];

    let mut slots = Vec::new();
    // 2 CartDispenser slots near entrance right.
    for &(lx, lz) in &[(15.5, 2.9), (17.2, 2.9)] {
        slots.push(SlotSpec {
            kind: SmartSlotKind::CartDispenser,
            pos: to_world(lx, lz),
            heading: local_dir_heading(0.0, 1.0),
            group: 0,
            queue_order: 0,
            duration_s: 2.5,
        });
    }

    // 18 ShelfBrowseSlots: produce islands, 4 gondola aisles, deli, rear coolers.
    let shelf_specs: &[(f64, f64, f64, f64)] = &[
        // Produce
        (16.8, 5.0, 1.0, 0.0),
        (20.7, 5.0, -1.0, 0.0),
        (16.8, 7.7, 1.0, 0.0),
        (20.7, 7.7, -1.0, 0.0),
        // Gondola aisles
        (4.1, 13.0, -1.0, 0.0),
        (4.1, 17.0, -1.0, 0.0),
        (5.3, 13.5, 1.0, 0.0),
        (5.3, 17.5, 1.0, 0.0),
        (7.7, 13.0, -1.0, 0.0),
        (7.7, 17.0, -1.0, 0.0),
        (8.9, 13.5, 1.0, 0.0),
        (8.9, 17.5, 1.0, 0.0),
        (11.3, 13.0, -1.0, 0.0),
        (11.3, 17.0, -1.0, 0.0),
        (12.5, 13.5, 1.0, 0.0),
        (12.5, 17.5, 1.0, 0.0),
        // Deli counter
        (19.7, 13.5, 1.0, 0.0),
        (19.7, 16.8, 1.0, 0.0),
        // Rear coolers
        (4.5, 21.5, 0.0, 1.0),
        (9.0, 21.5, 0.0, 1.0),
        (14.0, 21.5, 0.0, 1.0),
        (18.5, 21.5, 0.0, 1.0),
    ];
    for &(lx, lz, fx, fz) in shelf_specs {
        slots.push(SlotSpec {
            kind: SmartSlotKind::ShelfBrowseSlot,
            pos: to_world(lx, lz),
            heading: local_dir_heading(fx, fz),
            group: 0,
            queue_order: 0,
            duration_s: 6.0,
        });
    }

    // 3 Checkout lanes: cashier on open cashier side (cx - 0.90 = 1.60 / 4.40 / 7.20, clear of
    // solid checkout cabinets [cx-0.54..cx+0.70] by 0.36 m) + shopper register + 4 FIFO queue slots each.
    let checkout_lanes: &[(u16, f64, f64)] = &[(0, 1.60, 3.55), (1, 4.40, 6.35), (2, 7.20, 9.15)];
    for &(lane, cx, sx) in checkout_lanes {
        slots.push(SlotSpec {
            kind: SmartSlotKind::CheckoutRegisterCashier,
            pos: to_world(cx, 4.1),
            heading: local_dir_heading(1.0, 0.0),
            group: lane,
            queue_order: 0,
            duration_s: 3600.0,
        });
        slots.push(SlotSpec {
            kind: SmartSlotKind::CheckoutRegisterShopper,
            pos: to_world(sx, 4.1),
            heading: local_dir_heading(-1.0, 0.0),
            group: lane,
            queue_order: 0,
            duration_s: 8.0,
        });
        for (ord, &qz) in [5.2, 6.3, 7.4, 8.5].iter().enumerate() {
            slots.push(SlotSpec {
                kind: SmartSlotKind::CheckoutQueueSlot,
                pos: to_world(sx, qz),
                heading: local_dir_heading(0.0, -1.0),
                group: lane,
                queue_order: ord as u8,
                duration_s: 10.0,
            });
        }
    }

    // Walkable interior navmesh with >= 0.35 m clearance from every fixture/wall collider
    // in `bay-market.provenance.json` (cart corral, checkouts, 4 produce islands, 4 gondolas,
    // deli counter, rear coolers, and exterior walls/door jambs):
    let coords: &[(f64, f64)] = &[
        // Entrance & front exit concourse (z = 1.8, clear of front wall <=0.4 and checkouts >=2.76)
        (12.0, -1.5), // 0: outside approach
        (12.0, 1.5),  // 1: vestibule
        (3.55, 1.8),  // 2: checkout 0 exit concourse
        (6.35, 1.8),  // 3: checkout 1 exit concourse
        (9.15, 1.8),  // 4: checkout 2 exit concourse
        (12.0, 1.8),  // 5: central front concourse
        // South-of-corral / north-of-produce open corridor (z = 3.5 and z = 4.7)
        (12.0, 3.5),  // 6: main entrance corridor
        (14.8, 3.5),  // 7: west of cart corral (z=3.5 clears corral <=2.55 by 0.95 m)
        (16.3, 3.5),  // 8: cart dispenser approach
        (18.8, 3.5),  // 9: east of cart corral
        (14.8, 4.7),  // 10: north-west produce lane
        (18.8, 4.7),  // 11: north-center produce lane
        (22.8, 4.7),  // 12: north-east produce lane
        // Middle produce lane (z = 7.7, 0.50 m clear of north tables <=7.2 and south tables >=8.2)
        (14.8, 7.7),  // 13: west produce lane
        (18.8, 7.7),  // 14: center produce crossroad
        (22.8, 7.7),  // 15: east produce lane
        // Main cross-aisle (z = 10.3, 0.70 m clear of south produce <=9.6 and gondolas >=11.0)
        (3.55, 10.3), // 16: checkout 0 cross-aisle junction
        (4.7, 10.3),  // 17: gondola aisle 1 head
        (6.35, 10.3), // 18: checkout 1 cross-aisle junction
        (8.3, 10.3),  // 19: gondola aisle 2 head
        (9.15, 10.3), // 20: checkout 2 cross-aisle junction
        (11.9, 10.3), // 21: gondola aisle 3 head
        (14.8, 10.3), // 22: west produce meets cross-aisle
        (15.5, 10.3), // 23: east of gondola 3 head
        (18.8, 10.3), // 24: center produce meets cross-aisle
        (19.7, 10.3), // 25: deli aisle head
        (22.8, 10.3), // 26: east produce meets cross-aisle
        // Mid-aisle nodes (z = 15.0)
        (4.7, 15.0),  // 27
        (8.3, 15.0),  // 28
        (11.9, 15.0), // 29
        (15.5, 15.0), // 30
        (19.7, 15.0), // 31
        // Rear cooler cross-aisle (z = 20.6, >=1.2 m clear of gondolas <=19.4 and coolers >=22.41)
        (4.7, 20.6),  // 32
        (8.3, 20.6),  // 33
        (11.9, 20.6), // 34
        (15.5, 20.6), // 35
        (19.7, 20.6), // 36
        // Checkout lane shopper registers (z = 4.1) & queue heads (z = 8.8)
        (3.55, 4.1),  // 37
        (6.35, 4.1),  // 38
        (9.15, 4.1),  // 39
        (3.55, 8.8),  // 40
        (6.35, 8.8),  // 41
        (9.15, 8.8),  // 42
    ];
    let nav_nodes = coords.iter().map(|&(lx, lz)| InteriorNavNode { pos: to_world(lx, lz) }).collect();
    let nav_edges = vec![
        // Entrance & front exit concourse
        (0, 1), (1, 5), (2, 3), (3, 4), (4, 5),
        // Central corridor south to cross-aisle & east past cart corral
        (5, 6), (6, 21), (6, 7), (7, 8), (8, 9),
        // Open produce perimeter & middle produce aisle (never cutting through tables)
        (7, 10), (9, 11), (10, 11), (11, 12),
        (10, 13), (11, 14), (12, 15),
        (13, 14), (14, 15),
        (13, 22), (14, 24), (15, 26),
        // Main cross-aisle (z = 10.3)
        (16, 17), (17, 18), (18, 19), (19, 20), (20, 21),
        (21, 22), (22, 23), (23, 24), (24, 25), (25, 26),
        // Gondola & deli vertical aisles
        (17, 27), (27, 32),
        (19, 28), (28, 33),
        (21, 29), (29, 34),
        (23, 30), (30, 35),
        (25, 31), (31, 36),
        // Rear cooler cross-aisle (z = 20.6)
        (32, 33), (33, 34), (34, 35), (35, 36),
        // Checkout lanes (straight along x = 3.55 / 6.35 / 9.15)
        (16, 40), (40, 37), (37, 2),
        (18, 41), (41, 38), (38, 3),
        (20, 42), (42, 39), (39, 4),
    ];

    VenueLayout {
        building_id: BAY_MARKET_BUILDING_ID.to_string(),
        name: "Bay Market".to_string(),
        kind: VenueKind::Supermarket,
        floor_y,
        entrance_outside: to_world(12.0, -1.5),
        entrance_inside: to_world(12.0, 1.5),
        door_center: to_world(12.0, 0.0),
        door_normal,
        radius_m: 20.0 * ground_scale.max(1.0),
        slots,
        nav_nodes,
        nav_edges,
        cafe: None,
    }
}

/// Build a compact walkable `VenueLayout` around an arbitrary home/cafe/office anchor
/// (e.g. 21 Beaver Street at its real doorway anchor `(pos, normal)`).
pub fn house_layout(building_id: &str, name: &str, door_pos: P2, door_normal: P2, floor_y: f64) -> VenueLayout {
    let n_len = door_normal[0].hypot(door_normal[1]).max(1e-9);
    let nx = door_normal[0] / n_len;
    let nz = door_normal[1] / n_len;
    // Inward = -normal, right = (-nz, nx).
    let ix = -nx;
    let iz = -nz;
    let rx = -nz;
    let rz = nx;
    let pt = |across: f64, depth: f64| [door_pos[0] + rx * across + ix * depth, floor_y, door_pos[1] + rz * across + iz * depth];
    let in_heading = ix.atan2(iz);
    let out_heading = nx.atan2(nz);

    let slots = vec![
        SlotSpec { kind: SmartSlotKind::HomeDoor, pos: pt(0.0, 0.6), heading: out_heading, group: 0, queue_order: 0, duration_s: 2.0 },
        SlotSpec { kind: SmartSlotKind::CafeSeat, pos: pt(-1.2, 3.2), heading: in_heading, group: 0, queue_order: 0, duration_s: 120.0 },
        SlotSpec { kind: SmartSlotKind::OfficeDesk, pos: pt(1.4, 4.0), heading: in_heading, group: 0, queue_order: 0, duration_s: 240.0 },
        SlotSpec { kind: SmartSlotKind::HomeBed, pos: pt(0.0, 6.2), heading: out_heading, group: 0, queue_order: 0, duration_s: 3600.0 },
    ];
    let nav_nodes = vec![
        InteriorNavNode { pos: pt(0.0, -1.2) },
        InteriorNavNode { pos: pt(0.0, 1.0) },
        InteriorNavNode { pos: pt(0.0, 3.5) },
        InteriorNavNode { pos: pt(0.0, 6.0) },
    ];
    let nav_edges = vec![(0, 1), (1, 2), (2, 3)];

    VenueLayout {
        building_id: building_id.to_string(),
        name: name.to_string(),
        kind: VenueKind::House,
        floor_y,
        entrance_outside: pt(0.0, -1.2),
        entrance_inside: pt(0.0, 1.0),
        door_center: [door_pos[0], floor_y, door_pos[1]],
        door_normal: [nx, nz],
        radius_m: 10.0,
        slots,
        nav_nodes,
        nav_edges,
        cafe: None,
    }
}

/// Convenience helper for 21 Beaver Street using the active `groundscale` factor.
pub fn beaver_house_layout(door_pos: P2, door_normal: P2, floor_y: f64) -> VenueLayout {
    let _ = groundscale::scale();
    house_layout(BEAVER_HOUSE_BUILDING_ID, "21 Beaver Street", door_pos, door_normal, floor_y)
}

#[cfg(test)]
mod venue_routes {
    use super::*;
    use crate::cafe::Placing;

    #[test]
    fn cafe_routes_sweep_rotated_solids_and_reach_authored_stations() {
        let record = crate::cafe::tests::record();
        for mirrored in [false, true] {
            for into in [[0., -1.], [0.6, 0.8], [-0.8, 0.6]] {
                let at = Placing { origin: [73., 4., -112.], into, mirrored };
                let v = Venue::from_layout(7, record.layout("room", "venue", &at));
                let xz = |p: [f64; 3]| [p[0], p[2]];
                let till = at.point(record.till[0], record.till[1]);
                let corner = at.point(2.05, 4.2);
                let around = at.point(2.2, 4.9);
                assert!(!v.walk_clear(xz(till), xz(around)));
                assert!(v.walk_clear(xz(till), xz(corner)));
                assert!(v.walk_clear(xz(corner), xz(around)));
                let mut stations = vec![v.entrance_outside, v.entrance_inside];
                stations.extend(v.slots.iter().map(|s| s.pos));
                for &from in &stations {
                    for &to in &stations {
                        if from == to { continue; }
                        let route = v.find_path(from, to);
                        let mut last = from;
                        for &point in &route {
                            assert!(v.walk_clear(xz(last), xz(point)), "{last:?} -> {point:?}");
                            assert!(v.walk_clear(xz(point), xz(point)));
                            last = point;
                        }
                        assert!(!route.is_empty(), "{from:?} -> {to:?}");
                        if v.walk_clear(xz(to), xz(to)) {
                            assert_eq!(last, to);
                        } else {
                            assert!(v.slots.iter().any(|s| s.kind == SmartSlotKind::CafeSeat && s.pos == to));
                            assert!((last[0] - to[0]).hypot(last[2] - to[2]) < 0.50);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn checkout_bypass_preserves_the_full_line_and_the_available_chairs() {
        let record = crate::cafe::tests::record();
        for mirrored in [false, true] {
            for into in [[0., -1.], [0.6, 0.8], [-0.8, 0.6]] {
                let at = Placing { origin: [15., 3., 50.], into, mirrored };
                let v = Venue::from_layout(0, record.layout("room", "venue", &at));
                let line = v.slots.iter().filter(|s| s.kind == SmartSlotKind::CheckoutQueueSlot)
                    .map(|s| xz(s.pos)).collect::<Vec<_>>();
                let till = at.point(record.till[0], record.till[1]);
                let pickup = at.point(record.pickup[0], record.pickup[1]);
                assert_eq!(line.len(), record.queue.len());
                for (i, p) in line.iter().enumerate() {
                    assert!(geom::dist_to_polyline(&[xz(till), xz(pickup)], p[0], p[1]) >= 0.75);
                    assert!(v.walk_clear(*p, *p));
                    if i > 0 {
                        let old = record.queue[i - 1];
                        let next = record.queue[i];
                        let distance = geom::hypot(next[0] - old[0], next[1] - old[1]);
                        assert!((geom::hypot(p[0] - line[i - 1][0], p[1] - line[i - 1][1]) - distance).abs() < 1e-6);
                        assert!(v.walk_clear(line[i - 1], *p));
                    }
                    let placed = v.cafe.as_ref().unwrap().queue[i];
                    let expected = at.point(placed[0], placed[1]);
                    assert!(geom::hypot(p[0] - expected[0], p[1] - expected[2]) < 1e-6);
                }
                let chairs = v.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat)
                    .filter(|s| crate::cafe_life::clear_of_service(&v, s)).count();
                assert_eq!(chairs, 8);
                let waiting = v.slots.iter().filter(|s| s.kind == SmartSlotKind::CafePickup
                    && s.group == 1 && geom::hypot(s.pos[0] - pickup[0], s.pos[2] - pickup[2]) >= 0.75)
                    .map(|s| s.pos).collect::<Vec<_>>();
                assert_eq!(waiting.len(), 2);
                for target in waiting.into_iter().chain([pickup]) {
                    let path = v.find_path(till, target);
                    assert_eq!(path.last(), Some(&target));
                    let mut from = till;
                    for to in path {
                        assert!(v.walk_clear(xz(from), xz(to)));
                        for &[x, z] in &line {
                            assert!(geom::dist_to_polyline(&[xz(from), xz(to)], x, z) >= 0.75);
                        }
                        from = to;
                    }
                }
            }
        }
    }

    #[test]
    fn a_clear_or_constrained_queue_keeps_its_original_marks() {
        let at = Placing { origin: [0.; 3], into: [0., 1.], mirrored: false };
        for already_clear in [false, true] {
            let mut record = crate::cafe::tests::record();
            if already_clear {
                for p in &mut record.queue {
                    p[1] -= 0.30;
                }
            } else {
                // There is no remaining room in front of the tail.
                record.queue.last_mut().unwrap()[1] = 1.3;
            }
            let v = Venue::from_layout(0, record.layout("room", "venue", &at));
            assert_eq!(v.cafe.as_ref().unwrap().queue, record.queue);
        }
    }

    #[test]
    fn cafe_tables_and_bench_transfers_preserve_all_station_routes() {
        let record = crate::cafe::tests::record();
        for mirrored in [false, true] {
            for into in [[0., -1.], [0.6, 0.8], [-0.8, 0.6]] {
                let at = Placing { origin: [73., 4., -112.], into, mirrored };
                for furnished in [false, true] {
                    let mut layout = record.clone();
                    if !furnished {
                        layout.tables.clear();
                    }
                    let v = Venue::from_layout(7, layout.layout("room", "venue", &at));
                    let mut stations = vec![v.entrance_outside, v.entrance_inside];
                    for s in &v.slots {
                        if !stations.contains(&s.pos) {
                            stations.push(s.pos);
                        }
                    }
                    assert_eq!(stations.len(), 28);
                    let [x, z, radius, _] = record.tables[0];
                    let a = xz(at.point(x, z - 0.8));
                    let b = xz(at.point(x, z + 0.8));
                    assert_eq!(v.walk_clear(a, b), !furnished);
                    let offset = radius + CAFE_RADIUS - 0.01;
                    let near = [xz(at.point(x + offset, z - 0.8)), xz(at.point(x + offset, z + 0.8))];
                    assert_eq!(v.walk_clear(near[0], near[1]), !furnished);
                    assert_eq!(v.cafe_floor.transfers.len(), if furnished { 2 } else { 0 });
                    for &from in &stations {
                        for &to in &stations {
                            if from == to { continue; }
                            let path = v.find_path(from, to);
                            assert!(!path.is_empty(), "{from:?} -> {to:?}");
                            let mut last = from;
                            for &point in &path {
                                let (a, b) = (xz(last), xz(point));
                                assert!(v.walk_clear(a, b));
                                if let Some(yaw) = v.bench_heading(a, b) {
                                    let (sin, cos) = yaw.sin_cos();
                                    // Independently sample the moving shoulder axis
                                    // against the original authored table centres.
                                    for i in 0..=16 {
                                        let t = i as f64 / 16.;
                                        let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                                        let span = CAFE_RADIUS - TORSO_DEPTH;
                                        let axis = [[p[0] - cos * span, p[1] + sin * span],
                                            [p[0] + cos * span, p[1] - sin * span]];
                                        for &[x, z, r, _] in &layout.tables {
                                            let center = xz(at.point(x, z));
                                            assert!(geom::dist_to_polyline(&axis, center[0], center[1]) > r + TORSO_DEPTH);
                                        }
                                    }
                                } else {
                                    for &[x, z, r, _] in &layout.tables {
                                        let center = xz(at.point(x, z));
                                        assert!(geom::dist_to_polyline(&[a, b], center[0], center[1]) > r + CAFE_RADIUS);
                                    }
                                }
                                last = point;
                            }
                        }
                    }
                    for t in &v.cafe_floor.transfers {
                        let incoming = v.find_path(v.entrance_inside, t.seat);
                        assert!(incoming.ends_with(&[t.entry, t.mark]));
                        assert!(v.find_path(t.seat, v.entrance_outside).starts_with(&[t.mark, t.entry]));
                        assert!(v.find_path(t.mark, v.entrance_outside).starts_with(&[t.entry]));
                        assert!(v.cafe_floor.clear(xz(t.entry), xz(t.entry)));
                        assert!(!v.cafe_floor.clear(xz(t.mark), xz(t.mark)));
                        assert!(!v.walk_clear(xz(v.entrance_inside), xz(t.mark)));
                        assert!(v.walk_clear(xz(t.mark), xz(t.seat)));
                    }
                }
            }
        }
    }

    #[test]
    fn a_bench_guest_steps_sideways_sits_and_retraces_the_same_access() {
        use crate::life::{CitizenLeg, VenueStage};
        use crate::vehicles::Fleet;

        let (net, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        let id = c.id;
        let home = c.home_place;
        let v = life.venues.get_mut(vid).unwrap();
        let t = v.cafe_floor.transfers[0];
        let seat = v.slots.iter_mut().find(|s| s.pos == t.seat).unwrap();
        seat.occupant = id;
        let slot_id = seat.id;
        c.pos = xz(t.entry);
        c.y = v.floor_y;
        c.yaw = t.heading + 1.;
        c.materialized = true;
        c.leg = CitizenLeg::InVenue {
            venue_id: vid, place_id: 0, stage: VenueStage::CafeSitDown,
            nav_path: v.find_path(t.entry, t.seat), nav_idx: 0, slot_id: Some(slot_id),
            dwell_s: crate::cafe_life::TURN_S + crate::cafe_life::SIT_S,
            shelves_left: 0, checkout_lane: None,
        };
        let fleet = Fleet::default();
        let mut previous = c.pos;
        let mut seated = false;
        let mut crossed_in = false;
        let mut crossed_out = false;
        for frame in 0..400 {
            let time = frame as f64 * 0.1;
            life.step(&net, &fleet, [0.; 2], 9. + time / 3600., time, 0.1, &[]);
            let c = &life.citizens[0];
            let v = life.venues.get(vid).unwrap();
            let dist = geom::hypot(c.pos[0] - previous[0], c.pos[1] - previous[1]);
            assert!(dist < 0.35);
            if dist > 1e-6 {
                assert!(v.walk_clear(previous, c.pos));
                if let Some(yaw) = v.bench_heading(previous, c.pos) {
                    assert!((c.yaw - yaw).cos() > 0.999);
                }
            }
            previous = c.pos;
            if c.pos == xz(t.mark) {
                if seated { crossed_out = true; } else { crossed_in = true; }
            }
            if !seated && matches!(c.leg, CitizenLeg::InVenue { stage: VenueStage::CafeSeated, .. }) {
                assert!(crossed_in);
                assert!(geom::hypot(c.pos[0] - t.seat[0], c.pos[1] - t.seat[2]) < 1e-6);
                seated = true;
                assert!(life.dispatch_citizen_to(&net, id, home));
            } else if seated && c.pos == xz(t.entry) {
                assert!(crossed_out);
                assert!(v.slots[slot_id as usize].is_free());
                return;
            }
        }
        panic!("guest failed to complete bench transfer");
    }

    #[test]
    fn cafe_disconnected_graph_does_not_fall_back_through_furniture() {
        let at = Placing { origin: [0.; 3], into: [0., 1.], mirrored: false };
        let mut layout = crate::cafe::tests::record().layout("room", "venue", &at);
        let from = at.point(1.2, 4.1);
        let to = at.point(1.2, 5.62);
        layout.nav_edges = vec![(0, 1)];
        layout.nav_nodes = vec![InteriorNavNode { pos: from }, InteriorNavNode { pos: to }];
        let v = Venue::from_layout(0, layout);
        assert!(v.find_path(from, to).is_empty());
        assert_eq!(v.find_path(from, at.point(0.3, 3.0)).last(), Some(&at.point(0.3, 3.0)));
    }
}
