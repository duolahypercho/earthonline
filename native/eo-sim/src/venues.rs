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
    pub checkout_lanes: Vec<CheckoutLane>,
    /// A cafe's orders and its barista, for a layout with places to work (`cafe.rs`).
    pub counter: Option<crate::cafe::Counter>,
    pub cafe: Option<std::sync::Arc<crate::cafe::CafeRecord>>,
    /// Sliding entrance door open fraction `[0, 1]`.
    pub door_open: f32,
    door_was_open: bool,
}

impl Venue {
    pub fn from_layout(id: VenueId, layout: VenueLayout) -> Self {
        let floor_y = layout.floor_y;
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
            checkout_lanes,
            door_open: 0.0,
            door_was_open: false,
        }
    }

    /// Nearest interior navmesh node to world `(x, z)`.
    pub fn nearest_nav_node(&self, pos: P2) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for (i, n) in self.nav_nodes.iter().enumerate() {
            let d2 = (n.pos[0] - pos[0]).powi(2) + (n.pos[2] - pos[1]).powi(2);
            if best.is_none_or(|(bd, bi)| d2 < bd - 1e-9 || ((d2 - bd).abs() <= 1e-9 && i < bi)) {
                best = Some((d2, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// Deterministic A* path inside the venue navmesh from `from` to `to` (both world `[x, y, z]`).
    /// Always ends at `to`.
    pub fn find_path(&self, from: [f64; 3], to: [f64; 3]) -> Vec<[f64; 3]> {
        let (Some(start), Some(goal)) = (
            self.nearest_nav_node([from[0], from[2]]),
            self.nearest_nav_node([to[0], to[2]]),
        ) else {
            return vec![to];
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
            return vec![to];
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

    pub fn register(&mut self, layout: VenueLayout) -> VenueId {
        if let Some(&existing) = self.by_building.get(&layout.building_id) {
            self.venues[existing as usize] = Venue::from_layout(existing, layout);
            return existing;
        }
        let id = self.venues.len() as VenueId;
        self.by_building.insert(layout.building_id.clone(), id);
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
        let clean = building_id.trim_start_matches("sf-building-");
        self.by_building
            .get(building_id)
            .or_else(|| self.by_building.get(clean))
            .copied()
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
