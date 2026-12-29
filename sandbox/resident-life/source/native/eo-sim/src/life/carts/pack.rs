//! Limited stock for the district market's two open shelf bays. A product
//! keeps its source address throughout the trip, including after checkout.
use super::{
    CartRoute, Carts, Citizen, CitizenId, LifeSim, P2, SlotId, SmartSlotKind, Venue, VenueId,
};
use crate::interaction::{HandAction, HandTarget, InteractionPose, standing_right_shoulder};
use crate::venues::VenueKind;
use std::collections::{BTreeMap, BTreeSet};

mod home;
pub(in crate::life) mod inventory;

type Point = [f64; 3];
const BAYS: [SlotId; 2] = [10, 11];
const OFFSETS: [f64; 4] = [0.06, 0.18, 0.30, 0.42];
const REACH: f64 = 0.75;
const PICK: f64 = 0.9;
// Allow a finite supported dwell before the hand opens. The physical
// transfer ends at DROP, after the carton has stopped on the flap.
const LAND: f64 = 3.76;
const DROP: f64 = 3.85;
const DURATION: f64 = 4.5;
const HALF: f32 = 0.05;

/// The grip at the top of a 0.10 x 0.28 x 0.10 m upright carton.
/// Coordinates are relative to the requested region, with world elevation.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct MarketPack {
    pub object: u64,
    /// The stock address is reusable across days. The sale ordinal is not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub purchase: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub home_venue: Option<VenueId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub servings: Option<u32>,
    pub venue: VenueId,
    pub slot: SlotId,
    pub point: [f32; 3],
    pub yaw: f32,
    pub held: bool,
    pub paid: bool,
    pub state: &'static str,
}

#[derive(Default)]
pub(in crate::life) struct Packs {
    enabled: bool,
    home: home::Storage,
    active: BTreeMap<CitizenId, Manifest>,
    spent: BTreeSet<u64>,
    // Imported depletion records do not acquire a verified sale history
    // merely because the room is saved again.
    legacy_stock: BTreeSet<u64>,
    abandoned: BTreeMap<(VenueId, SlotId), Manifest>,
    failed: BTreeSet<CitizenId>,
}

#[derive(Clone, Copy)]
struct Stock {
    object: u64,
    venue: VenueId,
    slot: SlotId,
    point: Point,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Reserved,
    Held,
    Cart,
    Paid,
    Bagged,
    HomeCarry,
    Placed,
    Stored,
    Abandoned,
}

struct Manifest {
    stock: Stock,
    walker: u32,
    dispenser: SlotId,
    state: State,
    path: Option<Path>,
    elapsed: f64,
    point: Point,
    yaw: f64,
    purchase: Option<u64>,
    transfer: Option<home::Transfer>,
}

fn local(point: Point, origin: P2) -> [f32; 3] {
    [
        (point[0] - origin[0]) as f32,
        point[1] as f32,
        (point[2] - origin[1]) as f32,
    ]
}

impl Stock {
    fn receipt(self, point: Point, yaw: f64, state: State, origin: P2) -> MarketPack {
        MarketPack {
            object: self.object,
            purchase: None,
            home_venue: None,
            servings: None,
            venue: self.venue,
            slot: self.slot,
            point: local(point, origin),
            yaw: yaw as f32,
            held: matches!(state, State::Held | State::HomeCarry),
            paid: matches!(
                state,
                State::Paid | State::Bagged | State::HomeCarry | State::Placed | State::Stored
            ),
            state: match state {
                State::Reserved => "reserved",
                State::Held => "held",
                State::Cart => "cart",
                State::Paid => "paid",
                State::Bagged => "bagged",
                State::HomeCarry => "home_carry",
                State::Placed => "placed",
                State::Stored => "stored",
                State::Abandoned => "abandoned",
            },
        }
    }
}

/// The district's gondola is built around the midpoint of the opposed
/// marks. Only the +X side of slots 10/11 has an open stock display.
fn stock(v: &Venue, slot: SlotId) -> Option<[Stock; 4]> {
    if v.kind != VenueKind::Supermarket
        || v.door_normal != [0., 1.]
        || v.slots.len() != 42
        || !BAYS.contains(&slot)
        || !v.floor_y.is_finite()
    {
        return None;
    }
    let mark = &v.slots[slot as usize];
    let [x, y, z] = mark.pos;
    let center = (v.slots[10].pos[0] + v.slots[13].pos[0]) * 0.5 + 1.16;
    let face = center - 0.135;
    if mark.kind != SmartSlotKind::ShelfBrowseSlot
        || mark.id != slot
        || !mark.pos.into_iter().all(f64::is_finite)
        || (y - v.floor_y).abs() > 0.001
        || !(0.40..=0.47).contains(&(face - x))
        || !(mark.heading.sin() > 0.999)
    {
        return None;
    }
    Some(std::array::from_fn(|i| Stock {
        object: 0x6b00_0000_0000_0000 | (u64::from(v.id) << 16) | (u64::from(slot) << 8) | i as u64,
        venue: v.id,
        slot,
        point: [face, v.floor_y + 1.3025, z + OFFSETS[i]],
    }))
}

impl Packs {
    fn reserved(&self, object: u64) -> bool {
        self.active
            .values()
            .any(|m| m.stock.object == object && m.state == State::Reserved)
    }

    fn available(&self, v: &Venue, slot: SlotId) -> Option<Stock> {
        stock(v, slot)?
            .into_iter()
            .find(|s| !self.spent.contains(&s.object) && !self.reserved(s.object))
    }
}

fn grip(pos: P2, yaw: f64, floor: f64) -> Point {
    // Top of a carton resting on the child-seat flap, behind its backrest.
    let (s, c) = yaw.sin_cos();
    [
        pos[0] + 0.59 * s - 0.10 * c,
        floor + 0.945,
        pos[1] + 0.59 * c + 0.10 * s,
    ]
}

fn reachable(pos: P2, yaw: f64, floor: f64, point: Point) -> bool {
    let shoulder = standing_right_shoulder(pos, yaw, floor);
    point
        .into_iter()
        .zip(shoulder)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        <= REACH * REACH
}

/// The near-edge pinch puts the right wrist above the top, to the
/// right of the normal. Test the wrist as well as the carton centre
/// before reserving this route. The live pose uses its measured hand.
fn reachable_grasp(pos: P2, yaw: f64, floor: f64, point: Point) -> bool {
    let (s, c) = yaw.sin_cos();
    let wrist = [
        point[0] + 0.061 * c - 0.065 * s,
        point[1] + 0.032,
        point[2] - 0.061 * s - 0.065 * c,
    ];
    reachable(pos, yaw, floor, point) && reachable(pos, yaw, floor, wrist)
}

fn blend(t: f64, start: f64, end: f64) -> f64 {
    let u = ((t - start) / (end - start)).clamp(0., 1.);
    u * u * (3. - 2. * u)
}

fn lerp(a: Point, b: Point, u: f64) -> Point {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u)
}

#[derive(Clone, Copy)]
struct Path {
    pos: P2,
    floor: f64,
    source: Point,
    facing: f64,
    turn: f64,
    cart: f64,
}

impl Path {
    fn new(pos: P2, floor: f64, source: Point, facing: f64, cart: f64) -> Option<Self> {
        let turn = (cart - facing).sin().atan2((cart - facing).cos());
        if !(1.45..=1.70).contains(&turn.abs())
            || !reachable_grasp(pos, facing, floor, source)
            || !reachable_grasp(pos, cart, floor, grip(pos, cart, floor))
        {
            return None;
        }
        Some(Self {
            pos,
            floor,
            source,
            facing,
            turn,
            cart,
        })
    }

    fn sample(self, t: f64) -> (Point, f64) {
        let yaw = self.facing + self.turn * blend(t, 1.60, 2.95);
        let (s, c) = yaw.sin_cos();
        let raised = self.floor + 1.32;
        let mut lift = self.source;
        lift[1] = raised;
        let clear = [self.pos[0] + 0.29, raised, lift[2]];
        let withdraw = [
            self.pos[0] + 0.29 * s - 0.18 * c,
            raised,
            self.pos[1] + 0.29 * c + 0.18 * s,
        ];
        let down = grip(self.pos, self.cart, self.floor);
        let above = [down[0], raised, down[2]];
        // Clear the adjacent cartons along the shelf normal first. Only
        // then move sideways, turn and cross the pushbar at full height.
        let point = if t < 1.05 {
            lerp(self.source, lift, blend(t, PICK, 1.05))
        } else if t < 1.32 {
            lerp(lift, clear, blend(t, 1.05, 1.32))
        } else if t < 1.60 {
            lerp(clear, withdraw, blend(t, 1.32, 1.60))
        } else if t < 2.95 {
            withdraw
        } else if t < 3.35 {
            lerp(withdraw, above, blend(t, 2.95, 3.35))
        } else {
            lerp(above, down, blend(t, 3.35, LAND))
        };
        (point, yaw)
    }
}

impl Carts {
    pub(in crate::life) fn pack_mode(&self) -> bool {
        self.packs.enabled
    }

    pub(in crate::life) fn uses_packs(&self, c: &Citizen) -> bool {
        self.packs.enabled && self.entry(c).is_some()
    }

    pub(in crate::life) fn manifest_ready(&self, c: &Citizen) -> bool {
        !self.uses_packs(c)
            || self.packs.active.get(&c.id).is_some_and(|m| {
                m.walker == c.walker_id
                    && m.state == State::Cart
                    && m.elapsed >= DURATION
                    && self
                        .entry(c)
                        .is_some_and(|t| t.venue == m.stock.venue && t.dispenser == m.dispenser)
            })
    }

    pub(in crate::life) fn pack_failed(&self, c: &Citizen) -> bool {
        self.uses_packs(c) && self.packs.failed.contains(&c.id)
    }

    pub(in crate::life) fn dispenser_available(&self, venue: VenueId, slot: SlotId) -> bool {
        !self.packs.abandoned.contains_key(&(venue, slot))
    }

    pub(in crate::life) fn food_shelf(&mut self, c: &Citizen, v: &mut Venue) -> Option<SlotId> {
        let t = self.entry(c)?;
        if t.venue != v.id || t.returning.is_some() || self.packs.active.contains_key(&c.id) {
            return None;
        }
        let dispenser = t.dispenser;
        let previous = t.route.as_ref().map(CartRoute::slot);
        let mut candidates = BAYS;
        candidates.sort_by(|&a, &b| {
            let distance = |slot: SlotId| {
                let [x, _, z] = v.slots[slot as usize].pos;
                (x - c.pos[0]).hypot(z - c.pos[1])
            };
            distance(a).total_cmp(&distance(b))
        });
        for slot in candidates {
            let Some(item) = self.packs.available(v, slot) else {
                continue;
            };
            let mark = &v.slots[slot as usize];
            if !mark.is_free() || previous == Some(slot) {
                continue;
            }
            let Some(route) = CartRoute::plan_from_parked(v, c.pos, c.yaw, t.pose.cart_yaw, slot)
            else {
                continue;
            };
            // The final approach to either display is along the aisle, in
            // the direction of the store entrance. Check the onward path
            // with that independent cart heading before reserving stock.
            let pos = [mark.pos[0], mark.pos[2]];
            let cart = v.door_normal[0].atan2(v.door_normal[1]);
            if route.slot() != slot
                || Path::new(pos, v.floor_y, item.point, mark.heading, cart).is_none()
                || !v.checkout_lanes.iter().any(|lane| {
                    CartRoute::plan_from_parked(v, pos, mark.heading, cart, lane.shopper_slot)
                        .is_some()
                })
            {
                continue;
            }
            v.slots[slot as usize].occupant = c.id;
            self.packs.failed.remove(&c.id);
            self.packs.active.insert(
                c.id,
                Manifest {
                    stock: item,
                    walker: c.walker_id,
                    dispenser,
                    state: State::Reserved,
                    path: None,
                    elapsed: 0.,
                    point: item.point,
                    yaw: 0.,
                    purchase: None,
                    transfer: None,
                },
            );
            return Some(slot);
        }
        None
    }

    /// True while this transfer owns the stationary body and the right hand.
    pub(in crate::life) fn advance_pack(
        &mut self,
        c: &mut Citizen,
        v: &Venue,
        slot: SlotId,
        dt: f64,
    ) -> bool {
        let Some(t) = self.entries.get_mut(&c.id) else {
            return false;
        };
        let Some(m) = self.packs.active.get_mut(&c.id) else {
            return false;
        };
        if m.elapsed >= DURATION || m.stock.slot != slot || m.state == State::Abandoned {
            return false;
        }
        let valid = m.walker == c.walker_id
            && t.walker == c.walker_id
            && t.venue == v.id
            && m.stock.venue == v.id
            && t.dispenser == m.dispenser
            && t.returning.is_none()
            && t.grip == 0.
            && t.pose.ready
            && t.pose.parked
            && t.route
                .as_ref()
                .is_some_and(|r| r.ready() && r.slot() == slot)
            && c.materialized
            && c.speed.abs() <= 0.05
            && (c.y - v.floor_y).abs() <= 0.01
            && v.slots.get(slot as usize).is_some_and(|s| {
                s.occupant == c.id && (c.pos[0] - s.pos[0]).hypot(c.pos[1] - s.pos[2]) < 0.01
            });
        if valid && m.path.is_none() {
            m.path = Path::new(c.pos, v.floor_y, m.stock.point, c.yaw, t.pose.cart_yaw);
        }
        let Some(path) = m
            .path
            .filter(|p| valid && p.pos == c.pos && p.cart == t.pose.cart_yaw)
        else {
            self.packs.failed.insert(c.id);
            return false;
        };
        if !dt.is_finite() || dt <= 0. {
            return true;
        }
        m.elapsed = (m.elapsed + dt.min(1. / 30.)).min(DURATION);
        for edge in [PICK, DROP, DURATION] {
            if (m.elapsed - edge).abs() < 1e-9 {
                m.elapsed = edge;
            }
        }
        let (point, yaw) = path.sample(m.elapsed);
        if !reachable_grasp(c.pos, yaw, v.floor_y, point) {
            self.packs.failed.insert(c.id);
            return false;
        }
        c.yaw = yaw;
        t.pose.yaw = yaw;
        if m.state == State::Reserved && m.elapsed >= PICK {
            self.packs.spent.insert(m.stock.object);
        }
        if m.elapsed >= PICK {
            m.state = if m.elapsed < DROP {
                State::Held
            } else {
                State::Cart
            };
            m.point = point;
            m.yaw = yaw;
        }
        m.elapsed < DURATION
    }

    pub(in crate::life) fn settle_pack(&mut self, cid: CitizenId, room: VenueId, paid: bool) {
        let Some(m) = self
            .packs
            .active
            .get_mut(&cid)
            .filter(|m| m.stock.venue == room)
        else {
            return;
        };
        match m.state {
            State::Reserved => {
                self.packs.active.remove(&cid);
            }
            State::Cart if paid && m.elapsed >= DURATION => m.state = State::Paid,
            State::Held | State::Cart => m.state = State::Abandoned,
            _ => {}
        }
    }

    pub(in crate::life) fn finish_pack(&mut self, c: &Citizen, paid: bool) {
        self.packs.failed.remove(&c.id);
        let Some(m) = self.packs.active.get_mut(&c.id) else {
            return;
        };
        if m.walker == c.walker_id && paid && m.state == State::HomeCarry {
            return;
        }
        if m.walker == c.walker_id && paid && m.state == State::Paid {
            if let Some(t) = self.entries.get(&c.id)
                && let Some(path) = m.path
            {
                m.point = grip(t.pose.pos, t.pose.cart_yaw, path.floor);
                m.yaw = t.pose.cart_yaw;
            }
            m.state = State::Bagged;
        } else {
            self.abandon_pack(c);
        }
    }

    pub(in crate::life) fn abandon_pack(&mut self, c: &Citizen) {
        self.packs.failed.remove(&c.id);
        let Some(mut m) = self.packs.active.remove(&c.id) else {
            return;
        };
        if m.state == State::Reserved {
            return;
        }
        // An interrupted lift has no verified cart contact. Keep the last
        // observed position for recovery, never substitute a new support.
        if m.elapsed >= DROP
            && matches!(m.state, State::Cart | State::Paid | State::Abandoned)
            && let Some(t) = self.entries.get(&c.id).filter(|t| t.walker == m.walker)
            && let Some(path) = m.path
        {
            m.point = grip(t.pose.pos, t.pose.cart_yaw, path.floor);
            m.yaw = t.pose.cart_yaw;
        }
        if matches!(
            m.state,
            State::Paid | State::Bagged | State::HomeCarry | State::Placed
        ) {
            self.packs.active.insert(c.id, m);
        } else {
            m.state = State::Abandoned;
            self.packs.abandoned.insert((m.stock.venue, m.dispenser), m);
        }
    }

    pub(in crate::life) fn deliver_pack(&mut self, cid: CitizenId) {
        if self
            .packs
            .active
            .get(&cid)
            .is_some_and(|m| m.state == State::Bagged)
        {
            self.packs.active.remove(&cid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::venues::bay_market_layout;

    pub(super) fn district_layout() -> crate::venues::VenueLayout {
        let mut layout = bay_market_layout(1., 2.);
        let [x, _, z] = layout.door_center;
        let [nx, nz] = layout.door_normal;
        let project = |[u, y, w]: Point| {
            [
                100142. + (u - x) * nz - (w - z) * nx,
                y,
                (u - x) * nx + (w - z) * nz,
            ]
        };
        for node in &mut layout.nav_nodes {
            node.pos = project(node.pos);
        }
        for slot in &mut layout.slots {
            slot.pos = project(slot.pos);
            slot.heading -= nx.atan2(nz);
        }
        layout.door_center = [100142., 2., 0.];
        layout.door_normal = [0., 1.];
        layout.entrance_inside = project(layout.entrance_inside);
        layout.entrance_outside = project(layout.entrance_outside);
        layout
    }

    fn district(id: VenueId) -> Venue {
        Venue::from_layout(id, district_layout())
    }

    #[test]
    fn each_display_clears_neighbours_and_pushbar_at_sixty_hz() {
        let v = district(11);
        for slot in BAYS {
            let mark = &v.slots[slot as usize];
            let pos = [mark.pos[0], mark.pos[2]];
            let items = stock(&v, slot).unwrap();
            for item in items {
                let path = Path::new(pos, v.floor_y, item.point, mark.heading, 0.).unwrap();
                let mut prev = item.point;
                for frame in 0..=270 {
                    let time = f64::from(frame) / 60.;
                    let (point, yaw) = path.sample(time);
                    assert!(reachable_grasp(pos, yaw, v.floor_y, point));
                    let distance = point
                        .into_iter()
                        .zip(prev)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    assert!(distance <= 0.025, "jump {distance} at {time}");
                    prev = point;
                    let extent = 0.05 * (yaw.sin().abs() + yaw.cos().abs());
                    for neighbor in items.into_iter().filter(|s| s.object != item.object) {
                        assert!(
                            (point[0] - neighbor.point[0]).abs() > extent + 0.051
                                || (point[2] - neighbor.point[2]).abs() > extent + 0.051,
                            "stock overlap at {time}"
                        );
                    }
                    if (point[2] - pos[1] - 0.44).abs() < extent + 0.019 {
                        assert!(point[1] - v.floor_y - 0.28 > 0.979, "bar overlap at {time}");
                    }
                }
                assert!(
                    prev.into_iter()
                        .zip(grip(pos, 0., v.floor_y))
                        .all(|(a, b)| (a - b).abs() < 1e-9)
                );
                assert!((prev[1] - 0.28 - v.floor_y - 0.665).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn carton_grip_stays_on_the_flap_before_the_hand_opens() {
        let v = district(11);
        for slot in BAYS {
            let mark = &v.slots[slot as usize];
            let pos = [mark.pos[0], mark.pos[2]];
            let path = Path::new(
                pos,
                v.floor_y,
                stock(&v, slot).unwrap()[0].point,
                mark.heading,
                0.,
            )
            .unwrap();
            let top = grip(pos, 0., v.floor_y);
            for tick in 226..=231 {
                let (point, yaw) = path.sample(f64::from(tick) / 60.);
                assert!(
                    point
                        .into_iter()
                        .zip(top)
                        .all(|(a, b)| (a - b).abs() < 1e-9)
                );
                assert!(yaw.abs() < 1e-9);
                assert!(reachable_grasp(pos, yaw, v.floor_y, point));
                assert!((point[1] - 0.28 - v.floor_y - 0.665).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn stock_is_finite_addressed_and_local_to_each_store() {
        let v = district(11);
        let other = district(12);
        let mut packs = Packs::default();
        for slot in BAYS {
            for _ in 0..4 {
                let item = packs.available(&v, slot).unwrap();
                assert_ne!(item.object, packs.available(&other, slot).unwrap().object);
                assert!(packs.spent.insert(item.object));
            }
            assert!(packs.available(&v, slot).is_none());
        }
        assert_eq!(packs.spent.len(), 8);
        assert!(stock(&v, 12).is_none());
        assert!(stock(&Venue::from_layout(11, bay_market_layout(1., 0.)), 11).is_none());
    }

    #[test]
    fn declined_or_interrupted_cart_cannot_be_reissued_as_empty() {
        let (_, life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &life.citizens[0];
        let v = district(11);
        for (elapsed, state) in [(1.2, State::Held), (DURATION, State::Cart)] {
            let mut carts = Carts::default();
            let item = stock(&v, 11).unwrap()[0];
            let mark = &v.slots[11];
            let path = Path::new(
                [mark.pos[0], mark.pos[2]],
                v.floor_y,
                item.point,
                mark.heading,
                0.,
            )
            .unwrap();
            let (point, yaw) = path.sample(elapsed);
            carts.packs.spent.insert(item.object);
            carts.packs.active.insert(
                c.id,
                Manifest {
                    stock: item,
                    walker: c.walker_id,
                    dispenser: 0,
                    state,
                    path: Some(path),
                    elapsed,
                    point,
                    yaw,
                    purchase: None,
                    transfer: None,
                },
            );
            carts.settle_pack(c.id, v.id, false);
            carts.finish_pack(c, false);
            assert!(!carts.dispenser_available(v.id, 0));
            assert!(carts.dispenser_available(v.id, 1));
            assert!(carts.dispenser_available(v.id + 1, 0));
            let abandoned = &carts.packs.abandoned[&(v.id, 0)];
            assert_eq!(abandoned.stock.object, item.object);
            assert_eq!(abandoned.point, point);
            assert!(abandoned.state == State::Abandoned);
            assert_ne!(carts.packs.available(&v, 11).unwrap().object, item.object);
        }
    }

    #[test]
    fn claim_grasp_deposit_and_payment_keep_one_object() {
        let (_, life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut c = life.citizens[0].clone();
        let mut v = district(11);
        let mut carts = Carts::default();
        let start = &mut v.slots[0];
        start.occupant = c.id;
        c.pos = [start.pos[0], start.pos[2]];
        c.y = v.floor_y;
        c.yaw = start.heading;
        c.materialized = true;
        c.speed = 0.;
        carts.enabled = true;
        carts.collect(&c, &v, 0);
        assert!(carts.manifest_ready(&c), "legacy cart");
        carts.packs.enabled = true;
        assert!(!carts.manifest_ready(&c));
        let shelf = &v.slots[20];
        let mut route = CartRoute::plan(&v, c.pos, c.yaw, 20).unwrap();
        let pose = (0..5000)
            .map(|_| route.step(1. / 60., 1.15, &[]))
            .find(|step| step.ready)
            .unwrap();
        c.pos = [shelf.pos[0], shelf.pos[2]];
        c.yaw = shelf.heading;
        let trip = carts.entries.get_mut(&c.id).unwrap();
        trip.route = Some(route);
        trip.pose = pose;
        let slot = carts.food_shelf(&c, &mut v).unwrap();
        assert_eq!(slot, 11);
        let object = carts.packs.active[&c.id].stock.object;
        assert!(carts.packs.reserved(object));
        assert_ne!(carts.packs.available(&v, slot).unwrap().object, object);
        carts.settle_pack(c.id, v.id, false);
        assert_eq!(carts.packs.available(&v, slot).unwrap().object, object);
        v.release_slot(slot, c.id);
        assert_eq!(carts.food_shelf(&c, &mut v), Some(slot));
        let trip = carts.entries.get_mut(&c.id).unwrap();
        let mut route =
            CartRoute::plan_from_parked(&v, c.pos, c.yaw, trip.pose.cart_yaw, slot).unwrap();
        for _ in 0..5000 {
            trip.pose = route.step(1. / 60., 1.15, &[]);
            if trip.pose.ready {
                break;
            }
        }
        assert!(trip.pose.ready);
        c.pos = trip.pose.pos;
        c.yaw = trip.pose.yaw;
        trip.route = Some(route);
        for frame in 1..=270 {
            assert_eq!(carts.advance_pack(&mut c, &v, slot, 1. / 60.), frame < 270);
            assert_eq!(carts.packs.spent.contains(&object), frame >= 54);
            assert_eq!(carts.manifest_ready(&c), frame == 270);
        }
        carts.settle_pack(c.id, v.id, true);
        assert!(carts.packs.active[&c.id].state == State::Paid);
        carts.finish_pack(&c, true);
        assert!(carts.packs.active[&c.id].state == State::Bagged);
        assert_eq!(carts.packs.active[&c.id].stock.object, object);
        carts.deliver_pack(c.id);
        assert!(carts.packs.active.is_empty());
        assert!(carts.packs.spent.contains(&object));
    }
}

impl LifeSim {
    pub fn enable_market_packs(&mut self) {
        self.enable_market_carts();
        self.carts.packs.enabled = true;
    }

    pub fn market_stock(&self, venue: VenueId, origin: P2) -> Vec<MarketPack> {
        let packs = &self.carts.packs;
        let Some(v) = self.venues.get(venue).filter(|_| packs.enabled) else {
            return Vec::new();
        };
        BAYS.into_iter()
            .filter_map(|slot| stock(v, slot))
            .flatten()
            .filter(|s| !packs.spent.contains(&s.object))
            .map(|s| {
                let mut item = s.receipt(
                    s.point,
                    v.slots[s.slot as usize].heading,
                    State::Reserved,
                    origin,
                );
                if !packs.reserved(s.object) {
                    item.state = "shelf";
                }
                item
            })
            .collect()
    }

    pub fn market_abandoned(&self, venue: VenueId, origin: P2) -> Vec<MarketPack> {
        self.carts
            .packs
            .abandoned
            .values()
            .filter(|m| m.stock.venue == venue)
            .map(|m| m.stock.receipt(m.point, m.yaw, m.state, origin))
            .collect()
    }

    pub fn market_pack(&self, c: &Citizen, origin: P2) -> Option<MarketPack> {
        let m = self.carts.packs.active.get(&c.id)?;
        if m.walker != c.walker_id || m.state == State::Reserved {
            return None;
        }
        let (point, yaw) = if m.state == State::HomeCarry {
            (home::held_point(c, m)?, c.yaw)
        } else if matches!(m.state, State::Cart | State::Paid)
            || (m.state == State::Abandoned && m.elapsed >= DROP)
        {
            let t = self.carts.entry(c)?;
            (
                grip(t.pose.pos, t.pose.cart_yaw, m.path?.floor),
                t.pose.cart_yaw,
            )
        } else {
            (m.point, m.yaw)
        };
        let mut item = m.stock.receipt(point, yaw, m.state, origin);
        item.purchase = m.purchase;
        item.home_venue = m.transfer.and_then(home::Transfer::home);
        Some(item)
    }

    pub(crate) fn market_pack_pose(
        &self,
        c: &Citizen,
        origin: P2,
        pose: &mut Option<InteractionPose>,
    ) {
        let Some(m) = self.carts.packs.active.get(&c.id) else {
            return;
        };
        let Some(path) = m.path else { return };
        if m.walker != c.walker_id
            || m.state == State::Abandoned
            || m.elapsed >= DURATION
            || self.carts.pack_failed(c)
            || !matches!(c.leg, super::super::CitizenLeg::InVenue {
                venue_id, stage: super::super::VenueStage::BrowseShelf, slot_id: Some(slot), ..
            } if venue_id == m.stock.venue && slot == m.stock.slot)
        {
            return;
        }
        let target = pose.get_or_insert_with(InteractionPose::default);
        let (point, yaw) = path.sample(m.elapsed);
        let action = if m.elapsed < 0.7 {
            HandAction::Reach
        } else if m.elapsed < PICK {
            HandAction::Grip
        } else if m.elapsed < DROP {
            HandAction::Carry
        } else {
            HandAction::Release
        };
        target.hand = Some(HandTarget {
            point: local(point, origin),
            normal: [-yaw.sin() as f32, 0., -yaw.cos() as f32],
            up: [0., 1., 0.],
            left: false,
            radius_m: HALF,
            action,
            object_id: m.stock.object,
            weight: (blend(m.elapsed, 0., 0.7) * (1. - blend(m.elapsed, 4.0, DURATION))) as f32,
        });
        target.hand_mass_kg[1] = if m.state == State::Held { 0.46 } else { 0. };
        target.look_at = Some(local(point, origin));
    }
}
