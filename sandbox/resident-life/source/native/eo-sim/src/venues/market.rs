//! Opt-in Bay Market cart routing. Keep a parked cart facing down the aisle
//! while its shopper turns to a shelf or a till. The ordinary venue graph is
//! a pedestrian graph and does not account for the cart's swept nose.

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use super::{SlotId, SmartSlotKind, Venue, VenueKind};
use crate::geom::P2;

const BODY: f64 = 0.34;
const HALF: f64 = 0.285;
const BACK: f64 = 0.421;
const NOSE: f64 = 1.38;
const TURN: f64 = 1.4;
const BRAKE: f64 = 1.7;
const CROSS: f64 = 9.42;
const REAR: f64 = 20.31;
const FRONT: f64 = 4.08;
// Match the pickup tolerance in life/carts.rs. A cart that has never
// left this berth can be released without an artificial trip around it.
const DOCK_TOLERANCE: f64 = 0.12;

/// The loaded market's pedestrian envelope, in the same skewed local
/// frame as its fixture manifest. The ground slab is excluded by the loader.
#[derive(Clone, Debug)]
pub struct MarketFloor {
    origin: P2,
    across: P2,
    back: P2,
    det: f64,
    solids: Vec<[P2; 2]>,
    terminals: Vec<CheckoutSurface>,
}

/// World-space contact geometry measured from a placed register. The scanner
/// is for the product. Its presence never establishes a hand contact or sale.
#[derive(Clone, Copy, Debug)]
pub struct CheckoutSurface {
    pub point: [f64; 3],
    pub normal: [f64; 3],
    pub scanner: [f64; 3],
}

impl MarketFloor {
    pub fn new(
        origin: P2,
        across: P2,
        back: P2,
        obstacles: &[[[f64; 3]; 2]],
        radius: f64,
    ) -> Option<Self> {
        let det = across[0] * back[1] - across[1] * back[0];
        if !origin.into_iter().all(f64::is_finite)
            || !(0.95..=1.05).contains(&len(across))
            || !(0.95..=1.05).contains(&len(back))
            || det <= 0.90 || !det.is_finite()
            || !radius.is_finite() || radius <= 0.
            || obstacles.is_empty()
        {
            return None;
        }
        // The inverse basis rows give the maximum extent of a world
        // disc along each local axis. A yaw-only frame misses this margin.
        let padding = mul([len(back), len(across)], radius / det);
        let mut solids = Vec::with_capacity(obstacles.len());
        for &[lo, hi] in obstacles {
            if !(0..3).all(|i| lo[i].is_finite() && hi[i].is_finite() && lo[i] < hi[i]) {
                return None;
            }
            let bounds = [sub(xz(lo), padding), add(xz(hi), padding)];
            if !bounds.iter().flatten().all(|v| v.is_finite()) {
                return None;
            }
            solids.push(bounds);
        }
        Some(Self { origin, across, back, det, solids, terminals: Vec::new() })
    }

    /// Lane order is checked again against the registered shopper marks.
    pub fn with_terminals(mut self, terminals: Vec<CheckoutSurface>) -> Option<Self> {
        if terminals.is_empty() || !self.terminals.is_empty() { return None; }
        for (i, t) in terminals.iter().enumerate() {
            if !t.point.into_iter().chain(t.normal).chain(t.scanner).all(f64::is_finite)
                || (t.normal.into_iter().map(|v| v*v).sum::<f64>() - 1.).abs() > 1e-4
                || t.normal[1] <= 0. || t.normal[1] > 0.95
                || !(0.03..=0.8).contains(&(t.point[1] - t.scanner[1]))
                || !(0.05..=0.9).contains(&len(sub(xz(t.point), xz(t.scanner))))
                || terminals[..i].iter().any(|old| len(sub(xz(old.point), xz(t.point))) <= 0.2)
            {
                return None;
            }
        }
        self.terminals = terminals;
        Some(self)
    }

    pub fn terminal(&self, lane: u16) -> Option<&CheckoutSurface> {
        self.terminals.get(lane as usize)
    }

    pub(super) fn fits_registers(&self, layout: &super::VenueLayout) -> bool {
        let mut seen = vec![false; self.terminals.len()];
        for s in layout.slots.iter().filter(|s| s.kind == SmartSlotKind::CheckoutRegisterShopper) {
            let Some(t) = self.terminal(s.group) else { return false };
            let shoulder = crate::interaction::standing_right_shoulder(xz(s.pos), s.heading, layout.floor_y);
            let delta = [0,1,2].map(|i| shoulder[i] - t.point[i]);
            if !delta.into_iter().all(f64::is_finite)
                || delta.into_iter().map(|v|v*v).sum::<f64>() > 0.83_f64.powi(2)
                || delta.into_iter().zip(t.normal).map(|(v,n)| v*n).sum::<f64>() <= 0.
                || seen[s.group as usize]
            {
                return false;
            }
            seen[s.group as usize] = true;
        }
        seen.into_iter().all(|v| v)
    }

    fn local(&self, point: P2) -> P2 {
        let [x, z] = sub(point, self.origin);
        [
            (x * self.back[1] - z * self.back[0]) / self.det,
            (self.across[0] * z - self.across[1] * x) / self.det,
        ]
    }

    /// Test the entire swept segment, including a stationary body. A
    /// tangent to an expanded box counts as contact, including at corners.
    pub fn clear(&self, from: P2, to: P2) -> bool {
        let a = self.local(from);
        let b = self.local(to);
        if ![a, b].into_iter().all(|[x, z]| {
            (0. ..=24.).contains(&x) && (-1.5 - 0.0001..=24.).contains(&z)
        }) {
            return false;
        }
        let low = [a[0].min(b[0]), a[1].min(b[1])];
        let high = [a[0].max(b[0]), a[1].max(b[1])];
        let delta = sub(b, a);
        for &[lo, hi] in &self.solids {
            if high[0] < lo[0] || low[0] > hi[0] || high[1] < lo[1] || low[1] > hi[1] {
                continue;
            }
            let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
            for i in 0..2 {
                // The broad phase already checked stationary axes.
                if delta[i] == 0. { continue; }
                let t0 = (lo[i] - a[i]) / delta[i];
                let t1 = (hi[i] - a[i]) / delta[i];
                enter = enter.max(t0.min(t1));
                leave = leave.min(t0.max(t1));
            }
            if enter <= leave { return false; }
        }
        true
    }
}

fn cooler_lane(x: f64) -> f64 {
    if x < 6. {
        4.7
    } else if x < 10. {
        8.3
    } else if x < 16. {
        15.5
    } else {
        19.7
    }
}

/// Shelf ranges come from the fixed slot ordering in bay_market_layout.
/// A replacement stays within the same product section, never a new errand.
fn section(slot: SlotId) -> Option<std::ops::RangeInclusive<SlotId>> {
    match slot {
        2..=5 => Some(2..=5),
        6..=17 => Some(6..=17),
        18..=19 => Some(18..=19),
        20..=23 => Some(20..=23),
        _ => None,
    }
}

/// Keep the requested shelf when both the approach and an onward path
/// are possible. A candidate does not acquire the slot or reserve a till.
pub fn reachable_shelf(
    v: &Venue,
    start: P2,
    yaw: f64,
    cart_yaw: f64,
    requested: SlotId,
    previous: Option<SlotId>,
) -> Option<SlotId> {
    let slots = section(requested)?;
    let goal = xz(v.slots.get(requested as usize)?.pos);
    let mut candidates: Vec<_> = slots
        .filter_map(|id| {
            let s = v.slots.get(id as usize)?;
            (Some(id) != previous && s.kind == SmartSlotKind::ShelfBrowseSlot && s.is_free())
                .then_some((len(sub(xz(s.pos), goal)), id))
        })
        .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (_, id) in candidates {
        let Some(route) = CartRoute::plan_from_parked(v, start, yaw, cart_yaw, id) else {
            continue;
        };
        let s = &v.slots[id as usize];
        let heading = route
            .segments
            .last()
            .map_or(cart_yaw, |segment| segment.yaw);
        if v.checkout_lanes.iter().any(|lane| {
            CartRoute::plan_from_parked(v, xz(s.pos), s.heading, heading, lane.shopper_slot)
                .is_some()
        }) {
            return Some(id);
        }
    }
    None
}

fn add(a: P2, b: P2) -> P2 {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(v: P2, k: f64) -> P2 {
    [v[0] * k, v[1] * k]
}
fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn len(v: P2) -> f64 {
    v[0].hypot(v[1])
}
fn xz(p: [f64; 3]) -> P2 {
    [p[0], p[2]]
}
fn forward(yaw: f64) -> P2 {
    [yaw.sin(), yaw.cos()]
}
fn angle(d: P2) -> f64 {
    d[0].atan2(d[1])
}
fn turn(from: f64, to: f64) -> f64 {
    (to - from + PI).rem_euclid(TAU) - PI
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    center: P2,
    half: P2,
}

impl Rect {
    fn bounds(lo: P2, hi: P2) -> Self {
        Self {
            center: mul(add(lo, hi), 0.5),
            half: mul(sub(hi, lo), 0.5),
        }
    }

    fn radius(self, axis: P2) -> f64 {
        self.half[0] * axis[0].abs() + self.half[1] * axis[1].abs()
    }

    // Swept rectangle versus a fixed box. Its only separating axes are
    // the two box axes, two cart axes and the normal to its displacement.
    fn clear(self, a: P2, b: P2, heading: P2, padding: f64) -> bool {
        let side = [heading[1], -heading[0]];
        let travel = sub(b, a);
        let mid = sub(mul(add(a, b), 0.5), self.center);
        let center = add(mid, mul(heading, (NOSE + BACK) * 0.5));
        let axes = [[1., 0.], [0., 1.], heading, side, [-travel[1], travel[0]]];
        let cart_clear = axes.into_iter().any(|axis| {
            let extent = self.radius(axis)
                + 0.5 * dot(travel, axis).abs()
                + ((NOSE - BACK) * 0.5 + padding) * dot(heading, axis).abs()
                + (HALF + padding) * dot(side, axis).abs();
            dot(center, axis).abs() > extent
        });
        // The body sweeps a disc. A square bound is conservative at
        // diagonal corners and retains the 1 cm gap at the register.
        cart_clear
            && [[1., 0.], [0., 1.], [-travel[1], travel[0]]]
                .into_iter()
                .any(|axis| {
                    dot(mid, axis).abs()
                        > self.radius(axis)
                            + 0.5 * dot(travel, axis).abs()
                            + BODY * (axis[0].abs() + axis[1].abs())
                })
    }
}

fn fixtures() -> &'static [Rect] {
    static BOXES: OnceLock<Vec<Rect>> = OnceLock::new();
    BOXES.get_or_init(|| {
        // Read only the first array. The remainder includes almost a
        // megabyte of lighting and art metadata unrelated to routing.
        let manifest = include_str!(
            "../../../../public/assets/buildings/supermarket/bay-market.provenance.json"
        );
        let (_, field) = manifest.split_once("\"boxes\"").expect("Bay Market boxes");
        let (_, values) = field.split_once(':').expect("Bay Market boxes field");
        let boxes = serde_json::Deserializer::from_str(values)
            .into_iter::<Vec<[[f64; 3]; 2]>>()
            .next()
            .expect("Bay Market box array")
            .expect("valid Bay Market fixtures");
        boxes
            .into_iter()
            .filter(|bounds| bounds[1][1] > 0.)
            .map(|[lo, hi]| Rect::bounds(xz(lo), xz(hi)))
            .collect()
    })
}

/// Recover the original surveyed axes after a venue is rotated or translated.
/// The market is slightly skewed, so the inverse is not just a yaw rotation.
struct Market {
    origin: P2,
    x: P2,
    z: P2,
    det: f64,
    extra: Vec<Rect>,
}

impl Market {
    fn new(v: &Venue) -> Option<Self> {
        if v.kind != VenueKind::Supermarket
            || v.slots.len() != 42
            || v.slots[0].kind != SmartSlotKind::CartDispenser
            || v.slots[25].kind != SmartSlotKind::CheckoutRegisterShopper
        {
            return None;
        }
        let x = mul(sub(xz(v.slots[1].pos), xz(v.slots[0].pos)), 1. / 1.7);
        let z = mul(sub(xz(v.entrance_inside), xz(v.entrance_outside)), 1. / 3.);
        let det = x[0] * z[1] - x[1] * z[0];
        if !det.is_finite()
            || det.abs() < 0.5
            || !(0.95..=1.05).contains(&len(x))
            || !(0.95..=1.05).contains(&len(z))
        {
            return None;
        }
        let mut market = Self {
            origin: sub(xz(v.door_center), mul(x, 12.)),
            x,
            z,
            det,
            extra: Vec::new(),
        };
        if len(sub(market.local(xz(v.slots[25].pos)), [3.55, 4.1])) > 0.001
            || len(sub(market.local(xz(v.slots[20].pos)), [4.5, 21.5])) > 0.001
        {
            return None;
        }
        // The axis-aligned district review store has a deeper cooler and
        // additional freestanding shelves. Guard both sets of fixtures.
        if v.door_normal == [0., 1.] {
            let at = |i: usize| xz(v.slots[i].pos);
            let mid = |i, j| mul(add(at(i), at(j)), 0.5);
            let mut bay = |p: P2, dx: f64, dz: f64, w: f64, d: f64| {
                let center = market.local(add(p, [dx, dz]));
                let half = [
                    (market.z[1].abs() * w + market.z[0].abs() * d) / (2. * det.abs()),
                    (market.x[1].abs() * w + market.x[0].abs() * d) / (2. * det.abs()),
                ];
                market.extra.push(Rect { center, half });
            };
            bay(mid(0, 1), 0., 1.35, 3.2, 1.42);
            for i in 2..=5 {
                bay(
                    at(i),
                    if i % 2 == 0 { -0.68 } else { 0.68 },
                    -0.96,
                    0.58,
                    0.78,
                );
            }
            for (i, dx) in [(6, 0.64), (10, 1.16), (14, 0.64)] {
                bay(mid(i, i + 3), dx, 0., 0.38, 6.30);
            }
            bay(mid(6, 9), -1.22, 0., 0.38, 6.30);
            bay(mid(18, 19), -1.56, 0., 1.96, 6.60);
            // Keep the skew correction local to each cabinet run. A single
            // 21 m box would falsely occupy the first cooler's standing mark.
            for i in -3..=3 {
                bay(
                    [v.door_center[0], mid(20, 23)[1]],
                    3. * i as f64,
                    -1.25,
                    3.,
                    1.70,
                );
            }
            for i in [25, 31, 37] {
                bay(at(i), 0.97, 0., 1.12, 2.30);
            }
        }
        Some(market)
    }

    fn local(&self, p: P2) -> P2 {
        let d = sub(p, self.origin);
        [
            (d[0] * self.z[1] - d[1] * self.z[0]) / self.det,
            (d[1] * self.x[0] - d[0] * self.x[1]) / self.det,
        ]
    }

    fn world(&self, p: P2) -> P2 {
        add(self.origin, add(mul(self.x, p[0]), mul(self.z, p[1])))
    }

    fn clear(&self, a: P2, b: P2, yaw: f64, padding: f64) -> bool {
        let a = self.local(a);
        let b = self.local(b);
        let direction = sub(
            self.local(add(self.origin, forward(yaw))),
            self.local(self.origin),
        );
        let direction = mul(direction, 1. / len(direction));
        let blocked = fixtures()
            .iter()
            .chain(&self.extra)
            .find(|r| !r.clear(a, b, direction, padding + 0.015));
        #[cfg(test)]
        if let Some(r) = blocked {
            eprintln!("cart blocked from {a:?} to {b:?} yaw {yaw:.4}, local {direction:?}, box {r:?}");
        }
        blocked.is_none()
    }

    fn pivot(&self, at: P2, yaw: f64, arc: f64) -> bool {
        // For a 0.04 rad interval the nose sweeps at most 29 mm
        // from its midpoint. Include this distance in the hull.
        let n = (arc.abs() / 0.04).ceil().max(1.) as usize;
        (0..n).all(|i| self.clear(at, at, yaw + arc * (i as f64 + 0.5) / n as f64, 0.029))
    }
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    goal: P2,
    yaw: f64,
    arc: f64,
    reverse: bool,
}

/// At a fixture the cart stays fixed while the shopper turns to face it.
/// Keep this state across dwell ticks and queue promotions.
#[derive(Clone, Copy, Debug)]
pub struct CartStep {
    pub pos: P2,
    pub yaw: f64,
    pub cart_yaw: f64,
    pub speed: f64,
    pub parked: bool,
    pub ready: bool,
    pub reversing: bool,
}

#[derive(Clone, Debug)]
pub struct CartRoute {
    slot: SlotId,
    segments: Vec<Segment>,
    index: usize,
    facing: f64,
    pose: CartStep,
}

impl CartRoute {
    pub fn plan(v: &Venue, start: P2, yaw: f64, slot: SlotId) -> Option<Self> {
        Self::plan_from_parked(v, start, yaw, yaw, slot)
    }

    pub fn plan_from_parked(
        v: &Venue,
        start: P2,
        yaw: f64,
        cart_yaw: f64,
        slot: SlotId,
    ) -> Option<Self> {
        let target = v.slots.get(slot as usize)?;
        if !matches!(
            target.kind,
            SmartSlotKind::ShelfBrowseSlot
                | SmartSlotKind::CheckoutQueueSlot
                | SmartSlotKind::CheckoutRegisterShopper
                | SmartSlotKind::CartDispenser
        ) || !yaw.is_finite()
            || !cart_yaw.is_finite()
            || !start.into_iter().all(f64::is_finite)
        {
            return None;
        }
        let market = Market::new(v)?;
        let goal = xz(target.pos);
        let from = market.local(start);
        let to = market.local(goal);
        let pose = CartStep {
            pos: start,
            yaw,
            cart_yaw,
            speed: 0.,
            parked: true,
            ready: false,
            reversing: false,
        };
        let mut route = Self {
            slot,
            segments: Vec::new(),
            index: 0,
            facing: target.heading,
            pose,
        };
        if !market.clear(start, start, cart_yaw, 0.) {
            return None;
        }
        if target.kind == SmartSlotKind::CartDispenser {
            if len(sub(goal, start)) <= DOCK_TOLERANCE
                && turn(cart_yaw, target.heading).abs() <= 0.001
            {
                return Some(route);
            }
            return route.corral_path(&market, from, to, goal).then_some(route);
        }
        if len(sub(goal, start)) < 0.001 {
            return Some(route);
        }
        // Keep the current lane for a FIFO advance. A register can only
        // be approached down its own lane, never through a cabinet.
        if (from[0] - to[0]).abs() < 0.02
            && from[1] > to[1]
            && from[1] < 9.
            && route.append(&market, &[goal], false)
        {
            return Some(route);
        }
        let mut points = Vec::with_capacity(9);
        // The open end of the produce aisle is wide enough for a turn.
        // Its middle cross-passage is only 1 m wide. Reject any attempt
        // to pivot through a produce table to reach a middle mark.
        let produce = target.kind == SmartSlotKind::ShelfBrowseSlot && to[1] < 9.;
        let till = matches!(
            target.kind,
            SmartSlotKind::CheckoutQueueSlot | SmartSlotKind::CheckoutRegisterShopper
        );
        if produce && to[1] > 5.5 {
            return None;
        }
        let mut x = from[0];
        if from[1] > 20.9 {
            x = cooler_lane(x);
            points.push([x, REAR]);
        } else if x > 14. && from[1] > 11. {
            // Deli departure: center the cart before entering the gap
            // between the two sets of produce islands.
            points.push([18.8, 11.5]);
            points.push([18.8, FRONT]);
            x = 18.8;
        } else if x > 14. && from[1] < 9. {
            points.push([x, FRONT]);
        } else if produce {
            points.push([x, CROSS]);
        }
        if produce {
            if x < 14. {
                points.extend([[12., CROSS], [12., FRONT]]);
            }
            points.push([to[0], FRONT]);
        } else if till && from[1] > 20.9 {
            // A queue is entered from the front cross-aisle. Its nominal
            // x coordinate is too close to the gondola for a rear entry.
            if x > 14. {
                x = 12.;
                points.push([x, REAR]);
            }
            points.extend([[x, CROSS], [to[0], CROSS]]);
        } else if to[1] > 20.9 || to[0] > 14. && to[1] > 11. || from[1] > 20.9 {
            // Use the rear cross-aisle for cooler and deli approaches.
            // The handle follows a short reverse into a cooler berth.
            let lane = if to[1] > 20.9 {
                cooler_lane(to[0])
            } else if to[0] > 8.5 && to[0] < 9.5 {
                8.3
            } else {
                to[0]
            };
            if from[1] <= 20.9 {
                if x > 14. {
                    x = 12.;
                    points.push([x, FRONT]);
                }
                if lane < 10. && from[1] < 10. {
                    points.extend([[x, CROSS], [lane, CROSS]]);
                    x = lane;
                }
                points.push([x, REAR]);
            }
            points.push([lane, REAR]);
        } else {
            if x > 14. {
                x = 12.;
                points.push([x, FRONT]);
            }
            points.extend([[x, CROSS], [to[0], CROSS]]);
        }
        let mut world: Vec<_> = points.iter().map(|&p| market.world(p)).collect();
        world.push(goal);
        route
            .append(&market, &world, to[1] > 20.9 || produce)
            .then_some(route)
    }

    fn corral_path(&mut self, market: &Market, from: P2, to: P2, goal: P2) -> bool {
        let [x, z] = from;
        let mut path = Vec::with_capacity(6);
        if z > 20.9 {
            // Leave the cooler on the same line used to back into it.
            path.extend([[cooler_lane(x), REAR], [12., REAR], [12., FRONT]]);
        } else if x > 14. && z > 11. {
            // The only wide approach from the deli crosses the gap
            // between produce islands after centering the cart.
            path.extend([[18.8, 11.5], [18.8, FRONT]]);
        } else if x > 14. && z < 9. {
            path.push([x, FRONT]);
        } else if z > 11. {
            // A full cart cannot U-turn beside a gondola. Use the open
            // end in the direction the parked cart is already facing.
            let aisle = if dot(forward(self.pose.cart_yaw), market.z) > 0. {
                REAR
            } else {
                CROSS
            };
            path.extend([[x, aisle], [12., aisle], [12., FRONT]]);
        } else if z < 9. && x < 10. {
            // Registers and every FIFO position share a lane towards
            // the entrance. This also preserves the paid return route.
            path.extend([[x, 1.78], [12., 1.78], [12., FRONT]]);
        } else {
            // An interrupted approach already in the central passage
            // can go directly to the corral's open end.
            if z >= 9. {
                path.push([12., CROSS]);
            }
            path.push([12., FRONT]);
        }
        path.push([to[0], FRONT]);
        let mut world: Vec<_> = path.into_iter().map(|p| market.world(p)).collect();
        world.push(goal);
        self.append(market, &world, true)
    }

    fn append(&mut self, market: &Market, points: &[P2], back_in: bool) -> bool {
        let mut at = self.pose.pos;
        let mut yaw = self.pose.cart_yaw;
        for (i, &goal) in points.iter().enumerate() {
            let delta = sub(goal, at);
            if len(delta) < 0.001 {
                continue;
            }
            let reverse = back_in && i + 1 == points.len();
            let next = angle(if reverse { mul(delta, -1.) } else { delta });
            let mut arc = turn(yaw, next);
            if !market.clear(at, goal, next, 0.) {
                return false;
            }
            if arc.abs() > 0.001 && !market.pivot(at, yaw, arc) {
                let other = arc - arc.signum() * TAU;
                if (arc.abs() - PI).abs() > 0.05 || !market.pivot(at, yaw, other) {
                    return false;
                }
                arc = other;
            }
            self.segments.push(Segment {
                goal,
                yaw: next,
                arc,
                reverse,
            });
            at = goal;
            yaw = next;
        }
        true
    }

    pub fn slot(&self) -> SlotId {
        self.slot
    }
    pub fn ready(&self) -> bool {
        self.pose.ready
    }
    pub fn cart_yaw(&self) -> f64 {
        self.pose.cart_yaw
    }

    /// Begin the push grip after turning back to the parked handle.
    /// Release on the last arrival tick, before facing the fixture.
    pub fn needs_grip(&self) -> bool {
        self.index < self.segments.len() && turn(self.pose.yaw, self.pose.cart_yaw).abs() <= 0.001
    }

    pub fn return_to_corral(
        v: &Venue,
        start: P2,
        yaw: f64,
        cart_yaw: f64,
        dispenser: SlotId,
    ) -> Option<Self> {
        if v.slots.get(dispenser as usize)?.kind != SmartSlotKind::CartDispenser {
            return None;
        }
        Self::plan_from_parked(v, start, yaw, cart_yaw, dispenser)
    }

    /// Pass other pedestrians and props as (position, radius), excluding
    /// the owner. A blocker pauses this route without changing the claim.
    pub fn step(&mut self, dt: f64, speed: f64, neighbors: &[(P2, f64)]) -> CartStep {
        if self.pose.ready || !dt.is_finite() || dt <= 0. || !speed.is_finite() {
            return self.pose;
        }
        let dt = dt.min(1. / 30.);
        let mut next = self.pose;
        next.speed = 0.;
        next.reversing = false;
        let mut advance = false;
        let mut rotation = 0.;
        let limit = TURN * dt;
        if let Some(segment) = self.segments.get(self.index) {
            if turn(next.yaw, next.cart_yaw).abs() > 1e-9 {
                next.yaw += turn(next.yaw, next.cart_yaw).clamp(-limit, limit);
            } else if segment.arc.abs() > 0.001 {
                next.parked = false;
                rotation = segment.arc.clamp(-limit, limit);
                next.cart_yaw += rotation;
                next.yaw = next.cart_yaw;
            } else {
                next.parked = false;
                next.yaw = segment.yaw;
                next.cart_yaw = segment.yaw;
                next.reversing = segment.reverse;
                let travel = sub(segment.goal, next.pos);
                let distance = len(travel);
                let cap = if segment.reverse { 0.44 } else { 1.15 };
                let rate = speed
                    .clamp(0., cap)
                    .min(self.pose.speed + BRAKE * dt)
                    .min((2. * BRAKE * distance).sqrt());
                let step = (rate * dt).min(distance);
                advance = step >= distance;
                next.pos = if advance {
                    segment.goal
                } else {
                    add(next.pos, mul(travel, step / distance))
                };
                next.speed = step / dt;
            }
        } else {
            next.parked = true;
            let arc = turn(next.yaw, self.facing);
            next.yaw += arc.clamp(-limit, limit);
            next.ready = arc.abs() <= limit;
        }
        let f = forward(next.cart_yaw);
        let side = [f[1], -f[0]];
        let blocked = neighbors.iter().any(|&(p, radius)| {
            let d = sub(p, next.pos);
            let front = dot(d, f);
            let lateral = dot(d, side).abs();
            let gap = (lateral - HALF)
                .max(0.)
                .hypot((BACK - front).max(front - NOSE).max(0.));
            len(d) < BODY + radius || gap < radius + 0.04
        });
        if blocked {
            self.pose.speed = 0.;
            return self.pose;
        }
        if advance {
            self.index += 1;
        } else if rotation != 0. {
            self.segments[self.index].arc -= rotation;
        }
        self.pose = next;
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::venues::bay_market_layout;

    const CABINET: [[f64; 3]; 2] = [[10., 0., 10.], [12., 1.4, 12.]];

    #[test]
    fn market_floor_checks_stationary_feet_parallel_edges_and_swept_corners() {
        let floor = MarketFloor::new([0.; 2], [1., 0.], [0., 1.], &[CABINET], 0.34).unwrap();
        let edge = 10. - 0.34;
        assert!(!floor.clear([edge, 11.], [edge, 11.]));
        assert!(!floor.clear([8., edge], [14., edge]));
        assert!(floor.clear([8., edge - 0.001], [14., edge - 0.001]));
        assert!(!floor.clear([8., 8.], [14., 14.]));
        assert!(!floor.clear([edge - 1., edge + 1.], [edge + 1., edge - 1.]));
        assert!(floor.clear([8., 10.5], [10.5, 8.]));
        assert!(floor.clear([10.5, 8.], [8., 10.5]));
        assert!(floor.clear([12., -1.5], [12., 1.5]));
        assert!(!floor.clear([12., -1.501], [12., 1.5]));
        assert!(!floor.clear([24.001, 0.], [12., 1.5]));
        assert!(!floor.clear([12., 0.], [f64::NAN, 1.5]));
    }

    #[test]
    fn market_floor_uses_the_inverse_of_the_loaded_skewed_frame() {
        let origin = [1800., -2100.];
        let across = [0.98, 0.05];
        let back = [0.20, 0.98];
        let floor = MarketFloor::new(origin, across, back, &[CABINET], 0.34).unwrap();
        let point = |x, z| add(origin, add(mul(across, x), mul(back, z)));
        assert!(!floor.clear(point(9.65, 9.), point(9.65, 13.)));
        assert!(floor.clear(point(9.63, 9.), point(9.63, 13.)));
        assert!(!floor.clear(point(8., 11.), point(13., 11.)));
        assert!(floor.clear(point(12., -1.5), point(12., 1.5)));
    }

    #[test]
    fn market_floor_rejects_missing_or_malformed_geometry() {
        let build = |origin, across, back, boxes: &[[[f64; 3]; 2]], r| {
            MarketFloor::new(origin, across, back, boxes, r)
        };
        let (o, x, z) = ([0.; 2], [1., 0.], [0., 1.]);
        assert!(build(o, x, z, &[], 0.34).is_none());
        assert!(build([0., f64::INFINITY], x, z, &[CABINET], 0.34).is_none());
        assert!(build(o, x, x, &[CABINET], 0.34).is_none());
        assert!(build(o, z, x, &[CABINET], 0.34).is_none());
        assert!(build(o, x, z, &[CABINET], 0.).is_none());
        assert!(build(o, x, z, &[CABINET], f64::NAN).is_none());
        let mut solid = CABINET;
        solid[1][1] = solid[0][1];
        assert!(build(o, x, z, &[solid], 0.34).is_none());
        solid[1][1] = f64::NAN;
        assert!(build(o, x, z, &[solid], 0.34).is_none());
    }

    // Same rigid rotation as the district placement, retaining both
    // surveyed basis vectors and the real slot/queue numbering.
    fn district_market() -> Venue {
        let mut layout = bay_market_layout(1., 0.);
        let [x, _, z] = layout.door_center;
        let [nx, nz] = layout.door_normal;
        let project = |[u, y, w]: [f64; 3]| {
            [
                100000. + (u - x) * nz - (w - z) * nx,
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
        layout.door_center = [100000., 0., 0.];
        layout.door_normal = [0., 1.];
        layout.entrance_inside = project(layout.entrance_inside);
        layout.entrance_outside = project(layout.entrance_outside);
        Venue::from_layout(7, layout)
    }

    fn take(v: &Venue, mut route: CartRoute) -> CartStep {
        let market = Market::new(v).unwrap();
        let mark = &v.slots[route.slot() as usize];
        let mut old = route.pose;
        for _ in 0..5000 {
            let next = route.step(1. / 60., 1.25, &[]);
            assert!(market.clear(next.pos, next.pos, next.cart_yaw, 0.));
            assert!(len(sub(next.pos, old.pos)) <= 1.15 / 60. + 1e-8);
            assert!(turn(old.yaw, next.yaw).abs() <= TURN / 60. + 1e-8);
            assert!(turn(old.cart_yaw, next.cart_yaw).abs() <= TURN / 60. + 1e-8);
            assert_eq!(next.ready, route.ready());
            if next.parked {
                assert_eq!(next.cart_yaw, old.cart_yaw);
                assert_eq!(next.speed, 0.);
            }
            if next.ready {
                assert!(!route.needs_grip());
                assert_eq!(next.pos, xz(mark.pos));
                assert!(turn(next.yaw, mark.heading).abs() < 1e-8);
                assert!(next.parked);
                if mark.kind == SmartSlotKind::CheckoutRegisterShopper {
                    assert!(turn(next.cart_yaw, next.yaw).abs() > 1.);
                }
                return next;
            }
            old = next;
        }
        panic!("cart failed to settle at slot {}", mark.id)
    }

    #[test]
    fn middle_gondola_has_clearance_on_both_aisle_sides() {
        let v = district_market();
        let market = Market::new(&v).unwrap();
        let mid = mul(add(xz(v.slots[10].pos), xz(v.slots[13].pos)), 0.5);
        let old_edge = mid[0] + 1.12 - 0.19;
        let new_edge = mid[0] + 1.16 - 0.19;
        for slot in [10, 11, 12, 13] {
            let mark = xz(v.slots[slot].pos);
            if slot <= 11 {
                assert!(old_edge - mark[0] < BODY, "old shelf would block mark {slot}");
                assert!(new_edge - mark[0] > BODY, "shelf still blocks mark {slot}");
            } else {
                assert!(mid[0] + 1.16 + 0.19 - mark[0] > BODY);
            }
            for yaw in [v.slots[0].heading, v.slots[26].heading] {
                assert!(market.clear(mark, mark, yaw, 0.), "mark {slot}, yaw {yaw}");
            }
        }
    }

    #[test]
    fn cooler_gondola_register_and_return_preserve_parked_heading() {
        let v = district_market();
        let pickup = &v.slots[1];
        let start = xz(pickup.pos);
        let yaw = pickup.heading;
        assert_eq!(reachable_shelf(&v, start, yaw, yaw, 20, None), Some(20));
        let mut pose = take(&v, CartRoute::plan(&v, start, yaw, 20).unwrap());
        for slot in [11, 25] {
            let route = CartRoute::plan_from_parked(&v, pose.pos, pose.yaw, pose.cart_yaw, slot);
            let route = route.unwrap_or_else(|| panic!("no route to {slot} from {pose:?}"));
            assert_eq!(route.cart_yaw(), pose.cart_yaw);
            pose = take(&v, route);
        }
        let route = CartRoute::return_to_corral(&v, pose.pos, pose.yaw, pose.cart_yaw, 1);
        let returned = take(&v, route.unwrap());
        assert!(turn(returned.cart_yaw, yaw).abs() < 1e-8);
    }

    #[test]
    fn rear_cross_aisle_serves_second_trip_without_crossing_cabinets() {
        let v = district_market();
        let pickup = &v.slots[0];
        let mut pose = take(
            &v,
            CartRoute::plan(&v, xz(pickup.pos), pickup.heading, 22).unwrap(),
        );
        for slot in [9, 2, 25] {
            let route = CartRoute::plan_from_parked(&v, pose.pos, pose.yaw, pose.cart_yaw, slot);
            pose = take(&v, route.unwrap());
        }
    }

    #[test]
    fn deli_to_blocked_produce_selects_nearest_reachable_vacancy_with_till_exit() {
        let mut v = district_market();
        let pickup = &v.slots[1];
        let deli = take(
            &v,
            CartRoute::plan(&v, xz(pickup.pos), pickup.heading, 18).unwrap(),
        );
        let choose = |v: &Venue, requested, previous| {
            reachable_shelf(v, deli.pos, deli.yaw, deli.cart_yaw, requested, previous)
        };
        assert!(CartRoute::plan_from_parked(&v, deli.pos, deli.yaw, deli.cart_yaw, 5).is_none());
        assert_eq!(choose(&v, 5, Some(18)), Some(3));
        let produce = take(
            &v,
            CartRoute::plan_from_parked(&v, deli.pos, deli.yaw, deli.cart_yaw, 3).unwrap(),
        );
        take(
            &v,
            CartRoute::plan_from_parked(&v, produce.pos, produce.yaw, produce.cart_yaw, 25)
                .unwrap(),
        );
        assert_eq!(choose(&v, 5, Some(3)), Some(2));
        let mut without_tills = v.clone();
        without_tills.checkout_lanes.clear();
        assert_eq!(choose(&without_tills, 5, Some(18)), None);
        v.slots[3].occupant = 7;
        assert_eq!(choose(&v, 5, Some(18)), Some(2));
        v.slots[2].occupant = 9;
        assert_eq!(choose(&v, 5, Some(18)), None);
    }

    #[test]
    fn undeparted_cart_releases_without_a_detour() {
        let v = district_market();
        for dispenser in 0..=1 {
            let source = &v.slots[dispenser as usize];
            let mark = xz(source.pos);
            for offset in [0., 0.06, 0.119] {
                let pos = add(mark, [offset, 0.]);
                let mut route = CartRoute::return_to_corral(
                    &v, pos, source.heading, source.heading, dispenser,
                ).unwrap();
                assert!(!route.needs_grip());
                let step = route.step(1. / 60., 1., &[]);
                assert!(step.ready && step.parked);
                assert_eq!(step.pos, pos);
                assert_eq!(step.speed, 0.);
                assert_eq!(step.cart_yaw, source.heading);
            }
        }
    }

    #[test]
    fn unpaid_returns_follow_the_open_end_of_each_reachable_shelf() {
        let v = district_market();
        for dispenser in 0..=1 {
            let source = &v.slots[dispenser as usize];
            // Both produce stands, both sides of the open gondolas,
            // the deli, and all cooler marks reachable in this layout.
            for shelf in [2, 3, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22] {
                let outward = CartRoute::plan(&v, xz(source.pos), source.heading, shelf)
                    .unwrap_or_else(|| panic!("dispenser {dispenser} to shelf {shelf}"));
                let parked = take(&v, outward);
                let returning = CartRoute::return_to_corral(
                    &v, parked.pos, parked.yaw, parked.cart_yaw, dispenser,
                ).unwrap_or_else(|| panic!("shelf {shelf} to dispenser {dispenser}: {parked:?}"));
                let returned = take(&v, returning);
                assert!(turn(returned.cart_yaw, source.heading).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn abort_from_every_fifo_position_returns_to_its_original_dispenser() {
        let v = district_market();
        for dispenser in 0..=1 {
            let source = &v.slots[dispenser as usize];
            for lane in &v.checkout_lanes {
                let cart_yaw = v.slots[lane.queue_slots[0] as usize].heading;
                for slot in std::iter::once(&lane.shopper_slot).chain(&lane.queue_slots) {
                    let mark = &v.slots[*slot as usize];
                    let returning = CartRoute::return_to_corral(
                        &v, xz(mark.pos), mark.heading, cart_yaw, dispenser,
                    ).unwrap_or_else(|| panic!("checkout {slot} to dispenser {dispenser}"));
                    let returned = take(&v, returning);
                    assert!(turn(returned.cart_yaw, source.heading).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn blocked_abort_does_not_move_or_skip_the_dispenser() {
        let v = district_market();
        let shelf = &v.slots[11];
        let heading = v.slots[26].heading;
        let start = xz(shelf.pos);
        let mut route = CartRoute::return_to_corral(&v, start, heading, heading, 0).unwrap();
        let obstacle = add(start, mul(forward(heading), 1.6));
        let held = route.step(1. / 60., 1., &[(obstacle, 0.36)]);
        assert_eq!(held.pos, start);
        assert_eq!(held.speed, 0.);
        assert!(!route.ready());
        take(&v, route);
        // A cart already parked crosswise inside a fixture cannot be
        // admitted to a checked route by changing its heading for free.
        let blocked = &v.slots[4];
        assert!(CartRoute::return_to_corral(&v, xz(blocked.pos), heading, heading, 0).is_none());
        assert!(CartRoute::return_to_corral(&v, start, heading, heading, 25).is_none());
    }

    #[test]
    fn queue_waits_for_blocker_and_only_admits_press_after_turn() {
        let v = district_market();
        let queue = &v.slots[26];
        let mut route = CartRoute::plan(&v, xz(queue.pos), queue.heading, 25).unwrap();
        assert!(route.needs_grip());
        let blocker = [(xz(v.slots[25].pos), 0.36)];
        let wait = route.step(1. / 60., 1., &blocker);
        assert_eq!(wait.pos, xz(queue.pos));
        assert_eq!(wait.speed, 0.);
        assert!(!wait.ready);
        let mut turning = false;
        for _ in 0..300 {
            let step = route.step(1. / 60., 1., &[]);
            if step.ready {
                assert!(turning);
                assert!(turn(step.yaw, v.slots[25].heading).abs() < 1e-8);
                return;
            }
            if step.parked {
                turning = true;
                assert_eq!(step.pos, xz(v.slots[25].pos));
                assert_eq!(step.speed, 0.);
                assert!(!route.ready());
            }
        }
        panic!("queue approach did not finish");
    }
}
