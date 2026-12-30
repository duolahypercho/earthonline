//! Guest service routes in rooms with verified placed furniture. The
//! projection is separate from the contact surfaces used by staff.
use super::{CLEARANCE_M, CafeFloor, InteriorNavNode, SERVICE_CLEARANCE,
    SmartSlotKind, Solid, Venue, VenueLayout, xz};
use crate::cafe::{CafeRecord, Placing};
use crate::geom::{self, P2};

pub(super) fn station(kind: SmartSlotKind) -> bool {
    matches!(kind, SmartSlotKind::CafePickup | SmartSlotKind::CheckoutQueueSlot
        | SmartSlotKind::CheckoutRegisterShopper)
}

fn distance(a: P2, b: P2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Measured service furniture has to clear the moving guest's full
/// pedestrian footprint. The narrower room graph permits bench transfers
/// and does not include the projecting arms and legs of the installed chairs.
const SERVICE_RADIUS: f64 = 0.34;

fn clear(boxes: &[Solid], a: P2, b: P2) -> bool {
    boxes.iter().all(|&body| geom::disc_sweep_hit(a, b, SERVICE_RADIUS, body, false).is_none())
}

#[derive(Clone, Debug)]
pub(super) struct Floor {
    frame: Placing,
    boxes: Vec<Solid>,
    pickup: Option<[f64; 3]>,
    facing: Option<f64>,
}

impl Floor {
    pub(super) fn new(record: &CafeRecord, frame: Placing) -> Option<Self> {
        if record.service_floor.is_empty() { return None; }
        let boxes = record.service_floor.iter().map(|&[x0, x1, z0, z1, _]| {
            let [x, _, z] = frame.point(0.5 * (x0 + x1), 0.5 * (z0 + z1));
            (x, z, frame.heading(0.), z1 - z0, x1 - x0)
        }).collect();
        let mut floor = Self { frame, boxes, pickup: None, facing: None };
        if let Some((pos, heading)) = floor.pickup_stance(record) {
            floor.pickup = Some(pos);
            floor.facing = heading;
        }
        Some(floor)
    }

    fn pickup_stance(&self, record: &CafeRecord) -> Option<([f64; 3], Option<f64>)> {
        // Keep the station and measured cup lanes in their original frame.
        // Try the original lateral approach before a side-on collection.
        let [x, z] = record.pickup;
        let geometry = record.counter_geometry.as_ref()?;
        let first = geometry.pickup_offsets.first()?;
        let [_, _, front, back, height] = *record.solid.iter().find(|s| {
            s[0] <= x && x <= s[1] && s[2] >= z && s[2] - z < 0.8
        })?;
        let pad_z = front + 0.09_f64.min(0.5 * (back - front));
        let side = if self.frame.mirrored { 1. } else { -1. };
        let pad = self.frame.point(x + side * first, pad_z);
        let mark = self.frame.point(x, z);
        for n in 0..=30 {
            for sign in [-1., 1.] {
                let at = self.frame.point(x + sign * n as f64 * 0.01, z);
                if !clear(&self.boxes, xz(at), xz(at)) { continue; }
                let shoulder = crate::interaction::standing_right_shoulder(
                    xz(at), self.frame.heading(0.), mark[1],
                );
                let reach = distance(xz(shoulder), xz(pad))
                    .hypot(height + crate::cafe_life::CUP_HALF_M - 1.37);
                if reach <= 0.66 { return Some((at, None)); }
            }
        }
        // A stool can mask the straight approach to the first measured
        // cup lane. A person can turn their right shoulder towards the
        // counter. Keep the whole disc clear and test every measured lane
        // from one stance. Never rotate the pad coordinate system itself.
        let facing = self.frame.heading(0.);
        let pads: Vec<_> = geometry.pickup_offsets.iter()
            .map(|offset| xz(self.frame.point(x + side * offset, pad_z))).collect();
        let mut best: Option<(f64, [f64; 3], f64)> = None;
        for n in -30..=30 {
            for depth in 0..=4 {
                let at = self.frame.point(x + f64::from(n) * 0.01, z + f64::from(depth) * 0.01);
                if !clear(&self.boxes, xz(at), xz(at)) { continue; }
                for degrees in (5..=90).step_by(5) {
                    for direction in [-1., 1.] {
                        let yaw = facing + direction * f64::from(degrees).to_radians();
                        let shoulder = crate::interaction::standing_right_shoulder(xz(at), yaw, mark[1]);
                        let mut reach = 0_f64;
                        for q in &pads {
                            let forward = (q[0] - at[0]) * yaw.sin() + (q[1] - at[2]) * yaw.cos();
                            let length = distance(xz(shoulder), *q)
                                .hypot(height + crate::cafe_life::CUP_HALF_M - 1.37);
                            if !(forward > 0. && length <= 0.66) {
                                reach = f64::INFINITY;
                                break;
                            }
                            reach = reach.max(length);
                        }
                        if !reach.is_finite() { continue; }
                        // Prefer reach slack, then a shallow turn and a
                        // short change of stance. The queue sweep is
                        // separately validated before applying the layout.
                        let score = (reach - 0.63).max(0.) * 5.
                            + f64::from(degrees) * 0.002 + distance(xz(at), xz(mark));
                        if best.is_none_or(|b| score < b.0) {
                            best = Some((score, at, yaw.sin().atan2(yaw.cos())));
                        }
                    }
                }
            }
        }
        best.map(|(_, at, yaw)| (at, Some(yaw)))
    }

    pub(super) fn path(&self, venue: &Venue, from: [f64; 3], to: [f64; 3]) -> Vec<[f64; 3]> {
        if !venue.service_clear(xz(to), xz(to)) { return Vec::new(); }
        if venue.service_clear(xz(from), xz(to)) { return vec![to]; }
        // A moved queue can disconnect a pre-authored edge. Search visible
        // links from the real feet, including both endpoints. Only room-local
        // nodes are considered. Vertices and edges are bounded by the layout.
        let mut nodes = vec![from, to];
        nodes.extend(venue.nav_nodes.iter().map(|n| n.pos)
            .filter(|&p| venue.service_clear(xz(p), xz(p))));
        let mut previous = vec![None; nodes.len()];
        let mut costs = vec![f64::INFINITY; nodes.len()];
        let mut used = vec![false; nodes.len()];
        costs[0] = 0.;
        loop {
            let Some(i) = (0..nodes.len()).filter(|&i| !used[i] && costs[i].is_finite())
                .min_by(|&a, &b| costs[a].total_cmp(&costs[b]))
            else { return Vec::new(); };
            if i == 1 { break; }
            used[i] = true;
            for j in 1..nodes.len() {
                let cost = costs[i] + distance(xz(nodes[i]), xz(nodes[j]));
                if !used[j] && cost < costs[j] && venue.service_clear(xz(nodes[i]), xz(nodes[j])) {
                    costs[j] = cost;
                    previous[j] = Some(i);
                }
            }
        }
        let mut path = Vec::new();
        let mut i = 1;
        while i != 0 {
            path.push(nodes[i]);
            i = previous[i].unwrap();
        }
        path.reverse();
        path
    }
}

impl Venue {
    pub(crate) fn has_service_floor(&self) -> bool {
        self.cafe_floor.service.is_some()
    }

    pub(crate) fn service_clear(&self, from: P2, to: P2) -> bool {
        self.route_clear(from, to) && self.cafe_floor.service.as_ref().is_none_or(|s| {
            clear(&s.boxes, from, to)
        })
    }

    /// Only the visitor turns. The fixture heading still locates the
    /// physical handover pads and any waiting places along the bar.
    pub(crate) fn service_heading(&self, slot: &super::SmartObjectSlot) -> f64 {
        if slot.kind == SmartSlotKind::CafePickup && slot.group == 0 {
            return self.cafe_floor.service.as_ref().and_then(|s| s.facing).unwrap_or(slot.heading);
        }
        slot.heading
    }

    pub(crate) fn service_stance(&self, goal: [f64; 3]) -> [f64; 3] {
        let Some(s) = &self.cafe_floor.service else { return goal };
        if self.slots.iter().any(|slot| slot.kind == SmartSlotKind::CafePickup
            && slot.group == 0 && slot.pos == goal)
        {
            return s.pickup.unwrap_or(goal);
        }
        goal
    }
}

fn service_safe(floor: &CafeFloor, a: P2, b: P2) -> bool {
    floor.clear(a, b) && floor.service.as_ref().is_some_and(|s| clear(&s.boxes, a, b))
}

fn turn(floor: &CafeFloor, head: P2, till: P2, pickup: P2) -> Option<P2> {
    if service_safe(floor, head, till) { return Some(till); }
    // The open strip already connects the till and the pickup. Find a
    // clear point on it before changing direction toward the register.
    let count = (distance(till, pickup) / 0.01).ceil().max(1.) as usize;
    for i in 1..=count {
        let t = i as f64 / count as f64;
        let p = [till[0] + t * (pickup[0] - till[0]), till[1] + t * (pickup[1] - till[1])];
        if service_safe(floor, head, p) && service_safe(floor, p, till) {
            return Some(p);
        }
    }
    None
}

/// A fitted room can preserve every queue interval without moving a
/// register, a chair or the serving counter. Look for the shortest rigid
/// translation of the line whose entire approach is clear.
fn fitted_line(
    record: &CafeRecord, floor: &CafeFloor, entrance: P2, till: P2, pickup: P2,
) -> Option<(Vec<P2>, P2)> {
    let service = floor.service.as_ref()?;
    let mut best = None;
    let mut cost = f64::INFINITY;
    let mut line = Vec::with_capacity(record.queue.len());
    let seats: Vec<_> = record.seats.iter().map(|s| xz(service.frame.point(s[0], s[1]))).collect();
    for dz in -50..=0 {
        for dx in -50..=50 {
            let shift = (dx * dx + dz * dz) as f64;
            if shift >= cost { continue; }
            line.clear();
            line.extend(record.queue.iter().map(|&[x, z]| {
                xz(service.frame.point(x + dx as f64 * 0.01, z + dz as f64 * 0.01))
            }));
            let tail = *line.last()?;
            if distance(entrance, tail) < SERVICE_CLEARANCE
                || line.iter().any(|&at| {
                    geom::dist_to_polyline(&[pickup, till], at[0], at[1]) < SERVICE_CLEARANCE + CLEARANCE_M
                        || seats.iter().any(|&seat| distance(at, seat) < SERVICE_CLEARANCE)
                        || !service_safe(floor, at, at)
                })
                || !service_safe(floor, entrance, tail)
                || line.windows(2).any(|s| !service_safe(floor, s[0], s[1]))
            {
                continue;
            }
            let Some(corner) = turn(floor, line[0], till, pickup) else { continue };
            best = Some((line.clone(), corner));
            cost = shift;
        }
    }
    best
}

fn fit_waiting(
    record: &CafeRecord, floor: &CafeFloor, line: &[P2], till: P2, pickup: P2, corner: P2,
) -> Option<Vec<P2>> {
    let frame = floor.service.as_ref()?.frame;
    let fixture = xz(frame.point(record.pickup[0], record.pickup[1]));
    let mut result = Vec::new();
    let mut active = Vec::new();
    for &[x, z, _] in &record.waiting {
        let original = xz(frame.point(x, z));
        // The existing allocation excludes a waiting mark overlapping the
        // pickup fixture. Retain that mark and its role without enabling it.
        if distance(original, fixture) < SERVICE_CLEARANCE {
            result.push(original);
            continue;
        }
        let mut best = None;
        let mut cost = f64::INFINITY;
        for dx in -36..=36 {
            for dz in -36..=36 {
                let shift = (dx * dx + dz * dz) as f64;
                if shift >= cost { continue; }
                let at = xz(frame.point(x + dx as f64 * 0.01, z + dz as f64 * 0.01));
                if [pickup, fixture, till].iter().chain(line).chain(&active)
                    .any(|&p| distance(at, p) < SERVICE_CLEARANCE + CLEARANCE_M)
                    || record.seats.iter().any(|s| {
                        distance(at, xz(frame.point(s[0], s[1]))) < SERVICE_CLEARANCE
                    })
                    || !service_safe(floor, at, at)
                    || !service_safe(floor, at, pickup)
                    || !(service_safe(floor, till, at) || service_safe(floor, corner, at))
                {
                    continue;
                }
                cost = shift;
                best = Some(at);
            }
        }
        let at = best?;
        active.push(at);
        result.push(at);
    }
    Some(result)
}

impl VenueLayout {
    /// Fit the walkable service strip before registration. Leave the
    /// licensed furniture and fixed service contacts unchanged. A rejected
    /// layout must never expose half a move to the simulation.
    pub fn fit_service(&mut self) -> Result<(), String> {
        let record = self.cafe.as_ref().ok_or("missing fitted café")?;
        if record.service_floor.is_empty() || record.service_floor.iter().any(|s| {
            !s.iter().all(|x| x.is_finite()) || s[0] > s[1] || s[2] > s[3] || s[4] <= 0.
        }) {
            return Err("invalid fitted service footprint".into());
        }
        let mut copy = self.clone();
        let floor = super::cafe_floor(&mut copy);
        let service = floor.service.as_ref().ok_or("missing projected furniture")?;
        let pickup = xz(service.pickup.ok_or("no clear reachable pickup stance")?);
        let till = xz(service.frame.point(record.till[0], record.till[1]));
        if !service_safe(&floor, pickup, till) {
            return Err("fitted counter passage is blocked".into());
        }
        let (line, corner) = fitted_line(record, &floor, xz(self.entrance_inside), till, pickup)
            .ok_or("no clear full queue and approach")?;
        let waiting = fit_waiting(record, &floor, &line, till, pickup, corner)
            .ok_or("no clear waiting position for the projected queue")?;
        let before: Vec<_> = self.slots.iter().filter(|s| s.kind == SmartSlotKind::CheckoutQueueSlot)
            .map(|s| s.pos).collect();
        if before.len() != line.len() || before.is_empty() {
            return Err("mismatched fitted queue marks".into());
        }
        let old_wait: Vec<_> = self.slots.iter()
            .filter(|s| s.kind == SmartSlotKind::CafePickup && s.group == 1)
            .map(|s| s.pos).collect();
        if old_wait.len() != waiting.len() { return Err("mismatched fitted waiting marks".into()); }
        let mut ahead = till;
        for (slot, &pos) in self.slots.iter_mut().filter(|s| s.kind == SmartSlotKind::CheckoutQueueSlot)
            .zip(&line)
        {
            slot.pos = [pos[0], self.floor_y, pos[1]];
            slot.heading = (ahead[0] - pos[0]).atan2(ahead[1] - pos[1]);
            ahead = pos;
        }
        for (slot, &pos) in self.slots.iter_mut()
            .filter(|s| s.kind == SmartSlotKind::CafePickup && s.group == 1)
            .zip(&waiting)
        {
            slot.pos = [pos[0], self.floor_y, pos[1]];
        }
        for node in &mut self.nav_nodes {
            if let Some(i) = before.iter().position(|&p| p == node.pos) {
                node.pos = [line[i][0], self.floor_y, line[i][1]];
            } else if let Some(i) = old_wait.iter().position(|&p| p == node.pos) {
                node.pos = [waiting[i][0], self.floor_y, waiting[i][1]];
            }
        }
        if corner != till && !self.nav_nodes.iter().any(|n| xz(n.pos) == corner) {
            self.nav_nodes.push(InteriorNavNode { pos: [corner[0], self.floor_y, corner[1]] });
        }
        let record = std::sync::Arc::make_mut(self.cafe.as_mut().unwrap());
        let [dx, dz] = service.frame.into;
        let origin = xz(service.frame.origin);
        let local = |p: P2| {
            let (x, z) = (p[0] - origin[0], p[1] - origin[1]);
            let side = if service.frame.mirrored { -1. } else { 1. };
            [side * (-dz * x + dx * z), dx * x + dz * z]
        };
        for path in &mut record.paths {
            for point in path {
                if let Some(i) = record.queue.iter().position(|p| p == point) {
                    *point = local(line[i]);
                } else if let Some(i) = record.waiting.iter().position(|p| p[..2] == *point) {
                    *point = local(waiting[i]);
                }
            }
        }
        for (mark, &point) in record.queue.iter_mut().zip(&line) {
            *mark = local(point);
        }
        for (mark, &point) in record.waiting.iter_mut().zip(&waiting) {
            mark[..2].copy_from_slice(&local(point));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fitted(frame: Placing) -> VenueLayout {
        let mut record = crate::cafe::tests::record();
        record.fit_entry(1., 0.2).unwrap();
        let [left, right, front, back, h] = record.solid[0];
        let slab = [[[left, h, front], [right, h, front], [left, h, back]]];
        record.counter_geometry = crate::interaction::CounterGeometry::measure(
            &record, frame.mirrored, slab,
        );
        // Reproduce the measured room-frame obstruction independently
        // of the furniture loader. Other rooms need no seat-name rules.
        record.service_floor = vec![
            [0.7955, 1.2641, 3.345, 3.755, 0.94],
            [-1.4414, -0.9586, 3.9771, 4.4628, 0.75],
            [-2.16, 1.81, 4.506, 5.256, 1.06],
        ];
        record.layout("room", "shop", &frame)
    }

    #[test]
    fn fitted_service_routes_clear_the_furniture_and_preserve_contacts() {
        for mirrored in [true, false] {
            for into in [[0., -1.], [0.6, 0.8]] {
                let frame = Placing { origin: [18., 2., -7.], into, mirrored };
                let mut layout = fitted(frame);
                let original = layout.cafe.clone().unwrap();
                let fixed: Vec<_> = layout.slots.iter().filter(|s| {
                    !station(s.kind) || (s.kind == SmartSlotKind::CafePickup && s.group == 0)
                        || s.kind == SmartSlotKind::CheckoutRegisterShopper
                }).map(|s| (s.kind, s.pos)).collect();
                layout.fit_service().unwrap();
                let v = Venue::from_layout(4, layout);
                assert!(v.has_service_floor());
                for (s, (kind, p)) in v.slots.iter().filter(|s| {
                    !station(s.kind) || (s.kind == SmartSlotKind::CafePickup && s.group == 0)
                        || s.kind == SmartSlotKind::CheckoutRegisterShopper
                }).zip(fixed) {
                    assert_eq!((s.kind, s.pos), (kind, p));
                }
                let slot = |kind, group| v.slots.iter().find(|s| s.kind == kind && s.group == group).unwrap().pos;
                let till = slot(SmartSlotKind::CheckoutRegisterShopper, 0);
                let pickup = slot(SmartSlotKind::CafePickup, 0);
                let stance = v.service_stance(pickup);
                assert_ne!(stance, pickup);
                assert!(!v.service_clear(xz(pickup), xz(pickup)));
                assert_eq!(v.find_path(stance, pickup), vec![stance]);
                let line: Vec<_> = v.slots.iter().filter(|s| s.kind == SmartSlotKind::CheckoutQueueSlot)
                    .map(|s| s.pos).collect();
                assert_eq!(line.len(), original.queue.len());
                for (a, b) in line.windows(2).zip(original.queue.windows(2)) {
                    assert!((distance(xz(a[0]), xz(a[1])) - distance(b[0], b[1])).abs() < 1e-8);
                }
                assert!(!v.service_clear(xz(line[0]), xz(till)));
                let check = |from, to| {
                    let path = v.find_path(from, to);
                    assert_eq!(path.last(), Some(&v.service_stance(to)));
                    for (a, b) in std::iter::once(&from).chain(&path).zip(&path) {
                        assert!(v.service_clear(xz(*a), xz(*b)));
                    }
                };
                check(line[0], till);
                check(till, pickup);
                let mut available = 0;
                for mark in v.slots.iter().filter(|s| s.kind == SmartSlotKind::CafePickup
                    && s.group == 1 && distance(xz(s.pos), xz(pickup)) >= SERVICE_CLEARANCE)
                {
                    assert!(line.iter().all(|&p| distance(xz(mark.pos), xz(p)) >= SERVICE_CLEARANCE));
                    check(till, mark.pos);
                    check(mark.pos, pickup);
                    available += 1;
                }
                assert_eq!(available, 2);
            }
        }
    }

    #[test]
    fn fitted_service_turns_to_both_outer_pads_without_moving_the_station() {
        // Original cafe-01 places a backless stool on the straight approach
        // to the usable counter lanes. Test the same fit after translation
        // and rotation, including the final shoulder and the entire aisle.
        for into in [[0., -1.], [0.6, 0.8]] {
            let frame = Placing { origin: [100_154., 2., -7.], into, mirrored: false };
            let mut layout = fitted(frame);
            let record = std::sync::Arc::make_mut(layout.cafe.as_mut().unwrap());
            let offsets = [0.2560000228881836, 0.4060000228881835];
            record.counter_geometry.as_mut().unwrap().pickup_offsets = offsets.to_vec();
            let [x, z] = record.pickup;
            let [_, _, front, _, height] = record.solid[0];
            layout.fit_service().unwrap();
            let v = Venue::from_layout(4, layout);
            let station = v.slots.iter().find(|s| s.kind == SmartSlotKind::CafePickup && s.group == 0).unwrap();
            let till = v.slots.iter().find(|s| s.kind == SmartSlotKind::CheckoutRegisterShopper).unwrap();
            let at = v.service_stance(station.pos);
            let yaw = v.service_heading(station);
            assert_eq!(station.pos, frame.point(x, z));
            assert!((station.heading - frame.heading(0.)).cos() > 0.99999);
            assert!((yaw - station.heading).cos() < 0.95);
            assert!(v.service_clear(xz(till.pos), xz(at)));
            let shoulder = crate::interaction::standing_right_shoulder(xz(at), yaw, at[1]);
            for offset in offsets {
                let pad = frame.point(x - offset, front + 0.09);
                let reach = distance(xz(shoulder), xz(pad))
                    .hypot(height + crate::cafe_life::CUP_HALF_M - 1.37);
                assert!(reach <= 0.66, "cup on lane {offset} was {reach} m away");
            }
        }
    }

    #[test]
    fn fitted_service_rejects_a_pad_behind_a_solid_even_after_turning() {
        let frame = Placing { origin: [0.; 3], into: [0., -1.], mirrored: false };
        let mut layout = fitted(frame);
        let record = std::sync::Arc::make_mut(layout.cafe.as_mut().unwrap());
        record.counter_geometry.as_mut().unwrap().pickup_offsets = vec![1.3];
        let queue = record.queue.clone();
        assert!(layout.fit_service().is_err());
        assert_eq!(layout.cafe.unwrap().queue, queue);
    }

    #[test]
    fn fitted_service_rejects_a_blocked_station_without_moving_the_line() {
        let frame = Placing { origin: [0.; 3], into: [0., -1.], mirrored: false };
        let mut layout = fitted(frame);
        let old = layout.cafe.clone().unwrap().queue.clone();
        std::sync::Arc::make_mut(layout.cafe.as_mut().unwrap())
            .service_floor.push([-1.8, -0.1, 3.5, 4.3, 0.65]);
        assert!(layout.fit_service().is_err());
        assert_eq!(layout.cafe.unwrap().queue, old);
    }
}
