//! A fitted seat must be reachable by the same swept route used by the walker.
//! The authored graph can still contain links inside the widened jamb margin.
use super::*;

// Match the fitted service lane's furniture sweep, including the customer's arms.
pub(super) const FURNITURE_RADIUS: f64 = 0.34;

impl Venue {
    /// Only the final transfer can overlap the selected chair. Other furniture
    /// and the complete room clearance apply throughout, including at the mark.
    pub(crate) fn seat_leg_clear(&self, from: P2, to: P2, seat: P2) -> bool {
        if let Some(aisle) = self.cafe_floor.chair_aisles.iter().find(|a| xz(a.seat) == seat) {
            if to == seat {
                return from == xz(aisle.mark) && self.route_clear(from, to);
            }
            if aisle.approach_segment(from, to) {
                return self.route_clear(from, to);
            }
        }
        if to != seat || !self.has_service_floor() {
            return self.service_clear(from, to);
        }
        if !self.route_clear(from, to) {
            return false;
        }
        let (Some(record), Some(frame)) = (&self.cafe, self.cafe_floor.seat_frame) else {
            return false;
        };
        let mut chair = false;
        for &[x0, x1, z0, z1, height] in &record.service_floor {
            let [x, _, z] = frame.point(0.5 * (x0 + x1), 0.5 * (z0 + z1));
            let body = (x, z, frame.heading(0.), z1 - z0, x1 - x0);
            if geom::disc_sweep_hit(from, to, FURNITURE_RADIUS, body, false).is_none() {
                continue;
            }
            // The fitted bounds have no object IDs. Require a unique, compact
            // seat footprint centered on the registered cushion. A wall, a
            // neighbouring chair or an overlapping obstruction still blocks.
            if chair || height > 1.0 || x1 - x0 > 0.65 || z1 - z0 > 0.65
                || geom::hypot(x - seat[0], z - seat[1]) > 0.1
                || geom::obb_signed_clearance(seat[0], seat[1], body) > 0.
            {
                return false;
            }
            chair = true;
        }
        true
    }

    // Reverse a verified approach from the inner door mark. A nearest-node
    // exit can otherwise lead straight into the same jamb that stopped the
    // arriving guest. Cross both sides of the threshold on its centreline.
    pub(crate) fn fitted_seat_exit(&self, start: [f64;3], chair: bool) -> Vec<[f64;3]> {
        let inside = self.entrance_inside;
        let mut path = self.fitted_seat_path(inside,start,chair);
        if path.pop() != Some(start) ||
            !self.service_clear(xz(inside),xz(self.door_center)) ||
            !self.service_clear(xz(self.door_center),xz(self.entrance_outside))
        {
            return Vec::new();
        }
        path.reverse();
        path.extend([inside, self.door_center, self.entrance_outside]);
        path.dedup();
        path
    }

    pub(crate) fn surveyed_exit(&self, path:&[[f64;3]]) -> bool {
        self.has_service_floor() && path.ends_with(&[
            self.entrance_inside, self.door_center, self.entrance_outside
        ])
    }

    pub(super) fn fitted_seat_path(
        &self, from: [f64; 3], goal: [f64; 3], chair: bool,
    ) -> Vec<[f64; 3]> {
        let finish = |a| {
            if chair {
                self.seat_leg_clear(a, xz(goal), xz(goal))
            } else {
                self.service_clear(a, xz(goal))
            }
        };
        if finish(xz(from)) {
            return vec![goal];
        }
        // Seed every visible start and test terminal links in the direction
        // walked. A nearest node behind a jamb must not hide a valid aisle.
        let mut open = BinaryHeap::new();
        let mut costs = vec![f64::INFINITY; self.nav_nodes.len()];
        let mut parent = vec![None; self.nav_nodes.len()];
        let distance = |a: [f64; 3], b: [f64; 3]| {
            geom::hypot(a[0] - b[0], a[2] - b[2]).hypot(a[1] - b[1])
        };
        for (i, n) in self.nav_nodes.iter().enumerate() {
            if self.service_clear(xz(from), xz(n.pos)) {
                let g = distance(from, n.pos);
                costs[i] = g;
                open.push(NavOpen { f: g + distance(n.pos, goal), g, node: i });
            }
        }
        let mut best = f64::INFINITY;
        let mut last = None;
        while let Some(cur) = open.pop() {
            if cur.f >= best {
                break;
            }
            if cur.g > costs[cur.node] {
                continue;
            }
            let pos = self.nav_nodes[cur.node].pos;
            if finish(xz(pos)) {
                best = cur.f;
                last = Some(cur.node);
                continue;
            }
            // Fitting the queue can cut a graph edge. As in the service
            // search, allow visible links between existing room marks.
            for (next, node) in self.nav_nodes.iter().enumerate() {
                let g = cur.g + distance(pos, node.pos);
                if g >= costs[next] {
                    continue;
                }
                let f = g + distance(node.pos, goal);
                if f < best && self.service_clear(xz(pos), xz(node.pos)) {
                    costs[next] = g;
                    parent[next] = Some(cur.node);
                    open.push(NavOpen { f, g, node: next });
                }
            }
        }
        if last.is_none() {
            return Vec::new();
        }
        let mut path = vec![goal];
        while let Some(i) = last {
            let pos = self.nav_nodes[i].pos;
            if pos != from && pos != goal {
                path.push(pos);
            }
            last = parent[i];
        }
        path.reverse();
        path
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::{cafe::Placing, cafe_life};

    const PICKUP: [f64; 3] = [100025.69814280688, 0., -4.11398761043];

    pub(in crate::venues) fn fitted(extra: Option<[f64; 5]>) -> Venue {
        let mut record = crate::cafe::tests::record();
        record.fit_entry(1., 0.2).unwrap();
        // Measured service_object footprints from the registered café-01
        // furniture (neighbor26e.log), in room metres, rounded to 0.1 µm.
        record.service_floor = vec![
            [-2.6420000, -2.6420000, 0.0000000, 6.6999998, 3.9000001], // brick
            [-2.6500001, 2.6500001, 6.0479255, 6.7011833, 2.2500000], // back-bar
            [-2.1600001, 1.8100001, 4.5060000, 5.2560000, 1.5750000], // bar
            [-2.6499999, -2.6190000, 1.0400000, 3.8599999, 2.3069999], // prints-left
            [2.6190000, 2.6499999, 0.3699999, 0.8700000, 2.3169999], // prints-right
            [2.4100001, 2.6499999, 1.0000000, 4.5999999, 2.0039899], // shelves
            [2.5950000, 2.6500001, 0.0000000, 4.8000002, 1.1500000], // panelling
            [2.1500001, 2.6200001, 2.0500002, 3.9800000, 0.9800000], // bench
            [1.6271799, 2.3851571, 0.6216224, 1.2535783, 1.2053045], // tree
            [-2.3045063, -1.8359089, 0.8550000, 1.2650000, 0.9244835], // seat-0
            [-1.0340910, -0.5654937, 0.9350000, 1.3450000, 0.9244835], // seat-1
            [-2.3545063, -1.8859088, 2.6350000, 3.0449998, 0.9244835], // seat-2
            [-1.1140910, -0.6454936, 2.5750000, 2.9849999, 0.9244835], // seat-3
            [0.7954936, 1.2640910, 2.2950001, 2.7049999, 0.9244835], // seat-4
            [0.7954936, 1.2640910, 3.3450000, 3.7549999, 0.9244835], // seat-6
            [-1.9913788, -1.5086212, 3.9771464, 4.4628015, 0.7507682], // seat-8
            [-1.4413788, -0.9586213, 3.9771464, 4.4628015, 0.7507682], // seat-9
            [2.4573057, 2.6189206, 1.0764306, 1.2665664, 1.7357740], // plant-1
            [2.4575474, 2.6191919, 2.1027024, 2.2926593, 1.7357740], // plant-2
            [2.4711361, 2.6293159, 2.5572922, 2.7476821, 1.7357740], // plant-3
            [2.4748397, 2.5930843, 3.5400820, 3.6126378, 1.9053246], // plant-5
            [2.4869945, 2.5791776, 4.3552103, 4.4573627, 1.9053246], // plant-7
            [2.4517584, 2.5989776, 3.9300373, 4.0677357, 1.9039683], // plant-6
            [-1.5020809, -1.3979192, 1.1126971, 1.2273090, 0.9057525], // plant-8
            [-2.0320809, -1.9279191, 4.7986970, 4.9133091, 1.2257525], // plant-9
        ];
        record.service_floor.extend(extra);
        // Replay the fitted queue and waiting marks from district28cs.
        let queue = [[0.32, 3.37], [0., 2.75], [-0.08, 2.05], [-0.08, 1.35]];
        let waiting = [[-0.35, 3.95], [-0.44, 3.38], [0.14, 4.1]];
        for p in record.paths.iter_mut().flatten() {
            if let Some(i) = record.queue.iter().position(|q| q == p) {
                *p = queue[i];
            } else if let Some(i) = record.waiting.iter().position(|q| q[..2] == *p) {
                *p = waiting[i];
            }
        }
        record.queue = queue.to_vec();
        for (mark, point) in record.waiting.iter_mut().zip(waiting) {
            mark[..2].copy_from_slice(&point);
        }
        let frame = Placing { origin: [100026.3, 0., 0.], into: [0., -1.], mirrored: false };
        Venue::from_layout(1, record.layout("6667", "cafe-01", &frame))
    }

    #[test]
    fn district28cs_guest_184_uses_aisle_to_seat_17() {
        let venue = fitted(None);
        let seat = venue.slots[17].pos;
        assert_eq!(seat, [100024.25, 0., -1.06]);
        let near = venue.nav_nodes[12].pos;
        let jamb = venue.nav_nodes[16].pos;
        // The unexpanded sweep is tangent at the authored mark. Use the
        // interior side of that boundary for a platform-independent check.
        assert!(venue.walk_clear(xz(near), [jamb[0], jamb[2] - 0.01]));
        assert!(!venue.route_clear(xz(near), xz(jamb)));
        assert!(!venue.route_clear(xz(near), xz(seat)));
        assert!(venue.service_clear(xz(PICKUP), xz(PICKUP)));
        assert!(!venue.service_clear(xz(seat), xz(seat)));
        let path = venue.find_path(PICKUP, seat);
        assert_eq!(path.last(), Some(&seat), "{path:?}");
        assert!(!path.contains(&jamb));
        assert!(path.iter().any(|p| p[0] < 100024.4 && p[2] < -1.6), "{path:?}");
        for (&a, &b) in std::iter::once(&PICKUP).chain(&path).zip(&path) {
            assert!(venue.route_clear(xz(a), xz(b)), "{a:?} -> {b:?}");
            assert!(venue.seat_leg_clear(xz(a), xz(b), xz(seat)), "{a:?} -> {b:?}");
        }
    }

    #[test]
    fn a_drinker_can_return_from_the_cushion_through_the_door() {
        let venue = fitted(None);
        let seat = venue.slots[17].pos;
        let exit = venue.find_path(seat,venue.entrance_outside);
        assert!(venue.surveyed_exit(&exit),"{exit:?}");
        assert!(venue.seat_leg_clear(xz(exit[0]),xz(seat),xz(seat)));
        assert!(exit.windows(2).all(|ab|venue.service_clear(xz(ab[0]),xz(ab[1]))));
        // Guest 184 kept reversing around the graph node in the facade.
        assert!(!exit.iter().any(|p|(p[0]-100024.1).abs()<1e-5 && (p[2]+0.45).abs()<1e-5));
    }

    #[test]
    fn blocked_aisle_or_cushion_cannot_be_reserved() {
        for blocker in [
            [-2.65, 2.65, 2.10, 2.50, 1.0],
            [-2.50, -1.70, 0.8, 1.36, 1.7],
        ] {
            let mut venue = fitted(Some(blocker));
            let seat = venue.slots[17].pos;
            assert!(venue.find_path(PICKUP, seat).is_empty(), "{blocker:?}");
            assert!(cafe_life::walk_to_table(&mut venue, PICKUP, 184, 0, &[17]).is_none());
            assert!(venue.slots[17].is_free());
        }
    }
}
