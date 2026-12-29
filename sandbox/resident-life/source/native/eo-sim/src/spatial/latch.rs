//! A closed push door requires a different standing place from an open
//! passage. Only the live handle interaction may ask the door to move.
use super::{Navigator, Phase, Survey, door::Door, mesh::Point};

fn stance(door: Door, site: &Survey) -> Option<u32> {
    let leaf = door.sample(0., false, false);
    if leaf.pulls_out {
        return None;
    }
    let [x, _, z] = leaf.closed_latch;
    let n = door.outward;
    let p = door.centre;
    let len = (x - p[0]).hypot(z - p[2]);
    if len < 0.12 {
        return None;
    }
    // Keep shoulder room on the inside of the jamb. Select a supported
    // exterior vertex and perform the same independent sweep to reach it.
    let inward = 0.38f64.min(len * 0.8);
    let d = (site.radius + door.half[2] + 0.13).max(0.50);
    let goal = [
        x + inward * (p[0] - x) / len + n[0] * d,
        door.sill,
        z + inward * (p[2] - z) / len + n[1] * d,
    ];
    site.mesh.nearest(goal, 0.43, |i| {
        if site.mesh.zone(i) != 0 {
            return false;
        }
        let feet = site.mesh.point(i);
        let offset = (feet[0] - p[0]) * n[0] + (feet[2] - p[2]) * n[1];
        (feet[1] - door.sill).abs() < 0.08
            && offset >= site.radius + door.half[2] + 0.055
            && comfortable(feet, door)
            && site
                .solids
                .clear(feet, feet, site.radius + 0.02, site.standing)
    })
}
fn comfortable(feet: Point, door: Door) -> bool {
    let latch = door.sample(0., false, false).closed_latch;
    let [nx, nz] = door.outward;
    let delta = [latch[0] - feet[0], latch[2] - feet[2]];
    let forward = -delta[0] * nx - delta[1] * nz;
    let across = (delta[1] * nx - delta[0] * nz).abs();
    let vertical = feet[1] + 1.37 - latch[1];
    forward > 0.
        && (forward.powi(2) + (across - 0.18).powi(2) + vertical.powi(2)) <= 0.79f64.powi(2)
}

impl Navigator {
    /// Enable the reach approach for an eligible interactive visit. This
    /// does not grant handle access, choose a hand or open a physical door.
    pub fn enable_door_use(&mut self) {
        self.use_latch = true
    }

    pub fn waiting_at_latch(&self) -> bool {
        self.use_latch
            && self.located
            && self.zone() == 0
            && self.phase == Phase::Waiting
            && self.staging
            && self.current == self.focus
            && self.pose.speed == 0.
            && self.leaf.as_ref().is_some_and(|l| !l.passable)
            && self.site.door(self.target.entrance).is_some_and(|door| {
                let [x, z] = door.outward;
                comfortable(self.pose.pos, door)
                    && crate::geom::normalize_angle((-x).atan2(-z) - self.pose.yaw).abs() < 0.08
            })
    }

    pub(super) fn approach_entrance(&mut self, allow_stage: bool) {
        let door = self.site.door(self.target.entrance);
        let handle =
            if allow_stage && self.use_latch && self.leaf.as_ref().is_some_and(|l| !l.passable) {
                door.and_then(|d| stance(d, &self.site))
            } else {
                None
            };
        self.staging = handle.is_some();
        let receiving = if self.staging {
            None
        } else {
            door.and_then(|d| d.receiving_point(&self.site, &self.allowed, &self.known))
        };
        self.receiving = receiving.is_some();
        self.focus = handle.or(receiving).unwrap_or(self.target.landing);
        self.forget_path();
    }

    pub(super) fn face_handle(&mut self, dt: f64) {
        if let Some(d) = self.site.door(self.target.entrance) {
            let [x, z] = d.outward;
            self.turn((-x).atan2(-z), dt);
            self.wait_for_leaf();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_wide_leaf_needs_a_stance_toward_its_free_edge() {
        let d = Door {
            id: 1,
            centre: [0., 1.2, 0.],
            hinge: [-0.87, 0., 0.],
            outward: [0., 1.],
            sill: 0.,
            half: [0.86, 1.2, 0.03],
            yaw: 0.,
            swing: 1.,
        };
        assert!(!comfortable([0., 0., 0.59], d));
        assert!(comfortable([0.30, 0., 0.50], d));
        assert!(!comfortable([0.30, 0., -0.50], d));
    }
}
