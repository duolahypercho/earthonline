//! Bounded sampled coverage of the same body poses used by ResidentDrive.
//! The optional street probe is a read-only lookup of already loaded road.
//! A lane grade or a turn's interpolated height cannot establish support.
use super::{GRID, HEIGHT_TOLERANCE, Lane, LaneRoute, MovementPose, Network, OwnedVehicle, P2, Plan, Surface};
use crate::{navigation::WalkMap, vehicles::movement_surface};

const MAX_SAMPLES: usize = 65_536;
const MAX_RISE: f64 = 0.16;
const MAX_SPLITS: u8 = 8;
type Check<T> = Result<T, &'static str>;

struct Coverage<'a> {
    net: &'a Network,
    map: &'a WalkMap,
    road: Option<&'a Surface>,
    car: &'a OwnedVehicle,
    samples: usize,
    last: Vec<Option<f64>>,
}

/// A junction can be covered by either of its incident lanes' actual
/// pavement triangles. The probe, when present, must agree with both.
#[derive(Clone, Copy)]
struct SurfacePair<'a> {
    lane: &'a Lane,
    exit: Option<&'a Lane>,
}

#[derive(Clone, Copy)]
struct Pose {
    center: P2,
    yaw: f64,
    grade: f64,
}

impl Pose {
    fn new((x, z, yaw): (f64, f64, f64), grade: Option<f64>) -> Check<Self> {
        if ![x, z, yaw].into_iter().all(f64::is_finite) {
            return Err("invalid_route_pose");
        }
        let grade = grade.filter(|y| y.is_finite()).ok_or("missing_route_height")?;
        Ok(Self { center: [x, z], yaw, grade })
    }
}

impl Coverage<'_> {
    fn height(&mut self, pair: SurfacePair<'_>, point: P2) -> Check<f64> {
        if self.samples == MAX_SAMPLES {
            return Err("route_support_budget");
        }
        self.samples += 1;
        if self.map.blocked.as_ref().ok_or("missing_map")?(point) {
            return Err("vehicle_building");
        }
        let height = match self.road {
            Some(road) => road(point),
            None => pair.lane.pavement_height_at(point)
                .or_else(|| pair.exit.and_then(|lane| lane.pavement_height_at(point))),
        }.filter(|y| y.is_finite()).ok_or("unsupported_route_surface")?;
        for lane in std::iter::once(pair.lane).chain(pair.exit) {
            if lane.pavement_height_at(point)
                .is_some_and(|y| !y.is_finite() || (height - y).abs() > HEIGHT_TOLERANCE)
            {
                return Err("route_grade_mismatch");
            }
        }
        Ok(height)
    }

    /// Sweep transverse sections through the entire width, including
    /// the centre. Complete grids cover both caps of every path piece;
    /// a rotating chassis additionally sweeps both long edges.
    fn sample(&mut self, pair: SurfacePair<'_>, pose: Pose, cap: bool, rotating: bool) -> Check<()> {
        let (sin, cos) = pose.yaw.sin_cos();
        let at = |along: f64, side: f64| [
            pose.center[0] + sin * along + cos * side,
            pose.center[1] + cos * along - sin * side,
        ];
        let half = self.car.wid * 0.5;
        let length = self.car.len * 0.5;
        let rows = self.last.len() - 1;
        let cols = 2 * (length / GRID).ceil() as usize;
        let mut previous = None;
        let left = at(0., -half);
        let right = at(0., half);
        if !self.map.clear(left, right) || self.net.occluded_2d(left, right) {
            return Err("vehicle_wall");
        }
        for row in 0..=rows {
            let side = half * (2. * row as f64 / rows as f64 - 1.);
            let height = self.height(pair, at(0., side))?;
            if row == rows / 2 && (height - pose.grade).abs() > HEIGHT_TOLERANCE {
                return Err("route_grade_mismatch");
            }
            if previous.is_some_and(|y: f64| (height - y).abs() > MAX_RISE)
                || self.last[row].is_some_and(|y| (height - y).abs() > MAX_RISE)
            {
                return Err("vehicle_surface_break");
            }
            self.last[row] = Some(height);
            previous = Some(height);
            if !cap && !(rotating && (row == 0 || row == rows)) {
                continue;
            }
            let (a, b) = (at(-length, side), at(length, side));
            if !self.map.clear(a, b) || self.net.occluded_2d(a, b) {
                return Err("vehicle_wall");
            }
            let mut along_y = None;
            for col in 0..=cols {
                let y = if col == cols / 2 {
                    height
                } else {
                    let along = length * (2. * col as f64 / cols as f64 - 1.);
                    self.height(pair, at(along, side))?
                };
                if along_y.is_some_and(|prior: f64| (prior - y).abs() > MAX_RISE) {
                    return Err("vehicle_surface_break");
                }
                along_y = Some(y);
            }
        }
        Ok(())
    }

    fn piece(&mut self, pair: SurfacePair<'_>, start: f64, finish: f64,
        pose: impl Fn(f64) -> Check<Pose>,
    ) -> Check<()> {
        let length = finish - start;
        if !length.is_finite() || length < 0. {
            return Err("invalid_route_pose");
        }
        let n = (length / GRID).ceil().max(1.) as usize;
        if n > (MAX_SAMPLES - self.samples) / self.last.len() {
            return Err("route_support_budget");
        }
        let mut prior = pose(start)?;
        self.sample(pair, prior, true, false)?;
        let radius = 0.5 * self.car.len.hypot(self.car.wid);
        let mut pending = Vec::with_capacity(MAX_SPLITS as usize + 1);
        for i in 1..=n {
            let left = start + length * (i - 1) as f64 / n as f64;
            let right = if i == n { finish } else { start + length * i as f64 / n as f64 };
            let target = pose(right)?;
            // Bound the displacement of the outermost corner as well as
            // the centre. Subdivide only the intervals that need it.
            pending.push((left, right, target, 0_u8));
            while let Some((a, b, next, depth)) = pending.pop() {
                let turn = crate::geom::wrap_pi(next.yaw - prior.yaw).abs();
                if b - a + radius * turn > GRID + 1e-8 {
                    if depth == MAX_SPLITS {
                        return Err("excessive_route_rotation");
                    }
                    let middle = (a + b) * 0.5;
                    pending.push((middle, b, next, depth + 1));
                    pending.push((a, middle, pose(middle)?, depth + 1));
                    continue;
                }
                self.sample(pair, next, i == n && pending.is_empty(), turn > 1e-8)?;
                prior = next;
            }
        }
        Ok(())
    }
}

pub(super) fn route(net: &Network, car: &OwnedVehicle, road: Option<&Surface>,
    route: &LaneRoute, turns: &[(f64, Plan)],
) -> Check<()> {
    let map = net.walk_map.as_deref().ok_or("missing_map")?;
    let rows = 2 * (car.wid * 0.5 / GRID).ceil() as usize;
    let mut coverage = Coverage { net, map, road, car, samples: 0, last: vec![None; rows + 1] };
    let mut start = route.start_arc;
    for (i, step) in route.steps.iter().enumerate() {
        let lane = &net.lanes[step.lane as usize];
        let end = turns.get(i).map_or(route.goal_arc, |&(entry, _)| entry);
        coverage.piece(SurfacePair { lane, exit: None }, start, end, |arc| {
            let p = lane.vehicle_pose(arc, car.len);
            Pose::new(p, lane.surface_at_position(arc, [p.0, p.1]))
        })?;
        let Some((_, plan)) = turns.get(i) else { break };
        let exit = &net.lanes[route.steps[i + 1].lane as usize];
        let movement = MovementPose::new(lane, exit, plan, car.len);
        coverage.piece(SurfacePair { lane, exit: Some(exit) }, 0., plan.arc_len, |arc| {
            let p = movement.at(arc);
            Pose::new(p, movement_surface(lane, exit, plan, [p.0, p.1], arc))
        })?;
        start = plan.exit_arc;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geom::LaneRole,
        life::LifeSim,
        network::{ControlKind, LaneBuild, NetworkBuild, PavementPatch},
        output::VehicleBodyHint,
        stalls::{StallInput, StallKind},
    };
    use std::sync::Arc;

    fn patch(x0: f32, x1: f32) -> Arc<PavementPatch> {
        let a = [x0, 13., -2.];
        let b = [x1, 13., -2.];
        let c = [x1, 13., 42.];
        let d = [x0, 13., 42.];
        Arc::new(PavementPatch::from_drawn(&[[a,b,c], [a,c,d]]).unwrap())
    }

    fn case(patches: Vec<Arc<PavementPatch>>) -> (Network, LifeSim) {
        let (town, mut life, _, _) = crate::cafe::tests::town(0.);
        let mut net = Network::new(town.timing);
        let lane = |name: &str, a: P2, b: P2| LaneBuild {
            key: name.into(), segment: name.into(), street: name.into(),
            highway: "residential".into(), role: LaneRole::Through,
            painted_through_mapped: false, width: 3.5, points: vec![a, b],
            start_node: a, end_node: b, max_speed: 10., control: ControlKind::None,
            outgoing: None, legal: None, tile: None, level: 0,
        };
        net.add(NetworkBuild {
            lanes: vec![lane("in", [0., 0.], [40., 0.]), lane("out", [40., 0.], [40., 40.])],
            lane_surfaces: vec![(0, vec![[0., 13.], [40., 13.]]), (1, vec![[0., 13.], [40., 13.]])],
            lane_pavement_patches: vec![(0, patches.clone()), (1, patches)],
            ..Default::default()
        });
        let mut map = WalkMap::default();
        map.blocked = Some(Arc::new(|_| false));
        net.walk_map = Some(Arc::new(map));
        life.citizens.truncate(1);
        let owner = life.citizens[0].id;
        let bay = |id, pos, heading| StallInput {
            stall_id: id, pos, heading, length: 6., width: 2.5,
            kind: StallKind::CurbParallel, street_key: "test".into(),
        };
        let heading = std::f64::consts::FRAC_PI_2;
        assert_eq!(life.stalls.ingest_stalls(&net, &[
            bay(1, [5., 3.], heading), bay(2, [37., 32.], 0.),
        ]), 2);
        assert!(life.stalls.occupy(1, owner, 1));
        life.citizens[0].owned_car = Some(OwnedVehicle {
            vehicle_id: 1, kind: 0, body_hint: VehicleBodyHint::Sedan, len: 4.6, wid: 1.9,
            home_stall: Some(1), current_stall: Some(1), pos: [5., 3.], heading,
            speed: 0., travelled: 0., lane: 0, arc: 5., braking: false, turn_side: 0,
            driver_door_open: 0., passenger_door_open: 0., lock_flash: false, parked: true,
            stop_hold_s: 0., stop_released: false, horn_timer_s: 0.,
        });
        life.enable_resident_drive();
        (net, life)
    }

    #[test]
    fn continuous_pavement_is_required_between_independently_supported_bays() {
        let (net, life) = case(vec![patch(0., 44.)]);
        let route = life.preflight_resident_drive(&net, 0, 1, 2).unwrap();
        assert_eq!(route.steps.len(), 2);
        let (net, life) = case(vec![patch(0., 18.), patch(19., 44.)]);
        assert_eq!(life.preflight_resident_drive(&net, 0, 1, 2).err(), Some("unsupported_route_surface"));
        assert!(life.stalls.get(2).unwrap().is_free());
        assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
    }

    #[test]
    fn a_clear_centerline_cannot_hide_a_missing_side_or_turn_surface() {
        let (net, mut life) = case(Vec::new());
        life.park_walk.vehicle_surface = Some(Arc::new(|_| Some(13.)));
        let route = life.preflight_resident_drive(&net, 0, 1, 2).unwrap();
        let first = &net.lanes[0];
        let plan = first.links[route.steps[0].next_link as usize].plan.as_ref().unwrap();
        let movement = MovementPose::new(first, &net.lanes[1], plan, 4.6);
        let (x, z, _) = movement.at(plan.arc_len * 0.5);
        life.park_walk.vehicle_surface = Some(Arc::new(move |[u, v]| {
            ((x - u).hypot(z - v) > 0.25).then_some(13.)
        }));
        assert_eq!(life.preflight_resident_drive(&net, 0, 1, 2).err(), Some("unsupported_route_surface"));
        life.park_walk.vehicle_surface = Some(Arc::new(|[x, z]| {
            (!(18. ..=19.).contains(&x) || !(0.55..=1.).contains(&z)).then_some(13.)
        }));
        assert_eq!(life.preflight_resident_drive(&net, 0, 1, 2).err(), Some("unsupported_route_surface"));
        assert!(life.stalls.get(2).unwrap().is_free());
        assert_eq!(life.citizens[0].owned_car.as_ref().unwrap().current_stall, Some(1));
    }

    #[test]
    fn an_over_budget_route_is_rejected_before_reading_the_street() {
        let (net, life) = case(Vec::new());
        let car = life.citizens[0].owned_car.as_ref().unwrap();
        let mut check = Coverage {
            net: &net, map: net.walk_map.as_deref().unwrap(), road: None, car,
            samples: 0, last: vec![None; 11],
        };
        let pair = SurfacePair { lane: &net.lanes[0], exit: None };
        assert_eq!(check.piece(pair, 0., 5000., |_| panic!("unexpected sample")), Err("route_support_budget"));
        assert_eq!(check.samples, 0);
    }
}
