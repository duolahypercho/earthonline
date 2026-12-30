//! Read-only encounter discovery on the current resident snapshot.
use super::*;
use crate::behavior::KINEMATIC_HORIZON_S;

// Keep the same encounter envelope as goal_walk::Passage.
pub(super) const SOCIAL_GAP: f64 = 1.10;
const EYE_HEIGHT: f64 = 1.62;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Approach {
    pub citizen_id: CitizenId,
    pub walker_id: u32,
    pub destination: PlaceId,
    pub from: P2,
    /// Daily destination and current uninterrupted path endpoint, respectively.
    pub goal: P2,
    pub next: P2,
    /// Physical sidewalk step, independent of the final address.
    pub(crate) lane: Option<(FootwayId, i8, usize)>,
    pub velocity: P2,
    /// Time to next at the current speed, infinite while yielding.
    pub remaining_s: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Encounter {
    /// Ordered by citizen identity, independent of roster order.
    pub legs: [Approach; 2],
    pub ttca_s: f64,
    pub projected_miss_m: f64,
}

fn delta(a: P2, b: P2) -> P2 {
    [b[0] - a[0], b[1] - a[1]]
}

fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

impl Approach {
    fn at(&self, seconds: f64) -> P2 {
        [0, 1].map(|j| self.from[j] + self.velocity[j] * seconds)
    }
}

/// Stop forecasting at the first bend or step boundary. In particular, a
/// future corner or crossing is not a straight shortcut to the final door.
fn segment_end(net: &Network, step: &crate::routing::FootStep, arc: f64) -> Option<P2> {
    let fw = net.footways.get(step.footway as usize)?;
    if !fw.alive
        || fw.pts.len() < 2
        || fw.pts.len() != fw.cum.len()
        || !(0. ..=fw.length).contains(&arc)
        || !(0. ..=fw.length).contains(&step.exit_arc)
        || !matches!(step.dir, -1 | 1)
        || (step.exit_arc - arc) * f64::from(step.dir) <= 0.
    {
        return None;
    }
    let forward = step.dir > 0;
    // At a vertex, take the segment ahead in the direction of travel.
    let mut i = fw
        .cum
        .partition_point(|&s| if forward { s <= arc } else { s < arc });
    let mut tangent = None;
    while i > 0 && i < fw.pts.len() {
        let [dx, dz] = delta(fw.pts[i - 1], fw.pts[i]);
        let len = dx.hypot(dz);
        if len > 1e-8 {
            let heading = [dx / len, dz / len];
            if tangent.is_some_and(|first| dot(first, heading) < 0.999) {
                let bend = if forward { i - 1 } else { i };
                return Some(fw.pts[bend]);
            }
            tangent = Some(heading);
        }
        if forward && fw.cum[i] >= step.exit_arc || !forward && fw.cum[i - 1] <= step.exit_arc {
            let (x, z, ..) = geom::at_arc(&fw.pts, &fw.cum, step.exit_arc);
            return Some([x, z]);
        }
        i = if forward { i + 1 } else { i - 1 };
    }
    None
}

/// Recheck a live commitment, including a stopped yielder. Use the resident
/// hour already adjusted by step_with_world and the current simulation time.
pub fn continuing(
    life: &LifeSim,
    net: &Network,
    index: usize,
    hour: f64,
    time: f64,
) -> Option<Approach> {
    let c = life.citizens.get(index)?;
    let CitizenLeg::Walking {
        goal,
        purpose: WalkPurpose::ToPlace(destination),
        route,
        step_idx,
        footway,
        arc,
        dir,
        kerb_wait: None,
        crossing_leg: None,
    } = &c.leg
    else {
        return None;
    };
    let block = c.schedule.get(c.active_block)?;
    if !life.enable_routines
        || !c.materialized
        || !hour.is_finite()
        || !time.is_finite()
        || c.id == ID_NONE
        || c.id == PLAYER_ACTOR_ID
        || c.walker_id == ID_NONE
        || c.walker_id == PLAYER_ACTOR_ID
        || *destination == ID_NONE
        || block.place_id != *destination
        || c.active_block != active_schedule_block(&c.schedule, hour)
        || block.is_cashier_shift
        || c.held_prop == HeldPropKind::ShoppingCart
        || block.is_dog_walk
        || c.walking_dog().is_some()
        || !c.speed.is_finite()
        || c.speed < 0.
        || !c.yaw.is_finite()
        || !c.pos.iter().chain(goal).all(|x| x.is_finite())
        || life.is_boarding(c.id)
        || life.after_exit.contains_key(&c.id)
        || life.enable_cafe_life && (life.cafe_active(c.id) || life.resident_interrupted(c.id))
        || life.enable_stories
            && (life.last_story_directives.contains_key(&c.id)
                || life.last_crime_directives.contains_key(&c.id))
        || life.enable_social
            && (c.last_social.hold_position || c.last_social.state != SocialState::None)
        || life.social.active_player_reaction(c.id, time).is_some()
        || life.dialogue.is_citizen_speaking(c.id, time)
    {
        return None;
    }
    if life.enable_behavior {
        let d = life.behavior.directive_for(c.id);
        if d.hold_position
            || d.reaction != NpcReactionKind::None
            || d.retreat_from.is_some()
            || d.lateral_shift_m != 0.
        {
            return None;
        }
    }
    let next = if let Some(route) = route {
        let step = route.steps.get(*step_idx)?;
        if step.footway != *footway || step.dir != *dir {
            return None;
        }
        segment_end(net, step, *arc)?
    } else {
        // A missing graph route may be a pending search on an unloaded tile.
        if life.routed_walk(net, WalkPurpose::ToPlace(*destination))
            && (*step_idx == 0 || geom::hypot(goal[0] - c.pos[0], goal[1] - c.pos[1]) > 6.)
        {
            return None;
        }
        *goal
    };
    let [dx, dz] = delta(c.pos, next);
    let distance = dx.hypot(dz);
    if !distance.is_finite() || distance <= 0.30 {
        return None;
    }
    let map = net.walk_map.as_deref();
    let height = if c.y.is_finite() {
        c.y
    } else {
        map.map_or(0., |m| m.social_height(c.pos))
    };
    let leg = Approach {
        citizen_id: c.id,
        walker_id: c.walker_id,
        destination: *destination,
        from: c.pos,
        goal: *goal,
        next,
        lane: route.as_ref().map(|_| (*footway, *dir, *step_idx)),
        velocity: [dx / distance * c.speed, dz / distance * c.speed],
        remaining_s: if c.speed > 0. {
            distance / c.speed
        } else {
            f64::INFINITY
        },
        height,
    };
    let ahead = leg.at(leg.remaining_s.min(KINEMATIC_HORIZON_S));
    if !height.is_finite()
        || !ahead.iter().all(|x| x.is_finite())
        || net.occluded_2d(c.pos, ahead)
        || map.is_some_and(|m| {
            !m.clear(c.pos, ahead) || m.blocked.as_ref().is_some_and(|blocked| blocked(ahead))
        })
        || life.player_pos.is_some_and(|[x, y, z]| {
            (height - y).abs() < EYE_HEIGHT
                && geom::dist_to_polyline(&[c.pos, ahead], x, z) < SOCIAL_GAP
        })
    {
        return None;
    }
    Some(leg)
}

fn conflict(mut a: Approach, mut b: Approach) -> Option<Encounter> {
    match (a.lane, b.lane) {
        (None, None) => {}
        (Some((i, d, _)), Some((j, e, _))) if i == j && d == -e => {}
        _ => return None,
    }
    if a.citizen_id == b.citizen_id
        || a.walker_id == b.walker_id
        || (a.height - b.height).abs() >= EYE_HEIGHT
    {
        return None;
    }
    if a.citizen_id > b.citizen_id {
        std::mem::swap(&mut a, &mut b);
    }
    // A faster follower belongs to normal local steering, not a crossing.
    let [ax, az] = a.velocity;
    let [bx, bz] = b.velocity;
    if dot(a.velocity, b.velocity) > 0.70 * ax.hypot(az) * bx.hypot(bz) {
        return None;
    }
    let r = delta(a.from, b.from);
    let v = delta(a.velocity, b.velocity);
    let closing = -dot(r, v);
    let vv = dot(v, v);
    if closing <= 0. || vv <= 1e-10 {
        return None;
    }
    let ttca_s = (closing / vv).min(KINEMATIC_HORIZON_S);
    // A late joiner emerging from a doorway can already be shoulder to
    // shoulder with a walker. Leave that ongoing manoeuvre to local steering.
    if a.lane.is_some() && (ttca_s < 0.65 || dot(r, r) < 1.5 * 1.5) {
        return None;
    }
    if ttca_s > a.remaining_s.min(b.remaining_s) {
        return None;
    }
    let [dx, dz] = delta(a.at(ttca_s), b.at(ttca_s));
    let projected_miss_m = dx.hypot(dz);
    (projected_miss_m < SOCIAL_GAP).then_some(Encounter {
        legs: [a, b],
        ttca_s,
        projected_miss_m,
    })
}

/// Select disjoint conflicts, earliest first. The swept X intervals avoid
/// comparing every resident to every other resident in a large district.
pub(super) fn select(
    life: &LifeSim,
    net: &Network,
    hour: f64,
    time: f64,
    admit: impl Fn(usize, Approach) -> bool,
) -> Vec<Encounter> {
    let mut paths = Vec::new();
    for (i, c) in life.citizens.iter().enumerate() {
        if c.speed <= 0. {
            continue;
        }
        let Some(leg) = continuing(life, net, i, hour, time) else {
            continue;
        };
        if !admit(i, leg) {
            continue;
        }
        let (sin, cos) = c.yaw.sin_cos();
        if dot([sin, cos], leg.velocity) <= 0. {
            continue;
        }
        let x = leg.at(leg.remaining_s.min(KINEMATIC_HORIZON_S))[0];
        paths.push((x.min(c.pos[0]), x.max(c.pos[0]), leg));
    }
    paths.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut pairs = Vec::new();
    for (i, &(_, right, a)) in paths.iter().enumerate() {
        for &(left, _, b) in &paths[i + 1..] {
            if left > right + SOCIAL_GAP {
                break;
            }
            if let Some(pair) = conflict(a, b) {
                pairs.push(pair);
            }
        }
    }
    pairs.sort_by(|a, b| {
        a.ttca_s
            .total_cmp(&b.ttca_s)
            .then_with(|| a.projected_miss_m.total_cmp(&b.projected_miss_m))
            .then_with(|| {
                a.legs
                    .map(|leg| leg.citizen_id)
                    .cmp(&b.legs.map(|leg| leg.citizen_id))
            })
    });
    let mut used = HashSet::new();
    let mut walkers = HashSet::new();
    pairs.retain(|pair| {
        let ids = pair.legs.map(|leg| leg.citizen_id);
        let bodies = pair.legs.map(|leg| leg.walker_id);
        if ids.iter().any(|id| used.contains(id)) || bodies.iter().any(|id| walkers.contains(id)) {
            return false;
        }
        used.extend(ids);
        walkers.extend(bodies);
        true
    });
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select(life: &LifeSim, net: &Network, hour: f64, time: f64) -> Vec<Encounter> {
        super::select(life, net, hour, time, |_, _| true)
    }
    use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};

    fn town(paths: &[(P2, P2)]) -> (Network, LifeSim) {
        let (net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_routines = true;
        life.citizens.truncate(paths.len());
        for (i, &(from, goal)) in paths.iter().enumerate() {
            let c = &mut life.citizens[i];
            c.materialized = true;
            c.pos = from;
            c.speed = 1.;
            let [dx, dz] = delta(from, goal);
            c.yaw = dx.atan2(dz);
            c.dog = None;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: 41,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
            c.active_block = 0;
            life.install_walk_leg(i, goal, WalkPurpose::ToPlace(41), None);
        }
        (net, life)
    }

    const EAST: (P2, P2) = ([-1., 0.], [5., 0.]);
    const NORTH: (P2, P2) = ([0., -1.], [0., 5.]);

    #[test]
    fn encounters_are_disjoint_and_order_independent() {
        let (net, mut life) = town(&[
            EAST,
            NORTH,
            ([1., 0.], [-5., 0.]),
            ([9., 0.], [15., 0.]),
            ([11., 0.], [5., 0.]),
        ]);
        let pairs = select(&life, &net, 9., 0.);
        assert_eq!(pairs.len(), 2);
        let mut chosen = HashSet::new();
        for pair in &pairs {
            assert!(pair.legs[0].citizen_id < pair.legs[1].citizen_id);
            assert_eq!(pair.ttca_s, 1.);
            assert_eq!(pair.projected_miss_m, 0.);
            for leg in pair.legs {
                assert!(chosen.insert(leg.citizen_id));
            }
        }
        life.citizens.reverse();
        assert_eq!(select(&life, &net, 9., 0.), pairs);
    }

    #[test]
    fn intersection_alone_is_not_a_conflict() {
        for path in [
            ([0., -4.], [0., 5.]),    // arrives too late
            ([0., 1.], [0., 5.]),     // already moving away
            ([1., 0.], [5., 0.]),     // same flow
            ([0., -1.], [0., -0.55]), // stops before the conflict
        ] {
            let (net, life) = town(&[EAST, path]);
            assert!(select(&life, &net, 9., 0.).is_empty());
        }
    }

    #[test]
    fn continuing_yielder_loses_eligibility_when_duty_or_route_changes() {
        let (net, mut life) = town(&[EAST, NORTH]);
        assert_eq!(select(&life, &net, 9., 0.).len(), 1);
        life.citizens[0].speed = 0.;
        let stopped = continuing(&life, &net, 0, 9., 0.).unwrap();
        assert_eq!(stopped.velocity, [0.; 2]);
        assert!(select(&life, &net, 9., 0.).is_empty());
        life.player_pos = Some([-1., 0., 0.]);
        assert!(continuing(&life, &net, 0, 9., 0.).is_none());
        life.player_pos = None;
        life.citizens[0].schedule[0].is_cashier_shift = true;
        assert!(continuing(&life, &net, 0, 9., 0.).is_none());
        life.citizens[0].schedule[0].is_cashier_shift = false;
        let CitizenLeg::Walking { crossing_leg, .. } = &mut life.citizens[0].leg else {
            unreachable!()
        };
        *crossing_leg = Some((EAST.0, EAST.1, 0., 6.));
        assert!(continuing(&life, &net, 0, 9., 0.).is_none());
    }

    #[test]
    fn same_xz_on_different_floors_and_stale_schedule_are_excluded() {
        let (net, mut life) = town(&[EAST, NORTH]);
        life.citizens[0].y = 4.;
        life.citizens[1].y = 0.;
        assert!(select(&life, &net, 9., 0.).is_empty());
        life.citizens[0].y = 0.;
        let next = ScheduleBlock {
            start_hour: 10.,
            ..life.citizens[0].schedule[0]
        };
        life.citizens[0].schedule.push(next);
        assert_eq!(select(&life, &net, 9., 0.).len(), 1);
        assert!(select(&life, &net, 10., 0.).is_empty());
        life.enable_routines = false;
        assert!(select(&life, &net, 9., 0.).is_empty());
    }

    #[test]
    fn current_sidewalk_bend_limits_lookahead_and_missing_route_is_ineligible() {
        let (mut net, mut life) = town(&[EAST, NORTH]);
        let other = continuing(&life, &net, 1, 9., 0.).unwrap();
        let end = FootEndBuild {
            kerb_trim: 0.,
            crossing_arc: 0.,
            no_crossing: true,
            zebra_only: true,
        };
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![EAST.0, [-0.5, 0.], [-0.5, 5.]],
                highway: "residential".into(),
                segment: "bend".into(),
                road_side: 1,
                node_keys: Some(["a".into(), "b".into()]),
                normal: [0., 1.],
                cross_index: [None; 2],
                original_arc_start: None,
                ends: [end.clone(), end],
                tile: None,
            }],
            ..Default::default()
        });
        life.enable_cafe_life = true;
        assert!(continuing(&life, &net, 0, 9., 0.).is_none());
        let route = find_footway_route(&net, 0, 0., 0, 5.5, DEFAULT_MAX_EXPANSIONS).unwrap();
        life.install_walk_leg(0, EAST.1, WalkPurpose::ToPlace(41), Some(route));
        let leg = continuing(&life, &net, 0, 9., 0.).unwrap();
        assert_eq!(leg.next, [-0.5, 0.]);
        assert_eq!(leg.remaining_s, 0.5);
        assert!(conflict(leg, other).is_none());
    }
}
