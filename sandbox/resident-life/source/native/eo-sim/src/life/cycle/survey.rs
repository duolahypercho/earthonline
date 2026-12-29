//! One-time, bounded selection for an existing materialized household.
//! Only a directed bike lane with its own physical pavement qualifies.
use super::{BIKE, Citizen, CitizenId, CitizenLeg, HeldPropKind, LaneRole, LifeSim, Network,
    P2, Path, STAND, check_path, distance, geom, offset};
use crate::{
    navigation::WalkMap,
    network::{ControlKind, Lane, LaneId},
};
use eo_data::places::PlaceKind;
use std::{collections::BTreeSet, sync::Arc};

const MAX_RESIDENTS: usize = 64;
const MAX_LANES: usize = 1024;
const MAX_POINTS: usize = 256;
const MAX_PATHS: usize = 12;
const MAX_STATION_WALK: f64 = 6.;
const BODY: f64 = 0.36;

struct Offer {
    owner: CitizenId,
    lane: LaneId,
    path: Path,
    access: f64,
    back: Option<(Path,[P2;2])>,
}

fn eligible(life: &LifeSim, c: &Citizen) -> Option<[P2;2]> {
    if !c.materialized || c.profile.age_group != super::super::AgeGroup::Adult
        || c.profile.is_unhoused || c.profile.child_id.is_some() || c.dog.is_some()
        || c.owned_car.is_some() || c.held_prop != HeldPropKind::None
        || life.is_boarding(c.id) || life.resident_interrupted(c.id)
        || life.household(c.id).is_some_and(|h| h.carrying)
        || life.cart_progress(c).is_some() || life.carrying_carton(c)
        || !matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
            if place_id == c.home_place)
    {
        return None;
    }
    let blocks = c.schedule.get(c.active_block..)?.get(..2)?;
    if blocks[0].place_id != c.home_place || blocks[0].place_kind != PlaceKind::Home
        || blocks[1].place_id != c.work_place || blocks[1].place_kind != PlaceKind::Workplace
        || blocks.iter().any(|b| b.is_cashier_shift || b.is_dog_walk)
    {
        return None;
    }
    let home = life.places.get(c.home_place)?;
    let work = life.places.get(c.work_place)?;
    if home.kind != PlaceKind::Home || work.kind != PlaceKind::Workplace
        || distance(c.pos,home.door.pos) > 0.30
    {
        return None;
    }
    Some([home.door.pos,work.door.pos])
}

pub(super) fn station(net: &Network, map: &WalkMap, door: P2, stand: P2) -> bool {
    let d = distance(door,stand);
    if !(0.20..=MAX_STATION_WALK).contains(&d) { return false; }
    let side = [(stand[1]-door[1])/d, (door[0]-stand[0])/d];
    [-BODY,0.,BODY].into_iter().all(|s| {
        let a = [door[0]+side[0]*s,door[1]+side[1]*s];
        let b = [stand[0]+side[0]*s,stand[1]+side[1]*s];
        map.entrance_link(a,b) && !net.occluded_2d(a,b)
    })
}

/// Never substitute the centreline grade for a missing lateral surface.
/// The lane's cloned patches share their immutable meshes with the network.
fn surface(lane: &Lane, map: &Arc<WalkMap>) -> Arc<dyn Fn(P2) -> Option<f64> + Send + Sync> {
    let lane = lane.clone();
    let map = Arc::clone(map);
    Arc::new(move |p| {
        if !p.into_iter().all(f64::is_finite) || map.blocked.as_ref()?(p) || !map.clear(p,p) {
            return None;
        }
        if geom::dist_to_polyline(&lane.pts,p[0],p[1]) <= lane.width*0.5 + 1e-6 {
            return lane.pavement_height_at(p).filter(|y| y.is_finite());
        }
        if !map.sidewalk.as_ref()?(p) || !map.street_support(p) { return None; }
        Some(map.elevation.as_ref()?(p)).filter(|y| y.is_finite())
    })
}

pub(super) fn clear_station(life: &LifeSim, owner: CitizenId, bike: P2, yaw: f64, stand: P2) -> bool {
    let body = (bike[0],bike[1],yaw,BIKE.length_m,BIKE.width_m);
    life.citizens.iter().all(|other| {
        if other.id == owner { return true; }
        if let Some(car) = &other.owned_car {
            let car = (car.pos[0],car.pos[1],car.heading,car.len,car.wid);
            if geom::obb_penetration(body,car) > 0.
                || geom::disc_sweep_hit(stand,bike,BODY,car,false).is_some()
            {
                return false;
            }
        }
        !other.materialized || matches!(other.leg, CitizenLeg::InsidePortal { .. })
            || (geom::obb_clearance(other.pos[0],other.pos[1],body) >= BODY
                && geom::dist_to_polyline(&[stand,bike],other.pos[0],other.pos[1]) >= 2.*BODY)
    })
}

/// A return is possible only on a continuous forward loop bringing the
/// identical bicycle back to its original station and heading. Another
/// nearby, oppositely directed lane cannot turn a parked bike around.
fn return_arc(lane: &Lane, start: f64, goal: f64) -> Option<f64> {
    let (x,z,yaw) = lane.vehicle_pose(start,BIKE.length_m);
    lane.pts.windows(2).enumerate().find_map(|(i,pts)| {
        if lane.cum[i+1] <= goal+8. { return None; }
        let (a,_) = geom::project_arc(pts,&[0.,lane.cum[i+1]-lane.cum[i]],[x,z]);
        let arc = lane.cum[i]+a;
        if arc <= goal+8. || arc > lane.length-8. || arc-goal > 500. { return None; }
        let (u,v,heading) = lane.vehicle_pose(arc,BIKE.length_m);
        (distance([x,z],[u,v]) <= 1e-6 && geom::wrap_pi(heading-yaw).abs() < 1e-6)
            .then_some(arc)
    })
}

impl LifeSim {
    /// Opt-in: select only among the supplied, currently available residents.
    /// No schedule, parking claim or body is changed on an unsuccessful search.
    pub fn reserve_nearby_cycle(&mut self, net: &Network, ids: &[CitizenId]) -> Option<CitizenId> {
        if self.cycle.trip.is_some() || ids.is_empty() || ids.len() > MAX_RESIDENTS
            || !self.enable_routines || !self.enable_cafe_life
        {
            return None;
        }
        let map = net.walk_map.as_ref()?;
        map.sidewalk.as_ref()?;
        map.pavement.as_ref()?;
        map.blocked.as_ref()?;
        map.elevation.as_ref()?;
        let owners: BTreeSet<_> = ids.iter().copied().collect();
        let mut offers = Vec::new();
        let mut budget = MAX_PATHS;
        for owner in owners {
            let Some(c) = self.citizens.iter().find(|c| c.id == owner) else { continue };
            let Some(doors) = eligible(self,c) else { continue };
            let [home,work] = doors;
            if !(8. ..=500.).contains(&distance(home,work)) { continue; }
            let start = self.places.get(c.home_place)?.door;
            let end = self.places.get(c.work_place)?.door;
            let Some(from) = map.exterior_threshold(home,start.normal) else { continue };
            let Some(to) = map.exterior_threshold(work,end.normal) else { continue };
            if distance(c.pos,from) > 0.30 || !map.entrance_link(c.pos,from) { continue; }
            let direct_home = c.schedule.get(c.active_block+2).is_some_and(|b|
                b.place_id == c.home_place && b.place_kind == PlaceKind::Home
                    && !b.is_cashier_shift && !b.is_dog_walk);
            let lanes = net.tiles_near(work[0],work[1],256.)
                .flat_map(|t| t.lanes.iter().copied()).take(MAX_LANES);
            for id in lanes {
                let Some(lane) = net.lanes.get(id as usize) else { continue };
                if !lane.alive || lane.role != LaneRole::BikeOnly || lane.level != 0
                    || !matches!(lane.control,ControlKind::None)
                    || matches!(lane.highway.as_str(),"rail"|"railway"|"tram"|"tramway"|"subway")
                    || lane.pts.len() < 2 || lane.pts.len() > MAX_POINTS
                    || !lane.allows_vehicle(BIKE.kind,BIKE.length_m,BIKE.width_m)
                {
                    continue;
                }
                let (a,_) = geom::project_arc(&lane.pts,&lane.cum,from);
                let (b,_) = geom::project_arc(&lane.pts,&lane.cum,to);
                if a < BIKE.length_m || b <= a+8. || b > lane.length-8. || b-a > 500. { continue; }
                let (x,z,yaw) = lane.vehicle_pose(a,BIKE.length_m);
                let (u,v,arrival) = lane.vehicle_pose(b,BIKE.length_m);
                if distance([x,z],from) > MAX_STATION_WALK+STAND
                    || distance([u,v],to) > MAX_STATION_WALK+STAND
                    || lane.pavement_height_at([x,z]).is_none()
                    || lane.pavement_height_at([u,v]).is_none()
                {
                    continue;
                }
                for side in [-1.,1.] {
                    let first = offset([x,z],yaw,0.,STAND*side);
                    let last = offset([u,v],arrival,0.,STAND*side);
                    if !station(net,map,from,first) || !station(net,map,to,last)
                        || !clear_station(self,owner,[x,z],yaw,first)
                        || !clear_station(self,owner,[u,v],arrival,last)
                    {
                        continue;
                    }
                    if budget == 0 { break; }
                    budget -= 1;
                    let path = Path { lane:id,start:a,goal:b,side,surface:surface(lane,map) };
                    let Some(stands) = check_path(net,&path) else { continue };
                    let mut back = None;
                    if direct_home && budget > 0 && let Some(goal) = return_arc(lane,a,b) {
                        budget -= 1;
                        let reverse = Path { start:b,goal,..path.clone() };
                        if let Some(return_stands) = check_path(net,&reverse)
                            && distance(stands[1],return_stands[0]) < 1e-6
                            && distance(stands[0],return_stands[1]) < 1e-6
                        {
                            back = Some((reverse,return_stands));
                        }
                    }
                    offers.push(Offer { owner,lane:id,path,back,
                        access:distance(from,first)+distance(to,last) });
                }
                if budget == 0 { break; }
            }
            if budget == 0 { break; }
        }
        offers.sort_by(|a,b| b.back.is_some().cmp(&a.back.is_some())
            .then(a.access.total_cmp(&b.access))
            .then(a.owner.cmp(&b.owner)).then(a.lane.cmp(&b.lane)));
        let choice = offers.into_iter().next()?;
        if !self.reserve_cycle(net,choice.owner,choice.path) { return None; }
        self.cycle.trip.as_mut().expect("reserved trip").surveyed = true;
        if let Some((path,stands)) = choice.back {
            let c = self.citizens.iter().find(|c| c.id == choice.owner).expect("reserved owner");
            self.cycle.trip.as_mut().expect("reserved trip").next.push_back(super::Leg {
                from:c.work_place,to:c.home_place,path,stands,
            });
        }
        Some(choice.owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::{AgeGroup,ScheduleBlock};
    use crate::network::{LaneBuild,NetworkBuild,PavementPatch};
    use eo_data::places::PlaceIndex;

    fn street(patch: bool) -> (Network,LifeSim) {
        street_with_loop(patch, false)
    }

    fn street_with_loop(patch: bool, round_trip: bool) -> (Network,LifeSim) {
        let (town,mut life,_,_) = crate::cafe::tests::town(0.);
        let mut net = Network::new(town.timing);
        let mut map = WalkMap::default();
        let length = if round_trip { 110. } else { 60. };
        map.sidewalk = Some(Arc::new(move |[x,z]| (0. ..=length).contains(&x) && (0. ..=4.).contains(&z)));
        map.pavement = map.sidewalk.clone();
        map.elevation = Some(Arc::new(|_| 3.));
        map.blocked = Some(Arc::new(|_| false));
        net.walk_map = Some(Arc::new(map));
        let a = [0.,4.5];
        let b = [length,4.5];
        let mut build = NetworkBuild {
            lanes:vec![LaneBuild {
                key:"survey".into(),segment:"survey".into(),street:"survey".into(),
                highway:"cycleway".into(),role:LaneRole::BikeOnly,painted_through_mapped:true,
                width:1.5,points:vec![a,b],start_node:a,end_node:b,max_speed:BIKE.cruise_mps,
                control:ControlKind::None,outgoing:Some(vec![]),legal:Some(vec![]),tile:None,level:0,
            }],
            lane_surfaces:vec![(0,vec![[0.,3.],[length,3.]])],
            ..Default::default()
        };
        if round_trip {
            use crate::network::{FootEndBuild, FootwayBuild};
            let end = FootEndBuild { kerb_trim: 0., crossing_arc: 0., no_crossing: true, zebra_only: true };
            build.footways.push(FootwayBuild {
                points: vec![[0., 1.45], [length, 1.45]], highway: "residential".into(),
                segment: "foot".into(), road_side: 1, normal: [0., 1.],
                node_keys: Some(["west".into(), "east".into()]), cross_index: [None; 2],
                original_arc_start: None, ends: [end.clone(), end], tile: None,
            });
            let lane = &mut build.lanes[0];
            for (center, start) in [(length, -0.5), (0., 0.5)] {
                for i in usize::from(center == length)..=48 {
                    let angle = std::f64::consts::PI * (start + i as f64 / 48.);
                    lane.points.push([center + 4. * angle.cos(), 8.5 + 4. * angle.sin()]);
                }
            }
            lane.end_node = [20., 4.5];
            lane.points.push(lane.end_node);
            build.lane_surfaces[0].1[1][0] = 300.;
        }
        if patch {
            let (left, right, far) = if round_trip { (-6., length as f32 + 6., 14.) } else { (0., length as f32, 5.25) };
            let a = [left,3.,3.75];
            let b = [right,3.,3.75];
            let c = [right,3.,far];
            let d = [left,3.,far];
            let surface = PavementPatch::from_drawn(&[[a,b,c],[a,c,d]]).unwrap();
            build.lane_pavement_patches.push((0,vec![Arc::new(surface)]));
        }
        net.add(build);
        let mut places = life.places.all().to_vec();
        places[1].door.pos = [10.,0.];
        places[41].door.pos = [length - 10.,0.];
        life.places = Arc::new(PlaceIndex::from_places(places));
        life.enable_cafe_life = true;
        life.enable_routines = true;
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.profile.is_unhoused = false;
        c.profile.child_id = None;
        c.dog = None;
        c.owned_car = None;
        c.home_place = 1;
        c.work_place = 41;
        c.materialized = true;
        c.held_prop = HeldPropKind::None;
        c.active_block = 0;
        c.pos = [10.,0.];
        c.leg = CitizenLeg::InsidePortal { place_id:1,place_kind:PlaceKind::Home,
            macro_dest:None,macro_progress:0. };
        c.schedule = vec![
            ScheduleBlock { start_hour:0.,place_id:1,place_kind:PlaceKind::Home,
                is_dog_walk:false,is_cashier_shift:false },
            ScheduleBlock { start_hour:8.,place_id:41,place_kind:PlaceKind::Workplace,
                is_dog_walk:false,is_cashier_shift:false },
        ];
        (net,life)
    }

    #[test]
    fn a_bicycle_owner_rides_both_ways_and_restarts_at_the_same_home_station() {
        use crate::life::{park_walk::commute, travel_choice::Mode};
        commute::round_trip(|| {
            let (net, mut life) = street_with_loop(true, true);
            commute::schedule(&mut life);
            let id = life.citizens[0].id;
            assert_eq!(life.reserve_nearby_cycle(&net, &[id]), Some(id));
            assert_eq!(life.cycle.trip.as_ref().unwrap().next.len(), 1);
            (net, life)
        }, Mode::Bike);
    }

    #[test]
    fn rejects_a_line_without_a_supported_chassis_and_wrong_modes() {
        let (net,mut life) = street(false);
        let id = life.citizens[0].id;
        assert_eq!(life.reserve_nearby_cycle(&net,&[id]),None);
        let (mut net,mut life) = street(true);
        for role in [LaneRole::Through,LaneRole::TramOnly] {
            net.lanes[0].role = role;
            assert_eq!(life.reserve_nearby_cycle(&net,&[id]),None);
        }
        net.lanes[0].role = LaneRole::BikeOnly;
        net.lanes[0].control = ControlKind::RailGate { crossing_id:1,stop_offset_m:2. };
        assert_eq!(life.reserve_nearby_cycle(&net,&[id]),None);
        assert!(life.cycle_report().is_none());
    }

    #[test]
    fn rejects_a_blocked_stand_and_a_hole_on_the_sidewalk() {
        let (mut net,mut life) = street(true);
        let id = life.citizens[0].id;
        let mut other = life.citizens[0].clone();
        other.id += 1;
        other.walker_id += 1;
        other.pos = [50.,3.6];
        other.leg = CitizenLeg::Walking {
            goal:[50.,3.6],purpose:super::super::WalkPurpose::Stroll,route:None,step_idx:0,
            footway:crate::network::NONE,arc:0.,dir:1,kerb_wait:None,crossing_leg:None,
        };
        life.citizens.push(other);
        assert_eq!(life.reserve_nearby_cycle(&net,&[id]),None);
        life.citizens.pop();
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.blocked = Some(Arc::new(|[x,z]| x>49. && (1.5..=2.).contains(&z)));
        assert_eq!(life.reserve_nearby_cycle(&net,&[id]),None);
        assert!(life.cycle_report().is_none());
    }

    #[test]
    fn claims_one_existing_owner_on_a_surveyed_directed_route() {
        let (net,mut life) = street(true);
        let c = &life.citizens[0];
        let id = c.id;
        let schedule = c.schedule.clone();
        assert_eq!(life.reserve_nearby_cycle(&net,&[id+1]),None);
        assert_eq!(life.reserve_nearby_cycle(&net,&[id+1,id,id]),Some(id));
        let r = life.cycle_report().unwrap();
        assert_eq!(r.owner,id);
        assert_eq!(r.position,[10.,3.,4.5]);
        assert_eq!(r.stands,[[10.,3.6],[50.,3.6]]);
        assert!(r.parked && !r.active);
        assert_eq!(life.citizens[0].schedule,schedule);
        assert_eq!(life.reserve_nearby_cycle(&net,&[id]),None);
        assert_eq!(life.cycle_report().unwrap().bike,r.bike);
    }

    #[test]
    fn bicycle_offer_preserves_parked_state_and_checks_both_station_links() {
        use crate::life::travel_choice::Offer;
        let (mut net, mut life) = street(true);
        let id = life.citizens[0].id;
        assert_eq!(life.reserve_nearby_cycle(&net, &[id]), Some(id));
        assert!(matches!(life.bicycle_offer(&net, 0, 41), Offer::Rejected(_)));
        life.citizens[0].active_block = 1;
        let before = life.cycle_report().unwrap();
        let Offer::Verified(offer) = life.bicycle_offer(&net, 0, 41) else { panic!("missing bicycle") };
        assert!((offer.ride_m - 40.).abs() < 1e-6);
        assert!((offer.access_m - 7.2).abs() < 1e-6);
        life.citizens[0].held_prop = HeldPropKind::GroceryBag;
        assert!(matches!(life.bicycle_offer(&net, 0, 41), Offer::Rejected("no_secure_cargo")));
        life.citizens[0].held_prop = HeldPropKind::None;
        let mut map = WalkMap::default();
        map.sidewalk = net.walk_map.as_ref().unwrap().sidewalk.clone();
        map.pavement = map.sidewalk.clone();
        map.elevation = Some(Arc::new(|_| 3.));
        map.blocked = Some(Arc::new(|[x,z]| x > 49. && (1.5..=2.).contains(&z)));
        net.walk_map = Some(Arc::new(map));
        assert!(matches!(life.bicycle_offer(&net, 0, 41), Offer::Rejected("unsupported_station_link")));
        assert_eq!(life.cycle_report().unwrap(), before);
        assert_eq!(life.citizens[0].pos, [10.,0.]);
        assert_eq!(life.stats.trips_started, 0);
    }

    #[test]
    fn a_lost_destination_link_keeps_the_rider_inside_and_bike_parked() {
        let (mut net, mut life) = street(true);
        let id = life.citizens[0].id;
        assert_eq!(life.reserve_nearby_cycle(&net, &[id]), Some(id));
        let before = life.cycle_report().unwrap();
        // A new district surface can invalidate only the far station link.
        let mut map = WalkMap::default();
        map.sidewalk = net.walk_map.as_ref().unwrap().sidewalk.clone();
        map.pavement = map.sidewalk.clone();
        map.elevation = Some(Arc::new(|_| 3.));
        map.blocked = Some(Arc::new(|[x,z]| x > 49. && (1.5..=2.).contains(&z)));
        net.walk_map = Some(Arc::new(map));
        life.step(&net, &crate::vehicles::Fleet::default(), [30.,0.], 8., 28800., 1./60., &[]);
        let after = life.cycle_report().unwrap();
        assert_eq!(after.blocked, Some("unsupported_station_link"));
        assert_eq!(after.position, before.position);
        assert!(after.parked && !after.active);
        assert!(matches!(life.citizens[0].leg, CitizenLeg::InsidePortal {
            place_id: 1, macro_dest: None, ..
        }));
        assert_eq!(life.citizens[0].pos, [10.,0.]);
    }

    #[test]
    fn a_selected_route_reaches_the_scheduled_workplace_before_releasing_the_owner() {
        let (net,mut life) = street(true);
        let id = life.citizens[0].id;
        assert_eq!(life.reserve_nearby_cycle(&net,&[id]),Some(id));
        let bike = life.cycle_report().unwrap().bike;
        let traffic = crate::vehicles::Fleet::default();
        let mut rode = false;
        for tick in 0..3600 {
            let s = 8.*3600. + tick as f64/60.;
            life.step(&net,&traffic,[30.,0.],s/3600.,s,1./60.,&[]);
            let report = life.cycle_report().unwrap();
            assert_eq!(report.bike,bike);
            rode |= report.riding;
            if matches!(life.citizens[0].leg,CitizenLeg::InsidePortal {
                place_id:41,macro_dest:None,.. }) { break; }
        }
        let r = life.cycle_report().unwrap();
        assert!(rode && r.parked && !r.active, "rode={rode}, cycle={r:?}, feet={:?}", life.citizens[0].pos);
        assert_eq!(r.phase,"parked_work");
        assert_eq!(r.completed,1);
        assert!((r.arc-50.).abs() < 0.015);
        assert!(matches!(life.citizens[0].leg,CitizenLeg::InsidePortal {
            place_id:41,macro_dest:None,.. }));
    }
}
