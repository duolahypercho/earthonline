//! Pre-spawn only. The optional starter belongs to the local player and
//! cannot be moved later when a parked tile becomes resident.
use crate::{Args, World};
use eo_player::{Player, vehicle::VehicleSpec, world::{CollisionWorld, layer}};
use eo_props::{PropsWorld, parking::{self, LegalStall}, parking_rules::{quads_overlap, vehicle_footprint}};
use eo_sim::stalls::ParkedStart;
use glam::{DQuat, DVec3};
use std::sync::{Arc, Weak};

pub(super) struct Reservation {
    slot: usize,
    body: (u32, u32),
    base_y: f64,
    area: Arc<ParkedStart>,
}

impl Reservation {
    // Preserve the identity of the spawn, without extending its lease.
    pub(super) fn weak(&self) -> (Weak<ParkedStart>, usize, (u32, u32)) {
        (Arc::downgrade(&self.area), self.slot, self.body)
    }

    pub(super) fn remains(&self, player: &Player, world: &CollisionWorld) -> bool {
        let Some(car) = player.vehicles.get(self.slot) else { return false };
        if self.body != car.body.into_raw_parts() || world.physics.bodies.get(car.body).is_none() {
            return false;
        }
        // Release on departure (also when nudged/towed). Entering while
        // stationary must not let a resident materialize in the same bay.
        let at = car.datum(world);
        bounds(at,car.pose(world).1,car.spec.length,car.spec.width,car.spec.height)
            .is_some_and(|p| (at.y-self.base_y).abs() < car.spec.height
                && self.area.intersects(p.area.pos,p.area.heading,p.area.length,p.area.width))
    }
}

fn excluded(exclusions: &[[[f64; 2]; 4]], pos: [f64; 3]) -> bool {
    eo_sim::stalls::is_fillmore_geary_no_parking([pos[0],pos[2]])
        || exclusions.iter().any(|ring| eo_street::point_in_ring(pos[0],pos[2],ring))
}

fn area(spec: &VehicleSpec, x: f64, z: f64, heading: f64) -> ParkedStart {
    ParkedStart { stall_id: None, pos: [x,z], heading, length: spec.length, width: spec.width }
}

const CLEARANCE_M: f64 = 0.05;

struct Footprint {
    area: ParkedStart,
    low: f64,
    high: f64,
}

// Project the complete tilted body, including its height, onto the
// ground frame. Keep a small clearance at each projected edge.
fn bounds(datum: DVec3, rot: DQuat, length: f64, width: f64, height: f64) -> Option<Footprint> {
    if !datum.is_finite() || !rot.is_finite() || rot.length_squared() < 0.5
        || ![length,width,height].iter().all(|v| v.is_finite() && *v > 0.) {
        return None;
    }
    let rot = rot.normalize();
    let nose = rot * DVec3::Z;
    let heading = nose.x.atan2(nose.z);
    let (s,c) = heading.sin_cos();
    let axes = [rot*DVec3::X, rot*DVec3::Y, nose];
    let half = [width/2.,height/2.,length/2.];
    let radius = |axis: DVec3| axes.iter().zip(half).map(|(a,h)| a.dot(axis).abs()*h).sum::<f64>();
    let center = datum + axes[1]*half[1];
    Some(Footprint {
        area: ParkedStart { stall_id: None, pos: [center.x,center.z], heading,
            length: 2.*(radius(DVec3::new(s,0.,c))+CLEARANCE_M),
            width: 2.*(radius(DVec3::new(c,0.,-s))+CLEARANCE_M) },
        low: center.y-radius(DVec3::Y), high: center.y+radius(DVec3::Y),
    })
}

impl Footprint {
    fn overlaps(&self, other: &Self) -> bool {
        self.area.stall_id.is_some() && self.area.stall_id == other.area.stall_id
            || (self.low < other.high && other.low < self.high &&
                self.area.intersects(other.area.pos,other.area.heading,other.area.length,other.area.width))
    }
}

fn parked_bounds(map: &PropsWorld, car: &eo_props::ParkedCar,
                 station: Option<&crate::gas_station::GasStation>) -> Option<Footprint> {
    let spec = map.js.spec(&car.spec)?;
    let (zf,zr,ht) = crate::props::parked_wheel_footprint(if station.is_some() { None } else { Some(spec) },1.);
    let (y,rot) = crate::props::parked_car_pose(car.pos[0],car.pos[1],car.pos[2],car.yaw,zf,zr,ht,
        |x,z,ref_y| station.map_or_else(|| map.street.carriageway_near(x,z,ref_y), |gs| Some(gs.slab_y_world(x,z))));
    let datum = DVec3::new(car.pos[0] as f32 as f64,y as f32 as f64,car.pos[2] as f32 as f64);
    let mut p = bounds(datum,DQuat::from_xyzw(rot.x as f64,rot.y as f64,rot.z as f64,rot.w as f64),spec.length,spec.width,spec.height)?;
    p.area.stall_id = Some(car.stall_id);
    Some(p)
}

struct ParkingSources<'a> {
    map: &'a PropsWorld,
    exclusions: &'a [[[f64;2];4]],
    station_cars: Vec<Footprint>,
    reach: f64,
}

impl<'a> ParkingSources<'a> {
    fn new(map: &'a PropsWorld, exclusions: &'a [[[f64;2];4]], station: Option<&crate::gas_station::GasStation>) -> Option<Self> {
        let mut reach = 0_f64;
        for spec in &map.js.vehicle_specs {
            if ![spec.length,spec.width,spec.height].iter().all(|v| v.is_finite() && *v > 0.) { return None; }
            reach = reach.max(spec.length.hypot(spec.width).hypot(2.*spec.height)*0.5+CLEARANCE_M);
        }
        if reach <= 0. { return None; }
        let station_cars = match station {
            Some(gs) => gs.parked_vehicles().iter().map(|c| parked_bounds(map,c,Some(gs))).collect::<Option<Vec<_>>>()?,
            None => vec![],
        };
        Some(Self { map,exclusions,station_cars,reach })
    }

    fn occupied(&self, pose: &Footprint) -> Option<bool> {
        if self.station_cars.iter().any(|c| pose.overlaps(c)) { return Some(true); }
        let rules = parking::rules(self.map);
        let p = &pose.area;
        let [x,z] = p.pos;
        // Expand by the maximum body reach, then visit every intersecting
        // block and lot tile. No dependence on the renderer's ring cap.
        let reach = self.reach + p.length.hypot(p.width)*0.5;
        let lo = [x-reach,z-reach];
        let hi = [x+reach,z+reach];
        let mut entries = Vec::new();
        for iz in (lo[1]/32.).floor() as i32..=(hi[1]/32.).floor() as i32 {
            for ix in (lo[0]/32.).floor() as i32..=(hi[0]/32.).floor() as i32 {
                entries.extend_from_slice(rules.entries_near(f64::from(ix)*32.+16.,f64::from(iz)*32.+16.));
            }
        }
        entries.sort_unstable();
        entries.dedup();
        let known_kerb = !entries.is_empty();
        let check = |car: &eo_props::ParkedCar| -> Option<bool> {
            if excluded(self.exclusions,car.pos) { return Some(false); }
            if (car.pos[0]-x).abs() > reach || (car.pos[2]-z).abs() > reach {
                return Some(p.stall_id == Some(car.stall_id));
            }
            Some(pose.overlaps(&parked_bounds(self.map,car,None)?))
        };
        for entry in entries {
            for car in parking::plan_entry(self.map,entry as usize) {
                if check(&car)? { return Some(true); }
            }
        }
        let t0 = eo_street::tile_key(lo[0],lo[1]);
        let t1 = eo_street::tile_key(hi[0],hi[1]);
        for tz in t0.1..=t1.1 {
            for tx in t0.0..=t1.0 {
                for car in eo_props::lots::plan_tile(self.map,(tx,tz)) {
                    if check(&car)? { return Some(true); }
                }
            }
        }
        known_kerb.then_some(false)
    }
}

#[cfg(test)]
fn occupied(map: &PropsWorld, pose: &ParkedStart, y: f64, height: f64, exclusions: &[[[f64;2];4]]) -> Option<bool> {
    let mut p = bounds(DVec3::new(pose.pos[0],y,pose.pos[1]),DQuat::from_rotation_y(pose.heading),pose.length,pose.width,height)?;
    p.area.stall_id = pose.stall_id;
    ParkingSources::new(map,exclusions,None)?.occupied(&p)
}

fn support(world: &CollisionWorld, spec: &VehicleSpec, feet: DVec3, stall: &LegalStall) -> Option<(DVec3,Footprint)> {
    let [x,plan_y,z] = stall.pos;
    // Match the corner checks in Vehicle::park_with_weather. Otherwise
    // a supported axle can belong to a car that physics has to freeze.
    let margin = 0.5 * spec.length.hypot(spec.width);
    if !world.is_resident(x,z) || [-margin, margin].into_iter().any(|dx|
        [-margin, margin].into_iter().any(|dz| !world.is_resident(x+dx,z+dz))) {
        return None;
    }
    let y = world.surface_beside(feet,x,z);
    let gap = spec.design_gap();
    if !y.is_finite() || (y-plan_y).abs() > gap { return None; }
    let datum = DVec3::new(x,y,z);
    let (_, rot) = spec.ground_pose(world, datum, stall.heading);
    // Check both axles on the real resident street, at the chosen level
    // and orientation. Never accept an elevation-only fallback or the top
    // of a prop as a wheel surface.
    for (axle,track) in [(spec.front_axle_z,spec.track_front), (spec.rear_axle_z,spec.track_rear)] {
        for side in [-0.5,0.5] {
            let tread = datum + rot * DVec3::new(side*track,0.,axle);
            if !world.is_resident(tread.x,tread.z) { return None; }
            let Some(hit) = world.raycast(tread + DVec3::Y*gap, DVec3::NEG_Y, 2.*gap,
                                         layer::STREET, None) else { return None };
            if hit.normal.y < eo_player::tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos()
                || (hit.point.y-tread.y).abs() > spec.suspension_free_length() - gap
            {
                return None;
            }
        }
    }
    let mut p = bounds(datum,rot,spec.length,spec.width,spec.height)?;
    p.area.stall_id = Some(stall.stall_id);
    Some((datum,p))
}

#[cfg(test)]
fn supported(world: &CollisionWorld, spec: &VehicleSpec, feet: DVec3, stall: &LegalStall) -> bool {
    support(world,spec,feet,stall).is_some()
}

fn choose(
    origin: &ParkedStart, feet: DVec3, mut choices: Vec<LegalStall>,
    mut eligible: impl FnMut(&LegalStall, &ParkedStart) -> bool,
) -> Option<(u64, ParkedStart)> {
    let distance = |s: &LegalStall| (s.pos[0]-origin.pos[0]).hypot(s.pos[2]-origin.pos[1]);
    choices.sort_unstable_by(|a,b| distance(a).total_cmp(&distance(b)).then(a.stall_id.cmp(&b.stall_id)));
    for s in choices {
        if s.static_occupied || s.width < origin.width || s.length < origin.length
            || !s.pos.iter().all(|n| n.is_finite()) || !s.heading.is_finite()
            || !s.length.is_finite() || !s.width.is_finite()
            || eo_sim::stalls::is_fillmore_geary_no_parking([s.pos[0],s.pos[2]])
        {
            continue;
        }
        let car = ParkedStart { stall_id: Some(s.stall_id), pos: [s.pos[0],s.pos[2]], heading: s.heading,
                                length: origin.length, width: origin.width };
        let diameter = 2.*eo_player::tuning::capsule::RADIUS_M;
        if !car.intersects([feet.x,feet.z],s.heading,diameter,diameter) && eligible(&s,&car) {
            return Some((s.stall_id, car));
        }
    }
    None
}

enum Decision {
    Unavailable,
    ClearOriginal,
    OccupiedNoClearStall,
    Moved { id: u64, datum: DVec3, heading: f64 },
}
impl Decision {
    fn reason(&self) -> &'static str {
        match self {
            Self::Unavailable => "survey_or_occupancy_unavailable",
            Self::ClearOriginal => "original_clear",
            Self::OccupiedNoClearStall => "occupied_no_verified_alternative",
            Self::Moved { .. } => "moved_to_verified_clear_stall",
        }
    }
}

fn replacement(world: &World, cw: &CollisionWorld, origin: &ParkedStart, feet: DVec3,
               spec: &VehicleSpec, args: &Args) -> Option<Decision> {
    let street = world.street.as_ref()?.world.clone();
    let js = Arc::new(eo_props::JsProps::load().ok()?);
    let ca = eo_data::CaStandards::load(&world.paths).ok()?;
    let std = eo_props::Standards::load(&ca).ok()?;
    // The later props loader constructs its own model-dependent furniture
    // state. Do not publish this early CPU planning map into that runtime.
    eo_props::basins::set_tree_basins(args.props2.tree_basins);
    crate::props::configure_parking_placement(args.props2);
    let map = PropsWorld::new(street, js, std).with_structures(world.structures.clone());
    parking::prepare_rules(&map).ok()?;
    map.install_furniture(&world.city.buildings).ok()?;
    let exclusions = world.gas_station.as_ref().map(|gs| {
        if args.site_driveways { gs.prop_exclusion_rings_xz() } else { vec![gs.lot_ring_xz()] }
    }).unwrap_or_default();
    let sources = ParkingSources::new(&map,&exclusions,world.gas_station.as_deref())?;
    Some(plan(&sources,cw,origin,feet,spec))
}

// Search within the existing loaded collision cut. A stall is still
// accepted only after checking each wheel's actual resident street hit.
fn parking_reach(origin: &ParkedStart, feet: DVec3) -> f64 {
    let offset = (origin.pos[0] - feet.x).hypot(origin.pos[1] - feet.z);
    (eo_player::world::LOAD_RADIUS_M - offset - 0.5 * origin.length.hypot(origin.width)).max(0.)
}

fn plan(sources: &ParkingSources<'_>, cw: &CollisionWorld, origin: &ParkedStart,
        feet: DVec3, spec: &VehicleSpec) -> Decision {
    let map = sources.map;
    let y = cw.surface_beside(feet,origin.pos[0],origin.pos[1]);
    let datum = DVec3::new(origin.pos[0],y,origin.pos[1]);
    let (_,rot) = spec.ground_pose(cw,datum,origin.heading);
    let Some(p) = bounds(datum,rot,spec.length,spec.width,spec.height) else { return Decision::Unavailable; };
    match sources.occupied(&p) {
        None => return Decision::Unavailable,
        Some(false) => return Decision::ClearOriginal,
        Some(true) => {}
    }
    let radius = parking_reach(origin, feet);
    let choices = map.legal_stalls_near(origin.pos,radius);
    let mut placement = None;
    let selected = choose(origin,feet,choices, |s,_| {
        let Some((datum,bounds)) = support(cw,spec,feet,s) else { return false; };
        let car = &bounds.area;
        let corners = vehicle_footprint(car.length,car.width,car.pos[0],car.pos[1],car.heading,0.);
        let rules = parking::rules(map);
        let diameter = 2.*eo_player::tuning::capsule::RADIUS_M;
        if excluded(sources.exclusions,s.pos)
            || sources.exclusions.iter().any(|ring| quads_overlap(ring,&corners))
            || corners.iter().any(|&p| eo_sim::stalls::is_fillmore_geary_no_parking(p))
            || car.intersects([feet.x,feet.z],car.heading,diameter,diameter)
            || rules.laps_other_street(&corners,s.entry as usize)
            || rules.footprint_reason(&corners,s.entry as usize).is_some()
            || rules.on_mapped_crossing(&corners,car.heading)
            || rules.structure_reason(map,&corners,spec.height).is_some()
            || sources.occupied(&bounds) != Some(false)
        {
            return false;
        }
        placement = Some((datum,s.heading));
        true
    });
    match (selected,placement) {
        (Some((id,_)),Some((datum,heading))) => Decision::Moved { id,datum,heading },
        _ => Decision::OccupiedNoClearStall,
    }
}

#[cfg(test)]
fn find_clear_stall(map: &PropsWorld, cw: &CollisionWorld, origin: &ParkedStart, feet: DVec3,
                   spec: &VehicleSpec, exclusions: &[[[f64;2];4]]) -> Option<(u64,ParkedStart)> {
    let sources = ParkingSources::new(map,exclusions,None)?;
    match plan(&sources,cw,origin,feet,spec) {
        Decision::Moved { id,datum,heading } => {
            let mut pose = area(spec,datum.x,datum.z,heading);
            pose.stall_id = Some(id);
            Some((id,pose))
        }
        _ => None,
    }
}

fn initial(spec: &VehicleSpec, feet: DVec3, yaw: f64) -> ParkedStart {
    area(spec, feet.x-yaw.cos()*4., feet.z+yaw.sin()*4., yaw)
}

fn spawn_decision(player: &mut Player, cw: &mut CollisionWorld, origin: &ParkedStart,
                  decision: Decision) -> Option<Reservation> {
    let (slot,stall_id) = match &decision {
        Decision::Moved { id,datum,heading } => {
            let config = player.spawn_config;
            (player.spawn_vehicle_with_config(cw,config,*datum,*heading),Some(*id))
        }
        _ => (player.spawn_vehicle(cw,origin.pos[0],origin.pos[1],origin.heading),None),
    };
    let car = player.vehicles.get(slot)?;
    let body = car.body.into_raw_parts();
    let datum = car.datum(cw);
    let Some(mut envelope) = bounds(datum,car.pose(cw).1,car.spec.length,car.spec.width,car.spec.height) else {
        eprintln!("starter parking: {}",serde_json::json!({
            "decision":decision.reason(), "slot":slot, "body":[body.0,body.1],
            "lease_unavailable":"invalid actual chassis pose"
        }));
        return None;
    };
    envelope.area.stall_id = stall_id;
    let area = Arc::new(envelope.area);
    eprintln!("starter parking: {}",serde_json::json!({
        "decision":decision.reason(), "moved":stall_id.is_some(), "stall_id":stall_id,
        "original_xz":origin.pos, "actual_datum":datum.to_array(), "actual_heading":car.yaw(cw),
        "slot":slot, "body":[body.0,body.1],
        "lease_xz":area.pos, "lease_length":area.length, "lease_width":area.width, "lease_heading":area.heading,
        "scope":"Fresh starter and source curb/lot/station occupancy; later stalls blocked while this body remains."
    }));
    Some(Reservation { slot,body,base_y:datum.y,area })
}

pub(super) fn spawn(world: &World, player: &mut Player, cw: &mut CollisionWorld,
                    feet: DVec3, yaw: f64, args: &Args) -> Option<Reservation> {
    let spec = player.spawn_config.spec();
    let origin = initial(&spec,feet,yaw);
    let decision = replacement(world,cw,&origin,player.character.feet(),&spec,args).unwrap_or(Decision::Unavailable);
    spawn_decision(player,cw,&origin,decision)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(id: u64, x: f64, z: f64) -> LegalStall {
        LegalStall {
            stall_id: id, street_key: "test".into(), entry: 0, side: 1, station: 0.,
            pos: [x,0.,z], heading: 0., length: 5., width: 2., static_occupied: false,
            corners: vehicle_footprint(5.,2.,x,z,0.,0.05),
        }
    }

    #[test]
    fn starter_parking_soma_overlap_and_nearest_verified_stall() {
        let feet = DVec3::new(1409.884431237007, 12.345974892833334, -1017.6136737525076);
        let spec = VehicleSpec::sedan();
        let origin = initial(&spec,feet,-2.8916321710600306);
        // Physical sedan upload at the first draw, not an authored parking
        // pose. The stock starter's offset puts their footprints together.
        let forward = glam::DQuat::from_xyzw(-0.005494881886988878,0.9356443881988525,0.03029627725481987,-0.35159847140312195).normalize() * DVec3::Z;
        let overlaps = |p: &ParkedStart| p.intersects(
            [1411.4412841796875,-1021.324951171875], forward.x.atan2(forward.z), spec.length,spec.width,
        );
        assert!(overlaps(&origin));
        let [x,z] = origin.pos;
        let mut occupied = slot(1,x,z+1.);
        occupied.static_occupied = true;
        let mut small = slot(2,x,z+2.);
        small.width = spec.width - 0.01;
        let player = slot(3,feet.x,feet.z);
        let blocked = slot(4,x,z-2.);
        let ungrounded = slot(5,x,z+3.);
        let mut choices = vec![occupied,small,player,blocked,ungrounded];
        let eligible = |s: &LegalStall, car: &ParkedStart| s.stall_id != 5 && !overlaps(car);
        assert!(choose(&origin,feet,choices.clone(),eligible).is_none());
        choices.extend([slot(8,x+8.,z), slot(7,x-8.,z), slot(6,x+12.,z)]);
        for _ in 0..2 {
            let (id, selected) = choose(&origin,feet,choices.clone(),eligible).unwrap();
            assert_eq!(id,7);
            assert_eq!(selected.stall_id,Some(7));
            assert_eq!((selected.pos,selected.heading),([x-8.,z],0.));
            assert_eq!((selected.length,selected.width),(spec.length,spec.width));
            assert!(!overlaps(&selected));
            choices.reverse();
        }
    }

    #[test]
    #[ignore = "loads the SF city plan and local street collision; run separately in release"]
    fn starter_parking_real_soma_plan_and_wheel_contacts() {
        let _lock = super::super::world_lock();
        // The original replay predates profile-based street fleets. Both fleets
        // must block the same starter pose and lease a supported, empty stall.
        for current in [true, false] {
            check_soma_parking(current);
        }
    }

    fn check_soma_parking(current: bool) {
        let mut raw = ["--play", "--play-look", "--quality", "high", "--no-settings-apply"]
            .map(str::to_owned).to_vec();
        if !current {
            raw.push("--no-newest-cars".to_owned());
        }
        let previous_fleet = eo_data::drive_next::on("newest-cars");
        let (args, _, profile) = super::super::parse_full(&raw).unwrap();
        assert_eq!(eo_data::drive_next::on("newest-cars"), current);

        struct RestoreParkingProfile {
            previous_fleet: bool,
            switches: Vec<(fn(bool), bool)>,
            site_driveways: Vec<eo_street::SiteDriveway>,
        }
        impl RestoreParkingProfile {
            fn set(&mut self, get: fn() -> bool, set: fn(bool), value: Option<bool>) {
                if let Some(value) = value {
                    self.switches.push((set, get()));
                    set(value);
                }
            }
        }
        impl Drop for RestoreParkingProfile {
            fn drop(&mut self) {
                for &(set, old) in self.switches.iter().rev() {
                    set(old);
                }
                eo_street::set_site_driveways(std::mem::take(&mut self.site_driveways));
                eo_data::drive_next::set("newest-cars", self.previous_fleet);
            }
        }
        let mut restore = RestoreParkingProfile {
            previous_fleet,
            switches: Vec::new(),
            site_driveways: eo_street::site_driveways(),
        };
        use eo_street::options as street;
        // Same placement-relevant fields as PlayGlobals::apply. None keeps
        // the ordinary fresh-process setting, as in play.
        restore.set(street::urban_curb_edges, street::set_urban_curb_edges, Some(args.urban_curb_edges));
        restore.set(street::lot_surface, street::set_lot_surface, profile.lot_surface);
        restore.set(street::tapers, street::set_tapers, profile.street_tapers);
        restore.set(street::bikeways, street::set_bikeways, profile.bikeways);
        restore.set(street::bike_lane_green, street::set_bike_lane_green, profile.bike_lane_green);
        restore.set(street::survey_parking, street::set_survey_parking, profile.survey_parking);
        restore.set(street::midblock, street::set_midblock, profile.midblock_crossings);
        restore.set(street::streetscape, street::set_streetscape, profile.streetscape);
        restore.set(street::auto_merge_gaps, street::set_auto_merge_gaps, profile.auto_merge_gaps);
        restore.set(street::procedural_signs, street::set_procedural_signs, profile.procedural_signs);
        restore.set(street::streetscape_traffic_laws, street::set_streetscape_traffic_laws, profile.streetscape_traffic_laws);
        restore.set(street::sidewalk_blend, street::set_sidewalk_blend, profile.sidewalk_blend);
        restore.set(street::surveyed_frontages, street::set_surveyed_frontages, profile.surveyed_frontages);
        restore.set(street::bike_separators, street::set_bike_separators, profile.bike_separators);
        restore.set(street::driveway_cuts, street::set_driveway_cuts, profile.driveway_cuts);
        restore.set(street::real_paving, street::set_real_paving, profile.real_paving);
        restore.set(street::switchback_streets, street::set_switchback_streets, profile.switchback_streets);
        restore.set(street::real_switchbacks, street::set_real_switchbacks, profile.real_switchbacks);
        restore.set(street::market_brick, street::set_market_brick, profile.market_brick);
        restore.set(eo_props::lots::lot_cars, eo_props::lots::set_lot_cars, profile.lot_cars);
        // The archived command line did not ask for marked kerb stalls.
        restore.set(street::kerb_stalls, street::set_kerb_stalls, Some(false));

        // Capture all settings changed by production props preparation.
        use eo_props::{furniture, overhead, signs, wall_meter};
        for (get, set) in [
            (furniture::surveyed_first as fn() -> bool, furniture::set_surveyed_first as fn(bool)),
            (furniture::poster_hoardings, furniture::set_poster_hoardings),
            (wall_meter::enabled, wall_meter::set_enabled),
            (overhead::lamp_standards, overhead::set_lamp_standards),
            (overhead::joint_dedupe, overhead::set_joint_dedupe),
            (overhead::one_cabinet, overhead::set_one_cabinet),
            (signs::merge_posts, signs::set_merge_posts),
            (furniture::tree_keep, furniture::set_tree_keep),
            (furniture::tree_sizes, furniture::set_tree_sizes),
            (furniture::tree_species, furniture::set_tree_species),
            (furniture::species_table, furniture::set_species_table),
            (furniture::allometry_fix, furniture::set_allometry_fix),
            (furniture::young_trees, furniture::set_young_trees),
            (furniture::tree_walk_room, furniture::set_tree_walk_room),
            (furniture::steady_far_trees, furniture::set_steady_far_trees),
        ] {
            restore.switches.push((set, get()));
        }
        restore.set(eo_props::basins::tree_basins, eo_props::basins::set_tree_basins, Some(args.props2.tree_basins));
        restore.set(eo_props::inventory_trees::enabled, eo_props::inventory_trees::set_enabled, Some(args.props2.inventory_trees));
        crate::props::configure_parking_placement(args.props2);

        // Production street plan and surveyed commercial driveway setup.
        // Use an uncached street world; no unrelated renderer/world startup.
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = Arc::new(eo_data::City::load(&paths).unwrap());
        if args.gas_station && args.site_driveways {
            let find = |id: &str| city.buildings.iter()
                .find(|b| b.id.trim_start_matches("sf-building-") == id).unwrap();
            eo_street::set_site_driveways(crate::gas_station::surveyed_driveways(
                find(crate::gas_station::CANOPY_ID), find(crate::gas_station::SHOP_ID),
                &paths.repo_root,
            ).unwrap());
        } else {
            eo_street::set_site_driveways(Vec::new());
        }
        let pending = crate::streets::spawn_plan(args.golden_gate_park && args.park_widths);
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let street_world = crate::streets::spawn(
            pending, &city, &elevation, crate::streets::WorldCache::default()
        ).join().unwrap().unwrap();
        let standards = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
        let map = eo_props::PropsWorld::new(
            street_world, Arc::new(eo_props::JsProps::load().unwrap()), standards
        );

        // The saved native play look had these source placement features.
        assert!(map.street.o.survey_parking && map.street.o.tapers
            && map.street.o.bikeways && map.street.o.lot_surface);
        assert!(eo_props::lots::lot_cars());
        assert_eq!(map.street.o.real_switchbacks, profile.real_switchbacks.unwrap_or(false));
        parking::prepare_rules(&map).unwrap();
        map.install_furniture(&city.buildings).unwrap();
        assert!(eo_props::overhead::one_cabinet());
        let ground = eo_player::street_ground::StreetGround::new(map.street.clone(),None);
        let mut cw = CollisionWorld::new(Arc::new(ground),Arc::new(eo_player::BuildingSet::empty()),1);
        let mut feet = DVec3::new(1409.884431237007,12.345974892833334,-1017.6136737525076);
        cw.load_blocking(feet,eo_player::world::LOAD_RADIUS_M);
        feet.y = cw.arrival_y(feet.x,feet.z);
        let spec = VehicleSpec::sedan();
        let origin = initial(&spec,feet,-2.8916321710600306);
        let y = cw.surface_beside(feet,origin.pos[0],origin.pos[1]);
        // A wagon and a sedan sit a few millimetres apart in this same stall.
        // Check both the stall identity and the exact rendered position.
        let (body, x, z, ground_y, vehicle_id, free_id) = if current {
            ("wagon", 1411.4892578125_f32, -1021.2415771484375_f32, 12.23401927947998_f32,
                0x41af092cecc58bc5_u64, 0xf5c4199a2923fc9f_u64)
        } else {
            ("sedan", 1411.4930419921875_f32, -1021.244873046875_f32, 12.234102249145508_f32,
                0x7679a2c5c2ef5ad3_u64, 0xe369154fcfe838a5_u64)
        };
        let matching: Vec<_> = parking::rules(&map).entries_near(origin.pos[0],origin.pos[1])
            .iter().flat_map(|&i| parking::plan_entry(&map,i as usize))
            .filter(|c| c.pos[0] as f32 == x && c.pos[2] as f32 == z)
            .collect();
        assert_eq!(matching.len(),1,"missing or duplicate SoMa parked car: {matching:?}");
        let blue = &matching[0];
        assert_eq!(blue.spec, body);
        let parked = map.js.spec(&blue.spec).unwrap();
        let (zf,zr,ht) = crate::props::parked_wheel_footprint(Some(parked), 1.);
        let (grounded,_) = crate::props::parked_car_pose(
            blue.pos[0], blue.pos[1], blue.pos[2], blue.yaw, zf, zr, ht,
            |x,z,y| map.street.carriageway_near(x,z,y),
        );
        let source = eo_agents::GpuAgent {
            pos:[blue.pos[0] as f32, grounded as f32, blue.pos[2] as f32], ..Default::default()
        };
        assert_eq!(source.pos, [x, ground_y, z]);
        assert_eq!(crate::agents::parked_id(&source), vehicle_id);
        assert_eq!(blue.stall_id, 0x2a3beafa49be6a81);
        assert!(map.plan_tile(eo_street::tile_key(blue.pos[0], blue.pos[2])).parked.iter()
            .any(|c| c.stall_id == blue.stall_id && c.pos == blue.pos));
        assert!(origin.intersects([blue.pos[0],blue.pos[2]],blue.yaw,parked.length,parked.width));
        assert_eq!(occupied(&map,&origin,y,spec.height,&[]),Some(true));
        let (id,car) = find_clear_stall(&map,&cw,&origin,feet,&spec,&[]).expect("no supported empty stall");
        assert_ne!(id,blue.stall_id);
        assert_eq!(id, free_id);
        let near = map.legal_stalls_near(origin.pos,eo_player::world::LOAD_RADIUS_M*0.5);
        assert!(near.iter().all(|s| s.static_occupied || s.width < spec.width || s.length < spec.length));
        let stall = map.legal_stalls_near(origin.pos,parking_reach(&origin,feet))
            .into_iter().find(|s| s.stall_id == id).unwrap();
        assert_eq!((car.pos,car.heading),([stall.pos[0],stall.pos[2]],stall.heading));
        assert!(!stall.static_occupied && supported(&cw,&spec,feet,&stall));
        assert_eq!(occupied(&map,&car,stall.pos[1],spec.height,&[]),Some(false));
        let sources = ParkingSources::new(&map,&[],None).unwrap();
        let mut player = Player::new(feet,origin.heading);
        let decision = plan(&sources,&cw,&origin,player.character.feet(),&spec);
        assert!(matches!(&decision,Decision::Moved { id: selected,.. } if *selected == id));
        let (validated_datum,validated_rotation) = match &decision {
            Decision::Moved { datum,heading,.. } => (*datum,spec.ground_pose(&cw,*datum,*heading).1),
            _ => unreachable!(),
        };
        let lease = spawn_decision(&mut player,&mut cw,&origin,decision).unwrap();
        let actual = &player.vehicles[lease.slot];
        let datum = actual.datum(&cw);
        assert_eq!(lease.body,actual.body.into_raw_parts());
        assert_eq!(lease.area.stall_id,Some(id));
        assert!((datum-validated_datum).length() < 0.001);
        assert!((actual.pose(&cw).1.dot(validated_rotation)).abs() > 0.999999);
        assert!((datum.x-car.pos[0]).abs() < 0.001 && (datum.z-car.pos[1]).abs() < 0.001);
        assert!(lease.remains(&player,&cw));
        assert!(support(&cw,&spec,feet,&stall).is_some());
        // The verified clear pose remains unchanged.
        assert!(matches!(plan(&sources,&cw,&car,feet,&spec),Decision::ClearOriginal));
        eprintln!("SoMa initial {:?} blocked by {blue:?}, selected {stall:?}",origin.pos);
    }

    #[test]
    fn starter_clear_origin_retains_actual_lease() {
        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat),Arc::new(eo_player::BuildingSet::empty()),1);
        cw.load_blocking(DVec3::ZERO,16.);
        let mut player = Player::new(DVec3::ZERO,0.);
        let origin = area(&player.spawn_config.spec(),4.,0.,0.);
        let lease = spawn_decision(&mut player,&mut cw,&origin,Decision::ClearOriginal).unwrap();
        let car = &player.vehicles[lease.slot];
        let (weak, slot_index, body) = lease.weak();
        assert!(Arc::ptr_eq(&weak.upgrade().unwrap(), &lease.area));
        assert_eq!((slot_index, body), (lease.slot, car.body.into_raw_parts()));
        assert_eq!(lease.area.stall_id,None);
        assert!((car.datum(&cw).x-4.).abs() < 0.001);
        assert!(lease.remains(&player,&cw));
        assert!(lease.area.intersects([4.,0.],0.,2.,2.));
        assert!(cw.is_resident(4.,0.));
        assert!(!supported(&cw,&car.spec,DVec3::ZERO,&slot(1,4.,0.)));
    }

    #[test]
    fn starter_parking_rejects_missing_street_and_releases_on_departure() {
        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1);
        let mut player = Player::new(DVec3::ZERO,0.);
        let index = player.spawn_vehicle(&mut cw,4.,0.,0.);
        let car = &player.vehicles[index];
        assert!(!supported(&cw,&car.spec,DVec3::ZERO,&slot(1,4.,0.)));
        let id = car.body;
        let mut lease = Reservation {
            slot: index, body: id.into_raw_parts(), base_y: car.datum(&cw).y,
            area: Arc::new(area(&car.spec,4.,0.,0.)),
        };
        assert!(lease.remains(&player,&cw));
        lease.slot = index + 1;
        assert!(!lease.remains(&player,&cw));
        lease.slot = index;
        player.enter_vehicle(index);
        assert!(lease.remains(&player,&cw));
        let moved = cw.physics.bodies[id].translation();
        let x = moved.x + 8.;
        let (y,z) = (moved.y,moved.z);
        cw.physics.bodies[id].set_translation([x,y,z].into(),true);
        assert!(!lease.remains(&player,&cw));
    }
}
