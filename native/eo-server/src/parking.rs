//! Shared parking checks for the local starter and authoritative travel.
//! Both use the drawn resident cars, including their tilt and full body height.
use eo_player::{vehicle::VehicleSpec, world::{CollisionWorld, layer}};
use eo_props::{PropsWorld, parking::{self, LegalStall}, parking_rules::{quads_overlap, vehicle_footprint}};
use eo_sim::stalls::ParkedStart;
use glam::{DQuat, DVec3};

pub(crate) mod arrival;

/// An authored parking surface may replace the generic parked cars on its site.
pub trait ParkingSite {
    fn parked_vehicles(&self) -> Vec<eo_props::ParkedCar>;
    fn slab_y_world(&self, x: f64, z: f64) -> f64;
}

/// Front axle z (`> 0`), rear axle z (`< 0`), and half track width (`> 0`) in world
/// metres for a parked vehicle's `VehicleSpec` (falling back to typical sedan spacing).
pub fn parked_wheel_footprint(spec: Option<&eo_props::data::VehicleSpec>, scale: f64) -> (f64, f64, f64) {
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    if let Some(s) = spec {
        let half_base = if s.length.is_finite() && s.length > 1.0 { 0.30 * s.length } else { 1.4 };
        let half_track = if s.width.is_finite() && s.width > 0.8 { 0.42 * s.width } else { 0.78 };
        (half_base * scale, -half_base * scale, half_track * scale)
    } else {
        (1.4 * scale, -1.4 * scale, 0.78 * scale)
    }
}

/// Ground a parked vehicle onto the sloped carriageway beneath its four wheels, returning
/// `(datum_y, rot)` where `rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch) * Quat::from_rotation_z(roll)`
/// matches `eo_agents`' body frame (`+Y` up, `+Z` nose, `+X` left, tyres touching `y = 0`).
///
/// Only carriageway samples (`carriageway_near`) within a continuous grade bound are used
/// so a wheel close to a curb never steps up onto the raised sidewalk and tips the car.
pub fn parked_car_pose(
    x: f64,
    ref_y: f64,
    z: f64,
    yaw: f64,
    z_front: f64,
    z_rear: f64,
    half_track: f64,
    carriageway_at: impl Fn(f64, f64, f64) -> Option<f64>,
) -> (f64, glam::Quat) {
    const MAX_PITCH_RAD: f64 = 0.45; // ~26 deg (covers SF's steepest hills)
    const MAX_ROLL_RAD: f64 = 0.22; // ~12.6 deg (covers steep cross-streets & crown)
    let wheelbase = (z_front - z_rear).max(0.5);
    let track = (2.0 * half_track).max(0.4);
    let (sy, cy) = yaw.sin_cos();
    // Body +Z (nose) -> (sin yaw, cos yaw); body +X (left) -> (cos yaw, -sin yaw).
    let fwd = [sy, cy];
    let left = [cy, -sy];

    let max_dh = (wheelbase * 0.55 + 0.20).max(0.5);
    let sample = |px: f64, pz: f64, near_y: f64| -> Option<f64> {
        carriageway_at(px, pz, near_y).filter(|&h| h.is_finite() && (h - near_y).abs() <= max_dh)
    };

    let y_mid = sample(x, z, ref_y).unwrap_or(ref_y);

    // Front and rear axle centerline heights on the carriageway.
    let (fx, fz) = (x + fwd[0] * z_front, z + fwd[1] * z_front);
    let (rx, rz) = (x + fwd[0] * z_rear, z + fwd[1] * z_rear);
    let y_fc = sample(fx, fz, y_mid);
    let y_rc = sample(rx, rz, y_mid);

    // Four wheel contact patch samples (left = +X, right = -X).
    let y_fl = sample(fx + left[0] * half_track, fz + left[1] * half_track, y_fc.unwrap_or(y_mid));
    let y_fr = sample(fx - left[0] * half_track, fz - left[1] * half_track, y_fc.unwrap_or(y_mid));
    let y_rl = sample(rx + left[0] * half_track, rz + left[1] * half_track, y_rc.unwrap_or(y_mid));
    let y_rr = sample(rx - left[0] * half_track, rz - left[1] * half_track, y_rc.unwrap_or(y_mid));

    // Axle heights: prefer mean of both wheels when both lie on the carriageway, else centerline
    // (never average an asymmetric single wheel onto an axle without cross-slope cancellation).
    let axle_y = |yl: Option<f64>, yr: Option<f64>, yc: Option<f64>| -> Option<f64> {
        match (yl, yr, yc) {
            (Some(a), Some(b), _) => Some(0.5 * (a + b)),
            (_, _, Some(c)) => Some(c),
            (Some(a), None, None) => Some(a),
            (None, Some(b), None) => Some(b),
            (None, None, None) => None,
        }
    };
    let y_front = axle_y(y_fl, y_fr, y_fc);
    let y_rear = axle_y(y_rl, y_rr, y_rc);

    let (y_datum, pitch) = match (y_front, y_rear) {
        (Some(yf), Some(yr)) => {
            let p = ((yf - yr) / wheelbase).atan().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            // Exact height of the front-rear axle line at local z = 0.
            let y0 = (yr * z_front - yf * z_rear) / wheelbase;
            (y0, p)
        }
        (Some(yf), None) => {
            let p = ((yf - y_mid) / z_front.abs().max(0.25)).atan().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            (y_mid, p)
        }
        (None, Some(yr)) => {
            let p = ((y_mid - yr) / z_rear.abs().max(0.25)).atan().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            (y_mid, p)
        }
        (None, None) => (y_mid, 0.0),
    };

    // Lateral cross-slope (positive roll lifts local +X / left side).
    // When both left & right wheels on an axle are on the carriageway, use their full-track delta;
    // if the curb-side wheels step off the carriageway onto the kerb, derive cross-slope cleanly
    // from the street-side wheel relative to the carriageway centerline.
    let mut lat_slope_sum = 0.0;
    let mut lat_count = 0.0;
    for (yl, yr, yc) in [(y_fl, y_fr, y_fc), (y_rl, y_rr, y_rc)] {
        match (yl, yr, yc) {
            (Some(a), Some(b), _) => {
                lat_slope_sum += (a - b) / track;
                lat_count += 1.0;
            }
            (Some(a), None, Some(c)) => {
                lat_slope_sum += (a - c) / half_track;
                lat_count += 1.0;
            }
            (None, Some(b), Some(c)) => {
                lat_slope_sum += (c - b) / half_track;
                lat_count += 1.0;
            }
            _ => {}
        }
    }
    let roll = if lat_count > 0.0 {
        let slope = lat_slope_sum / lat_count;
        (slope / pitch.cos().max(0.5)).atan().clamp(-MAX_ROLL_RAD, MAX_ROLL_RAD)
    } else {
        0.0
    };

    let rot = glam::Quat::from_rotation_y(yaw as f32)
        * glam::Quat::from_rotation_x(-pitch as f32)
        * glam::Quat::from_rotation_z(roll as f32);
    (y_datum, rot)
}

fn excluded(exclusions: &[[[f64; 2]; 4]], pos: [f64; 3]) -> bool {
    eo_sim::stalls::is_fillmore_geary_no_parking([pos[0],pos[2]])
        || exclusions.iter().any(|ring| eo_street::point_in_ring(pos[0],pos[2],ring))
}

const CLEARANCE_M: f64 = 0.05;

pub struct Footprint {
    pub area: ParkedStart,
    low: f64,
    high: f64,
}

// Project the complete tilted body, including its height, onto the
// ground frame. Keep a small clearance at each projected edge.
pub fn bounds(datum: DVec3, rot: DQuat, length: f64, width: f64, height: f64) -> Option<Footprint> {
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
                 station: Option<&dyn ParkingSite>) -> Option<Footprint> {
    let spec = map.js.spec(&car.spec)?;
    let (zf,zr,ht) = parked_wheel_footprint(if station.is_some() { None } else { Some(spec) },1.);
    let (y,rot) = parked_car_pose(car.pos[0],car.pos[1],car.pos[2],car.yaw,zf,zr,ht,
        |x,z,ref_y| station.map_or_else(|| map.street.carriageway_near(x,z,ref_y), |gs| Some(gs.slab_y_world(x,z))));
    let datum = DVec3::new(car.pos[0] as f32 as f64,y as f32 as f64,car.pos[2] as f32 as f64);
    let mut p = bounds(datum,DQuat::from_xyzw(rot.x as f64,rot.y as f64,rot.z as f64,rot.w as f64),spec.length,spec.width,spec.height)?;
    p.area.stall_id = Some(car.stall_id);
    Some(p)
}

pub struct ParkingSources<'a> {
    pub map: &'a PropsWorld,
    exclusions: &'a [[[f64;2];4]],
    station_cars: Vec<Footprint>,
    online: bool,
    reach: f64,
}

impl<'a> ParkingSources<'a> {
    pub fn new(map: &'a PropsWorld, exclusions: &'a [[[f64;2];4]], station: Option<&dyn ParkingSite>) -> Option<Self> {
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
        Some(Self { map,exclusions,station_cars,reach,online: false })
    }

    fn online(map: &'a PropsWorld) -> Option<Self> {
        Some(Self { online: true, ..Self::new(map, &[], None)? })
    }

    pub fn occupied(&self, pose: &Footprint) -> Option<bool> {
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
                let residents = if self.online { eo_props::lots::resident_cars } else { eo_props::lots::plan_tile };
                for car in residents(self.map,(tx,tz)) {
                    if check(&car)? { return Some(true); }
                }
            }
        }
        known_kerb.then_some(false)
    }
}

pub fn support(world: &CollisionWorld, spec: &VehicleSpec, feet: DVec3, stall: &LegalStall) -> Option<(DVec3,Footprint)> {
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

impl ParkingSources<'_> {
    /// Require a clear projected body at the chosen level. A marked lot has
    /// no kerb entry, but still has to clear people, crossings and decks.
    pub fn clear_for(&self, bounds: &Footprint, pos: [f64; 3], entry: Option<u32>,
                     feet: DVec3, height: f64) -> bool {
        let map = self.map;
        let car = &bounds.area;
        let corners = vehicle_footprint(car.length,car.width,car.pos[0],car.pos[1],car.heading,0.);
        let rules = parking::rules(map);
        let diameter = 2.*eo_player::tuning::capsule::RADIUS_M;
        if excluded(self.exclusions,pos)
            || self.exclusions.iter().any(|ring| quads_overlap(ring,&corners))
            || corners.iter().any(|&p| eo_sim::stalls::is_fillmore_geary_no_parking(p))
            || car.intersects([feet.x,feet.z],car.heading,diameter,diameter)
            || entry.is_some_and(|i| rules.laps_other_street(&corners,i as usize)
                || rules.footprint_reason(&corners,i as usize).is_some())
            || rules.on_mapped_crossing(&corners,car.heading)
            || rules.structure_reason(map,&corners,height).is_some()
            || self.occupied(bounds) != Some(false)
        {
            return false;
        }
        true
    }
}
