//! The lifts' cars on a ride (eo-player lift.rs `car_state`): each lift's car and its two door panels are
//! static parts of the scene modelled at its bottom stop with the doors shut (eo-landmarks
//! `Lift::car_structures`); on a ride their vertices are rewritten in place each frame
//! (`Renderer::write_vertices`): the car where the ride has it, turned to the way its doors face, the panels
//! slid apart as far as the doors are open, and at a station the landing doors where the car stands with
//! them. After a ride the car's doors stay open a moment and close (`DWELL_S`, `CLOSE_S`); a car with landing
//! doors then stays parked behind them, one without (a tower's) goes out of sight, as it is before its first
//! ride. Between rides nothing is written.

use eo_render::scene::Vertex;
use glam::DVec3;

/// After a ride: the doors held open, then closing (INFERRED: a passenger lift's dwell and door close).
const DWELL_S: f64 = 2.0;
const CLOSE_S: f64 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    Car,
    /// a car door panel: its side (-1 left, 1 right, seen from in the car)
    Door(f64),
    /// a landing door panel: its side
    Landing(f64),
}

struct Part {
    lift: usize,
    role: Role,
    at: u32,
    rest: Vec<Vertex>,
    /// (a landing door) the floor middle of the car that stands behind it
    car: DVec3,
}

/// One lift's car as modelled: its floor's middle, the player's yaw its doors face (out of the car), whether it
/// has landing doors.
struct Rest {
    centre: DVec3,
    yaw: f64,
    landing: bool,
}

pub struct LiftVisuals {
    parts: Vec<Part>,
    rests: Vec<Rest>,
    /// Each lift's shaft: the first lift whose car stands in the same plan place (a station's three lifts share
    /// one shaft and one car: only one of them is drawn at a time).
    shaft: Vec<usize>,
    /// Where each lift's car is drawn now (None: out of sight).
    cars: Vec<Option<eo_player::lift::CarState>>,
    /// After a ride: its lift, its car as it arrived, the seconds since the ride ended.
    after: Option<(usize, eo_player::lift::CarState, f64)>,
    started: bool,
}

/// The way out of a car facing `yaw`, and its right (seen from in it).
fn frame(yaw: f64) -> (DVec3, DVec3) {
    let f = DVec3::new(yaw.sin(), 0.0, yaw.cos());
    (f, DVec3::new(-f.z, 0.0, f.x))
}

/// One lift's car at rest at its bottom stop, doors shut.
fn at_rest(r: &Rest) -> eo_player::lift::CarState {
    eo_player::lift::CarState { centre: r.centre, yaw: r.yaw, doors: 0.0, speed: 0.0 }
}

impl LiftVisuals {
    /// From the scene as built (its lift parts, `LandmarkStatic::lift_parts`) and the lifts in the world's order
    /// (eo-net `decks_of`: `AccessSet::lifts`).
    pub fn new(scene_vertices: &[Vertex], parts: &[(String, u32, u32)], lifts: &[eo_player::LiftDef]) -> Self {
        let mut rests: Vec<Rest> = lifts.iter().map(|l| Rest { centre: eo_player::lift::car_at(l, false), yaw: l.bottom_yaw, landing: false }).collect();
        let mut out = vec![];
        for (name, at, count) in parts {
            // access:<lift id>:lift-<what>[:<k>]
            let mut it = name.split(':');
            let (Some(_), Some(id), Some(what)) = (it.next(), it.next(), it.next()) else { continue };
            let Some(lift) = lifts.iter().position(|l| l.id == id) else { continue };
            let role = match what {
                "lift-car" => Role::Car,
                "lift-door-l" => Role::Door(-1.0),
                "lift-door-r" => Role::Door(1.0),
                "lift-landing-l" => Role::Landing(-1.0),
                "lift-landing-r" => Role::Landing(1.0),
                _ => continue,
            };
            let rest = scene_vertices[*at as usize..(*at + *count) as usize].to_vec();
            // a landing panel's car: back from the panel (its middle, its foot) through the shaft's face to the
            // car's floor middle (eo-landmarks: the panel stands half the car's depth and 0.09 m out, a quarter
            // of the doors' width to its side)
            let car = match role {
                Role::Landing(side) => {
                    let (mut min_x, mut max_x) = (f64::MAX, f64::MIN);
                    let (mut min_z, mut max_z) = (f64::MAX, f64::MIN);
                    let mut foot = f64::MAX;
                    for v in &rest {
                        let (x, y, z) = (v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64);
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_z = min_z.min(z);
                        max_z = max_z.max(z);
                        foot = foot.min(y);
                    }
                    let mid = if rest.is_empty() {
                        DVec3::ZERO
                    } else {
                        DVec3::new(0.5 * (min_x + max_x), 0.0, 0.5 * (min_z + max_z))
                    };
                    let (f, r) = frame(rests[lift].yaw);
                    DVec3::new(mid.x, foot, mid.z) - f * (eo_landmarks::access::CAR_DEPTH_M * 0.5 + 0.09) - r * side * eo_landmarks::access::CAR_DOOR_M * 0.25
                }
                _ => rests[lift].centre,
            };
            out.push(Part { lift, role, at: *at, rest, car });
        }
        // a lift with landing doors at its stops (a station's: a stop's doors are drawn once, by the first lift
        // that serves it) parks its car behind them
        for (i, l) in lifts.iter().enumerate() {
            let stops = [eo_player::lift::car_at(l, false), eo_player::lift::car_at(l, true)];
            rests[i].landing = out.iter().any(|p| matches!(p.role, Role::Landing(_)) && stops.iter().any(|c| (*c - p.car).length() < 0.5));
        }
        let shaft: Vec<usize> = (0..rests.len())
            .map(|i| (0..=i).find(|&j| (rests[j].centre.x - rests[i].centre.x).hypot(rests[j].centre.z - rests[i].centre.z) < 0.3).unwrap_or(i))
            .collect();
        // between rides: a shaft's car parked at its first lift's bottom stop (behind landing doors), a tower's none
        let cars = (0..rests.len()).map(|i| (shaft[i] == i && rests[i].landing).then(|| at_rest(&rests[i]))).collect();
        Self { parts: out, rests, shaft, cars, after: None, started: false }
    }

    /// The parts it moves.
    pub fn count(&self) -> usize {
        self.parts.len()
    }

    /// The frame's writes: the ride's car (`ride`: its lift and state) or the last one's after it, `dt` s since
    /// the last frame. Each part to write: its first vertex and its vertices; none when nothing moved.
    pub fn update(&mut self, ride: Option<(usize, eo_player::lift::CarState)>, dt: f64) -> Vec<(u32, Vec<Vertex>)> {
        self.update_all(ride, &[], dt)
    }

    /// Sync all live interactive station shafts (`shafts`: `(primary_lift_index, CarState)`, driven
    /// authoritatively by `eo-player` `ShaftState` including outside calls, travel, open doors, and
    /// dwell) together with an optional legacy tower lift `ride` (`landing_doors == false`).
    pub fn update_all(
        &mut self,
        ride: Option<(usize, eo_player::lift::CarState)>,
        shafts: &[(usize, eo_player::lift::CarState)],
        dt: f64,
    ) -> Vec<(u32, Vec<Vertex>)> {
        let before = self.cars.clone();
        let show = |cars: &mut Vec<Option<eo_player::lift::CarState>>, shaft: &[usize], l: usize, c: Option<eo_player::lift::CarState>| {
            // one car to a shaft: the others in it out of sight
            for m in 0..cars.len() {
                if m != l && shaft[m] == shaft[l] {
                    cars[m] = None;
                }
            }
            cars[l] = c;
        };
        // Interactive station shafts (`landing_doors == true`): always mirror live `eo-player` cab & door state.
        for &(l, c) in shafts {
            if l < self.cars.len() {
                show(&mut self.cars, &self.shaft, l, Some(c));
                if let Some((after_l, _, _)) = self.after {
                    if self.shaft.get(after_l) == self.shaft.get(l) {
                        self.after = None;
                    }
                }
            }
        }
        match (ride, self.after) {
            (Some((l, c)), _) if l < self.cars.len() => {
                show(&mut self.cars, &self.shaft, l, Some(c));
                self.after = Some((l, c, 0.0));
            }
            (None, Some((l, c, t))) if l < self.cars.len() => {
                let t = t + dt;
                if t >= DWELL_S + CLOSE_S {
                    // closed: parked behind landing doors, or out of sight
                    let parked = self.rests[l].landing.then_some(eo_player::lift::CarState { doors: 0.0, ..c });
                    show(&mut self.cars, &self.shaft, l, parked);
                    self.after = None;
                } else {
                    let x = ((t - DWELL_S) / CLOSE_S).clamp(0.0, 1.0);
                    show(&mut self.cars, &self.shaft, l, Some(eo_player::lift::CarState { doors: c.doors * (1.0 - x * x * (3.0 - 2.0 * x)), ..c }));
                    self.after = Some((l, c, t));
                }
            }
            _ => {}
        }
        // each shown car's pose and door openness for the city shader's lift finishes (eo-render lift_car.rs)
        // (`--interior-light`) each shown car is a room, for the camera
        if eo_render::room_base::asked() {
            let rooms = self.cars.iter().flatten().filter_map(|c| eo_render::room_base::lift_room([c.centre.x, c.centre.y, c.centre.z], c.yaw, c.doors));
            eo_render::room_base::set_moving("lifts", rooms.collect());
        }
        if eo_landmarks::features::lift_interior() {
            eo_render::lift_car::set_cars_open(&self.cars.iter().map(|c| c.map(|c| ([c.centre.x, c.centre.y, c.centre.z], c.yaw, c.doors))).collect::<Vec<_>>());
        }
        if self.started && self.cars == before {
            return vec![];
        }
        let first = !self.started;
        self.started = true;
        let mut writes = vec![];
        for p in &self.parts {
            let changed = first || self.cars[p.lift] != before[p.lift];
            let verts = match p.role {
                Role::Car | Role::Door(_) if changed => Some(match self.cars[p.lift] {
                    Some(c) => self.placed(p, c),
                    None => collapsed(&p.rest),
                }),
                Role::Landing(side) => {
                    // a landing's doors open with the car standing behind them
                    let open = self.cars.iter().flatten().filter(|c| (c.centre - p.car).length() < 0.5).map(|c| c.doors).fold(0.0, f64::max);
                    Some(slid(&p.rest, open, side, self.rests[p.lift].yaw))
                }
                _ => None,
            };
            if let Some(v) = verts {
                writes.push((p.at, v));
            }
        }
        writes
    }

    /// A car part where the ride has the car: turned about the modelled car's middle, moved to the ride's, a door
    /// panel slid open.
    fn placed(&self, p: &Part, c: eo_player::lift::CarState) -> Vec<Vertex> {
        let rest = &self.rests[p.lift];
        let (s, k) = (c.yaw - rest.yaw).sin_cos();
        // the player's yaw convention: forward (sin, cos) turned by d
        let rot = |x: f64, z: f64| (x * k + z * s, z * k - x * s);
        let (_, right) = frame(c.yaw);
        let slide = match p.role {
            Role::Door(side) => right * side * c.doors * eo_landmarks::access::CAR_DOOR_M * 0.5,
            _ => DVec3::ZERO,
        };
        p.rest
            .iter()
            .map(|v| {
                let (x, z) = rot(v.pos[0] as f64 - rest.centre.x, v.pos[2] as f64 - rest.centre.z);
                let pos = DVec3::new(c.centre.x + x, c.centre.y + (v.pos[1] as f64 - rest.centre.y), c.centre.z + z) + slide;
                let n = eo_assets::glb::unpack_normal(v.normal);
                let (nx, nz) = rot(n.x as f64, n.z as f64);
                let normal = eo_assets::glb::pack_normal(glam::Vec3::new(nx as f32, n.y, nz as f32)) | (v.normal & 0xff00_0000);
                Vertex { pos: [pos.x as f32, pos.y as f32, pos.z as f32], normal, ..*v }
            })
            .collect()
    }
}

/// A part's vertices all at its first: out of sight.
fn collapsed(rest: &[Vertex]) -> Vec<Vertex> {
    let p = rest.first().map(|v| v.pos).unwrap_or([0.0; 3]);
    rest.iter().map(|v| Vertex { pos: p, ..*v }).collect()
}

/// A landing door panel slid `open` (0..1) of half the doors' width to its side.
fn slid(rest: &[Vertex], open: f64, side: f64, yaw: f64) -> Vec<Vertex> {
    let (_, right) = frame(yaw);
    let d = right * side * open * eo_landmarks::access::CAR_DOOR_M * 0.5;
    rest.iter().map(|v| Vertex { pos: [v.pos[0] + d.x as f32, v.pos[1] + d.y as f32, v.pos[2] + d.z as f32], ..*v }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ridden_car_moves_with_its_ride_and_its_shaft_shows_one_car() {
        use eo_player::LiftDef;
        let def = |id: &str, top: f64| LiftDef { id: id.into(), name: "top".into(), bottom_name: "bottom".into(), bottom: DVec3::ZERO, bottom_yaw: 0.0, top: DVec3::new(0.0, top, 0.0), top_yaw: 0.0, speed: 1.0, accel: 1.0 };
        let lifts = vec![def("a", 6.0), def("b", 12.0)];
        let c = eo_player::lift::car_at(&lifts[0], false);
        let v = |p: DVec3| Vertex { pos: [p.x as f32, p.y as f32, p.z as f32], normal: 0, color: 0 };
        let tri = [v(c), v(c + DVec3::X), v(c + DVec3::Y)];
        let scene: Vec<Vertex> = tri.iter().chain(tri.iter()).copied().collect();
        let parts = vec![("access:a:lift-car".to_string(), 0, 3), ("access:b:lift-car".to_string(), 3, 3)];
        let mut lv = LiftVisuals::new(&scene, &parts, &lifts);
        // between rides a tower's cars are out of sight: each collapsed to a point
        let w = lv.update(None, 0.0);
        assert_eq!(w.len(), 2);
        assert!(w.iter().all(|(_, vs)| vs.iter().all(|x| x.pos == vs[0].pos)));
        // riding b up: its car where the ride has it, a's untouched
        let r = eo_player::lift::LiftRide { lift: 1, up: true, step: eo_player::lift::phases(&lifts[1]).close + 300 };
        let car = eo_player::lift::car_state(&lifts[1], r);
        assert!(car.centre.y > 1.0 && car.centre.y < 12.0, "mid-travel {car:?}");
        let w = lv.update(Some((1, car)), 1.0 / 60.0);
        assert_eq!(w.len(), 1, "only the ridden car is written");
        let (at, vs) = &w[0];
        assert_eq!(*at, 3);
        assert!((DVec3::new(vs[0].pos[0] as f64, vs[0].pos[1] as f64, vs[0].pos[2] as f64) - car.centre).length() < 1e-4);
        // the same frame again: nothing to write
        assert!(lv.update(Some((1, car)), 1.0 / 60.0).is_empty());
    }

    #[test]
    fn the_right_of_a_car_is_the_right_seen_from_in_it() {
        // facing north (-z, the player's yaw pi): east (+x) is to the right
        let (f, r) = frame(std::f64::consts::PI);
        assert!((f - DVec3::new(0.0, 0.0, -1.0)).length() < 1e-9 && (r - DVec3::new(1.0, 0.0, 0.0)).length() < 1e-9, "{f} {r}");
    }

    #[test]
    fn update_all_syncs_outside_calls_travel_and_landing_doors_per_floor() {
        use eo_player::LiftDef;
        let def = |id: &str, bot: f64, top: f64| LiftDef {
            id: id.into(),
            name: "top".into(),
            bottom_name: "bottom".into(),
            bottom: DVec3::new(0.0, bot, eo_player::lift::CAR_DEPTH_M * 0.5 + eo_player::lift::SILL_M),
            bottom_yaw: 0.0,
            top: DVec3::new(0.0, top, eo_player::lift::CAR_DEPTH_M * 0.5 + eo_player::lift::SILL_M),
            top_yaw: 0.0,
            speed: 1.5,
            accel: 1.0,
        };
        let lifts = vec![def("muni-conc", -9.0, -4.0), def("bart-muni", -14.0, -9.0)];
        let (f, r) = frame(0.0);
        let door_mid = |y: f64, side: f64| {
            DVec3::new(0.0, y, 0.0)
                + f * (eo_landmarks::access::CAR_DEPTH_M * 0.5 + 0.09)
                + r * side * eo_landmarks::access::CAR_DOOR_M * 0.25
        };
        let v = |p: DVec3| Vertex { pos: [p.x as f32, p.y as f32, p.z as f32], normal: 0, color: 0 };
        let mut scene = Vec::new();
        let mut parts = Vec::new();
        // Car + right car door on lift 0 (rest at y = -9.0), plus right landing door at y = -4.0 and y = -9.0.
        let mut push_part = |name: &str, p: DVec3| {
            let at = scene.len() as u32;
            scene.extend_from_slice(&[v(p), v(p + DVec3::Y), v(p + DVec3::X * 0.1)]);
            parts.push((name.to_string(), at, 3u32));
            at
        };
        let car_at = push_part("access:muni-conc:lift-car", DVec3::new(0.0, -9.0, 0.0));
        let door_at = push_part("access:muni-conc:lift-door-r", DVec3::new(0.0, -9.0, 0.77));
        let conc_land_at = push_part("access:muni-conc:lift-landing-r:0", door_mid(-4.0, 1.0));
        let muni_land_at = push_part("access:muni-conc:lift-landing-r:1", door_mid(-9.0, 1.0));

        let mut lv = LiftVisuals::new(&scene, &parts, &lifts);
        let _ = lv.update_all(None, &[(0, eo_player::lift::CarState { centre: DVec3::new(0.0, -9.0, 0.0), yaw: 0.0, doors: 0.0, speed: 0.0 })], 0.0);

        // 1. Cab travels up to Concourse (-4.0) after outside call -> doors still shut during travel.
        let mid_car = eo_player::lift::CarState { centre: DVec3::new(0.0, -6.5, 0.0), yaw: 0.0, doors: 0.0, speed: 1.5 };
        let writes = lv.update_all(None, &[(0, mid_car)], 1.0 / 60.0);
        let car_v = &writes.iter().find(|(at, _)| *at == car_at).unwrap().1;
        assert!((car_v[0].pos[1] as f64 - (-6.5)).abs() < 1e-4, "car should move smoothly during pickup travel");

        // 2. Cab arrives at Concourse (-4.0) and opens doors (doors = 1.0): Concourse landing door opens, Muni stays shut!
        let open_conc = eo_player::lift::CarState { centre: DVec3::new(0.0, -4.0, 0.0), yaw: 0.0, doors: 1.0, speed: 0.0 };
        let writes = lv.update_all(None, &[(0, open_conc)], 1.0 / 60.0);
        let door_v = &writes.iter().find(|(at, _)| *at == door_at).unwrap().1;
        let conc_v = &writes.iter().find(|(at, _)| *at == conc_land_at).unwrap().1;
        let muni_v = &writes.iter().find(|(at, _)| *at == muni_land_at).unwrap().1;
        let expected_slide = r.x * eo_landmarks::access::CAR_DOOR_M * 0.5;
        assert!((door_v[0].pos[0] as f64 - expected_slide).abs() < 1e-4, "car door must slide open");
        assert!((conc_v[0].pos[0] as f64 - (door_mid(-4.0, 1.0).x + expected_slide)).abs() < 1e-4, "Concourse landing door must slide open");
        assert!((muni_v[0].pos[0] as f64 - door_mid(-9.0, 1.0).x).abs() < 1e-4, "Muni landing door must stay shut");

        // 3. Holding doors open over 10 s (no player movement) keeps doors open and writes nothing redundant.
        assert!(lv.update_all(None, &[(0, open_conc)], 10.0).is_empty(), "steady open doors must stay open with zero redundant uploads");
    }
}
