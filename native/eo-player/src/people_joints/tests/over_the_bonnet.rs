//! How someone goes over a car's bonnet, against tests with bodies: Paas, Östh and Davidsson,
//! "Which Pragmatic Finite Element Human Body Model Scaling Technique Can Most Accurately Predict
//! Head Impact Conditions in Pedestrian-Car Crashes?", IRCOBI 2015, IRC-15-64. A small sedan drives
//! at 40 km/h into the side of someone in mid step and brakes fully from 10 ms after the touch.
use super::*;

/// One of the tests. The ways are read off figure 5 to about 1 cm, every 10 ms from the first touch:
/// how far a point has come along the car (which drives on under it) and how high it is, m.
struct Measured {
    height: f32,
    /// Table II and the text: the head's wrap-around distance, m, and when it lands, s.
    wraps: f32,
    lands: f32,
    head: &'static [[f32; 2]],
    /// The sacrum at 50 ms and as the head lands, where it can be read.
    sacrum: Option<[[f32; 2]; 2]>,
}

const TESTS: [Measured; 4] = [
    Measured {
        height: 1.54,
        wraps: 1.70,
        lands: 0.100,
        head: &[[0.0, 1.43], [0.11, 1.43], [0.21, 1.42], [0.32, 1.41], [0.42, 1.39], [0.53, 1.37], [0.64, 1.33], [0.76, 1.27], [0.88, 1.19], [1.00, 1.10], [1.08, 0.99]],
        sacrum: Some([[0.33, 0.81], [0.35, 0.83]]),
    },
    Measured {
        height: 1.67,
        wraps: 1.92,
        lands: 0.110,
        head: &[[0.0, 1.64], [0.11, 1.64], [0.22, 1.64], [0.33, 1.63], [0.44, 1.61], [0.55, 1.58], [0.66, 1.55], [0.79, 1.49], [0.92, 1.41], [1.05, 1.33], [1.16, 1.24], [1.25, 1.15]],
        sacrum: Some([[0.44, 0.93], [0.62, 0.93]]),
    },
    Measured {
        height: 1.72,
        wraps: 2.00,
        lands: 0.120,
        head: &[[0.0, 1.60], [0.11, 1.60], [0.21, 1.60], [0.32, 1.58], [0.43, 1.56], [0.54, 1.54], [0.66, 1.51], [0.77, 1.47], [0.90, 1.41], [1.01, 1.36], [1.13, 1.31], [1.25, 1.24], [1.34, 1.16]],
        sacrum: None,
    },
    Measured {
        height: 1.79,
        wraps: 2.02,
        lands: 0.120,
        head: &[[0.0, 1.70], [0.11, 1.70], [0.22, 1.70], [0.33, 1.70], [0.44, 1.69], [0.55, 1.66], [0.66, 1.64], [0.79, 1.60], [0.92, 1.54], [1.06, 1.47], [1.19, 1.39], [1.31, 1.30], [1.41, 1.19]],
        sacrum: Some([[0.505, 0.98], [0.71, 0.98]]),
    },
];

const KMH: f32 = 40.0;
const DT: f32 = 1.0 / 60.0;

/// What one step shows, in the car's frame as figure 5 has it.
#[derive(Clone, Copy, Default)]
struct At {
    /// Since the car touched the near leg where it stood, s.
    t: f32,
    head: [f32; 2],
    chest: [f32; 2],
    pelvis: [f32; 2],
    /// How far the pelvis, the chest and the head lean towards the car, degrees.
    leans: [f32; 3],
    /// The head's distance from the car, m, and its speed against it, m/s.
    gap: f32,
    speed: f32,
    /// Where on the car the head is nearest: along it and up from the road, m.
    near: [f32; 2],
    jointed: bool,
}

impl At {
    fn between(&self, next: &Self, w: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * w;
        let two = |a: [f32; 2], b: [f32; 2]| [mix(a[0], b[0]), mix(a[1], b[1])];
        Self {
            t: mix(self.t, next.t),
            head: two(self.head, next.head),
            chest: two(self.chest, next.chest),
            pelvis: two(self.pelvis, next.pelvis),
            leans: std::array::from_fn(|k| mix(self.leans[k], next.leans[k])),
            gap: mix(self.gap, next.gap),
            speed: mix(self.speed, next.speed),
            near: two(self.near, next.near),
            jointed: next.jointed,
        }
    }
}

struct Over {
    steps: Vec<At>,
    /// As the head lands.
    lands: Option<At>,
    /// Its wrap-around distance, m.
    wraps: f32,
    /// Said of the step in which they go on joints.
    change: String,
}

/// The tape of Euro NCAP's wrap-around distance: from the road up the front, along the bonnet and
/// up the glass to a point of the car. (Its rounded front edge saves 3 cm.)
fn wrap(cabin: &Cabin, front: f32, [z, y]: [f32; 2]) -> f32 {
    let bends = [[front, 0.0], [front, cabin.nose_y], [cabin.foot[1], cabin.foot_y], [cabin.roof[1], cabin.roof_y], [cabin.roof[0], cabin.roof_y]];
    let (mut long, mut best) = (0.0, (f32::MAX, 0.0));
    for pair in bends.windows(2) {
        let ([az, ay], [bz, by]) = (pair[0], pair[1]);
        let length = (bz - az).hypot(by - ay);
        let along = (((z - az) * (bz - az) + (y - ay) * (by - ay)) / length).clamp(0.0, length);
        let off = (az + (bz - az) * along / length - z).hypot(ay + (by - ay) * along / length - y);
        if off < best.0 {
            best = (off, long + along);
        }
        long += length;
    }
    if best.1 > cabin.nose_y { best.1 - 0.03 } else { best.1 }
}

/// The tests' car, as far as the points show it where bodies come to lie on it in figure 5: a
/// bumper, a bonnet of 1.15 m from 0.62 to 0.90 m high, and glass at 30 degrees.
const HATCH: Cabin = Cabin { foot_y: 0.90, roof_y: 1.44, foot: [-2.1, 1.275, 0.815], roof: [-1.0, 0.335, 0.625], nose_y: 0.62 };

/// The fleet's sedan (as in `Scene::new`), whose bonnet is longer and higher.
const SEDAN: Cabin = Cabin { foot_y: 1.0, roof_y: 1.44, foot: [-2.1, 0.95, 0.815], roof: [-1.0, 0.44, 0.625], nose_y: 0.72 };

/// Struck at 40 km/h from the side; `later` moves the touch by as much of a step.
fn over(height: f32, cabin: Cabin, later: f32) -> Over {
    let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
    assert!(scene.player.vehicles[0].fit_cabin(&mut scene.world, cabin));
    let stands = STANDS + later * DT * KMH / 3.6;
    scene.people[0] = WalkerTarget { scale: height / 1.78, ..person(7, [0.0, 0.0, stands], SIDE) };
    let figure = Figure::of_height(height);
    let id = scene.people[0].id;
    scene.body().set_linvel(Vector::Z * KMH / 3.6, true);
    // The near leg's side as they stand.
    let leg = stands - figure.joint[LEG[0]].x - RADIUS[LEG[0]] * height;
    let capsule = stands - crate::tuning::capsule::RADIUS_M as f32 * height / 1.78;
    let front_of = |scene: &Scene| scene.world.physics.colliders[scene.player.vehicles[0].collider].compute_aabb().maxs.z;
    let (mut steps, mut change): (Vec<At>, _) = (Vec::new(), String::new());
    let mut touch: Option<f32> = None;
    let mut held = String::new();
    let mut was = front_of(&scene);
    let half = scene.player.vehicles[0].spec.length as f32 * 0.5;
    for step in 0..240 {
        let braking = touch.is_some_and(|at| step as f32 * DT - at > 0.01 - DT);
        scene.step((if braking { 1.0 } else { 0.0 }, 0.0));
        let now = (step + 1) as f32 * DT;
        let front = front_of(&scene);
        if touch.is_none() && front >= leg {
            touch = Some(now - DT * (front - leg) / (front - was));
        }
        let speed = (front - was) / DT;
        was = front;
        let physics = &scene.world.physics;
        let limp = scene.world.walking_bodies.limp(id);
        let stance = if let Some(limp) = limp {
            limp.stance(physics)
        } else {
            // (A walker has a body only near a car.)
            let there = ([0.0, 0.0, stands], Rotation::from_rotation_y(SIDE));
            let (feet, turn) = scene.world.walking_bodies.poses(physics).next().map_or(there, |(_, p)| (p.feet, Rotation::from_array(p.rotation)));
            Stance { pelvis: Vector::from_array(feet) + turn * figure.joint[PELVIS], turns: [turn; PARTS] }
        };
        if limp.is_some() && !steps.last().is_some_and(|s: &At| s.jointed) {
            change = format!(
                "on joints from {:.0} ms after the car reached the capsule, {:.0} ms after it reached the leg; the capsule before: {held}; the parts one step on: pelvis {:.1} m/s, chest {:.1}, head {:.1}",
                (now - DT - capsule_time(capsule, front, speed, now)) * 1000.0,
                (now - DT - touch.unwrap_or(now - DT)) * 1000.0,
                physics.bodies[limp.unwrap().parts[PELVIS]].linvel().z,
                physics.bodies[limp.unwrap().parts[TRUNK]].linvel().z,
                physics.bodies[limp.unwrap().parts[HEAD]].linvel().z,
            );
        }
        if let (None, Some(body)) = (limp, scene.world.walking_bodies.body_handle(id)) {
            let body = &physics.bodies[body];
            held = format!("{:.1} m/s, {:.1} rad/s, leaning {:.1} deg, {:.2} m on", body.linvel().z, body.angvel().length(), (*body.rotation() * Vector::Y).y.min(1.0).acos().to_degrees(), body.translation().z - stands);
        }
        let at = figure.places(&stance);
        // (Its centre of mass is as high as the ear: 0.935 of the height.)
        let head = at[HEAD] + stance.turns[HEAD] * Vector::Y * (0.105 * height);
        let along = |p: Vector| [front - leg - (p.z - stands), p.y];
        let lean = |part: usize| {
            let up = stance.turns[part] * Vector::Y;
            (-up.z).atan2(up.y).to_degrees()
        };
        let (mut gap, mut near, mut fast) = (f32::MAX, [0.0; 2], 0.0);
        if let Some(limp) = limp {
            let vehicle = &scene.player.vehicles[0];
            let car = &physics.colliders[vehicle.collider];
            let own = &physics.colliders[limp.colliders[HEAD]];
            if let Ok(Some(hit)) = parry::query::contact(own.position(), own.shape(), car.position(), car.shape(), 3.0) {
                let datum = Vector::from_array(vehicle.datum(&scene.world).as_vec3().to_array());
                let on = physics.bodies[vehicle.body].rotation().inverse() * (hit.point2 - datum);
                (gap, near) = (hit.dist, [on.z, on.y]);
            }
            let body = &physics.bodies[limp.parts[HEAD]];
            fast = (body.velocity_at_point(head) - physics.bodies[vehicle.body].velocity_at_point(head)).length();
        }
        steps.push(At { t: now, head: along(head), chest: along(at[HEAD]), pelvis: along(at[PELVIS]), leans: [PELVIS, TRUNK, HEAD].map(lean), gap, speed: fast, near, jointed: limp.is_some() });
        if touch.is_some_and(|at| now - at > 0.35) {
            break;
        }
    }
    let touch = touch.expect("the car reaches them");
    steps.iter_mut().for_each(|s| s.t -= touch);
    // It lands within a step: as far into it as it had to go at its speed. (Or it comes no nearer
    // than a hand's breadth, over a shoulder that lies on the bonnet.)
    let lands = (2..steps.len() - 1).find(|&k| steps[k].jointed && (steps[k].gap < 0.01 || steps[k].gap < 0.08 && steps[k + 1].gap >= steps[k].gap)).map(|k| {
        let (last, now) = (steps[k - 1], steps[k]);
        let rate = (steps[k - 2].gap - last.gap).max(0.01);
        let w = if steps[k - 2].jointed { ((last.gap - now.gap.max(0.0)) / rate).clamp(0.0, 1.0) } else { 1.0 };
        At { speed: last.speed, near: now.near, ..last.between(&now, w) }
    });
    let wraps = lands.map_or(f32::NAN, |l| wrap(&cabin, half, l.near));
    Over { steps, lands, wraps, change }
}

/// When the car reached `to`, from where it is `now`.
fn capsule_time(to: f32, front: f32, speed: f32, now: f32) -> f32 {
    now - (front - to) / speed
}

impl Over {
    fn at(&self, t: f32) -> At {
        let k = self.steps.iter().position(|s| s.t >= t).unwrap_or(self.steps.len() - 1).max(1);
        let (a, b) = (&self.steps[k - 1], &self.steps[k]);
        a.between(b, ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0))
    }
}

/// The same strike with the touch at four moments of a step, for a step is long: the car goes 0.19 m.
struct Mean {
    all: Vec<Over>,
    /// In how many of them the head lands.
    land: usize,
    /// Of those, the mean, the least and the most: when, s, the wrap-around distance over the height,
    /// the head's speed, m/s, and how far the pelvis has come along the car, m.
    when: [f32; 3],
    wraps: [f32; 3],
    speed: [f32; 3],
    pelvis: [f32; 3],
    /// Leaning at 50 ms: pelvis, chest, head, degrees.
    leans: [f32; 3],
}

fn mean(of: impl Iterator<Item = f32>) -> f32 {
    let (sum, n) = of.fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    sum / n as f32
}

fn over_at_all_moments(height: f32, cabin: Cabin) -> Mean {
    let all: Vec<Over> = [0.0, 0.25, 0.5, 0.75].into_iter().map(|later| over(height, cabin, later)).collect();
    let of = |f: &dyn Fn(&At, f32) -> f32| {
        let v: Vec<f32> = all.iter().filter_map(|o| Some(f(&o.lands?, o.wraps))).collect();
        [mean(v.iter().copied()), v.iter().copied().fold(f32::MAX, f32::min), v.iter().copied().fold(f32::MIN, f32::max)]
    };
    let (when, wraps, speed, pelvis) = (of(&|a, _| a.t), of(&|_, w| w / height), of(&|a, _| a.speed), of(&|a, _| a.pelvis[0]));
    let leans = std::array::from_fn(|k| mean(all.iter().map(|o| o.at(0.05).leans[k])));
    Mean { land: all.iter().filter(|o| o.lands.is_some()).count(), when, wraps, speed, pelvis, leans, all }
}

impl Mean {
    /// How far the waist is bent at 50 ms, degrees: the pelvis turns first, the chest stays behind.
    fn waist(&self) -> f32 {
        self.leans[0] - self.leans[1]
    }

    fn say(&self, height: f32) {
        let [pelvis, chest, head] = self.leans;
        let lands = if self.land == 0 {
            "the head does not land".into()
        } else {
            let ([t, t0, t1], [w, w0, w1]) = (self.when.map(|t| t * 1000.0), self.wraps);
            format!("the head lands in {} of 4 after {t:.0} ms ({t0:.0} to {t1:.0}) at {:.1} m/s, wrapped {w:.2} of the height ({w0:.2} to {w1:.2}), the pelvis {:.2} m along", self.land, self.speed[0], self.pelvis[0])
        };
        println!("{height:.2} m: {lands}; at 50 ms pelvis, chest and head lean {pelvis:.0}, {chest:.0} and {head:.0} deg: waist {:.0}, neck {:.0}", self.waist(), chest - head);
    }
}

/// On a front like that of the tests they bend as the bodies did: pelvis first, the chest behind it,
/// the head upright at 50 ms. The head goes the measured way to a hand's breadth, but lands 30 to 40
/// ms late and up to a tenth of the height short, for the pelvis is pushed along too early: this car
/// is flat down to the sill (theirs has a bumper that takes the shin first) and these knees do not
/// give sideways. The limits hold what is reached. (From the capsule's blow, which turned them in one
/// piece, they landed 110 ms late and 0.23 of the height short.)
#[test]
fn struck_joints_go_over_the_bonnet_as_measured() {
    for (name, cabin) in [("the tests' car", HATCH), ("the fleet's sedan", SEDAN)] {
        println!("{name}");
        for test in &TESTS {
            let m = over_at_all_moments(test.height, cabin);
            m.say(test.height);
            let ways = test.head.iter().zip(0..).map(|(there, k)| {
                let here = [0, 1].map(|c| mean(m.all.iter().map(|o| o.at(k as f32 * 0.01).head[c])));
                (here, *there)
            });
            let off = mean(ways.map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])));
            let share = test.wraps / test.height;
            println!("    the test: after {:.0} ms, {share:.2} of the height; the head is {off:.3} m from its way on the mean", test.lands * 1000.0);
            println!("    {}", m.all[0].change);
            for k in (0..test.head.len()).step_by(2) {
                let of = |f: &dyn Fn(&At) -> f32| mean(m.all.iter().map(|o| f(&o.at(k as f32 * 0.01))));
                println!(
                    "    {:3} ms: head [{:.2}, {:.2}], there {:.2?}; chest [{:.2}, {:.2}], pelvis [{:.2}, {:.2}], leaning [{:.0}, {:.0}, {:.0}]",
                    k * 10,
                    of(&|a| a.head[0]),
                    of(&|a| a.head[1]),
                    test.head[k],
                    of(&|a| a.chest[0]),
                    of(&|a| a.chest[1]),
                    of(&|a| a.pelvis[0]),
                    of(&|a| a.pelvis[1]),
                    of(&|a| a.leans[0]),
                    of(&|a| a.leans[1]),
                    of(&|a| a.leans[2])
                );
            }
            if let Some([half, end]) = test.sacrum {
                let here = [0, 1].map(|c| mean(m.all.iter().map(|o| o.at(0.05).pelvis[c])));
                println!("    the pelvis at 50 ms {here:.2?}, there {half:.2?}; as the head lands {:.2} m along, there {:.2}", m.pelvis[0], end[0]);
            }
            assert!(off < 0.12, "{name}, {} m: the head is {off} m from the measured way", test.height);
            assert!(m.leans[2] < 20.0, "{name}, {} m: the head leans {:?} at 50 ms", test.height, m.leans);
            if cabin.nose_y == HATCH.nose_y {
                assert!(m.land == 4 && (m.when[0] - test.lands).abs() < 0.05, "{} m: lands in {} after {:?} s", test.height, m.land, m.when);
                assert!((m.wraps[0] - share).abs() < 0.13, "{} m: wrapped {:?} of the height, there {share}", test.height, m.wraps);
                assert!(m.leans[0] > m.leans[1] && m.leans[1] > m.leans[2], "{} m: leans {:?} at 50 ms", test.height, m.leans);
            }
        }
    }
}

/// By how much the front's shape matters, for someone of 1.72 m: the higher its edge, the higher on
/// the thigh it takes them, the more the chest goes with the pelvis; the longer the bonnet, the later
/// the head finds something to land on.
#[test]
fn struck_joints_over_other_bonnets() {
    let of = |nose_y: f32, long: f32| {
        let foot = 2.425 - long;
        let cabin = Cabin { nose_y, foot: [-2.1, foot, 0.815], roof: [-1.0, foot - 0.51, 0.625], ..SEDAN };
        print!("a front edge {nose_y} m high and {long} m of bonnet, ");
        let m = over_at_all_moments(1.72, cabin);
        m.say(1.72);
        m
    };
    let [low, own, high] = [0.62, 0.72, 0.82].map(|nose_y| of(nose_y, 1.475).waist());
    assert!(low > own + 5.0 && own > high + 5.0, "the waist bends {low}, {own} and {high} deg");
    let [short, long] = [1.0, 1.7].map(|long| of(0.72, long).when[0]);
    assert!(long > short + 0.01, "the head lands after {short} and {long} s");
}
