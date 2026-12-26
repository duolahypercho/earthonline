//! A car boxed in by others, as play runs it: the crash record, folding cars, a parked car that
//! is a body when struck. It must be able to work its way out.
use super::*;
use eo_player::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
use eo_player::traffic_contact::{ContactTraffic, TrafficTarget};

pub(super) struct Play;

impl Play {
    pub(super) fn on() -> Self {
        eo_player::damage::set_car_damage(true);
        settings::set_crash_crumple(true);
        settings::set_crash_drive(true);
        settings::set_own_drive(true);
        settings::set_tyre_slip(true);
        settings::set_drive_feel(true);
        Self
    }
}

impl Drop for Play {
    fn drop(&mut self) {
        eo_player::damage::set_car_damage(false);
    }
}

struct Box_ {
    world: CollisionWorld,
    player: Player,
    scripted: TrafficBodies,
    others: Vec<TrafficTarget>,
}

fn parked(id: u64, x: f32, z: f32, parked: bool) -> TrafficTarget {
    TrafficTarget {
        model: TrafficModel::Road(VehicleModel::Sedan),
        speed: 0.0,
        parked,
        pose: TrafficPose { id, datum: [x, 0.0, z], yaw: 0.0, pitch: 0.0, chassis: TrafficChassis::Class { length: 4.85, width: 1.84 } },
    }
}

impl Box_ {
    /// The player's sedan at z = 0 with a car `gap` m before and behind it (two each way, as
    /// in a row of parked cars).
    fn row(gap: f32, is_parked: bool) -> Self {
        let mut world = CollisionWorld::new(Arc::new(Paved), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 120.0);
        world.contact_traffic.set_parked_knock(true);
        world.damage.set_mode(eo_player::damage::DamageMode::Record);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.vehicles.push(Vehicle::spawn(&mut world, TrafficModel::Road(VehicleModel::Sedan).reference(), DVec3::ZERO, 0.0));
        player.enter_vehicle(0);
        let step = 4.85 + gap;
        let others = vec![parked(1, 0.0, step, is_parked), parked(2, 0.0, -step, is_parked)];
        let mut this = Self { world, player, scripted: TrafficBodies::default(), others };
        for _ in 0..90 {
            this.step(StepInput { brake: 0.4, ..Default::default() });
        }
        this
    }

    fn step(&mut self, input: StepInput) {
        ContactTraffic::sync(&mut self.world, &mut self.scripted, self.player.position_now(), 0.0, WeatherPhysics::default(), self.others.iter().copied());
        self.player.fixed_step(&mut self.world, &input);
    }

    fn z(&self) -> f64 {
        self.player.vehicles[0].datum(&self.world).z
    }

    /// Forward, then back, as a driver rocking out: the span of z the car covered, m.
    fn rock(&mut self, turns: usize, seconds: f64) -> f64 {
        let (mut lo, mut hi) = (self.z(), self.z());
        for turn in 0..turns {
            for _ in 0..(seconds * 60.0) as usize {
                let ahead = turn % 2 == 0;
                self.step(StepInput { keyboard_forward: ahead, keyboard_reverse: !ahead, ..Default::default() });
                lo = lo.min(self.z());
                hi = hi.max(self.z());
            }
            println!(
                "  turn {turn}: z {:.2}, {:.2} m/s, gear {}, crash {:?}",
                self.z(),
                self.player.vehicles[0].forward_speed(&self.world),
                self.player.vehicles[0].telemetry(&self.world).gear,
                self.player.vehicles[0].crash(),
            );
        }
        hi - lo
    }
}

#[test]
fn a_boxed_in_car_works_its_way_out() {
    let _lock = settings_lock();
    let _play = Play::on();
    for (gap, is_parked) in [(0.05_f32, true), (0.3, true), (0.3, false)] {
        let mut b = Box_::row(gap, is_parked);
        println!("gap {gap} m, parked {is_parked}: start z {:.2}", b.z());
        let span = b.rock(6, 2.5);
        println!("  covered {span:.2} m");
        assert!(span > 1.0, "gap {gap}, parked {is_parked}: {span:.2} m");
    }
}

/// Cars put down into one another, a queue after a crash, and one across the nose: the driver
/// still gets out. (Wedged sideways at both ends the player's car cannot shove two locked cars
/// sideways; that one is not asked of it.)
#[test]
fn a_boxed_in_car_works_its_way_out_of_an_overlap_or_a_rammed_queue() {
    let _lock = settings_lock();
    let _play = Play::on();
    let queue = [(0.0, 5.15, 0.0), (0.0, -5.15, 0.0), (0.0, 10.3, 0.0), (0.0, -10.3, 0.0)];
    let cases: [(&str, &[(f32, f32, f32)], f32); 4] = [
        ("front and back overlap 0.2 m", &[(0.0, 4.65, 0.0), (0.0, -4.65, 0.0)], 0.0),
        ("front and back overlap 0.6 m", &[(0.0, 4.25, 0.0), (0.0, -4.25, 0.0)], 0.0),
        ("across the nose", &[(0.0, 3.2, std::f32::consts::FRAC_PI_2)], 0.0),
        ("rammed queue", &queue, 11.0),
    ];
    for (name, cars, ram) in cases {
        let mut b = Box_::row(30.0, true);
        b.others = cars.iter().enumerate().map(|(i, &(x, z, yaw))| {
            let mut t = parked(10 + i as u64, x, z, true);
            t.pose.yaw = yaw;
            t
        }).collect();
        for _ in 0..90 {
            b.step(StepInput { brake: 0.4, ..Default::default() });
        }
        if ram > 0.0 {
            b.world.physics.bodies[b.player.vehicles[0].body].set_linvel([0.0, 0.0, ram].into(), true);
            for _ in 0..90 {
                b.step(StepInput::default());
            }
        }
        println!("{name}: start z {:.2}", b.z());
        let span = b.rock(6, 2.5);
        println!("  covered {span:.2} m");
        assert!(span > 1.0, "{name}: {span:.2} m");
    }
}
