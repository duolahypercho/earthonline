//! The cars near the player in the live editor: what each is and what crashes did to it
//! (earth_status `player.cars`), putting one back as it was before them (`car.repair`), and
//! taking cars out again (`car.remove`: those earth_activate placed, or all of the player's),
//! and putting the player on foot somewhere (`player.place`).
use super::*;
use crate::agents::one_car::{CarName, name};
use eo_player::damage::{DamageMode, PLAYER_KEY};
use eo_player::vehicle::Vehicle;
use eo_player::world::CollisionWorld;

/// The field that repairs cars. It changes no scene value.
pub(super) const REPAIR: &str = "car.repair";
/// The field that takes cars out of the game. It changes no scene value.
pub(super) const REMOVE: &str = "car.remove";
/// The field that puts the player on foot at [x, z, yaw in degrees]. It changes no scene value.
pub(super) const PLACE: &str = "player.place";
/// The cars earth_status lists, the nearest first.
const LISTED: usize = 32;

#[derive(Default)]
pub(super) struct Cars {
    /// The player's own car first, then by distance: its crash-record key and what it is.
    near: Vec<(u64, Value)>,
    mode: DamageMode,
    damaged: usize,
    /// Repairs asked for; None: every car.
    repairs: Vec<Option<u64>>,
    /// The player's cars that earth_activate placed, by index, and how many of them can go now.
    placed: Vec<usize>,
    removable: usize,
    remove: bool,
    /// How many of all the player's cars can go now, and whether all were asked.
    free: usize,
    all: bool,
    /// Where the player was asked to stand: x, z and the yaw in degrees.
    place_at: Option<[f64; 3]>,
}

fn describe(player: &eo_player::Player, cw: &CollisionWorld, key: u64, id: String, car: &Vehicle, parked: Option<bool>) -> Value {
    let damage = cw.damage.book.get(key).map(|r| {
        let crash = car.crash();
        json!({
            "scuffs": r.hits.len(), "dents": r.dents.len(),
            "deepest_dent_m": (r.dents.iter().map(|d| d.depth_m).fold(0.0, f64::max) * 100.0).round() / 100.0,
            "power_left": crash.map_or(1.0, |c| (c.power * 100.0).round() / 100.0),
            "pulls_left_deg": crash.map_or(0.0, |c| (c.pull_rad.to_degrees() * 10.0).round() / 10.0),
        })
    });
    json!({
        "car": id, "is": car.spec.car().map(|c| c.record().replacen('/', ".", 1)), "parked": parked,
        "distance_m": (car.datum(cw).distance(player.position(cw)) * 10.0).round() / 10.0, "damage": damage,
        "at": car.datum(cw).to_array().map(|v| (v * 10.0).round() / 10.0),
    })
}

impl Cars {
    pub fn look(&mut self, player: &eo_player::Player, cw: &CollisionWorld) {
        self.mode = cw.damage.mode();
        self.damaged = cw.damage.book.len();
        self.near.clear();
        self.removable = self.last_placed(player);
        self.free = Self::last_free(player);
        let own = player.own_car(cw);
        for (i, car) in player.vehicles.iter().enumerate() {
            let key = PLAYER_KEY | i as u64;
            let id = if own == Some(i) { Some("player".to_owned()) } else { cw.damage.taken.iter().find(|(_, k)| **k == key).map(|(&id, _)| name(id)) };
            // (one that was never in traffic: by its place among the player's)
            let id = id.unwrap_or_else(|| format!("own-{i}"));
            self.near.push((key, describe(player, cw, key, id, car, None)));
        }
        self.near.extend(cw.contact_traffic.bodies().map(|(id, car, _, parked)| (id, describe(player, cw, id, name(id), car, Some(parked)))));
        self.near.sort_by(|a, b| {
            let at = |v: &Value| (v["car"] != "player", v["distance_m"].as_f64().unwrap_or(f64::MAX));
            let ((x, p), (y, q)) = (at(&a.1), at(&b.1));
            x.cmp(&y).then(p.total_cmp(&q))
        });
    }

    pub fn status(&self) -> Value {
        self.near.iter().take(LISTED).map(|c| c.1.clone()).collect()
    }

    /// Ask for the repair of "player", "all" or a car's id (`preview`: only say what it would do).
    pub fn repair(&mut self, which: &Value, preview: bool) -> Result<Value> {
        match self.mode {
            DamageMode::Record => {}
            DamageMode::Off => bail!("{REPAIR}: this run keeps no crash record (--car-damage), so no car is damaged"),
            DamageMode::Measure | DamageMode::Fold => bail!("{REPAIR}: the server keeps the crash record"),
        }
        let text = which.as_str().with_context(|| format!("{REPAIR} is \"player\", \"all\" or a car's id from earth_status player.cars"))?;
        let said = if preview { "would_repair" } else { "repaired" };
        if text == "all" {
            if !preview {
                self.repairs.push(None);
            }
            return Ok(json!({said: "all", "damaged": self.damaged}));
        }
        ensure!(CarName::parse(text).is_some(), "{REPAIR}: {text:?} is not \"player\", \"all\" or a car's id");
        let (key, car) = self.near.iter().find(|(_, v)| v["car"] == text).with_context(|| format!("{REPAIR}: no such car near the player, read earth_status player.cars"))?;
        if !preview {
            self.repairs.push(Some(*key));
        }
        Ok(json!({said: car}))
    }

    /// earth_activate made the player's car `index`.
    pub fn place(&mut self, index: usize) {
        self.placed.push(index);
    }

    /// How many of the placed cars can go: an index names a car everywhere, so only those with no
    /// other car after them, and not the one the player sits in.
    fn last_placed(&self, player: &eo_player::Player) -> usize {
        let from_the_end = self.placed.iter().rev().zip((0..player.vehicles.len()).rev());
        from_the_end.take_while(|&(&i, end)| i == end && player.mode != eo_player::Mode::Driving(i)).count()
    }

    /// How many of the player's cars can go: all but the one sat in.
    fn last_free(player: &eo_player::Player) -> usize {
        let len = player.vehicles.len();
        match player.mode {
            eo_player::Mode::Driving(_) => len.saturating_sub(1),
            _ => len,
        }
    }

    /// Every car but the one sat in goes; that one becomes the only car. How many went.
    fn keep_seat(&mut self, i: usize, player: &mut eo_player::Player, cw: &mut CollisionWorld, visual: &mut crate::agents::PlayerVisual) -> usize {
        let len = player.vehicles.len();
        visual.keep_vehicle(i, len);
        let n = player.keep_only(cw, i);
        self.placed = if self.placed.contains(&i) { vec![0] } else { Vec::new() };
        (0..len).for_each(|k| eo_agents::occupants::openings::live().forget(k));
        eprintln!("live cars: {n} cars taken out from round the one sat in");
        n
    }

    /// Ask for "placed" cars or "all" to go (`preview`: only say how many would).
    pub fn remove(&mut self, which: &Value, preview: bool) -> Result<Value> {
        let said = if preview { "would_remove" } else { "removed" };
        if which == "all" {
            self.all |= !preview;
            return Ok(json!({(said): self.free}));
        }
        ensure!(which == "placed", "{REMOVE} is \"placed\" (every car that earth_activate placed) or \"all\" (every car of the player's but the one sat in)");
        ensure!(self.removable > 0, "{REMOVE}: {}", if self.placed.is_empty() { "no car was placed" } else { "the last placed car has the player in it, or the player took another car after it" });
        self.remove |= !preview;
        Ok(json!({(said): self.removable, "stay": self.placed.len() - self.removable}))
    }

    /// Take out the cars asked for, with their bodies and crash records, between two physics
    /// steps. How many went.
    pub fn take_out(&mut self, player: &mut eo_player::Player, cw: &mut CollisionWorld, visual: &mut crate::agents::PlayerVisual) -> usize {
        let (placed, all) = (std::mem::take(&mut self.remove), std::mem::take(&mut self.all));
        if all && let eo_player::Mode::Driving(i) = player.mode && player.vehicles.len() > 1 {
            return self.keep_seat(i, player, cw, visual);
        }
        let n = if all { Self::last_free(player) } else if placed { self.last_placed(player) } else { 0 };
        for _ in 0..n {
            let i = player.vehicles.len() - 1;
            if player.remove_last_vehicle(cw) {
                self.placed.retain(|&p| p != i);
                visual.forget_vehicle(i);
                eo_agents::occupants::openings::live().forget(i);
                eprintln!("live cars: car {i} taken out");
            }
        }
        n
    }

    /// Ask for the player to stand, on foot, at [x, z, yaw in degrees].
    pub fn place_player(&mut self, at: &Value, preview: bool) -> Result<Value> {
        let at: [f64; 3] = serde_json::from_value(at.clone()).with_context(|| format!("{PLACE} is [x, z, yaw in degrees]"))?;
        ensure!(at.iter().all(|v| v.is_finite()) && at[0].abs() < 1e7 && at[1].abs() < 1e7, "{PLACE}: a place on the map");
        if !preview {
            self.place_at = Some(at);
        }
        Ok(json!({(if preview { "would_place" } else { "placed" }): at}))
    }

    /// Put the player where asked, on the ground there, out of any car (which stays where it is).
    pub fn move_player(&mut self, player: &mut eo_player::Player, cw: &mut CollisionWorld) {
        let Some([x, z, yaw]) = self.place_at.take() else { return };
        cw.ensure_step_tiles(glam::DVec3::new(x, cw.ground.ground_y(x, z), z));
        cw.physics.detect_collisions(&(), &());
        let feet = glam::DVec3::new(x, cw.arrival_y(x, z), z);
        crate::fly::teleport(player, cw, feet, yaw.to_radians());
        eprintln!("live cars: player put at {feet:.2}");
    }

    /// Carry out the repairs asked for, between two physics steps.
    pub fn carry_out(&mut self, cw: &mut CollisionWorld) {
        for which in self.repairs.drain(..) {
            let book = &mut cw.damage.book;
            let keys: Vec<u64> = which.map_or_else(|| book.iter().map(|(k, _)| k).collect(), |k| vec![k]);
            for key in keys {
                if let Some(r) = book.repair(key) {
                    eprintln!("live cars: {} repaired, it had {} scuffs and {} dents", name(key), r.hits.len(), r.dents.len());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::crash_marks::Dent;
    use eo_player::damage::DamageRecord;
    use eo_player::vehicle::{VehicleConfig, VehicleModel};
    use eo_player::{BuildingSet, GroundProvider, Player};
    use glam::DVec3;
    use std::sync::Arc;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// The player's car is "player", driven or left; a repair by name takes its own record alone,
    /// "all" every one, and a preview none.
    #[test]
    fn cars_near_the_player_are_listed_and_repaired_by_name() {
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 60.0);
        let mut player = Player::new(DVec3::new(1.5, 0.0, 0.0), 0.0);
        for x in [4.0, 14.0] {
            player.spawn_vehicle_with_config(&mut cw, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::new(x, 0.0, 0.0), 0.0);
        }
        let dent = Dent { time_s: 0.0, point: DVec3::new(0.0, 0.5, 2.4), inward: DVec3::NEG_Z, energy_j: 5e4, width_m: 1.4, depth_m: 0.3, radius_m: 0.8, zone_m: 0.6 };
        for key in [PLAYER_KEY, PLAYER_KEY | 1, 0x2a] {
            cw.damage.book.put(key, DamageRecord { mass_kg: 1500.0, dents: vec![dent], rev: 1, ..Default::default() });
        }
        let mut cars = Cars::default();
        cars.look(&player, &cw);
        assert_eq!(cars.status()[1]["car"], "own-1", "a car placed, never in traffic");
        assert!(format!("{:#}", cars.repair(&json!("player"), false).unwrap_err()).contains("--car-damage"));
        cw.damage.set_mode(DamageMode::Record);
        cw.damage.taken.insert(0x77, PLAYER_KEY | 1);
        cars.look(&player, &cw);
        let list = cars.status();
        assert_eq!((&list[0]["car"], &list[0]["is"], &list[0]["damage"]["dents"], &list[1]["car"]), (&json!("player"), &json!("vehicle.sedan"), &json!(1), &json!("77")));
        for bad in [json!("2b"), json!("taxi"), json!(3), Value::Null] {
            assert!(cars.repair(&bad, false).is_err(), "{bad}");
        }
        assert_eq!(cars.repair(&json!("player"), true).unwrap()["would_repair"]["car"], "player");
        cars.carry_out(&mut cw);
        assert_eq!(cw.damage.book.len(), 3, "a preview repairs nothing");
        cars.repair(&json!("77"), false).unwrap();
        cars.carry_out(&mut cw);
        assert_eq!(cw.damage.book.iter().map(|(k, _)| k).collect::<Vec<_>>(), [0x2a, PLAYER_KEY], "the car that was 77 in traffic");
        cars.repair(&json!("all"), false).unwrap();
        cars.carry_out(&mut cw);
        assert!(cw.damage.book.is_empty());
        cars.look(&player, &cw);
        assert_eq!(cars.status()[0]["damage"], Value::Null);
    }

    /// "all" takes every car but the one sat in, with bodies and
    /// records; `player.place` puts the player on foot out of a car, which stays put.
    #[test]
    fn all_cars_go_and_the_player_is_put_where_asked() {
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 120.0);
        let mut player = Player::new(DVec3::new(1.5, 0.0, 0.0), 0.0);
        let mut visual = crate::agents::PlayerVisual::default();
        let mut cars = Cars::default();
        let empty = cw.physics.bodies.len();
        for x in [4.0, 14.0, 24.0] {
            let i = player.spawn_vehicle_with_config(&mut cw, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::new(x, 0.0, 0.0), 0.0);
            cw.damage.book.put(PLAYER_KEY | i as u64, DamageRecord { mass_kg: 1500.0, rev: 1, ..Default::default() });
        }
        player.mode = eo_player::Mode::Driving(1);
        for _ in 0..30 {
            player.fixed_step(&mut cw, &Default::default());
        }
        cars.look(&player, &cw);
        let left = player.vehicles[1].datum(&cw);
        assert!(cars.place_player(&json!([1.0]), false).is_err());
        cars.place_player(&json!([30.0, 8.0, 90.0]), false).unwrap();
        cars.move_player(&mut player, &mut cw);
        assert_eq!(player.mode, eo_player::Mode::OnFoot);
        let feet = player.position(&cw);
        assert!((feet.x - 30.0).abs() < 0.1 && (feet.z - 8.0).abs() < 0.1 && feet.y.abs() < 0.2, "{feet}");
        assert!((player.yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        assert!(player.vehicles[1].datum(&cw).distance(left) < 0.5, "the car left stays");
        player.mode = eo_player::Mode::Driving(1);
        let sat = player.vehicles[1].datum(&cw);
        visual.set_vehicle_override(1, "sedan".into(), "#112233".into());
        cars.look(&player, &cw);
        assert_eq!(cars.remove(&json!("all"), false).unwrap()["removed"], 2, "older and newer");
        assert_eq!(cars.take_out(&mut player, &mut cw, &mut visual), 2);
        assert_eq!((player.vehicles.len(), player.mode), (1, eo_player::Mode::Driving(0)));
        assert!(player.vehicles[0].datum(&cw).distance(sat) < 0.01 && visual.override_body(0) == Some("sedan"), "the car sat in stays as it was");
        let keys: Vec<u64> = cw.damage.book.iter().map(|(k, _)| k).collect();
        assert_eq!(keys, [PLAYER_KEY], "its record is car 0's");
        player.mode = eo_player::Mode::OnFoot;
        cars.look(&player, &cw);
        assert_eq!(cars.remove(&json!("all"), false).unwrap()["removed"], 1);
        assert_eq!(cars.take_out(&mut player, &mut cw, &mut visual), 1);
        assert_eq!((player.vehicles.len(), cw.physics.bodies.len(), cw.damage.book.len()), (0, empty, 0));
        cars.look(&player, &cw);
        assert_eq!(cars.remove(&json!("all"), false).unwrap()["removed"], 0, "nothing to take is not an error");
    }

    /// Placed cars go together, with their bodies, dents and paint. The player's first car stays, and
    /// so do they while the player sits in the last one or took another car after them.
    #[test]
    fn placed_cars_can_be_taken_out_again() {
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 60.0);
        let mut player = Player::new(DVec3::new(1.5, 0.0, 0.0), 0.0);
        let mut visual = crate::agents::PlayerVisual::default();
        let mut cars = Cars::default();
        let mut car = |player: &mut Player, cw: &mut CollisionWorld, x: f64| player.spawn_vehicle_with_config(cw, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::new(x, 0.0, 0.0), 0.0);
        car(&mut player, &mut cw, 4.0);
        let bodies = cw.physics.bodies.len();
        cars.look(&player, &cw);
        assert!(cars.remove(&json!("placed"), false).is_err(), "none was placed");
        for x in [14.0, 24.0] {
            let i = car(&mut player, &mut cw, x);
            visual.set_vehicle_override(i, "sedan".into(), "#112233".into());
            cw.damage.book.put(PLAYER_KEY | i as u64, DamageRecord { mass_kg: 1500.0, rev: 1, ..Default::default() });
            cars.place(i);
        }
        player.mode = eo_player::Mode::Driving(2);
        cars.look(&player, &cw);
        assert!(cars.remove(&json!("placed"), false).is_err(), "the player sits in the last one");
        player.mode = eo_player::Mode::OnFoot;
        cars.look(&player, &cw);
        assert!(cars.remove(&json!("mine"), false).is_err());
        assert_eq!(cars.remove(&json!("placed"), true).unwrap()["would_remove"], 2);
        assert_eq!(cars.take_out(&mut player, &mut cw, &mut visual), 0, "a preview takes none out");
        assert_eq!(cars.remove(&json!("placed"), false).unwrap()["removed"], 2);
        assert_eq!(cars.take_out(&mut player, &mut cw, &mut visual), 2);
        assert_eq!((player.vehicles.len(), cw.physics.bodies.len(), cw.damage.book.len()), (1, bodies, 0));
        assert!(visual.override_body(1).is_none() && visual.override_body(2).is_none());
        // a car taken from the street comes after a placed one
        let i = car(&mut player, &mut cw, 14.0);
        cars.place(i);
        car(&mut player, &mut cw, 24.0);
        cars.look(&player, &cw);
        assert!(cars.remove(&json!("placed"), false).is_err());
        player.fixed_step(&mut cw, &Default::default());
    }
}
