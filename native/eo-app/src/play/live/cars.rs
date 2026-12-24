//! The cars near the player in the live editor: what each is and what crashes did to it
//! (earth_status `player.cars`), and putting one back as it was before them (`car.repair`).
use super::*;
use crate::agents::one_car::{CarName, name};
use eo_player::damage::{DamageMode, PLAYER_KEY};
use eo_player::vehicle::Vehicle;
use eo_player::world::CollisionWorld;

/// The field that repairs cars. It changes no scene value.
pub(super) const REPAIR: &str = "car.repair";
/// The cars earth_status lists, the nearest first.
const LISTED: usize = 12;

#[derive(Default)]
pub(super) struct Cars {
    /// The player's own car first, then by distance: its crash-record key and what it is.
    near: Vec<(u64, Value)>,
    mode: DamageMode,
    damaged: usize,
    /// Repairs asked for; None: every car.
    repairs: Vec<Option<u64>>,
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
    })
}

impl Cars {
    pub fn look(&mut self, player: &eo_player::Player, cw: &CollisionWorld) {
        self.mode = cw.damage.mode();
        self.damaged = cw.damage.book.len();
        self.near.clear();
        let own = player.own_car(cw);
        for (i, car) in player.vehicles.iter().enumerate() {
            let key = PLAYER_KEY | i as u64;
            let id = if own == Some(i) { Some("player".to_owned()) } else { cw.damage.taken.iter().find(|(_, k)| **k == key).map(|(&id, _)| name(id)) };
            if let Some(id) = id {
                self.near.push((key, describe(player, cw, key, id, car, None)));
            }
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
            DamageMode::Measure => bail!("{REPAIR}: the server keeps the crash record"),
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
}
