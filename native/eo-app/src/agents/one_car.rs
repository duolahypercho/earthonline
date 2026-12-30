//! One car's own dirt and age: the live settings `car/wear.dirt` and `car/wear.age` (eo-data
//! `scoped`) set at `object/car/player`, the player's car (`Player::own_car`), or at
//! `object/car/<id>`, a car near the player (earth_status `player.cars` has the ids; a parked
//! car's is made from its place, so it stays the same from run to run). Such a car has its own row in the
//! wear table (eo-render car_age.rs), and its instance says which. Without such an edit nothing
//! is read, copied or written.
use eo_agents::GpuAgent;
use eo_agents::library::Library;
use eo_assets::material_live::{LiveRecords, scoped_revision};
use eo_player::damage::{CarDamage, PLAYER_KEY, WORLD_KEY};
use eo_render::car_age::{OWN, OwnWear, Shown};
use std::collections::BTreeMap;

const OBJECT: &str = "car/";

/// Which car an edit or a repair is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CarName {
    Player,
    /// Its id in traffic or, parked, from its place.
    Id(u64),
}

impl CarName {
    pub fn parse(text: &str) -> Option<Self> {
        if text == "player" {
            return Some(Self::Player);
        }
        let hex = !text.is_empty() && text.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
        u64::from_str_radix(text, 16).ok().filter(|&id| hex && id != WORLD_KEY && id >> 61 != PLAYER_KEY >> 61).map(Self::Id)
    }

    /// The car's key in the crash record: a traffic car the player took is the player's now.
    pub fn key(self, player: Option<u64>, taken: &BTreeMap<u64, u64>) -> Option<u64> {
        match self {
            Self::Player => player,
            Self::Id(id) => Some(taken.get(&id).copied().unwrap_or(id)),
        }
    }
}

/// The name the car with key `key` is edited by.
pub(crate) fn name(key: u64) -> String {
    format!("{key:x}")
}

/// Refuse a car setting at an object that is no car. Other settings pass.
pub(crate) fn check(scope: &str, setting: &str) -> anyhow::Result<()> {
    let Some(object) = scope.strip_prefix("object/").filter(|_| setting.starts_with("car/")) else { return Ok(()) };
    anyhow::ensure!(
        object.strip_prefix(OBJECT).and_then(CarName::parse).is_some(),
        "{scope}: one car is object/car/player or object/car/<id>, an id from earth_status player.cars"
    );
    Ok(())
}

fn edits(s: &LiveRecords) -> anyhow::Result<Vec<(CarName, Shown)>> {
    let mut out = vec![];
    for (scope, e) in &s.layer().at {
        let Some(object) = scope.strip_prefix("object/") else { continue };
        let Some(car) = object.strip_prefix(OBJECT).and_then(CarName::parse) else { continue };
        if e.values.keys().any(|k| k.starts_with(eo_render::car_age::RECORD)) {
            out.push((car, Shown::at(s, Some(object))?));
        }
    }
    out.sort_by_key(|(car, _)| *car); // (the player's first: it wins over the same car's id)
    out.truncate(OWN);
    Ok(out)
}

#[derive(Default)]
pub(super) struct OneCar {
    seen: u64,
    edits: Vec<(CarName, Shown)>,
    optics: BTreeMap<CarName, String>,
    by_key: BTreeMap<u64, Vec<String>>,
    remap: bool,
    /// The player's car's key, and the traffic cars the player took.
    player: Option<u64>,
    taken: BTreeMap<u64, u64>,
    /// Each edit's car as last drawn. Out of view it keeps its place in the table.
    rows: Vec<OwnWear>,
    drawn: Vec<GpuAgent>,
}

impl OneCar {
    pub fn publish(&mut self, player: Option<usize>, damage: &CarDamage) {
        let player = player.map(|i| PLAYER_KEY | i as u64);
        self.remap |= self.player != player || self.taken != damage.taken;
        self.player = player;
        if self.taken != damage.taken {
            self.taken.clone_from(&damage.taken);
        }
    }

    /// The keys of the cars with an edit, read again when an edit changed; empty without one.
    pub fn watch(&mut self, watched: &mut Vec<u64>) {
        let now = scoped_revision();
        if self.seen != now {
            self.seen = now;
            self.remap = true;
            self.optics.clear();
            let read = crate::scoped_settings::store().and_then(|s| {
                if eo_render::surface_optics::enabled() {
                    for (scope, e) in &s.layer().at {
                        if !e.values.keys().any(|k| eo_data::optics::relevant(k)) { continue }
                        if let Some((id, _)) = scope.strip_prefix("object/car/").and_then(|id| id.split_once('/'))
                            && let Some(car) = CarName::parse(id)
                        {
                            self.optics.entry(car).or_insert_with(|| id.to_owned());
                        }
                    }
                    eo_render::surface_optics::visible_cars(Vec::new());
                }
                edits(&s)
            });
            self.edits = read.inspect_err(|e| eprintln!("one car's wear: {e:#}")).unwrap_or_default();
            self.rows.clear();
        }
        if !self.remap { return }
        self.remap = false;
        self.by_key.clear();
        for (car, id) in &self.optics {
            if let Some(key) = car.key(self.player, &self.taken) {
                self.by_key.entry(key).or_default().push(id.clone());
            }
        }
        watched.clear();
        watched.extend(self.by_key.keys().copied());
        watched.extend(self.edits.iter().filter_map(|(car,_)| car.key(self.player, &self.taken)));
        watched.sort_unstable();
        watched.dedup();
    }

    /// `list` with the edited cars among `found` (key and place in it) marked, and the table's rows
    /// for them; None without an edit.
    pub fn mark(&mut self, list: &[GpuAgent], found: &[(u64, usize)], lib: &Library) -> Option<(&[GpuAgent], &[OwnWear])> {
        if !self.optics.is_empty() {
            let visible = found.iter().filter(|(_, i)| *i < list.len()).flat_map(|(key, i)| {
                self.by_key.get(key).into_iter().flatten().map(move |id| (id.clone(), *i))
            }).collect();
            eo_render::surface_optics::visible_cars(visible);
        }
        if self.edits.is_empty() {
            return None;
        }
        self.rows.resize(self.edits.len(), OwnWear { color: 0, model: 0, panels: false, shown: Shown::default() });
        self.drawn.clear();
        self.drawn.extend_from_slice(list);
        let mut done: Vec<usize> = vec![];
        for (i, (car, shown)) in self.edits.iter().enumerate() {
            let key = car.key(self.player, &self.taken);
            let Some(at) = found.iter().find(|(k, _)| Some(*k) == key).map(|f| f.1).filter(|at| !done.contains(at)) else { continue };
            let Some(a) = self.drawn.get_mut(at) else { continue };
            let panels = lib.models.get(a.model as usize).is_some_and(|m| m.skeleton != 0);
            self.rows[i] = OwnWear { color: a.color, model: a.model, panels, shown: *shown };
            if !panels {
                a.clip = (a.clip & 0xff00_ffff) | (i as u32 + 1) << 16;
            }
            done.push(at);
        }
        Some((&self.drawn, &self.rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_car_is_the_players_or_an_id() {
        let parked = super::super::parked_id(&GpuAgent { pos: [12.0, 0.0, 34.0], ..Default::default() });
        for id in [0, 42, 1 << 31, 1 << 63 | 17, parked] {
            assert_eq!(CarName::parse(&name(id)), Some(CarName::Id(id)), "{id:x}");
        }
        for bad in ["", "Player", "0x2a", "2A", "-1", "ffffffffffffffff", "2000000000000001", "taxi"] {
            assert_eq!(CarName::parse(bad), None, "{bad}");
        }
        let taken = BTreeMap::from([(42, PLAYER_KEY | 1)]);
        assert_eq!(CarName::Id(42).key(None, &taken), Some(PLAYER_KEY | 1), "the player took it");
        assert_eq!((CarName::Id(7).key(None, &taken), CarName::Player.key(Some(PLAYER_KEY), &taken), CarName::Player.key(None, &taken)), (Some(7), Some(PLAYER_KEY), None));
        assert!(check("object/car/player", "car/wear.dirt").is_ok() && check("object/car/2a", "car/wear.age").is_ok());
        assert!(check("object/house/2a", "car/wear.dirt").is_err() && check("object/car/taxi", "car/wear.dirt").is_err());
        assert!(check("object/house/2a", "interior/item.x").is_ok() && check("world", "car/wear.dirt").is_ok());
    }

    #[test]
    fn optical_watches_follow_the_player_and_a_taken_car() {
        let mut one = OneCar { seen: scoped_revision(), remap: true, ..Default::default() };
        one.optics.insert(CarName::Player, "player".into());
        for key in 1..=4096 {
            one.optics.insert(CarName::Id(key), name(key));
        }
        let mut watched = Vec::new();
        one.watch(&mut watched);
        assert_eq!(watched, (1..=4096).collect::<Vec<_>>());
        let mut damage = CarDamage::default();
        damage.taken.insert(42, PLAYER_KEY);
        one.publish(Some(0), &damage);
        one.watch(&mut watched);
        assert_eq!(watched.len(), 4096);
        assert!(watched.binary_search(&42).is_err());
        assert_eq!(one.by_key[&PLAYER_KEY], ["player", "2a"]);
        one.publish(None, &damage);
        one.watch(&mut watched);
        assert_eq!(one.by_key[&PLAYER_KEY], ["2a"]);
    }

    /// An edit marks its own car alone and names its row; without one there is nothing to upload.
    #[test]
    fn one_car_marks_the_edited_car_alone() {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let at = serde_json::from_str(r#"{"object/car/player": {"car/wear.dirt": 3}, "object/car/2a": {"car/wear.age": 0}, "object/car/2b": {"car/wear.dirt": 0}}"#).unwrap();
        s.set_layer(eo_data::scoped::Layer { at, ..Default::default() }).unwrap();
        let mut one = OneCar { edits: edits(&s).unwrap(), player: Some(PLAYER_KEY), taken: BTreeMap::from([(0x2b, PLAYER_KEY)]), ..Default::default() };
        assert_eq!(one.edits.iter().map(|e| e.0).collect::<Vec<_>>(), [CarName::Player, CarName::Id(0x2a), CarName::Id(0x2b)]);

        let mut lib = Library::default();
        lib.models = vec![eo_agents::GpuModel::default(), eo_agents::GpuModel { skeleton: 9, ..Default::default() }];
        let paint = 4 << 24;
        let car = |model, color| GpuAgent { model, color, clip: paint | 0x1234, ..Default::default() };
        let list = [car(0, 1), car(0, 2), car(1, 3)];
        let (drawn, rows) = one.mark(&list, &[(0x2a, 1), (PLAYER_KEY, 2)], &lib).unwrap();
        assert_eq!(drawn.iter().map(|a| a.clip).collect::<Vec<_>>(), [paint | 0x1234, paint | 2 << 16 | 0x1234, paint | 0x1234], "the panels' bytes stay");
        assert_eq!((rows[0].color, rows[0].panels, rows[0].shown), (3, true, Shown { dirt: 3.0, age: 1.0 }));
        assert_eq!((rows[1].color, rows[1].panels, rows[1].shown), (2, false, Shown { dirt: 1.0, age: 0.0 }));
        assert_eq!(rows[2].color, 0, "the same car by its old id: the player's edit has it");
        let before = rows.to_vec();
        assert_eq!(one.mark(&list, &[], &lib).unwrap().1, before, "out of view it keeps its row");
        assert!(OneCar::default().mark(&list, &[(1, 0)], &lib).is_none());
    }
}
