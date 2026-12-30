//! Settled physical inventory. A shelf address survives room re-registration.
//! Restore only depleted stock and a carton already resting on a counter.
use super::*;
use crate::life::{HouseholdState, PlaceId, PlaceKind};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life) struct Inventory {
    spent: Vec<Shelf>,
    stored: Vec<Carton>,
}

/// A second, address-keyed view of the remaining physical holdings. The
/// old inventory uses an index into `spent`; this view independently binds
/// the purchase to the source shelf even if the display is reordered.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life) struct Provenance {
    market: PlaceId,
    slot: SlotId,
    item: u8,
    legacy: bool,
    owner: Option<Holding>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Holding {
    resident: CitizenId,
    walker: u32,
    home: PlaceId,
    purchase: u64,
    servings: u32,
}

impl Inventory {
    /// On a second load the live positions have already been rebound to
    /// the fixtures. The runtime JSON reader can round a coordinate one
    /// representable value away from its source. Reconcile only those
    /// coordinates in this temporary snapshot, then compare every field.
    fn matches_live(mut self, saved: &Self) -> bool {
        for (live, incoming) in self.spent.iter_mut().zip(&saved.spent) {
            if !same_saved_point(live.point, incoming.point) {
                return false;
            }
            live.point = incoming.point;
        }
        for (live, incoming) in self.stored.iter_mut().zip(&saved.stored) {
            if !same_saved_point(live.top, incoming.top) {
                return false;
            }
            live.top = incoming.top;
        }
        self == *saved
    }

    pub(in crate::life) fn provenance(&self, life: &LifeSim) -> Result<Vec<Provenance>> {
        self.spent
            .iter()
            .enumerate()
            .map(|(index, shelf)| {
                let item = shelf.bind(life)?;
                let owner = self
                    .stored
                    .iter()
                    .find(|c| c.source == index)
                    .map(|c| Holding {
                        resident: c.resident,
                        walker: c.walker,
                        home: c.home,
                        purchase: c.purchase,
                        servings: c.servings,
                    });
                Ok(Provenance {
                    market: shelf.market,
                    slot: shelf.slot,
                    item: shelf.item,
                    owner,
                    legacy: life.carts.packs.legacy_stock.contains(&item.object),
                })
            })
            .collect()
    }
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Shelf {
    market: PlaceId,
    building: String,
    slot: SlotId,
    item: u8,
    point: Point,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Carton {
    source: usize,
    purchase: u64,
    resident: CitizenId,
    walker: u32,
    home: PlaceId,
    prep: SlotId,
    top: Point,
    yaw: f64,
    servings: u32,
}

fn same_point(a: Point, b: Point) -> bool {
    a.into_iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-7)
}

fn same_saved_point(a: Point, b: Point) -> bool {
    same_point(a, b) && a.into_iter().zip(b).all(|(x, y)| {
        x.is_finite() && y.is_finite() && (x == y || x.to_bits().abs_diff(y.to_bits()) == 1)
    })
}

impl Shelf {
    fn bind(&self, life: &LifeSim) -> Result<Stock> {
        let place = life.places.get(self.market).context("missing market")?;
        ensure!(
            place.kind == PlaceKind::Supermarket && place.building_id == self.building,
            "market address changed"
        );
        let room = life
            .venues
            .by_building(&self.building)
            .and_then(|id| life.venues.get(id))
            .context("market not registered")?;
        let item = stock(room, self.slot)
            .and_then(|items| items.get(self.item as usize).copied())
            .context("invalid market shelf")?;
        ensure!(same_point(item.point, self.point), "market display moved");
        Ok(item)
    }
}

impl Carton {
    fn bind(&self, life: &LifeSim, shelves: &[Stock]) -> Result<(VenueId, Manifest)> {
        let item = *shelves.get(self.source).context("unknown carton origin")?;
        let place = life.places.get(self.home).context("missing carton home")?;
        let room = life
            .venues
            .by_building(&place.building_id)
            .and_then(|id| life.venues.get(id))
            .context("home not registered")?;
        let counter = life
            .carts
            .packs
            .home
            .counters
            .get(&room.id)
            .context("home storage not registered")?;
        let mark = room
            .slots
            .get(self.prep as usize)
            .context("missing counter mark")?;
        ensure!(
            place.kind == PlaceKind::Home
                && room.kind == VenueKind::House
                && counter.slot == self.prep
                && mark.id == self.prep
                && mark.kind == SmartSlotKind::ShelfBrowseSlot
                && life.kitchen_station(room.id, self.prep)
                && same_point(counter.top, self.top)
                && (mark.heading - self.yaw).cos() >= 0.9999,
            "home counter changed"
        );
        // A settled carton has no cart, gripping hand, live transfer or
        // movement path. Its position is derived from the new fixture.
        Ok((
            room.id,
            Manifest {
                stock: item,
                walker: self.walker,
                dispenser: 0,
                state: State::Stored,
                path: None,
                elapsed: DURATION,
                point: counter.top,
                yaw: self.yaw,
                purchase: Some(self.purchase),
                transfer: None,
            },
        ))
    }
}

impl LifeSim {
    pub(in crate::life) fn saved_inventory(&self) -> Result<Option<Inventory>> {
        let packs = &self.carts.packs;
        if !packs.enabled {
            return Ok(None);
        }
        ensure!(
            self.carts.entries.is_empty()
                && packs.active.is_empty()
                && packs.abandoned.is_empty()
                && packs.failed.is_empty()
                && packs.home.leaving.is_empty(),
            "settle all market activity before saving"
        );
        if packs.spent.is_empty() && packs.home.stored.is_empty() {
            return Ok(None);
        }
        let mut shelves = Vec::new();
        for room in self
            .venues
            .all()
            .iter()
            .filter(|v| v.kind == VenueKind::Supermarket)
        {
            for slot in BAYS {
                let Some(items) = stock(room, slot) else {
                    continue;
                };
                for (index, item) in items.into_iter().enumerate() {
                    if !packs.spent.contains(&item.object) {
                        continue;
                    }
                    let mut markets = self
                        .places
                        .by_building(&room.building_id)
                        .iter()
                        .copied()
                        .filter(|&id| {
                            self.places
                                .get(id)
                                .is_some_and(|p| p.kind == PlaceKind::Supermarket)
                        });
                    let market = markets.next().context("unknown depleted market")?;
                    ensure!(markets.next().is_none(), "ambiguous market address");
                    shelves.push((
                        item.object,
                        Shelf {
                            market,
                            building: room.building_id.clone(),
                            slot,
                            item: index as u8,
                            point: item.point,
                        },
                    ));
                }
            }
        }
        ensure!(
            shelves.len() == packs.spent.len(),
            "unregistered spent stock"
        );
        shelves.sort_by_key(|(_, shelf)| (shelf.market, shelf.slot, shelf.item));
        let mut stored = Vec::new();
        for (&room, (manifest, servings)) in &packs.home.stored {
            let purchase = manifest.purchase.context("missing paid carton receipt")?;
            let resident = (purchase >> 32) as u32;
            let c = self
                .citizens
                .iter()
                .find(|c| c.id == resident)
                .context("missing carton owner")?;
            let counter = packs
                .home
                .counters
                .get(&room)
                .context("missing carton counter")?;
            let source = shelves
                .iter()
                .position(|(id, _)| *id == manifest.stock.object)
                .context("carton missing from depleted stock")?;
            ensure!(
                manifest.state == State::Stored
                    && manifest.walker == c.walker_id
                    && same_point(manifest.point, counter.top)
                    && self
                        .places
                        .get(c.home_place)
                        .and_then(|p| self.venues.by_building(&p.building_id))
                        == Some(room),
                "invalid stored carton"
            );
            stored.push(Carton {
                source,
                purchase,
                resident,
                walker: c.walker_id,
                home: c.home_place,
                prep: counter.slot,
                top: counter.top,
                yaw: manifest.yaw,
                servings: *servings,
            });
        }
        stored.sort_by_key(|c| c.resident);
        Ok(Some(Inventory {
            spent: shelves.into_iter().map(|(_, shelf)| shelf).collect(),
            stored,
        }))
    }

    pub(in crate::life) fn check_inventory(
        &self,
        saved: Option<&Inventory>,
        evidence: Option<&[Provenance]>,
        accounts: &[HouseholdState],
    ) -> Result<()> {
        let current = self.saved_inventory()?;
        let fresh = current.is_none();
        ensure!(
            current.is_none_or(|live| saved.is_some_and(|data| live.matches_live(data))),
            "different live market inventory"
        );
        let Some(data) = saved else {
            ensure!(evidence.is_none(), "missing market inventory");
            return Ok(());
        };
        ensure!(
            self.carts.packs.enabled
                && !data.spent.is_empty()
                && data.stored.len() <= accounts.len()
                && (data.stored.is_empty() || self.carts.take_home_enabled()),
            "missing market inventory support"
        );
        let mut used = BTreeSet::new();
        let mut shelves = Vec::with_capacity(data.spent.len());
        for shelf in &data.spent {
            let item = shelf.bind(self)?;
            ensure!(used.insert(item.object), "duplicate depleted item");
            shelves.push(item);
        }
        if let Some(receipts) = evidence {
            let mut expected = data.provenance(self)?;
            ensure!(receipts.len() == expected.len(), "missing shelf provenance");
            for (row, saved) in expected.iter_mut().zip(receipts) {
                // The flag belongs to the historical purchase. A freshly
                // registered display has no provenance of its own.
                if fresh {
                    row.legacy = saved.legacy;
                }
                ensure!(*row == *saved, "carton origin or holding changed");
            }
        }
        let mut sources = BTreeSet::new();
        let mut homes = BTreeSet::new();
        let mut residents = BTreeSet::new();
        for carton in &data.stored {
            let owner = accounts
                .iter()
                .find(|a| a.id == carton.resident)
                .context("carton owner outside household cohort")?;
            let c = self
                .citizens
                .iter()
                .find(|c| c.id == owner.id)
                .context("missing carton resident")?;
            ensure!(
                c.walker_id == carton.walker
                    && c.home_place == carton.home
                    && owner.purchases > 0
                    && owner.purchases == owner.deliveries
                    && !owner.carrying
                    && carton.purchase == (u64::from(owner.id) << 32 | u64::from(owner.purchases))
                    && (1..=2).contains(&carton.servings)
                    && carton.servings <= owner.pantry
                    && residents.insert(owner.id)
                    && sources.insert(carton.source),
                "invalid or duplicate paid carton"
            );
            let (room, _) = carton.bind(self, &shelves)?;
            if let Some(rows) = evidence
                && !rows[carton.source].legacy
            {
                ensure!(
                    carton.servings == owner.pantry.min(2),
                    "wrong remaining carton portions"
                );
            }
            ensure!(homes.insert(room), "duplicate home carton");
        }
        Ok(())
    }

    /// Only used after the entire resident snapshot passes validation.
    /// A reload never emits a purchase/delivery or changes pantry amounts.
    pub(in crate::life) fn restore_inventory(
        &mut self,
        inventory: Inventory,
        evidence: Option<Vec<Provenance>>,
    ) {
        let shelves: Vec<_> = inventory
            .spent
            .iter()
            .map(|s| s.bind(self).expect("validated display"))
            .collect();
        let mut stored = BTreeMap::new();
        for carton in inventory.stored {
            let (room, item) = carton.bind(self, &shelves).expect("validated counter");
            stored.insert(room, (item, carton.servings));
        }
        self.carts.packs.legacy_stock = shelves
            .iter()
            .enumerate()
            .filter(|(i, _)| evidence.as_ref().is_none_or(|rows| rows[*i].legacy))
            .map(|(_, item)| item.object)
            .collect();
        self.carts.packs.spent = shelves.into_iter().map(|s| s.object).collect();
        self.carts.packs.home.stored = stored;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        life::{AgeGroup, CitizenLeg, HeldPropKind, VenueStage},
        venues::house_layout,
        world_mind::WorldMindConfig,
    };
    use std::sync::Arc;

    fn town(reversed: bool) -> (LifeSim, CitizenId, VenueId, VenueId) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        let market = super::super::tests::district_layout();
        let mut site = places[0].clone();
        site.id = places.len() as u32;
        site.building_id = market.building_id.clone();
        site.kind = PlaceKind::Supermarket;
        site.door.pos = [market.door_center[0], market.door_center[2]];
        site.centroid = site.door.pos;
        places.push(site);
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.home_place = 1;
        c.work_place = 41;
        c.materialized = true;
        c.held_prop = HeldPropKind::None;
        c.speed = 0.;
        c.y = 0.;
        let id = c.id;
        let home = life.places.get(1).unwrap();
        let mut layout = house_layout(
            &home.building_id,
            "Home",
            home.door.pos,
            home.door.normal,
            0.,
        );
        layout.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
        let mark = &layout.slots[2];
        let (s, z) = mark.heading.sin_cos();
        let surface = [
            mark.pos[0] + 0.52 * s - 0.42 * z,
            0.926,
            mark.pos[2] + 0.52 * z + 0.42 * s,
        ];
        let seat = &layout.slots[1];
        let plate = [
            seat.pos[0] + 0.42 * seat.heading.sin(),
            0.79,
            seat.pos[2] + 0.42 * seat.heading.cos(),
        ];
        let (shop, room) = if reversed {
            let room = life.venues.register(layout);
            (life.venues.register(market), room)
        } else {
            (life.venues.register(market), life.venues.register(layout))
        };
        life.enable_cafe_life = true;
        life.enable_market_carts();
        life.enable_take_home();
        life.register_kitchen(room, 2, 1, plate).unwrap();
        life.register_home_storage(room, 2, surface).unwrap();
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_outing_residents(&[id]).unwrap();
        (life, id, shop, room)
    }

    fn deposit(life: &mut LifeSim, id: u32, shop: u32, room: u32) {
        let c = &mut life.citizens[0];
        let account: HouseholdState = serde_json::from_value(serde_json::json!({
            "id":id, "walker":c.walker_id, "household":c.profile.household_id,
            "home":1, "work":41, "wage_cents_per_hour":1600, "basket_cents":625,
            "pantry":0, "carrying":true, "earned_cents":0,
            "purchases":1, "deliveries":0, "consumed":0, "remainder":0.
        }))
        .unwrap();
        let slot = &mut life.venues.get_mut(room).unwrap().slots[2];
        slot.occupant = id;
        c.pos = [slot.pos[0], slot.pos[2]];
        c.yaw = slot.heading;
        c.leg = CitizenLeg::InVenue {
            venue_id: room,
            place_id: 1,
            stage: VenueStage::HomeRest,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(2),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let item = stock(life.venues.get(shop).unwrap(), 10).unwrap()[0];
        life.carts.packs.spent.insert(item.object);
        life.carts.packs.active.insert(
            id,
            Manifest {
                stock: item,
                walker: c.walker_id,
                dispenser: 0,
                state: State::HomeCarry,
                path: None,
                elapsed: DURATION,
                point: item.point,
                yaw: 0.,
                purchase: Some((u64::from(id) << 32) | 1),
                transfer: Some(home::Transfer::Walking),
            },
        );
        life.restore_household(0, account);
        assert!(life.set_cafe_balance(id, 375));
        assert!(life.saved_inventory().is_err());
        for tick in 1..=120 {
            life.step_households(18., f64::from(tick) / 60., 1. / 60.);
        }
        assert_eq!(life.household(id).unwrap().pantry, 2);
        assert!(life.venues.get(room).unwrap().slots[2].is_free());
    }

    #[test]
    fn full_counter_avoids_only_a_second_personal_basket_before_checkout() {
        use crate::life::ScheduleBlock;
        let (mut life,id,shop,room)=town(false);
        deposit(&mut life,id,shop,room);
        let market=life.places.all().iter().find(|p| p.kind == PlaceKind::Supermarket).unwrap().id;
        let block=ScheduleBlock{start_hour:17.,place_id:market,place_kind:PlaceKind::Supermarket,is_dog_walk:false,is_cashier_shift:false};
        let c=&life.citizens[0];
        assert_eq!(life.basket_blocker(c,block),Some("storage_occupied"));
        assert!(life.basket_blocker(c,ScheduleBlock{is_cashier_shift:true,..block}).is_none());
        assert!(life.basket_blocker(c,ScheduleBlock{place_kind:PlaceKind::Restaurant,..block}).is_none());
        assert_eq!(life.household(id).unwrap().purchases,1);
        assert_eq!(life.resident_balance_cents(id),Some(375));
        assert_eq!(life.stored_cartons(room,[0.;2])[0].servings,Some(2));
        life.carts.consume_stored_carton(room,0);
        assert_eq!(life.basket_blocker(&life.citizens[0],block),Some("basket_unaffordable"));
        assert!(life.set_cafe_balance(id,625));
        assert!(life.basket_blocker(&life.citizens[0],block).is_none());
    }

    #[test]
    fn repeated_load_tolerates_one_ulp_of_coordinate_rounding_only() {
        let (mut life, id, shop, room) = town(false);
        deposit(&mut life, id, shop, room);
        let mut saved = life.saved_inventory().unwrap().unwrap();
        let proof = saved.provenance(&life).unwrap();
        let accounts = [life.household(id).unwrap()];
        let check = |data: &Inventory| life.check_inventory(Some(data), Some(&proof), &accounts);
        let shelf = saved.spent[0].point[2];
        let top = saved.stored[0].top[0];
        saved.spent[0].point[2] = shelf.next_up();
        saved.stored[0].top[0] = top.next_down();
        check(&saved).unwrap();
        saved.spent[0].point[2] = shelf.next_up().next_up();
        assert!(check(&saved).is_err());
        saved.spent[0].point[2] = shelf;
        saved.stored[0].top[0] = top + 0.001;
        assert!(check(&saved).is_err());
        saved.stored[0].top[0] = f64::NAN;
        assert!(check(&saved).is_err());
        saved.stored[0].top[0] = top;
        saved.spent[0].point[2] = f64::NAN;
        assert!(check(&saved).is_err());
        saved.spent[0].point[2] = shelf;
        saved.stored[0].yaw = saved.stored[0].yaw.next_up();
        assert!(check(&saved).is_err());
        assert_eq!(life.resident_balance_cents(id), Some(375));
        assert_eq!(life.household(id), Some(accounts[0]));
    }

    #[test]
    fn durable_carton_rebinds_without_replaying_the_purchase_or_delivery() {
        let path = std::env::temp_dir().join(format!(
            "eo-carton-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        let (mut life, id, shop, room) = town(false);
        deposit(&mut life, id, shop, room);
        life.save_resident_memory(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (mut fresh, _, shop2, room2) = town(true);
        assert_ne!(shop2, shop);
        assert_ne!(room2, room);
        for _ in 0..2 {
            fresh.load_resident_memory(&path).unwrap();
            assert_eq!(fresh.household(id), life.household(id));
            assert_eq!(fresh.resident_balance_cents(id), Some(375));
            assert_eq!(fresh.household_events().count(), 0);
            assert_eq!(fresh.market_stock(shop2, [0.; 2]).len(), 7);
            assert!(fresh.market_pack(&fresh.citizens[0], [0.; 2]).is_none());
            let stored = fresh.stored_cartons(room2, [0.; 2]);
            assert_eq!(stored.len(), 1);
            assert_eq!(stored[0].purchase, Some((u64::from(id) << 32) | 1));
            assert_eq!(stored[0].servings, Some(2));
            assert_eq!(stored[0].venue, shop2);
            assert!(!stored[0].held && stored[0].paid && stored[0].state == "stored");
            assert_eq!(stored[0].point, life.stored_cartons(room, [0.; 2])[0].point);
            assert!(
                fresh
                    .carts
                    .packs
                    .available(fresh.venues.get(shop2).unwrap(), 10)
                    .is_some_and(|item| item.object != stored[0].object)
            );
            fresh.save_resident_memory(&path).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
        let mut data: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(data["version"], 2);
        let proof = &data["continuity"]["inventory_provenance"][0];
        assert_eq!(proof["legacy"], false);
        assert_eq!(proof["owner"]["resident"], id);
        assert_eq!(proof["owner"]["servings"], 2);
        for (key, bad) in [
            ("/continuity", serde_json::Value::Null),
            ("/continuity/inventory", serde_json::Value::Null),
            ("/continuity/inventory_provenance", serde_json::Value::Null),
            ("/continuity/inventory/stored", serde_json::json!([])),
            (
                "/continuity/inventory_provenance/0/item",
                serde_json::json!(1),
            ),
            (
                "/continuity/inventory_provenance/0/owner/resident",
                serde_json::json!(u32::MAX),
            ),
            (
                "/continuity/inventory/stored/0/servings",
                serde_json::json!(1),
            ),
            (
                "/continuity/inventory/stored/0/servings",
                serde_json::json!(3),
            ),
            (
                "/continuity/inventory/stored/0/source",
                serde_json::json!(1),
            ),
            (
                "/continuity/inventory/stored/0/purchase",
                serde_json::json!(0),
            ),
            (
                "/continuity/inventory/stored/0/top",
                serde_json::json!([0., 0., 0.]),
            ),
            ("/continuity/inventory/spent/0/item", serde_json::json!(4)),
            (
                "/continuity/inventory/spent/0/building",
                serde_json::json!("wrong market"),
            ),
        ] {
            let mut broken = data.clone();
            *broken.pointer_mut(key).unwrap() = bad;
            std::fs::write(&path, serde_json::to_vec(&broken).unwrap()).unwrap();
            let (mut target, _, shop, room) = town(false);
            assert!(target.load_resident_memory(&path).is_err(), "{key}");
            assert!(target.household(id).is_none());
            assert!(target.stored_cartons(room, [0.; 2]).is_empty());
            assert_eq!(target.market_stock(shop, [0.; 2]).len(), 8);
        }
        // Even when a forged count agrees in both sections, it must still
        // match the pantry balance and the native first-in serving order.
        let mut forged = data.clone();
        forged["continuity"]["inventory"]["stored"][0]["servings"] = serde_json::json!(1);
        forged["continuity"]["inventory_provenance"][0]["owner"]["servings"] = serde_json::json!(1);
        std::fs::write(&path, serde_json::to_vec(&forged).unwrap()).unwrap();
        let (mut target, _, _, _) = town(false);
        assert!(target.load_resident_memory(&path).is_err());
        assert!(target.household(id).is_none());

        // A real old-format snapshot has no secondary provenance record.
        data["version"] = serde_json::json!(1);
        data["continuity"]
            .as_object_mut()
            .unwrap()
            .remove("inventory_provenance");
        std::fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
        let (mut imported, _, _, _) = town(true);
        imported.load_resident_memory(&path).unwrap();
        imported.save_resident_memory(&path).unwrap();
        let upgraded: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(upgraded["version"], 2);
        assert_eq!(
            upgraded["continuity"]["inventory_provenance"][0]["legacy"],
            true
        );
        let (mut again, _, _, _) = town(false);
        again.load_resident_memory(&path).unwrap();
        again.save_resident_memory(&path).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&std::fs::read(&path).unwrap()).unwrap(),
            upgraded
        );

        // Emptying a carton never puts it back on the market shelf.
        let mut empty = data.clone();
        empty["continuity"]["inventory"]["stored"] = serde_json::json!([]);
        empty["continuity"]["residents"][0]["household"]["pantry"] = serde_json::json!(0);
        empty["continuity"]["residents"][0]["household"]["consumed"] = serde_json::json!(2);
        std::fs::write(&path, serde_json::to_vec(&empty).unwrap()).unwrap();
        let (mut target, _, shop, room) = town(false);
        target.load_resident_memory(&path).unwrap();
        assert_eq!(target.market_stock(shop, [0.; 2]).len(), 7);
        assert!(target.stored_cartons(room, [0.; 2]).is_empty());
        assert_eq!(target.household(id).unwrap().pantry, 0);
        // Old saves can describe servings without supplying physical proof.
        data["continuity"]
            .as_object_mut()
            .unwrap()
            .remove("inventory");
        std::fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
        let (mut legacy, _, shop, room) = town(true);
        legacy.load_resident_memory(&path).unwrap();
        assert_eq!(legacy.household(id).unwrap().pantry, 2);
        assert!(legacy.stored_cartons(room, [0.; 2]).is_empty());
        assert_eq!(legacy.market_stock(shop, [0.; 2]).len(), 8);
        std::fs::remove_file(path).unwrap();
    }
}
