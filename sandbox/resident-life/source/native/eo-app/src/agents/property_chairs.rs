//! Property policy for a loaded café-01. Authored placement IDs survive
//! seat filtering. Physical authority still comes from the measured pan,
//! the corresponding fixture and the current shell, never from proximity.
use super::property_inventory::chair_addresses;
use crate::{house_items::chair_key, kit_doors::KitDoors};
use anyhow::{Context, Result, ensure};
use eo_render::enterable::KitEntry;
use eo_sim::{
    LifeSim,
    interaction::{SeatSupport, Use, fixture},
    life::property_access::{LoadedProperty, LoadedSlot},
    property::{Action, Address, Registry, Witness, cafe_tenant, same_building},
    venues::{SmartSlotKind, Venue, VenueKind},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

#[derive(Default)]
struct Frame {
    epoch: u64,
    revisions: Revisions,
    open: BTreeMap<String, (Arc<KitEntry>, u64, u64)>,
}

#[derive(Default)]
struct Revisions(u64);

impl Revisions {
    // The physical shell is a separate identity. Withdrawal can end a
    // publication without closing the shell, which still needs a new grant.
    fn publish(&mut self, shell: u64, previous: Option<(u64, u64)>) -> Option<u64> {
        if shell == 0 {
            return None;
        }
        if let Some((prior_shell, revision)) = previous
            && prior_shell == shell
        {
            return Some(revision);
        }
        self.0 = self.0.checked_add(1)?.max(shell);
        Some(self.0)
    }
}

#[derive(Default)]
pub(super) struct Snapshot {
    frame: Mutex<Frame>,
    // Preparation is a one-time event, not a repeating observation. Keep
    // the render-side source pins separate from simulation sampling.
    prepared: Mutex<BTreeMap<String, Weak<KitEntry>>>,
    prepared_dirty: AtomicBool,
    withdrawn: AtomicBool,
    published_epoch: AtomicU64,
}

impl Snapshot {
    /// Called from the same branch as measured_chairs.scan. This only pins
    /// the source, and does not by itself establish a measured chair.
    pub(super) fn prepare(&self, entry: &Arc<KitEntry>) {
        if entry.interior.template != Some("cafe-01") {
            return;
        }
        let Ok(mut prepared) = self.prepared.try_lock() else {
            return;
        };
        prepared
            .entry(entry.id.clone())
            .or_insert_with(|| Arc::downgrade(entry));
        self.prepared_dirty.store(true, Ordering::Release);
    }

    pub(super) fn withdraw(&self) {
        self.withdrawn.store(true, Ordering::Release);
        if let Ok(mut frame) = self.frame.try_lock() {
            frame.open.clear();
            frame.epoch = 0;
        }
    }

    /// Only a current physical shell with the original entry is publishable.
    pub(super) fn observe(&self, doors: &KitDoors) {
        let epoch = doors.shell_epoch();
        let Ok(mut frame) = self.frame.try_lock() else {
            // The previous publication is valid when the shell set is
            // unchanged. A missed change, however, must invalidate it.
            if epoch != self.published_epoch.load(Ordering::Acquire) {
                self.withdrawn.store(true, Ordering::Release);
            }
            return;
        };
        let resumed = self.withdrawn.load(Ordering::Acquire);
        if epoch == frame.epoch && !resumed && !self.prepared_dirty.load(Ordering::Acquire) {
            return;
        }
        let Ok(prepared) = self.prepared.try_lock() else {
            if epoch != frame.epoch {
                self.withdrawn.store(true, Ordering::Release);
            }
            return;
        };
        let prior = std::mem::take(&mut frame.open);
        if epoch != 0 && !prepared.is_empty() {
            for entry in doors.open_entries() {
                if !prepared
                    .get(&entry.id)
                    .is_some_and(|key| key.ptr_eq(&Arc::downgrade(&entry)))
                {
                    continue;
                }
                let Some(shell) = doors.shop_shell(&entry) else {
                    continue;
                };
                let previous = prior
                    .get(&entry.id)
                    .filter(|(old, _, _)| !resumed && Arc::ptr_eq(old, &entry))
                    .map(|(_, old_shell, revision)| (*old_shell, *revision));
                let Some(revision) = frame.revisions.publish(shell, previous) else {
                    continue;
                };
                frame
                    .open
                    .insert(entry.id.clone(), (entry, shell, revision));
            }
        }
        frame.epoch = epoch;
        self.prepared_dirty.store(false, Ordering::Release);
        self.published_epoch.store(epoch, Ordering::Release);
        self.withdrawn.store(false, Ordering::Release);
    }

    /// Pin exactly one currently published shell for surveying. A lock miss
    /// cannot authorize a new visit, and must not block the render thread.
    pub(super) fn survey_entry(&self, building: &str, revision: u64) -> Option<Arc<KitEntry>> {
        if revision == 0 || self.withdrawn.load(Ordering::Acquire) {
            return None;
        }
        let frame = self.frame.try_lock().ok()?;
        let (entry, shell, current) = frame.open.get(building)?;
        (*shell != 0
            && *current == revision
            && entry.id == building
            && frame.epoch == self.published_epoch.load(Ordering::Acquire)
            && !self.withdrawn.load(Ordering::Acquire))
            .then(|| entry.clone())
    }

    // None means retry without mutating grants. An empty publication is a
    // separate, affirmative withdrawal and retires the corresponding sites.
    fn sample(&self) -> Option<BTreeMap<String, (Arc<KitEntry>, u64, u64)>> {
        if self.withdrawn.load(Ordering::Acquire) {
            return Some(BTreeMap::new());
        }
        match self.frame.try_lock() {
            Ok(frame) if !self.withdrawn.load(Ordering::Acquire) => Some(frame.open.clone()),
            Err(std::sync::TryLockError::WouldBlock) => None,
            _ => Some(BTreeMap::new()),
        }
    }

    /// Run after the native shop and chair install and before any resident
    /// chooses a station. A missing sample retires the active property first.
    pub(super) fn update(&self, life: &mut LifeSim) -> Result<usize> {
        let Some(registry) = life.property_registry() else {
            return Ok(0);
        };
        let buildings: BTreeSet<_> = registry
            .tags()
            .filter(|t| t.expect.plan.as_deref() == Some("cafe-01"))
            .map(|t| t.at.building.clone())
            .collect();
        if buildings.is_empty() {
            return Ok(0);
        }
        let Some(open) = self.sample() else {
            return Ok(0);
        };
        let mut installed = 0;
        let mut failure = None;
        for building in buildings {
            let Some(venue) = life.venues.by_building(&building) else {
                continue;
            };
            let Some(room) = life.venues.get(venue) else {
                continue;
            };
            if room.kind != VenueKind::Cafe || room.building_id != building {
                continue;
            }
            let place = unique_place(life, &building);
            let previous = place
                .and_then(|id| life.observed_property(id))
                .filter(|site| site.venue == venue && site.at.building == building)
                .map(|site| site.revision);
            let current = open.get(&building);
            if previous.is_some() && previous == current.map(|(_, _, revision)| *revision) {
                // A visible shell is insufficient if a measured pan or fixture
                // has disappeared. Revoke rather than reusing a stale grant.
                let still_live =
                    place
                        .and_then(|id| life.observed_property(id))
                        .is_some_and(|site| {
                            site.slots.iter().all(|mark| {
                                room.measured_pan(mark.slot).is_some_and(|(identity, pan)| {
                                    let Some(object) = mark.at.object.as_deref() else {
                                        return false;
                                    };
                                    identity.key
                                        == chair_key(&building, identity.key as u32 as usize)
                                        && object == format!("seat-{}", identity.key as u32)
                                        && life
                                            .interactions
                                            .get(fixture(venue, mark.slot))
                                            .is_some_and(|c| {
                                                c.venue == venue
                                                    && c.action == Use::Sit
                                                    && c.point == pan
                                            })
                                })
                            })
                        });
                if still_live {
                    continue;
                }
            }
            if let Some(revision) = previous {
                unload(life, venue, revision);
            }
            let Some((entry, _, revision)) = current else {
                block(life, venue);
                continue;
            };
            match bind(life, entry, venue, *revision) {
                Ok(count) => installed += count,
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(installed)
    }
}

fn unique_place(life: &LifeSim, building: &str) -> Option<u32> {
    let id = cafe_tenant(&life.places, building)?;
    let tenant = life.places.get(id)?;
    (tenant.id == id
        && tenant.kind == eo_data::places::PlaceKind::Cafe
        && same_building(&tenant.building_id, building))
    .then_some(id)
}

fn block(life: &mut LifeSim, venue: u32) {
    let Some(room) = life.venues.get(venue) else {
        return;
    };
    let Some(registry) = life.property_registry() else {
        return;
    };
    let mut targets = Vec::new();
    for (i, seat) in room
        .slots
        .iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .enumerate()
    {
        let support = room.cafe.as_ref().and_then(|r| r.seat_support.get(i));
        if let Some(SeatSupport::Chair(key)) = support {
            let ordinal = *key as u32 as usize;
            let at = Address {
                building: room.building_id.clone(),
                level: Some(0),
                room: Some("shop".into()),
                object: Some(format!("seat-{ordinal}")),
                part: None,
            };
            if *key == chair_key(&room.building_id, ordinal)
                && registry.node(&at).is_some()
                && !registry.controls(&at)
            {
                continue;
            }
        }
        // Unknown support is fenced as well. Never assign an unmeasured
        // fixture to a placement based on the compacted index alone.
        targets.push(fixture(venue, seat.id));
    }
    for id in targets {
        life.interactions.block_property_contact(id);
    }
}

pub(super) fn unload(life: &mut LifeSim, venue: u32, revision: u64) -> bool {
    let Some(room) = life.venues.get(venue) else {
        return false;
    };
    let Some(place) = unique_place(life, &room.building_id) else {
        return false;
    };
    if !life
        .observed_property(place)
        .is_some_and(|site| site.venue == venue && site.revision == revision)
        || !life.unload_property_space(place, revision)
    {
        return false;
    }
    block(life, venue);
    true
}

fn witness(
    registry: &Registry,
    at: &Address,
    kind: &str,
    asset: Option<&str>,
    action: Action,
) -> Result<Witness> {
    let node = registry
        .node(at)
        .context("missing property inventory path")?;
    ensure!(
        node.kind == kind
            && node.asset.as_deref() == asset
            && node.plan.as_deref() == Some("cafe-01")
            && node.possible.contains(&action),
        "changed property inventory witness"
    );
    Ok(node.witness())
}

fn site(life: &LifeSim, entry: &KitEntry, room: &Venue, revision: u64) -> Result<LoadedProperty> {
    let registry = life
        .property_registry()
        .context("missing property policy")?;
    let place = unique_place(life, &entry.id).context("ambiguous café place")?;
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| p.id == "cafe-01")
        .context("missing café plan")?;
    let original = crate::shops::venue(entry).context("missing fitted café")?;
    let authored = original.cafe.as_ref().context("missing authored marks")?;
    let record = room.cafe.as_ref().context("missing live café")?;
    ensure!(
        revision != 0
            && entry.interior.template == Some("cafe-01")
            && room.kind == VenueKind::Cafe
            && room.building_id == entry.id
            && original.building_id == entry.id
            && record.id == authored.id
            && entry.floor == room.floor_y
            && room.floor_y == original.floor_y
            && room.door_center == original.door_center
            && room.door_normal == original.door_normal
            && room.entrance_outside == original.entrance_outside
            && room.entrance_inside == original.entrance_inside
            && record.seat_support.len() == record.seats.len(),
        "changed physical café"
    );
    let at = Address {
        building: entry.id.clone(),
        level: Some(0),
        room: Some("shop".into()),
        object: None,
        part: None,
    };
    let room_witness = witness(registry, &at, "shop", None, Action::Enter)?;
    let addresses = chair_addresses(&entry.id, plan, authored)?;
    let authored_seats: Vec<_> = original
        .slots
        .iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .collect();
    let live: Vec<_> = room
        .slots
        .iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .collect();
    ensure!(
        live.len() == record.seats.len() && authored_seats.len() == authored.seats.len(),
        "changed café seat count"
    );
    let mut slots = Vec::new();
    let mut seen = BTreeSet::new();
    for (index, seat) in live.into_iter().enumerate() {
        let SeatSupport::Chair(key) = record.seat_support[index] else {
            continue;
        };
        let ordinal = key as u32 as usize;
        let address = addresses.get(&ordinal).context("missing chair placement")?;
        let expected = authored_seats[ordinal];
        ensure!(
            key != 0
                && key == chair_key(&entry.id, ordinal)
                && seen.insert(key)
                && record.seats[index] == authored.seats[ordinal]
                && seat.pos == expected.pos
                && seat.heading == expected.heading
                && seat.group == expected.group
                && room
                    .slots
                    .get(seat.id as usize)
                    .is_some_and(|s| std::ptr::eq(s, seat))
                && !life.venues.all().iter().any(|other| other.id != room.id
                    && other
                        .cafe
                        .as_ref()
                        .is_some_and(|r| r.seat_support.contains(&SeatSupport::Chair(key)))),
            "ambiguous or changed chair identity"
        );
        let Some((identity, pan)) = room.measured_pan(seat.id) else {
            continue;
        };
        let contact = life
            .interactions
            .get(fixture(room.id, seat.id))
            .context("missing sit contact")?;
        ensure!(
            identity.venue == room.id
                && identity.slot == seat.id
                && identity.key == key
                && identity.generation != 0
                && contact.venue == room.id
                && contact.id == fixture(room.id, seat.id)
                && contact.action == Use::Sit
                && contact.point == pan
                && !contact.suspended,
            "unverified measured chair contact"
        );
        slots.push(LoadedSlot {
            slot: seat.id,
            at: address.clone(),
            witness: witness(
                registry,
                address,
                "object",
                Some("items/cafe_chair"),
                Action::Sit,
            )?,
            kind: seat.kind,
            pos: seat.pos,
        });
    }
    Ok(LoadedProperty {
        place,
        venue: room.id,
        revision,
        at,
        witness: room_witness,
        slots,
    })
}

/// The holder of the current shell supplies its revision. Never publish a
/// partial grant when a contact or the property installation fails.
pub(super) fn bind(
    life: &mut LifeSim,
    entry: &KitEntry,
    venue: u32,
    revision: u64,
) -> Result<usize> {
    let room = life.venues.get(venue).context("missing registered café")?;
    ensure!(
        room.kind == VenueKind::Cafe
            && room.building_id == entry.id
            && life
                .property_registry()
                .is_some_and(|r| r.tags().any(|t| t.at.building == entry.id)),
        "uncontrolled café"
    );
    if let Some(previous) = unique_place(life, &entry.id).and_then(|id| life.observed_property(id))
    {
        ensure!(
            previous.venue == venue && previous.revision < revision,
            "stale café observation"
        );
        unload(life, venue, previous.revision);
    }
    let room = life.venues.get(venue).context("missing café")?;
    life.interactions.sync_venue(room);
    block(life, venue);
    let room = life.venues.get(venue).context("missing café")?;
    let site = site(life, entry, room, revision)?;
    publish(life, site)
}

fn publish(life: &mut LifeSim, site: LoadedProperty) -> Result<usize> {
    let registry = life
        .property_registry()
        .context("missing property policy")?
        .clone();
    let (place, venue, revision) = (site.place, site.venue, site.revision);
    let count = site.slots.len();
    let controlled: Vec<_> = site
        .slots
        .iter()
        .filter(|station| registry.controls(&station.at))
        .map(|station| (fixture(venue, station.slot), station.at.clone()))
        .collect();
    // Replacing a space retires the old venue's contacts. Bind the new
    // contacts only after that operation, even for a same-shell resumption.
    life.bind_property_space(site)?;
    for (id, at) in controlled {
        if let Err(error) = life.interactions.bind_property(&registry, id, &at) {
            life.unload_property_space(place, revision);
            block(life, venue);
            return Err(error);
        }
    }
    Ok(count)
}

/// Installed city proof. The caller supplies the real fitted entry, its
/// registered venue with measured pans, and an enrolled property registry.
#[cfg(test)]
pub(super) fn check_installed(
    life: &mut LifeSim,
    entry: &KitEntry,
    venue: u32,
    revision: u64,
) -> Result<usize> {
    let count = bind(life, entry, venue, revision)?;
    ensure!(count > 0, "no measured loose chairs");
    let place = unique_place(life, &entry.id).context("missing café address")?;
    let site = life
        .observed_property(place)
        .context("stale café observation")?;
    let room = life.venues.get(venue).context("missing café room")?;
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| p.id == "cafe-01")
        .context("missing plan")?;
    let pose = entry.interior.plan_pose.as_ref().context("missing fit")?;
    let registry = life.property_registry().context("missing registry")?;
    let mut checked = 0;
    for slot in &site.slots {
        let item = plan
            .placements
            .iter()
            .find(|p| Some(&p.id) == slot.at.object.as_ref())
            .context("missing original item")?;
        let ordinal = crate::house_items::seat_ordinal(item).context("missing seat ordinal")?;
        let (identity, pan) = room
            .measured_pan(slot.slot)
            .context("missing measured chair")?;
        let point = pose.to_world(item.level, item.at);
        let id = fixture(venue, slot.slot);
        ensure!(
            identity.key == chair_key(&entry.id, ordinal)
                && item.room == "shop"
                && item.asset == "items/cafe_chair"
                && point
                    .iter()
                    .zip(slot.pos)
                    .all(|(a, b)| (a - b).abs() < 1e-6)
                && pan == [slot.pos[0], slot.pos[1] + 0.46, slot.pos[2]]
                && life
                    .interactions
                    .get(id)
                    .is_some_and(|c| c.point == pan && c.action == Use::Sit),
            "measured chair disagrees with its original placement"
        );
        if registry.controls(&slot.at) {
            for actor in registry.actors() {
                let expected = registry.allows(actor, &slot.at, Action::Sit);
                ensure!(
                    life.interactions
                        .property_allowed_actor(actor, id, Use::Sit)
                        == expected,
                    "chair contact permission mismatch"
                );
            }
            checked += 1;
        }
    }
    ensure!(
        checked > 0,
        "no measured chair covered by the enrolled policy"
    );
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::property_inventory::{mark_sit, plan_nodes};
    use eo_sim::{
        cafe::{CafeRecord, Placing},
        interaction::Interactions,
        property::{Access, Actor, Document, Principal, Scope, Tag},
    };

    #[test]
    fn lock_contention_is_not_withdrawal_and_same_shell_resume_mints_a_new_revision() {
        let snapshot = Snapshot::default();
        let mut held = snapshot.frame.lock().unwrap();
        let first = held.revisions.publish(17, None).unwrap();
        assert!(snapshot.sample().is_none());
        assert_eq!(held.revisions.publish(17, Some((17, first))), Some(first));
        snapshot.withdraw();
        assert!(snapshot.sample().unwrap().is_empty());
        let resumed = held.revisions.publish(17, None).unwrap();
        assert!(resumed > first);
        assert_eq!(
            held.revisions.publish(17, Some((17, resumed))),
            Some(resumed)
        );
        assert!(held.revisions.publish(18, Some((17, resumed))).unwrap() > resumed);
        assert!(held.revisions.publish(0, None).is_none());
        drop(held);
        assert!(snapshot.sample().unwrap().is_empty());
    }

    #[test]
    fn registering_twice_preserves_new_grants_and_a_failed_second_contact_rolls_back() {
        use eo_data::places::{DoorAnchor, Place, PlaceIndex, PlaceKind};
        use eo_sim::{
            Network, SignalTiming, Standards,
            stalls::{ParkingDims, StallRegistry},
            venues::VenueRegistry,
        };
        let plan = eo_kit::house_plans::all()
            .iter()
            .find(|p| p.id == "cafe-01")
            .unwrap();
        let building = &plan.needs.as_ref().unwrap().records[0];
        let record = CafeRecord::parse(include_str!(
            "../../../../public/data/interiors/cafe-01.json"
        ))
        .unwrap();
        let chairs = chair_addresses(building, plan, &record).unwrap();
        let layout = record.layout(
            building,
            &record.id,
            &Placing {
                origin: [0., 0., 0.],
                into: [0., 1.],
                mirrored: false,
            },
        );
        // Only the policy transaction is under test. The installed-city
        // proof separately requires the actual shell, fit and measured pans.
        let mut places: Vec<_> = (0..40)
            .map(|i| Place {
                id: i,
                building_id: i.to_string(),
                name: String::new(),
                kind: PlaceKind::Home,
                door: DoorAnchor {
                    pos: [i as f64 * 4., 4.],
                    normal: [0., 1.],
                },
                centroid: [i as f64 * 4., 2.],
                residential_units: 1,
                storeys: 1,
                open_hours: [0., 24.],
            })
            .collect();
        places.push(Place {
            id: 40,
            building_id: building.strip_prefix("sf-building-").unwrap().to_owned(),
            name: record.id.clone(),
            kind: PlaceKind::Cafe,
            door: DoorAnchor {
                pos: [layout.door_center[0], layout.door_center[2]],
                normal: layout.door_normal,
            },
            centroid: [0., 0.],
            residential_units: 0,
            storeys: 1,
            open_hours: record.hours.map(|h| h as f32),
        });
        for kind in [PlaceKind::Restaurant, PlaceKind::Workplace, PlaceKind::Home] {
            let mut other = places[40].clone();
            other.kind = kind;
            other.residential_units = u32::from(kind == PlaceKind::Home);
            places.push(other);
        }
        let mut duplicated = places.clone();
        let mut alias = places[40].clone();
        alias.building_id = building.clone();
        duplicated.push(alias);
        assert_eq!(
            cafe_tenant(&PlaceIndex::from_places(duplicated), building),
            None
        );
        let mut venues = VenueRegistry::new();
        let venue = venues.register(layout);
        let mut life = LifeSim::new(
            5,
            Arc::new(PlaceIndex::from_places(places)),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            venues,
        );
        let paths = eo_data::DataPaths::discover().unwrap();
        assert_eq!(unique_place(&life, building), Some(40));
        let network =
            Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        life.populate_near(&network, [0., 0.], 300., 40, 9.);
        let citizen = &life.citizens[0];
        let owner = Actor {
            resident: citizen.id,
            household: citizen.profile.household_id,
        };
        let mut nodes = plan_nodes(building, plan).unwrap();
        mark_sit(building, plan, &mut nodes).unwrap();
        let tags = [0, 1].map(|i| {
            let mut tag = Tag::new(nodes.iter().find(|n| n.at == chairs[&i]).unwrap());
            tag.access = Access::Private;
            tag.owner = Some(Principal::Resident(owner.resident));
            tag
        });
        let scope = Scope {
            map: "sf".into(),
            world: 0,
            seed: life.seed,
        };
        let registry = Registry::compile(
            Document {
                version: 1,
                scope: scope.clone(),
                tags: tags.into(),
            },
            &scope,
            nodes,
            &[owner],
        )
        .unwrap();
        life.install_properties(registry, &scope).unwrap();
        let room = life.venues.get(venue).unwrap();
        life.interactions.sync_venue(room);
        let seats: Vec<_> = room
            .slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .take(2)
            .map(|s| (s.id, s.pos))
            .collect();
        let room_at = chairs[&0].parent().unwrap();
        let room_witness = life
            .property_registry()
            .unwrap()
            .node(&room_at)
            .unwrap()
            .witness();
        let seat_witness = life
            .property_registry()
            .unwrap()
            .node(&chairs[&0])
            .unwrap()
            .witness();
        let sample = |revision| LoadedProperty {
            place: 40,
            venue,
            revision,
            at: room_at.clone(),
            witness: room_witness.clone(),
            slots: seats
                .iter()
                .enumerate()
                .map(|(i, &(slot, pos))| LoadedSlot {
                    slot,
                    pos,
                    at: chairs[&i].clone(),
                    witness: seat_witness.clone(),
                    kind: SmartSlotKind::CafeSeat,
                })
                .collect(),
        };
        let ids = [fixture(venue, seats[0].0), fixture(venue, seats[1].0)];
        for revision in [17, 18] {
            assert_eq!(publish(&mut life, sample(revision)).unwrap(), 2);
            assert!(life.property_station(&life.citizens[0], 40, venue, seats[0].0));
            for other in [41, 42, 43] {
                assert!(!life.property_station(&life.citizens[0], other, venue, seats[0].0));
            }
            assert!(
                ids.iter().all(|&id| life
                    .interactions
                    .property_allowed_actor(owner, id, Use::Sit))
            );
        }
        assert!(!unload(&mut life, venue, 17));
        assert!(unload(&mut life, venue, 18));
        assert!(
            ids.iter().all(|&id| !life
                .interactions
                .property_allowed_actor(owner, id, Use::Sit))
        );
        assert_eq!(publish(&mut life, sample(19)).unwrap(), 2);
        assert!(
            ids.iter().all(|&id| life
                .interactions
                .property_allowed_actor(owner, id, Use::Sit))
        );
        let snapshot = Snapshot::default();
        let held = snapshot.frame.lock().unwrap();
        assert_eq!(snapshot.update(&mut life).unwrap(), 0);
        assert_eq!(life.observed_property(40).unwrap().revision, 19);
        assert!(
            ids.iter().all(|&id| life
                .interactions
                .property_allowed_actor(owner, id, Use::Sit))
        );
        snapshot.withdraw();
        assert_eq!(snapshot.update(&mut life).unwrap(), 0);
        assert!(life.observed_property(40).is_none());
        drop(held);
        // Remove only the second physical contact. The otherwise valid
        // site succeeds, the first grant succeeds and the second must fail.
        let first = life.interactions.get(ids[0]).unwrap().clone();
        life.interactions.remove_venue(venue);
        assert!(life.interactions.advertise(first));
        assert!(life.interactions.get(ids[1]).is_none());
        assert!(publish(&mut life, sample(20)).is_err());
        assert!(life.observed_property(40).is_none());
        assert!(
            ids.iter().all(|&id| !life
                .interactions
                .property_allowed_actor(owner, id, Use::Sit))
        );
    }

    #[test]
    fn two_authored_chairs_on_the_same_mesh_keep_separate_contact_grants() {
        let plan = eo_kit::house_plans::all()
            .iter()
            .find(|p| p.id == "cafe-01")
            .unwrap();
        let building = &plan.needs.as_ref().unwrap().records[0];
        let mut nodes = plan_nodes(building, plan).unwrap();
        assert_eq!(mark_sit(building, plan, &mut nodes).unwrap(), 6);
        assert_eq!(mark_sit(building, plan, &mut nodes).unwrap(), 6);
        let record = CafeRecord::parse(include_str!(
            "../../../../public/data/interiors/cafe-01.json"
        ))
        .unwrap();
        let chairs = chair_addresses(building, plan, &record).unwrap();
        assert_eq!(
            chairs.keys().copied().collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 6]
        );
        let first = nodes.iter().find(|n| n.at == chairs[&0]).unwrap();
        let second = nodes.iter().find(|n| n.at == chairs[&1]).unwrap();
        assert_eq!(first.asset, second.asset);
        assert_eq!(first.possible, [Action::Sit]);
        assert_ne!(chair_key(building, 0), chair_key(building, 1));
        let roster = [
            Actor {
                resident: 8,
                household: 1,
            },
            Actor {
                resident: 547,
                household: 2,
            },
        ];
        let mut a = Tag::new(first);
        a.access = Access::Private;
        a.owner = Some(Principal::Resident(roster[0].resident));
        let mut b = Tag::new(second);
        b.access = Access::Private;
        b.owner = Some(Principal::Resident(roster[1].resident));
        let scope = Scope {
            map: "sf".into(),
            world: 0,
            seed: 4524,
        };
        let registry = Registry::compile(
            Document {
                version: 1,
                scope: scope.clone(),
                tags: vec![a, b],
            },
            &scope,
            nodes,
            &roster,
        )
        .unwrap();
        // Exercise the actual native fixture builder in the record's local
        // frame. This is an access test, not a claim of live map installation.
        let layout = record.layout(
            building,
            &record.id,
            &Placing {
                origin: [0., 0., 0.],
                into: [0., 1.],
                mirrored: false,
            },
        );
        let room = Venue::from_layout(7, layout);
        let mut interactions = Interactions::default();
        interactions.sync_venue(&room);
        let ids: Vec<_> = room
            .slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .take(2)
            .map(|s| fixture(room.id, s.id))
            .collect();
        for (index, &id) in ids.iter().enumerate() {
            interactions.block_property_contact(id);
            assert!(!interactions.property_allowed(roster[index].resident, id, Use::Sit));
            interactions
                .bind_property(&registry, id, &chairs[&index])
                .unwrap();
            assert!(interactions.property_allowed(roster[index].resident, id, Use::Sit));
            assert!(!interactions.property_allowed(roster[1 - index].resident, id, Use::Sit));
        }
        assert!(interactions.unbind_property(ids[0]));
        assert!(!interactions.property_allowed(roster[0].resident, ids[0], Use::Sit));
        assert!(interactions.property_allowed(roster[1].resident, ids[1], Use::Sit));
    }

    #[test]
    fn unsupported_and_relabelled_seats_do_not_acquire_sit() {
        let mut plan = eo_kit::house_plans::all()
            .iter()
            .find(|p| p.id == "cafe-01")
            .unwrap()
            .clone();
        let building = plan.needs.as_ref().unwrap().records[0].clone();
        let record = CafeRecord::parse(include_str!(
            "../../../../public/data/interiors/cafe-01.json"
        ))
        .unwrap();
        assert!(chair_addresses("unrelated", &plan, &record).is_err());
        let chair = plan
            .placements
            .iter_mut()
            .find(|p| p.id == "seat-0")
            .unwrap();
        chair.id = "seat-00".into();
        assert!(chair_addresses(&building, &plan, &record).is_err());
        let chair = plan
            .placements
            .iter_mut()
            .find(|p| p.id == "seat-00")
            .unwrap();
        chair.id = "seat-0".into();
        chair.at[0] += 0.01;
        assert!(chair_addresses(&building, &plan, &record).is_err());
    }
}
