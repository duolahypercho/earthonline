//! Preflight explicit property assignments on a disposable, unstepped
//! population. The result is input to normal generation in a fresh world.
use super::assignments::Assignments;
use super::{AgeGroup, Citizen, CitizenId, LifeSim, Occupation, PlaceId, PlaceKind, SmartSlotKind};
use crate::property::{Address, Principal, Scope};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

#[derive(Default)]
struct Targets {
    homes: HashMap<u32, PlaceId>,
    jobs: HashMap<CitizenId, PlaceId>,
}

fn pin(map: &mut HashMap<u32, PlaceId>, id: u32, place: PlaceId) -> Result<()> {
    ensure!(
        map.insert(id, place).is_none_or(|prior| prior == place),
        "conflicting property assignments for {id}"
    );
    Ok(())
}

impl LifeSim {
    fn property_target(&self, at: &Address, kind: PlaceKind) -> Result<PlaceId> {
        let bare = at
            .building
            .strip_prefix("sf-building-")
            .unwrap_or(&at.building);
        let qualified = format!("sf-building-{bare}");
        let mut ids = self
            .places
            .by_building(bare)
            .iter()
            .chain(self.places.by_building(&qualified))
            .copied();
        let place = ids.next().context("assigned property has no place")?;
        ensure!(
            ids.all(|id| id == place)
                && self.places.get(place).is_some_and(|p| p.id == place
                    && p.kind == kind
                    && (kind != PlaceKind::Home || p.residential_units == 1)),
            "ambiguous or incompatible property address"
        );
        let site = self
            .observed_property(place)
            .context("assigned property has no live room")?;
        ensure!(
            std::iter::successors(Some(site.at.clone()), Address::parent).any(|p| p == *at),
            "assignment is outside the observed space"
        );
        Ok(place)
    }

    fn targets(&self) -> Result<Targets> {
        let registry = self
            .property_registry()
            .context("missing property registry")?;
        let mut targets = Targets::default();
        for tag in registry.tags() {
            if !tag.residents.is_empty() {
                let place = self.property_target(&tag.at, PlaceKind::Home)?;
                for principal in &tag.residents {
                    let household = match *principal {
                        Principal::Resident(id) => {
                            registry.known(id).context("unknown tenant")?.household
                        }
                        Principal::Household(id) => id,
                    };
                    pin(&mut targets.homes, household, place)?;
                }
            }
            if !tag.workers.is_empty() {
                let place = self.property_target(&tag.at, PlaceKind::Workplace)?;
                for &id in &tag.workers {
                    pin(&mut targets.jobs, id, place)?;
                }
            }
        }
        Ok(targets)
    }

    fn check_property_job(&self, c: &Citizen, place: PlaceId) -> Result<()> {
        ensure!(
            c.profile.age_group == AgeGroup::Adult
                && matches!(
                    c.profile.occupation,
                    Occupation::Executive
                        | Occupation::OfficeWorker
                        | Occupation::DeliveryDriver
                        | Occupation::NightShiftWorker
                )
                && c.schedule
                    .iter()
                    .any(|b| b.place_kind == PlaceKind::Workplace
                        && b.place_id == c.work_place
                        && !b.is_cashier_shift
                        && !b.is_dog_walk),
            "resident {} has no compatible workplace shift",
            c.id
        );
        let site = self
            .observed_property(place)
            .context("missing assigned workplace")?;
        ensure!(
            self.property_allows(c, place)
                && site
                    .slots
                    .iter()
                    .any(|mark| mark.kind == SmartSlotKind::OfficeDesk
                        && self.property_station(c, place, site.venue, mark.slot)),
            "resident {} lacks a verified permitted work station",
            c.id
        );
        Ok(())
    }

    /// An author can select an address but cannot create a resident or job.
    /// The caller must hold the new-world archive lock and confirm there is
    /// no prior save before applying the returned manifest. Existing worlds
    /// restore their saved prefix without reinterpreting editorial tags.
    pub fn property_assignments(&self, scope: &Scope) -> Result<Option<Assignments>> {
        let Some(registry) = self.property_registry() else {
            return Ok(None);
        };
        ensure!(
            registry.scope() == scope && scope.seed == self.seed,
            "wrong assignment scope"
        );
        if !registry
            .tags()
            .any(|t| !t.residents.is_empty() || !t.workers.is_empty())
        {
            return Ok(None);
        }
        ensure!(
            !self.has_resident_archive()
                && !self.residents_have_ticked()
                && self.resident_clock() == 0.
                && self.pinned_citizens.is_empty()
                && !self.citizens.iter().any(|c| self.daily_resident(c.id)),
            "property assignments require a fresh, unenrolled preview"
        );
        let original = self.initial_assignments()?;
        ensure!(
            original.len() == self.citizens.len() && self.resident_count() == original.len(),
            "assignments require the original population only"
        );
        let targets = self.targets()?;
        let mut seen_homes = HashMap::new();
        let mut seen_jobs = 0;
        let mut result = Assignments::new(self.seed);
        for c in &self.citizens {
            let mut choices = original
                .choices(c.id)
                .context("missing generated choices")?;
            let mut expected = c.clone();
            let household = c.profile.household_id;
            if let Some(&home) = targets.homes.get(&household) {
                ensure!(
                    !c.profile.is_unhoused && self.property_allows(c, home),
                    "resident {} cannot enter the assigned home",
                    c.id
                );
                let old = self
                    .places
                    .get(choices.home)
                    .context("missing source home")?;
                let new = self.places.get(home).context("missing assigned home")?;
                // For these jobs generation derives wealth from housing.
                // Never silently change the biography or meal preferences.
                if matches!(
                    c.profile.occupation,
                    Occupation::Student | Occupation::OfficeWorker | Occupation::Retiree
                ) && c.profile.age_group == AgeGroup::Adult
                {
                    ensure!(
                        (old.home_affluence_hint() > 0.72) == (new.home_affluence_hint() > 0.72),
                        "assigned home changes resident wealth"
                    );
                }
                if choices.work == choices.home {
                    choices.work = home;
                }
                choices.home = home;
                expected.home_place = home;
                if c.work_place == c.home_place {
                    expected.work_place = home;
                }
                for block in &mut expected.schedule {
                    if block.place_kind == PlaceKind::Home {
                        block.place_id = home;
                    }
                }
                pin(&mut seen_homes, home, household)?;
            }
            if let Some(work) = c
                .profile
                .parent_id
                .and_then(|parent| targets.jobs.get(&parent))
            {
                // Children inherit the parent's raw choices, but their own
                // scheduled school and school/home fallback remain unchanged.
                choices.work = *work;
            }
            if let Some(&work) = targets.jobs.get(&c.id) {
                self.check_property_job(c, work)?;
                choices.work = work;
                expected.work_place = work;
                for block in &mut expected.schedule {
                    if block.place_kind == PlaceKind::Workplace {
                        block.place_id = work;
                    }
                }
                seen_jobs += 1;
            }
            result.push(&expected, choices)?;
        }
        ensure!(
            seen_homes.len() == targets.homes.len() && seen_jobs == targets.jobs.len(),
            "assignment omitted a household or employee"
        );
        for c in &self.citizens {
            let final_home = targets
                .homes
                .get(&c.profile.household_id)
                .copied()
                .unwrap_or(c.home_place);
            ensure!(
                seen_homes
                    .get(&final_home)
                    .is_none_or(|id| *id == c.profile.household_id),
                "assigned dwelling already belongs to a different household"
            );
        }
        result.validate(self.seed, &self.places)?;
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::super::property_access::{LoadedProperty, LoadedSlot};
    use super::*;
    use crate::{
        Network,
        cafe::tests::town_seed,
        property::{Access, Action, Actor, Document, Node, Registry, SCHEMA, Tag},
        stalls::{ParkingDims, StallRegistry},
        venues::{VenueKind, house_layout},
    };
    use std::sync::Arc;

    fn fresh(source: &LifeSim) -> LifeSim {
        let mut life = LifeSim::new(
            source.seed,
            source.places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            source.venues.clone(),
        );
        life.enable_social = false;
        life.enable_vehicles = false;
        life
    }

    fn room(
        life: &mut LifeSim,
        place: PlaceId,
        worker: CitizenId,
    ) -> (Vec<Node>, Tag, LoadedProperty) {
        let p = life.places.get(place).unwrap();
        let home = p.kind == PlaceKind::Home;
        let mut layout = house_layout(&p.building_id, "fixture", p.door.pos, p.door.normal, 0.);
        layout.kind = if home {
            VenueKind::House
        } else {
            VenueKind::Office
        };
        layout
            .slots
            .retain(|slot| !home && slot.kind == SmartSlotKind::OfficeDesk);
        let venue = life.venues.register(layout);
        let building = Address::building(format!("sf-building-{}", p.building_id));
        let floor = Address {
            level: Some(0),
            ..building.clone()
        };
        let room = Address {
            room: Some("main".into()),
            ..floor.clone()
        };
        let node = |at: Address, action: Action| Node {
            at,
            kind: "fixture".into(),
            name: "observed".into(),
            plan: Some("fixture-plan".into()),
            asset: None,
            possible: vec![action],
        };
        let mut nodes = vec![
            node(building, Action::Enter),
            node(floor, Action::Enter),
            node(room.clone(), Action::Enter),
        ];
        let mut tag = Tag::new(&nodes[0]);
        tag.access = Access::Private;
        let mut slots = Vec::new();
        if home {
            tag.residents.push(Principal::Household(
                life.citizens[worker as usize].profile.household_id,
            ));
        } else {
            tag.workers.push(worker);
            let desk = node(
                Address {
                    object: Some("desk".into()),
                    ..room.clone()
                },
                Action::Work,
            );
            slots.push(LoadedSlot {
                slot: 0,
                at: desk.at.clone(),
                witness: desk.witness(),
                kind: SmartSlotKind::OfficeDesk,
                pos: life.venues.get(venue).unwrap().slots[0].pos,
            });
            nodes.push(desk);
        }
        let site = LoadedProperty {
            place,
            venue,
            revision: 1,
            at: room,
            witness: nodes[2].witness(),
            slots,
        };
        (nodes, tag, site)
    }

    fn preview(
        ambiguous: bool,
        unsupported: bool,
    ) -> (Network, LifeSim, Scope, CitizenId, PlaceId, PlaceId) {
        let (net, source, _, _) = town_seed(0., 5);
        let mut life = fresh(&source);
        let mut office = life.places.get(41).unwrap().clone();
        office.building_id = "new-office".into();
        office.door.pos = [8., 12.];
        let other = Arc::make_mut(&mut life.places).push_place(office);
        life.arm_assignments(Assignments::new(life.seed)).unwrap();
        life.populate_near(&net, [0., 0.], 300., 40, 0.);
        let selected = life
            .citizens
            .iter()
            .find(|c| {
                c.profile.age_group == AgeGroup::Adult
                    && c.schedule
                        .iter()
                        .any(|b| b.place_kind == PlaceKind::Workplace)
                        != unsupported
            })
            .unwrap();
        let id = selected.id;
        let work = if selected.work_place == other {
            41
        } else {
            other
        };
        let home = *life
            .places
            .places_of_kind(PlaceKind::Home)
            .iter()
            .find(|&&id| life.citizens.iter().all(|c| c.home_place != id))
            .expect("a free property in the fixture");
        let mut nodes = Vec::new();
        let mut tags = Vec::new();
        let mut sites = Vec::new();
        let mut places = vec![home, work];
        if ambiguous {
            places.push(if work == other { 41 } else { other });
        }
        for place in places {
            let (inventory, tag, site) = room(&mut life, place, id);
            nodes.extend(inventory);
            tags.push(tag);
            sites.push(site);
        }
        let scope = Scope {
            map: "test-town".into(),
            world: 1,
            seed: life.seed,
        };
        let doc = Document {
            version: SCHEMA,
            scope: scope.clone(),
            tags,
        };
        let actors: Vec<_> = life
            .citizens
            .iter()
            .map(|c| Actor {
                resident: c.id,
                household: c.profile.household_id,
            })
            .collect();
        let registry = Registry::compile(doc, &scope, nodes, &actors).unwrap();
        life.install_properties(registry, &scope).unwrap();
        for site in sites {
            life.bind_property_space(site).unwrap();
        }
        (net, life, scope, id, home, work)
    }

    #[test]
    fn an_observed_home_and_desk_pin_only_a_fresh_native_household() {
        let (net, life, scope, id, home, work) = preview(false, false);
        let before = life.initial_assignments().unwrap().clone();
        let manifest = life.property_assignments(&scope).unwrap().unwrap();
        assert_eq!(before, *life.initial_assignments().unwrap());
        let mut next = fresh(&life);
        next.arm_assignments(manifest).unwrap();
        next.populate_near(&net, [0., 0.], 300., life.citizens.len(), 0.);
        next.initial_assignments().unwrap();
        let household = life.citizens[id as usize].profile.household_id;
        for (old, new) in life.citizens.iter().zip(&next.citizens) {
            assert_eq!(
                (old.id, old.walker_id, old.profile),
                (new.id, new.walker_id, new.profile)
            );
            assert_eq!(old.schedule.len(), new.schedule.len());
            if old.profile.household_id == household {
                assert_eq!(new.home_place, home);
                assert_eq!(new.pos, life.places.get(home).unwrap().door.pos);
                for (a, b) in old.schedule.iter().zip(&new.schedule) {
                    assert_eq!((a.start_hour, a.place_kind), (b.start_hour, b.place_kind));
                    if b.place_kind == PlaceKind::Home {
                        assert_eq!(b.place_id, home);
                    } else if b.place_kind == PlaceKind::Workplace {
                        assert_eq!(b.place_id, work);
                    } else {
                        assert_eq!(a, b);
                    }
                }
            } else {
                assert_eq!(old.schedule, new.schedule);
                assert_eq!(old.pos, new.pos);
            }
        }
        assert_eq!(next.citizens[id as usize].work_place, work);
    }

    #[test]
    fn an_unloaded_room_wrong_map_or_existing_daily_roster_rejects_the_manifest() {
        let (_, mut life, scope, id, home, _) = preview(false, false);
        let wrong = Scope {
            world: scope.world + 1,
            ..scope.clone()
        };
        assert!(life.property_assignments(&wrong).is_err());
        assert!(life.unload_property_space(home, 1));
        assert!(life.property_assignments(&scope).is_err());
        let (_, mut life, scope, _, _, _) = preview(false, false);
        life.set_daily_residents(&[id]).unwrap();
        assert!(life.property_assignments(&scope).is_err());
    }

    #[test]
    fn conflicting_workplaces_and_a_missing_job_cannot_create_a_new_shift() {
        for (ambiguous, unsupported) in [(true, false), (false, true)] {
            let (_, life, scope, _, _, _) = preview(ambiguous, unsupported);
            let original = life.initial_assignments().unwrap().clone();
            assert!(life.property_assignments(&scope).is_err());
            assert_eq!(life.initial_assignments().unwrap(), &original);
        }
    }
}
