//! Policy and physical registration are separate. A property declaration
//! never creates a room, places a resident, or claims an interaction slot.
use super::{
    Citizen, CitizenId, LifeSim, PlaceId, PlaceKind, SlotId, SmartSlotKind, VenueId, VenueKind,
};
use crate::property::{Action, Actor, Address, Registry, Scope, Witness};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// One live placement sampled by the room loader. The address and witness
/// refer to an actual installed object, not a name guessed from a slot kind.
pub struct LoadedSlot {
    pub slot: SlotId,
    pub at: Address,
    pub witness: Witness,
    pub kind: SmartSlotKind,
    pub pos: [f64; 3],
}

/// A single observed ground-floor space and its exact physical stations.
/// Revisions must increase across unloads, including identical re-openings.
pub struct LoadedProperty {
    pub place: PlaceId,
    pub venue: VenueId,
    pub revision: u64,
    pub at: Address,
    pub witness: Witness,
    pub slots: Vec<LoadedSlot>,
}

struct Member {
    actor: Actor,
    walker: u32,
    index: usize,
}

struct Site {
    observed: LoadedProperty,
    live: bool,
    door: [f64; 3],
    inside: [f64; 3],
    outside: [f64; 3],
    normal: [f64; 2],
    slot_count: usize,
}

#[derive(Default)]
pub(crate) struct PropertyAccess {
    registry: Option<Registry>,
    catalog: Option<Arc<eo_data::places::PlaceIndex>>,
    members: HashMap<CitizenId, Member>,
    /// Only addresses with at least one explicit tag enter this index.
    buildings: HashMap<String, String>,
    spaces: HashSet<String>,
    object_actions: HashMap<String, HashSet<Action>>,
    sites: HashMap<PlaceId, Site>,
}

fn key(id: &str) -> &str {
    id.strip_prefix("sf-building-").unwrap_or(id)
}

fn within(space: &Address, at: &Address) -> bool {
    space.building == at.building
        && space.level.is_none_or(|level| at.level == Some(level))
        && space
            .room
            .as_ref()
            .is_none_or(|room| at.room.as_ref() == Some(room))
}

fn matches_witness(registry: &Registry, at: &Address, observed: &Witness) -> bool {
    registry
        .node(at)
        .is_some_and(|node| node.witness() == *observed)
}

fn action(kind: SmartSlotKind) -> Action {
    match kind {
        SmartSlotKind::HomeBed => Action::Sleep,
        SmartSlotKind::OfficeDesk
        | SmartSlotKind::CafeCounter
        | SmartSlotKind::CheckoutRegisterCashier => Action::Work,
        SmartSlotKind::CafeSeat => Action::Sit,
        SmartSlotKind::HomeDoor => Action::Open,
        SmartSlotKind::CheckoutRegisterShopper => Action::Pay,
        _ => Action::Use,
    }
}

fn suited(kind: PlaceKind, room: VenueKind) -> bool {
    matches!(
        (kind, room),
        (PlaceKind::Home, VenueKind::House)
            | (PlaceKind::Workplace | PlaceKind::School, VenueKind::Office)
            | (
                PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Bar,
                VenueKind::Cafe
            )
            | (PlaceKind::Supermarket, VenueKind::Supermarket)
    )
}

impl LifeSim {
    pub fn property_registry(&self) -> Option<&Registry> {
        self.properties.registry.as_ref()
    }

    /// Install a compiled policy only in its original world and against
    /// the live residents who supplied its roster. A failed install cannot
    /// replace a working policy or leave any partial physical bindings.
    pub fn install_properties(&mut self, registry: Registry, scope: &Scope) -> Result<()> {
        let actual = registry.scope();
        ensure!(
            actual.map == scope.map
                && actual.world == scope.world
                && actual.seed == scope.seed
                && actual.seed == self.seed,
            "wrong property world"
        );
        ensure!(
            self.properties.registry.is_none(),
            "property registry already installed"
        );
        let mut next = PropertyAccess::default();
        let mut walkers = HashSet::new();
        let mut duplicate_walkers = HashSet::new();
        for (index, c) in self.citizens.iter().enumerate() {
            if !walkers.insert(c.walker_id) {
                duplicate_walkers.insert(c.walker_id);
            }
            let Some(actor) = registry.known(c.id) else {
                continue;
            };
            ensure!(
                c.profile.household_id == actor.household
                    && c.walker_id != crate::output::ID_NONE
                    && !next.members.contains_key(&c.id),
                "changed property resident identity"
            );
            next.members.insert(
                c.id,
                Member {
                    actor,
                    walker: c.walker_id,
                    index,
                },
            );
        }
        ensure!(
            next.members.len() == registry.actors().count()
                && next
                    .members
                    .values()
                    .all(|m| !duplicate_walkers.contains(&m.walker)),
            "unknown property resident or duplicate walker"
        );
        for tag in registry.tags() {
            let building = &tag.at.building;
            let bare = key(building);
            ensure!(
                !bare.is_empty() && bare == bare.trim() && key(bare) == bare,
                "invalid property building"
            );
            ensure!(
                next.buildings.get(bare).is_none_or(|name| name == building),
                "ambiguous property building aliases"
            );
            next.buildings.insert(bare.to_owned(), building.clone());
            if tag.at.object.is_none() {
                next.spaces.insert(bare.to_owned());
            } else if tag.at.part.is_none() {
                let node = registry.node(&tag.at).context("missing tagged object")?;
                let actions = next.object_actions.entry(bare.to_owned()).or_default();
                actions.extend(node.possible.iter().copied());
                if let Some(explicit) = &tag.actions {
                    actions.extend(explicit.iter().copied());
                }
            }
        }
        next.catalog = Some(self.places.clone());
        next.registry = Some(registry);
        self.properties = next;
        Ok(())
    }

    pub(super) fn property_actor(&self, c: &Citizen) -> Option<Actor> {
        let m = self.properties.members.get(&c.id)?;
        let live = self.citizens.get(m.index)?;
        (live.id == c.id
            && live.walker_id == m.walker
            && c.walker_id == m.walker
            && live.profile.household_id == m.actor.household
            && c.profile.household_id == m.actor.household)
            .then_some(m.actor)
    }

    fn property_identity(&self, place: PlaceId, venue: VenueId, building: &str) -> bool {
        let Some(p) = self.places.get(place) else {
            return false;
        };
        let Some(v) = self.venues.get(venue) else {
            return false;
        };
        let bare = key(building);
        p.id == place
            && key(&p.building_id) == bare
            && (p.kind != PlaceKind::Home || p.residential_units == 1)
            && v.id == venue
            && key(&v.building_id) == bare
            && suited(p.kind, v.kind)
            && self.venues.by_building(bare) == Some(venue)
            && self
                .venues
                .all()
                .iter()
                .all(|other| other.id == venue || key(&other.building_id) != bare)
            && self
                .properties
                .catalog
                .as_ref()
                .is_some_and(|catalog| Arc::ptr_eq(catalog, &self.places))
    }

    pub fn observed_property(&self, place: PlaceId) -> Option<&LoadedProperty> {
        let site = self.properties.sites.get(&place)?;
        let observed = &site.observed;
        let v = self.venues.get(observed.venue)?;
        if !site.live
            || v.door_center != site.door
            || v.entrance_inside != site.inside
            || v.entrance_outside != site.outside
            || v.door_normal != site.normal
            || v.slots.len() != site.slot_count
            || v.floor_y != site.door[1]
            || !self.property_identity(place, observed.venue, &observed.at.building)
        {
            return None;
        }
        Some(observed)
    }

    pub fn bind_property_space(&mut self, site: LoadedProperty) -> Result<()> {
        let registry = self
            .property_registry()
            .context("missing property registry")?;
        let key_id = key(&site.at.building);
        let v = self
            .venues
            .get(site.venue)
            .context("missing physical property room")?;
        let qualified = format!("sf-building-{key_id}");
        let mut addresses = self
            .places
            .by_building(key_id)
            .iter()
            .chain(self.places.by_building(&qualified))
            .copied();
        // The cook and catalog deliberately have different identifiers for
        // an installed shop. Restrict the exception to this exact plan, role
        // and occupied space. A home or restaurant in the same building must
        // not gain the shop's entrance, slots, or service on that basis.
        let fitted_shop = registry.scope().map=="sf"
            && v.kind==VenueKind::Cafe && v.cafe.is_some()
            && site.witness.plan.as_deref()==Some("cafe-01")
            && site.at.room.as_deref()==Some("shop");
        ensure!(
            if fitted_shop {
                crate::property::cafe_tenant(&self.places,key_id)==Some(site.place)
            } else {
                addresses.next()==Some(site.place) && addresses.all(|id|id==site.place)
            },
            "ambiguous property address"
        );
        ensure!(
            site.revision != 0
                && site.at.object.is_none()
                && site.at.part.is_none()
                && site.at.level == Some(0)
                && site.at.room.is_some()
                && self.properties.buildings.get(key_id) == Some(&site.at.building)
                && matches_witness(registry, &site.at, &site.witness)
                && registry
                    .node(&site.at)
                    .is_some_and(|node| node.possible.contains(&Action::Enter))
                && site
                    .witness
                    .plan
                    .as_ref()
                    .is_some_and(|plan| !plan.is_empty())
                && self.property_identity(site.place, site.venue, &site.at.building),
            "unverified or ambiguous property room"
        );
        ensure!(
            v.floor_y.is_finite()
                && v.door_center[1] == v.floor_y
                && v.door_center
                    .iter()
                    .chain(&v.entrance_inside)
                    .chain(&v.entrance_outside)
                    .chain(&v.door_normal)
                    .all(|x| x.is_finite())
                && site.slots.len() <= v.slots.len(),
            "invalid property room geometry"
        );
        let mut slots = HashSet::new();
        let mut objects = HashSet::new();
        for slot in &site.slots {
            let s = v
                .slots
                .get(slot.slot as usize)
                .context("missing physical station")?;
            ensure!(
                slots.insert(slot.slot)
                    && objects.insert(&slot.at)
                    && slot.at.object.is_some()
                    && slot.at.part.is_none()
                    && slot.at.level == Some(0)
                    && within(&site.at, &slot.at)
                    && slot.witness.plan == site.witness.plan
                    && matches_witness(registry, &slot.at, &slot.witness)
                    && registry
                        .node(&slot.at)
                        .is_some_and(|node| node.possible.contains(&action(slot.kind)))
                    && s.id == slot.slot
                    && s.kind == slot.kind
                    && s.pos == slot.pos
                    && s.pos.iter().all(|x| x.is_finite())
                    && s.heading.is_finite(),
                "unverified or duplicate property station"
            );
        }
        if let Some(old) = self.properties.sites.get(&site.place) {
            ensure!(
                site.revision > old.observed.revision,
                "stale property revision"
            );
            self.interactions
                .unbind_venue_properties(old.observed.venue);
        }
        let place = site.place;
        self.properties.sites.insert(
            place,
            Site {
                observed: site,
                live: true,
                door: v.door_center,
                inside: v.entrance_inside,
                outside: v.entrance_outside,
                normal: v.door_normal,
                slot_count: v.slots.len(),
            },
        );
        Ok(())
    }

    /// A delayed unload from an old shell cannot revoke a newer observation.
    pub fn unload_property_space(&mut self, place: PlaceId, revision: u64) -> bool {
        let Some(site) = self.properties.sites.get_mut(&place) else {
            return false;
        };
        if !site.live || site.observed.revision != revision {
            return false;
        }
        site.live = false;
        self.interactions
            .unbind_venue_properties(site.observed.venue);
        true
    }

    /// A tag on a chair does not close the entire building. Any explicit
    /// space boundary, however, requires the matching live room for entry.
    pub fn property_allows(&self, c: &Citizen, place: PlaceId) -> bool {
        let Some(registry) = self.property_registry() else {
            return true;
        };
        if !self
            .properties
            .catalog
            .as_ref()
            .is_some_and(|catalog| Arc::ptr_eq(catalog, &self.places))
        {
            return false;
        }
        let Some(p) = self.places.get(place) else {
            return false;
        };
        if !self.properties.spaces.contains(key(&p.building_id)) {
            return true;
        }
        let Some(site) = self.observed_property(place) else {
            return false;
        };
        self.property_actor(c)
            .is_some_and(|actor| registry.allows(actor, &site.at, Action::Enter))
    }

    /// Check a dispatch request before pinning or materializing a resident.
    pub fn property_dispatch(&self, who: CitizenId, place: PlaceId) -> bool {
        if self.property_registry().is_none() {
            return true;
        }
        let Some(p) = self.places.get(place) else {
            return false;
        };
        if self
            .properties
            .catalog
            .as_ref()
            .is_none_or(|catalog| !Arc::ptr_eq(catalog, &self.places))
        {
            return false;
        }
        if !self.properties.spaces.contains(key(&p.building_id)) {
            return true;
        }
        self.properties
            .members
            .get(&who)
            .and_then(|m| self.citizens.get(m.index))
            .is_some_and(|c| c.id == who && self.property_allows(c, place))
    }

    /// Check a candidate before scoring or claiming it, and check again on
    /// arrival. A policy grant never substitutes for a claim or a clear path.
    pub fn property_station(
        &self,
        c: &Citizen,
        place: PlaceId,
        venue: VenueId,
        slot: SlotId,
    ) -> bool {
        let Some(registry) = self.property_registry() else {
            return true;
        };
        if !self.property_allows(c, place) {
            return false;
        }
        let Some(p) = self.places.get(place) else {
            return false;
        };
        if !self.properties.buildings.contains_key(key(&p.building_id)) {
            return true;
        }
        let Some(s) = self
            .venues
            .get(venue)
            .and_then(|v| v.slots.get(slot as usize))
        else {
            return false;
        };
        if s.id != slot
            || !s.heading.is_finite()
            || !s.pos.iter().all(|x| x.is_finite())
            || (!s.is_free() && s.occupant != c.id)
            || self.property_actor(c).is_none()
            || !self.property_identity(place, venue, &p.building_id)
        {
            return false;
        }
        let capability = action(s.kind);
        let controlled = self
            .properties
            .object_actions
            .get(key(&p.building_id))
            .is_some_and(|actions| actions.contains(&capability));
        let Some(site) = self.observed_property(place) else {
            return !controlled && !self.properties.spaces.contains(key(&p.building_id));
        };
        if site.venue != venue {
            return false;
        }
        let Some(mark) = site.slots.iter().find(|s| s.slot == slot) else {
            return !controlled;
        };
        if s.kind != mark.kind || s.pos != mark.pos {
            return false;
        }
        !registry.controls(&mark.at)
            || self
                .property_actor(c)
                .is_some_and(|actor| registry.allows(actor, &mark.at, capability))
    }

    /// An in-flight claim needs the same owner and mark on each check. This
    /// works even while step_citizen has temporarily taken the active leg.
    pub fn property_occupancy(
        &self,
        c: &Citizen,
        place: PlaceId,
        venue: VenueId,
        slot: SlotId,
    ) -> bool {
        if self.property_registry().is_none() {
            return true;
        }
        if !self.property_station(c, place, venue, slot) {
            return false;
        }
        let id = crate::interaction::fixture(venue, slot);
        self.venues
            .get(venue)
            .and_then(|v| v.slots.get(slot as usize))
            .is_some_and(|s| s.occupant == c.id)
            && self
                .interactions
                .get(id)
                .is_none_or(|contact| self.interactions.property_allowed(c.id, id, contact.action))
    }

    /// A declaration can suggest an address only when a single actual site
    /// supports that resident's role. Ownership and guest grants are not jobs
    /// or tenancies. This lookup never changes a citizen's native assignment.
    pub fn property_assignment(&self, c: &Citizen, kind: PlaceKind) -> Option<PlaceId> {
        let registry = self.property_registry()?;
        let actor = self.property_actor(c)?;
        if !matches!(kind, PlaceKind::Home | PlaceKind::Workplace) {
            return None;
        }
        let mut answer = None;
        for &place in self.properties.sites.keys() {
            if self.places.get(place)?.kind != kind || !self.property_allows(c, place) {
                continue;
            }
            let site = self.observed_property(place)?;
            let assigned = registry.tags().any(|tag| {
                if tag.at.object.is_some() || !within(&tag.at, &site.at) {
                    return false;
                }
                if kind == PlaceKind::Workplace {
                    tag.workers.contains(&actor.resident)
                } else {
                    tag.residents.iter().any(|person| person.matches(actor))
                }
            });
            if assigned && answer.replace(place).is_some() {
                return None;
            }
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cafe::tests::town_seed,
        property::{Access, Document, Node, Principal, SCHEMA, Tag},
        venues::house_layout,
    };

    fn setup(home: bool) -> (LifeSim, LoadedProperty) {
        let (_, mut life, _, _) = town_seed(0., 5);
        let place = if home {
            life.citizens[0].home_place
        } else {
            life.citizens[0].work_place
        };
        let address = life.places.get(place).unwrap();
        let mut layout = house_layout(
            &address.building_id,
            "observed",
            address.door.pos,
            address.door.normal,
            2.,
        );
        let kind = if home {
            SmartSlotKind::HomeBed
        } else {
            SmartSlotKind::OfficeDesk
        };
        if !home {
            layout.kind = VenueKind::Office;
        }
        layout
            .slots
            .retain(|slot| slot.kind == kind || slot.kind == SmartSlotKind::CafeSeat);
        layout.slots.sort_by_key(|slot| slot.kind != kind);
        let venue = life.venues.register(layout);
        let building = Address::building(format!("sf-building-{}", address.building_id));
        let level = Address {
            level: Some(0),
            ..building.clone()
        };
        let room = Address {
            room: Some("main".into()),
            ..level.clone()
        };
        let object = Address {
            object: Some("station".into()),
            ..room.clone()
        };
        let node = |at: Address, kind: &str, a: Action| Node {
            at,
            name: kind.into(),
            kind: kind.into(),
            asset: None,
            plan: Some("observed-plan".into()),
            possible: vec![a],
        };
        let nodes = vec![
            node(building, "building", Action::Enter),
            node(level, "floor", Action::Enter),
            node(room, "room", Action::Enter),
            node(object, "furniture", action(kind)),
        ];
        let owner = &life.citizens[0];
        let other = life
            .citizens
            .iter()
            .find(|c| c.profile.household_id != owner.profile.household_id)
            .unwrap();
        let actors = [owner, other].map(|c| Actor {
            resident: c.id,
            household: c.profile.household_id,
        });
        let mut threshold = Tag::new(&nodes[0]);
        threshold.access = Access::Private;
        if home {
            threshold
                .residents
                .push(Principal::Household(actors[0].household));
        } else {
            threshold.workers.push(actors[0].resident);
        }
        let mut station = Tag::new(&nodes[3]);
        station.access = Access::Private;
        station.owner = Some(Principal::Resident(actors[0].resident));
        let scope = Scope {
            map: "fixture".into(),
            world: 3,
            seed: life.seed,
        };
        let doc = Document {
            version: SCHEMA,
            scope: scope.clone(),
            tags: vec![threshold, station],
        };
        let site = LoadedProperty {
            place,
            venue,
            revision: 1,
            at: nodes[2].at.clone(),
            witness: nodes[2].witness(),
            slots: vec![LoadedSlot {
                slot: 0,
                at: nodes[3].at.clone(),
                witness: nodes[3].witness(),
                kind,
                pos: life.venues.get(venue).unwrap().slots[0].pos,
            }],
        };
        let registry = Registry::compile(doc, &scope, nodes, &actors).unwrap();
        life.install_properties(registry, &scope).unwrap();
        (life, site)
    }

    #[test]
    fn only_a_live_witness_grants_the_assigned_resident_or_worker_a_station() {
        for home in [true, false] {
            let (mut life, site) = setup(home);
            let (place, venue) = (site.place, site.venue);
            let kind = life.places.get(place).unwrap().kind;
            let actor = life.citizens[0].clone();
            let visitor = life
                .citizens
                .iter()
                .find(|c| c.profile.household_id != actor.profile.household_id)
                .unwrap()
                .clone();
            assert!(!life.property_allows(&actor, place));
            assert!(life.property_assignment(&actor, kind).is_none());
            assert!(!life.property_station(&actor, place, venue, 0));
            assert!(!life.property_dispatch(actor.id, place));
            life.bind_property_space(site).unwrap();
            assert!(life.property_allows(&actor, place));
            assert!(life.property_dispatch(actor.id, place));
            assert!(!life.property_dispatch(visitor.id, place));
            assert!(life.property_station(&actor, place, venue, 0));
            assert!(life.property_station(&actor, place, venue, 1));
            assert!(!life.property_station(&visitor, place, venue, 1));
            assert!(!life.property_occupancy(&actor, place, venue, 0));
            life.venues.get_mut(venue).unwrap().slots[0].occupant = actor.id;
            assert!(life.property_occupancy(&actor, place, venue, 0));
            assert_eq!(life.property_assignment(&actor, kind), Some(place));
            assert!(!life.property_allows(&visitor, place));
            assert!(!life.property_station(&visitor, place, venue, 0));
            assert!(life.property_assignment(&visitor, kind).is_none());
            assert!(life.property_allows(&visitor, 0));
            assert_eq!(life.citizens[0].home_place, actor.home_place);
            assert_eq!(life.citizens[0].work_place, actor.work_place);
            life.venues.get_mut(venue).unwrap().slots[0].occupant = visitor.id;
            assert!(!life.property_station(&actor, place, venue, 0));
            assert!(!life.property_occupancy(&actor, place, venue, 0));
            life.citizens[0].walker_id += 100;
            assert!(!life.property_allows(&actor, place));
        }
    }

    #[test]
    fn a_new_revision_or_unload_revokes_the_live_contact_and_inflight_claim() {
        use crate::interaction::{Use, fixture};
        let (mut life, site) = setup(true);
        let (place, venue) = (site.place, site.venue);
        let actor = life.citizens[0].clone();
        let at = site.slots[0].at.clone();
        life.bind_property_space(site).unwrap();
        life.venues.get_mut(venue).unwrap().slots[0].occupant = actor.id;
        life.interactions
            .sync_venue(life.venues.get(venue).unwrap());
        let id = fixture(venue, 0);
        let registry = life.properties.registry.as_ref().unwrap();
        life.interactions.bind_property(registry, id, &at).unwrap();
        assert!(life.interactions.property_allowed(actor.id, id, Use::Rest));
        assert!(life.property_occupancy(&actor, place, venue, 0));
        let (_, mut fresh) = setup(true);
        fresh.revision = 2;
        life.bind_property_space(fresh).unwrap();
        assert!(!life.interactions.property_allowed(actor.id, id, Use::Rest));
        assert!(!life.property_occupancy(&actor, place, venue, 0));
        let registry = life.properties.registry.as_ref().unwrap();
        life.interactions.bind_property(registry, id, &at).unwrap();
        assert!(life.property_occupancy(&actor, place, venue, 0));
        assert!(!life.unload_property_space(place, 1));
        assert!(life.interactions.property_allowed(actor.id, id, Use::Rest));
        assert!(life.unload_property_space(place, 2));
        assert!(!life.interactions.property_allowed(actor.id, id, Use::Rest));
        assert!(life.observed_property(place).is_none());
        assert!(!life.property_dispatch(actor.id, place));
        assert!(!life.property_occupancy(&actor, place, venue, 0));
    }

    #[test]
    fn stale_or_reused_sites_cannot_restore_a_missing_room() {
        let (mut life, mut site) = setup(true);
        let (place, venue) = (site.place, site.venue);
        let actor = life.citizens[0].clone();
        site.slots[0].pos[0] += 0.25;
        assert!(life.bind_property_space(site).is_err());
        assert!(!life.property_allows(&actor, place));
        let (_, site) = setup(true);
        life.bind_property_space(site).unwrap();
        assert!(life.unload_property_space(place, 1));
        assert!(!life.property_allows(&actor, place));
        let (_, site) = setup(true);
        assert!(life.bind_property_space(site).is_err());
        let (_, mut fresh) = setup(true);
        fresh.revision = 2;
        life.bind_property_space(fresh).unwrap();
        assert!(!life.unload_property_space(place, 1));
        assert!(life.property_station(&actor, place, venue, 0));
        life.venues.get_mut(venue).unwrap().slots[0].pos[2] += 0.2;
        assert!(!life.property_station(&actor, place, venue, 0));
        life.venues.get_mut(venue).unwrap().door_center[2] += 0.1;
        assert!(!life.property_allows(&actor, place));
    }

    #[test]
    fn an_address_alias_and_wrong_plan_cannot_bind_a_station() {
        let (mut life, mut site) = setup(false);
        let place = site.place;
        let actor = life.citizens[0].clone();
        site.witness.plan = Some("other-plan".into());
        assert!(life.bind_property_space(site).is_err());
        let (_, site) = setup(false);
        let mut alias = life.places.get(place).unwrap().clone();
        alias.building_id = site.at.building.clone();
        let alias_id = Arc::make_mut(&mut life.places).push_place(alias);
        assert!(life.bind_property_space(site).is_err());
        assert!(!life.property_allows(&actor, place));
        assert!(!life.property_allows(&actor, alias_id));
    }
}
