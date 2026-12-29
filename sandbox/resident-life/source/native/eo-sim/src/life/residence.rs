//! Private address binding for a loaded front door. This layer neither
//! creates a venue nor establishes an indoor path, fixture or door grant.
use super::*;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
mod passage;

/// A fresh observation of one loaded entrance, in world metres. Revisions
/// increase on every load of the same building, including after unloading.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedResidence {
    pub building_id: String,
    pub units: u32,
    pub door: P2,
    pub outside: P2,
    pub normal: P2,
    pub floor_y: f64,
    pub level: u32,
    pub revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidenceAdmission {
    Unmanaged,
    Owner,
    Denied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    id: CitizenId,
    walker: u32,
    household: u32,
    home: PlaceId,
}

impl Owner {
    fn of(c: &Citizen) -> Self {
        Self {
            id: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            home: c.home_place,
        }
    }

    fn matches(self, c: &Citizen) -> bool {
        Self::of(c) == self && c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused
    }
}

struct Binding {
    owner: Owner,
    receipt: LoadedResidence,
    loaded: bool,
}

/// An unloaded binding retains its original identity and revision so a late
/// packet cannot reopen the door or transfer it to a different household.
#[derive(Default)]
pub(crate) struct ResidenceIndex {
    passages: HashMap<PlaceId, passage::Passage>,
    loaded_private: HashSet<PlaceId>,
    pub(super) curb_wait: HashMap<CitizenId, f64>,
    pub(super) departures: HashMap<CitizenId, (PlaceId, PlaceKind, P2)>,
    homes: HashMap<PlaceId, Binding>,
    buildings: HashMap<String, PlaceId>,
    survey: Option<Value>,
}

impl ResidenceIndex {
    pub(super) fn has_passages(&self) -> bool {
        !self.passages.is_empty() || !self.departures.is_empty() || !self.curb_wait.is_empty()
    }

    pub(super) fn awaiting_private_home(&self, place: PlaceId) -> bool {
        self.loaded_private.contains(&place) && !self.passages.contains_key(&place)
    }
}

fn key(id: &str) -> &str {
    id.strip_prefix("sf-building-").unwrap_or(id)
}

impl LoadedResidence {
    fn address(&self, places: &PlaceIndex) -> Result<PlaceId> {
        let bare = key(&self.building_id);
        ensure!(!bare.is_empty() && bare == bare.trim() && key(bare) == bare,
            "invalid residential building key");
        let qualified = format!("sf-building-{bare}");
        let mut ids = places.by_building(bare).iter()
            .chain(places.by_building(&qualified)).copied();
        let id = ids.next().context("residential address absent")?;
        ensure!(ids.all(|other| other == id), "ambiguous residential building");
        let p = places.get(id).context("missing residential place")?;
        ensure!(p.id == id && p.kind == PlaceKind::Home && key(&p.building_id) == bare
            && p.residential_units == 1 && self.units == 1,
            "one unambiguous residential unit required");
        ensure!(self.revision != 0 && self.level == 0 && self.floor_y.is_finite()
            && self.door.iter().chain(&self.outside).chain(&self.normal).all(|n| n.is_finite()),
            "invalid entrance observation");
        let [nx, nz] = self.normal;
        let [px, pz] = p.door.normal;
        let [dx, dz] = [self.outside[0] - self.door[0], self.outside[1] - self.door[1]];
        ensure!((nx.hypot(nz) - 1.).abs() <= 1e-5
            && (px.hypot(pz) - 1.).abs() <= 1e-5 && nx * px + nz * pz >= 0.99
            && (self.door[0] - p.door.pos[0]).hypot(self.door[1] - p.door.pos[1]) <= 0.10
            && (0.30..=2.).contains(&(dx * nx + dz * nz))
            && (dx * nz - dz * nx).abs() <= 0.10,
            "entrance does not match the residential frontage");
        Ok(id)
    }
}

impl LifeSim {
    /// Used on a change to the observed shells. A house outside the saved
    /// roster is normal scenery and must never be granted a resident.
    pub fn archived_home_keys(&self) -> Option<Vec<String>> {
        let members = self.archive_members()?;
        Some(self.citizens.iter().filter(|c| members.contains(&c.id))
            .filter_map(|c| self.places.get(c.home_place))
            .map(|p| key(&p.building_id).to_owned()).collect())
    }

    /// Complete set of assigned, physically present private fronts. An open
    /// shell can precede its measured layout by several worker cycles. Absence
    /// of the measurement must never authorize the legacy portal animation.
    pub fn set_loaded_private_homes(&mut self, assigned: &[PlaceId]) {
        let homes = &mut self.residences.loaded_private;
        homes.clear();
        homes.extend(assigned.iter().copied().filter(|&id| self.places.get(id)
            .is_some_and(|p| p.kind == PlaceKind::Home)));
    }

    pub fn residential_archive_ready(&self) -> bool {
        self.has_resident_archive()
    }

    pub fn record_home_survey(&mut self, observed: usize, active: usize, revision: u64,
        attempts: usize, rejected: &std::collections::BTreeMap<String, usize>) {
        self.residences.survey = Some(serde_json::json!({
            "observed": observed, "active": active, "revision": revision,
            "attempts": attempts, "rejected": rejected,
        }));
    }

    pub(crate) fn home_survey(&self) -> Option<&Value> { self.residences.survey.as_ref() }

    /// Bind one enrolled owner. Empty input uses the active archive cohort.
    /// A duplicate live observation is harmless. No registration changes a
    /// citizen's position, schedule, venue, claims or physical door state.
    pub fn register_residence(
        &mut self,
        receipt: LoadedResidence,
        enrolled: &[CitizenId],
    ) -> Result<PlaceId> {
        let place = receipt.address(&self.places)?;
        let archive_ids;
        let ids = if enrolled.is_empty() {
            archive_ids = self.archive_members().context("missing resident archive")?;
            archive_ids.as_slice()
        } else {
            enrolled
        };
        self.check_daily_roster(ids)?;
        ensure!(ids.iter().all(|&id| self.daily_resident(id)), "owner cohort is not enrolled");
        let mut candidates = self.citizens.iter()
            .filter(|c| c.home_place == place && ids.contains(&c.id));
        let owner = Owner::of(candidates.next().context("no enrolled owner for address")?);
        ensure!(candidates.next().is_none() && owner.household != ID_NONE
            && self.residence_owner(owner).is_some(), "conflicting residential household");
        let bare = key(&receipt.building_id);
        ensure!(self.residences.buildings.get(bare).is_none_or(|&old| old == place),
            "building already bound to another place");
        if let Some(old) = self.residences.homes.get(&place) {
            ensure!(old.owner == owner && key(&old.receipt.building_id) == bare,
                "residential owner or building changed");
            if old.loaded && old.receipt == receipt { return Ok(place); }
            ensure!(receipt.revision > old.receipt.revision, "stale residential observation");
            if self.citizens.iter().any(|c| matches!(c.leg,
                CitizenLeg::InVenue { place_id, .. } if place_id == place))
            {
                ensure!(old.receipt.door == receipt.door && old.receipt.normal == receipt.normal
                    && old.receipt.floor_y == receipt.floor_y && old.receipt.outside == receipt.outside,
                    "cannot move an occupied entrance");
            }
        }
        ensure!(self.residences.homes.values().all(|other| other.owner.home == place
            || (other.owner.id != owner.id && other.owner.walker != owner.walker
                && other.owner.household != owner.household)),
            "resident already bound to another home");
        self.residences.buildings.insert(bare.to_owned(), place);
        self.residences.homes.insert(place, Binding { owner, receipt, loaded: true });
        Ok(place)
    }

    fn residence_owner(&self, owner: Owner) -> Option<&Citizen> {
        let c = self.citizens.iter().find(|c| c.id == owner.id)?;
        if !owner.matches(c) || !self.daily_resident(owner.id)
            || self.citizens.iter().any(|other| {
                (other.home_place == owner.home && other.profile.household_id != owner.household)
                    || (other.id != owner.id && other.walker_id == owner.walker)
            })
        {
            return None;
        }
        Some(c)
    }

    /// Revoke entry immediately. A late unload of an older observation is
    /// ignored. Existing occupants can still leave the matching room.
    pub fn unload_residence(&mut self, place: PlaceId, revision: u64) -> bool {
        let Some(binding) = self.residences.homes.get_mut(&place) else { return false };
        if !binding.loaded || binding.receipt.revision != revision { return false; }
        binding.loaded = false;
        true
    }

    fn residence_binding(&self, place: PlaceId) -> Option<&Binding> {
        if self.residences.homes.is_empty() { return None; }
        self.residences.homes.get(&place).or_else(|| {
            let address = self.places.get(place)?;
            let original = self.residences.buildings.get(key(&address.building_id))?;
            self.residences.homes.get(original)
        })
    }

    /// A resident can start walking back from outside the streaming
    /// radius. A destination is not permission to cross the threshold.
    pub(super) fn home_destination_allows(&self, c: &Citizen, place: PlaceId) -> bool {
        if !self.property_allows(c, place) { return false; }
        let Some(binding) = self.residence_binding(place) else { return true };
        binding.owner.home == place && binding.owner.matches(c)
            && self.residence_owner(binding.owner).is_some()
    }

    /// Reject a cross-household dispatch before activating a hidden person.
    pub(super) fn home_dispatch_allows(&self, who: CitizenId, place: PlaceId) -> bool {
        if !self.property_dispatch(who, place) { return false; }
        let Some(binding) = self.residence_binding(place) else { return true };
        binding.owner.home == place && binding.owner.id == who
            && self.residence_owner(binding.owner).is_some()
    }

    /// The walking controller temporarily removes the active leg. Restore
    /// a real, visible wait on failure, or route a visitor back to their
    /// own address. Neither path counts a blocked door as an arrival.
    pub(super) fn residence_blocked(&mut self, net: &Network, index: usize, place: PlaceId) -> bool {
        let c = &self.citizens[index];
        if !self.residences.awaiting_private_home(place)
            && self.residence_admission(c, place) != ResidenceAdmission::Denied {
            return false;
        }
        let home = c.home_place;
        let other = home != place && self.home_destination_allows(c, home);
        let c = &mut self.citizens[index];
        c.speed = 0.;
        c.leg = CitizenLeg::Walking {
            goal: c.pos, purpose: WalkPurpose::ToPlace(place), route: None, step_idx: 0,
            footway: NONE, arc: 0., dir: 1, kerb_wait: None, crossing_leg: None,
        };
        if other && let Some(destination) = self.places.get(home).filter(|p| p.kind == PlaceKind::Home) {
            self.start_walk_leg(net, index, destination.door.pos, WalkPurpose::ToPlace(home));
        }
        true
    }

    /// Never grant entry through an alternate tenant, a stale cohort or a
    /// different place using the bare/qualified spelling of the same shell.
    pub fn residence_admission(&self, c: &Citizen, place: PlaceId) -> ResidenceAdmission {
        if !self.property_allows(c, place) { return ResidenceAdmission::Denied; }
        let Some(binding) = self.residence_binding(place) else {
            return if self.residences.loaded_private.contains(&place) {
                ResidenceAdmission::Denied
            } else {
                ResidenceAdmission::Unmanaged
            };
        };
        if binding.loaded && binding.owner.home == place && binding.owner.matches(c)
            && binding.receipt.address(&self.places).ok() == Some(place)
            && self.residence_owner(binding.owner).is_some()
        {
            ResidenceAdmission::Owner
        } else {
            ResidenceAdmission::Denied
        }
    }

    /// An unloaded house cannot admit anyone. Preserve only the ability
    /// of its actual occupant to leave, never a new trip or a portal claim.
    pub fn residence_egress(&self, c: &Citizen, place: PlaceId) -> bool {
        let Some(binding) = self.residences.homes.get(&place) else { return false };
        let CitizenLeg::InVenue { venue_id, place_id, slot_id, .. } = c.leg else { return false };
        c.materialized && place_id == place && binding.owner.matches(c)
            && self.citizens.iter().any(|live| live.materialized && binding.owner.matches(live)
                && matches!(live.leg, CitizenLeg::InVenue { venue_id: v, place_id: p, slot_id: s, .. }
                    if v == venue_id && p == place && s == slot_id))
            && self.venues.get(venue_id).is_some_and(|v| v.kind == VenueKind::House
                && key(&v.building_id) == key(&binding.receipt.building_id)
                && slot_id.is_none_or(|slot| v.slots.get(slot as usize).is_some_and(|s| s.occupant == c.id)))
    }

    pub fn residence_receipt(&self, place: PlaceId) -> Option<&LoadedResidence> {
        let binding = self.residences.homes.get(&place)?;
        let owner = self.residence_owner(binding.owner)?;
        (self.residence_admission(owner, place) == ResidenceAdmission::Owner).then_some(&binding.receipt)
    }

    /// Inspect identity and authority only. A loaded receipt supplies no
    /// evidence that the entrance, stairs or any indoor station is usable.
    pub fn residence_status(&self, place: PlaceId) -> Option<Value> {
        let b = self.residence_binding(place)?;
        let stale = b.owner.home != place || b.receipt.address(&self.places).ok() != Some(place)
            || self.residence_owner(b.owner).is_none();
        let status = if stale { "stale" } else if b.loaded { "loaded" } else { "unloaded" };
        Some(json!({"status":status,"loaded":b.loaded,"denied":stale || !b.loaded,
            "stale":stale,"place":b.owner.home,"resident":b.owner.id,"walker":b.owner.walker,
            "household":b.owner.household,"building":b.receipt.building_id,"revision":b.receipt.revision}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cafe::tests::town_seed;

    fn pair() -> (LifeSim, [u32; 2]) {
        let (_, mut life, _, _) = town_seed(0., 5);
        let mut homes = HashSet::new();
        life.citizens.retain(|c| c.profile.age_group == AgeGroup::Adult
            && !c.profile.is_unhoused && homes.insert(c.home_place));
        life.citizens.truncate(2);
        let ids = [life.citizens[0].id, life.citizens[1].id];
        life.set_daily_residents(&ids).unwrap();
        (life, ids)
    }

    fn receipt(life: &LifeSim, index: usize) -> LoadedResidence {
        let p = life.places.get(life.citizens[index].home_place).unwrap();
        LoadedResidence {
            building_id: p.building_id.clone(),
            units: p.residential_units,
            door: p.door.pos,
            outside: std::array::from_fn(|i| p.door.pos[i] + p.door.normal[i] * 0.6),
            normal: p.door.normal,
            floor_y: 2.5,
            level: 0,
            revision: 1,
        }
    }

    #[test]
    fn two_homes_bind_only_their_enrolled_owner_without_installing_a_venue() {
        let (mut life, ids) = pair();
        let before: Vec<_> = life.citizens.iter().map(|c| (c.pos, c.schedule.clone())).collect();
        let count = life.venues.len();
        let mut a = receipt(&life, 0);
        a.building_id = format!("sf-building-{}", a.building_id);
        let b = receipt(&life, 1);
        let one = life.register_residence(a.clone(), &ids).unwrap();
        let two = life.register_residence(b.clone(), &ids).unwrap();
        assert_ne!(one, two);
        assert_eq!(life.residence_receipt(one), Some(&a));
        assert_eq!(life.residence_receipt(two), Some(&b));
        assert_eq!(life.venues.len(), count);
        for (i, (home, other)) in [(one, two), (two, one)].into_iter().enumerate() {
            let c = &life.citizens[i];
            assert_eq!(home, c.home_place);
            assert_eq!(life.residence_admission(c, home), ResidenceAdmission::Owner);
            assert_eq!(life.residence_admission(c, other), ResidenceAdmission::Denied);
            assert_eq!(life.residence_admission(c, 0), ResidenceAdmission::Unmanaged);
            assert!(!life.residence_egress(c, home));
            assert_eq!(life.residence_status(home).unwrap()["resident"], c.id);
            assert_eq!(life.residence_status(home).unwrap()["household"], c.profile.household_id);
            assert_eq!((&c.pos, &c.schedule), (&before[i].0, &before[i].1));
        }
        life.citizens.swap(0, 1);
        assert_eq!(life.residence_admission(&life.citizens[1], one), ResidenceAdmission::Owner);
        life.citizens[1].walker_id += 1;
        assert_eq!(life.residence_admission(&life.citizens[1], one), ResidenceAdmission::Denied);
        assert_eq!(life.residence_status(one).unwrap()["status"], "stale");
        assert!(life.residence_receipt(one).is_none());
    }

    #[test]
    fn private_destination_and_arrival_recheck_the_actual_walker() {
        let (mut life, ids) = pair();
        let (net, _, _, _) = town_seed(0., 5);
        let room = receipt(&life, 0);
        let place = life.register_residence(room.clone(), &ids).unwrap();
        let before = life.citizens[1].pos;
        let was_pinned = life.pinned_citizens.contains(&ids[1]);
        assert!(!life.dispatch_citizen_to(&net, ids[1], place));
        assert_eq!(life.pinned_citizens.contains(&ids[1]), was_pinned);
        assert_eq!(life.citizens[1].pos, before);
        let count = life.stats.trips_completed;
        // A traveller already on their way when the room loaded must
        // still turn back. Do not consume the visitor's own home slot.
        life.finish_walk_leg(&net, 1, WalkPurpose::ToPlace(place));
        assert!(matches!(life.citizens[1].leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(id), .. } if id == life.citizens[1].home_place));
        assert_eq!(life.stats.trips_completed, count);
        assert_eq!(life.citizens[1].pos, before);
        assert!(life.unload_residence(place, room.revision));
        // An owner away from home can still plan the return. They remain
        // visible at the door until the current observation is available.
        let at = life.citizens[0].pos;
        assert!(life.home_dispatch_allows(ids[0], place));
        life.finish_walk_leg(&net, 0, WalkPurpose::ToPlace(place));
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(id), .. } if id == place));
        assert_eq!((life.citizens[0].pos, life.citizens[0].speed), (at, 0.));
        assert_eq!(life.stats.trips_completed, count);
        life.register_residence(LoadedResidence { revision:2, ..room }, &ids).unwrap();
        assert!(!life.residence_blocked(&net, 0, place));
        life.citizens[0].walker_id += 1;
        assert!(life.residence_blocked(&net, 0, place));
        assert_eq!(life.stats.trips_completed, count);
    }

    #[test]
    fn an_active_archive_supplies_the_cohort_without_claiming_a_room() {
        let (mut life, ids) = pair();
        life.set_daily_residents(&[]).unwrap();
        life.enable_planner(crate::world_mind::WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        )).unwrap();
        life.planner_limits(0, 10.);
        let file = std::env::temp_dir().join(format!(
            "eo-residence-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        life.open_resident_archive(&file, &ids, 0., 300.).unwrap();
        let a = receipt(&life, 0);
        let home = life.register_residence(a, &[]).unwrap();
        assert_eq!(life.residence_admission(&life.citizens[0], home), ResidenceAdmission::Owner);
        assert_eq!(life.resident_map_support(&ids)["residents"][0]["home"]["status"], "missing_room");
        life.discard_resident_archive();
        assert!(life.register_residence(receipt(&life, 1), &[]).is_err());
        std::fs::remove_file(file.with_extension("json.lock")).unwrap();
    }

    #[test]
    fn stale_loads_cannot_revive_a_closed_or_replaced_entrance() {
        let (mut life, ids) = pair();
        let a = receipt(&life, 0);
        let home = life.register_residence(a.clone(), &ids).unwrap();
        assert_eq!(life.register_residence(a.clone(), &ids).unwrap(), home);
        assert!(!life.unload_residence(home, 2));
        assert!(life.unload_residence(home, 1));
        assert!(!life.unload_residence(home, 1));
        assert_eq!(life.residence_admission(&life.citizens[0], home), ResidenceAdmission::Denied);
        assert_eq!(life.residence_status(home).unwrap()["status"], "unloaded");
        assert!(life.register_residence(a.clone(), &ids).is_err());
        let next = LoadedResidence { revision: 2, ..a.clone() };
        assert_eq!(life.register_residence(next.clone(), &ids).unwrap(), home);
        assert!(!life.unload_residence(home, 1));
        assert!(life.register_residence(a, &ids).is_err());
        assert_eq!(life.residence_receipt(home), Some(&next));
        life.set_daily_residents(&ids[1..]).unwrap();
        assert_eq!(life.residence_admission(&life.citizens[0], home), ResidenceAdmission::Denied);
        assert_eq!(life.residence_status(home).unwrap()["status"], "stale");
    }

    #[test]
    fn ambiguous_keys_and_concurrent_households_are_rejected_before_commit() {
        let (mut life, ids) = pair();
        let a = receipt(&life, 0);
        let place = life.citizens[0].home_place;
        for bad in [
            LoadedResidence { units: 2, ..a.clone() },
            LoadedResidence { outside: a.door, ..a.clone() },
            LoadedResidence { normal: [0.,-1.], ..a.clone() },
            LoadedResidence { floor_y: f64::NAN, ..a.clone() },
            LoadedResidence { revision: 0, ..a.clone() },
            LoadedResidence { level: 1, ..a.clone() },
        ] {
            assert!(life.register_residence(bad, &ids).is_err());
        }
        assert!(life.register_residence(a.clone(), &ids[1..]).is_err());
        assert!(life.register_residence(a.clone(), &[]).is_err());
        let mut rival = life.citizens[1].clone();
        rival.home_place = place;
        rival.id += 100;
        rival.walker_id += 100;
        life.citizens.push(rival);
        assert!(life.register_residence(a.clone(), &ids).is_err());
        life.citizens.pop();
        assert!(life.residence_status(place).is_none());
        let home = life.register_residence(a.clone(), &ids).unwrap();
        let mut catalog = life.places.all().to_vec();
        let mut alias = catalog[home as usize].clone();
        alias.building_id = format!("sf-building-{}", a.building_id);
        let other = catalog.len() as u32;
        catalog.push(alias);
        life.places = Arc::new(PlaceIndex::from_places(catalog));
        assert!(life.register_residence(LoadedResidence { revision: 2, ..a }, &ids).is_err());
        assert_eq!(life.residence_admission(&life.citizens[0], home), ResidenceAdmission::Denied);
        assert_eq!(life.residence_admission(&life.citizens[1], other), ResidenceAdmission::Denied);
        assert_eq!(life.residence_status(other).unwrap()["status"], "stale");
    }

    #[test]
    fn unloaded_occupant_can_leave_but_a_portal_or_outsider_cannot_claim_egress() {
        let (mut life, ids) = pair();
        let a = receipt(&life, 0);
        let home = life.register_residence(a.clone(), &ids).unwrap();
        // Only the test supplies the pre-existing occupied venue. The
        // receipt must not create, move or remove this physical room.
        let venue = life.venues.register(crate::venues::house_layout(
            &a.building_id, "home", a.door, a.normal, a.floor_y,
        ));
        let slot = 3;
        life.venues.get_mut(venue).unwrap().slots[slot as usize].occupant = ids[0];
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue, place_id: home, stage: VenueStage::HomeRest,
            nav_path: Vec::new(), nav_idx: 0, slot_id: Some(slot),
            dwell_s: 0., shelves_left: 0, checkout_lane: None,
        };
        assert!(life.unload_residence(home, 1));
        assert_eq!(life.residence_admission(&life.citizens[0], home), ResidenceAdmission::Denied);
        assert!(life.residence_egress(&life.citizens[0], home));
        assert!(!life.residence_egress(&life.citizens[1], home));
        let shifted = LoadedResidence { floor_y: a.floor_y + 0.1, revision: 2, ..a };
        assert!(life.register_residence(shifted, &ids).is_err());
        life.venues.get_mut(venue).unwrap().slots[slot as usize].occupant = ids[1];
        assert!(!life.residence_egress(&life.citizens[0], home));
    }
}
