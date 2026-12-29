//! A restart carries confirmed visits and bound episodes. Citizen and place indices are
//! meaningful only in the world and catalogue that produced the snapshot.
use super::*;
use crate::behavior::MemoryRing;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

const VERSION: u8 = 1;
const INVENTORY_VERSION: u8 = 2;
const MAX_BYTES: u64 = 128 * 1024;

mod continuity;
mod biography;
pub(super) mod calendar;
pub(super) mod archive;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u8,
    seed: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resident_calendar: Option<calendar::Anchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    social_plans:Option<gathering::bookings::Plans>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    closures: Vec<closed_lunch::Record>,
    residents: Vec<History>,
    #[serde(default, skip_serializing_if = "evening::Calendar::empty")]
    evenings: evening::Calendar,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    appointments: Vec<appointments::Entry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    reunions: Vec<appointments::reunions::Meeting>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    errands: Vec<errand_log::Record>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    socials: Vec<gathering::memory::Record>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    passing: Vec<gathering::encounter_memory::Entry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    budget: Vec<budget::Receipt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    meals: Vec<dining::MealExperience>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    crowding: Vec<crowding::Note>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    continuity: Option<continuity::Continuity>,
}

impl Snapshot {
    fn bounded_bytes(&self) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(self)?;
        ensure!(bytes.len() as u64 <= MAX_BYTES, "outing snapshot is too large");
        Ok(bytes)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    identity: Identity,
    visits: Vec<Arrival>,
    #[serde(default, skip_serializing_if = "VecDeque::is_empty")]
    suppers: VecDeque<after_work::supper::Dinner>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    episodes: Vec<Episode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bed: Option<crate::life::rest::BedResume>,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Identity {
    citizen: CitizenId,
    walker: u32,
    household: u32,
    home: Address,
    workplace: Address,
    #[serde(default, deserialize_with = "biography::present", skip_serializing_if = "Option::is_none")]
    biography: Option<biography::Biography>,
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Address {
    id: PlaceId,
    building: String,
    kind: u8,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Arrival {
    day: Day,
    place: Address,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Episode {
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    age_s: f64,
    actor_id: u32,
    kind: MemoryKind,
    place: Address,
    salience: f32,
    valence: f32,
    confidence: f32,
}

impl Episode {
    fn restore(self, life: &LifeSim, owner: u32, cohort: &[u32], now: f64) -> Result<MemoryEntry> {
        ensure!(self.age_s.is_finite() && self.age_s >= 0., "invalid episode age");
        ensure!(self.place == Address::lookup(&life.places, self.place.id)?, "episode address changed");
        let entry = MemoryEntry {
            time: now - self.age_s,
            actor_id: self.actor_id,
            kind: self.kind,
            place_id: self.place.id,
            salience: self.salience,
            valence: self.valence,
            confidence: self.confidence,
        };
        ensure!(entry.bound_actor(owner, cohort) && entry.valid_recall(now), "invalid episode");
        Ok(entry)
    }
}

impl Address {
    pub(super) fn lookup(places: &PlaceIndex, id: PlaceId) -> Result<Self> {
        let place = places.get(id).context("unknown outing address")?;
        ensure!(
            place.id == id && !place.building_id.is_empty(),
            "invalid outing address"
        );
        Ok(Self {
            id,
            building: place.building_id.clone(),
            kind: place.kind as u8,
        })
    }

    fn dining(places: &PlaceIndex, id: PlaceId) -> Result<Self> {
        let address = Self::lookup(places, id)?;
        ensure!(
            matches!(
                places.get(id).unwrap().kind,
                PlaceKind::Cafe | PlaceKind::Restaurant
            ),
            "outing visit is not a dining place"
        );
        Ok(address)
    }
}

impl LifeSim {
    pub(super) fn outing_memory(&self) -> Result<&Outings> {
        let outings = self
            .planner
            .as_ref()
            .and_then(|planner| planner.outings.as_ref())
            .context("outings are not enabled")?;
        ensure!(
            Arc::ptr_eq(&self.places, &outings.catalog),
            "outing catalogue changed"
        );
        Ok(outings)
    }

    fn outing_identity(&self, r: &Resident) -> Result<Identity> {
        let c = self
            .citizens
            .get(r.index)
            .filter(|c| r.matches(c))
            .context("outing resident was replaced")?;
        Ok(Identity {
            citizen: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            home: Address::lookup(&self.places, c.home_place)?,
            workplace: Address::lookup(&self.places, c.work_place)?,
            biography: Some(biography::Biography::capture(c.profile)),
        })
    }

    /// Attach a bounded day before the first step. Look up every identity
    /// before restoring any state. An explicit missing or invalid checkpoint
    /// leaves the caller free to reject the session without silently resetting it.
    pub fn begin_resident_day(
        &mut self, ids:&[CitizenId], prior:Option<&Path>, clock:f64,
    ) -> Result<usize> {
        ensure!(!ids.is_empty() && self.planner.as_ref().is_some_and(|p|p.outings.is_none())
            && !self.residents_have_ticked() && clock.is_finite() && clock>=self.resident_clock(),
            "resident day requires a fresh planner, roster and valid clock");
        self.check_daily_roster(ids)?;
        self.set_outing_residents(ids)?;
        let restored = prior.map_or(Ok(0), |p| self.load_resident_memory_at(p,clock));
        let count = match restored {
            Ok(value) => value,
            Err(e) => {
                self.planner.as_mut().unwrap().outings=None;
                return Err(e);
            }
        };
        // Loading changes drives and account state, never the IDs or slots
        // just validated. Register only after restoring the original drives.
        self.set_daily_residents(ids)?;
        Ok(count)
    }

    /// Save confirmed lunches and recent episodes. The return value counts
    /// visits only, including visits hidden by the study control.
    pub fn save_outing_memory(&self, path: &Path) -> Result<usize> {
        self.write_memory(path, false)
    }

    /// Opt in to continuity of drives, cafe accounts and bound relationships.
    /// Checkpoint between visits, after transactions and meal claims settle.
    /// This records durable state only. It cannot resume an order or a queue.
    /// The return value still counts lunch visits only.
    pub fn save_resident_memory(&self, path: &Path) -> Result<usize> {
        self.write_memory(path, true)
    }

    fn write_memory(&self, path: &Path, durable: bool) -> Result<usize> {
        let (bytes,total)=self.snapshot_memory(durable)?;
        replace(path,&bytes)?;
        Ok(total)
    }

    fn snapshot_memory(&self, durable: bool) -> Result<(Vec<u8>,usize)> {
        let (snapshot, total) = self.collect_memory(durable)?;
        Ok((snapshot.bounded_bytes()?, total))
    }

    fn collect_memory(&self, durable: bool) -> Result<(Snapshot, usize)> {
        let outings = self.outing_memory()?;
        ensure!(!outings.initiative.traveling(), "finish the spontaneous errand before saving");
        errand_log::validate(self, &outings.errands)?;
        closed_lunch::validate(self,&outings.residents.iter().map(|r|r.cid).collect::<Vec<_>>(),&outings.closed_lunch.records)?;
        let cohort: Vec<_> = outings.residents.iter().map(|r| r.cid).collect();
        gathering::memory::validate(self, &cohort, &outings.socials)?;
        dining::validate_meals(self,&cohort,&outings.meals)?;
        crowding::validate(self, &outings.residents, &outings.crowding, outings.resident_calendar.map(|a| a.day))?;
        gathering::memory::validate_lunch(self, &outings.socials, &outings.meals)?;
        ensure!(outings.closed_lunch.records.iter().all(|r| r.answer_supported(&outings.meals)), "unverified lunch answer");
        ensure!(outings.meals.iter().all(|m| outings.residents.iter().any(|r| r.cid==m.cid &&
            r.visits.iter().any(|v| v.day==m.day && v.place==m.place))),
            "meal lacks a matching visit");
        let social_plans=outings.gathering.save_plans(durable)?;
        if let Some(p)=&social_plans {
            let a=outings.resident_calendar.context("no time for agreed social plans")?;
            p.validate(self,&cohort,a.day,a.hour)?;
        }
        ensure!(!cohort.iter().any(|id|self.lunch_pickup_active(*id)), "finish lunch pickup before saving");
        let now = if durable { self.resident_clock() } else { self.last_time };
        let mut residents = Vec::with_capacity(outings.residents.len());
        let mut total = 0;
        for r in &outings.residents {
            let identity = self.outing_identity(r)?;
            if durable {
                self.check_resident_checkpoint(&self.citizens[r.index])?;
            }
            let mut visits = Vec::with_capacity(r.visits.len());
            for v in &r.visits {
                visits.push(Arrival {
                    day: v.day,
                    place: Address::dining(&self.places, v.place)?,
                });
            }
            total += visits.len();
            let mut episodes = Vec::new();
            for entry in self.behavior.memories_of(r.cid) {
                if durable && entry.bound_actor(r.cid, &cohort) {
                    ensure!(entry.time.is_finite() && entry.time <= now, "invalid resident episode time");
                    if entry.decayed_salience(now) >= 0.02 {
                        ensure!(
                            entry.valid_recall(now) && self.places.get(entry.place_id).is_some(),
                            "cannot preserve a bound resident episode"
                        );
                    }
                }
                if !entry.bound_actor(r.cid, &cohort) || !entry.valid_recall(now)
                    || self.places.get(entry.place_id).is_none()
                {
                    continue;
                }
                episodes.push(Episode {
                    // Preserve decay when a new process starts its clock at zero.
                    age_s: now - entry.time,
                    actor_id: entry.actor_id,
                    kind: entry.kind,
                    place: Address::lookup(&self.places, entry.place_id)?,
                    salience: entry.salience,
                    valence: entry.valence,
                    confidence: entry.confidence,
                });
            }
            let bed = durable.then(|| self.saved_bed(&self.citizens[r.index])).flatten();
            after_work::supper::validate(self, r, &r.suppers)?;
            residents.push(History { identity, visits, episodes, bed, suppers: r.suppers.clone() });
        }
        let continuity = durable
            .then(|| continuity::Continuity::capture(self, &cohort, now))
            .transpose()?;
        let version = if continuity.as_ref().is_some_and(|c| c.has_inventory()) {
            INVENTORY_VERSION
        } else {
            VERSION
        };
        let snapshot = Snapshot {
            version,
            seed: self.seed,
            resident_calendar: if durable { outings.resident_calendar } else { None },
            social_plans,
            closures:outings.closed_lunch.records.clone(),
            evenings: outings.calendar.clone(),
            appointments: outings.appointments.clone(),
            reunions: outings.reunions.clone(),
            errands: outings.errands.clone(),
            socials: outings.socials.clone(),
            budget: if durable {
                outings.budget.snapshot(outings.resident_calendar.map(|a|(a.day,a.hour)))?
            } else { Vec::new() },
            passing: if durable && outings.history {
                outings.gathering.encounters.snapshot(outings.resident_calendar.map(|a|(a.day,a.hour)))?
            } else { Vec::new() },
            meals: outings.meals.clone(),
            crowding: outings.crowding.clone(),
            continuity,
            residents,
        };
        snapshot.check_calendar()?;
        Ok((snapshot, total))
    }

    /// Restore a complete matching cohort after configuring the planner.
    /// A different roster order is allowed. Validate every record before
    /// replacing any history or cancelling transient requests.
    pub fn load_outing_memory(&mut self, path: &Path) -> Result<usize> {
        self.read_memory(path, None)
    }

    /// Restore a durable cohort or an older snapshot without manufacturing
    /// a balance, new relationship or experience for a missing record.
    pub fn load_resident_memory(&mut self, path: &Path) -> Result<usize> {
        self.load_resident_memory_at(path, self.resident_clock())
    }

    /// Restore on a fresh registered cohort before any simulation tick.
    /// Pass the destination simulation clock in seconds. All saved ages
    /// are translated immediately, before any input can create a new event.
    pub fn load_resident_memory_at(&mut self, path: &Path, time: f64) -> Result<usize> {
        self.read_memory(path, Some(time))
    }

    fn read_memory(&mut self, path: &Path, clock: Option<f64>) -> Result<usize> {
        let outings = self.outing_memory()?;
        let durable = clock.is_some();
        let now = clock.unwrap_or(self.last_time);
        if durable {
            ensure!(
                now.is_finite() && now >= self.resident_clock()
                    && !self.residents_have_ticked() && !outings.started
                    && self.behavior.stats.player_waves == 0
                    && self.behavior.stats.memories_recorded == 0,
                "resident restore requires a fresh cohort and a valid clock"
            );
        }
        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= MAX_BYTES,
            "outing snapshot is too large"
        );
        let saved: Snapshot = serde_json::from_slice(&bytes)?;
        saved.check_calendar()?;
        ensure!(
            matches!(saved.version, VERSION | INVENTORY_VERSION) && saved.seed == self.seed,
            "wrong outing version or seed"
        );
        ensure!(
            saved.residents.len() == outings.residents.len(),
            "different outing cohort"
        );
        let legacy = saved.residents.iter().all(|r| r.identity.biography.is_none());
        ensure!(legacy || saved.residents.iter().all(|r| r.identity.biography.is_some()),
            "incomplete resident biographies");

        let cohort: Vec<_> = outings.residents.iter().map(|r| r.cid).collect();
        if let Some(p)=&saved.social_plans {
            ensure!(durable && !outings.started, "restore social plans on a fresh day");
            let a=saved.resident_calendar.context("no time for saved social plans")?;
            p.validate(self,&cohort,a.day,a.hour)?;
        }
        ensure!(saved.version != INVENTORY_VERSION || saved.continuity.is_some(),
            "inventory requires resident continuity");
        if let Some(state) = &saved.continuity {
            ensure!(durable, "resident state requires load_resident_memory");
            state.check_inventory_version(saved.version == INVENTORY_VERSION)?;
            state.validate(self, &cohort, now, true)?;
        }
        saved.evenings.validate(&cohort)?;
        appointments::validate(&saved.appointments, &cohort, &self.places)?;
        appointments::reunions::validate(&saved.reunions, &cohort, &self.places)?;
        appointments::validate_combined(&saved.appointments, &saved.reunions)?;
        errand_log::validate(self, &saved.errands)?;
        gathering::memory::validate(self, &cohort, &saved.socials)?;
        closed_lunch::validate(self,&cohort,&saved.closures)?;
        ensure!(outings.closed_lunch.records.is_empty() || outings.closed_lunch.records==saved.closures,"conflicting restaurant notices");
        dining::validate_meals(self,&cohort,&saved.meals)?;
        crowding::validate(self, &outings.residents, &saved.crowding, saved.resident_calendar.map(|a| a.day))?;
        ensure!(outings.crowding.is_empty() || outings.crowding == saved.crowding,
            "conflicting lunch availability history");
        gathering::memory::validate_lunch(self, &saved.socials, &saved.meals)?;
        ensure!(saved.closures.iter().all(|r| r.answer_supported(&saved.meals)), "unverified lunch answer");
        ensure!(outings.meals.is_empty() || outings.meals==saved.meals,"different meal history");
        ensure!(saved.meals.iter().all(|m| saved.residents.iter().any(|r| r.identity.citizen==m.cid &&
            r.visits.iter().any(|v| v.day==m.day && v.place.id==m.place && v.place.building==m.building))),
            "saved meal lacks a matching visit");
        ensure!(!outings.gathering.unfinished() && (outings.socials.is_empty() || outings.socials == saved.socials),
            "resident already has different or unfinished social visits");
        ensure!(
            outings.errands.is_empty() || outings.errands == saved.errands,
            "different errand history"
        );
        ensure!(
            outings.reunions.is_empty() || outings.reunions == saved.reunions,
            "different reunion history"
        );
        ensure!(
            outings.appointments.is_empty() || outings.appointments == saved.appointments,
            "different appointment history"
        );
        ensure!(
            outings.calendar.empty() || outings.calendar == saved.evenings,
            "different evening history"
        );
        let mut histories = vec![None; outings.residents.len()];
        let mut recalls = Vec::new();
        let mut beds = Vec::new();
        let mut marks = std::collections::HashSet::new();
        let mut total = 0;
        let mut latest = saved.socials.last().map(|v| v.day)
            .max(saved.crowding.iter().map(|v| v.day).max());
        for entry in saved.residents {
            let index = outings
                .residents
                .iter()
                .position(|r| r.cid == entry.identity.citizen)
                .context("unknown outing resident")?;
            let r = &outings.residents[index];
            ensure!(histories[index].is_none(), "duplicate outing resident");
            let mut expected = self.outing_identity(r)?;
            if legacy {
                // Older files bind only the original identity and addresses.
                // The next capture records the validated live profile.
                expected.biography = None;
            }
            ensure!(entry.identity == expected, "outing resident identity changed");
            if let Some(bed) = entry.bed {
                ensure!(
                    durable && saved.continuity.as_ref().is_some_and(|state| state.has_household(r.cid))
                        && marks.insert(bed.mark()),
                    "sleep checkpoint requires a unique household bed"
                );
                if self.validate_bed(&self.citizens[r.index], bed, now)? {
                    beds.push(bed);
                }
            }
            if durable {
                self.check_resident_checkpoint(&self.citizens[r.index])?;
                ensure!(
                    !entry.episodes.is_empty() || self.behavior.memory_count(r.cid) == 0,
                    "resident already has unsaved episodes"
                );
            }
            if !entry.episodes.is_empty() {
                ensure!(entry.episodes.len() <= crate::behavior::MEMORY_SLOTS, "too many episodes");
                let memories = entry.episodes.into_iter()
                    .map(|e| e.restore(self, r.cid, &cohort, now))
                    .collect::<Result<Vec<_>>>()?;
                let current = self.behavior.memories_of(r.cid);
                ensure!(current.is_empty() || current == memories, "resident already has different episodes");
                let ring = MemoryRing::from_recall(&memories).context("duplicate episode")?;
                recalls.push((r.cid, ring));
            }
            ensure!(entry.visits.len() <= VISIT_LIMIT, "too many outing visits");
            let mut visits: VecDeque<Visit> = VecDeque::new();
            for v in entry.visits {
                // A local clock anchored late in the day can begin at -1.
                ensure!(
                    (-1..=i64::from(u32::MAX)).contains(&v.day)
                        && visits.back().is_none_or(|last| last.day < v.day),
                    "invalid outing day sequence"
                );
                ensure!(
                    v.place == Address::dining(&self.places, v.place.id)?,
                    "outing address changed"
                );
                visits.push_back(Visit {
                    day: v.day,
                    place: v.place.id,
                });
            }
            ensure!(
                r.visits.is_empty() || r.visits == visits,
                "outings already have different history"
            );
            latest = latest.max(visits.back().map(|v| v.day));
            total += visits.len();
            after_work::supper::validate(self, r, &entry.suppers)?;
            ensure!(r.suppers.is_empty() || r.suppers == entry.suppers, "different dinner history");
            latest = latest.max(entry.suppers.back().map(|v| v.day));
            histories[index] = Some((visits, entry.suppers));
        }

        ensure!(saved.passing.is_empty() || (durable && !outings.started && saved.continuity.is_some()),
            "restore passing conversations on a fresh resident calendar");
        ensure!(saved.budget.is_empty() || (durable && !outings.started && saved.continuity.is_some()),
            "restore budget offers on a fresh resident calendar");
        let budget = budget::Budget::restore(
            self,&outings.residents,saved.resident_calendar.map(|a|(a.day,a.hour)),saved.budget)?;
        let passing = gathering::encounter_memory::EncounterMemory::restore(
            self,&outings.residents,saved.resident_calendar.map(|a|(a.day,a.hour)),saved.passing)?;
        // Commit only once every identity, visit and episodic reference is valid.
        for (cid, ring) in recalls {
            self.behavior.restore_recall(cid, ring);
        }
        if let Some(state) = saved.continuity {
            state.apply(self, now);
        }
        for bed in beds {
            self.stage_bed(bed);
        }
        if durable {
            self.last_time = now;
        }
        let outings = self.planner.as_mut().unwrap().outings.as_mut().unwrap();
        outings.calendar = saved.evenings;
        outings.appointments = saved.appointments;
        outings.reunions = saved.reunions;
        outings.errands = saved.errands;
        outings.socials = saved.socials;
        if durable {
            // Validate even under a hidden-history control. Never populate a
            // disabled observer from a previous day's save.
            outings.budget.install(budget);
            outings.gathering.clear_encounters();
            if outings.history {
                outings.gathering.encounters = passing;
            }
        }
        outings.gathering.stage_plans(saved.social_plans);
        outings.meals = saved.meals;
        outings.crowding = saved.crowding;
        outings.closed_lunch.records = saved.closures;
        outings.session = Arc::new(());
        outings.pending = None;
        if let Some(dining) = outings.dining.as_mut() {
            dining.trial = None;
            dining.survey = None;
        }
        outings.next_scan = 0.;
        if outings.started {
            outings.resume_after = None;
        } else {
            outings.day_offset = 0;
            outings.resident_calendar = saved.resident_calendar;
            outings.resume_after = if saved.resident_calendar.is_some() { None } else { latest };
        }
        for (r, visits) in outings.residents.iter_mut().zip(histories) {
            (r.visits, r.suppers) = visits.expect("validated complete cohort");
            r.observed = r.visits.back().map(|v| v.day);
            r.plan = None;
            r.asked = None;
        }
        Ok(total)
    }
}

/// A distinct, exclusively created sibling keeps concurrent saves and
/// failed writes from truncating the previous complete snapshot.
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().context("missing outing file name")?;
    let mut tmp = name.to_os_string();
    tmp.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = path.with_file_name(tmp);
    let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let written = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    written
        .and_then(|_| fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cohort() -> (LifeSim, [u32; 2]) {
        let (_, mut sim, _, _) = crate::cafe::tests::town_seed(9., 5);
        sim.enable_behavior = true;
        let ids = [sim.citizens[0].id, sim.citizens[1].id];
        sim.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        )).unwrap();
        sim.set_outing_residents(&ids).unwrap();
        (sim, ids)
    }

    fn file() -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "eo-episodes-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ))
    }

    fn fresh_archive() -> (LifeSim,[u32;2]) {
        let (mut life,ids)=cohort();
        life.set_outing_residents(&[]).unwrap();
        (life,ids)
    }

    fn remove_archive(path:&Path) {
        fs::remove_file(path).unwrap();
        fs::remove_file(path.with_extension("json.lock")).unwrap();
    }

    #[test]
    fn lunch_chat_restore_checks_the_speaker_meal_and_address_before_commit() {
        use crate::life::planner::outing::gathering::memory;
        let cohort = || {
            let (mut life, _) = dining::tests::town();
            let ids = [life.citizens[0].id, life.citizens[1].id];
            life.citizens[1].work_place = 41;
            let mut places = life.places.all().to_vec();
            places[0].kind = PlaceKind::Bar;
            life.places = Arc::new(PlaceIndex::from_places(places));
            life.set_outing_residents(&ids).unwrap();
            (life, ids)
        };
        let (mut sim, [asker, respondent]) = cohort();
        let path = file();
        let outings = sim.planner.as_mut().unwrap().outings.as_mut().unwrap();
        outings.residents[1].visits.push_back(Visit { day: 2, place: 42 });
        outings.meals.push(dining::MealExperience {
            cid: respondent, day: 2, place: 42, building: "lunch-42".into(), completed: true,
        });
        outings.socials.push(serde_json::from_value(json!({
            "day":2,"host":respondent,"guest":asker,"destination":0,"building":"cafe",
            "starts":77400,"result":"talked","together_s":900,"lines":[2,2],
            "topics":["lunch_chat"],"lunch_chat":{"asker":asker,"respondent":respondent,"shared":42}
        })).unwrap());
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 1);
        let bytes = fs::read(&path).unwrap();
        let saved: Value = serde_json::from_slice(&bytes).unwrap();
        let (mut restored, _) = cohort();
        assert_eq!(restored.load_outing_memory(&path).unwrap(), 1);
        let history = &restored.outing_memory().unwrap().socials;
        assert!(memory::heard_lunch(&restored, history, 3, asker, 42).is_some());
        assert!(memory::heard_lunch(&restored, history, 3, respondent, 42).is_none());

        for (pointer, value) in [
            ("/socials/0/lunch_chat/asker", json!(respondent)),
            ("/socials/0/lunch_chat/respondent", json!(asker)),
            ("/socials/0/lunch_chat/shared", json!(43)),
            ("/socials/0/topics", json!(["thanks"])),
            ("/socials/0/day", json!(1)),
            ("/socials/0/result", json!("together")),
            ("/meals/0/completed", json!(false)),
            ("/meals/0/building", json!("other")),
            ("/meals", json!([])),
        ] {
            let mut bad = saved.clone();
            *bad.pointer_mut(pointer).unwrap() = value;
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            let (mut fresh, _) = cohort();
            assert!(fresh.load_outing_memory(&path).is_err(), "{pointer}");
            let outings = fresh.outing_memory().unwrap();
            assert!(outings.socials.is_empty() && outings.meals.is_empty());
            assert!(outings.residents.iter().all(|r| r.visits.is_empty()));
        }
        fs::remove_file(&path).unwrap();
    }


    #[test]
    fn quiet_days_and_same_day_restarts_keep_the_observed_calendar() {
        let path = file();
        let (mut sim, _) = cohort();
        // No visits, meals or invitations. Three days have nonetheless passed.
        let clock = 3. * 86400. + 14. * 3600.;
        sim.last_time = clock;
        sim.planner.as_mut().unwrap().outings.as_mut().unwrap().observe_calendar(14., clock);
        assert_eq!(sim.save_resident_memory(&path).unwrap(), 0);
        let bytes = fs::read(&path).unwrap();
        let saved: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(saved["resident_calendar"], json!({"day":3,"hour":14.}));
        for (hour, time, expected) in [
            (14., 0., 3), (15., 0., 3), (0., 0., 4), (14., clock, 3),
            (14., clock + 86400., 4), (14., clock + 3. * 86400., 6),
        ] {
            let (mut fresh, _) = cohort();
            fresh.load_resident_memory_at(&path, time).unwrap();
            let (snapshot, count) = fresh.collect_memory(true).unwrap();
            assert_eq!(count, 0);
            assert_eq!(snapshot.bounded_bytes().unwrap(), bytes);
            let o = fresh.planner.as_mut().unwrap().outings.as_mut().unwrap();
            o.observe_calendar(hour, time);
            assert_eq!(day(hour, time) + o.day_offset, expected);
            o.started = true;
            o.observe_calendar((hour + 1.).rem_euclid(24.), time + 3600.);
            assert_eq!(day(hour + 1., time + 3600.) + o.day_offset, expected);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn calendar_corruption_is_rejected_before_restore_and_legacy_days_still_advance() {
        let path = file();
        let (mut sim, [id, _]) = cohort();
        assert!(sim.set_cafe_balance(id, 135));
        sim.save_resident_memory(&path).unwrap();
        let mut saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let place = sim.places.places_of_kind(PlaceKind::Cafe)[0];
        let at = Address::dining(&sim.places, place).unwrap();
        saved["residents"][0]["visits"] = json!([{"day":3, "place":at}]);
        for anchor in [json!({"day":3,"hour":24.}), json!({"day":3,"hour":-1.}),
            json!({"day":2,"hour":14.}), json!({"day":4294967296_u64,"hour":14.})] {
            saved["resident_calendar"] = anchor;
            fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
            let (mut fresh, _) = cohort();
            let before = fresh.resident_balance_cents(id);
            assert!(fresh.load_resident_memory(&path).is_err());
            assert_eq!(fresh.resident_balance_cents(id), before);
            assert!(fresh.outing_memory().unwrap().residents[0].visits.is_empty());
        }
        saved.as_object_mut().unwrap().remove("resident_calendar");
        fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
        let (mut legacy, _) = cohort();
        legacy.load_resident_memory(&path).unwrap();
        let o = legacy.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.observe_calendar(0., 0.);
        assert_eq!(o.day_offset, 4);
        assert_eq!(o.residents[0].observed, Some(3));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn resident_archive_checkpoints_during_pause_and_restores_the_actual_owner() {
        let trail=file();
        let (mut a,[x,y])=fresh_archive();
        assert!(a.open_resident_archive(&trail,&[x,x],0.,120.).is_err());
        assert!(a.outing_memory().is_err() && !a.daily_resident(x));
        assert_eq!(a.open_resident_archive(&trail,&[x,y],0.,120.).unwrap(),0);
        let (mut b,ids)=fresh_archive();
        assert!(b.open_resident_archive(&trail,&ids,0.,120.).is_err());
        assert!(!b.daily_resident(x));
        assert!(a.set_outing_residents(&[]).is_err());
        assert!(a.set_cafe_balance(x,237));
        assert!(a.set_cafe_balance(y,418));
        a.player_wave_at(x, [0.,0.,0.],100.);
        let count=a.citizen_memory_count(x);
        assert!(count>0);
        a.planner_limits(0,10.);
        a.last_time=119.;
        a.checkpoint_resident_day(119.);
        assert!(!trail.exists());
        a.last_time=120.;
        a.checkpoint_resident_day(120.);
        a.checkpoint_resident_day(120.);
        assert_eq!(a.finish_resident_archive().unwrap(),Some(2));
        assert_eq!(a.finish_resident_archive().unwrap(),None);
        assert!(a.resident_archive_status().is_none());
        b.planner_limits(0,10.);
        b.open_resident_archive(&trail,&[y,x],3600.,120.).unwrap();
        assert_eq!(b.resident_archive_status().unwrap()["inference_enabled"],false);
        assert!(b.set_archive_inference(false));
        b.planner_limits(2,15.);
        assert!(!b.planner_inference_enabled());
        assert!(b.set_archive_inference(false));
        assert!(b.set_archive_inference(true));
        assert!(b.planner_inference_enabled());
        assert_eq!(b.planner.as_ref().unwrap().limit,2);
        assert!(b.set_archive_inference(false));
        b.planner_limits(0,10.);
        assert!(b.set_archive_inference(true));
        assert!(!b.planner_inference_enabled());
        assert!(b.daily_resident(x)&&b.daily_resident(y));
        assert_eq!(b.citizen_memory_count(x),count);
        assert_eq!(b.resident_balance_cents(x),Some(237));
        assert_eq!(b.resident_balance_cents(y),Some(418));
        assert_eq!(b.behavior.stats.player_waves,0);
        assert_eq!(b.finish_resident_archive().unwrap(),Some(1));
        remove_archive(&trail);
    }

    #[test]
    fn active_archive_can_pause_and_retire_an_unpresented_world() {
        let trail=file();
        let (mut a,ids)=fresh_archive();
        assert!(!a.set_archive_inference(true));
        a.open_resident_archive(&trail,&ids,0.,60.).unwrap();
        a.disable_planner();
        assert!(a.has_resident_archive() && !a.planner_inference_enabled());
        assert!(a.set_cafe_balance(ids[0],555));
        assert!(a.set_archive_inference(true));
        a.finish_resident_archive().unwrap();
        let before=fs::read(&trail).unwrap();
        let (mut b,_)=fresh_archive();
        b.open_resident_archive(&trail,&ids,0.,60.).unwrap();
        assert_eq!(b.resident_balance_cents(ids[0]),Some(555));
        assert!(b.set_cafe_balance(ids[0],900));
        b.discard_resident_archive();
        assert!(!b.has_resident_archive());
        assert_eq!(fs::read(&trail).unwrap(),before);
        b.disable_planner();
        assert!(b.planner.is_none());
        remove_archive(&trail);
    }

    #[test]
    fn connected_neighborhood_has_no_fictitious_meal_or_bike() {
        let trail=file();
        let (net,mut a,_,_)=crate::cafe::tests::town_seed(9.,5);
        let ids = [a.citizens[0].id,a.citizens[1].id];
        a.enable_behavior=true;
        a.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions")).unwrap();
        assert!(a.connect_resident_neighborhood(&net,true).is_err());
        a.open_resident_archive(&trail,&ids,0.,60.).unwrap();
        a.connect_resident_neighborhood(&net,true).unwrap();
        let s=a.resident_archive_status().unwrap();
        assert_eq!(s["neighborhood"]["cohort"],json!(ids));
        assert_eq!(s["neighborhood"]["posted_meal_places"],json!([]));
        assert_eq!(s["neighborhood"]["lounge"],Value::Null);
        assert_eq!(s["neighborhood"]["bicycle_owner"],Value::Null);
        assert!(a.connect_resident_neighborhood(&net,true).is_err());
        assert!(a.cycle_report().is_none());
        a.finish_resident_archive().unwrap();
        remove_archive(&trail);
    }

    #[test]
    fn resident_archive_never_overwrites_a_bad_or_externally_replaced_file() {
        let trail=file();
        let (mut a,ids)=fresh_archive();
        fs::write(&trail,b"unrelated").unwrap();
        assert!(a.open_resident_archive(&trail,&ids,0.,300.).is_err());
        assert!(a.outing_memory().is_err()&&a.resident_archive_status().is_none());
        assert_eq!(fs::read(&trail).unwrap(),b"unrelated");
        fs::remove_file(&trail).unwrap();
        a.open_resident_archive(&trail,&ids,0.,300.).unwrap();
        fs::write(&trail,b"changed by owner").unwrap();
        assert!(a.finish_resident_archive().is_err());
        assert_eq!(fs::read(&trail).unwrap(),b"changed by owner");
        remove_archive(&trail);
    }

    #[test]
    fn resident_archive_drains_last_good_write_when_latest_state_is_unsettled() {
        let trail=file();
        let (mut a,[x,y])=fresh_archive();
        a.open_resident_archive(&trail,&[x,y],0.,60.).unwrap();
        assert!(a.set_cafe_balance(x,137));
        a.last_time=60.;
        a.checkpoint_resident_day(60.);
        a.inject_citizen_memory(x, MemoryEntry {
            time:60.,actor_id:y,kind:MemoryKind::FriendlyChat,place_id:u32::MAX,
            salience:0.65,valence:0.4,confidence:1.,
        });
        a.last_time=120.;
        a.checkpoint_resident_day(120.);
        assert_eq!(a.resident_archive_status().unwrap()["deferred"],1);
        assert!(a.finish_resident_archive().is_err());
        let (mut fresh,ids)=fresh_archive();
        fresh.begin_resident_day(&ids,Some(&trail),0.).unwrap();
        assert_eq!(fresh.resident_balance_cents(x),Some(137));
        remove_archive(&trail);
    }

    fn bedroom() -> (LifeSim, u32, u32) {
        let (mut sim, [id, _]) = cohort();
        sim.enable_cafe_life = true;
        let home = sim.places.get(1).unwrap();
        let mut layout = crate::venues::house_layout(
            &home.building_id, "Home", home.door.pos, home.door.normal, 0.,
        );
        layout.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
        let seat = &layout.slots[1];
        let plate = [
            seat.pos[0] + 0.42 * seat.heading.sin(), 0.79,
            seat.pos[2] + 0.42 * seat.heading.cos(),
        ];
        let bed = &layout.slots[3];
        let foot = [
            bed.pos[0] - 0.37 * bed.heading.sin(), 0.5,
            bed.pos[2] - 0.37 * bed.heading.cos(),
        ];
        let c = &mut sim.citizens[0];
        c.profile.age_group = crate::life::AgeGroup::Adult;
        c.home_place = 1;
        c.work_place = 41;
        // town_seed assigned this person a different house. Changing the
        // fixture address alone would require them to leave at midnight.
        for block in &mut c.schedule {
            if block.place_kind == PlaceKind::Home && !block.is_dog_walk {
                block.place_id = c.home_place;
            }
        }
        c.materialized = true;
        c.held_prop = crate::output::HeldPropKind::None;
        c.pos = home.door.pos;
        c.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        let venue = sim.venues.register(layout);
        sim.register_kitchen(venue, 2, 1, plate).unwrap();
        sim.register_resident_bed(venue, 3, foot, 1.65, 2.).unwrap();
        sim.set_outing_residents(&[id]).unwrap();
        (sim, id, venue)
    }

    #[test]
    fn sleep_survives_midnight_only_on_the_same_occupied_mark() {
        let path = file();
        let (mut sim, id, _) = bedroom();
        sim.set_daily_residents(&[id]).unwrap();
        sim.set_households(&[id], 1600, 625).unwrap();
        sim.settle_household(id).unwrap();
        sim.last_time = 86400. - 1. / 60.;
        sim.beds.local_hour = sim.last_time / 3600.;
        let CitizenLeg::InVenue { dwell_s, .. } = &mut sim.citizens[0].leg else { unreachable!() };
        *dwell_s = 60.;
        sim.save_resident_memory(&path).unwrap();
        let bytes = fs::read(&path).unwrap();
        let data: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(data["residents"][0]["bed"]["progress"], 1.);
        let (mut fresh, _, _) = bedroom();
        fresh.load_resident_memory_at(&path, 0.).unwrap();
        fresh.save_resident_memory(&path).unwrap();
        assert_eq!(fs::read(&path).unwrap(), bytes);
        fresh.set_daily_residents(&[id]).unwrap();
        fresh.set_households(&[id], 1600, 625).unwrap();
        fresh.settle_household(id).unwrap();
        assert_eq!(fresh.resident_bed(&fresh.citizens[0], [0.; 2]).unwrap().progress, 1.);

        let (mut later, _, _) = bedroom();
        later.load_resident_memory_at(&path, 3600.).unwrap();
        later.set_daily_residents(&[id]).unwrap();
        later.settle_household(id).unwrap();
        assert_eq!(later.resident_bed(&later.citizens[0], [0.; 2]).unwrap().progress, 0.);
        let (mut occupied, _, venue) = bedroom();
        occupied.venues.get_mut(venue).unwrap().slots[3].occupant = id + 1;
        assert!(occupied.load_resident_memory(&path).is_err());
        assert!(occupied.household(id).is_none());
        for (key, value) in [
            ("progress", json!(1.2)), ("hour", json!(14.)), ("walker", json!(1)),
            ("slot", json!(2)), ("foot", json!([0., 0., 0.])),
        ] {
            let mut bad = data.clone();
            bad["residents"][0]["bed"][key] = value;
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            let (mut fresh, _, _) = bedroom();
            assert!(fresh.load_resident_memory(&path).is_err(), "{key}");
            assert!(fresh.household(id).is_none());
            assert!(fresh.citizen_drives(id).is_none());
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn resident_restart_preserves_needs_cash_and_edges_without_replaying_events() {
        use crate::social::{RelationKind, RelationshipEdge};
        let path = file();
        let (mut sim, [a, b]) = cohort();
        sim.player_wave_at(a, [0., 0., 0.], 600.);
        sim.last_time = 4200.;
        let drives = crate::behavior::CitizenDrives {
            energy: 0.25, hunger: 0.81, stress: 0.15, ..Default::default()
        };
        sim.behavior.restore_drives(a, drives);
        assert!(sim.set_cafe_balance(a, 0));
        let cafe = sim.cafe_decision(a).unwrap().clone();
        let pair = RelationshipEdge {
            kind: RelationKind::Friend, affinity: 0.72, familiarity: 0.9,
            grievance: 0.1, last_interaction_s: 4100.,
        };
        sim.social.graph.set_edge(b, a, pair);
        let player = *sim.social.graph.get(a, PLAYER_ACTOR_ID).unwrap();
        assert_eq!(sim.save_resident_memory(&path).unwrap(), 0);

        let (mut fresh, _) = cohort();
        fresh.set_outing_residents(&[b, a]).unwrap();
        assert!(fresh.load_outing_memory(&path).is_err());
        for _ in 0..2 {
            assert_eq!(fresh.load_resident_memory_at(&path, 86400.).unwrap(), 0);
            assert_eq!(fresh.citizen_drives(a), Some(drives));
            let d = fresh.cafe_decision(a).unwrap();
            assert_eq!((d.balance_cents, d.fatigue, d.hunger, d.social_need),
                       (0, cafe.fatigue, cafe.hunger, cafe.social_need));
            assert_eq!(fresh.social.graph.get(a, b).copied(),
                       Some(RelationshipEdge { last_interaction_s: 86300., ..pair }));
            assert_eq!(fresh.social.graph.get(a, PLAYER_ACTOR_ID).copied(),
                       Some(RelationshipEdge { last_interaction_s: 82800., ..player }));
            assert_eq!(fresh.behavior.memory_count(a), 1);
        }
        fresh.sync_cafe_mode(86400.);
        fresh.sync_cafe_mode(86401.);
        assert_eq!(fresh.citizen_memories(a)[0].time, 82800.);
        assert_eq!(fresh.social.graph.get(a, b).unwrap().last_interaction_s, 86300.);
        assert_eq!(fresh.social.graph.get(a, PLAYER_ACTOR_ID).unwrap().affinity, player.affinity);
        assert_eq!(fresh.behavior.stats.memories_recorded, 0);
        assert_eq!(fresh.behavior.stats.player_waves, 0);
        assert_eq!(fresh.cafe_diagnostics().payments, 0);
        assert!(!fresh.cafe_active(a));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn new_wave_before_first_tick_keeps_its_own_time_and_affinity() {
        let path = file();
        let (mut sim, [a, _]) = cohort();
        sim.player_wave_at(a, [0., 0., 0.], 600.);
        sim.last_time = 4200.;
        sim.save_resident_memory(&path).unwrap();
        let (mut fresh, _) = cohort();
        fresh.load_resident_memory_at(&path, 86400.).unwrap();
        fresh.player_wave_at(a, [0., 0., 0.], 86401.);
        let newest = *fresh.social.graph.get(a, PLAYER_ACTOR_ID).unwrap();
        assert_eq!(newest.last_interaction_s, 86401.);
        let memories = fresh.citizen_memories(a);
        assert_eq!(memories.iter().map(|m| m.time).collect::<Vec<_>>(), [82800., 86401.]);
        fresh.sync_cafe_mode(86402.);
        assert_eq!(fresh.citizen_memories(a), memories);
        assert_eq!(fresh.social.graph.get(a, PLAYER_ACTOR_ID), Some(&newest));
        assert_eq!(fresh.behavior.stats.player_waves, 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn empty_legacy_snapshot_cannot_replace_live_state_or_rebase_new_events() {
        let path = file();
        let (sim, [a, _]) = cohort();
        sim.save_outing_memory(&path).unwrap();
        let (mut fresh, _) = cohort();
        for time in [f64::NAN, f64::INFINITY, -1.] {
            assert!(fresh.load_resident_memory_at(&path, time).is_err());
        }
        fresh.player_wave_at(a, [0., 0., 0.], 1.);
        let memories = fresh.citizen_memories(a);
        let edge = *fresh.social.graph.get(a, PLAYER_ACTOR_ID).unwrap();
        assert!(fresh.load_resident_memory_at(&path, 86400.).is_err());
        fresh.sync_cafe_mode(86400.);
        assert_eq!(fresh.citizen_memories(a), memories);
        assert_eq!(fresh.social.graph.get(a, PLAYER_ACTOR_ID), Some(&edge));
        let (mut stepped, _) = cohort();
        stepped.sync_cafe_mode(0.);
        assert!(stepped.load_resident_memory(&path).is_err());
        assert_eq!(stepped.load_outing_memory(&path).unwrap(), 0);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn failed_durable_write_keeps_the_previous_snapshot_intact() {
        let path = file();
        let (mut sim, [a, b]) = cohort();
        sim.save_resident_memory(&path).unwrap();
        let previous = fs::read(&path).unwrap();
        sim.inject_citizen_memory(a, MemoryEntry {
            time: 0., actor_id: b, kind: MemoryKind::FriendlyChat, place_id: u32::MAX,
            salience: 0.45, valence: 0.4, confidence: 1.,
        });
        assert!(sim.save_resident_memory(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), previous);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn full_restore_accepts_legacy_records_without_creating_an_account_or_edge() {
        let path = file();
        let (mut sim, [a, _]) = cohort();
        sim.player_wave_at(a, [0., 0., 0.], 1.);
        assert!(sim.set_cafe_balance(a, 100));
        sim.save_outing_memory(&path).unwrap();
        let data: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert!(data.get("continuity").is_none());
        let (mut fresh, _) = cohort();
        fresh.load_resident_memory(&path).unwrap();
        assert!(fresh.cafe_decision(a).is_none());
        assert!(fresh.social.graph.get(a, PLAYER_ACTOR_ID).is_none());
        assert_eq!(fresh.behavior.memory_count(a), 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn invalid_resident_state_is_rejected_before_any_partial_restore() {
        let path = file();
        let (mut sim, [a, b]) = cohort();
        sim.player_wave_at(a, [0., 0., 0.], 1.);
        assert!(sim.set_cafe_balance(a, 100));
        sim.save_resident_memory(&path).unwrap();
        let data: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let n = data["continuity"]["residents"].as_array().unwrap().iter()
            .position(|entry| entry["id"] == a).unwrap();
        let (mut fresh, _) = cohort();
        let initial = fresh.social.graph.get(a, b).copied();
        for (key, value) in [
            (format!("/continuity/residents/{n}/id"), json!(b)),
            (format!("/continuity/residents/{n}/drives/hunger"), json!(-0.1)),
            (format!("/continuity/residents/{n}/cafe/fatigue"), json!(1.1)),
            (format!("/continuity/residents/{n}/cafe/balance_cents"), json!(-1)),
            (format!("/continuity/residents/{n}/cafe/cooldown_s"), json!(9000.)),
            ("/continuity/relationships/0/age_s".into(), json!(-1.)),
            ("/continuity/relationships/0/affinity".into(), json!(2.)),
            ("/continuity/relationships/0/b".into(), json!(sim.citizens[2].id)),
            ("/residents/1/identity".into(), data["residents"][0]["identity"].clone()),
        ] {
            let mut bad = data.clone();
            *bad.pointer_mut(&key).unwrap() = value;
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(fresh.load_resident_memory(&path).is_err(), "{key}");
        }
        let mut duplicate = data.clone();
        let pairs = duplicate["continuity"]["relationships"].as_array_mut().unwrap();
        pairs.push(pairs[0].clone());
        fs::write(&path, serde_json::to_vec(&duplicate).unwrap()).unwrap();
        assert!(fresh.load_resident_memory(&path).is_err());
        assert!(fresh.citizen_drives(a).is_none() && fresh.cafe_decision(a).is_none());
        assert_eq!(fresh.behavior.memory_count(a), 0);
        assert_eq!(fresh.social.graph.get(a, b).copied(), initial);
        assert!(fresh.social.graph.get(a, PLAYER_ACTOR_ID).is_none());
        fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
        fresh.citizens.push(fresh.citizens[0].clone());
        assert!(fresh.load_resident_memory(&path).is_err());
        assert!(fresh.citizen_drives(a).is_none() && fresh.cafe_decision(a).is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn outing_episodes_restore_native_recall_after_clock_reset_without_social_side_effects() {
        let path = file();
        let (mut sim, [a, b]) = cohort();
        sim.player_wave_at(a, [0., 0., 0.], 600.);
        sim.last_time = 4200.;
        let chat = MemoryEntry {
            time: 4100., actor_id: b, kind: MemoryKind::FriendlyChat, place_id: 0,
            salience: 0.45, valence: 0.4, confidence: 1.,
        };
        sim.inject_citizen_memory(a, chat);
        sim.inject_citizen_memory(a, MemoryEntry { actor_id: sim.citizens[2].id, ..chat });
        sim.inject_citizen_memory(a, MemoryEntry { time: 0., salience: 0.1, ..chat });
        let wave = sim.behavior.strongest_player_memory(a, sim.last_time).unwrap();
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 0);

        let (mut fresh, _) = cohort();
        assert_eq!(fresh.last_time, 0.);
        assert_eq!(fresh.load_outing_memory(&path).unwrap(), 0);
        assert_eq!(fresh.behavior.memories_of(a), [
            MemoryEntry { time: -3600., ..wave }, MemoryEntry { time: -100., ..chat },
        ]);
        let restored = fresh.behavior.strongest_player_memory(a, 0.).unwrap();
        assert_eq!(restored.effective_weight(0.), wave.effective_weight(4200.));
        assert!(fresh.social.graph.get(a, PLAYER_ACTOR_ID).is_none());
        assert_eq!(fresh.behavior.stats.memories_recorded, 0);
        assert_eq!(fresh.behavior.stats.player_waves, 0);
        assert!(fresh.behavior.memories_of(b).is_empty());
        assert_eq!(fresh.load_outing_memory(&path).unwrap(), 0);
        assert_eq!(fresh.behavior.memory_count(a), 2);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn outing_episodes_reject_invalid_references_and_values_before_committing_any_resident() {
        let path = file();
        let (mut sim, [a, b]) = cohort();
        sim.player_wave_at(a, [0., 0., 0.], 1.);
        sim.inject_citizen_memory(b, MemoryEntry {
            time: 1., actor_id: a, kind: MemoryKind::FriendlyChat, place_id: 0,
            salience: 0.45, valence: 0.4, confidence: 1.,
        });
        let outings = sim.planner.as_mut().unwrap().outings.as_mut().unwrap();
        outings.residents[0].visits.push_back(Visit { day: 0, place: 0 });
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 1);
        let data: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let (mut fresh, _) = cohort();
        for (key, value) in [
            ("actor_id", json!(b)), ("actor_id", json!(sim.citizens[2].id)),
            ("actor_id", json!(PLAYER_ACTOR_ID)), ("kind", json!("RainCaught")),
            ("place/building", json!("changed")), ("place/id", json!(u32::MAX)),
            ("age_s", json!(-1.)), ("age_s", json!(86400.)), ("salience", json!(1.1)),
            ("confidence", json!(-0.1)), ("valence", json!(2.)),
        ] {
            let mut bad = data.clone();
            *bad.pointer_mut(&format!("/residents/1/episodes/0/{key}")).unwrap() = value;
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(fresh.load_outing_memory(&path).is_err(), "{key}");
        }
        for n in [2, crate::behavior::MEMORY_SLOTS + 1] {
            let mut bad = data.clone();
            bad["residents"][1]["episodes"] = Value::Array(vec![data["residents"][1]["episodes"][0].clone(); n]);
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(fresh.load_outing_memory(&path).is_err());
        }
        let mut bad = data.clone();
        bad["residents"][1]["identity"]["walker"] = json!(u32::MAX);
        fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(fresh.load_outing_memory(&path).is_err());
        assert!(fresh.behavior.memories_of(a).is_empty() && fresh.behavior.memories_of(b).is_empty());
        let outings = fresh.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(outings.residents[0].visits.is_empty());
        fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
        assert_eq!(fresh.load_outing_memory(&path).unwrap(), 1);
        assert_eq!(fresh.behavior.memories_of(b)[0].actor_id, a);
        fs::remove_file(path).unwrap();
    }
}
