//! Relay currently observed residential shells. The render loop owns KitDoors.
//! The simulation owns permissions. An entry observation never installs a bed,
//! changes a schedule, or implicitly opens a front door.
use super::loaded_homes::{HomeUnits, loaded_homes};
use crate::{house_items::HouseItems, kit_doors::KitDoors};
use eo_data::places::{PlaceId, PlaceIndex, PlaceKind};
use eo_render::enterable::KitEntry;
use eo_sim::{LifeSim, life::residence::LoadedResidence, venues::{VenueKind, VenueLayout}};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock, Weak, atomic::{AtomicU64, Ordering}, mpsc},
};

type Layouts = BTreeMap<String, Option<VenueLayout>>;

#[derive(Default)]
struct Batch {
    // All live private shells, even when a missing or ambiguous entrance
    // prevents the narrower receipt survey from producing a row.
    shells: BTreeSet<String>,
    rows: Vec<LoadedResidence>,
    entries: BTreeMap<String, Arc<KitEntry>>,
    items: Option<Arc<HouseItems>>,
    worker: Weak<Worker>,
    layouts: OnceLock<Layouts>,
}

struct Job {
    batch: Weak<Batch>,
    homes: Vec<LoadedResidence>,
}

impl Job {
    fn measure(self) {
        let mut layouts = Layouts::new();
        for receipt in self.homes {
            // A superseded feed drops its batch. Stop before another house.
            let Some(batch) = self.batch.upgrade() else { return };
            let layout = batch.entries.get(&receipt.building_id).and_then(|entry|
                super::home_passage::passage(entry, &receipt, batch.items.as_deref()));
            layouts.insert(receipt.building_id, layout);
        }
        if let Some(batch) = self.batch.upgrade() {
            let _ = batch.layouts.set(layouts);
        }
    }
}

/// One running measurement and one replaceable set. Only the worker waits.
struct Worker {
    next: Arc<Mutex<Option<Job>>>,
    wake: mpsc::SyncSender<()>,
}

enum Submission {
    Queued,
    Busy,
    Closed,
}

impl Worker {
    fn start() -> Option<Arc<Self>> {
        let next = Arc::new(Mutex::new(None::<Job>));
        let queue = next.clone();
        let (wake, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new().name("resident-home-passage".into()).spawn(move || {
            while rx.recv().is_ok() {
                let job = queue.lock().unwrap().take();
                if let Some(job) = job { job.measure(); }
            }
        }).map_err(|error| eprintln!("resident passage worker unavailable: {error}")).ok()?;
        Some(Arc::new(Self { next, wake }))
    }

    fn submit(&self, job: Job) -> Submission {
        let Ok(mut next) = self.next.try_lock() else { return Submission::Busy };
        *next = Some(job);
        match self.wake.try_send(()) {
            Ok(()) | Err(mpsc::TrySendError::Full(())) => Submission::Queued,
            Err(mpsc::TrySendError::Disconnected(())) => {
                *next = None;
                Submission::Closed
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Feed {
    revision: AtomicU64,
    rows: Mutex<Arc<Batch>>,
}

impl Feed {
    fn send(&self, revision:u64, rows:Vec<LoadedResidence>) -> bool {
        self.publish(revision, Batch { rows, ..Default::default() })
    }

    fn publish(&self, revision:u64, mut batch:Batch) -> bool {
        if revision == 0 || batch.rows.iter().any(|row| row.revision == 0 || row.revision > revision) { return false; }
        for row in &batch.rows {
            if let Some(key) = building_key(&row.building_id) {
                batch.shells.insert(key.to_owned());
            }
        }
        let Ok(mut current) = self.rows.try_lock() else { return false };
        if revision <= self.revision.load(Ordering::Relaxed) { return false; }
        *current = Arc::new(batch);
        self.revision.store(revision, Ordering::Release);
        true
    }

    #[cfg(test)]
    fn receive(&self, seen:u64) -> Option<(u64,Arc<Batch>)> {
        if self.revision.load(Ordering::Acquire) == seen { return None; }
        let batch = self.rows.try_lock().ok()?;
        let revision = self.revision.load(Ordering::Acquire);
        (revision > seen).then(|| (revision, Arc::clone(&*batch)))
    }
}

/// A starter and its replacement share a single metadata pass. Only the
/// existing simulation builder can block for the kit or read files.
#[derive(Clone)]
pub(super) struct Prepare {
    root: PathBuf,
    units: Arc<OnceLock<Option<HomeUnits>>>,
    kit: Option<(crate::solids::ResidentKit, Arc<eo_render::kit::KitSet>)>,
    pub(super) original: Arc<PlaceIndex>,
}

impl Prepare {
    pub(super) fn before_population(&self, ctx: &mut super::LifeContext, focus: [f64; 3]) {
        let units = self.units.get_or_init(|| match HomeUnits::load(&self.root) {
            Ok(data) => Some(data),
            Err(error) => {
                eprintln!("resident house metadata unavailable: {error:#}");
                None
            }
        });
        let Some(map) = &mut ctx.walk_map else { return };
        // Derive from the immutable world on every district restart. Never
        // reinterpret a previously moved entrance as an original facade.
        let mut index = self.original.clone();
        if let (Some(units), Some((slot, set))) = (units, &self.kit)
            && let Some(city) = slot.wait()
        {
            // All prior agents have retired. The active kit already marks
            // landmark claims, exclusions and mixed-use blocks separately.
            match super::loaded_homes::resolve_near(&index, units, city, set,
                [focus[0], focus[1]], super::SIM_RADIUS_M, &Default::default()) {
                Ok(aligned) => index = Arc::new(aligned),
                Err(e) => eprintln!("resident home anchors unavailable: {e:#}"),
            }
        }
        if !map.places.as_ref().is_some_and(|prior| Arc::ptr_eq(prior, &index)) {
            Arc::make_mut(map).places = Some(index.clone());
        }
        ctx.places = Some(index);
    }
}

pub(super) struct Surveyor {
    pub(super) prepare: Prepare,
    worker: Option<Arc<Worker>>,
    live: bool,
    last: Option<u64>,
    sent: u64,
}
impl Surveyor {
    pub(super) fn start(world: &crate::World, original: Arc<PlaceIndex>) -> Self {
        let prepare = Prepare {
            root: world.paths.repo_root.clone(),
            units: Arc::new(OnceLock::new()),
            kit: world.resident_kit.clone().zip(world.kit.clone()),
            original,
        };
        Self { prepare, worker: Worker::start(), live: false, last: None, sent: 0 }
    }

    pub(super) fn suspend(&mut self) {
        self.live = false;
        self.last = None;
    }

    /// Called after the prior simulation has retired, before starting its
    /// replacement. Wait for an observation from the new address catalog.
    pub(super) fn installed(&mut self, feed: &Feed) {
        if let Some(serial) = self.sent.checked_add(1)
            && feed.send(serial, Vec::new())
        {
            self.sent = serial;
            self.last = None;
            self.live = true;
        }
    }

    pub(super) fn update(&mut self, doors:&KitDoors, places:&PlaceIndex, feed:&Feed) {
        if !self.live { return; }
        let epoch = doors.shell_epoch();
        if self.last == Some(epoch) { return; }
        let Some(catalog) = self.prepare.units.get() else { return };
        let Some(serial) = self.sent.checked_add(1) else { return };
        let serial = serial.max(epoch);
        let rows: Vec<_> = catalog.as_ref().map(|units| loaded_homes(doors, places, units, serial))
            .unwrap_or_default().into_iter().filter_map(|mut row| {
            // Feed order is independent of individual shell lifetimes.
            row.revision = doors.home_shell(&row.building_id)?;
            Some(row)
        }).collect();
        // Keep the exact immutable entries from this shell set. A cached
        // building with the same address cannot supply a replacement mesh.
        let open = doors.open_entries();
        let shells = open.iter().filter(|entry| !crate::shops::is_shop(entry)
            && !entry.interior.rooms.iter().any(|r|
                matches!(r.kind.as_str(), "shop" | "office" | "restaurant" | "cafe")))
            .filter_map(|entry| building_key(&entry.id).map(str::to_owned)).collect();
        let entries = open.into_iter().filter(|entry|
            rows.iter().any(|row| row.building_id == entry.id && row.door == entry.mouth
                && row.normal == entry.normal && row.floor_y == entry.floor))
            .map(|entry| (entry.id.clone(), entry)).collect();
        let batch = Batch {
            shells, rows, entries, items: doors.items.clone(),
            worker: self.worker.as_ref().map(Arc::downgrade).unwrap_or_default(),
            layouts: OnceLock::new(),
        };
        if feed.publish(serial, batch) {
            self.last = Some(epoch);
            self.sent = serial;
        }
    }
}

#[derive(Default)]
pub(super) struct Bound {
    revision: u64,
    active: BTreeMap<String,(u32, LoadedResidence)>,
    pending: Option<Weak<Batch>>,
    retry_worker: bool,
    ready: bool,
    tries: usize,
    pause: Option<u32>,
}

fn same_entry(a:&LoadedResidence,b:&LoadedResidence) -> bool {
    a.building_id == b.building_id && a.units == b.units && a.door == b.door
        && a.outside == b.outside && a.normal == b.normal && a.floor_y == b.floor_y
        && a.level == b.level
}

fn building_key(id: &str) -> Option<&str> {
    let bare = id.strip_prefix("sf-building-").unwrap_or(id);
    (!bare.is_empty() && bare.trim() == bare && !bare.starts_with("sf-building-")).then_some(bare)
}

fn assigned(owners: &[String], receipt: &LoadedResidence) -> bool {
    building_key(&receipt.building_id).is_some_and(|bare|
        owners.iter().filter(|key| key.as_str() == bare).count() == 1)
}

/// Resolve only archived households whose buildings are physically open.
/// Ambiguous private aliases are all guarded. A shared lobby or a commercial
/// tenant cannot become a private target through a building-name match.
fn private_places(places: &PlaceIndex, owners: &[String], shells: &BTreeSet<String>) -> Vec<PlaceId> {
    let mut ids = BTreeSet::new();
    for key in owners.iter().filter(|key| shells.contains(*key)) {
        let full = format!("sf-building-{key}");
        let matches = places.by_building(key).iter().chain(places.by_building(&full));
        if matches.clone().all(|&id| places.get(id).is_some_and(|p|
            p.kind == PlaceKind::Home && p.residential_units == 1
                && building_key(&p.building_id) == Some(key.as_str())))
        {
            ids.extend(matches.copied());
        }
    }
    ids.into_iter().collect()
}

// A furnished room already has its own surveyed path. Preserve that venue
// only when the current shell also matches the private leaf's exact frame.
fn furnished(life: &LifeSim, receipt: &LoadedResidence) -> bool {
    let Some(id) = life.venues.by_building(&receipt.building_id) else { return false };
    let Some(room) = life.venues.get(id) else { return false };
    let [x,z] = receipt.door;
    let [a,b] = receipt.outside;
    let y = receipt.floor_y;
    room.kind == VenueKind::House && !room.slots.is_empty() && room.floor_y == y
        && room.door_center == [x,y,z] && room.door_normal == receipt.normal
        && room.entrance_outside.iter().zip([a,y,b]).all(|(v,t)| (v-t).abs() <= 1e-6)
}

impl Bound {
    pub(super) fn active(&self) -> &BTreeMap<String,(u32, LoadedResidence)> {
        &self.active
    }

    fn retry_due(&mut self) -> bool {
        let Some(ref mut n) = self.pause else { return false };
        *n = n.saturating_sub(1);
        *n == 0
    }

    fn needs_sync(&mut self, ready: bool, revision: u64) -> bool {
        revision != self.revision || self.ready != ready || self.retry_worker || self.retry_due()
            || self.pending.as_ref().and_then(Weak::upgrade)
                .is_some_and(|batch| batch.layouts.get().is_some())
    }

    pub(super) fn sync(&mut self, life:&mut LifeSim, feed:&Feed) {
        let revision = feed.revision.load(Ordering::Acquire);
        if revision == 0 { return; }
        let ready = life.residential_archive_ready();
        if !self.needs_sync(ready, revision) { return; }
        // Keep publication and admission ordered. The render thread uses
        // try_lock and retries the same epoch if this brief handoff is busy.
        let Ok(current) = feed.rows.try_lock() else { return };
        let revision = feed.revision.load(Ordering::Acquire);
        let rows = &current.rows;
        let layouts = current.layouts.get();
        let waiting = self.pending.as_ref().is_some_and(|batch| batch.ptr_eq(&Arc::downgrade(&current)));
        self.pending = None;
        self.retry_worker = false;
        if revision != self.revision || ready != self.ready { self.tries = 0; }
        self.pause = None;
        self.ready = ready;
        let mut rejected = BTreeMap::<String, usize>::new();
        let mut retry = false;
        let mut measure = Vec::new();
        let owners = life.archived_home_keys().unwrap_or_default();
        let mut managed = private_places(&life.places, &owners, &current.shells);
        // A furnished venue with independent authority keeps its original
        // path when no private receipt was produced for this shell.
        managed.retain(|&id| {
            let Some(p) = life.places.get(id) else { return false };
            let existing = life.venues.by_building(&p.building_id).and_then(|v| life.venues.get(v));
            !existing.is_some_and(|room| room.kind == VenueKind::House && !room.slots.is_empty())
                || rows.iter().any(|r| building_key(&r.building_id) == building_key(&p.building_id))
        });
        life.set_loaded_private_homes(&managed);
        let missing = managed.iter().filter(|&&id| life.places.get(id).is_some_and(|p|
            !rows.iter().any(|r| building_key(&r.building_id) == building_key(&p.building_id))
        )).count();
        if missing > 0 { rejected.insert("private shell without receipt".into(), missing); }
        let batch: BTreeMap<_,_> = rows.iter().map(|r|(r.building_id.as_str(),r)).collect();
        // Preserve the original revision and occupied claims of unchanged
        // rooms when a different shell loads. Revoke old entries first.
        let prior = self.active.len();
        self.active.retain(|key,(place, receipt)| {
            if ready && assigned(&owners, receipt) && life.residence_receipt(*place) == Some(receipt)
                && batch.get(key.as_str()).is_some_and(|next|
                    next.revision == receipt.revision && same_entry(next, receipt)) { return true; }
            life.unload_residence(*place,receipt.revision);
            false
        });
        let mut changed = self.active.len() != prior;
        for receipt in rows.iter() {
            if self.active.contains_key(&receipt.building_id) { continue; }
            if !ready || !assigned(&owners, receipt) { continue; }
            let layout = if furnished(life, receipt) {
                None
            } else if let Some(layouts) = layouts {
                let Some(Some(layout)) = layouts.get(&receipt.building_id) else {
                    *rejected.entry("passage geometry unavailable".into()).or_default() += 1;
                    continue;
                };
                Some(layout.clone())
            } else {
                measure.push(receipt.clone());
                continue;
            };
            match life.register_residence(receipt.clone(), &[]) {
                Ok(place) => {
                    if let Some(layout) = layout
                        && let Err(reason) = life.register_home_passage(place, receipt, layout)
                    {
                        life.unload_residence(place, receipt.revision);
                        *rejected.entry(reason.to_string()).or_default() += 1;
                        continue;
                    }
                    changed = true;
                    self.active.insert(receipt.building_id.clone(),(place,receipt.clone()));
                }
                Err(reason) => {
                    retry = true;
                    *rejected.entry(reason.to_string()).or_default() += 1;
                }
            }
        }
        if !measure.is_empty() {
            let count = measure.len();
            let batch = Arc::downgrade(&current);
            let status = if waiting {
                Submission::Queued
            } else if let Some(worker) = current.worker.upgrade() {
                worker.submit(Job { batch: batch.clone(), homes: measure })
            } else {
                Submission::Closed
            };
            match status {
                Submission::Queued => {
                    self.pending = Some(batch);
                    rejected.insert("passage pending".into(), count);
                }
                Submission::Busy => {
                    self.retry_worker = true;
                    rejected.insert("passage pending".into(), count);
                }
                Submission::Closed => {
                    rejected.insert("passage worker unavailable".into(), count);
                }
            }
        }
        self.revision = revision;
        let observed = rows.len();
        drop(current);
        // Retry unresolved ownership after 1, 4 and 20 simulation seconds.
        // A new address batch or archive activation resets this budget.
        if !self.retry_worker && self.pending.is_none() {
            self.tries += 1;
            self.pause = retry.then(|| [60, 240, 1200].get(self.tries - 1).copied()).flatten();
        }
        life.record_home_survey(observed, self.active.len(), revision, self.tries, &rejected);
        if changed { life.refresh_resident_lounges(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home(revision:u64) -> LoadedResidence {
        LoadedResidence { building_id:"house".into(), units:1, door:[1., 2.],
            outside:[1.,2.6], normal:[0.,1.], floor_y:0., level:0, revision }
    }

    #[test]
    fn no_frame_polling_or_stale_home_replay() {
        let feed=Feed::default();
        assert!(feed.receive(0).is_none());
        assert!(!feed.send(1,vec![home(2)]));
        assert!(feed.send(1,vec![home(1)]));
        let (rev, homes)=feed.receive(0).unwrap();
        assert_eq!(homes.rows.len(),1);
        assert!(feed.receive(rev).is_none());
        assert!(!feed.send(1,vec![]));
        // If the app streamed two sets before the next step, only the
        // last set is current. A rebuilt sim can ask for it from zero.
        assert!(feed.send(2,vec![home(2)]));
        assert!(feed.send(3,vec![]));
        assert_eq!(feed.receive(0).unwrap().0,3);
        assert!(feed.receive(rev).unwrap().1.rows.is_empty());
        assert!(feed.receive(3).is_none());
    }

    #[test]
    fn feed_and_live_shell_have_distinct_generations() {
        let feed = Feed::default();
        assert!(feed.send(7, vec![home(4)]));
        assert_eq!(feed.receive(0).unwrap().1.rows[0].revision, 4);
        assert!(feed.send(9, vec![home(8)]));
        assert_eq!(feed.receive(7).unwrap().1.rows[0].revision, 8);
        assert!(!feed.send(10, vec![home(0)]));
        let mut bound = Bound { pause: Some(2), ..Default::default() };
        assert!(!bound.retry_due());
        assert!(bound.retry_due());
        // A busy stream lock keeps a due retry pending.
        assert!(bound.retry_due());
    }

    #[test]
    fn unchanged_shell_keeps_identity_across_an_unrelated_opening() {
        let first=home(1);
        let mut next=home(2);
        assert!(same_entry(&first,&next));
        next.floor_y += 0.01;
        assert!(!same_entry(&first,&next));
        let feed=Feed::default();
        let guard=feed.rows.lock().unwrap();
        assert!(!feed.send(1,vec![home(1)]));
        drop(guard);
        assert!(feed.send(1,vec![home(1)]));
    }

    #[test]
    fn worker_replaces_queued_shells_and_old_completion_cannot_wake_new_batch() {
        // Hold the receiver to make the queue deterministic.
        let (wake, rx) = mpsc::sync_channel(1);
        let worker = Worker { next: Arc::new(Mutex::new(None)), wake };
        let feed = Feed::default();
        assert!(feed.send(1, vec![home(1)]));
        let old = feed.receive(0).unwrap().1;
        assert!(matches!(worker.submit(Job { batch: Arc::downgrade(&old), homes: old.rows.clone() }),
            Submission::Queued));
        assert!(feed.send(2, vec![home(2)]));
        let current = feed.receive(1).unwrap().1;
        assert!(matches!(worker.submit(Job { batch: Arc::downgrade(&current), homes: current.rows.clone() }),
            Submission::Queued));
        rx.try_recv().unwrap();
        assert!(rx.try_recv().is_err());
        let job = worker.next.lock().unwrap().take().unwrap();
        assert_eq!(job.homes[0].revision, 2);
        let mut bound = Bound { revision: 2, ready: true,
            pending: Some(Arc::downgrade(&current)), ..Default::default() };
        old.layouts.set(Layouts::new()).unwrap();
        assert!(!bound.needs_sync(true, 2));
        job.measure();
        assert!(bound.needs_sync(true, 2));
        assert!(current.layouts.get().unwrap()["house"].is_none());
    }

    #[test]
    fn private_fence_covers_open_assigned_aliases_only() {
        use eo_data::places::{DoorAnchor, Place};
        let unit = |id: &str, kind, count| Place {
            id: 0, building_id: id.into(), name: String::new(), kind,
            door: DoorAnchor { pos: [1., 2.], normal: [0., 1.] },
            centroid: [1., 1.], residential_units: count, storeys: 1, open_hours: [0., 24.],
        };
        let places = PlaceIndex::from_places(vec![
            unit("house", PlaceKind::Home, 1), unit("sf-building-house", PlaceKind::Home, 1),
            unit("remote", PlaceKind::Home, 1), unit("unassigned", PlaceKind::Home, 1),
            unit("lobby", PlaceKind::Home, 12), unit("mixed", PlaceKind::Home, 1),
            unit("sf-building-mixed", PlaceKind::Workplace, 0),
        ]);
        let owners = ["house","remote","lobby","mixed"].map(str::to_owned);
        let open = ["house","unassigned","lobby","mixed"].map(str::to_owned).into_iter().collect();
        assert_eq!(private_places(&places, &owners, &open), vec![0,1]);
        assert!(private_places(&places, &owners, &BTreeSet::new()).is_empty());
        assert!(private_places(&places, &[], &open).is_empty());
    }

    #[test]
    fn late_layout_cannot_admit_old_owner_or_revive_removed_shell() {
        use eo_data::places::{DoorAnchor, Place, PlaceKind};
        use eo_sim::{Network, SignalTiming, Standards, life::{AgeGroup, residence::ResidenceAdmission},
            stalls::{ParkingDims, StallRegistry}, venues::{VenueRegistry, house_layout}};
        let paths = eo_data::DataPaths::discover().unwrap();
        let net = Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        let homes = (0..40).map(|i| Place {
            id: i, building_id: i.to_string(), name: String::new(), kind: PlaceKind::Home,
            door: DoorAnchor { pos: [i as f64 * 4., 4.], normal: [0., 1.] },
            centroid: [i as f64 * 4., 2.], residential_units: 1, storeys: 1, open_hours: [0., 24.],
        }).collect();
        let mut life = LifeSim::new(5, Arc::new(PlaceIndex::from_places(homes)),
            StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.populate_near(&net, [0., 0.], 300., 40, 9.);
        life.citizens.retain(|c| c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused);
        life.citizens.truncate(1);
        let actor = life.citizens[0].id;
        let place = life.citizens[0].home_place;
        let address = life.places.get(place).unwrap();
        let mut receipt = home(1);
        receipt.building_id = address.building_id.clone();
        receipt.door = address.door.pos;
        receipt.outside = [receipt.door[0], 4.6];
        let mut layout = house_layout(&receipt.building_id, "", receipt.door, receipt.normal, 0.);
        layout.entrance_outside = [receipt.door[0], 0., 4.6];
        layout.slots.clear();
        let archive = std::env::temp_dir().join(format!(
            "eo-home-stream-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        life.enable_planner(eo_sim::world_mind::WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        )).unwrap();
        life.planner_limits(0, 10.);
        life.open_resident_archive(&archive, &[actor], 0., 300.).unwrap();

        let feed = Feed::default();
        let mut bound = Bound::default();
        let (wake, _rx) = mpsc::sync_channel(1);
        let worker = Arc::new(Worker { next: Arc::new(Mutex::new(None)), wake });
        let publish = |serial, r: &LoadedResidence| {
            assert!(feed.publish(serial, Batch {
                rows: vec![r.clone()], worker: Arc::downgrade(&worker), ..Default::default()
            }));
            feed.receive(0).unwrap().1
        };
        // The physical shell can be open even when no receipt survives
        // validation. Its assigned resident must not take the legacy path.
        let shells = BTreeSet::from([receipt.building_id.clone()]);
        assert!(feed.publish(1, Batch { shells, ..Default::default() }));
        bound.sync(&mut life, &feed);
        assert_eq!(life.residence_admission(&life.citizens[0], place), ResidenceAdmission::Denied);
        assert!(bound.pending.is_none());
        assert!(feed.send(2, vec![]));
        bound.sync(&mut life, &feed);
        assert_eq!(life.residence_admission(&life.citizens[0], place), ResidenceAdmission::Unmanaged);
        receipt.revision = 3;
        let old = publish(3, &receipt);
        bound.sync(&mut life, &feed);
        assert!(bound.pending.is_some() && life.residence_receipt(place).is_none());
        assert_eq!(life.residence_admission(&life.citizens[0], place), ResidenceAdmission::Denied);
        receipt.revision = 4;
        let current = publish(4, &receipt);
        old.layouts.set(BTreeMap::from([(receipt.building_id.clone(), Some(layout.clone()))])).unwrap();
        bound.sync(&mut life, &feed);
        assert!(life.home_passage(place).is_none() && life.residence_receipt(place).is_none());
        current.layouts.set(BTreeMap::from([(receipt.building_id.clone(), Some(layout))])).unwrap();
        bound.sync(&mut life, &feed);
        assert_eq!(life.residence_receipt(place), Some(&receipt));
        assert_eq!(life.residence_admission(&life.citizens[0], place), ResidenceAdmission::Owner);
        assert!(life.home_passage(place).is_some());
        assert!(feed.send(5, vec![]));
        bound.sync(&mut life, &feed);
        assert!(bound.active.is_empty() && life.residence_receipt(place).is_none());
        life.discard_resident_archive();
        std::fs::remove_file(archive.with_extension("json.lock")).unwrap();
    }
}
