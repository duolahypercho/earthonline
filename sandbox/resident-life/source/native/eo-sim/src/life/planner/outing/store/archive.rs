//! Optional resident save file. Only a settled snapshot leaves the simulation
//! thread. At most one immutable snapshot may be queued behind the writer.
//! A separate lock file stays valid across atomic replacement of the data.
use super::*;
use std::sync::{
    Arc,
    atomic::AtomicBool,
    mpsc::{self, SyncSender, TrySendError},
};
use std::thread::{self, JoinHandle};

struct Progress {
    written: AtomicU64,
    failed: AtomicBool,
}

pub(in crate::life::planner::outing) struct Archive {
    path: std::path::PathBuf,
    jobs: SyncSender<Snapshot>,
    writer: JoinHandle<Result<()>>,
    status: Arc<Progress>,
    next_s: f64,
    interval_s: f64,
    deferred: u64,
    attempted: u64,
    peak_capture_us: u64,
    peak_s: f64,
    neighborhood: Option<Value>,
    map: Option<Value>,
    restored: Option<usize>,
}
fn lock(path: &Path) -> Result<File> {
    let mut sibling = path
        .file_name()
        .context("missing memory file name")?
        .to_os_string();
    sibling.push(".lock");
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path.with_file_name(sibling))?;
    file.try_lock()
        .context("another resident session owns this file")?;
    Ok(file)
}
fn existing(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(info) => {
            ensure!(
                info.file_type().is_file() && info.len() <= MAX_BYTES,
                "not a bounded resident file"
            );
            let mut data = Vec::new();
            File::open(path)?
                .take(MAX_BYTES + 1)
                .read_to_end(&mut data)?;
            ensure!(data.len() as u64 <= MAX_BYTES, "resident file too large");
            Ok(Some(data))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
impl Archive {
    fn new(
        path: &Path,
        start_at: f64,
        interval_s: f64,
        guard: File,
        mut prior: Option<Vec<u8>>,
    ) -> Result<Self> {
        let (jobs, rx) = mpsc::sync_channel::<Snapshot>(1);
        let status = Arc::new(Progress {
            written: AtomicU64::new(0),
            failed: AtomicBool::new(false),
        });
        let progress = status.clone();
        let path = path.to_owned();
        let attached_path = path.clone();
        let writer = thread::Builder::new()
            .name("eo-resident-save".into())
            .spawn(move || {
                let _guard = guard;
                for snapshot in rx {
                    let result = (|| -> Result<()> {
                        ensure!(
                            existing(&path)? == prior,
                            "resident file changed outside this session"
                        );
                        let bytes = snapshot.bounded_bytes()?;
                        replace(&path, &bytes)?;
                        prior = Some(bytes);
                        Ok(())
                    })();
                    if let Err(error) = result {
                        progress.failed.store(true, Ordering::Release);
                        return Err(error);
                    }
                    progress.written.fetch_add(1, Ordering::Release);
                }
                Ok(())
            })?;
        Ok(Self {
            path: attached_path,
            jobs,
            writer,
            status,
            next_s: start_at + interval_s,
            interval_s,
            deferred: 0,
            attempted: 0,
            peak_capture_us: 0,
            peak_s: 0.,
            neighborhood: None,
            map: None,
            restored: None,
        })
    }
    fn close(self) -> Result<u64> {
        drop(self.jobs);
        self.writer
            .join()
            .map_err(|_| anyhow::anyhow!("resident writer panicked"))??;
        Ok(self.status.written.load(Ordering::Acquire))
    }
}

impl LifeSim {
    /// For an explicitly selected local play session. Start on a fresh world
    /// builder, never on a render or simulation step. The directory must exist.
    /// A mismatched save is left intact and can never become the new baseline.
    pub fn open_resident_archive(
        &mut self,
        path: &Path,
        ids: &[CitizenId],
        now: f64,
        interval_s: f64,
    ) -> Result<usize> {
        ensure!(
            (60. ..=1800.).contains(&interval_s) && now.is_finite() && now >= 0.,
            "invalid resident save clock or interval"
        );
        let guard = lock(path)?;
        let prior = existing(path)?;
        let restore = prior.is_some().then_some(path);
        let mut archive = Archive::new(path, now, interval_s, guard, prior)?;
        let restored = match self.begin_resident_day(ids, restore, now) {
            Ok(count) => count,
            Err(error) => {
                archive.close()?;
                return Err(error);
            }
        };
        archive.restored = restore.map(|_| restored);
        self.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .archive = Some(archive);
        Ok(restored)
    }

    /// Direct identity list for infrequent front-door changes. Fetching
    /// diagnostics here would also audit every unrelated fixture and meal.
    pub(crate) fn archive_members(&self) -> Option<Vec<crate::life::CitizenId>> {
        let o = self.planner.as_ref()?.outings.as_ref()?;
        o.archive.as_ref()?;
        Some(o.residents.iter().map(|r| r.cid).collect())
    }

    /// Verify the currently locked writer without exporting a local pathname.
    pub fn resident_archive_attached_at(&self, path:&std::path::Path) -> bool {
        self.planner.as_ref().and_then(|p| p.outings.as_ref())
            .and_then(|o| o.archive.as_ref()).is_some_and(|a| a.path == path)
    }

    pub(crate) fn has_resident_archive(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| o.archive.is_some())
    }

    /// Local opt-in only. Find existing places after the district has registered
    /// its venues. Never synthesize a countertop, meal or road from a place ID.
    /// The same native rules remain responsible for actual access and payment.
    pub fn connect_resident_neighborhood(
        &mut self,
        net: &crate::Network,
        allow_bicycle: bool,
    ) -> Result<()> {
        use crate::life::AgeGroup;
        use crate::venues::{SmartSlotKind, VenueKind};
        let o = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .filter(|o| !o.started && o.archive.as_ref().is_some_and(|a| a.neighborhood.is_none()))
            .context("connect to a single fresh resident archive")?;
        let ids = o.residents.iter().map(|r| r.cid).collect::<Vec<_>>();
        let adults: Vec<_> = o
            .residents
            .iter()
            .filter_map(|r| {
                let c = self.citizens.get(r.index).filter(|c| r.matches(c))?;
                (c.profile.age_group == AgeGroup::Adult
                    && self
                        .places
                        .get(c.home_place)
                        .is_some_and(|p| p.kind == PlaceKind::Home)
                    && self
                        .places
                        .get(c.work_place)
                        .is_some_and(|p| p.kind == PlaceKind::Workplace))
                .then_some(c.id)
            })
            .collect();
        let mut dining = std::collections::BTreeSet::new();
        let mut lounges = Vec::new();
        for v in self.venues.all() {
            if v.kind != VenueKind::Cafe {
                continue;
            }
            for &pid in self.places.by_building(&v.building_id) {
                let Some(p) = self.places.get(pid) else {
                    continue;
                };
                if matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                    && self.posted_meal(pid).is_some()
                {
                    dining.insert(pid);
                }
                if adults.len() >= 2
                    && p.kind == PlaceKind::Bar
                    && v.counter.is_none()
                    && v.slots
                        .iter()
                        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
                        .count()
                        >= 2
                {
                    let nearest = self
                        .citizens
                        .iter()
                        .filter(|c| adults.contains(&c.id))
                        .filter_map(|c| self.places.get(c.home_place))
                        .map(|home| distance(home.door.pos, p.door.pos))
                        .filter(|d| d.is_finite())
                        .min_by(f64::total_cmp)
                        .unwrap_or(f64::INFINITY);
                    if nearest <= 500. {
                        lounges.push((nearest, pid));
                    }
                }
            }
        }
        // Prices at a public table always come from a native posted meal.
        // The opt-in household rates match the compiled sandbox's base terms.
        if !adults.is_empty() {
            self.set_households(&adults, 1600, 625)?;
            self.set_flexible_evenings(&adults)?;
            self.set_after_work_choices(true, false)?;
            self.set_independent_after_work(true)?;
        }
        // Cafés can stream in after the roster. The absence of a posted
        // table at startup cannot authorize an unpriced meal choice.
        self.set_dining_choices(0)?;
        self.set_grounded_dining_preferences(true)?;
        self.set_lunch_comparison(true)?;
        self.set_lunch_disruptions(true)?;
        let refresh = refresh::DiningRefresh::new(self);
        self.planner.as_mut().unwrap().outings.as_mut().unwrap().meal_refresh = Some(refresh);
        lounges.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let lounge = lounges
            .into_iter()
            .map(|(_, id)| id)
            .find(|&id| self.set_gathering_place(id).is_ok());
        if lounge.is_some() {
            self.enable_gathering_reply_drafts()?;
        }
        let cycle = if allow_bicycle && !adults.is_empty() {
            self.reserve_nearby_cycle(net, &adults)
        } else {
            None
        };
        let a = self
            .planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .archive
            .as_mut()
            .unwrap();
        a.neighborhood = Some(
            json!({"cohort":ids,"households":adults,"posted_meal_places":dining,
            "lounge":lounge,"bicycle_search":allow_bicycle,"bicycle_owner":cycle,
            "food_evidence":"a destination visit alone does not establish a meal"}),
        );
        Ok(())
    }

    /// Report the map chosen by the world loader without exposing the
    /// local save path. The identity cannot be swapped mid-simulation.
    pub fn record_resident_map(&mut self, id: Option<&str>, world: u32) -> Result<()> {
        let archive = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .and_then(|o| o.archive.as_mut()).context("missing resident archive")?;
        ensure!(archive.map.is_none() && world <= 999_999, "resident map is already fixed or invalid");
        let status = if archive.restored.is_some() { "restored" } else { "new" };
        archive.map = Some(json!({"id":id, "world":world, "startup":status,
            "restored_residents":archive.restored.unwrap_or_default()}));
        Ok(())
    }

    pub fn resident_archive_status(&self) -> Option<Value> {
        let o = self.planner.as_ref()?.outings.as_ref()?;
        let a = o.archive.as_ref()?;
        let ids: Vec<_> = o.residents.iter().map(|r| r.cid).collect();
        // Check current bindings at inspection time. Startup receipts are
        // historical and cannot represent late arrivals or changed places.
        let support = self.resident_map_support(&ids);
        let homes: Vec<_> = o.residents.iter().filter_map(|r| {
            let c = self.citizens.get(r.index).filter(|c| r.matches(c))?;
            self.residence_status(c.home_place)
        }).collect();
        Some(
            json!({"citizens":ids,"map":a.map,"loaded_home_observations":homes,"home_survey":self.home_survey(),"map_support":support,"current_lounge":self.resident_lounge(),
            "written":a.status.written.load(Ordering::Acquire),"deferred":a.deferred,
            "neighborhood":a.neighborhood,"meal_refresh":o.refresh_status(self),"attempted":a.attempted,"peak_capture_us":a.peak_capture_us,"peak_s":a.peak_s,
            "write_failed":a.status.failed.load(Ordering::Acquire),"observing":true,
            "inference_enabled":o.accepting,"interval_s":a.interval_s}),
        )
    }

    /// Copy and validate bounded state after settlement. Encoding and all
    /// filesystem work belong to the resident writer. A failed claim check
    /// keeps the previous file and retries later.
    pub(in crate::life) fn checkpoint_resident_day(&mut self, time: f64) {
        let Some(a) = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .and_then(|o| o.archive.as_ref())
        else {
            return;
        };
        if !time.is_finite() || time < a.next_s || a.status.failed.load(Ordering::Acquire) {
            return;
        }
        let before = std::time::Instant::now();
        let snapshot = self.collect_memory(true);
        let a = self
            .planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .archive
            .as_mut()
            .unwrap();
        match snapshot.map(|(snapshot, _)| a.jobs.try_send(snapshot)) {
            Ok(Ok(())) => a.next_s = time + a.interval_s,
            Ok(Err(TrySendError::Disconnected(_))) => {
                a.status.failed.store(true, Ordering::Release)
            }
            _ => {
                a.deferred = a.deferred.saturating_add(1);
                a.next_s = time + 30_f64.min(a.interval_s);
            }
        }
        a.attempted = a.attempted.saturating_add(1);
        let elapsed = before.elapsed().as_micros().min(u64::MAX as u128) as u64;
        if elapsed > a.peak_capture_us {
            a.peak_capture_us = elapsed;
            a.peak_s = time;
        }
    }

    /// A background builder can become obsolete before its first step.
    /// Return the lock without inventing a new snapshot of an unseen day.
    pub fn discard_resident_archive(&mut self) {
        if let Some(archive) = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .and_then(|o| o.archive.take())
            && let Err(e) = archive.close()
        {
            eprintln!("resident archive retirement failed: {e:#}");
        }
    }

    /// Use from a retired world after the step worker has stopped. Always
    /// drain admitted writes, even if the final state is between transactions.
    pub fn finish_resident_archive(&mut self) -> Result<Option<u64>> {
        let Some(archive) = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .and_then(|o| o.archive.take())
        else {
            return Ok(None);
        };
        let last = self.collect_memory(true).and_then(|(snapshot, _)| {
            archive
                .jobs
                .send(snapshot)
                .map_err(|_| anyhow::anyhow!("resident writer stopped"))
        });
        let writes = archive.close()?;
        last.context("kept the last settled resident checkpoint")?;
        Ok(Some(writes))
    }
}
