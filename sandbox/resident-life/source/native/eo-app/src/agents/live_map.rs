//! Builder-only handoff for explicitly identified local resident maps.
//! Keep this object through archive opening and publication, then drop it
//! before warmup. Only the ordinary native writer may commit a resident day.
use super::{LifeContext, map_catalog, planning};
use anyhow::{Context, Result, ensure};
use eo_data::{Frame, places::{PlaceIndex, PlaceKind}};
use eo_sim::{LifeSim, life::assignments::Assignments};
use std::{path::{Path, PathBuf}, sync::Arc};

type Profile = (Vec<u32>, f64, u32);

pub(super) struct Start {
    /// Immutable catalog before local door alignment.
    pub(super) catalog: Arc<PlaceIndex>,
    lease: map_catalog::Lease,
    path: PathBuf,
    map_id: String,
    seed: u32,
    profile: Profile,
    pins: Option<Assignments>,
    armed: Option<Arc<PlaceIndex>>,
}

fn requested(ctx: &LifeContext, crowd: Option<f64>) -> Option<&str> {
    let npc = ctx.npc;
    if !ctx.local_play || ctx.lab_replay || crowd.is_some()
        || !npc.llm_mind || !npc.routines || !npc.behavior
    {
        return None;
    }
    ctx.resident_map.as_deref()
}

/// Resolve exactly the same profile that opens the resident archive. The
/// caller installs the returned catalog before the existing frontage survey.
pub(super) fn prepare(
    ctx: &mut LifeContext,
    baseline: &Arc<PlaceIndex>,
    seed: u32,
    crowd: Option<f64>,
) -> Result<Option<Start>> {
    let Some(map_id) = requested(ctx, crowd) else { return Ok(None) };
    let profile = planning::day_profile()?;
    if profile.0.is_empty() {
        return Ok(None);
    }
    let frame = ctx.resident_frame.context("missing loaded resident survey frame")?;
    let root = planning::profile_root(Some(map_id))?;
    Start::open(baseline, &root, map_id, frame, seed, profile).map(Some)
}

impl Start {
    fn open(
        baseline: &PlaceIndex,
        root: &Path,
        map_id: &str,
        frame: Frame,
        seed: u32,
        profile: Profile,
    ) -> Result<Self> {
        let (ids, seconds, world) = &profile;
        ensure!(!ids.is_empty() && (60. ..=1800.).contains(seconds), "invalid resident profile");
        let path = planning::map_archive(root, frame, *world, seed, ids)?;
        let (catalog, mut lease) = map_catalog::prepare(baseline, root, map_id, frame)?;
        let pins = lease.read_assignments(&path, seed, &catalog)?
            .unwrap_or_else(|| Assignments::new(seed));
        Ok(Self {
            catalog: Arc::new(catalog), lease, path, map_id: map_id.to_owned(),
            seed, profile, pins: Some(pins), armed: None,
        })
    }

    /// After enable_life(..., 0), before any population draw. Alignment can
    /// update a home's door, but it cannot change the tenant or place order.
    pub(super) fn arm(&mut self, life: &mut LifeSim) -> Result<()> {
        ensure!(life.seed == self.seed && life.enable_behavior && life.enable_routines,
            "different or inactive resident simulation");
        ensure!(life.citizens.is_empty(), "resident population already exists");
        if !Arc::ptr_eq(&self.catalog, &life.places) {
            ensure!(self.catalog.len() == life.places.len(), "changed resident catalog size");
            for (original, current) in self.catalog.all().iter().zip(life.places.all()) {
                ensure!(
                    original.id == current.id && original.building_id == current.building_id
                        && original.kind == current.kind && original.name == current.name
                        && original.centroid == current.centroid
                        && original.residential_units == current.residential_units
                        && original.storeys == current.storeys && original.open_hours == current.open_hours
                        && (original.kind == PlaceKind::Home || original.door == current.door),
                    "changed resident address at place {}", original.id
                );
            }
        }
        let pins = self.pins.take().context("resident assignments already armed")?;
        life.arm_assignments(pins)?;
        self.armed = Some(life.places.clone());
        Ok(())
    }

    /// The native archive must already hold its own writer lock. Recheck the
    /// profile after population, rather than assuming settings stayed fixed.
    pub(super) fn publish(&mut self, life: &LifeSim) -> Result<()> {
        self.commit(life, &planning::day_profile()?)
    }

    fn commit(&mut self, life: &LifeSim, profile: &Profile) -> Result<()> {
        ensure!(&self.profile == profile && life.seed == self.seed, "resident profile changed");
        ensure!(self.armed.as_ref().is_some_and(|catalog| Arc::ptr_eq(catalog, &life.places)),
            "missing or changed armed resident catalog");
        let (ids, seconds, world) = profile;
        let status = life.resident_archive_status().context("resident archive is not attached")?;
        ensure!(
            life.resident_archive_attached_at(&self.path)
                && status["map"]["id"].as_str() == Some(self.map_id.as_str())
                && status["map"]["world"].as_u64() == Some(u64::from(*world))
                && status["citizens"] == serde_json::json!(ids)
                && status["interval_s"].as_f64() == Some(*seconds)
                && status["write_failed"].as_bool() == Some(false)
                && ids.iter().all(|&id| life.daily_resident(id)),
            "resident archive does not match the prepared profile"
        );
        let pins = life.initial_assignments()?;
        self.lease.publish(&self.path, self.seed, &self.catalog, pins)?;
        self.armed = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::places::{DoorAnchor, Place};
    use eo_sim::{
        Network,
        stalls::{ParkingDims, StallRegistry},
        standards::{SignalTiming, Standards},
        venues::VenueRegistry,
    };

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "eo-live-map-{}-{:?}", std::process::id(), std::thread::current().id()
            ));
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn open(&self, source: &PlaceIndex) -> Start {
            Start::open(
                source, &self.0.join("map-v1-test"), "test", Frame::sf(), 5, profile(),
            ).unwrap()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn profile() -> Profile {
        (vec![0], 300., 2)
    }

    fn catalog() -> PlaceIndex {
        let place = |id: &str, kind: PlaceKind, x: f64| Place {
            id: 0, building_id: id.into(), name: String::new(), kind,
            door: DoorAnchor { pos: [x, 0.], normal: [0., 1.] },
            centroid: [x, -4.], residential_units: u32::from(kind == PlaceKind::Home),
            storeys: 2, open_hours: kind.default_open_hours(),
        };
        PlaceIndex::from_places(vec![
            place("20", PlaceKind::Home, 0.),
            place("30", PlaceKind::Workplace, 20.),
        ])
    }

    fn simulation(places: Arc<PlaceIndex>) -> LifeSim {
        let mut life = LifeSim::new(
            5, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new(),
        );
        life.enable_routines = true;
        life.enable_behavior = true;
        life.enable_vehicles = false;
        life.enable_social = false;
        life
    }

    #[test]
    fn live_map_skips_unidentified_inactive_replay_and_crowd_builds() {
        let mut ctx = LifeContext::default();
        ctx.local_play = true;
        ctx.npc.llm_mind = true;
        ctx.npc.routines = true;
        ctx.npc.behavior = true;
        assert!(requested(&ctx, None).is_none());
        ctx.resident_map = Some("test".into());
        assert_eq!(requested(&ctx, None), Some("test"));
        assert!(requested(&ctx, Some(12.)).is_none());
        ctx.lab_replay = true;
        assert!(requested(&ctx, None).is_none());
        ctx.lab_replay = false;
        ctx.local_play = false;
        assert!(requested(&ctx, None).is_none());
        ctx.local_play = true;
        ctx.npc.llm_mind = false;
        assert!(requested(&ctx, None).is_none());
        ctx.npc.llm_mind = true;
        ctx.npc.routines = false;
        assert!(requested(&ctx, None).is_none());
        ctx.npc.routines = true;
        ctx.npc.behavior = false;
        assert!(requested(&ctx, None).is_none());
    }

    #[test]
    fn live_map_accepts_aligned_home_but_rejects_other_catalog_changes() {
        let tmp = Scratch::new();
        let source = catalog();
        let mut start = tmp.open(&source);
        let mut rows = source.all().to_vec();
        rows[0].door.pos[0] += 0.5;
        let mut wrong = rows.clone();
        wrong.swap(0, 1);
        assert!(start.arm(&mut simulation(Arc::new(PlaceIndex::from_places(wrong)))).is_err());
        let mut wrong = rows.clone();
        wrong[1].door.pos[0] += 0.5;
        assert!(start.arm(&mut simulation(Arc::new(PlaceIndex::from_places(wrong)))).is_err());
        let mut life = simulation(Arc::new(PlaceIndex::from_places(rows)));
        start.arm(&mut life).unwrap();
        assert!(start.arm(&mut life).is_err());
        assert!(start.commit(&life, &profile()).is_err());
        assert!(!start.path.with_extension("assignments").exists());
    }

    #[test]
    fn live_map_publishes_only_after_matching_archive_and_replays_the_original_home() {
        let tmp = Scratch::new();
        let paths = eo_data::DataPaths::discover().unwrap();
        let net = Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        let original = catalog();
        let mut start = tmp.open(&original);
        let mut life = simulation(start.catalog.clone());
        start.arm(&mut life).unwrap();
        life.populate_near(&net, [0., 0.], 400., 1, 0.);
        let sidecar = start.path.with_extension("assignments");
        assert!(start.commit(&life, &profile()).is_err());
        life.enable_planner(eo_sim::world_mind::WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        )).unwrap();
        life.open_resident_archive(&start.path, &[0], 0., 300.).unwrap();
        assert!(start.commit(&life, &profile()).is_err());
        life.record_resident_map(Some("test"), 2).unwrap();
        assert!(start.commit(&life, &(vec![0], 300., 3)).is_err());
        assert!(!sidecar.exists());
        start.commit(&life, &profile()).unwrap();
        let bytes = std::fs::read(&sidecar).unwrap();
        assert!(start.commit(&life, &profile()).is_err());
        assert!(life.set_cafe_balance(0, 231));
        life.finish_resident_archive().unwrap();
        drop(start);

        let mut rows = original.all().to_vec();
        let mut added = rows[0].clone();
        added.building_id = "10".into();
        added.door.pos = [500., 0.];
        added.centroid = [500., -4.];
        rows.insert(0, added);
        let mut start = tmp.open(&PlaceIndex::from_places(rows));
        let mut life = simulation(start.catalog.clone());
        start.arm(&mut life).unwrap();
        life.populate_near(&net, [500., 0.], 400., 1, 0.);
        assert_eq!(life.citizens[0].home_place, 0);
        assert_eq!(life.places.get(0).unwrap().building_id, "20");
        life.enable_planner(eo_sim::world_mind::WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        )).unwrap();
        life.open_resident_archive(&start.path, &[0], 0., 300.).unwrap();
        life.record_resident_map(Some("test"), 2).unwrap();
        start.commit(&life, &profile()).unwrap();
        assert_eq!(life.resident_balance_cents(0), Some(231));
        assert_eq!(std::fs::read(sidecar).unwrap(), bytes);
        life.discard_resident_archive();
    }
}
