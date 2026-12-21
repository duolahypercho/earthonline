//! Offscreen, same-present CPU evidence of commanded draws and the final TLAS
//! descriptor table. Neither depth survival nor a ray hit follows from this.
use super::*;
use crate::cluster_draw::PresentedFrame;
use crate::rt_scene::SceneState;
use serde_json::{Value, json};

pub(crate) fn requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("EO_LIVE_OFFSCREEN").as_deref() == Ok("1")
            && std::env::var("EO_GROVE_FRAME_EVIDENCE").as_deref() == Ok("1")
    })
}

const IDENTITY: [f32; 12] = [
    1., 0., 0., 0.,
    0., 1., 0., 0.,
    0., 0., 1., 0.,
];

pub(crate) struct Plant {
    pub source: usize,
    pub site: &'static str,
    pub ordinal: usize,
    pub seed: u32,
    pub rows: [u32; 2],
    pub demand: [bool; 2],
    pub replaced: [bool; 2],
    pub resident: Option<usize>,
    pub pair: Option<Pair>,
    pub range: Option<[u32; 2]>,
    pub matches: bool,
    pub history: bool,
}

pub(crate) struct Raster {
    pub epoch: u64,
    pub serial: u64,
    pub completed: u64,
    pub before: Option<u64>,
    pub offered: usize,
    pub issued: [usize; 4],
    pub slots: Vec<(Option<u64>, u64)>,
    pub plants: Vec<Plant>,
}

// The original static keys are sorted before TLAS placement. Lookup only the
// two relevant keys, including an adjacent duplicate if a pair was emitted twice.
pub(super) fn original(st: &SceneState, tlas: &wgpu::Tlas, row: u32) -> (Option<[usize; 3]>, bool) {
    let key = RtKey::Grove(row);
    let at = st.instances.partition_point(|k| *k < key);
    if st.instances.get(at) != Some(&key) { return (None, true); }
    let Some(instance) = tlas.get().get(at).and_then(Option::as_ref) else {
        return (None, false);
    };
    let ok = st.instances.get(at + 1) != Some(&key) && st.tlas_live && instance.mask == 0xff
        && instance.transform == IDENTITY
        && st.entries.get(&key).filter(|entry| entry.ready()).and_then(|entry| entry.built.as_ref())
            .is_some_and(|built| built.table_at == instance.custom_data);
    (Some([at, instance.custom_data as usize, instance.mask as usize]), ok)
}

fn representation(dynamic: bool, originals: [bool; 2]) -> &'static str {
    match (dynamic, originals) {
        (true, [false, false]) => "posed",
        (true, _) => "overlap",
        (false, [true, true]) => "original",
        (false, [false, false]) => "missing",
        (false, _) => "split",
    }
}

// Grove instances are the last dynamic block before the leaf twins. On a
// reuse frame use the committed counts, never this frame's empty placement list.
pub(super) fn placed(st: &SceneState, tlas: &wgpu::Tlas, i: usize, item: &Item) -> Option<[usize; 3]> {
    if !st.tlas_live || st.grove_owners.get(i) != Some(&item.owner) { return None; }
    let at = st.instances.len() + st.dyn_count.checked_sub(st.grove_owners.len())? + i;
    let instance = tlas.get().get(at)?.as_ref()?;
    let custom = RT_DYN_BIT | (item.job[6] / DYN_INST_WORDS as u32);
    (instance.transform == IDENTITY && instance.mask == RT_MASK_SCENE as u8 && instance.custom_data == custom)
        .then_some([at, instance.custom_data as usize, instance.mask as usize])
}

fn passes(issued: usize, eligible: usize) -> Option<usize> {
    if eligible == 0 { return (issued == 0).then_some(0); }
    (issued % eligible == 0).then_some(issued / eligible)
}

impl crate::Renderer {
    /// Call from the offscreen presentation callback. None means no comparable
    /// proof (including another camera, a later prepare, parking or overflow).
    pub fn observe_grove(&self, frame: PresentedFrame) -> Option<Value> {
        let (launch, revision) = frame.revision?;
        if self.planet.is_some() { return None; }
        let runtime = self.props.get()?.local_shadow_grove()?;
        let gpu = runtime.trace.as_ref()?;
        let scene = self.rt_scene.as_ref()?;
        let st = scene.state.lock().unwrap();
        let (origin, epoch, serial) = st.grove_origin?;
        if origin != frame || gpu.bank.pool != scene.dyn_buf { return None; }
        let r = runtime.observe_owners()?;
        if (epoch, serial) != (r.epoch, r.serial) { return None; }
        let trace = gpu.state.lock().unwrap();
        let (encoded, builds, rebuilt) = trace.encoded?;
        if trace.parked || r.epoch != gpu.epoch || r.serial != encoded || r.serial != trace.serial
            || trace.cache.len() > MAX_SLOTS || st.grove_owners.len() > MAX_SLOTS
        {
            return None;
        }
        let tlas = scene.tlas.lock().unwrap();
        let [camera, sun, pages, velocity] = r.issued;
        let active = |p: &&Plant| p.pair.is_some();
        // Runtime::draw always emits the entire eligible set per invocation.
        // A skip or non-integral replay cannot attest any individual submission.
        let cameras = r.plants.iter().filter(active).filter(|p| p.demand[0]).count();
        let casters = r.plants.iter().filter(active).filter(|p| p.demand[1]).count();
        let histories = r.plants.iter().filter(active).filter(|p| p.history && p.demand[0]).count();
        let replays = passes(pages, casters)?;
        let motions = passes(velocity, histories)?;
        if cameras != camera || casters != sun || motions > 1 { return None; }
        let mut ok = st.grove_owners.len() == trace.cache.len() && (!rebuilt || st.last_tlas_frame == st.frame_seq);
        let mut requested = 0usize;
        let mut missing = 0usize;
        let mut n = 0;
        let mut used = 0u64;
        let mut assigned = 0u64;
        let mut charged = 0u64;
        let mut owners = Vec::with_capacity(r.plants.len());
        for p in &r.plants {
            let wanted = p.demand != [false; 2];
            requested += usize::from(wanted);
            let originals = p.rows.map(|row| original(&st, &tlas, row));
            let static_slots = originals.map(|(entry, _)| entry);
            let mut matches = p.matches && originals.iter().all(|(_, valid)| *valid)
                && gpu.bank.rows.get(p.source) == Some(&p.rows);
            if let Some(slot) = p.resident {
                if slot >= r.slots.len() { return None; }
                matches &= assigned & (1u64 << slot) == 0;
                assigned |= 1u64 << slot;
            }
            let dynamic = if let Some(pair) = p.pair {
                let i = n;
                n += 1;
                let item = trace.cache.get(i)?;
                let slot = pair.slot;
                if slot >= MAX_SLOTS { return None; }
                let instance = placed(&st, &tlas, i, item);
                matches &= instance.is_some() && used & (1u64 << slot) == 0
                    && item.owner == (Owner { epoch: r.epoch, rows: p.rows, pair })
                    && item.job[0] as usize == p.source && item.pose == trace.pose
                    && p.range == Some([item.job[1], item.job[2]])
                    && item.job[6] as usize == gpu.bank.layout.instance(slot)
                    && item.job[7] as usize == gpu.bank.layout.geometry(slot)
                    && trace.admission.vertices[slot] == Some(item.job[8] as usize);
                used |= 1u64 << slot;
                // Cached Item::dirty describes its publication. It is not work
                // on a frame that reused the entire TLAS.
                let built = rebuilt && item.dirty;
                if built { charged += u64::from(pair.indices / 3); }
                Some(json!({
                    "slot": slot, "generation": pair.generation, "triangles": pair.indices / 3,
                    "tlas": instance, "geo_base": (gpu.bank.layout.geometry(slot) - DYN_GEO_BASE_W) / DYN_GEO_WORDS,
                    "built": built, "history": p.history,
                    "submitted": [usize::from(p.demand[0]), usize::from(p.demand[1]),
                        if p.demand[1] { replays } else { 0 }, if p.history && p.demand[0] { motions } else { 0 }],
                }))
            } else { None };
            let kind = representation(dynamic.is_some(), static_slots.map(|s| s.is_some()));
            if wanted && kind == "missing" { missing += 1; }
            // A cold or out-of-range pair can have no traced representative.
            // Report that gap separately from duplicate and split ownership.
            matches &= !matches!(kind, "overlap" | "split");
            ok &= matches;
            owners.push(json!({
                "source": p.source, "site": p.site, "ordinal": p.ordinal, "seed": p.seed,
                "rows": p.rows, "replaced": p.replaced, "demand": p.demand,
                "resident": p.resident, "static_tlas": static_slots, "dynamic": dynamic,
                "representation": kind, "consistent": matches,
            }));
        }
        let allowance = trace.allowance.min(gpu.bank.layout.triangles);
        let admissions = trace.admission.vertices.iter().filter(|v| v.is_some()).count();
        ok &= n == admissions && n == trace.cache.len()
            && n + trace.admission.deferred == r.offered
            && builds == charged && builds <= allowance;
        Some(json!({
            "frame": frame.frame, "revision": format!("{launch:x}-{revision}"),
            "epoch": r.epoch, "serial": r.serial, "completed_serial": r.completed,
            "completed_before_advance": r.before, "slots": r.slots,
            "scene_frame": st.frame_seq, "last_tlas_frame": st.last_tlas_frame,
            "tlas_live": st.tlas_live, "rebuilt_tlas": rebuilt,
            "admission": trace.serial, "encoded": encoded, "deferred": trace.admission.deferred,
            "allowance": allowance, "built_triangles": builds, "requested": requested,
            "offered_pairs": r.offered, "active_pairs": n, "missing_requested_rt": missing,
            "ownership_consistent": ok, "consistent": ok && missing == 0,
            "pose_bits": (n != 0).then_some(trace.pose),
            "clock_s": (n != 0).then(|| f32::from_bits(trace.pose[1])),
            "issued": r.issued, "c0_page_replays": replays, "velocity_passes": motions,
            "owners": owners,
        }))
    }
}

#[test]
fn distinguishes_grove_handoff_holes_and_duplicate_descriptors() {
    assert_eq!(representation(false, [true, true]), "original");
    assert_eq!(representation(true, [false, false]), "posed");
    assert_eq!(representation(false, [false, false]), "missing");
    for v in [[true, false], [false, true]] {
        assert_eq!(representation(false, v), "split");
        assert_eq!(representation(true, v), "overlap");
    }
    assert_eq!(representation(true, [true, true]), "overlap");
    assert_eq!(passes(208, 26), Some(8));
    assert_eq!(passes(207, 26), None);
    assert_eq!(passes(1, 0), None);
}
