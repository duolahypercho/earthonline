//! EO_LUMEN_EVIDENCE=1 enables diagnostic shader hooks and the still-shot
//! readback. The extra atomics make this unsuitable for timing measurements.
use super::{RtKey, RtScene};
mod coverage;
pub(crate) mod far;
pub(crate) mod groom;
pub(crate) mod probe;
pub(crate) mod projected;
pub mod live;
pub(crate) mod front;
mod submissions;
use crate::{GpuContext, Renderer, rt_gi::lumen::scene::{COUNTER_BYTES, classes}};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{cell::Cell, sync::OnceLock};

// The live host accepts still requests after pipeline construction. Decide
// once for the process so evidence cannot be armed against uninstrumented GI.
fn capture_mode(args: &[String]) -> bool {
    let has = |flag: &str| args.iter().any(|a| a == flag);
    if has("--bench") {
        return false;
    }
    if has("--clip") {
        return has("--play-look") && has("--scene-light-capture");
    }
    if has("--play") {
        return args.iter().rev().find(|a| matches!(a.as_str(), "--devlogs" | "--no-devlogs"))
            .is_some_and(|a| a == "--devlogs");
    }
    has("--shots") || has("--scene-cards") || has("--scale-card")
}

#[cfg(test)]
thread_local! {
    static TEST_OBSERVE: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn with_test_observer<R>(body: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) { TEST_OBSERVE.set(self.0); }
    }
    let _reset = Reset(TEST_OBSERVE.replace(true));
    body()
}

pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_OBSERVE.get() {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("EO_LUMEN_EVIDENCE").as_deref() == Ok("1")
            && capture_mode(crate::rt_gi::process_args())
    })
}

impl RtScene {
    pub(crate) fn card_ownership(&self) -> Option<[u64; 2]> {
        Some(self.surface_cache.as_ref()?.ownership())
    }

    pub(crate) fn card_residency(&self) -> Option<Value> {
        Some(self.surface_cache.as_ref()?.residency())
    }
}

pub(crate) enum Stage {
    Update,
    Gather,
}

// The first 72 atlas counters cover lighting and directional transport. Only the native updater and the GI trace
// with the atlas bound can report directional transport. Accumulate Q16
// totals as two atomic words so even a bright HD shot cannot wrap at 65536.
pub(crate) fn instrument(source: &mut String, stage: Stage) {
    assert_eq!(source.matches("// lrc:observe").count(), 1, "Lumen observation hook");
    *source = source.replace("// lrc:observe", "lc_observe(i);");
    if matches!(stage, Stage::Gather) {
        assert_eq!(source.matches("// lrc:applied").count(), 1, "Lumen transport hook");
        source.push_str(r#"
fn lrc_sum(slot:u32, value:f32) {
    if (!(value >= 0. && value < 65536.)) {
        atomicAdd(&lc.counts[65u], 1u);
        return;
    }
    let q = u32(round(value * 65536.));
    let prev = atomicAdd(&lc.counts[slot], q);
    if (prev + q < prev) { atomicAdd(&lc.counts[slot + 1u], 1u); }
}
"#);
        *source = source.replace("// lrc:applied", r#"
    if (lc.settings.y != 0u) {
        lrc_sum(62u, tap.w);
        if (tap.r > 0.) { atomicAdd(&lc.counts[64u], 1u); }
        lrc_sum(66u, lk_luma(tap.rgb));
        lrc_sum(68u, lk_luma(residual));
        lrc_sum(70u, lk_luma(hardware));
    }"#);
    }
}

// Only the selected view may consume this request. The pointer is used
// solely for equality during the synchronous draw, never dereferenced.
thread_local! {
    static ARMED: Cell<Option<*const RtScene>> = const { Cell::new(None) };
}

fn during_draw(owner: Option<*const RtScene>, draw: impl FnOnce()) {
    struct Restore(Option<*const RtScene>);
    impl Drop for Restore {
        fn drop(&mut self) { ARMED.set(self.0); }
    }
    let _restore = Restore(ARMED.replace(owner));
    draw();
}

pub(super) fn take(owner: *const RtScene) -> bool {
    if ARMED.get() != Some(owner) {
        return false;
    }
    ARMED.set(None);
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    capture: u64,
    gi: u64,
    far: far::View,
    // Cumulative traced updates and updated probes for the directional cache.
    native: Option<(u64, u64)>,
}

fn stamp(renderer: &Renderer) -> Option<Stamp> {
    Some(Stamp {
        capture: renderer.view_rt_scene()?.lumen_surface_cache_frames()?,
        gi: renderer.rt_gi()?.stats().traced_frames,
        far: far::View::capture(renderer),
        native: renderer.radiance_cache().filter(|c| c.lumen_radiance_cache_active()).map(|c| {
            let stats = c.stats();
            (stats.traced_frames, stats.probes_updated)
        }),
    })
}

fn validate_updates(before: Stamp, after: Stamp, words: &[u32; 72]) -> Result<()> {
    match (before.native, after.native) {
        (None, None) => ensure!(words[32..].iter().all(|&w| w == 0), "Unexpected directional counters"),
        (Some((a, start)), Some((b, end))) => {
            let rays = end.checked_sub(start)
                .and_then(|n| n.checked_mul(u64::from(crate::radiance_cache::MAX_RAYS_PER_PROBE)));
            ensure!(b.checked_sub(a) == Some(1) && rays == Some(u64::from(words[32])),
                "Directional rays do not match the scheduled Lumen update");
        }
        _ => anyhow::bail!("Directional cache changed within one shot frame"),
    }
    Ok(())
}

fn validate_counts(words: &[u32; 72], pages: u32) -> Result<()> {
    let sum = |slots: &[usize]| slots.iter().map(|&i| u64::from(words[i])).sum::<u64>();
    ensure!(pages > 0 && sum(&[0, 1, 2]) == u64::from(pages) * 16 * 16,
        "Incomplete Lumen card capture");
    ensure!(sum(&[5, 6, 7, 8, 10]) == u64::from(words[4]) && words[34] <= words[8],
        "Unbalanced Lumen card lookups");
    ensure!(sum(&[39, 40, 41, 42, 43, 44, 45, 46, 56, 57]) == u64::from(words[38])
        && words[47] <= words[39] && words[61] <= words[39] && words[49] <= words[48],
        "Unbalanced Lumen directional cache counters");
    let weight = u64::from(words[62]) | (u64::from(words[63]) << 32);
    let full = u64::from(words[39] - words[61]);
    ensure!((full << 16..=u64::from(words[39]) << 16).contains(&weight) && words[64] <= words[39],
        "Directional weight does not match accepted Lumen samples");
    Ok(())
}

fn validate_card_coverage(words: &[u32; 72], extra: &[u8], pages: u32) -> Result<()> {
    ensure!(extra.len() == COUNTER_BYTES as usize - 288, "Incomplete card receiver counters");
    let at = |i: usize| u64::from(u32::from_le_bytes(extra[4*i..4*i+4].try_into().unwrap()));
    ensure!(at(0) + at(1) + at(5) == u64::from(pages)*16*16 && at(3) <= at(2),
        "Unbalanced page visibility");
    ensure!(at(4) == at(5)+at(6)+at(7), "Unbalanced multiview coverage");
    let models = crate::rt_gi::lumen::scene::MODEL_START - 72;
    let hits = at(models);
    let witness = at(models + 1);
    ensure!(hits <= at(9) && if hits == 0 { witness == 0 } else { (1..=8192).contains(&(witness >> 8)) },
        "Invalid streamed model hit or TLAS witness");
    ensure!(at(models+2) + at(models+3) <= at(0), "Raster history exceeds retained intersections");
    ensure!(at(26)+at(27) == u64::from(pages)*4 && at(30) <= at(26)*32,
        "Unbalanced card light tiles");
    ensure!(at(31) == 0, "Stale card light mask");
    ensure!((at(32)+at(33)+at(34)+at(35))*16 == u64::from(words[11]),
        "Radiosity temporal decisions do not cover all traced probes");
    ensure!(at(36)+at(37)+at(38)+at(39) == u64::from(words[32]),
        "Radiance refinement decisions do not cover all traced directions");
    ensure!(at(40) + at(41) == 0 || at(42) + at(43) == 0,
        "Two opaque final gathers in the same draw");
    crate::gi_contact::evidence::validate(&extra[44 * 4..(groom::START - 72) * 4], [at(42), at(43)])?;
    groom::validate(&extra[(groom::START - 72) * 4..(probe::START - 72) * 4])?;
    probe::validate(&extra[(probe::START - 72) * 4..(far::START - 72) * 4])?;
    let mut totals = [0u64; 3];
    for class in 0..6 {
        let start = 8 + 3*class;
        ensure!(at(start + 2) <= at(start + 1), "More matches than lookups for class {class}");
        for (i, sum) in totals.iter_mut().enumerate() { *sum += at(start+i); }
    }
    ensure!(totals == [words[0],words[4],words[8]].map(u64::from), "Card receiver classes do not balance");
    Ok(())
}

fn validate_copy(bytes: &[u8], pages: u32, before: Stamp, after: Stamp) -> Result<[u32; 72]> {
    ensure!(bytes.len() >= COUNTER_BYTES as usize, "Incomplete Lumen readback");
    let (bytes, extra) = bytes.split_at(COUNTER_BYTES as usize);
    let (_, extra) = classes::split(extra)?;
    let (trace, extra) = probe::trace::split(extra)?;
    if !trace.is_empty() {
        probe::trace::report(trace)?;
    }
    if !extra.is_empty() {
        let (_, extra) = projected::split(extra)?;
        let start = 116 * 4;
        crate::gi_contact::evidence::corner::validate(
            &bytes[start..start + crate::gi_contact::evidence::WORDS * 4], extra)?;
    }
    let words: [u32; 72] = std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    });
    validate_counts(&words, pages)?;
    validate_card_coverage(&words, &bytes[288..], pages)?;
    validate_updates(before, after, &words)?;
    far::validate(&bytes[far::START * 4..(far::START + far::WORDS) * 4], words[33], before.far, after.far)?;
    Ok(words)
}

// Count submitted owners, including the reflection-only tail. Cached
// alternatives which didn't make the TLAS cannot compete for a ray.
fn model_owners<'a>(
    group: u32,
    keys: impl Iterator<Item = &'a RtKey>,
    lookup: impl Fn(&RtKey) -> Option<Option<u32>>,
) -> Option<(usize, usize)> {
    let (mut models, mut boxes) = (0, 0);
    for key in keys {
        match *key {
            RtKey::Model(_) if lookup(key)? == Some(group) => models += 1,
            RtKey::FarAuthored(id) if id == group => boxes += 1,
            _ => {}
        }
    }
    Some((models, boxes))
}

// Read only on synchronous evidence draws, after releasing the card cache.
// Keep a lookup with an unprovable join visible but leave its owner unknown.
fn model_owner(scene: &RtScene, witness: &Value) -> Option<Value> {
    let number = |k: &str| u32::try_from(witness[k].as_u64()?).ok();
    let key = RtKey::Model(number("base")?);
    let slot = number("tlas_slot")? as usize;
    let geometry = number("geometry")?;
    let st = scene.state.lock().unwrap();
    if !st.tlas_live || st.instances.get(slot) != Some(&key) {
        return None;
    }
    let entry = st.entries.get(&key)?;
    let group = entry.model_group?;
    let built = entry.built.as_ref()?;
    let part = entry.geoms.get(geometry as usize)?;
    let tlas = scene.tlas.lock().unwrap();
    let instance = tlas.get().get(slot)?.as_ref()?;
    if !entry.ready() || geometry >= built.table_len
        || instance.custom_data != number("custom")? || built.table_at != instance.custom_data
        || instance.transform != super::local::moved(built.origin)
        || instance.mask == 0 || instance.mask != scene.static_instance_mask()
    {
        return None;
    }
    let (models, boxes) = model_owners(group, st.instances.iter().chain(&st.far_city.shown),
        |k| Some(st.entries.get(k)?.model_group))?;
    Some(json!({
        "group": group, "build_serial": built.build_serial, "geometry_updates": built.geometry_updates,
        "active_models": models, "active_boxes": boxes, "mask": instance.mask,
        "triangles": entry.triangles, "first_index": part.first_index,
        "index_count": part.index_count, "material": part.material,
    }))
}

/// Join a synchronous draw to its still-current model publication.
/// A delayed observer can report the raw slot but never use this join.
pub(crate) fn attach_model(scene: &RtScene, bytes: &[u8], counters: &mut Value) -> Result<()> {
    let at = (crate::rt_gi::lumen::scene::MODEL_START + 1) * 4;
    let packed = u32::from_le_bytes(bytes[at..at+4].try_into().unwrap());
    if packed != 0 {
        let mut witness = scene.surface_cache.as_ref().and_then(|cache| cache.model_witness(packed))
            .ok_or_else(|| anyhow::anyhow!("Missing streamed model for sampled frame"))?;
        let owner = model_owner(scene, &witness);
        witness["ray_owner"] = owner.unwrap_or(Value::Null);
        counters["nanite_models"]["witness"] = witness;
    }
    Ok(())
}

fn status(before: Option<Stamp>, after: Option<Stamp>) -> &'static str {
    match (before, after) {
        (Some(a), Some(b)) if a.gi == b.gi => "gi_not_traced",
        (Some(a), Some(b)) if a.capture == b.capture => "no_card_capture",
        (Some(a), Some(b)) if b.capture.checked_sub(a.capture) == Some(1)
            && b.gi.checked_sub(a.gi) == Some(1) => "recorded",
        (None, None) => "no_surface_cache_or_gi",
        _ => "unpaired_passes",
    }
}

pub struct Candidate<'a> {
    renderer: &'a Renderer,
    frame: usize,
    before: Option<Stamp>,
    after: Option<Stamp>,
    before_draw: submissions::Snapshot,
    after_draw: submissions::Snapshot,
    glass: Option<crate::glass_runs::submission::Capture>,
}

impl<'a> Candidate<'a> {
    pub fn sample(renderer: &'a Renderer, frame: usize, draw: impl FnOnce()) -> Self {
        let before = stamp(renderer);
        let before_draw = submissions::Snapshot::capture(renderer);
        if let Some(samples) = renderer.light_samples.get() {
            samples.arm_contact(renderer);
        }
        let glass = crate::glass_runs::submission::observe(renderer, || {
            during_draw(renderer.view_rt_scene().map(std::ptr::from_ref), draw);
        });
        Self { renderer, frame, before, after: stamp(renderer), before_draw, glass,
            after_draw: submissions::Snapshot::capture(renderer) }
    }

    /// Called only after the winning draw has submitted the full frame,
    /// while the shot still owns the device and before any other view.
    pub fn read(self, ctx: &GpuContext, saved: usize) -> Result<Value> {
        self.read_inner(ctx, saved, true)
    }

    /// Clip observations keep the same frame and view checks without a
    /// second readback of front receiver images.
    pub fn read_cards(self, ctx: &GpuContext, saved: usize) -> Result<Value> {
        self.read_inner(ctx, saved, false)
    }

    fn read_inner(self, ctx: &GpuContext, saved: usize, receivers: bool) -> Result<Value> {
        ensure!(self.frame == saved && self.after == stamp(self.renderer)
            && self.after_draw == submissions::Snapshot::capture(self.renderer),
            "Lumen evidence does not belong to saved frame {saved}");
        let state = if self.before_draw.same_view(self.after_draw) {
            status(self.before, self.after)
        } else {
            "view_changed"
        };
        let mut out = json!({
            "shot_frame": saved, "status": state, "regional": self.renderer.planet_scene().is_some(),
            "draw_submissions": self.before_draw.report(self.after_draw, saved),
            "scope": "Single draw. Card matches include cache updates. Directional sums precede clipping and compositing. No visible pixel attribution.",
        });
        if state != "recorded" {
            return Ok(out);
        }
        let scene = self.renderer.view_rt_scene().unwrap();
        let cache = scene.surface_cache.as_ref().unwrap();
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot Lumen counters"),
            size: cache.shot_bytes(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        ensure!(cache.copy_sample(&mut enc, &buffer),
            "Lumen counters unavailable for frame {saved}");
        let glass = self.glass.as_ref().filter(|_| receivers);
        let commands = glass.and_then(|g| g.copy(self.renderer, &mut enc));
        ctx.queue.submit([enc.finish()]);
        let readback = crate::read_mapped(ctx, &buffer)?;
        let (bytes, probes) = readback.split_at(cache.sample_bytes() as usize);
        let words = validate_copy(bytes, cache.page_count(), self.before.unwrap(), self.after.unwrap())?;
        // The radiance updater reads cards first. The radiosity trace has its
        // own counters, so only the remaining matches belong to the GI gather.
        out["gi_card_matches"] = (words[8] - words[34]).into();
        out["gi_trace"] = self.after.unwrap().gi.into();
        out["surface_cache"] = cache.shot_report(bytes);
        let (base, extra) = bytes.split_at(COUNTER_BYTES as usize);
        let (updater, extra) = classes::split(extra)?;
        if !updater.is_empty() {
            out["surface_cache"]["counters"]["lookup_owners"] = classes::report(base, updater)?;
        }
        if projected::bytes() != 0 {
            let (_, extra) = probe::trace::split(extra)?;
            let (hit, _) = projected::split(extra)?;
            out["projected_height"] = projected::report(hit)?;
        }
        if !probes.is_empty() {
            out["surface_cache"]["radiosity"]["probes"] = cache.probe_report(probes, &scene.dyn_lights_extractor.lock().unwrap())?;
        }
        attach_model(scene, bytes, &mut out["surface_cache"]["counters"])?;
        if receivers {
            out["receivers"] = coverage::report(ctx, self.renderer, &out)?;
            if let Some(g) = glass {
                out["receivers"]["glass_submission"] = g.report(ctx, self.renderer, saved, commands.as_ref())?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_evidence_counts_submitted_model_and_box_owners() {
        let first = RtKey::Model(40);
        let second = RtKey::Model(62);
        let near = [first, RtKey::Model(70), RtKey::FarAuthored(5)];
        let groups = |key: &RtKey| match *key {
            RtKey::Model(40 | 62) => Some(Some(7)),
            RtKey::Model(70) => Some(None),
            _ => None,
        };
        assert_eq!(model_owners(7, near.iter(), groups), Some((1, 0)));
        let far = [RtKey::FarAuthored(7), second];
        assert_eq!(model_owners(7, near.iter().chain(&far), groups), Some((2, 1)));
        assert_eq!(model_owners(7, [first, first].iter(), groups), Some((2, 0)));
        assert!(model_owners(7, [first, RtKey::Model(9)].iter(), groups).is_none());
    }

    #[test]
    fn lumen_evidence_excludes_timing_and_ordinary_play() {
        let allowed = |args: &str| capture_mode(&args.split_whitespace().map(String::from).collect::<Vec<_>>());
        assert!(allowed("--shots views.json --play-look"));
        assert!(allowed("--play --play-look --quality high --devlogs --no-audio"));
        assert!(!allowed("--play --devlogs --no-devlogs"));
        assert!(!allowed("--play --quality high"));
        assert!(!allowed("--bench --play-look --devlogs"));
        assert!(!allowed("--bench --shots views.json"));
        assert!(allowed("--clip route.json --play-look --scene-light-capture"));
        assert!(!allowed("--clip route.json --play-look"));
        assert!(!allowed("--clip route.json --scene-light-capture"));
        assert!(!allowed("--bench --clip route.json --play-look --scene-light-capture"));
    }

    #[test]
    fn lumen_evidence_rejects_missing_or_stale_updater_rays() {
        let mut words = [0; 72];
        let start = Stamp { capture: 8, gi: 17, native: Some((9, 128)), far: Default::default() };
        let finish = Stamp { capture: 9, gi: 18, native: Some((10, 130)), ..start };
        assert!(validate_updates(start, finish, &words).is_err());
        words[32] = 128;
        assert!(validate_updates(start, finish, &words).is_ok());
        assert!(validate_updates(start, Stamp { native: Some((9, 130)), ..finish }, &words).is_err());
        assert!(validate_updates(start, Stamp { native: Some((10, 127)), ..finish }, &words).is_err());
        let absent = Stamp { native: None, ..start };
        assert!(validate_updates(absent, absent, &words).is_err());
    }

    #[test]
    fn lumen_evidence_pairs_one_cache_capture_and_one_traced_gather() {
        let start = Some(Stamp { capture: 8, gi: 17, native: None, far: Default::default() });
        let finish = |capture, gi| status(start, Some(Stamp { capture, gi, native: None, far: Default::default() }));
        assert_eq!(finish(9, 18), "recorded");
        assert_eq!(finish(8, 18), "no_card_capture");
        assert_eq!(finish(9, 17), "gi_not_traced");
        assert_eq!(finish(10, 19), "unpaired_passes");
        assert_eq!(finish(0, 1), "unpaired_passes");
        assert_eq!(status(None, None), "no_surface_cache_or_gi");
        assert_eq!(status(start, None), "unpaired_passes");
    }

    #[test]
    fn lumen_evidence_distinguishes_empty_gather_from_missing_capture() {
        let mut counts = [0; 72];
        assert!(validate_counts(&counts, 1).is_err());
        counts[1] = 256;
        assert!(validate_counts(&counts, 1).is_ok());
        counts[38] = 2;
        counts[39] = 1;
        counts[56] = 1;
        assert!(validate_counts(&counts, 1).is_err());
        counts[62] = 65536;
        assert!(validate_counts(&counts, 1).is_ok());
        counts[61] = 2;
        assert!(validate_counts(&counts, 1).is_err());
        counts[61] = 0;
        counts[34] = 1;
        assert!(validate_counts(&counts, 1).is_err());
    }

    #[test]
    fn lumen_evidence_rejects_cross_class_and_stale_visibility_counts() {
        let mut words = [0u32;72];
        words[0] = 7;
        words[4] = 4;
        words[8] = 3;
        words[11] = 48;
        words[32] = 64;
        let mut extra = [0u32; COUNTER_BYTES as usize / 4 - 72];
        extra[26..32].copy_from_slice(&[3,1,12,4,2,0]);
        extra[32..36].copy_from_slice(&[1,1,1,0]);
        extra[36..40].copy_from_slice(&[16,32,12,4]);
        extra[0] = 90;
        extra[1] = 160;
        extra[4..8].copy_from_slice(&[9,6,1,2]);
        extra[14..17].copy_from_slice(&[7,3,3]);
        extra[18] = 1;
        let valid = |e: &[u32]| validate_card_coverage(&words, bytemuck::cast_slice(e), 1).is_ok();
        assert!(valid(&extra));
        let models = crate::rt_gi::lumen::scene::MODEL_START - 72;
        let mut observed = extra;
        observed[9] = 1;
        observed[18] = 0;
        observed[models..].copy_from_slice(&[1, (8192 << 8) | 255, 89, 1]);
        assert!(valid(&observed));
        for bad in [[0, 256, 0, 0], [1, 0, 0, 0], [1, 8193 << 8, 0, 0],
                    [2, 256, 0, 0], [1, 256, 90, 1]] {
            observed[models..].copy_from_slice(&bad);
            assert!(!valid(&observed));
        }
        extra[40] = 20;
        assert!(valid(&extra));
        extra[43] = 1;
        assert!(!valid(&extra));
        extra[40] = 0;
        assert!(valid(&extra));
        extra[43] = 0;
        extra[37] -= 1;
        assert!(!valid(&extra));
        extra[37] += 1;
        extra[35] = 1;
        assert!(!valid(&extra));
        extra[35] = 0;
        extra[31] = 1;
        assert!(!valid(&extra));
        extra[31] = 0;
        extra[26] -= 1;
        assert!(!valid(&extra));
        extra[26] += 1;
        extra[16] = 1;
        extra[19] = 2;
        assert!(!valid(&extra));
        extra[16] = 3;
        extra[19] = 0;
        extra[1] -= 1;
        assert!(!valid(&extra));
        extra[1] += 1;
        extra[7] += 1;
        assert!(!valid(&extra));
    }

    #[test]
    fn lumen_evidence_is_scoped_to_a_single_draw_and_view() {
        let owner = std::ptr::dangling::<RtScene>();
        let other = std::ptr::null::<RtScene>();
        during_draw(Some(owner), || {
            assert!(!take(other));
            assert!(take(owner));
            assert!(!take(owner));
        });
        during_draw(Some(owner), || {});
        assert!(!take(owner));
        assert!(std::panic::catch_unwind(|| {
            during_draw(Some(std::ptr::dangling::<RtScene>()), || panic!("aborted shot"));
        }).is_err());
        assert!(!take(owner));
    }

    #[test]
    fn lumen_evidence_validates_split_and_light_field_with_and_without_cards() {
        use crate::{look, radiance_cache, rt_gi};
        use wgpu::naga;
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) { TEST_OBSERVE.set(false); }
        }
        let _reset = Reset;
        TEST_OBSERVE.set(true);
        for (light_field, cards, radio) in [
            (false, true, false), (true, true, true), (true, true, false), (true, false, false)
        ] {
            let features = look::ShaderFeatures {
                rt_gi: true, radiance_cache: true, light_field, ..look::ShaderFeatures::NONE
            };
            look::with_shader_features(features, || rt_gi::with_lumen_surface_cache(cards, || {
                rt_gi::with_lumen_radiosity(radio, || {
                    radiance_cache::with_lumen_radiance_cache(true, || {
                        let contact = rt_gi::with_process_args(&["--gi-contact","--probe-spatial-filter"], || {
                            rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || {
                                let source = rt_gi::lumen_source(false, false);
                                if cards && light_field {
                                    rt_gi::lumen::scene::assert_corner_layout(&source, radio);
                                }
                                source
                            }))
                        });
                        let filter = rt_gi::with_process_args(&["--gi-contact","--probe-spatial-filter"], || {
                            rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || {
                                rt_gi::lumen::probe_filter::source(&rt_gi::lumen_source(true, false))
                            }))
                        });
                        for (entry, source) in [
                            ("rt_probe_filter", filter),
                            ("rt_trace", contact),
                            ("lrc_revalidate", radiance_cache::shader_source()),
                            ("rt_trace", rt_gi::shader_source()),
                            ("rt_trace", rt_gi::lumen_source(true, false)),
                            ("rt_trace", rt_gi::lumen_source(false, false)),
                        ] {
                            let module = naga::front::wgsl::parse_str(&source)
                                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                            let info = naga::valid::Validator::new(
                                naga::valid::ValidationFlags::all(),
                                naga::valid::Capabilities::all(),
                            ).validate(&module).unwrap();
                            let index = module.entry_points.iter().position(|ep| ep.name == entry).unwrap();
                            let uses = info.get_entry_point(index);
                            let atlas = module.global_variables.iter().find(|(_, g)|
                                g.binding.is_some_and(|b| b.group == 0 && b.binding == 21));
                            assert_eq!(atlas.is_some(), cards, "{entry}");
                            if let Some((handle, _)) = atlas {
                                assert!(uses[handle].intersects(naga::valid::GlobalUse::ATOMIC | naga::valid::GlobalUse::WRITE),
                                    "{entry} does not write the observation buffer");
                            }
                        }
                    });
                });
            }));
        }
    }
}
