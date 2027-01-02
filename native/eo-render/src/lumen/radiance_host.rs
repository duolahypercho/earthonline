//! Earth host interface for the opt-in native world-space probe cache.
use super::RadianceCache;
use crate::rt_gi::lumen::hit_cache::{EditorHistory, EditorSources};
use crate::rt_scene::lumen_evidence::{self, Stage};
use std::{
    cell::Cell,
    sync::atomic::{AtomicU8, Ordering},
};

pub const LUMEN_RADIANCE_CACHE_SWITCHES: [&str; 2] =
    ["--lumen-radiance-cache", "--no-lumen-radiance-cache"];
static REQUEST: AtomicU8 = AtomicU8::new(0);
thread_local! {static OVERRIDE: Cell<Option<bool>>=const{Cell::new(None)};}
pub fn set_lumen_radiance_cache(on: bool) {
    REQUEST.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}
pub fn lumen_radiance_cache_enabled() -> bool {
    OVERRIDE
        .with(Cell::get)
        .unwrap_or_else(|| match REQUEST.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => crate::rt_gi::process_args()
                .iter()
                .rev()
                .find(|s| LUMEN_RADIANCE_CACHE_SWITCHES.contains(&s.as_str()))
                .is_some_and(|s| s == LUMEN_RADIANCE_CACHE_SWITCHES[0]),
        })
}
pub fn with_lumen_radiance_cache<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(OVERRIDE.with(|v| v.replace(Some(on))));
    body()
}
pub(crate) fn active() -> bool {
    let f = crate::look::shader_features();
    f.rt_gi && f.radiance_cache && !f.path_trace && lumen_radiance_cache_enabled()
}
impl RadianceCache {
    pub fn lumen_radiance_cache_active(&self) -> bool {
        self.relocate.is_some()
    }
    pub fn lumen_motion_refresh_configured(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.native.is_some() && state.motion.enabled
    }

    pub fn lumen_radiance_cache_frames(&self) -> u64 {
        self.state
            .lock()
            .unwrap()
            .native
            .as_ref()
            .map_or(0, |v| v.frames)
    }
    pub(crate) fn lumen_query_frames(&self) -> (u64, u64) {
        let state = self.state.lock().unwrap();
        state
            .native
            .as_ref()
            .map_or((0, 0), |v| (v.frames, v.source.revalidated))
    }
    pub fn lumen_radiance_cache_report(&self) -> serde_json::Value {
        let state = self.state.lock().unwrap();
        let Some(native) = &state.native else {
            return serde_json::json!({"active":false,"frames":0,"reason":"requires the native cache option, RT GI and the existing cache; disabled during path tracing"});
        };
        let schedule = native.schedule_report();
        let active = schedule["valid"] == true && state.stats.traced_frames > 0;
        let fallback = if !active {
            Some(native.source.reset_reason.unwrap_or("awaiting first cache trace"))
        } else if !crate::lab::toggle_bool("lrc_ease", true) {
            Some("temporal easing disabled")
        } else if native.source.stable_frames == 0 {
            Some("first trace after placement or reset")
        } else {
            None
        };
        serde_json::json!({"active":active,"frames":native.frames,"resets":native.resets,
            "pending_cells":native.pending,"last_updates":native.levels,
            "cascade_schedule":schedule,
            "refinement":{"eligible":fallback.is_none(),"fallback":fallback,
                "traced_frames":state.stats.traced_frames,
                "directions_dispatched":state.stats.probes_updated * u64::from(super::MAX_RAYS_PER_PROBE),
                "scope":"Only unchanged nonmoving depths can retain light. Both incident radiance and irradiance use those directions. Per-frame decisions require observed surface cache counters."},
            "motion_refresh":state.motion.enabled,"refresh_cells":state.motion.cells,
            "pending_cells_scope":"Unscheduled cells since placement or reset. GPU visibility and motion rejection are counted separately.",
            "history":native.source.report(),
            "holes":native.holes.json(),"oldest_before_update_frames":native.max_age,"tile_resolution":8,
            "irradiance_visibility":"TLAS segment per corner before moment weighting on ray passes. Composite and half-evaluation have no TLAS and defer to non-cache lighting.",
            "spacing_m":(0..3).map(super::placement::spacing).collect::<Vec<_>>(),
            "grids":super::CASCADE_DIMS,"first_cell":native.origins,
            "storage_bytes":self.target_bytes(),"directional_bytes":EXTRA_BYTES,
            "directional":"Unbiased surface coordinates, visibility rays from the biased trace origin. Earth retains hardware lighting for uncovered trilinear weight. Stale motion, moving owner, occlusion, projection and visibility failures veto the full replacement.",
            "far_environment_bounds_m":state.far_bounds,
            "horizon_directions":if state.far_bounds[1] > 0. {16} else {0},
            "scope":"Resident Earth grid, fixed 8x8 equal-area tiles. Horizon direction count describes the configured grid. Only observed far-field counters establish distant hits."})
    }
}
pub(super) const MOTION_BYTES: u64 = super::MAX_ACTIVE_PROBES as u64 * 2 * 16;
pub(super) const EXTRA_BYTES: u64 = MOTION_BYTES
    + super::IRR_ATLAS_W as u64 * super::IRR_ATLAS_H as u64 * super::CASCADES as u64 * 8
    + super::MAX_ACTIVE_PROBES as u64 * 64 * 16;

pub(super) fn sample(source: String) -> String {
    if !active() {
        return source;
    }
    let (head, _) = source
        .split_once("fn rc_eval_cascade(")
        .expect("irradiance field sampler");
    let mut result = head.replace(
        "let oct_uv = rc_oct_encode(dir);",
        "let oct_uv = lrc_uv(dir);",
    );
    result.push_str(crate::wgsl!("radiance_interpolation.wgsl"));
    result
}

/// Seconds in which a held probe covers 63 % of a change.
const EASE_S: f32 = 0.25;
/// The frame's length, seconds, as bits (the world clock's step).
pub(super) static FRAME_S: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The share of a change one frame of `dt` seconds takes; 1 with the lab toggle `lrc_ease` off.
pub(super) fn ease(dt: f32) -> f32 {
    if !crate::lab::toggle_bool("lrc_ease", true) {
        return 1.0;
    }
    let dt = if dt > 0.0 { dt } else { 1.0 / 60.0 };
    1.0 - (-dt / EASE_S).exp()
}

pub(super) fn updater(source: &str) -> String {
    if !active() {
        return source.to_owned();
    }
    let (start, _) = source
        .split_once("@compute @workgroup_size(32, 1, 1)\nfn rc_trace(")
        .expect("probe tracer");
    let (_, tail) = source
        .split_once("fn rc_commit_irr(")
        .expect("probe commit");
    // (a kept probe's atlas tiles stay as they are)
    const KEPT: &str = "if (rc_state_rw[rc_probe_flat_idx_u(rc_stage_u, cascade, tcoord)].published.w == -4.) { return; }\n    ";
    let tail = tail.replace("textureStore(rc_vis_out, px, i32(cascade), val);", &format!("{KEPT}textureStore(rc_vis_out, px, i32(cascade), val);"));
    let tail = tail.replace("textureStore(rc_irr_out, px, i32(cascade), val);", &format!("{KEPT}textureStore(rc_irr_out, px, i32(cascade), val);"));
    let tail=tail.replace("slot * RC_IRR_PIXELS + src.y","slot * 128u + src.y").replace(
        "textureStore(rc_irr_out, px, i32(cascade), val);",
        "textureStore(rc_irr_out, px, i32(cascade), val);\n    textureStore(rc_irr_out, px, i32(cascade+RC_CASCADES), rc_irr_scratch_in[slot*128u+64u+src.y*8u+src.x]);"
    );
    let mut update = crate::wgsl!("radiance_update.wgsl").to_string();
    update.push_str(crate::wgsl!("radiance_visibility.wgsl"));
    if observed_cards() {
        if lumen_evidence::enabled() {
            lumen_evidence::instrument(&mut update, Stage::Update);
        }
        update = update.replace(
            "// lrc:card",
            r#"
    let incoming=lc_surface(h,o+h.t*d,0.,reach);
    if (incoming.w>0.) {lrc_observe(34u); return incoming.rgb;}"#,
        );
    }
    // Earth’s underwater transmittance and local escape use the same ray
    // and medium as the original cache. The update never samples itself.
    let (_, medium) = source
        .split_once("// Shore-masked underwater probe check:")
        .expect("Earth water medium");
    let (medium, _) = medium
        .split_once("        rc_ray_scratch[out_idx]")
        .expect("Earth miss response");
    update = update.replace("// lrc:miss", &format!("// sf:UNDERWATER_GI_ATTEN+\n    // Shore-masked underwater probe check:{medium}        return sky_rad;\n    }}"));
    let (_, attenuation) = source
        .split_once("var rad = rc_sanitize_rgb(direct + bounce);")
        .expect("Earth hit lighting");
    let (attenuation, _) = attenuation
        .split_once("    rad = rc_limit_hit")
        .expect("Earth hit response");
    update = update.replace("// lrc:attenuate", attenuation);
    format!(
        "{start}\n{}\n@compute @workgroup_size(10, 10, 1)\nfn rc_commit_irr({tail}",
        update
    )
}
fn observed_cards() -> bool {
    crate::rt_gi::lumen::scene::requested(crate::look::shader_features())
}
// A fully open cached direction carries the hemisphere and the sky together.
// In the split rig the composite already integrates the sky from the open
// fraction. Keep that hardware miss and its visibility unchanged. The
// light-field rig integrates the entire sky on the ray, so it can use both.
const RESOLVE_TAP: &str = r#"
// sf:LIGHT_FIELD+
        if (h.hit || open >= 1.) {
// sf:LIGHT_FIELD-
        if (h.hit) {
// sf:end
            let directional = lrc_gather(world,o,d,h);
            if (directional.w>0.) {l=lrc_apply(l,directional);}
        }"#;

pub(crate) fn receiver(raw: &str) -> std::borrow::Cow<'_, str> {
    if !active() {
        return std::borrow::Cow::Borrowed(raw);
    }
    let observe = observed_cards() && lumen_evidence::enabled();
    if observe {
        assert_eq!(raw.matches("// lp:cache-resolve").count(), 1, "GI cache receiver");
    } else if !raw.contains("// lp:cache-resolve") {
        return std::borrow::Cow::Borrowed(raw);
    }
    let mut s = raw.replace("// lp:cache-resolve", RESOLVE_TAP);
    s.push('\n');
    append_resolver(&mut s);
    if observe {
        lumen_evidence::instrument(&mut s, Stage::Gather);
    }
    std::borrow::Cow::Owned(s)
}

fn append_resolver(s: &mut String) {
    let resolver = crate::wgsl!("radiance_resolve.wgsl");
    s.push_str(resolver);
}

/// A static replacement invalidates the entire field, including same-sized
/// BLAS uploads. Rigid motion and posed proxies revalidate prior segments
/// against this frame’s submitted TLAS before any gather can read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    Reuse,
    CheckMotion,
    Reset(&'static str),
}

#[derive(Clone, Copy)]
struct Key {
    epoch: u64,
    build: u64,
    skin: u64,
    power: Option<bool>,
    sky: Option<super::LightingSnapshot>,
}
#[derive(Default)]
pub(super) struct History {
    last: Option<Key>,
    editor: EditorHistory,
    pub revalidated: u64,
    pub reset_reason: Option<&'static str>,
    pub last_reset: u64,
    pub current_revalidation: bool,
    pub stable_frames: u64,
    /// (`--local-light-updates`) a changed static set is checked probe by probe, not dropped.
    pub local: bool,
    /// Such changes so far.
    pub local_changes: u64,
}
impl History {
    /// An external invalidation precedes the next valid source observation.
    pub(super) fn forget_source(&mut self) {
        self.last = None;
        self.editor = EditorHistory::default();
    }
    pub(super) fn reset(&mut self, reason: &'static str, frame: u64) {
        self.reset_reason = Some(reason);
        self.last_reset = frame;
        self.current_revalidation = false;
        self.stable_frames = 0;
    }
    pub(super) fn change(
        &mut self,
        scene: (u64, u64, u64),
        power: Option<bool>,
        sky: Option<super::LightingSnapshot>,
        editor: EditorSources,
    ) -> Action {
        let edited = self.editor.change(editor);
        let (epoch, build, skin) = scene;
        let now = Key {
            epoch,
            build,
            skin,
            power,
            sky,
        };
        let last = self.last.replace(now);
        self.current_revalidation = false;
        let Some(old) = last else {
            return Action::Reuse;
        };
        // (the guard traces every held probe's stored directions against the scene now submitted
        // and revokes those that hit anything else: `radiance_visibility.wgsl`)
        let statics = old.epoch != epoch;
        if statics && !self.local {
            return Action::Reset("static membership or replacement");
        }
        if old.power != power {
            return Action::Reset("lamp switch");
        }
        // Lighting can change at exactly the same depth. The geometry
        // guard cannot prove that held irradiance still belongs to the scene.
        if edited {
            return Action::Reset("editor lights changed");
        }
        match (old.sky, sky) {
            (Some(mut a), Some(mut b)) => {
                // Use the normal engine deadbands. Pure camera motion is
                // already handled by the world ring. Gradual sun movement
                // ages out with scheduled updates instead of a hard reset.
                a.camera_pos = glam::Vec3::ZERO;
                b.camera_pos = glam::Vec3::ZERO;
                let mut detector = super::AdaptiveConvergence::new();
                detector.step(a, 0., true);
                if detector.step(b, 0., true).instant_delta > 0. {
                    return Action::Reset("sky change or underground transition");
                }
            }
            (None, None) => (),
            _ => return Action::Reset("lighting source changed"),
        }
        self.stable_frames += 1;
        self.local_changes += u64::from(statics);
        if statics || old.build != build || old.skin != skin {
            self.revalidated += 1;
            self.current_revalidation = true;
            Action::CheckMotion
        } else {
            Action::Reuse
        }
    }
    pub(super) fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "static_epoch":self.last.map(|k|k.epoch),
            "tlas_build":self.last.map(|k|k.build),
            "posed_geometry":self.last.is_some_and(|k|k.skin!=0),
            "reset_reason":self.reset_reason,
            "last_reset_frame":self.last_reset,
            "frames_without_reset":self.stable_frames,
            "revalidation_frames":self.revalidated,
            "revalidated":self.current_revalidation,
            "static_changes_checked_not_dropped":self.local_changes,
            "scope":"Submitted TLAS primaries. Moving light and shadow response between updates follows probe age. Pose proxies retain their source fidelity."
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use crate::rt_gi::{self, with_lumen_radiosity, with_lumen_surface_cache};
    use wgpu::naga;

    /// The frame's order on one probe set: the motion guard revokes the probes a moving thing
    /// touched, `radiance_holes.rs` traces at most its room of them again, then the irradiance is
    /// read. With revoked probes left out the field's coverage falls for that frame; read, not.
    #[test]
    fn a_revoked_probe_is_still_read_by_the_irradiance_field() {
        const ROOM: usize = 256;
        let coverage = |revoked: usize, read_revoked: bool| {
            let mut state = vec![3.0f32; 1000];
            state[..revoked].iter_mut().for_each(|w| *w = -1.0); // the guard
            state.iter_mut().filter(|w| **w == -1.0).take(ROOM).for_each(|w| *w = 1.0); // traced again
            state.iter().filter(|&&w| w >= 0.5 || (read_revoked && w == -1.0)).count() as f32 / 1000.0
        };
        assert_eq!((coverage(200, false), coverage(700, false), coverage(700, true)), (1.0, 0.556, 1.0));
        let sampler = crate::wgsl!("radiance_interpolation.wgsl");
        assert!(sampler.contains("if(state.w<.5 && state.w!=-1. && state.w!=-4.){continue;}"));
        let guard = crate::wgsl!("radiance_visibility.wgsl");
        assert!(guard.contains("var revoked=probe;") && !guard.contains("var revoked=RcProbe();"));
        // the reflection rays' directional reuse still refuses it
        assert!(crate::wgsl!("radiance_resolve.wgsl").contains("if(state.w == -1.){"));
    }

    /// A held probe's way to a new value, mirrored from `lrc_ease`: the same after a quarter
    /// second at 30 and at 120 frames a second, revoked every frame or traced in turn.
    #[test]
    fn a_probe_eases_in_by_the_second_at_any_frame_rate() {
        let after = |fps: f32, every: u32, seconds: f32| {
            let one = ease(1.0 / fps);
            let a = 1.0 - (1.0 - one).powf(every as f32);
            (0..(seconds * fps / every as f32).round() as u32).fold(0.0, |v, _| v + (1.0 - v) * a)
        };
        for every in [1, 15] {
            let (slow, fast) = (after(30.0, every, 0.5), after(120.0, every, 0.5));
            assert!((slow - fast).abs() < 0.01 && (slow - 0.865).abs() < 0.01, "{every}: {slow} {fast}");
        }
        assert!(after(30.0, 1, 1.0 / 30.0) < 0.13, "no step in one frame");
        assert_eq!(super::super::TOTAL_PROBES, 16128, "lrc_ease's count");
        assert!(crate::wgsl!("radiance_update.wgsl").contains("ceil(16128./"));
    }

    /// The state the probe is left in (`rc_blend_vis`): under a mover it keeps what it had.
    #[test]
    fn a_probe_under_a_car_keeps_its_last_clear_value() {
        let next = |w: f32, valid: bool, moved: u32| {
            let held = w >= 0.5 || w == -1.0 || w == -4.0;
            if held && (moved >= 24 || (!valid && moved > 0)) { -4.0 } else if valid { w.max(0.0) + 1.0 } else { -2.0 }
        };
        // covered while traced, then clear; a fresh cell has nothing to keep; a wall keeps none
        assert_eq!((next(3.0, false, 40), next(-4.0, true, 30), next(-4.0, true, 2)), (-4.0, -4.0, 1.0));
        assert_eq!((next(0.0, false, 40), next(3.0, false, 0)), (-2.0, -2.0));
        let update = crate::wgsl!("radiance_update.wgsl");
        assert!(update.contains("if(lrc_held(probe.published.w)&&(moved>=24u||(!valid&&moved>0u))){"));
        assert!(update.contains("if(h.hit&&!h.lrc_dynamic)"), "a mover does not move a probe");
    }

    /// The level: eight corners of one light, two of them (by the road, where movers are) darker.
    /// Left out as revoked, the rest renormalize brighter; all read, it is the field's own mean.
    #[test]
    fn leaving_revoked_probes_out_raised_the_level() {
        let corners = [0.6f32, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let (all, without) = (mean(&corners), mean(&corners[2..]));
        assert!(without > 1.1 * all, "{without} {all}");
    }

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }
    #[test]
    fn lumen_radiance_cache_local_updates_check_a_static_change_and_still_reset_the_rest() {
        use super::Action::*;
        let mut history = History { local: true, ..History::default() };
        assert_eq!(history.change((1, 1, 0), Some(true), None, None), Reuse);
        assert_eq!(history.change((2, 2, 0), Some(true), None, None), CheckMotion);
        assert_eq!(history.local_changes, 1);
        assert_eq!(history.change((2, 2, 0), Some(true), None, None), Reuse);
        assert_eq!(history.change((3, 3, 0), Some(false), None, None), Reset("lamp switch"));
        history.local = false;
        assert_eq!(history.change((4, 4, 0), Some(false), None, None), Reset("static membership or replacement"));
    }
    #[test]
    fn lumen_radiance_cache_ordinary_motion_does_not_starve_the_field() {
        use super::Action::*;
        use crate::radiance_cache::{
            CASCADES, LightingSnapshot, MAX_ACTIVE_PROBES, TOTAL_PROBES, placement,
        };
        use glam::Vec3;
        let mut cache = placement::Clipmaps::default();
        let (mut resets, mut work) = (vec![], vec![]);
        let mut last = None;
        for frame in 0..48u64 {
            let t = frame as f32 * 0.001;
            let sky = LightingSnapshot::new(
                Vec3::new(t, 1., 0.),
                [1. + t; 3],
                [1. - t; 3],
                Vec3::new(0., 2., 0.),
                false,
            );
            let action = cache
                .source
                .change((1, 1 + frame, 0), Some(true), Some(sky), None);
            assert_eq!(action, if frame == 0 { Reuse } else { CheckMotion });
            cache.step(sky.camera_pos, MAX_ACTIVE_PROBES, &mut resets, &mut work);
            if frame > 0 {
                assert!(resets.is_empty())
            } else {
                assert_eq!(resets.len(), TOTAL_PROBES);
            }
            if frame >= 16 {
                assert_eq!(cache.pending, 0);
            }
            last = Some(sky);
        }
        assert_eq!(cache.source.revalidated, 47);
        assert!(cache.levels.into_iter().take(CASCADES).sum::<u32>() > 0);
        assert_eq!(
            cache.source.change((2, 49, 0), Some(true), last, None),
            Reset("static membership or replacement")
        );
        assert_eq!(
            cache.source.change((2, 49, 0), Some(false), last, None),
            Reset("lamp switch")
        );
        let mut day = last.unwrap();
        day.sky_luma *= 3.;
        assert_eq!(
            cache.source.change((2, 49, 0), Some(false), Some(day), None),
            Reset("sky change or underground transition")
        );
        assert_eq!(
            cache.source.change((2, 49, 1), Some(false), Some(day), None),
            CheckMotion
        );
    }

    fn sources() -> [String; 8] {
        [
            crate::radiance_cache::shader_source(),
            rt_gi::shader_source(),
            rt_gi::lumen_source(true, false),
            rt_gi::lumen_source(false, true),
            crate::rt_reflect::shader_source(),
            crate::rt_composite::shader_source(),
            crate::rt_composite::rc_eval_half_shader_source(),
            crate::light_field::shader_source(),
        ]
    }
    #[test]
    fn lumen_radiance_cache_independent_of_unsupported_callers() {
        for flags in [
            ShaderFeatures {
                rt_gi: true,
                ..ShaderFeatures::NONE
            },
            ShaderFeatures {
                radiance_cache: true,
                ..ShaderFeatures::NONE
            },
            ShaderFeatures {
                rt_gi: true,
                radiance_cache: true,
                path_trace: true,
                ..ShaderFeatures::NONE
            },
        ] {
            with_shader_features(flags, || {
                let a = with_lumen_radiance_cache(false, sources);
                with_lumen_radiance_cache(true, || {
                    assert!(!active());
                    for (on, off) in sources().iter().zip(a) {
                        assert!(*on == off);
                    }
                });
            });
        }
    }
    #[test]
    fn lumen_radiance_cache_routes_validate_from_standalone_to_full() {
        for full in [false, true] {
            with_shader_features(
                ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    rt_refine: full,
                    surface_lighting: full,
                    dynamic_lighting: full,
                    ..ShaderFeatures::NONE
                },
                || {
                    for cards in [false, true] {
                        with_lumen_surface_cache(cards, || {
                            with_lumen_radiosity(cards && full, || {
                                let baseline = with_lumen_radiance_cache(false, sources);
                                with_lumen_radiance_cache(true, || {
                                    assert!(active());
                                    let rows = sources();
                                    for (i, name) in [
                                        "update",
                                        "receiver",
                                        "probe",
                                        "resolve",
                                        "reflection",
                                        "composite",
                                        "half",
                                        "field",
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    {
                                        validate(name, &rows[i]);
                                    }
                                });
                                for (a, b) in baseline
                                    .iter()
                                    .zip(with_lumen_radiance_cache(false, sources))
                                {
                                    assert!(*a == b);
                                }
                            })
                        })
                    }
                },
            );
        }
    }
}

#[cfg(test)]
#[path = "radiance_gather_tests.rs"]
mod gather_tests;

#[cfg(test)]
#[test]
fn native_directional_sky_contributes_once() {
    use crate::look::{ShaderFeatures, sf_select, with_shader_features};

    // A constant dome separates hemisphere (1/4) and sky (1/2). A cached
    // ray sees both. Also exercise a different cached sky in the full-field
    // rig, a partly enclosed miss, a surface hit and incomplete coverage.
    let mut resolver = String::new();
    append_resolver(&mut resolver);
    let apply = &resolver[resolver.find("fn lrc_apply(").unwrap()..];
    let apply = &apply[..apply.find("\n}").unwrap() + 2];
    for field in [false, true] {
        let features = ShaderFeatures { light_field: field, rt_gi: true, radiance_cache: true, ..ShaderFeatures::NONE };
        let tap = with_shader_features(features, || sf_select(RESOLVE_TAP));
        let probe = format!(r#"
{apply}
struct Hit {{ hit: bool }}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn lrc_gather(world: vec3f, o: vec3f, d: vec3f, h: Hit) -> vec4f {{
    let source = select(select(.75, .875, world.x == 3.), .5, h.hit);
    return vec4f(vec3f(source * d.y), d.y);
}}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let world = vec3f(id);
    let o = vec3f(0.);
    let d = vec3f(0., f32(id.y)*.5, 0.);
    let h = Hit(id.x == 1u);
    let open = select(select(1., .5, id.x == 2u), 0., h.hit);
    var l = vec3f(select(.25, .75, {field}) * open + select(0., .125, h.hit));
    {tap}
    let sky = select(.5 * open, 0., {field});
    let i = (id.y * 4u + id.x) * 2u;
    results[i] = vec4f(l + vec3f(sky), open);
    results[i + 1u] = vec4f(0.);
}}
"#);
        let Some(rows) = crate::metal_energy_tests::read_grid(probe, 4, 3) else { return };
        for (i, row) in rows.iter().enumerate() {
            let weight = (i / 4) as f32 * 0.5;
            let (energy, open) = match i % 4 {
                1 => (0.125 + 0.375 * weight, 0.0),
                2 => (0.375, 0.5),
                3 if field => (0.75 + 0.125 * weight, 1.0),
                _ => (0.75, 1.0),
            };
            assert_eq!(row[..4], [energy, energy, energy, open], "field={field}, case={i}");
        }
    }
}


#[cfg(test)]
#[path = "radiance_motion_gpu.rs"]
mod motion_gpu;
