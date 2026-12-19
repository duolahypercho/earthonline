//! Earth host interface for the opt-in native world-space probe cache.
use super::RadianceCache;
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
        serde_json::json!({"active":true,"frames":native.frames,"resets":native.resets,
            "pending_cells":native.pending,"last_updates":native.levels,
            "pending_cells_scope":"Unscheduled cells since placement or reset. GPU visibility and motion rejection are counted separately.",
            "history":native.source.report(),"oldest_before_update_frames":native.max_age,"tile_resolution":8,
            "irradiance_visibility":"TLAS segment per corner before moment weighting on ray passes. Composite and half-evaluation have no TLAS and defer to non-cache lighting.",
            "spacing_m":(0..3).map(super::placement::spacing).collect::<Vec<_>>(),
            "grids":super::CASCADE_DIMS,"first_cell":native.origins,
            "storage_bytes":self.target_bytes(),"directional_bytes":EXTRA_BYTES,
            "directional":"Unbiased surface coordinates, visibility rays from the biased trace origin. Earth retains hardware lighting for uncovered trilinear weight. Stale motion, moving owner, occlusion, projection and visibility failures veto the full replacement.",
            "scope":"Resident Earth grid; fixed 8x8 uniform trace tiles. No adaptive child probes or far-field representation."})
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
    let tail=tail.replace("slot * RC_IRR_PIXELS + src.y","slot * 128u + src.y").replace(
        "textureStore(rc_irr_out, px, i32(cascade), val);",
        "textureStore(rc_irr_out, px, i32(cascade), val);\n    textureStore(rc_irr_out, px, i32(cascade+RC_CASCADES), rc_irr_scratch_in[slot*128u+64u+src.y*8u+src.x]);"
    );
    let mut update = crate::wgsl!("radiance_update.wgsl").to_string();
    update.push_str(crate::wgsl!("radiance_visibility.wgsl"));
    if observed_cards() {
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
pub(crate) fn receiver(raw: &str) -> std::borrow::Cow<'_, str> {
    if !active() || !raw.contains("// lp:cache-resolve") {
        return std::borrow::Cow::Borrowed(raw);
    }
    let mut s = raw.replace(
        "// lp:cache-resolve",
        r#"
        if (h.hit || open >= 1.) {
            let directional = lrc_gather(world,o,d,h);
            if (directional.w>0.) {l=lrc_apply(l,directional);}
        }"#,
    );
    s.push('\n');
    let resolver = crate::wgsl!("radiance_resolve.wgsl");
    s.push_str(resolver);
    std::borrow::Cow::Owned(s)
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
    pub revalidated: u64,
    pub reset_reason: Option<&'static str>,
    pub last_reset: u64,
    pub current_revalidation: bool,
    pub stable_frames: u64,
}
impl History {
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
    ) -> Action {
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
        if old.epoch != epoch {
            return Action::Reset("static membership or replacement");
        }
        if old.power != power {
            return Action::Reset("lamp switch");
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
        if old.build != build || old.skin != skin {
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
                .change((1, 1 + frame, 0), Some(true), Some(sky));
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
            cache.source.change((2, 49, 0), Some(true), last),
            Reset("static membership or replacement")
        );
        assert_eq!(
            cache.source.change((2, 49, 0), Some(false), last),
            Reset("lamp switch")
        );
        let mut day = last.unwrap();
        day.sky_luma *= 3.;
        assert_eq!(
            cache.source.change((2, 49, 0), Some(false), Some(day)),
            Reset("sky change or underground transition")
        );
        assert_eq!(
            cache.source.change((2, 49, 1), Some(false), Some(day)),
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
