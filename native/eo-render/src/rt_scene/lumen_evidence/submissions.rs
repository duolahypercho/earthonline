//! Capture-only deltas of the existing pass submission counters.
use crate::{Renderer, radiance_cache, rt_gi, rt_reflect};
use serde_json::{Value, json};

fn identity<T>(resource: Option<&T>) -> Option<*const ()> {
    resource.map(|r| std::ptr::from_ref(r).cast())
}

/// The regional cut and its trace owner are independent of the shared pass
/// objects. A regional submission must never witness a later city draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct View {
    region: Option<*const ()>,
    scene: Option<*const ()>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pass {
    resource: Option<*const ()>,
    requested: bool,
    attached: bool,
    frames: Option<u64>,
}

impl Pass {
    fn capture<T>(resource: Option<&T>, requested: bool, attached: bool, frames: Option<u64>) -> Self {
        Self { resource: identity(resource), requested, attached, frames }
    }

    fn sample(self, after: Self, same_view: bool, supported: bool, live: bool) -> Value {
        let same_pass = self.resource == after.resource
            && self.requested == after.requested
            && self.attached == after.attached;
        let delta = if same_view && same_pass {
            self.frames.zip(after.frames).and_then(|(a, b)| b.checked_sub(a))
        } else {
            None
        };
        let status = match delta {
            _ if !same_view => "view_changed",
            _ if !same_pass => "resource_changed",
            None if self.frames.is_some() && after.frames.is_some() => "counter_reset",
            Some(n) if n > 0 && (!after.requested || !after.attached || !supported || !live) =>
                "inconsistent_submission",
            Some(n) if n > 1 => "multiple_submissions",
            _ if !after.requested => "disabled",
            _ if after.resource.is_none() => "missing_resource",
            _ if !after.attached => "unavailable",
            _ if !supported => "view_ineligible",
            _ if !live => "scene_not_live",
            Some(1) => "submitted",
            Some(0) => "not_submitted",
            _ => "missing_counter",
        };
        json!({
            "status": status,
            "requested": after.requested,
            "pipeline_attached": after.attached,
            "before": self.frames,
            "after": after.frames,
            "delta": delta
        })
    }
}

const NAMES: [&str; 11] = [
    "screen_probes", "probe_visibility", "screen_trace_gi", "screen_trace_reflections",
    "surface_cache", "radiosity", "radiance_cache", "reflections",
    "rt_reflection_trace", "rt_glass_trace", "rt_sun_shadow_trace",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Snapshot {
    view: View,
    supported: bool,
    live: bool,
    passes: [Pass; NAMES.len()],
}

impl Snapshot {
    pub(super) fn capture(r: &Renderer) -> Self {
        let scene = r.view_rt_scene();
        let cards = scene.and_then(|s| s.surface_cache.as_ref());
        let capture = cards.map(|c| c.frames());
        let radiosity = cards.is_some_and(|c| c.radiosity_active());
        let gi = r.rt_gi();
        let gi_stats = gi.map(|g| g.stats());
        let reflect = r.rt_reflect();
        let reflect_stats = reflect.map(|p| p.stats());
        let cache = r.radiance_cache();
        let sun = r.rt_shadow();
        let screen = rt_gi::lumen_screen_trace_enabled();
        let passes = [
            Pass::capture(gi, rt_gi::lumen_screen_probes_enabled(),
                gi.is_some_and(|g| g.lumen_screen_probes_active()),
                gi_stats.map(|g| g.screen_probe_frames)),
            Pass::capture(gi, rt_gi::lumen_probe_visibility_enabled(),
                gi.is_some_and(|g| g.lumen_probe_visibility_active()),
                gi_stats.map(|g| g.probe_visibility_frames)),
            Pass::capture(gi, screen,
                gi.is_some_and(|g| g.lumen_screen_trace_active()),
                gi_stats.map(|g| g.screen_trace_frames)),
            Pass::capture(reflect, screen,
                reflect.is_some_and(|p| p.lumen_screen_trace_active()),
                reflect_stats.map(|p| p.lumen_screen_trace_frames)),
            Pass::capture(cards, rt_gi::lumen_surface_cache_enabled(), cards.is_some(), capture),
            // SurfaceCache::encode submits radiosity with every capture when
            // its pipeline exists, so the same frame counter witnesses both.
            Pass::capture(cards, rt_gi::lumen_radiosity_enabled(), radiosity,
                capture.filter(|_| radiosity)),
            Pass::capture(cache, radiance_cache::lumen_radiance_cache_enabled(),
                cache.is_some_and(|c| c.lumen_radiance_cache_active()),
                cache.map(|c| c.lumen_radiance_cache_frames())),
            Pass::capture(reflect, rt_reflect::lumen_reflections_enabled(),
                reflect.is_some_and(|p| p.lumen_reflections_active()),
                reflect_stats.map(|p| p.lumen_reflection_frames)),
            Pass::capture(reflect, r.look.options.lighting.rt_reflect || r.look.options.glass_rt,
                reflect.is_some(), reflect_stats.map(|p| p.traced_frames)),
            Pass::capture(reflect, r.look.options.glass_rt,
                reflect.is_some_and(|p| p.glass_rt()),
                reflect_stats.map(|p| p.glass_frames)),
            Pass::capture(sun, r.look.options.rt_shadows,
                sun.is_some(), sun.map(|s| s.stats().traced_frames)),
        ];
        Self {
            view: View { region: identity(r.planet_scene()), scene: identity(scene) },
            supported: r.trace_camera_supported(),
            live: scene.is_some_and(|s| s.live()),
            passes,
        }
    }

    pub(super) fn same_view(self, after: Self) -> bool {
        self.view == after.view
    }

    pub(super) fn report(self, after: Self, frame: usize) -> Value {
        let same_view = self.same_view(after);
        let passes: serde_json::Map<String, Value> = NAMES.iter().zip(self.passes.into_iter().zip(after.passes))
            .map(|(&name, (before, end))| {
                (name.into(), before.sample(end, same_view, after.supported, after.live))
            }).collect();
        json!({
            "shot_frame": frame,
            "same_view": same_view,
            "regional": after.view.region.is_some(),
            "trace_scene_attached": after.view.scene.is_some(),
            "trace_camera_supported": after.supported,
            "trace_scene_live": after.live,
            "passes": passes,
            "scope": "CPU submission counters bracketing one saved draw. Screen trace GI and reflection lanes are independent. Radiosity shares the surface capture clock. RT trace counters are separate from Lumen resolve. No visible pixel attribution."
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(resource: &u64, frames: u64) -> Pass {
        Pass::capture(Some(resource), true, true, Some(frames))
    }

    fn frame(view: View, pass: Pass) -> Snapshot {
        Snapshot { view, supported: true, live: true, passes: [pass; NAMES.len()] }
    }

    #[test]
    fn lumen_draw_submissions_require_this_draw_after_regional_travel() {
        let (region, city_trace, regional_trace, shared) = (1, 2, 3, 4);
        let sf = View { region: None, scene: identity(Some(&city_trace)) };
        let cut = View { region: identity(Some(&region)), scene: identity(Some(&regional_trace)) };
        let a = frame(cut, pass(&shared, 100));
        let b = frame(cut, pass(&shared, 101));
        let c = frame(sf, pass(&shared, 101));
        let d = frame(sf, pass(&shared, 102));
        for name in NAMES {
            assert_eq!(a.report(b, 1)["passes"][name]["delta"], 1);
            assert_eq!(a.report(b, 1)["passes"][name]["status"], "submitted");
            assert_eq!(b.report(c, 2)["passes"][name]["status"], "view_changed");
            assert!(b.report(c, 2)["passes"][name]["delta"].is_null());
            assert_eq!(c.report(c, 3)["passes"][name]["status"], "not_submitted");
            assert_eq!(c.report(d, 4)["passes"][name]["status"], "submitted");
        }
    }

    #[test]
    fn lumen_draw_submissions_report_resource_loss_reset_and_rollback() {
        let (owner, other) = (1, 2);
        let start = pass(&owner, 20);
        let report = |end| start.sample(end, true, true, true);
        assert_eq!(report(pass(&owner, 19))["status"], "counter_reset");
        assert!(report(pass(&owner, 19))["delta"].is_null());
        assert_eq!(report(pass(&owner, 22))["status"], "multiple_submissions");
        assert_eq!(report(pass(&other, 21))["status"], "resource_changed");
        let absent = Pass::capture::<u64>(None, true, false, None);
        assert_eq!(report(absent)["status"], "resource_changed");
        assert_eq!(absent.sample(absent, true, true, true)["status"], "missing_resource");
        let disabled = Pass { requested: false, ..start };
        assert_eq!(disabled.sample(disabled, true, true, true)["status"], "disabled");
        let stale = Pass { frames: Some(21), ..disabled };
        assert_eq!(disabled.sample(stale, true, true, true)["status"], "inconsistent_submission");
        let unavailable = Pass { attached: false, ..start };
        assert_eq!(unavailable.sample(unavailable, true, true, true)["status"], "unavailable");
        assert_eq!(start.sample(start, true, false, true)["status"], "view_ineligible");
        assert_eq!(start.sample(start, true, true, false)["status"], "scene_not_live");
    }

    #[test]
    fn lumen_draw_submissions_keep_independent_specular_and_diffuse_lanes() {
        let (scene, shared) = (1, 2);
        let view = View { region: None, scene: identity(Some(&scene)) };
        let start = frame(view, pass(&shared, 9));
        let mut end = start;
        end.passes[2] = pass(&shared, 10);
        end.passes[8] = pass(&shared, 10);
        let report = start.report(end, 7);
        assert_eq!(report["shot_frame"], 7);
        assert_eq!(report["passes"]["screen_trace_gi"]["status"], "submitted");
        assert_eq!(report["passes"]["screen_trace_reflections"]["status"], "not_submitted");
        assert_eq!(report["passes"]["rt_reflection_trace"]["status"], "submitted");
        assert_eq!(report["passes"]["reflections"]["status"], "not_submitted");
        assert_eq!(report["passes"]["rt_sun_shadow_trace"]["status"], "not_submitted");
    }
}
