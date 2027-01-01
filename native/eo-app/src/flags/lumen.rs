//! Lumen is a launch-time group. Resolve the group and each member in the
//! same pass, so a saved capture never inherits another launch's overrides.
use eo_render::{Renderer, rt_gi, rt_reflect};
use serde_json::{Value, json};

pub(crate) const GROUP: [&str; 2] = ["--lumen", "--no-lumen"];
pub(crate) const PAIRS: [[&str; 2]; 6] = [
    rt_gi::LUMEN_SCREEN_PROBE_SWITCHES,
    rt_gi::LUMEN_PROBE_VISIBILITY_SWITCHES,
    rt_gi::LUMEN_SCREEN_TRACE_SWITCHES,
    rt_gi::LUMEN_SURFACE_CACHE_SWITCHES,
    rt_gi::LUMEN_RADIOSITY_SWITCHES,
    rt_reflect::LUMEN_REFLECTION_SWITCHES,
];

/// The receiver cache remains a separate experiment. --no-lumen disables
/// every member, while --lumen leaves explicit cache choices alone.
pub(crate) const CACHE: [&str; 2] = eo_render::radiance_cache::LUMEN_RADIANCE_CACHE_SWITCHES;

const TRACE: [&str; 2] = ["--trace-authored", "--no-trace-authored"];

pub(super) fn pairs() -> impl Iterator<Item = [&'static str; 2]> {
    [
        GROUP,
        TRACE,
        CACHE,
        eo_render::rt_scene::query_device::SWITCHES,
        eo_render::rt_scene::query_device::SOFTWARE,
        eo_render::light_field::RECEIVER_SWITCHES,
        eo_render::light_field::POSED_SWITCHES,
        eo_render::light_field::COVERAGE_SWITCHES,
        eo_render::light_field::PHASE_SWITCHES,
        eo_render::people_hero::HERO_LIGHT_FIELD_RECEIVER_SWITCHES,
        eo_render::radiance_cache::MOTION_REFRESH_SWITCHES,
        rt_gi::LUMEN_RESTIR_GATHER_SWITCHES,
        rt_gi::LUMEN_LITE_SWITCHES,
        rt_gi::ISOLATED_SWITCHES,
        rt_gi::PROBE_CULL_SWITCHES,
        rt_gi::FALLBACK_LIST_SWITCHES,
        rt_gi::ADAPTIVE_PROBES_SWITCHES,
        rt_gi::HIT_CACHE_SWITCHES,
        rt_gi::HIT_REGIONS_SWITCHES,
        rt_gi::MOTION_GUARD_SWITCHES,
        rt_gi::LIST_ONCE_SWITCHES,
        rt_gi::PROBE_SHARE_SWITCHES,
        rt_gi::PROBE_DIRECTION_JITTER_SWITCHES,
        rt_gi::PROBE_DIRECTION_R2_SWITCHES,
        rt_gi::PROBE_SPATIAL_FILTER_SWITCHES,
        eo_render::even_classes::SWITCHES,
        eo_render::class_turns::SWITCHES,
        rt_gi::PROBE_AIM_RAYS_SWITCHES,
        eo_render::agents::CAR_MAPS_IN_VIEW_SWITCHES,
        eo_render::agents::CAR_MAPS_SEALED_SWITCHES,
        eo_render::rt_near::SWITCHES,
        eo_render::rt_waves::SWITCHES,
        eo_render::rt_near::CACHE_SWITCHES,
        rt_reflect::HEMISPHERE_SWITCHES,
        rt_reflect::WAVES_SWITCHES,
        rt_reflect::mirror::SWITCHES,
        eo_render::wheel_blur::SWITCHES,
        eo_render::wheel_blur::DISC_SWITCHES,
        eo_render::agents_dents_rays::SWITCHES,
        rt_reflect::HIT_CACHE_SWITCHES,
        ["--rt-map-hold", "--no-rt-map-hold"],
        eo_render::restir_di::FINAL_VISIBILITY_SWITCHES,
        eo_render::restir_di::ORDERED_PROPOSAL_SWITCHES,
        eo_render::restir_di::SPLIT_DIRECT_SWITCHES,
        eo_render::restir_di::penumbra::PICK_SWITCHES,
        eo_render::restir_di::penumbra::HISTORY_SWITCHES,
        eo_render::restir_di::penumbra::TUBE_SWITCHES,
        eo_render::restir_di::penumbra::TOP_SWITCHES,
        eo_render::light_shadow::LAMP_PROP_CAPACITY_SWITCHES,
        eo_render::agents::PEOPLE_RECEIVER_SWITCHES,
    ].into_iter().chain(PAIRS)
}

pub(crate) fn recognizes(value: &str) -> bool {
    pairs().any(|pair| pair.contains(&value))
}

/// Parsed without mutating process state. Install once before device selection.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Launch {
    pub(crate) lumen: Request,
    pub(crate) scene: SceneRequest,
}

impl Launch {
    pub(crate) fn resolve(raw: &[String], look: &mut eo_render::look::LookOptions) -> Self {
        let lumen = Request::parse(raw);
        let scene = SceneRequest::resolve(raw, lumen, look);
        Self { lumen, scene }
    }

    /// Stored play settings can change which passes survived the profile.
    pub(crate) fn refresh(&mut self, raw: &[String], look: &mut eo_render::look::LookOptions) {
        if self.scene.inherited {
            look.trace_authored = false;
        }
        self.scene = SceneRequest::resolve(raw, self.lumen, look);
    }

    /// The auxiliary front ends do not perform the main or play device setup.
    pub(crate) fn apply_auxiliary(self, raw: &[String], look: &eo_render::look::LookOptions) {
        self.lumen.apply();
        let rt = &look.lighting;
        if (look.trace_authored || self.lumen.members().any(|(_, on)| on))
            && (rt.rt_gi || rt.rt_reflect)
        {
            eo_render::rt_scene::set_wanted(true);
            if look.trace_authored {
                eo_render::rt_scene::set_rt_underground(
                    eo_render::rt_scene::rt_underground_last_given(raw).unwrap_or(true),
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Request {
    group: [bool; PAIRS.len()],
    radiance_cache: bool,
}

impl Request {
    pub(crate) fn parse(args: &[String]) -> Self {
        let mut values = Self::default();
        for flag in args {
            let flag = flag.as_str();
            if GROUP.contains(&flag) {
                values.group.fill(flag == GROUP[0]);
                if flag == GROUP[1] {
                    values.radiance_cache = false;
                }
            } else if CACHE.contains(&flag) {
                values.radiance_cache = flag == CACHE[0];
            } else if let Some(i) = PAIRS.iter().position(|p| p.contains(&flag)) {
                values.group[i] = flag == PAIRS[i][0];
            }
        }
        values
    }

    pub(crate) fn members(self) -> impl Iterator<Item = (&'static str, bool)> {
        PAIRS
            .into_iter()
            .zip(self.group)
            .map(|([on, _], value)| (&on[2..], value))
            .chain(std::iter::once((&CACHE[0][2..], self.radiance_cache)))
    }

    pub(crate) fn apply(self) {
        let [probes, visibility, screen, cards, radiosity, reflections] = self.group;
        rt_gi::set_lumen_screen_probes(probes);
        rt_gi::set_lumen_probe_visibility(visibility);
        rt_gi::set_lumen_screen_trace(screen);
        rt_gi::set_lumen_surface_cache(cards);
        rt_gi::set_lumen_radiosity(radiosity);
        rt_reflect::set_lumen_reflections(reflections);
        eo_render::radiance_cache::set_lumen_radiance_cache(self.radiance_cache);
    }

    // A supervised restart verifies each requested switch. A subsequent
    // member override changes the group's coverage, not its launch argument.
    pub(crate) fn record_launch(self, on: &str, explicit: Option<bool>, entry: &mut Value) {
        if on == eo_render::rt_scene::query_device::SOFTWARE[0] {
            entry["unit"] = json!("boolean");
            entry["range"] = json!([false, true]);
            entry["default"] = json!(false);
            entry["restart_required"] = json!(true);
            entry["effect"] = json!("Open the device without hardware ray queries. Software lighting still needs its own scene inputs.");
        }
        if on == eo_render::rt_scene::query_device::SWITCHES[0] {
            entry["unit"] = json!("boolean");
            entry["range"] = json!([false, true]);
            entry["default"] = json!(false);
            entry["restart_required"] = json!(true);
            entry["requires"] = json!(["experimental Vulkan or DX12 hardware query support", "requested traced pass"]);
        }
        if on == rt_gi::LUMEN_LITE_SWITCHES[0] || on == rt_gi::LUMEN_RESTIR_GATHER_SWITCHES[0] {
            entry["unit"] = json!("boolean");
            entry["range"] = json!([false,true]);
            entry["default"] = json!(false);
            entry["restart_required"] = json!(true);
            entry["requires"] = if on == rt_gi::LUMEN_LITE_SWITCHES[0] {
                json!(["--light-field","--rt-gi","--radiance-cache","--lumen-radiance-cache","ray queries"])
            } else {
                json!(["--lumen-screen-probes","--lumen-probe-visibility","--rt-gi","ray queries","receiver history binding"])
            };
            entry["exclusive"] = json!("Last enabled Lumen Lite or ReSTIR gather wins");
        }
        if let Some(resolved) = self.requested(on) {
            entry["explicit"] = json!(explicit);
            if on == GROUP[0] {
                entry["requested"] = json!(explicit);
                entry["all_members"] = json!(resolved);
            } else {
                entry["requested"] = json!(resolved);
            }
        }
    }

    pub(crate) fn group_enabled(self) -> bool {
        self.group.into_iter().all(|v| v)
    }

    fn requested(self, on: &str) -> Option<bool> {
        if on == GROUP[0] {
            return Some(self.group_enabled());
        }
        if on == CACHE[0] {
            return Some(self.radiance_cache);
        }
        PAIRS.iter().position(|pair| pair[0] == on).map(|i| self.group[i])
    }
}

/// Explicit scene policy is independent of member order. Only the
/// umbrella can request a default change to registration, and only if
/// its resolved consumers have a geometry pass to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SceneRequest {
    pub(crate) group: Option<bool>,
    pub(crate) explicit: Option<bool>,
    pub(crate) inherited: bool,
}

impl SceneRequest {
    pub(crate) fn resolve(raw: &[String], request: Request, look: &mut eo_render::look::LookOptions) -> Self {
        let group = crate::last_switch_in(raw, "lumen");
        let explicit = crate::last_switch_in(raw, "trace-authored");
        let [probes, _, screen, cards, _, reflections] = request.group;
        let lighting = &look.lighting;
        let gi = lighting.rt_gi && !lighting.path_trace;
        let opaque = lighting.rt_reflect && !lighting.pt_specular;
        let consumer = gi && (probes || screen || cards) || opaque && reflections;
        let inherited = group == Some(true) && explicit.is_none() && consumer;
        if let Some(value) = explicit {
            look.trace_authored = value;
        } else if inherited {
            look.trace_authored = true;
        }
        Self {
            group,
            explicit,
            inherited,
        }
    }

}

// A glass-only draw also constructs RtReflect. Opaque reflection support
// depends on the compiled branch as well as the attached GPU pass.
fn prerequisites(scene: bool, gi: bool, reflection: bool, f: &eo_render::look::ShaderFeatures) -> (bool, bool) {
    (scene && gi && f.rt_gi && !f.path_trace, reflection && f.rt_reflect && !f.pt_specular)
}

pub(crate) fn state(r: &Renderer) -> Value {
    let attached = r.view_rt_scene();
    let scene = attached.filter(|s| r.trace_camera_supported() && s.live());
    let gi = scene.and(r.rt_gi());
    let refl = scene.and(r.rt_reflect());
    let cards = scene.map(|s| s.lumen_surface_cache_stats());
    let cache = scene.and(r.radiance_cache());
    let compiled = r.look.compiled_features();
    let region = r.planet_lighting_status();
    let count = |pass: &str, frames: Option<u64>| {
        if let Some(cut) = &region {
            return frames.and_then(|_| cut["submissions_since_attach"][pass].as_u64());
        }
        frames
    };
    let (can_capture, can_reflect) = prerequisites(scene.is_some(), gi.is_some(), refl.is_some(), &compiled);
    let probes = gi.is_some_and(|g| g.lumen_screen_probes_active());
    let current_probes = count("screen_probes", gi.map(|g|g.stats().screen_probe_frames)).is_some_and(|n| n > 0);
    let opaque = refl.is_some_and(|p| p.lumen_reflections_active());
    let screen = rt_gi::lumen_screen_trace_enabled();
    let gi_screen = gi.is_some_and(|g| g.lumen_screen_trace_active());
    let refl_screen = refl.is_some_and(|p| p.lumen_screen_trace_active());
    let status = |requested: bool, supported: bool, active: bool, count: Option<u64>, reason: &str| {
        json!({
            "requested": requested, "supported": supported, "active": active,
            "submitted_frames": count, "ever_submitted": count.map(|x|x>0),
            "reason": if !requested { Some("not requested") }
                else if !supported { Some(reason) }
                else if !active { Some("pass unavailable") }
                else if count==Some(0) { Some("no submissions yet") }
                else { None }
        })
    };
    let mut trace = status(
        screen,
        gi.is_some() || opaque,
        gi_screen || refl_screen,
        None,
        "no RT GI or Lumen reflection pass",
    );
    // Both can be dispatched in a single frame. Preserve separate counts.
    let a = count("screen_trace_gi", gi.map(|g| g.stats().screen_trace_frames));
    let b = count("screen_trace_reflections", refl.map(|p| p.stats().lumen_screen_trace_frames));
    trace["gi"] = status(screen, gi.is_some(), gi_screen, a, "opaque RT GI unavailable");
    trace["reflections"] = status(screen, opaque, refl_screen, b, "Lumen reflections unavailable");
    trace["ever_submitted"] = json!(a.or(b).map(|_| a.unwrap_or(0) > 0 || b.unwrap_or(0) > 0));
    let mut reflections = status(rt_reflect::lumen_reflections_enabled(),can_reflect,
        opaque,count("reflections",refl.map(|p|p.stats().lumen_reflection_frames)),"opaque RT reflections unavailable");
    let reason = if !rt_reflect::lumen_reflections_enabled() {
        Some("Lumen reflections not requested")
    } else if r.sample_count != 1 || r.debug_ids {
        Some("requires single-sample colour rendering")
    } else if !opaque {
        Some("opaque Lumen reflections unavailable")
    } else if region.is_some() {
        Some("regional exteriors use the opaque reflection receiver")
    } else if !refl.is_some_and(|p| p.glass_rt()) {
        Some("inline glass unavailable")
    } else {
        None
    };
    reflections["thin_sheet"] = json!({
        "pipeline_available": reason.is_none(), "reason": reason,
        "scope":"Uncoated, full-coverage thin kit glass with a registered dielectric index. Capability only, not a visible sample count."
    });
    json!({
        "history": r.lumen_history_report(),
        "gi_contact":eo_render::gi_contact::status(gi, compiled.light_field, current_probes),
        "probe_sampling":rt_gi::lumen_probe_sampling_status(gi, current_probes),
        "world_cache":rt_gi::lumen_world_cache_status(gi, current_probes),
        "reference":eo_render::rt_path_trace::reference_status(scene.and(r.rt_path_trace()), &r.look),
        "final_gather":rt_gi::lumen_final_gather_status(gi,cache.is_some_and(|c| c.lumen_radiance_cache_active()),
            compiled.light_field,gi.map(|g|g.stats().traced_frames)),
        "radiance_coverage": cache.filter(|c| c.lumen_radiance_cache_active()
            && count("radiance_cache",Some(c.lumen_radiance_cache_frames())).is_some_and(|n| n > 0))
            .map(|c| c.lumen_radiance_cache_report()),
        "trace_authored":{
            "configured":r.look.options.trace_authored,
            "compiled":compiled.trace_authored,
            "scene_attached":attached.is_some(),
            "tlas_live":scene.is_some_and(|s| s.live()),
            "requested_model_ranges":eo_render::rt_scene::traced_model_ranges().len()
        },
        "screen_probes":status(rt_gi::lumen_screen_probes_requested(),gi.is_some() && !gi.is_some_and(|g|g.lumen_lite_active()),probes,
            count("screen_probes",gi.map(|g|g.stats().screen_probe_frames)),
            if gi.is_some_and(|g|g.lumen_lite_active()) {"Lumen Lite owns diffuse GI"} else {"opaque RT GI unavailable"}),
        "probe_visibility":status(rt_gi::lumen_probe_visibility_enabled(),probes,
            gi.is_some_and(|g|g.lumen_probe_visibility_active()),count("probe_visibility",gi.map(|g|g.stats().probe_visibility_frames)),
            "screen-probe gather unavailable"),
        "screen_trace":trace,
        "surface_cache":status(rt_gi::lumen_surface_cache_enabled(),can_capture,
            scene.is_some_and(|s|s.lumen_surface_cache_active()),
            cards.as_ref().and_then(|v|v["frames"].as_u64()),"requires a traced scene and opaque RT GI"),
        "radiosity":status(rt_gi::lumen_radiosity_enabled(),
            scene.is_some_and(|s|s.lumen_surface_cache_active()),
            scene.is_some_and(|s|s.lumen_radiosity_active()),
            cards.as_ref().and_then(|v|v["radiosity"]["frames"].as_u64()),"surface cache unavailable"),
        "radiance_cache":status(eo_render::radiance_cache::lumen_radiance_cache_enabled(),
            cache.is_some() && gi.is_some() && !r.look.options.lighting.path_trace,
            cache.is_some_and(|c|c.lumen_radiance_cache_active()),
            count("radiance_cache",cache.map(|c|c.lumen_radiance_cache_frames())),"requires RT GI and a radiance cache without path tracing"),
        "reflections":reflections,
        "counter_scope": if region.is_some() {"resident regional cut"} else {"renderer lifetime"},
        "scope":"Support describes the attached prerequisites. Submissions do not establish a visible contribution."
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lighting_controls_lumen_experiments_do_not_activate_missing_consumers() {
        for pair in [
            eo_render::light_field::RECEIVER_SWITCHES,
            eo_render::light_field::POSED_SWITCHES,
            eo_render::light_field::COVERAGE_SWITCHES,
            eo_render::light_field::PHASE_SWITCHES,
            eo_render::people_hero::HERO_LIGHT_FIELD_RECEIVER_SWITCHES,
            eo_render::radiance_cache::MOTION_REFRESH_SWITCHES,
            rt_gi::LUMEN_RESTIR_GATHER_SWITCHES,
            rt_gi::LUMEN_LITE_SWITCHES,
            rt_gi::ISOLATED_SWITCHES,
            rt_gi::PROBE_CULL_SWITCHES,
            rt_gi::FALLBACK_LIST_SWITCHES,
            rt_gi::ADAPTIVE_PROBES_SWITCHES,
            rt_gi::HIT_CACHE_SWITCHES,
            rt_gi::MOTION_GUARD_SWITCHES,
            rt_gi::LIST_ONCE_SWITCHES,
            rt_gi::PROBE_SHARE_SWITCHES,
            rt_gi::PROBE_DIRECTION_JITTER_SWITCHES,
            rt_gi::PROBE_DIRECTION_R2_SWITCHES,
            rt_gi::PROBE_SPATIAL_FILTER_SWITCHES,
            eo_render::even_classes::SWITCHES,
            eo_render::class_turns::SWITCHES,
            rt_gi::PROBE_AIM_RAYS_SWITCHES,
            eo_render::agents::CAR_MAPS_IN_VIEW_SWITCHES,
            eo_render::agents::CAR_MAPS_SEALED_SWITCHES,
            eo_render::rt_near::SWITCHES,
            eo_render::rt_waves::SWITCHES,
            eo_render::rt_near::CACHE_SWITCHES,
            rt_reflect::HEMISPHERE_SWITCHES,
            rt_reflect::WAVES_SWITCHES,
            rt_reflect::mirror::SWITCHES,
            eo_render::wheel_blur::SWITCHES,
            eo_render::wheel_blur::DISC_SWITCHES,
            eo_render::agents_dents_rays::SWITCHES,
            rt_reflect::HIT_CACHE_SWITCHES,
            ["--rt-map-hold", "--no-rt-map-hold"],
            eo_render::restir_di::FINAL_VISIBILITY_SWITCHES,
            eo_render::restir_di::ORDERED_PROPOSAL_SWITCHES,
            eo_render::restir_di::SPLIT_DIRECT_SWITCHES,
            eo_render::restir_di::penumbra::PICK_SWITCHES,
            eo_render::restir_di::penumbra::HISTORY_SWITCHES,
            eo_render::restir_di::penumbra::TUBE_SWITCHES,
            eo_render::restir_di::penumbra::TOP_SWITCHES,
            eo_render::light_shadow::LAMP_PROP_CAPACITY_SWITCHES,
            eo_render::agents::PEOPLE_RECEIVER_SWITCHES,
        ] {
            for flag in pair {
                assert!(recognizes(flag));
                assert_eq!(pairs().filter(|p| p.contains(&flag)).count(), 1);
                let request = Request::parse(&[flag.to_owned()]);
                assert!(!request.members().any(|(_, requested)| requested));
                assert!(!request.radiance_cache);
                assert_eq!(request.requested(flag), None);
            }
        }
    }

    #[test]
    fn lumen_software_only_is_a_device_control_and_keeps_pass_requests() {
        let [on, off] = eo_render::rt_scene::query_device::SOFTWARE;
        assert!(recognizes(on) && recognizes(off));
        let request = Request::parse(&[GROUP[0].into(), on.into()]);
        assert_eq!(request, Request::parse(&[GROUP[0].into()]));
        let mut entry = json!({});
        request.record_launch(on, Some(true), &mut entry);
        assert_eq!(entry["restart_required"], true);
        assert_eq!(entry["default"], false);
        assert_eq!(entry["range"], json!([false, true]));
    }

    #[test]
    fn lumen_query_preview_is_independent_of_quality_and_light_selection() {
        let [on, off] = eo_render::rt_scene::query_device::SWITCHES;
        assert!(recognizes(on) && recognizes(off));
        let launch = Request::parse(&[on.into()]);
        assert_eq!(launch, Request::default());
        let mut entry = json!({});
        launch.record_launch(on, Some(true), &mut entry);
        assert_eq!(entry["restart_required"], true);
        assert_eq!(entry["default"], false);
        assert_eq!(entry["range"], json!([false, true]));
    }

    #[test]
    fn lighting_controls_lumen_restart_distinguishes_group_from_member_overrides() {
        let [on, off] = PAIRS[5];
        let check = |raw: &[&str], key: &str| {
            let args: Vec<String> = raw.iter().copied().map(String::from).collect();
            let explicit = crate::last_switch_in(&args, &key[2..]);
            let mut entry = json!({});
            Request::parse(&args).record_launch(key, explicit, &mut entry);
            entry
        };
        let group = [GROUP[0], off];
        assert_eq!(check(&group, GROUP[0]), json!({"requested":true, "explicit":true, "all_members":false}));
        assert_eq!(check(&group, on), json!({"requested":false, "explicit":false}));
        assert_eq!(check(&group, PAIRS[0][0]), json!({"requested":true, "explicit":null}));
        assert_eq!(check(&[CACHE[0], GROUP[1]], CACHE[0]), json!({"requested":false, "explicit":true}));
        assert_eq!(check(&[on], GROUP[0]), json!({"requested":null, "explicit":null, "all_members":false}));
        assert_eq!(check(&[off, GROUP[0]], on), json!({"requested":true, "explicit":false}));
    }

    #[test]
    fn lighting_controls_lumen_support_requires_real_consumers() {
        use eo_render::look::ShaderFeatures;
        let glass = ShaderFeatures { glass_rt: true, ..ShaderFeatures::NONE };
        assert_eq!(prerequisites(true, false, true, &glass), (false, false));
        let reflected = ShaderFeatures { rt_reflect: true, ..glass };
        assert_eq!(prerequisites(true, false, true, &reflected), (false, true));
        let both = ShaderFeatures { rt_gi: true, ..reflected };
        assert_eq!(prerequisites(true, true, true, &both), (true, true));
        assert_eq!(prerequisites(false, false, false, &both), (false, false));
        let reference = ShaderFeatures { path_trace: true, pt_specular: true, ..both };
        assert_eq!(prerequisites(true, true, true, &reference), (false, false));
        let request = Request::parse(&[CACHE[0].into(), GROUP[1].into()]);
        assert_eq!(request.requested(CACHE[0]), Some(false));
    }

    #[test]
    fn lighting_controls_lumen_inherits_registration_only_for_a_live_consumer_request() {
        for prefix in [
            ["--play-look"].as_slice(),
            &["--play"],
            &["--ui"],
            &["--connect", "local"],
        ] {
            let run = |switches: &[&str]| {
                let raw = prefix
                    .iter()
                    .chain(["--rt-gi", "--rt-reflect"].iter())
                    .chain(switches)
                    .map(|&s| s.to_owned())
                    .collect::<Vec<_>>();
                match prefix[0] {
                    "--play" => crate::play::parse_play_for_test(&raw),
                    "--ui" => crate::ui::parse_args(&raw),
                    "--connect" => crate::net::parse_args_for_test(&raw),
                    _ => crate::parse_args_from(&raw),
                }
                .unwrap()
            };
            let off = run(&[]);
            assert!(!off.look.trace_authored);
            let on = run(&["--lumen"]);
            assert!(on.look.trace_authored && on.lighting_launch.scene.inherited);
            assert_eq!(on.lighting_launch.scene.explicit, None);
            for explicit in ["--trace-authored", "--no-trace-authored"] {
                for args in [
                    [explicit, "--lumen"],
                    ["--lumen", explicit],
                    [explicit, "--no-lumen"],
                    ["--no-lumen", explicit],
                ] {
                    let a = run(&args);
                    assert_eq!(
                        a.look.trace_authored,
                        explicit == "--trace-authored",
                        "{prefix:?} {args:?}"
                    );
                    assert!(!a.lighting_launch.scene.inherited);
                    assert_eq!(a.lighting_launch.scene.explicit, Some(a.look.trace_authored));
                }
            }
            for args in [
                &["--lumen", "--no-lumen"][..],
                &["--lumen-screen-probes"],
                &["--lumen-reflections"],
                &["--lumen-screen-trace"],
                &["--lumen", "--no-rt-gi", "--no-rt-reflect"],
                &["--lumen", "--no-rt-gi", "--no-lumen-reflections"],
                &[
                    "--lumen",
                    "--no-lumen-screen-probes",
                    "--no-lumen-reflections",
                    "--no-lumen-screen-trace",
                    "--no-lumen-surface-cache",
                ],
            ] {
                let a = run(args);
                assert!(
                    !a.look.trace_authored && !a.lighting_launch.scene.inherited,
                    "{prefix:?} {args:?}"
                );
            }
            for args in [
                &["--no-lumen", "--lumen"][..],
                &["--lumen", "--no-rt-gi"],
                &["--lumen", "--no-rt-reflect"],
            ] {
                let a = run(args);
                assert!(
                    a.look.trace_authored && a.lighting_launch.scene.inherited,
                    "{prefix:?} {args:?}"
                );
            }
        }
    }

    #[test]
    fn lighting_controls_lumen_requested_order_never_mutates_tier_or_prerequisites() {
        for prefix in [
            vec![],
            vec!["--play-look"],
            vec!["--play"],
            vec!["--quality", "medium"],
            vec!["--quality", "high"],
        ] {
            let parse = |overrides: &[&str]| {
                let raw = prefix
                    .iter()
                    .chain(overrides)
                    .map(|&s| s.to_owned())
                    .collect::<Vec<_>>();
                if prefix == ["--play"] {
                    crate::play::parse_play_for_test(&raw).unwrap()
                } else {
                    crate::parse_args_from(&raw).unwrap()
                }
            };
            let baseline = parse(&[]);
            let all = parse(&["--lumen"]);
            let check_look = |args: &crate::Args| {
                let mut expected = baseline.look;
                expected.trace_authored |= args.lighting_launch.scene.inherited;
                assert_eq!(format!("{:?}", expected), format!("{:?}", args.look));
            };
            check_look(&all);
            if prefix == ["--quality", "high"] || prefix == ["--quality", "medium"] {
                assert!(!all.look.trace_authored);
            }
            assert_eq!(baseline.lighting_launch.lumen, Request::default());
            assert_eq!(
                all.lighting_launch.lumen,
                Request {
                    group: [true; PAIRS.len()],
                    radiance_cache: false
                }
            );
            let [on, off] = CACHE;
            for (cmd, group, cache) in [
                (vec![on], false, true),
                (vec!["--lumen", on], true, true),
                (vec![on, "--lumen"], true, true),
                (vec![off, "--lumen"], true, false),
                (vec![on, "--lumen", off], true, false),
                (vec![on, "--no-lumen"], false, false),
                (vec!["--no-lumen", on], false, true),
                (vec!["--lumen", off, on], true, true),
                (vec!["--lumen", on, "--no-lumen", "--lumen"], true, false),
            ] {
                let args = parse(&cmd);
                check_look(&args);
                let request = args.lighting_launch.lumen;
                assert_eq!(request.group, [group; PAIRS.len()]);
                assert_eq!(request.requested(on), Some(cache));
                assert_eq!(
                    request.members().find(|(key, _)| *key == "lumen-radiance-cache"),
                    Some(("lumen-radiance-cache", cache))
                );
            }
            for (index, [on, off]) in PAIRS.iter().enumerate() {
                for (cmd, majority, member) in [
                    (["--lumen", *off], true, false),
                    (["--no-lumen", *on], false, true),
                    ([*on, "--no-lumen"], false, false),
                    ([*off, "--lumen"], true, true),
                ] {
                    let args = parse(&cmd);
                    let mut request = Request {
                        group: [majority; PAIRS.len()],
                        radiance_cache: false,
                    };
                    request.group[index] = member;
                    assert_eq!(args.lighting_launch.lumen, request, "{prefix:?} {cmd:?}");
                    check_look(&args);
                }
            }
        }
    }
}
