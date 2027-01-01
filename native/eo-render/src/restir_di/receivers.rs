//! Primary diffuse ownership for the view that encoded standalone DI.
//! A submitted indirect list can be empty. It does not prove pixel coverage.
use serde_json::{Value, json};

#[derive(Clone, Copy, Default)]
pub(super) struct Submission {
    frame: u32,
    props: bool,
    car_slots: u32,
    people: bool,
    reflected: bool,
    split: bool,
    ordered: bool,
    final_visibility: bool,
    mode: super::penumbra::Mode,
    shadow_history_input: bool,
}

impl super::RestirDi {
    pub(crate) fn record_receivers(&mut self, frame: u32, props: bool, car_slots: u32, people: bool, reflected: bool) {
        self.receivers = self.has_history.then_some(Submission {
            frame,
            props,
            car_slots,
            people,
            reflected,
            split: self.split_direct,
            ordered: self.ordered_indices().is_some(),
            final_visibility: self.final_visibility,
            mode: self.encoded_mode,
            shadow_history_input: self.shadow_history_input,
        });
    }
}

impl crate::Renderer {
    /// Current primary routing. Report the encoded view separately from
    /// feature selection, source availability and secondary lighting.
    pub fn restir_receiver_report(&self) -> Value {
        let f = self.look.compiled_features();
        let (submission, validation, extent) = self.restir_di.as_ref().map_or((None, "unavailable", None), |s| {
            let locked = s.lock().unwrap();
            let pass = &locked.pass;
            (pass.receivers, pass.history_validation(), pass.history_view.active.map(|active| (active, pass.targets.full_size)))
        });
        let reason = if f.pt_restir_di {
            Some("path_traced_direct")
        } else if !f.restir_di && !self.look.options.restir_di {
            Some("disabled")
        } else if !self
            .gpu_device()
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            Some("ray_queries_unavailable")
        } else if self.restir_di.is_none() {
            Some("pass_unavailable")
        } else if !self.trace_camera_supported() {
            Some("unsupported_view")
        } else if !self.view_rt_scene().is_some_and(|s| s.live()) {
            Some("no_live_scene")
        } else if self.rt_composite.as_ref().is_none_or(|c| !c.restir_di) {
            Some("missing_gbuffer")
        } else if crate::lab::leaves_out(crate::lab::part::LAMPS) {
            Some("lamps_omitted")
        } else if submission.is_none() {
            Some("no_current_submission")
        } else {
            None
        };
        let mut report = routes(submission, reason);
        report["history_validation"] = if reason.is_none() { validation } else { "unavailable" }.into();
        report["sky_lights_enabled"] = self.look.sky.options().lights.into();
        report["sources_suppressed"] = crate::true_sources::lights_out().into();
        if report["active"] == true {
            if let Some((active, allocation)) = extent {
                report["active_size"] = json!(active);
                report["allocation_size"] = json!(allocation);
            }
            if let Some(scene) = self.view_rt_scene() {
                let (_, lights, count, merged) = scene.di_inputs();
                let inputs = if merged { "merged_dynamic" }
                    else if lights == self.look.sky.lights_buffer() && count == self.look.sky.light_count_buffer() {
                        "sky_frame"
                    } else { "other" };
                report["source_list"] = inputs.into();
            }
        }
        report
    }
}

fn routes(submission: Option<Submission>, fallback: Option<&str>) -> Value {
    let current = submission.filter(|_| fallback.is_none());
    let s = current.unwrap_or_default();
    // Four primary diffuse classes, restricted to lamps supported by DI.
    // When a class did not submit a traced list, its forward route remains.
    let traced = if current.is_some() {
        1u32 | u32::from(s.props) << 1 | u32::from(s.car_slots > 0) << 2 | u32::from(s.people) << 3
    } else { 0 };
    let other = if fallback == Some("path_traced_direct") { 15u32 } else { 0 };
    let raster = 15u32 & !(traced | other);
    let path = if other != 0 { "path_trace" } else if current.is_none() { "clustered" }
        else if s.split { "split_direct" } else { "stochastic" };
    let primary = |submitted: bool| {
        if current.is_some() && submitted {
            json!({"owner":"megalights","reason":"opaque_diffuse"})
        } else {
            json!({"owner":if fallback == Some("path_traced_direct") { "path_trace" } else { "raster" },
                "reason":fallback.unwrap_or("no_opaque_list")})
        }
    };
    json!({
        "active":current.is_some(), "fallback_reason":fallback,
        "dispatch":current.map(|s|s.frame),
        "path":path, "ordered":s.ordered, "final_visibility":s.final_visibility,
        "fresh_pick":s.mode.fresh, "shadow_history":s.mode.history,
        "shadow_history_input":s.shadow_history_input, "tube_shadows":s.mode.tube, "top_shadows":s.mode.top,
        "eligible_diffuse_routes":{
            "bits":{"opaque":1,"props":2,"vehicles":4,"people":8},
            "clustered":raster,"stochastic":traced,"path_trace":other,
            "scope":"Class routing for supported lamps. Split direct is one stochastic owner. Individual pixels can still be excluded by material, floor or range."
        },
        "scope":"Encoded diffuse receiver lists. Visibility, surviving pixels and lamp energy are not measured.",
        "opaque":primary(true), "props":primary(s.props),
        "moving":primary(s.car_slots != 0 || s.people),
        "vehicles":primary(s.car_slots != 0), "vehicle_slots":s.car_slots,
        "people":primary(s.people),
        "translucent":{"owner":"forward","reason":"no_opaque_diffuse"},
        "hair":{"owner":"material","reason":"strand_lobe", "opaque_people_base":primary(s.people)},
        "fog":{"owner":"atmosphere","reason":"no_primary_surface"},
        "reflection":{"owner":if s.reflected { "rt_reflect" } else { "material" },
            "reason":"secondary_specular"},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_receiver_routes_are_complementary_for_every_submission() {
        for mask in 0u32..8 {
            for split in [true, false] {
                let view = Submission {
                    props: mask & 1 != 0,
                    car_slots: (mask >> 1) & 1,
                    people: mask & 4 != 0,
                    split, ordered: split, final_visibility: split,
                    ..Default::default()
                };
                for reason in [None, Some("unsupported_view"), Some("path_traced_direct")] {
                    let r = routes(Some(view), reason);
                    let m = &r["eligible_diffuse_routes"];
                    let v = |name: &str| m[name].as_u64().unwrap() as u32;
                    let (a,b,c) = (v("clustered"), v("stochastic"), v("path_trace"));
                    assert_eq!((a | b | c, (a & b) | (b & c) | (a & c)), (15, 0));
                    assert_eq!(b, if reason.is_none() { 1 | mask << 1 } else { 0 });
                    assert_eq!(c, if reason == Some("path_traced_direct") { 15 } else { 0 });
                    assert_eq!(r["path"] == "split_direct", split && reason.is_none());
                    assert_eq!(r["ordered"], split && reason.is_none());
                }
            }
        }
    }

    #[test]
    fn direct_receiver_fresh_pick_distinguishes_a_cold_share_from_reuse() {
        for input in [false, true] {
            let view = Submission {
                mode: super::super::penumbra::Mode { fresh: true, history: true, tube: true, top: true },
                split: true, ordered: true, final_visibility: true, shadow_history_input: input,
                ..Default::default()
            };
            let report = routes(Some(view), None);
            assert_eq!(report["fresh_pick"], true);
            assert_eq!(report["shadow_history"], true);
            assert_eq!(report["shadow_history_input"], input);
            let skipped = routes(Some(view), Some("unsupported_view"));
            for key in ["fresh_pick", "shadow_history", "shadow_history_input", "tube_shadows", "top_shadows"] {
                assert_eq!(skipped[key], false);
            }
        }
    }

    #[test]
    fn direct_receiver_report_does_not_reuse_last_views_lists() {
        let frame = Some(Submission {
            frame: 12,
            props: true,
            car_slots: 4,
            people: false,
            reflected: true,
            ..Default::default()
        });
        let r = routes(frame, None);
        assert_eq!(r["opaque"]["owner"], "megalights");
        assert_eq!(r["moving"]["owner"], "megalights");
        assert_eq!(r["hair"]["opaque_people_base"]["owner"], "raster");
        for layer in ["translucent", "hair", "fog", "reflection"] {
            assert_ne!(r[layer]["owner"], "megalights");
        }
        for reason in [
            "missing_gbuffer",
            "no_live_scene",
            "unsupported_view",
            "ray_queries_unavailable",
            "disabled",
        ] {
            let off = routes(frame, Some(reason));
            assert_eq!(off["active"], false);
            assert_eq!(off["vehicle_slots"], 0);
            assert_eq!(off["fallback_reason"], reason);
            assert_eq!(off["opaque"]["owner"], "raster");
            assert!(off["dispatch"].is_null());
        }
    }
}
