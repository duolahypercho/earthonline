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
}

impl super::RestirDi {
    pub(crate) fn record_receivers(&mut self, frame: u32, props: bool, car_slots: u32, people: bool, reflected: bool) {
        self.receivers = self.has_history.then_some(Submission {
            frame,
            props,
            car_slots,
            people,
            reflected,
        });
    }
}

impl crate::Renderer {
    /// Current primary routing. Report the encoded view separately from
    /// feature selection, source availability and secondary lighting.
    pub fn restir_receiver_report(&self) -> Value {
        let f = self.look.compiled_features();
        let (submission, validation) = self.restir_di.as_ref().map_or((None, "unavailable"), |s| {
            let locked = s.lock().unwrap();
            (locked.pass.receivers, locked.pass.history_validation())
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
        report["history_validation"] = validation.into();
        report["sky_lights_enabled"] = self.look.sky.options().lights.into();
        report["sources_suppressed"] = crate::true_sources::lights_out().into();
        report
    }
}

fn routes(submission: Option<Submission>, fallback: Option<&str>) -> Value {
    let current = submission.filter(|_| fallback.is_none());
    let s = current.unwrap_or_default();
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
    fn direct_receiver_report_does_not_reuse_last_views_lists() {
        let frame = Some(Submission {
            frame: 12,
            props: true,
            car_slots: 4,
            people: false,
            reflected: true,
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
