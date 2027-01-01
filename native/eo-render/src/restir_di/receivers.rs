//! Primary diffuse ownership for the view that encoded standalone DI.
//! A submitted indirect list can be empty. It does not prove pixel coverage.
use crate::rt_composite::DirectRoutes;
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
        let (submission, validation, extent, sky) = self.restir_di.as_ref().map_or((None, "unavailable", None, false), |s| {
            let locked = s.lock().unwrap();
            let pass = &locked.pass;
            (pass.receivers, pass.history_validation(), pass.history_view.active.map(|active| (active, pass.targets.full_size)), pass.sky.is_some())
        });
        let supported = self.trace_camera_supported();
        let live = supported && self.view_rt_scene().is_some_and(|s| s.live());
        let composite = self.rt_composite.as_ref().filter(|_| live)
            .map(|comp| comp.direct_routes()).unwrap_or_default();
        let asked = self.look.options.restir_di || self.look.options.lighting.pt_restir_di;
        let reason = if !f.pt_restir_di && !f.restir_di && !asked {
            Some("disabled")
        } else if !self
            .gpu_device()
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            Some("ray_queries_unavailable")
        } else if !supported {
            Some("unsupported_view")
        } else if !live {
            Some("no_live_scene")
        } else if f.pt_restir_di {
            Some(if composite.pt_direct { "path_traced_direct" } else { "no_current_submission" })
        } else if self.restir_di.is_none() {
            Some("pass_unavailable")
        } else if self.rt_composite.as_ref().is_none_or(|c| !c.restir_di) {
            Some("missing_gbuffer")
        } else if crate::lab::leaves_out(crate::lab::part::LAMPS) {
            Some("lamps_omitted")
        } else if submission.is_none() {
            Some("no_current_submission")
        } else {
            None
        };
        let mut report = routes(submission, reason, composite);
        report["history_validation"] = if reason.is_none() { validation } else { "unavailable" }.into();
        report["sky_lights_enabled"] = self.look.sky.options().lights.into();
        report["lamp_window_sky_bound"] = (reason.is_none() && sky).into();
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

fn routes(submission: Option<Submission>, fallback: Option<&str>, composite: DirectRoutes) -> Value {
    let current = submission.filter(|_| fallback.is_none());
    let s = current.unwrap_or_default();
    let composite = match fallback {
        Some("unsupported_view" | "no_live_scene" | "ray_queries_unavailable") => DirectRoutes::default(),
        _ => composite,
    };
    let pt = fallback == Some("path_traced_direct") && composite.pt_direct;
    let (props, car_slots, people) = if pt {
        (composite.props, composite.car_slots, composite.people)
    } else {
        (s.props, s.car_slots, s.people)
    };
    // Four primary diffuse classes, restricted to lamps supported by DI.
    // When a class did not submit a traced list, its forward route remains.
    let mask = 1u32 | u32::from(props) << 1 | u32::from(car_slots > 0) << 2 | u32::from(people) << 3;
    let traced = if current.is_some() { mask } else { 0 };
    let other = if pt { mask } else { 0 };
    let raster = 15u32 & !(traced | other);
    let path = if other != 0 { "path_trace" } else if current.is_none() { "clustered" }
        else if s.split { "split_direct" } else { "stochastic" };
    let primary = |submitted: bool| {
        if current.is_some() && submitted {
            json!({"owner":"megalights","reason":"opaque_diffuse"})
        } else if pt && submitted {
            json!({"owner":"path_trace","reason":"path_traced_direct"})
        } else {
            json!({"owner":"raster",
                "reason":if pt { "no_opaque_list" } else { fallback.unwrap_or("no_opaque_list") }})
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
        "opaque":primary(true), "props":primary(props),
        "moving":primary(car_slots != 0 || people),
        "vehicles":primary(car_slots != 0), "vehicle_slots":car_slots,
        "people":primary(people),
        "translucent":{"owner":"forward","reason":"no_opaque_diffuse"},
        "hair":{"owner":"material","reason":"strand_lobe", "opaque_people_base":primary(people)},
        "fog":{"owner":"atmosphere","reason":"no_primary_surface"},
        "reflection":{"owner":composite.reflection.unwrap_or(if s.reflected { "rt_reflect" } else { "material" }),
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
                    // The PT control has all four opaque lists. The standalone
                    // submission varies independently of the path tracer.
                    let pt = DirectRoutes {
                        pt_direct: true, props: true, people: true, car_slots: 1, reflection: None,
                    };
                    let r = routes(Some(view), reason, pt);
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
    fn direct_receiver_pt_and_reflection_follow_submitted_lists() {
        for mask in 0u32..8 {
            let pt = DirectRoutes {
                pt_direct: true,
                props: mask & 1 != 0,
                car_slots: if mask & 2 != 0 { 7 } else { 0 },
                people: mask & 4 != 0,
                reflection: Some("path_trace"),
            };
            let r = routes(None, Some("path_traced_direct"), pt);
            let m = &r["eligible_diffuse_routes"];
            let submitted = 1 | mask << 1;
            assert_eq!(m["path_trace"], submitted);
            assert_eq!(m["clustered"], 15 ^ submitted);
            assert_eq!(m["stochastic"], 0);
            assert_eq!(r["vehicle_slots"], pt.car_slots);
            for (name, bit) in [("opaque", 1), ("props", 2), ("vehicles", 4), ("people", 8), ("moving", 12)] {
                assert_eq!(r[name]["owner"], if submitted & bit != 0 { "path_trace" } else { "raster" });
            }
            assert_eq!(r["reflection"]["owner"], "path_trace");
            // A skipped view must never claim its predecessor's PT lists.
            let skipped = routes(None, Some("unsupported_view"), pt);
            assert_eq!(skipped["eligible_diffuse_routes"]["clustered"], 15);
            assert_eq!(skipped["vehicle_slots"], 0);
            assert_eq!(skipped["reflection"]["owner"], "material");
        }
        let reflect = DirectRoutes { reflection: Some("rt_reflect"), ..Default::default() };
        for reason in ["disabled", "lamps_omitted", "no_current_submission"] {
            let r = routes(None, Some(reason), reflect);
            assert_eq!(r["reflection"]["owner"], "rt_reflect");
            assert_eq!(r["eligible_diffuse_routes"]["clustered"], 15);
        }
    }

    #[test]
    #[ignore = "requires a GPU with hardware ray queries"]
    fn direct_receiver_pt_retires_previous_submission_gpu() {
        use crate::{Renderer, camera::Camera, look::{LightingOptions, LookOptions, ShaderFeatures},
            scene::{GpuObject, ObjectKind, Vertex}, sky::SkyOptions};
        use wgpu::TextureUsages as T;
        let ctx = crate::rt_scene::test_context().expect("ray query device");
        let opts = LookOptions {
            physical_materials: true,
            lighting: LightingOptions { pt_restir_di: true, ..LightingOptions::OFF },
            ao: false, sky: SkyOptions { taa: true, ..SkyOptions::off() },
            ..Default::default()
        };
        crate::look::with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
            crate::rt_scene::with_test_ray_queries(|| {
                let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
                    .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
                let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
                let format = wgpu::TextureFormat::Rgba8UnormSrgb;
                let mut r = Renderer::from_parts(&ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground], format, 1).unwrap();
                r.look.set_options(&ctx.device, opts);
                let target = |format, usage| ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: None, size: wgpu::Extent3d { width: 160, height: 128, depth_or_array_layers: 1 },
                    mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                    format, usage, view_formats: &[],
                }).create_view(&Default::default());
                let color = target(format, T::RENDER_ATTACHMENT | T::COPY_SRC);
                let depth = target(crate::DEPTH_FORMAT, T::RENDER_ATTACHMENT | T::TEXTURE_BINDING | T::COPY_SRC);
                for (height, expected) in [(1., 1u32), (800., 0), (1., 1)] {
                    r.update(&ctx.queue, &Camera::new(glam::Vec3::new(0., height, 2.), 0., 0., 1.25));
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &color, None, &depth, None);
                    ctx.queue.submit([enc.finish()]);
                    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    let report = r.restir_receiver_report();
                    let mask = &report["eligible_diffuse_routes"];
                    assert_eq!(mask["path_trace"], expected, "{report}");
                    assert_eq!(mask["clustered"], 15 ^ expected);
                    assert_eq!(mask["stochastic"], 0);
                    assert_eq!(report["fallback_reason"], if expected == 0 { "unsupported_view" } else { "path_traced_direct" });
                    assert_eq!(r.rt_composite.as_ref().unwrap().direct_routes().pt_direct, expected != 0);
                    eprintln!("PT height {height}: {mask}");
                }
            })
        });
    }

    #[test]
    fn direct_receiver_fresh_pick_distinguishes_a_cold_share_from_reuse() {
        for input in [false, true] {
            let view = Submission {
                mode: super::super::penumbra::Mode { fresh: true, history: true, tube: true, top: true },
                split: true, ordered: true, final_visibility: true, shadow_history_input: input,
                ..Default::default()
            };
            let report = routes(Some(view), None, DirectRoutes::default());
            assert_eq!(report["fresh_pick"], true);
            assert_eq!(report["shadow_history"], true);
            assert_eq!(report["shadow_history_input"], input);
            let skipped = routes(Some(view), Some("unsupported_view"), DirectRoutes::default());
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
        let r = routes(frame, None, DirectRoutes::default());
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
            let off = routes(frame, Some(reason), DirectRoutes::default());
            assert_eq!(off["active"], false);
            assert_eq!(off["vehicle_slots"], 0);
            assert_eq!(off["fallback_reason"], reason);
            assert_eq!(off["opaque"]["owner"], "raster");
            assert!(off["dispatch"].is_null());
        }
    }
}
