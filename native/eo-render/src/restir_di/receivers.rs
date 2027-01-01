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
        let unavailable = if !self
            .gpu_device()
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            Some("ray_queries_unavailable")
        } else if !supported {
            Some("unsupported_view")
        } else if !live {
            Some("no_live_scene")
        } else {
            None
        };
        let reason = if !f.pt_restir_di && !f.restir_di && !asked {
            Some("disabled")
        } else if unavailable.is_some() {
            unavailable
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
        // Specular submission has its own inputs. A disabled lamp pass can
        // still have a live mirror, and diffuse DI can run without one.
        let glass = f.glass_rt || self.look.options.glass_rt;
        let lighting = &self.look.options.lighting;
        let requested = glass || f.rt_reflect || f.pt_specular || lighting.rt_reflect || lighting.pt_specular;
        let (skipped, glass_ready) = self.rt_reflect.as_ref().map_or((None, false), |r| r.receiver_status());
        let fallback = if !requested {
            "disabled"
        } else if let Some(reason) = unavailable {
            reason
        } else if self.rt_reflect.is_none() && !self.rt_path_trace.as_ref().is_some_and(|p| p.has_pt_specular()) {
            "pass_unavailable"
        } else {
            skipped.unwrap_or("no_current_submission")
        };
        reflection_status(&mut report["reflection"], fallback, glass, glass_ready);
        let fog = if lighting.lit_fog == 0 {
            Err("lit_fog_disabled")
        } else if crate::true_sources::lights_out() {
            Err("lights_out")
        } else {
            self.lit_fog.stats().local_lights.unwrap_or(Err("no_current_submission"))
        };
        report["fog"]["active"] = fog.is_ok().into();
        report["fog"]["fallback_reason"] = json!(fog.err());
        report["fog"]["scope"] = "Local light input to the last fog injection. This does not count lit samples.".into();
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

/// Architectural glass is a tagged G-buffer material, distinct from
/// translucent forward draws. Full resolution describes the target only.
fn reflection_status(reflection: &mut Value, fallback: &str, glass_requested: bool, glass_ready: bool) {
    let owner = reflection["owner"].as_str().unwrap_or("material");
    let traced = matches!(owner, "rt_reflect" | "path_trace");
    let full = owner == "rt_reflect" && glass_ready;
    let glass_reason = if full || !glass_requested {
        None
    } else if owner == "path_trace" {
        Some("pt_specular")
    } else if traced {
        Some("missing_glass_target")
    } else {
        Some(fallback)
    };
    let glass = json!({
        "owner": if full { "rt_glass" } else { owner },
        "full_resolution": full,
        "dedicated_requested": glass_requested,
        "fallback_reason": glass_reason,
    });
    reflection["active"] = traced.into();
    reflection["fallback_reason"] = json!((!traced).then_some(fallback));
    reflection["architectural_glass"] = glass;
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
    fn direct_receiver_specular_fallback_is_independent_of_diffuse() {
        for (reflection, glass_ready, expected, reason) in [
            (Some("rt_reflect"), true, "rt_glass", None),
            (Some("rt_reflect"), false, "rt_reflect", Some("missing_glass_target")),
            (Some("path_trace"), true, "path_trace", Some("pt_specular")),
            (None, true, "material", Some("invalid_attachments")),
        ] {
            let composite = DirectRoutes { reflection, ..Default::default() };
            for diffuse_reason in [None, Some("disabled")] {
                let mut r = routes(Some(Submission::default()), diffuse_reason, composite);
                reflection_status(&mut r["reflection"], "invalid_attachments", true, glass_ready);
                assert_eq!(r["active"], diffuse_reason.is_none());
                assert_eq!(r["translucent"]["owner"], "forward");
                let spec = &r["reflection"];
                assert_eq!(spec["active"], reflection.is_some());
                assert_eq!(spec["fallback_reason"].as_str(), reflection.is_none().then_some("invalid_attachments"));
                let glass = &spec["architectural_glass"];
                assert_eq!(glass["owner"], expected);
                assert_eq!(glass["full_resolution"], expected == "rt_glass");
                assert_eq!(glass["fallback_reason"].as_str(), reason);
            }
        }
    }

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

    fn with_receiver_frames(
        opts: crate::look::LookOptions,
        check: impl FnOnce(&crate::Renderer, &wgpu::TextureView, &dyn Fn(f32)),
    ) {
        use crate::{Renderer, camera::Camera, look::ShaderFeatures, scene::{GpuObject, ObjectKind, Vertex}};
        use wgpu::TextureUsages as T;
        let ctx = crate::rt_scene::test_context().expect("ray query device");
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
                check(&r, &depth, &|height| {
                    r.update(&ctx.queue, &Camera::new(glam::Vec3::new(0., height, 2.), 0., 0., 1.25));
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &color, None, &depth, None);
                    ctx.queue.submit([enc.finish()]);
                    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                });
            })
        });
    }

    #[test]
    #[ignore = "requires a GPU with hardware ray queries"]
    fn direct_receiver_pt_retires_previous_submission_gpu() {
        use crate::{look::{LightingOptions, LookOptions}, sky::SkyOptions};
        let opts = LookOptions {
            physical_materials: true,
            lighting: LightingOptions { pt_restir_di: true, ..LightingOptions::OFF },
            ao: false, sky: SkyOptions { taa: true, ..SkyOptions::off() },
            ..Default::default()
        };
        with_receiver_frames(opts, |r, _depth, draw| {
            for (height, expected) in [(1., 1u32), (800., 0), (1., 1)] {
                draw(height);
                let report = r.restir_receiver_report();
                let mask = &report["eligible_diffuse_routes"];
                assert_eq!(mask["path_trace"], expected, "{report}");
                assert_eq!(mask["clustered"], 15 ^ expected);
                assert_eq!(mask["stochastic"], 0);
                assert_eq!(report["fallback_reason"], if expected == 0 { "unsupported_view" } else { "path_traced_direct" });
                assert_eq!(r.rt_composite.as_ref().unwrap().direct_routes().pt_direct, expected != 0);
                eprintln!("PT height {height}: {mask}");
            }
        });
    }

    #[test]
    #[ignore = "requires a GPU with hardware ray queries"]
    fn direct_receiver_glass_retires_skipped_trace_and_recovers_gpu() {
        use crate::{lab, look::{LightingOptions, LookOptions}, sky::SkyOptions};
        let _held = lab::test_toggles();
        struct ClearToggles;
        impl Drop for ClearToggles {
            fn drop(&mut self) { lab::set_toggles(None); }
        }
        let opts = LookOptions {
            physical_materials: true,
            lighting: LightingOptions { rt_reflect: true, ..LightingOptions::OFF },
            restir_di: true, glass_rt: true,
            ao: false, sky: SkyOptions { taa: true, ..SkyOptions::off() },
            ..Default::default()
        };
        with_receiver_frames(opts, |r, depth, draw| {
            let pass = r.rt_reflect.as_ref().unwrap();
            assert!(!pass.lumen_reflections_active() && !pass.lumen_screen_trace_active());
            for (height, skip, reason) in [
                (1., false, None),
                (1., true, Some("reflections_omitted")),
                (1., false, None),
                (800., false, Some("unsupported_view")),
                (1., false, None),
            ] {
                if skip {
                    let _reset = ClearToggles;
                    lab::set_toggles(Some([("pass_skip".into(), lab::part::REFLECTIONS.to_string())].into()));
                    draw(height);
                } else {
                    draw(height);
                }
                // Read after resetting the switch. Only the encoded frame counts.
                let report = r.restir_receiver_report();
                let spec = &report["reflection"];
                let glass = &spec["architectural_glass"];
                let traced = reason.is_none();
                assert_eq!(report["active"], height == 1., "{report}");
                assert_eq!(spec["active"], traced, "{report}");
                assert_eq!(spec["fallback_reason"].as_str(), reason);
                assert_eq!(glass["owner"], if traced { "rt_glass" } else { "material" });
                assert_eq!(glass["fallback_reason"].as_str(), reason);
                assert_eq!(glass["full_resolution"], traced);
                assert_eq!(pass.glass_view().is_some(), traced);
            }

            // A partial resize must not sample an old environment or specular
            // attachment merely because the normal still matches depth.
            use crate::rt_composite::GSlot;
            let comp = r.rt_composite.as_ref().unwrap();
            let [n, c, d] = [GSlot::N, GSlot::C, GSlot::D].map(|slot| comp.view(slot).unwrap());
            let device = r.gpu_device();
            let short = device.create_texture(&wgpu::TextureDescriptor {
                label: None, size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }).create_view(&Default::default());
            for (environment, specular) in [(&short, &d), (&c, &short)] {
                let mut enc = device.create_command_encoder(&Default::default());
                assert!(pass.encode(&mut enc, r.view_rt_scene().unwrap(), &r.look, depth, &n, environment, specular, None).is_none());
                assert_eq!(pass.receiver_status(), (Some("invalid_attachments"), false));
                assert!(pass.glass_view().is_none());
                draw(1.);
                assert_eq!(pass.receiver_status(), (None, true));
            }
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
