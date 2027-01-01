//! Capture the actual temporal weights of the saved path-traced draw.
//! Both lanes already write their weights to the first component of the
//! moments texture. Invalid receivers write zero. No extra tracing is needed.
use super::{MOMENTS_FORMAT, RtPathTrace};
use crate::GpuContext;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

impl RtPathTrace {
    /// Only a fixed still may prove successive skin refits identical. The
    /// token owns no renderer borrow and expires even on a failed capture.
    pub fn fixed_reference_scene(
        &self,
        scene: Option<&crate::rt_scene::RtScene>,
    ) -> Option<crate::rt_scene::FixedReferenceScene> {
        scene.filter(|s| self.config.pt_reference && !s.regional).map(|s| s.fixed_reference_scene())
    }

    /// Fixed comparisons start from the same path sequence and empty history,
    /// independent of loading frames or a preceding shot at the same camera.
    /// Lifetime submission counters continue across the cut.
    pub fn begin_fixed_shot(&self) {
        let mut st = self.state.lock().unwrap();
        st.frame = 0;
        st.made = None;
        st.stats.reference_frames = 0;
        st.stats.reference_reset = None;
    }

    /// Read only the last submitted draw under the still capture's device
    /// lease. If the pass skipped that draw, never expose an older target.
    pub fn shot_history(&self, ctx: &GpuContext, before: u64) -> Result<Option<Value>> {
        let (views, (width, height), stats) = {
            let st = self.state.lock().unwrap();
            if st.stats.traced_frames == before {
                return Ok(None);
            }
            ensure!(
                st.stats.traced_frames.checked_sub(before) == Some(1),
                "More than one traced view after the path capture request"
            );
            let (Some(cam), Some(targets)) = (st.made, st.targets.as_ref()) else {
                return Ok(None);
            };
            let slot = (st.frame.wrapping_sub(1) & 1) as usize;
            let mut views = vec![("diffuse", targets.moments[slot].clone())];
            if let Some(spec) = &targets.spec {
                views.push(("specular", spec.moments[slot].clone()));
            }
            (views, cam.half, st.stats)
        };
        let pitch = (16 * width).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = u64::from(pitch) * u64::from(height);
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path capture history"),
            size: bytes * views.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        for (i, (_, view)) in views.iter().enumerate() {
            let tex = view.texture();
            ensure!(
                tex.format() == MOMENTS_FORMAT && tex.width() >= width && tex.height() >= height,
                "Path history does not cover the active view"
            );
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * bytes,
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
        crate::pace::submit(&ctx.queue, [enc.finish()]);
        let data = crate::read_mapped(ctx, &buffer)?;
        ensure!(
            self.stats().traced_frames == stats.traced_frames,
            "Path view changed during capture"
        );
        let limit = self.config.max_frames_stationary;
        let run = self.config.pt_reference.then_some(stats.reference_frames);
        let mut report = json!({
            "schema":"eo-path-history/1", "trace":stats.traced_frames,
            "size":[width,height], "reference":self.config.pt_reference,
            "reference_run":run, "reset":stats.reference_reset, "limit":limit,
            "scope":"Temporal weights of valid half-resolution receivers on this draw. Reprojection can yield fractional weights in real-time mode. Reaching the history limit does not establish image convergence."
        });
        for ((name, _), lane) in views.iter().zip(data.chunks_exact(bytes as usize)) {
            report[*name] = summarize(lane, pitch as usize, width as usize, limit, run)?;
        }
        Ok(Some(report))
    }
}

fn summarize(
    data: &[u8],
    pitch: usize,
    width: usize,
    limit: f32,
    run: Option<u64>,
) -> Result<Value> {
    let mut valid = 0u64;
    let mut reused = 0u64;
    let mut full = 0u64;
    let mut min = limit;
    let mut max = 0.0f32;
    let mut total = 0.0f64;
    for row in data.chunks_exact(pitch) {
        for pixel in row[..width * 16].chunks_exact(16) {
            let n = f32::from_le_bytes(pixel[..4].try_into().unwrap());
            if n == 0. {
                continue;
            }
            ensure!(
                (1.0..=limit).contains(&n)
                    && run.is_none_or(|frames| n.fract() == 0. && n <= frames as f32),
                "Invalid or stale path history weight {n}"
            );
            valid += 1;
            reused += u64::from(n > 1.);
            full += u64::from(n == limit);
            min = min.min(n);
            max = max.max(n);
            total += f64::from(n);
        }
    }
    Ok(json!({
        "receivers":valid, "reused":reused, "at_limit":full,
        "min":(valid > 0).then_some(min), "max":(valid > 0).then_some(max),
        "mean":(valid > 0).then(||total / valid as f64)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_reference_sharp_mirrors_use_the_full_stationary_history() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::wgsl_cpu::{Shader, V};

        for pt_reference in [false, true] {
            let features = ShaderFeatures {
                path_trace: true,
                pt_specular: true,
                pt_reference,
                sharc: false,
                restir_gi: false,
                ..ShaderFeatures::ALL
            };
            let src = with_shader_features(features, super::super::shader_source);
            let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
            let full = if pt_reference { 1024. } else { 256. };
            let limit = |rough, stationary, react| {
                shader
                    .call(
                        "pt_spec_history_limit",
                        vec![V::F(rough), V::F(full), V::B(stationary), V::F(react)],
                    )
                    .unwrap()
                    .f()
            };
            assert_eq!(limit(0.02, true, 0.), if pt_reference { full } else { 8. });
            assert_eq!(limit(0.2, true, 0.), full);
            assert_eq!(limit(0.02, false, 0.), 4.);
            assert_eq!(limit(0.02, true, 1.), 3.);
        }
    }

    // Aim the same hemisphere at either side of the opaque fixture wall.
    // The grid avoids horizon endpoints. Even the most oblique sample
    // crosses z = -1 within 0.57 m of the centre of the 4 m square.
    const SPECULAR_CHECK: &str = r#"
@group(1) @binding(7) var<storage, read_write> pt_probes: array<vec4f>;

@compute @workgroup_size(64)
fn check_specular(@builtin(global_invocation_id) id: vec3u) {
    let u = (vec2f(vec2u(id.x & 63u, id.x >> 6u)) + .5) / 64.;
    let n = vec3f(0., 0., -1.);
    var hit: RtHit;
    hit.hit = true;
    hit.n = n;
    hit.albedo = vec3f(.25, .5, .75);
    let blocked = pt_spec_shade_hit(hit, vec3f(-6., 2., -.95), n, 10., u);
    let clear = pt_spec_shade_hit(hit, vec3f(-6., 2., -1.05), n, 10., u);
    let matte = pt_reference_direction(n, n, 1., u);
    let rough = pt_reference_direction(n, n, .8, u);
    let grazing = pt_reference_direction(n, normalize(vec3f(1., 0., -.1)), .8, u);
    let mirror = pt_reference_direction(n, n, .02, u);
    pt_probes[2u * id.x] = vec4f(length(blocked), length(clear - hit.albedo),
        length(mirror - n), max(abs(length(rough) - 1.), abs(length(grazing) - 1.)));
    pt_probes[2u * id.x + 1u] = vec4f(dot(matte, n), dot(rough, n), dot(grazing, n), length(matte));
}
"#;

    #[test]
    fn path_reference_specular_visibility_and_rough_lobe_gpu() {
        use crate::look::{self, ShaderFeatures};
        use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
        use crate::rt_scene::exact_tests::visibility::scene_by_sea;
        use wgpu::BufferUsages as B;

        let features = ShaderFeatures {
            path_trace: true,
            pt_reference: true,
            pt_specular: true,
            rt_refine: true,
            surface_lighting: true,
            source_lighting: true,
            ..ShaderFeatures::NONE
        };
        let source =
            look::with_shader_features(features, super::super::shader_source) + SPECULAR_CHECK;
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));

        let Some(ctx) = crate::rt_scene::test_context() else {
            return;
        };
        let mut uniform = vec![0.; look::LOOK_UNIFORM_BYTES / 4];
        // Unit incident radiance, no sun or lamps. Both hemispheres
        // supply pi irradiance to any unobstructed diffuse surface.
        uniform[16..19].fill(std::f32::consts::PI);
        uniform[20..23].fill(std::f32::consts::PI);
        let s = look::with_shader_features(features, || {
            scene_by_sea(ctx, &[[0.; 16]], &uniform, false, false)
        });
        let d = &s.ctx.device;
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reference specular check"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let io = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(s.scene.bind_group_layout()), Some(&io)],
            immediate_size: 0,
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("check_specular"),
            compilation_options: Default::default(),
            cache: None,
        });
        let out = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4096 * 32,
            usage: B::STORAGE | B::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &io,
            entries: &[wgpu::BindGroupEntry {
                binding: 7,
                resource: out.as_entire_binding(),
            }],
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.dispatch_workgroups(64, 1, 1);
        }
        s.ctx.queue.submit([encoder.finish()]);
        let rows = bytemuck::pod_collect_to_vec::<u8, [f32; 8]>(&read_buffer(&s.ctx, &out));
        let mut spikes = 0;
        let mut sum = 0.;
        for row in &rows {
            assert!(row.iter().all(|x| x.is_finite()), "{row:?}");
            assert!(
                row[0] < 1e-5 && row[1] < 1e-5,
                "blocked or open response {row:?}"
            );
            assert!(
                row[2] < 1e-5 && row[3] < 1e-5 && (row[7] - 1.).abs() < 1e-5,
                "mirror or length {row:?}"
            );
            assert!(row[4..7].iter().all(|&z| z > 0.), "below horizon {row:?}");
            if row[5] > 0.999 {
                spikes += 1;
            }
            sum += row[4];
        }
        // At roughness one, conditioned GGX is uniform over the hemisphere
        // at normal incidence. The old mirror fallback yields a mean of .75.
        let mean = sum / rows.len() as f32;
        eprintln!(
            "reference specular: {} blocked/open pairs, {spikes} near-mirror directions, mean cosine {mean}",
            rows.len()
        );
        assert!(spikes < rows.len() / 100, "rough mirror peak {spikes}");
        assert!((mean - 0.5).abs() < 0.025, "hemisphere mean {mean}");
    }

    #[test]
    fn path_reference_history_excludes_padding_and_rejects_stale_weights() {
        let mut raw = vec![0u8; 512];
        for (i, n) in [(0, 1f32), (16, 1024.), (32, f32::NAN), (256, 4.)] {
            raw[i..i + 4].copy_from_slice(&n.to_le_bytes());
        }
        let r = summarize(&raw, 256, 2, 1024., Some(1024)).unwrap();
        assert_eq!(r["receivers"], 3);
        assert_eq!(r["at_limit"], 1);
        assert_eq!(r["reused"], 2);
        assert_eq!(r["mean"], 343.);
        assert!(summarize(&raw, 256, 2, 1024., Some(1)).is_err());
        assert!(summarize(&raw, 256, 3, 1024., None).is_err());
        raw[16..20].copy_from_slice(&4.5f32.to_le_bytes());
        assert!(summarize(&raw, 256, 2, 1024., Some(5)).is_err());
        assert!(summarize(&raw, 256, 2, 256., None).is_ok());
        raw.fill(0);
        assert!(summarize(&raw, 256, 2, 1024., Some(1)).unwrap()["min"].is_null());
    }
}
