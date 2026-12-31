//! The same clump draw as SF, with one small survey-anchored candidate
//! ring. No HZB, leaf-page, velocity or directional caster submission.
use super::*;
use crate::{Renderer, cc0::LayerStatus};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::sync::atomic::AtomicU64;

const SIDE: u32 = 224;
const CANDIDATES: u32 = SIDE * SIDE;
const RADIUS: f32 = 10.;
const _: () = assert!(CANDIDATES <= MAX_VISIBLE && CANDIDATES % 64 == 0);

fn ready(status: [LayerStatus; 2], ids: [u32; 2], bound: bool) -> bool {
    bound && ids[0] != ids[1] && status == [LayerStatus::full(4096); 2]
}

#[cfg(test)]
fn params(
    cam: &Camera, axes: [[f32; 4]; 2], bounds: [Vec2; 2], ids: [u32; 2],
) -> Option<LbParams> {
    view_params(cam.view_proj(), cam.eye, axes, bounds, ids, true)
}

fn view_params(
    vp: Mat4, eye: Vec3, axes: [[f32; 4]; 2], bounds: [Vec2; 2], ids: [u32; 2], tiled: bool,
) -> Option<LbParams> {
    if !vp.is_finite() || !eye.is_finite() { return None; }
    let eye = eye.extend(1.);
    // This estimate is used only to center the oversized candidate grid.
    // Clipping and heights use exact MSL and the current local camera.
    let center = Vec2::from_array(axes.map(|axis| eye.dot(Vec4::from_array(axis))));
    if !center.is_finite() || center.distance(center.clamp(bounds[0],bounds[1])) > RADIUS + 2. {
        return None;
    }
    let origin = (center / RING0_PITCH_M).floor() - Vec2::splat((SIDE / 2) as f32);
    Some(LbParams {
        planes: frustum_planes(vp).map(|v| v.to_array()),
        cam: eye.to_array(), view_proj: vp.to_cols_array_2d(),
        grid_dims: [0,0,CANDIDATES,CANDIDATES],
        ring0: [origin.x,origin.y,RING0_PITCH_M,SIDE as f32],
        // This specialization never dispatches a second candidate ring.
        ring1: [if tiled { 1. } else { 0. }, 0., 0., 0.],
        radii: [RADIUS * 0.72,RADIUS,0.,0.],
        pbr_layers: [ids[0] as i32,ids[1] as i32,-1,1],
        ..LbParams::zeroed()
    })
}

#[derive(Clone)]
pub(crate) struct Pipelines {
    roots: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
}

pub(crate) struct Blades {
    pub(crate) pipes: Pipelines,
    stand_in: wgpu::BindGroup,
    data: wgpu::BindGroup,
    bindings: OnceLock<wgpu::BindGroup>,
    bins: wgpu::Buffer,
    grid: wgpu::Buffer,
    indices: wgpu::Buffer,
    args: wgpu::Buffer,
    tufts: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    ids: [u32; 2],
    axes: [[f32;4];2],
    bounds: [Vec2;2],
    height: [f32;2],
    prepared: AtomicBool,
    encoded: AtomicBool,
    submitted: AtomicBool,
    commands: AtomicU64,
    index_count: u32,
    pub(crate) bytes: u64,
}

// Keep the cutout, root cavity, direct reflectance, weather and species in
// lb_shade. Transmission/glint is sunlight, not a practical luminaire. K.a
// is *visibility*; the composite adds K.rgb * (traced - K.a). Apply this
// extra light in the same linear post-fog space as the shared sun export.
const TRANSMISSION: &str = r#"
fn lb_solar(color: vec4f, light: vec3f, fog: f32) -> vec4f {
    let contribution = light * (1. - fog);
    rtg_k = vec4f(rtg_k.rgb + contribution, rtg_k.a);
    return vec4f(color.rgb + contribution * rtg_k.a, color.a);
}
"#;

fn receiver_source() -> Option<String> {
    let sf = crate::look::shader_features();
    if !sf.rt_gi || !sf.rt_shadows || sf.pt_specular || sf.path_trace || sf.pt_restir_di
        || !clump_sward_enabled() { return None; }
    let mut src = draw_for(true);
    // The clump variant has neither palace pigment nor the legacy SF
    // flower shader. Refuse a different variant, including on source drift.
    if !src.contains("rtg_k = lk_rt_k;") || !src.contains("out.k = rtg_k;") {
        return None;
    }
    let mut once = |old: &str, new: &str| -> Option<()> {
        if src.matches(old).count() != 1 { return None; }
        src = src.replacen(old, new, 1);
        Some(())
    };
    once("m.emissive = vec4<f32>(trans / max(lk_practical_gain(), 1e-4), 0.0);",
        "m.emissive = vec4f(0.);")?;
    once("return look_light(s, m, v, in.world, n_terr, 0u);", r#"
    let color = look_light(s, m, v, in.world, n_terr, 0u);
    if (look.ao_params.z >= 9.5) { return color; }
    let gain = select(1., EO_LIGHT_SUN_GAIN, EO_LIGHT_ENV_ACTIVE);
    return lb_solar(color, gain * trans, lk_fog_out);"#)?;
    // Use the two unused lanes at the end of this cut's bend uniform for
    // the survey axes. No SF impulses exist in this frame. The projection
    // includes the local origin and orientation; unlike root.xz it remains
    // in the same chart as the streamed cut recentres.
    // GroundV uses the eye-relative projection without SF rank bias.
    once("out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);",
        "out.clip = look.view_proj_rel * vec4f(world - look.cam_pos.xyz, 1.);")?;
    once("cs_wind(root.xz,", "cs_wind(lb_wind_uv(bend_state, root),")?;
    src.push_str(TRANSMISSION);
    src.push_str(r#"
fn lb_wind_uv(state: LbBendU, root_point: vec3f) -> vec2f {
    let p = vec4f(root_point, 1.);
    return vec2f(dot(state.impulses[14], p), dot(state.impulses[15], p));
}

@fragment
fn lawn_rtg(in: LbOut, @builtin(front_facing) front: bool) -> RtgOut {
    rtg_init();
    let shaded = lb_shade(in, front);
    if (shaded.a < 0.5) { discard; }
    return rtg_pack(shaded);
}
"#);
    Some(crate::rt_composite::finish_receiver(src))
}

impl Blades {
    pub(crate) fn supported() -> bool {
        enabled() && clump_sward_enabled() && !sward::on()
    }

    pub(crate) fn available(r: &Renderer, ids: [u32; 2]) -> bool {
        let f = r.look.compiled_features();
        f.clump_sward && f.rt_gi && f.rt_shadows && !f.pt_specular && !f.path_trace && !f.pt_restir_di
            && r.rt_shadow().is_some_and(|sh| sh.config.weight > 0.) && !r.debug_ids && r.sample_count == 1
            && r.cc0.is_on() && !crate::pbr_pipeline::texture_stream()
            && crate::rigid_vegetation::foliage_enabled()
            && crate::lab::toggle_u32("rest_meas", 0) & 4 == 0
            && ids.iter().all(|&i| crate::virtual_texture::index(i).is_none())
            && ready(ids.map(|i| r.cc0.material_layer_status(i)), ids, true)
    }

    pub(crate) fn near(eye: Vec3, axes: [[f32; 4]; 2], bounds: [Vec2; 2]) -> bool {
        let center = Vec2::from_array(axes.map(|axis| eye.extend(1.).dot(Vec4::from_array(axis))));
        center.is_finite() && center.distance(center.clamp(bounds[0], bounds[1])) <= RADIUS + 2.
    }

    pub(crate) fn new(
        r: &Renderer, previous: Option<&Pipelines>, ids: [u32;2],
        grid: &wgpu::Buffer, bins: &[u8], axes: [[f32;4];2], bounds: [Vec2;2], height: [f32;2],
        shader: impl FnOnce() -> Option<String>,
    ) -> Option<Self> {
        use wgpu::BufferUsages as U;
        if !enabled() || !clump_sward_enabled() || sward::on()
            || !crate::rigid_vegetation::foliage_enabled()
            || crate::pbr_pipeline::texture_stream()
            || ids.iter().any(|&i| crate::virtual_texture::index(i).is_some())
        {
            return None;
        }
        let d = &r.look.device;
        let limits = d.limits();
        let tuft_bytes = u64::from(CANDIDATES) * TUFT_BYTES;
        let largest = tuft_bytes.max(bins.len() as u64).max(grid.size());
        if largest > limits.max_buffer_size || largest > u64::from(limits.max_storage_buffer_binding_size)
            || limits.max_bindings_per_bind_group <= 14 || limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_compute_workgroups_per_dimension < CANDIDATES / 64
        {
            return None;
        }
        let init = |label: &str, contents: &[u8], usage: U| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let bins = init("surveyed lawn terrain",bins,U::STORAGE);
        let tufts = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surveyed tufts"), size: tuft_bytes, usage: U::STORAGE, mapped_at_creation: false,
        });
        let corners = tuft_indices(photoreal_blades());
        let indices = init("surveyed blade indices",bytemuck::cast_slice(&corners),U::INDEX);
        let arguments = wgpu::util::DrawIndexedIndirectArgs { index_count: corners.len() as u32, ..Default::default() };
        let args = init("surveyed blade draw",arguments.as_bytes(),U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let uniforms = init("surveyed blade camera",bytemuck::bytes_of(&LbParams::zeroed()),U::UNIFORM | U::COPY_DST);
        let mut wind = LbBendU { meta: [0.,0.068,0.,0.], ..LbBendU::zeroed() };
        wind.impulses[14..].copy_from_slice(&axes);
        let bend = init("surveyed blade wind",bytemuck::bytes_of(&wind),U::UNIFORM);
        let setup = draw_setup(d,r.look.main_bind_group_layout(),&r.frame_buf,&tufts,&bend,true,None);
        let pipes = if let Some(old) = previous {
            old.clone()
        } else {
            let label = Some("surveyed lawn roots");
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label, source: wgpu::ShaderSource::Wgsl(shader()?.into()),
            });
            let roots = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label, layout: None, module: &module, entry_point: Some("regional_roots"),
                compilation_options: Default::default(), cache: None,
            });
            let receiver = (receiver_source()?, crate::rt_composite::receiver_targets());
            let draw = blade_pipeline(d, &setup.draw_layout, pages::Shape::Clump, false,
                r.sample_count, r.debug_ids, Some(receiver), super::First::Never)();
            Pipelines { roots, draw }
        };
        let bytes = setup.storage + bins.size() + tufts.size() + indices.size()
            + args.size() + uniforms.size() + bend.size() + 24; // 6 RGBA8 probe texels
        Some(Self {
            pipes, stand_in: setup.draw_bg, data: setup.data_bg, bindings: OnceLock::new(),
            bins, grid: grid.clone(), indices, args, tufts, uniforms, ids, axes, bounds, height,
            prepared: false.into(), encoded: false.into(), submitted: false.into(),
            commands: AtomicU64::new(0), index_count: arguments.index_count, bytes,
        })
    }

    pub(crate) fn retire(&self) {
        self.prepared.store(false,Ordering::Relaxed);
        self.encoded.store(false,Ordering::Relaxed);
        self.submitted.store(false,Ordering::Relaxed);
    }

    pub(crate) fn update(&self, r: &Renderer, queue: &wgpu::Queue, vp: Mat4, eye: Vec3, bound: bool, tiled: bool) {
        if !bound || !r.cc0.is_on() || !crate::rigid_vegetation::foliage_enabled()
            || crate::lab::toggle_u32("rest_meas",0) & 4 != 0 { return; }
        if eye.y < self.height[0]-RADIUS || eye.y > self.height[1]+RADIUS { return; }
        let Some(p) = view_params(vp,eye,self.axes,self.bounds,self.ids,tiled) else { return };
        if !ready(self.ids.map(|i| r.cc0.material_layer_status(i)),self.ids,bound) { return; }
        // Only full, direct, finalized UV4K layers can reach the culler.
        // The atlas owner is renderer-lifetime. Do not capture early views.
        self.bindings.get_or_init(|| {
            fn buf(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
            }
            let b = r.cc0.bind();
            let layout = self.pipes.roots.get_bind_group_layout(0);
            r.look.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("surveyed lawn cut"), layout: &layout,
                entries: &[
                    buf(0,&self.uniforms), buf(4,&self.args), buf(5,&self.tufts),
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&b.mat[0]) },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&b.mat[2]) },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(&r.cc0.sampler) },
                    buf(13,&self.grid), buf(14,&self.bins),
                ],
            })
        });
        queue.write_buffer(&self.uniforms,0,bytemuck::bytes_of(&p));
        self.prepared.store(true,Ordering::Relaxed);
    }

    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder) {
        self.encoded.store(false,Ordering::Relaxed);
        if !self.prepared.swap(false,Ordering::Relaxed) { return; }
        let Some(group) = self.bindings.get() else { return };
        enc.clear_buffer(&self.args,4,Some(4));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("surveyed lawn roots"), timestamp_writes: crate::pass_stamps::stamp("surveyed lawn roots").compute(),
        });
        pass.set_pipeline(&self.pipes.roots);
        pass.set_bind_group(0,group,&[]);
        pass.dispatch_workgroups(CANDIDATES/64,1,1);
        self.encoded.store(true,Ordering::Relaxed);
    }

    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if !self.encoded.swap(false,Ordering::Relaxed) { return; }
        pass.set_pipeline(&self.pipes.draw);
        pass.set_bind_group(0,&self.stand_in,&[]);
        look.bind_main(pass);
        pass.set_bind_group(2,&self.data,&[]);
        pass.set_index_buffer(self.indices.slice(..),wgpu::IndexFormat::Uint16);
        pass.draw_indexed_indirect(&self.args,0);
        self.submitted.store(true,Ordering::Relaxed);
        self.commands.fetch_add(1,Ordering::Relaxed);
    }

    pub(crate) fn commands(&self) -> u64 {
        self.commands.load(Ordering::Relaxed)
    }

    pub(crate) fn copy_draw_evidence(
        &self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, offset: u64,
    ) -> bool {
        let size = size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
        if !self.submitted.load(Ordering::Relaxed) || self.commands() == 0
            || offset % wgpu::COPY_BUFFER_ALIGNMENT != 0
            || !dst.usage().contains(wgpu::BufferUsages::COPY_DST)
            || offset.checked_add(size).is_none_or(|end| end > dst.size())
        {
            return false;
        }
        enc.copy_buffer_to_buffer(&self.args, 0, dst, offset, size);
        true
    }

    pub(crate) fn status(&self) -> serde_json::Value {
        serde_json::json!({
            "bytes": self.bytes, "candidates_max": CANDIDATES, "radius_m": RADIUS,
            "last_draw_encoded":self.submitted.load(Ordering::Relaxed),
            "indirect_commands":self.commands(), "index_count":self.index_count,
            "receiver":"regional primary MRT",
            "scope":"Command count does not measure roots, winning pixels, ray acceptance, velocity or shadow casters."
        })
    }
}

#[cfg(test)]
#[test]
fn regional_blades_require_current_real_pair_and_chart_camera() {
    let full = LayerStatus::full(4096);
    let ids = [6,7];
    assert!(ready([full;2],ids,true));
    assert!(!ready([full;2],ids,false));
    assert!(!ready([full;2],[7,7],true));
    assert!(!ready([full,LayerStatus::full(2048)],ids,true));
    assert!(!ready([LayerStatus::default(),full],ids,true));
    let mut virtual_only = full;
    virtual_only.source = crate::cc0::LayerSource::VirtualPinnedOnly;
    assert!(!ready([full,virtual_only],ids,true));
    let camera = Camera {
        eye: glam::Vec3::new(2.,15.,5.), yaw: 0.5, pitch: -0.4, fov_y_deg: 60.,
        near: 0.1, far: 2000., aspect: 1.7, jitter: [0.001,-0.002], roll: 0.12,
    };
    let axes = [[1.,0.,0.,24.],[0.,0.,1.,90.]];
    let bounds = [Vec2::new(20.,90.),Vec2::new(35.,110.)];
    let p = params(&camera,axes,bounds,ids).unwrap();
    let single = view_params(camera.view_proj(),camera.eye,axes,bounds,ids,false).unwrap();
    assert_eq!((single.ring1[0], p.ring1[0]), (0., 1.));
    assert_eq!(single.ring0, p.ring0);
    assert_eq!(single.pbr_layers, p.pbr_layers);
    let shifted = Camera { eye:camera.eye + glam::Vec3::X * 500., ..camera };
    assert!(params(&shifted,axes,bounds,ids).is_none());
    let moved = [[1.,0.,0.,-476.],axes[1]];
    let q = params(&shifted,moved,bounds,ids).unwrap();
    assert_eq!(p.ring0,q.ring0,"same survey, different local chart");
    assert_ne!(p.view_proj,q.view_proj);
    assert_eq!(q.view_proj,shifted.view_proj().to_cols_array_2d());
}

#[cfg(test)]
#[test]
fn regional_blades_receiver_exports_primary_attachment_layout() {
    use crate::look::{ShaderFeatures, with_shader_features, NATURE_TURF};
    use wgpu::naga;
    for (rich, natural_grass) in [(false, false), (true, true)] {
        let f = ShaderFeatures {
            rt_gi: true, rt_shadows: true, rt_reflect: rich, physical_materials: rich,
            natural_grass, clump_sward: true, nature: NATURE_TURF,
            pt_specular: false, path_trace: false, pt_restir_di: false, restir_di: false,
            ..if rich { ShaderFeatures::ALL } else { ShaderFeatures::NONE }
        };
        with_shader_features(f, || {
            let src = receiver_source().expect("missing active clump receiver");
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all(),
            ).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let (index, entry) = module.entry_points.iter().enumerate()
                .find(|(_, ep)| ep.name == "lawn_rtg").unwrap();
            let ty = &module.types[entry.function.result.as_ref().unwrap().ty].inner;
            let naga::TypeInner::Struct { members, .. } = ty else { panic!("expected MRT") };
            assert_eq!(members.len(), crate::rt_composite::receiver_targets().len());
            for (i, m) in members.iter().enumerate() {
                assert!(matches!(m.binding, Some(naga::Binding::Location { location, .. }) if location == i as u32));
            }
            let usage = info.get_entry_point(index);
            for name in ["rtg_a", "rtg_b", "rtg_n", "rtg_k"] {
                let (h, _) = module.global_variables.iter().find(|(_, v)| v.name.as_deref() == Some(name)).unwrap();
                assert!(!usage[h].is_empty(), "missing {name}");
            }
            use crate::{pbr_pipeline as p, virtual_texture::visible};
            p::with_mask(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY, || visible::with(true, || {
                visible::check(&receiver_source().unwrap(), &["lawn_rtg"], false);
            }));
        });
        for off in [
            ShaderFeatures { rt_shadows: false, ..f },
            ShaderFeatures { rt_gi: false, ..f },
            ShaderFeatures { clump_sward: false, ..f },
            ShaderFeatures { nature: 0, ..f },
            ShaderFeatures { path_trace: true, ..f },
        ] {
            with_shader_features(off, || assert!(receiver_source().is_none()));
        }
    }
}

#[cfg(test)]
#[test]
fn regional_blades_transmitted_sun_gpu_is_not_emission() {
    // Exercise the actual receiver lobe and native shadow delta in linear
    // light. Test both previously shaded and unshaded raster inputs.
    let mut src = String::from(TRANSMISSION);
    src.push_str(r#"
var<private> rtg_k: vec4f;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let raster = select(1., 0.25, id.y == 1u);
    let fog = select(0., 0.5, id.x >= 3u);
    let vis_rt = 0.5 * f32(id.x % 3u);
    let ambient = vec3f(0.125);
    let primary = vec3f(0.5, 1., 0.25) * (1. - fog);
    let trans = vec3f(0.25, 0.5, 1.);
    rtg_k = vec4f(primary, raster);
    let raster_base = vec4f(ambient + primary * raster, 1.);
    let raster_lit = lb_solar(raster_base, trans, fog);
    let gk = rtg_k;
    let vis_csm = gk.a;
    let fade = 1.;
    var add = vec3f(0.);
"#);
    let composite = crate::wgsl!("../rt_composite.wgsl");
    let start = composite.find("let sun_unshad = max(gk.rgb").unwrap();
    let end = composite[start..].find("if (rc_view.shadow_dbg.x").unwrap();
    src.push_str(&composite[start..start + end]);
    src.push_str(r#"
    let i = 2u * (id.y * 6u + id.x);
    results[i] = raster_lit;
    results[i + 1u] = vec4f(raster_lit.rgb + add, rtg_k.a);
}
"#);
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 6, 2) else { return };
    for (i, row) in rows.iter().enumerate() {
        let raster = if i < 6 { 1. } else { 0.25 };
        let keep = if i % 6 < 3 { 1. } else { 0.5 };
        let traced = (i % 3) as f32 * 0.5;
        for (j, response) in [0.75, 1.5, 1.25].into_iter().enumerate() {
            assert_eq!(row[j], 0.125 + response * keep * raster);
            assert_eq!(row[j + 4], 0.125 + response * keep * traced);
        }
        assert_eq!(row[3], 1.);
        assert_eq!(row[7], raster);
    }
}
