//! The sea shares the current native radiance cache. Resolve diffuse light
//! above the tide plane once in world space so the water and surf fragments
//! never bind acceleration structures or traverse the probe volume.

use super::{FEAT_WATER_GI, WaterGpu};
use crate::{GpuContext, radiance_cache::RadianceCache, rt_scene::RtScene};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

// The native cache's finest cells are ~2 m, and its outer level reaches
// ~100 m. No screen-size allocation, temporal reprojection or motion history.
const SIDE: u32 = 96;
const CELL_M: f32 = 2.;
pub(super) const BYTES: u64 = (SIDE as u64 * SIDE as u64 + 1) * 8;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

// Radiance updates and ray visibility use the analytic still-water surface.
// Reject the submerged side even at a pier, where the shore mask can suppress
// that ray intersection. Fade newly exposed owners over the cache's normal bias.
const AIR: &str = r#"
fn wi_air_weight(y: f32, sea: f32, spacing: f32) -> f32 {
    return smoothstep(.01, .01 + .12 * spacing, y - sea);
}
"#;

const GATHER: &str = r#"
@group(1) @binding(0) var<uniform> wi: WaterU;
@group(1) @binding(1) var wi_out: texture_storage_2d<rgba16float, write>;

// Keep the largest draw skirt (including piers and run-up), displacement
// and bilinear support. The clamped field beyond its bounds is open sea.
fn wi_resolve(xz: vec2f) -> vec4f {
    if (!(rt_water.sea.y > .5 && abs(rt_water.sea.x - wi.grid.z) < .001)) { return vec4f(0.); }
    let inside = all(xz > wi.field.xy) && all(xz < wi.field.xy + wi.field.zw);
    if (inside && rt_water_shore(xz).x < min(wi.flags.z, wi.probe.w) - wi.grid.w - WI_CELL_M) {
        return vec4f(0.);
    }
    let p = vec3f(xz.x, wi.grid.z + .02, xz.y);
    let pad = vec3f(WI_CELL_M, wi.grid.w, WI_CELL_M);
    for (var k = 0u; k < 6u; k++) {
        let plane = wi.planes[k];
        if (dot(plane.xyz, p) + plane.w + dot(abs(plane.xyz), pad) < 0.) { return vec4f(0.); }
    }
    // Downwelling is a property of this column, shared by both sides of
    // a wave. Keep the native normal bias but omit its screen-view bias:
    // moving the eye or diving must not pull the stencil under the sea.
    let e = rc_sample_irradiance(p, vec3f(0., 1., 0.), vec3f(0.));
    // The cache is cosine-integrated irradiance, including sky misses.
    // Premultiply *before* filtering to retain missing neighbours as
    // uncovered weight. A valid, completely dark sample is meaningful.
    if (!(e.a > 0. && e.a <= 1.00001 && all(e.rgb >= vec3f(0.)) && all(e.rgb <= vec3f(65504.)))) {
        return vec4f(0.);
    }
    // Keep the confidence representable even on half-float hardware
    // that flushes subnormals, or a bright tap could survive zero alpha.
    if (e.a < 1. / 16384.) { return vec4f(0.); }
    let weight = min(e.a, 1.);
    return vec4f(e.rgb * weight, weight);
}

@compute @workgroup_size(8, 8)
fn wi_gather(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2f(textureDimensions(wi_out));
    let origin = floor(wi.cam.xz / WI_CELL_M) - .5 * size;
    let xz = (origin + vec2f(id.xy) + .5) * WI_CELL_M;
    textureStore(wi_out, id.xy, wi_resolve(xz));
}
"#;

const SAMPLE: &str = r#"
@group(0) @binding(23) var wi_field: texture_2d<f32>;

fn wi_read(xz: vec2f, camera: vec2f, s: sampler) -> vec4f {
    let size = vec2f(textureDimensions(wi_field));
    // Fade in continuous camera space. Leave a cell for floor() and
    // half a texel for filtering. A 1x1 fallback always exits here.
    let margin = .5 * size - abs(xz - camera) / WI_CELL_M;
    let edge = min(margin.x, margin.y);
    if (!(edge > 1.5)) { return vec4f(0.); }
    let offset = xz / WI_CELL_M - floor(camera / WI_CELL_M);
    let field = textureSampleLevel(wi_field, s, .5 + offset / size, 0.);
    return field * smoothstep(1.5, 2.5, edge);
}

// Keep light from the rig for uncovered weight only. Callers working in
// diffuse radiance pass 1/pi. The body uses irradiance without that factor.
fn wi_fill(rig: vec3f, field: vec4f, scale: f32) -> vec3f {
    return rig * (1. - field.a) + field.rgb * scale;
}

// The field measures the upward lobe. Retain the directional environment
// (including its SH) on tilted foam instead of flattening the wave normals.
fn wi_foam(rig: vec3f, field: vec4f, scale: f32, n: vec3f) -> vec3f {
    return wi_fill(rig, field * saturate(n.y), scale);
}
"#;

pub(super) fn draw_source(features: u32) -> String {
    if features & FEAT_WATER_GI == 0 {
        return "
fn wi_read(xz: vec2f, camera: vec2f, s: sampler) -> vec4f { return vec4f(0.); }
fn wi_fill(rig: vec3f, field: vec4f, scale: f32) -> vec3f { return rig; }
fn wi_foam(rig: vec3f, field: vec4f, scale: f32, n: vec3f) -> vec3f { return rig; }
"
        .into();
    }
    format!("\nconst WI_CELL_M: f32 = {CELL_M:?};\n{SAMPLE}")
}

fn source() -> String {
    // Share the exact WaterU layout, without the draw-only bindings that
    // follow it. module_source supplies the scene and per-corner TLAS veto.
    let common = super::common_wgsl();
    let (uniform, _) = common.split_once("};").expect("WaterU declaration");
    let cache = crate::radiance_cache::sample_wgsl_at(2);
    // Specialize only this consumer. Use the relocated, published owner
    // height, before tracing. Scale both the tap and native valid fraction
    // so a lone emerging probe cannot snap to full coverage at low tide.
    let (head, rest) = cache.split_once("if(!lrc_connected(world,pos))").expect("native cache visibility");
    let (middle, tail) = rest.split_once("let tri=lrc_weight(f,q);").expect("native corner weight");
    crate::rt_scene::module_source(&format!(
        r#"
{uniform}}};
{AIR}
{head}
        let air = wi_air_weight(pos.y, wi.grid.z, os.w);
        if (!(air > 0.)) {{ continue; }}
        if (!lrc_connected(world,pos)){middle}
        let tri = air * lrc_weight(f,q);{tail}
const WI_CELL_M: f32 = {CELL_M:?};
{GATHER}"#
    ))
}

pub(super) struct Receiver {
    view: wgpu::TextureView,
    empty: wgpu::TextureView,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    // Zero means no eligible dispatch for this view. The fallback binding
    // is independent of previously submitted textures, even on lost views.
    frame: AtomicU64,
}

impl Receiver {
    pub(super) fn new(d: &wgpu::Device, scene: &RtScene, rc: &RadianceCache, water: &wgpu::Buffer) -> Self {
        let target = |side, usage| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("sea irradiance"),
                size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let view = target(SIDE, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC);
        let empty = target(1, wgpu::TextureUsages::empty());
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            ty,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
        };
        let fields = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sea irradiance"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
            ],
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sea irradiance"),
            layout: &fields,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: water.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sea irradiance"),
            bind_group_layouts: &[
                Some(scene.bind_group_layout()),
                Some(&fields),
                Some(rc.sample_bind_group_layout()),
            ],
            immediate_size: 0,
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sea irradiance"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sea irradiance"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("wi_gather"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { view, empty, pipeline, group, frame: AtomicU64::new(0) }
    }

    pub(super) fn texture(&self, active: bool) -> &wgpu::TextureView {
        if active { &self.view } else { &self.empty }
    }
}

impl WaterGpu {
    /// A current native cache dispatch, independent of how many cells
    /// obtained usable irradiance. See water_gi_report for that readback.
    pub fn water_gi_active(&self) -> bool {
        self.irradiance.as_ref().is_some_and(|r| r.frame.load(Ordering::Acquire) != 0)
    }

    pub(crate) fn invalidate_water_gi(&self) {
        if let Some(r) = &self.irradiance {
            r.frame.store(0, Ordering::Release);
        }
    }

    // Called only after the current live scene has updated the cache.
    /// (`--one-light-cache`) Whether `resolve_water_gi` at `eye` may want the probes, or
    /// will within `LEAD_M` of walking: they need 16 frames to fill again after a stop.
    pub(crate) fn wants_probes(&self, eye: glam::Vec3) -> bool {
        const LEAD_M: f32 = 100.;
        if self.irradiance.is_none() {
            return false;
        }
        let radius = (SIDE as f32 * 0.5 + 1.) * CELL_M;
        !self.submerged.as_ref().is_some_and(|(_, field)| {
            let [x, z] = [f64::from(eye.x), f64::from(eye.z)];
            let inside = [x, z].into_iter().enumerate().all(|(i, axis)| {
                let p = axis - field.origin[i];
                p > f64::from(radius + LEAD_M) && p + f64::from(radius + LEAD_M) < field.size[i]
            });
            let reach = super::BEACH_MASK_M - radius * std::f32::consts::SQRT_2 - super::BOX_M - CELL_M - LEAD_M;
            inside && field.signed_at(x, z) < f64::from(reach)
        })
    }

    pub(crate) fn resolve_water_gi(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        rc: &RadianceCache,
        eye: glam::Vec3,
        frame: u32,
    ) {
        let Some(r) = &self.irradiance else { return };
        if !eye.is_finite()
            || scene.regional
            || !rc.lumen_radiance_cache_active()
            || self.surf_fogged()
            || crate::lab::toggle_u32("rest_meas", 0) & 128 != 0
        {
            return;
        }
        // Reject inland views before scheduling any visibility rays. Allow
        // the full diagonal radius, snap, displacement and surf run-up.
        let radius = (SIDE as f32 * 0.5 + 1.) * CELL_M;
        if self.submerged.as_ref().is_some_and(|(_, field)| {
            let [x, z] = [f64::from(eye.x), f64::from(eye.z)];
            let inside = [x, z].into_iter().enumerate().all(|(i, axis)| {
                let p = axis - field.origin[i];
                p > f64::from(radius) && p + f64::from(radius) < field.size[i]
            });
            let reach = super::BEACH_MASK_M - radius * std::f32::consts::SQRT_2 - super::BOX_M - CELL_M;
            inside && field.signed_at(x, z) < f64::from(reach)
        }) {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sea irradiance"),
            timestamp_writes: crate::pass_stamps::stamp("sea irradiance").compute(),
        });
        pass.set_pipeline(&r.pipeline);
        pass.set_bind_group(0, scene.bind_group(), &[]);
        pass.set_bind_group(1, &r.group, &[]);
        pass.set_bind_group(2, rc.sample_bind_group(), &[]);
        pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
        drop(pass);
        r.frame.store(u64::from(frame) + 1, Ordering::Release);
    }

    /// Blocking diagnostic after a submitted shot only. Counts describe
    /// the world-space field, including zero-weight land and off-screen
    /// cells. A visible-pixel claim still requires a matched water capture.
    pub fn water_gi_report(&self, ctx: &GpuContext) -> anyhow::Result<Value> {
        let Some(r) = &self.irradiance else {
            return Ok(json!({"active":false, "allocated":false, "source":null, "valid_irradiance":false}));
        };
        let frame = r.frame.load(Ordering::Acquire);
        if frame == 0 {
            return Ok(
                json!({"active":false, "allocated":true, "source":null, "valid_irradiance":false, "bytes":BYTES}),
            );
        }
        let cells = read_field(ctx, r.view.texture())?;
        let mut positive = 0;
        let mut zero = 0;
        let mut lit = 0;
        let mut hdr = 0;
        let mut invalid = 0;
        let mut confidence = 0.;
        let mut peak = 0_f32;
        for [red, green, blue, a] in cells {
            let rgb = glam::Vec3::new(red, green, blue);
            if !rgb.is_finite()
                || rgb.min_element() < 0.
                || !(0.0..=1.0).contains(&a)
                || (a == 0. && rgb.max_element() != 0.)
            {
                invalid += 1;
            } else if a > 0. {
                positive += 1;
                confidence += f64::from(a);
                peak = peak.max(rgb.max_element());
                lit += i32::from(rgb.max_element() > 0.);
                hdr += i32::from(rgb.max_element() > 1.);
            } else {
                zero += 1;
            }
        }
        Ok(json!({
            "active":true, "allocated":true, "source":"lumen-radiance-cache",
            "cache_frame_index":frame - 1, "bytes":BYTES, "valid_irradiance":positive > 0 && invalid == 0,
            "receiver":"horizontal diffuse irradiance, above the current tide, air-side owners only",
            "domain":"sea-plane cells, including off-screen and land, before fragment filtering",
            "side":SIDE, "cell_m":CELL_M, "zero_confidence":zero, "positive_confidence":positive,
            "confidence_sum":confidence, "lit":lit, "invalid":invalid,
            "hdr_premultiplied":hdr, "peak_premultiplied":peak,
        }))
    }
}

// The 96-texel field and the test HDR target have naturally aligned rows.
fn read_field(ctx: &GpuContext, texture: &wgpu::Texture) -> anyhow::Result<Vec<[f32; 4]>> {
    let row = texture.width() * 8;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sea irradiance receipt"),
        size: u64::from(row) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { bytes_per_row: Some(row), ..Default::default() },
        },
        texture.size(),
    );
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(ctx, &staging)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|p| {
            let words: [u16; 4] = bytemuck::pod_read_unaligned(p);
            words.map(eo_water::field::half_to_f32)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};
    use crate::water::{self, FEAT_ALL, ShaderBits};

    fn validate(src: &str) -> (wgpu::naga::Module, wgpu::naga::valid::ModuleInfo) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        let info =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        (module, info)
    }

    // Exercise the production filters with exact half-texel positions
    // and non-black input even on the 1x1 rollback binding.
    fn contract() -> String {
        let consumer = draw_source(FEAT_WATER_GI);
        format!("{AIR}\n{consumer}\n")
            + r#"
@group(0) @binding(0) var linear_clamp: sampler;
@group(0) @binding(1) var result: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(1)
fn check_water() {
    let camera = vec2f(-8192., 8192.);
    let uv = camera + vec2f(1.);
    let tap = wi_read(uv, camera, linear_clamp);
    textureStore(result, vec2u(0,0), tap);
    textureStore(result, vec2u(1,0), wi_read(uv + vec2f(1.,0.), camera, linear_clamp));
    let xz = camera + vec2f(92.,0.);
    let d = vec2f(.001953125, 0.);
    let a = wi_read(xz, camera-d, linear_clamp);
    let b = wi_read(xz, camera+d, linear_clamp);
    textureStore(result, vec2u(2,0), vec4f(a.a,b.a,0.,0.));
    textureStore(result, vec2u(3,0), vec4f(
        wi_air_weight(-1., .5, 2.), wi_air_weight(.5, .5, 2.),
        wi_air_weight(.63, .5, 2.), wi_air_weight(.5, -.5, 2.)));
    let rig = vec3f(2.);
    let tilted = wi_foam(rig,tap,1.,vec3f(1.,0.,0.));
    textureStore(result, vec2u(4,0), vec4f(wi_fill(rig,tap,1.), tilted.r));
}
"#
    }

    #[test]
    fn water_gi_validates_with_current_scene_and_both_surface_draws() {
        validate(&contract());
        assert_eq!(FEAT_ALL & FEAT_WATER_GI, 0);
        for dynamic_lighting in [false, true] {
            let f = ShaderFeatures {
                rt_gi: true,
                radiance_cache: true,
                dynamic_lighting,
                rt_refine: dynamic_lighting,
                ..ShaderFeatures::NONE
            };
            look::with_shader_features(f, || {
                crate::radiance_cache::with_lumen_radiance_cache(true, || {
                    let (module, info) = validate(&source());
                    let entry = module.entry_points.iter().position(|p| p.name == "wi_gather").unwrap();
                    let used = |group, binding| {
                        module.global_variables.iter().any(|(id, var)| {
                            var.binding.as_ref().is_some_and(|b| (b.group, b.binding) == (group, binding))
                                && !info.get_entry_point(entry)[id].is_empty()
                        })
                    };
                    // The native interpolator fails closed without the tracing
                    // scene. Verify the live resource graph, including the TLAS.
                    let tlas = module.global_variables.iter().any(|(id, var)| {
                        matches!(module.types[var.ty].inner, wgpu::naga::TypeInner::AccelerationStructure { .. })
                            && !info.get_entry_point(entry)[id].is_empty()
                    });
                    assert!(tlas && used(2, 1) && used(2, 2) && used(2, 4));
                    for on in [false, true] {
                        let features = if on { FEAT_ALL | FEAT_WATER_GI } else { FEAT_ALL };
                        let common = water::common_source(
                            false,
                            ShaderBits { features, parts: eo_water::switches::ALL, debug: 0., optics: false },
                        );
                        let (draw, info) = validate(&water::draw_source(&common, &Default::default()));
                        for name in ["fs_copy", "fs_blend"] {
                            let i = draw.entry_points.iter().position(|p| p.name == name).unwrap();
                            let sampled = draw.global_variables.iter().any(|(id, var)| {
                                var.binding.as_ref().is_some_and(|b| (b.group, b.binding) == (0, 23))
                                    && !info.get_entry_point(i)[id].is_empty()
                            });
                            assert_eq!(sampled, on);
                        }
                    }
                })
            });
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn water_gi_metal_current_field_reaches_hdr_and_retires() {
        let Some(ctx) = crate::rt_scene::test_context() else { return };
        let mut options = look::LookOptions::default();
        options.lighting.rt_gi = true;
        options.radiance_cache = true;
        options.dynamic_lighting = true;
        options.ao = false;
        options.water_features |= FEAT_WATER_GI;
        let f = ShaderFeatures::of(&options, false, false, false);
        look::with_shader_features(f, || {
            crate::radiance_cache::with_lumen_radiance_cache(true, || {
                crate::rt_scene::with_test_ray_queries(|| render(&ctx, options))
            })
        });
    }

    #[cfg(target_os = "macos")]
    fn check_contract(ctx: &GpuContext, sampler: &wgpu::Sampler) {
        use wgpu::{BindGroupEntry as Entry, BindingResource as Resource, TextureUsages as Usage};

        let d = &ctx.device;
        let texture = |width, height, usage| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage,
                view_formats: &[],
            })
        };
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(contract().into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("check_water"),
            compilation_options: Default::default(),
            cache: None,
        });
        for side in [1, SIDE] {
            let field = texture(side, side, Usage::COPY_DST | Usage::TEXTURE_BINDING);
            let output = texture(32, 1, Usage::COPY_SRC | Usage::STORAGE_BINDING);
            let mut pixels = vec![[0x4400u16, 0x4000, 0x3c00, 0x3800]; (side * side) as usize]; // [4, 2, 1, 0.5]
            if side > 1 {
                pixels[((side + 1) * (side / 2) + 1) as usize] = [0; 4];
            }
            ctx.queue.write_texture(
                field.as_image_copy(),
                bytemuck::cast_slice(&pixels),
                wgpu::TexelCopyBufferLayout { bytes_per_row: Some(8 * side), ..Default::default() },
                field.size(),
            );
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    Entry { binding: 0, resource: Resource::Sampler(sampler) },
                    Entry { binding: 1, resource: Resource::TextureView(&output.create_view(&Default::default())) },
                    Entry { binding: 23, resource: Resource::TextureView(&field.create_view(&Default::default())) },
                ],
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.queue.submit([enc.finish()]);
            let values = read_field(ctx, &output).unwrap();
            let close = |i: usize, expected: [f32; 4]| {
                for (got, want) in values[i].into_iter().zip(expected) {
                    assert!((got - want).abs() < 0.005, "side {side} tap {i}: {got} vs {want}");
                }
            };
            close(3, [0., 0., 0.5, 1.]);
            if side == 1 {
                for i in 0..=2 {
                    close(i, [0.; 4])
                }
                close(4, [2.; 4]);
            } else {
                close(0, [4., 2., 1., 0.5]);
                close(1, [2., 1., 0.5, 0.25]);
                close(2, [0.25, 0.25, 0., 0.]);
                close(4, [5., 3., 2., 2.]);
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn render(ctx: &GpuContext, options: look::LookOptions) {
        use crate::{
            Renderer, Targets,
            camera::Camera,
            scene::{GpuObject, ObjectKind, Vertex},
        };
        use eo_water::field::{ShoreField, to_half_three};
        use glam::Vec3;

        let d = &ctx.device;
        let output = wgpu::TextureFormat::Rgba8UnormSrgb;
        let verts = [[-96., -8., -96.], [-96., -8., 96.], [96., -8., 96.], [96., -8., -96.]].map(|pos| Vertex {
            pos,
            normal: 0x7f00,
            color: 0xff808080,
        });
        let bed = GpuObject::new(ObjectKind::Terrain, [-96., -8.01, -96.], [96., -8., 96.], 0, 6, 0);
        let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[bed], output, 1).unwrap();
        r.look.set_options(d, look::LookOptions { sky: r.look.options.sky, ..options });
        r.look.set_time_of_day(12.);
        let data = eo_water::WaterData {
            field: ShoreField {
                origin: [-400.; 2],
                size: [800.; 2],
                width: 2,
                height: 2,
                half: [to_half_three(-400.), 0, to_half_three(400.), 0].repeat(2),
                range: [-400., 400.],
                beach_texels: 0,
                bake_ms: 0.,
            },
            field_from_cache: false,
            ms: 0.,
        };
        r.attach_water(ctx, &water::WaterInit { data: &data, extent: [-400., -400., 400., 400.] });
        let w = r.water.get().unwrap();
        check_contract(ctx, &w.clamp);
        w.set_time(3.5);
        w.set_always(true);
        let target = |width, format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let draw = |x, width| {
            let cam = Camera::new(Vec3::new(x, 4., 0.), 0., -0.9, width as f32 / 64.);
            let targets = Targets::new(d, width, 64, output, 1);
            let view = target(width, output).create_view(&Default::default());
            r.update(&ctx.queue, &cam);
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &view, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
            targets
        };
        for _ in 0..3 {
            draw(10., 96);
        }
        let targets = draw(10., 128);
        let report = w.water_gi_report(ctx).unwrap();
        eprintln!("water GI {report}");
        assert!(w.water_gi_active());
        assert_eq!(report["invalid"], 0);
        assert_eq!(report["valid_irradiance"], true);
        assert_eq!(
            report["positive_confidence"].as_u64().unwrap() + report["zero_confidence"].as_u64().unwrap(),
            u64::from(SIDE * SIDE)
        );
        assert!(report["lit"].as_u64().unwrap() > 0);
        assert!(report["zero_confidence"].as_u64().unwrap() > 0);

        // Replay the same indirect draw over identical black HDR inputs,
        // changing only the availability of the field. No history advance.
        let surface = || {
            let hdr = target(128, FORMAT);
            let mut enc = d.create_command_encoder(&Default::default());
            w.encode_draw(
                &mut enc,
                &r.look,
                &hdr.create_view(&Default::default()),
                &targets.depth,
                [&r.probe.cube_views[0], &r.probe.cube_views[1]],
                r.probe.front().0,
                None,
                None,
                |_| {},
            );
            ctx.queue.submit([enc.finish()]);
            read_field(ctx, &hdr).unwrap()
        };
        let on = surface();
        r.invalidate_lumen_region();
        assert!(!w.water_gi_active());
        assert_eq!(w.water_gi_report(ctx).unwrap()["valid_irradiance"], false);
        let off = surface();
        assert!(on.iter().chain(&off).flatten().all(|x| x.is_finite()));
        let changed = on.iter().zip(&off).filter(|(a, b)| a[..3] != b[..3]).count();
        eprintln!("water GI changed {changed} HDR pixels");
        assert!(changed > 0, "resolved irradiance did not reach the water draw");
        assert_eq!(off, surface(), "lost view retained stale irradiance");
        draw(10., 96);
        assert!(w.water_gi_active());
        draw(-280., 96);
        assert!(!w.water_gi_active(), "teleport inland reused the sea plane");
        draw(10., 96);
        assert!(w.water_gi_active());
        w.set_on(false);
        assert!(!w.water_gi_active());
    }
}
