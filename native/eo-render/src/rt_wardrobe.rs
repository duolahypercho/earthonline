//! Original people's wardrobe in the quantized and current ray scenes.
//! Both paths share a compact atlas sample. The fourth instance lane is free
//! for people and represents every 24-bit wardrobe code exactly.

use super::{AgentVertex, Library};
use crate::rt_scene::RT_DYN_VTAG_PERSON;

// 8..=247 encode proxy finishes. 248..=250 are emissive, blades and grove wood.
const TOP: u8 = 251;
const BOTTOM: u8 = 252;
const SHOE: u8 = 253;

#[derive(Default)]
pub(crate) struct Wardrobe {
    models: Vec<bool>,
    meshes: Vec<bool>,
}

impl Wardrobe {
    pub(super) fn new(lib: &Library) -> Self {
        if !crate::pbr_pipeline::rt_wardrobe() {
            return Self::default();
        }
        Self::original(lib)
    }

    pub(crate) fn original(lib: &Library) -> Self {
        if lib.generator.is_none() || lib.meta.people_source != "original" {
            return Self::default();
        }
        // A fitted collection appends its own models to the same people pool.
        let count = lib.meta.metahuman_actor.as_ref().map_or(lib.meta.people_models.len(), |cast| cast.first_pool);
        let mut models = vec![false; lib.models.len()];
        let original = |id: u32| lib.models.get(id as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON)
            && !lib.meta.metahuman_actor.as_ref().is_some_and(|cast| cast.models.contains(&id));
        for &id in lib.meta.people_models.iter().take(count) {
            if original(id) {
                models[id as usize] = true;
            }
        }
        // Both live rigs clone player_model's mesh and use its original dye tiles.
        if models.get(lib.meta.player_model as usize) == Some(&true) {
            let live = lib.hero_locomotion.as_ref().map(|h| h.model)
                .or_else(|| lib.player_live_rig.as_ref().map(|r| r.model));
            if let Some(id) = live.filter(|&id| original(id)) {
                models[id as usize] = true;
            }
        }
        // Keep one vertex colour stream per mesh, even if different models share it.
        // The instance's code decides whether these tags can actually apply dye.
        let mut meshes = vec![false; lib.meshes.len()];
        for (m, &generated) in lib.models.iter().zip(&models) {
            if generated {
                for id in m.meshes {
                    if let Some(slot) = meshes.get_mut(id as usize) {
                        *slot = true;
                    }
                }
            }
        }
        Self { models, meshes }
    }

    pub(crate) fn contains(&self, model: u32) -> bool {
        self.models.get(model as usize).copied().unwrap_or(false)
    }

    pub(super) fn mesh_uses_tiles(&self, mesh: u32) -> bool {
        self.meshes.get(mesh as usize).copied().unwrap_or(false)
    }

    pub(super) fn color_flags(&self, color: u32, model: u32, portrait: Option<u32>) -> [f32; 4] {
        if self.contains(model) && portrait != Some(model) {
            return [1., 1., 1., (!color & 0x00ff_ffff) as f32];
        }
        let [r, g, b] = super::rt_person_tint(color, model, portrait);
        [r, g, b, 0.]
    }
}

/// Match WARDROBE_FRAGMENT's atlas region and dress_cloth's 2x2 subtiles.
/// UNORM16 crosses 1/4, 1/2 and 3/4 at 16384, 32768 and 49152 respectively.
pub(super) fn vertex_tag(lib: &Library, v: &AgentVertex, generated: bool) -> u8 {
    let [u, t] = v.uv;
    if !generated || eo_agents::vertex_role(v.tag) != eo_agents::M_ROLE_CLOTH || u < 32768 || t >= 32768 {
        return RT_DYN_VTAG_PERSON;
    }
    let Some(mat) = lib.materials.get((v.tag & 0xffff) as usize) else { return RT_DYN_VTAG_PERSON };
    if mat.flags & (eo_agents::M_ATLAS | eo_agents::M_PERSON_ROLE_MASK) != eo_agents::M_ATLAS || mat.layer < 0 {
        return RT_DYN_VTAG_PERSON;
    }
    if t >= 16384 { SHOE } else if u >= 49152 { BOTTOM } else { TOP }
}

// The inline vehicle reflection path and the generated raster path can share
// a module. Give the ray copy of the same dye functions a separate namespace.
fn shader() -> String {
    let (cloth, _) = crate::wgsl!("wardrobe.wgsl").split_once("fn skin_grain(").expect("wardrobe fabric section");
    let mut src = cloth.replace("CLOSET_", "RT_CLOSET_")
        .replace("cloth_line", "rt_cloth_line")
        .replace("dress_cloth", "rt_dress_cloth");
    src.push_str(&format!("\nconst RT_TOP: u32 = {TOP}u;\nconst RT_BOTTOM: u32 = {BOTTOM}u;\nconst RT_SHOE: u32 = {SHOE}u;\n"));
    src.push_str(r#"
fn rt_wardrobe_hit(base: vec3f, tint: vec3f, wardrobe: f32, tags: vec3u) -> vec3f {
    if (wardrobe == 0.) { return base * tint; }
    let tag = tags.x;
    if (tag < RT_TOP || tag > RT_SHOE || any(tags != vec3u(tag))) { return base; }
    let tile = vec2f(select(0.25, 0.75, tag == RT_BOTTOM), select(0.25, 0.75, tag == RT_SHOE));
    // A ray has no bind-space position. Keep the base dye of patterned
    // shirts using the neutral wash (3), never pin stripes to world space.
    let code = u32(wardrobe);
    let swatch = select(code, (code & 0xfffffu) | (3u << 20u), (code >> 20u) >= 7u);
    return rt_dress_cloth(base, swatch, tile, vec3f(0.), 17.);
}
"#);
    src
}

pub(crate) fn specialize(source: &mut String) {
    let shader = || super::city_wardrobe(shader(), eo_agents::people_variety::on());
    // Reuse the hit's existing three colour words. Mixed-role triangles
    // keep the undyed atlas sample across the entire seam.
    let old = "skin_cloth * inst_col";
    assert_eq!(source.matches(old).count(), 1, "expected one dynamic person hit");
    *source = source.replacen(old, "rt_wardrobe_hit(skin_cloth, inst_col, inst_flag, vec3u(vtag, person1 >> 24u, person2 >> 24u))", 1);
    source.push_str(&shader());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbr_pipeline::{BIT_RT_WARDROBE, with_mask};
    use eo_agents::{AgentMaterial, CLASS_CREATURE, CLASS_PERSON, GpuMesh, GpuModel, M_ATLAS,
        M_ROLE_CLOTH, M_ROLE_FACE_SKIN, M_ROLE_HAIR, NO_MESH, tag_with_role};

    fn library() -> Library {
        let mut lib = Library::default();
        lib.generator = Some(eo_agents::wardrobe::Generator::new(42));
        lib.meta.people_source = "original".into();
        lib.meta.people_models = vec![0];
        lib.materials.push(AgentMaterial { flags: M_ATLAS, layer: 0, base: [0.2; 4], ..Default::default() });
        lib.materials.push(AgentMaterial { flags: M_ATLAS | (M_ROLE_CLOTH << eo_agents::M_PERSON_ROLE_SHIFT),
            layer: 0, base: [0.2; 4], ..Default::default() });
        for (material, role, uv) in [
            (0, M_ROLE_FACE_SKIN, [41000, 8200]), (0, M_ROLE_HAIR, [41000, 8200]),
            (0, M_ROLE_CLOTH, [41000, 8200]), (0, M_ROLE_CLOTH, [49152, 0]),
            (0, M_ROLE_CLOTH, [41000, 16384]), (0, M_ROLE_CLOTH, [32767, 0]),
            (1, M_ROLE_CLOTH, [41000, 8200]), (0, M_ROLE_CLOTH, [41000, 32768]),
        ] {
            let n = lib.vertices.len() as u32;
            let pos = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
            for p in pos {
                lib.vertices.push(AgentVertex { tag: tag_with_role(material, 0, role), uv, pos: p, ..Default::default() });
            }
            lib.indices.extend([n, n + 1, n + 2]);
        }
        lib.meshes.push(GpuMesh { index_count: lib.indices.len() as u32, ..Default::default() });
        // Share the mesh with an authored model and an animal. The colour
        // stream stays deduplicated and only the generator supplies a code.
        for class in [CLASS_PERSON, CLASS_PERSON, CLASS_CREATURE] {
            lib.models.push(GpuModel { class, meshes: [0, 0, NO_MESH, NO_MESH], ..Default::default() });
        }
        lib
    }

    #[test]
    fn rt_wardrobe_keeps_generated_code_out_of_rgb() {
        let mut lib = library();
        let on = with_mask(BIT_RT_WARDROBE, || Wardrobe::new(&lib));
        let off = with_mask(0, || Wardrobe::new(&lib));
        for code in [0u32, 1, 0x800001, 0xffffff] {
            for fade in [0u32, 128, 255] {
                let color = (fade << 24) | (!code & 0xffffff);
                assert_eq!(on.color_flags(color, 0, None), [1., 1., 1., code as f32]);
                assert_eq!(on.color_flags(color, 0, Some(0)), [1., 1., 1., 0.]);
                for model in [1, 2, 999] {
                    assert_eq!(on.color_flags(color, model, None), off.color_flags(color, model, None));
                }
            }
        }
        let [r,g,b] = super::super::rt_person_tint(0xff010203, 0, None);
        assert_eq!(off.color_flags(0xff010203, 0, None), [r,g,b,0.]);
        lib.meta.people_source = "human-dna".into();
        assert!(!with_mask(BIT_RT_WARDROBE, || Wardrobe::new(&lib)).contains(0));
    }

    #[test]
    fn rt_wardrobe_tags_agree_for_all_baked_and_skinned_poses() {
        let lib = library();
        for mask in [0, BIT_RT_WARDROBE] {
            let colors = with_mask(mask, || Wardrobe::new(&lib));
            let (baked, _) = super::super::build_person_rt_library(&lib, &colors);
            let skin = super::super::build_skin_sources(&lib, &colors).unwrap();
            let expected = [RT_DYN_VTAG_PERSON, RT_DYN_VTAG_PERSON, TOP, BOTTOM, SHOE,
                RT_DYN_VTAG_PERSON, RT_DYN_VTAG_PERSON, RT_DYN_VTAG_PERSON];
            let tag = |model: u32, i: usize| if mask != 0 && model == 0 { expected[i/3] } else { RT_DYN_VTAG_PERSON };
            let baked = baked.unwrap();
            assert_eq!(baked.models.len(), 10);
            for m in baked.models {
                let model = m.model_id / crate::rt_scene::RT_PERSON_POSES;
                for (i, v) in m.vertices.iter().enumerate() {
                    assert_eq!(v.color.to_le_bytes()[3], tag(model, i));
                }
            }
            assert_eq!(skin.colors.len(), lib.vertices.len());
            for model in 0..3 {
                for lod in 0..2 {
                    let key = skin.keys[&(model, lod)];
                    for i in 0..lib.vertices.len() {
                        assert_eq!(skin.colors[key.col_off as usize + i].to_le_bytes()[3], tag(0, i));
                    }
                }
            }
        }
    }

    #[test]
    fn rt_wardrobe_scene_permutations() {
        use crate::look::{ShaderFeatures, with_shader_features};
        with_mask(BIT_RT_WARDROBE, || {
            for f in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
                with_shader_features(f, || {
                    for src in [crate::rt_gi::shader_source(), crate::rt_reflect::shader_source()] {
                        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(),
                            wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap();
                    }
                })
            }
        });
    }

    #[test]
    fn rt_wardrobe_gpu_matches_raster_dyes_and_untinted_seams() {
        let raster = crate::wgsl!("wardrobe.wgsl").split_once("fn skin_grain(").unwrap().0;
        let mut src = shader();
        src.push_str(raster);
        src.push_str(r#"
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let base = vec3f(0.28,0.17,0.44);
    let tag = array<u32,6>(7u,RT_TOP,RT_BOTTOM,RT_SHOE,RT_TOP,RT_SHOE)[id.x];
    let code = array<u32,5>(0u,1u,0x6fbf88u,0x8e4324u,0xffffffu)[id.y];
    let mixed = id.x == 4u;
    let authored = id.x == 5u;
    let tags = vec3u(tag,tag,select(tag, 7u, mixed));
    let tint = select(vec3f(1.), vec3f(.35,.61,.24), authored);
    let actual = rt_wardrobe_hit(base, tint, select(f32(code),0.,authored),tags);
    var expected = base * tint;
    if (id.x >= 1u && id.x <= 3u && code != 0u) {
        let uv = array<vec2f,3>(vec2f(.1,.1),vec2f(.9,.1),vec2f(.4,.8))[id.x-1u];
        let plain = select(code,0x300000u | (code & 0xfffffu),id.y >= 3u);
        expected = dress_cloth(base,plain,uv,vec3f(0.),24.);
    }
    let i = 2u*(id.y*6u + id.x);
    meter[i] = vec4f(actual,1.);
    meter[i+1u] = vec4f(expected,1.);
}
"#);
        crate::cache_visibility_test::validate(&src);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 6, 5) else {
            eprintln!("rt_wardrobe GPU swatches unavailable without an adapter");
            return;
        };
        for (index, row) in rows.iter().enumerate() {
            for c in 0..3 {
                assert!((row[c] - row[c+4]).abs() < 1e-5, "sample {index} {row:?}");
            }
        }
        assert_ne!(rows[7][..3], rows[6][..3]);
    }

    #[test]
    fn rt_wardrobe_car_and_city_inline_ray_permutations() {
        use super::super::{agents_city_source, car_rt_source, car_wgsl, draw_source,
            people_shading_wgsl, rail_variant};
        use crate::look::{self, ShaderFeatures, with_shader_features};
        for mask in [0, BIT_RT_WARDROBE] {
            with_mask(mask, || {
                for rich in [false, true] {
                    let f = ShaderFeatures {
                        car_materials: true, car_reflections: true, car_finish: true,
                        glass_rt: true, rt_reflect: true, rt_refine: rich,
                        unified_reflect: true, interior_volumes: rich, interior_pbr: rich,
                        surface_lighting: rich, physical_materials: rich,
                        ..ShaderFeatures::NONE
                    };
                    with_shader_features(f, || {
                        for generated in [false, true] {
                            let cars = [
                                agents_city_source(),
                                people_shading_wgsl(),
                                car_wgsl(),
                                crate::wgsl!("agents_types.wgsl").to_string(),
                                crate::wgsl!("agents_common.wgsl").to_string(),
                                rail_variant(draw_source(generated), true),
                                look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                            ].join("\n").replacen("const AG_PIPE: u32 = 0u;",
                                "const AG_PIPE: u32 = 1u;", 1);
                            let source = car_rt_source(&cars).expect("car trace splice");
                            assert_eq!(source.contains("fn rt_wardrobe_hit("), mask != 0);
                            crate::cache_visibility_test::validate(&source);
                        }
                        let source = look::city_shader_source_blend_rt(
                            &crate::rt_scene::city_blend_trace_wgsl(2));
                        assert_eq!(source.contains("fn rt_wardrobe_hit("), mask != 0);
                        crate::cache_visibility_test::validate(&source);
                    });
                }
            });
        }
    }

    /// Give each source triangle a separate ray lane, including a mixed
    /// clothing/skin seam. A walking frame moves the joints half a metre
    /// toward the ray origin, so the current GPU pose cannot be a frozen BLAS.
    fn ray_library() -> Library {
        let mut lib = library();
        let cloth = lib.vertices[6];
        lib.vertices[15].tag = cloth.tag;
        lib.vertices[15].uv = cloth.uv;
        for (i, triangle) in lib.vertices.chunks_exact_mut(3).enumerate() {
            let x = i as f32 * 0.225 - 0.8;
            for (v, pos) in triangle.iter_mut().zip([
                [x, 1., 0.], [x + 0.18, 1., 0.], [x, 1.18, 0.],
            ]) {
                v.pos = pos;
                v.normal = [0, 0, 127, 0];
                v.weights = [255, 0, 0, 0];
            }
        }
        let mut atlas = eo_agents::people::Atlas { res: 4, ..Default::default() };
        atlas.maps = [
            [150u8, 120, 178, 255].repeat(16),
            [128u8, 128, 255, 255].repeat(16),
            [255u8, 160, 0, 255].repeat(16),
        ];
        lib.atlases.push(atlas);
        lib.meta.atlas_res = 4;
        lib.meta.clip_frames = [2, 1, 1, 1];
        lib.meta.clip_base = [0, 2, 3, 4];
        for frame in 0..5 {
            lib.bones.extend([
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 1., if frame == 1 { 0.5 } else { 0. }],
            ]);
        }
        lib.meshes[0].pad = [0, 1, 0];
        for model in &mut lib.models {
            model.radius = 1.5;
            model.center = [0., 1., 0.];
            model.joints = 1;
        }
        lib
    }

    #[test]
    fn rt_wardrobe_gpu_actual_hits_on_baked_and_current_skin() {
        use crate::{GpuContext, Renderer, camera::Camera, look::{ShaderFeatures, with_shader_features},
            rt_match, rt_scene, scene::{GpuObject, ObjectKind, Vertex}};
        use glam::Vec3;
        use wgpu::BufferUsages as U;
        let Some(ctx) = rt_scene::test_context() else { return };
        let features = ShaderFeatures { rt_reflect: true, ..ShaderFeatures::NONE };
        with_shader_features(features, || {
            rt_match::with_enabled(true, || {
                rt_scene::with_test_ray_queries(|| {
                    with_mask(BIT_RT_WARDROBE, || exercise(&ctx));
                });
            });
        });

        fn exercise(ctx: &GpuContext) {
            let lib = ray_library();
            let verts = [
                [-10., -1., -10.], [-10., -1., 10.], [10., -1., 10.], [10., -1., -10.],
            ].map(|pos| Vertex { pos, normal: 0x0000_7f00, color: 0xff808080 });
            let terrain = GpuObject::new(ObjectKind::Terrain,
                [-10., -1.01, -10.], [10., -1., 10.], 0, 6, 0);
            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0],
                &[terrain], format, 1).unwrap();
            r.attach_agents(ctx, &lib).unwrap();
            let scene = r.rt_scene().expect("traced scene");
            let gpu = r.agents.get().unwrap();
            assert!(scene.stats().skin_slots >= 3, "expected current skin capacity");
            scene.set_dyn_tlas_min_gap(1);
            let eye = Vec3::new(2.5, 1.8, 3.);
            let cam = Camera::new(eye, 0., 0., 16. / 9.);

            // Trace separated copies: dyed, zero-code neutral, ordinary
            // authored tint. Check person flag, distance and final albedo.
            let raster = crate::wgsl!("wardrobe.wgsl").split_once("fn skin_grain(").unwrap().0;
            let probe = r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let tile = id.x;
    let person = id.y;
    let x = f32(tile) * 0.225 - 0.8 + 0.06 + f32(person) * 2.5;
    let h = rt_hit(vec3f(x, 1.06, 3.), vec3f(0., 0., -1.), 0.01, 7.);
    let base = rt_srgb(vec3f(150., 120., 178.) / 255.);
    var expected = base;
    if (person == 2u) {
        expected *= rt_srgb(vec3f(160., 200., 128.) / 255.);
    } else if (person == 0u && tile >= 2u && tile <= 4u) {
        let uv = array(vec2f(.1,.1), vec2f(.9,.1), vec2f(.4,.8))[tile - 2u];
        expected = dress_cloth(base, 0x6fbf88u, uv, vec3f(0.), 24.);
    }
    let at = 2u * (8u * person + tile);
    result[at] = vec4f(h.albedo, select(-1., h.t, h.hit && (h.flags & RT_HF_PERSON) != 0u));
    result[at+1u] = vec4f(clamp(expected, vec3f(.015), vec3f(.90)), 1.);
}
"#;
            let src = rt_scene::module_source(&format!("{raster}\n{probe}"));
            crate::cache_visibility_test::validate(&src);
            let d = &ctx.device;
            let alloc = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size, usage, mapped_at_creation: false,
            });
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None, source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false, min_binding_size: None },
                }],
            });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)], immediate_size: 0,
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: Some(&layout), module: &module, entry_point: Some("probe"),
                compilation_options: Default::default(), cache: None,
            });
            const BYTES: u64 = 3 * 8 * 2 * 16;
            let output = alloc(BYTES, U::STORAGE | U::COPY_SRC);
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() }],
            });
            let mut agents = [
                eo_agents::GpuAgent { model: 0, color: 0xff904077, ..Default::default() },
                eo_agents::GpuAgent { model: 0, color: 0xffffffff, ..Default::default() },
                eo_agents::GpuAgent { model: 1, color: 0xff80c8a0, ..Default::default() },
            ];
            for (i, a) in agents.iter_mut().enumerate() {
                a.pos = [i as f32 * 2.5, 0., 0.];
                a.rot = [0., 0., 0., 1.];
                a.scale = 1.;
                a.clip = eo_agents::CLIP_IDLE;
            }
            // Only the walk phase changes between live frames. The two
            // keys translate Z by 0 and 0.5 m. The interpolated pose must
            // miss both the baked distance and the previous live distance.
            for (phase, distance) in [(None, 3.), (Some(0.5), 2.5), (Some(0.25), 2.75), (Some(0.), 3.)] {
                let live = phase.is_some();
                if let Some(phase) = phase {
                    for a in &mut agents {
                        a.speed = 1.;
                        a.anim = phase;
                    }
                }
                assert_eq!(gpu.upload(&ctx.queue, &agents), agents.len());
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                if live {
                    scene.skin_people(&mut enc, gpu, eye, None);
                } else {
                    scene.sync_people_from(gpu, eye);
                }
                scene.update(&mut enc, eye);
                assert!(scene.live());
                let stats = scene.stats();
                assert_eq!(stats.skin_people, if live { 3 } else { 0 });
                assert_eq!(stats.dyn_people, if live { 0 } else { 3 });
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, scene.bind_group(), &[]);
                    pass.set_bind_group(1, &group, &[]);
                    pass.dispatch_workgroups(8, 3, 1);
                }
                let staging = alloc(BYTES, U::MAP_READ | U::COPY_DST);
                enc.copy_buffer_to_buffer(&output, 0, &staging, 0, BYTES);
                ctx.queue.submit([enc.finish()]);
                let got = crate::read_mapped(ctx, &staging).unwrap();
                let rows: [[f32; 8]; 24] = bytemuck::pod_read_unaligned(&got);
                for (i, row) in rows.iter().enumerate() {
                    assert!((row[3] - distance).abs() < 0.002, "ray {i}, phase={phase:?}, expected {distance}: {row:?}");
                    for c in 0..3 {
                        assert!((row[c] - row[c+4]).abs() < 0.0005,
                            "person/cloth albedo {i}, live={live}: {row:?}");
                    }
                }
                for i in 2..=4 {
                    let difference: f32 = (0..3).map(|c| (rows[i][c] - rows[i+8][c]).abs()).sum();
                    assert!(difference > 0.03, "undistinguished clothing lane {i}");
                }
            }
        }
    }
}
