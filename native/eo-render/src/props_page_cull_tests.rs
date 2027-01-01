//! The reach bound and the page test against the prop vertex stage itself, run
//! on the processor (wgsl_cpu).

use super::*;
use crate::wgsl_cpu::{Shader, V};
use wgpu::naga;

struct Rng(u32);

impl Rng {
    fn f(&mut self, a: f32, b: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        a + (b - a) * (self.0 as f32 / u32::MAX as f32)
    }
}

fn shader(source: &str) -> Shader {
    Shader::new(naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source))))
}

fn put(s: &Shader, of: &str, v: V, name: &str, to: V) -> V {
    let V::L(mut l) = v else { panic!("not a struct") };
    l[s.member(of, name)] = to;
    V::L(l)
}

/// Every heavy shadow caster of the whole library is bounded: a model whose
/// heaviest level holds over 1 % of all models' such triangles.
#[test]
fn every_heavy_caster_of_the_library_is_bounded() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let extras = crate::props_lib2::LibExtras { ez: Some(&ez), ..Default::default() };
    let lib = PropLibrary::cook_full(&paths.repo_root, &js, lens, &extras, crate::props_lib2::dome_standards(&ca).unwrap()).unwrap();
    let (bounds, _) = model_bounds(&lib).expect("one repeat count");
    let heaviest: Vec<u64> = lib
        .models
        .iter()
        .map(|m| {
            if m.cast[0] == 0 && m.cast[1] & 3 != 1 {
                return 0;
            }
            m.meshes.iter().filter_map(|&k| lib.meshes.get(k as usize)).map(|k| u64::from(k.count + k.cut_count) / 3).max().unwrap_or(0)
        })
        .collect();
    let total: u64 = heaviest.iter().sum();
    assert!(total > 0);
    let left: Vec<(usize, u64)> = heaviest.iter().enumerate().filter(|&(id, &t)| t * 100 > total && bounds[id].flags & CULLABLE == 0).map(|(id, &t)| (id, t)).collect();
    assert!(left.is_empty(), "heavy casters the page cull draws into every page (model, triangles of {total}): {left:?}");
}

#[test]
fn the_kernel_validates() {
    let source = source();
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
}

#[test]
fn vsm_unsafe_blade_strides_keep_c0_lists() {
    let mesh = |n| GpuPropMesh { pad: REPEATED_MESH | n, ..Default::default() };
    let cap = u64::from(crate::props::INSTANCE_CAPACITY);
    let last = (i32::MAX as u64 / (PAGES * cap)) as u32;
    assert!(u64::from(last + 1) * crate::props::VIEWS * cap <= i32::MAX as u64);
    assert_eq!(page_repeats(&[GpuPropMesh::default()]), Some(1));
    assert_eq!(page_repeats(&[mesh(last), mesh(last)]), Some(last));
    assert_eq!(page_repeats(&[mesh(last + 1)]), None);
    assert_eq!(page_repeats(&[mesh(0)]), None);
    assert_eq!(page_repeats(&[mesh(2), mesh(3)]), None);
}

/// As in the C0 prefix scan, a mixed mesh has two commands sharing a
/// visible range. The independently compacted lists give them different
/// slots. Repeated blades keep both instances even when one misses a page.
#[test]
#[ignore = "requires a native GPU"]
fn vsm_mixed_prop_draws_share_the_correct_visible_instances_gpu() {
    use wgpu::{BufferUsages as U, util::DeviceExt};
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
        .expect("requires a GPU adapter for prop page culling");
    let d = &ctx.device;
    let model = ModelBound { lo: [-0.1; 3], hi: [0.1; 3], wmax: 0., flags: CULLABLE };
    let cull = PageCull::new(d, (&[model], 3), 5, 8);
    let init = |usage, contents: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, usage, contents,
    });
    let mut matrices = [[0f32; 64]; 11];
    for (slot, x) in [(0usize, 0f32), (7, 4.)] {
        let vp = glam::Mat4::from_translation(glam::Vec3::new(-x, 0., 0.));
        matrices[3 + slot][..16].copy_from_slice(&vp.to_cols_array());
    }
    let views = init(U::UNIFORM, bytemuck::cast_slice(&matrices));
    let rows = [0f32, 4., 0., 4., 4., 0.].map(|x| {
        let mut row = [0u32; 12];
        row[0] = x.to_bits();
        row[4..7].fill(1f32.to_bits());
        row
    });
    let props = init(U::STORAGE, bytemuck::cast_slice(&rows));
    let mut source = [0u32; 16];
    source[8..14].copy_from_slice(&[0, 1, 2, 3, 4, 5]);
    let visible = init(U::STORAGE, bytemuck::cast_slice(&source));
    let mut lists = [[0u32; 5]; 20];
    // Opaque only, wood with repeated blades, wood with ordinary cutouts.
    lists[10..13].copy_from_slice(&[[3, 1, 10, 0, 8], [3, 2, 20, 1, 9], [3, 2, 40, 3, 12]]);
    // Repeated blades, cutout only, ordinary cutouts. Raw starts are not sorted.
    lists[15..18].copy_from_slice(&[[6, 6, 200, 1, 27], [3, 1, 300, 2, 11], [6, 2, 400, 3, 12]]);
    let input = init(U::STORAGE, bytemuck::cast_slice(&lists));
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 4 + cull.cmds.size() + cull.visible.size(),
        usage: U::COPY_DST | U::MAP_READ, mapped_at_creation: false,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    cull.encode(d, &ctx.queue, &mut enc, &props, &visible, &input, &views, 0x81);
    cull.copy_caster_classes(&mut enc, &read, 0);
    enc.copy_buffer_to_buffer(&cull.cmds, 0, &read, 4, cull.cmds.size());
    enc.copy_buffer_to_buffer(&cull.visible, 0, &read, 4 + cull.cmds.size(), cull.visible.size());
    ctx.queue.submit([enc.finish()]);
    let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
    assert_eq!(words[0], 0x81818181);
    let (cmds, ids) = words[1..].split_at(cull.cmds.size() as usize / 4);
    for (page, tree) in [(0usize, 5u32), (7, 4)] {
        let draw = |slot: usize, repeats: usize, expected: &[u32]| {
            let at = (page * 10 + slot) * 5;
            let cmd = &cmds[at..at + 5];
            let original = lists[10 + slot];
            assert_eq!((cmd[0], &cmd[2..4]), (original[0], &original[2..4]));
            assert_eq!(cmd[1] as usize, expected.len() * repeats);
            assert_eq!(cmd[4] as usize % repeats, 0);
            let start = cmd[4] as usize / repeats;
            assert_eq!(&ids[start..start + expected.len()], expected, "page {page} slot {slot}");
        };
        draw(0, 1, if page == 0 { &[0] } else { &[] });
        draw(1, 1, &[1, 2]);
        draw(5, 3, &[1, 2]);
        draw(6, 1, if page == 7 { &[3] } else { &[] });
        draw(2, 1, &[tree]);
        draw(7, 1, &[tree]);
    }
}

/// Two live page slots. Compare the masks with the actual output commands
/// as a cutout moves between pages, leaves both, and disappears from C0.
#[test]
#[ignore = "requires a native GPU"]
fn vsm_caster_classes_follow_indexed_cutout_commands_gpu() {
    use wgpu::{BufferUsages as U, util::DeviceExt};
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
        .expect("requires a GPU adapter for prop page culling");
    let d = &ctx.device;
    let model = ModelBound { lo: [-0.1; 3], hi: [0.1; 3], wmax: 0., flags: CULLABLE };
    let cull = PageCull::new(d, (&[model], 1), 1, 4);
    let init = |usage, contents: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, usage, contents,
    });
    let visible = init(U::STORAGE, bytemuck::cast_slice(&[0u32, 0, 0, 0, 0, 1, 0, 0]));
    let mut matrices = [[0f32; 64]; 11];
    for (slot, x) in [(0usize, 0f32), (3, 4.)] {
        let vp = glam::Mat4::from_translation(glam::Vec3::new(-x, 0., 0.));
        matrices[3 + slot][..16].copy_from_slice(&vp.to_cols_array());
    }
    let views = init(U::UNIFORM, bytemuck::cast_slice(&matrices));
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 4 + cull.cmds.size(), usage: U::COPY_DST | U::MAP_READ, mapped_at_creation: false,
    });
    for (x, instances, pages, cutout) in [
        (4f32, 1u32, 9u32, 8u32), (0., 1, 9, 1), (8., 1, 9, 0),
        (4., 0, 9, 0), (4., 1, 0, 0), (4., 1, 1, 0),
    ] {
        let mut rows = [[0u32; 12]; 2];
        for row in &mut rows { row[4..7].fill(1f32.to_bits()); }
        rows[1][0] = x.to_bits();
        let props = init(U::STORAGE, bytemuck::cast_slice(&rows));
        let lists = [[0u32; 5], [0; 5], [3, 1, 0, 0, 4], [3, instances, 0, 0, 5]];
        let input = init(U::STORAGE, bytemuck::cast_slice(&lists));
        let mut enc = d.create_command_encoder(&Default::default());
        cull.encode(d, &ctx.queue, &mut enc, &props, &visible, &input, &views, pages);
        cull.copy_caster_classes(&mut enc, &read, 0);
        enc.copy_buffer_to_buffer(&cull.cmds, 0, &read, 4, cull.cmds.size());
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let masks = words[0].to_le_bytes().map(u32::from);
        assert_eq!(masks, [pages & 1, cutout, pages, pages * instances], "cutout x={x} pages={pages}");
        for (i, cmd) in words[1..].chunks_exact(5).enumerate() {
            let live = cmd[0] != 0 && cmd[1] != 0;
            assert_eq!(live, masks[i % 2] & (1 << (i / 2)) != 0, "command {i} at x={x}");
        }
    }
}

/// A surveyed species as the library cooks it: its id, its box and sway as the
/// cull reads them, and every vertex (position, uv, wind word, leaf).
struct Surveyed {
    id: u32,
    lo: [f32; 3],
    hi: [f32; 3],
    wmax: f32,
    vertices: Vec<([f32; 3], [f32; 2], f32, bool)>,
}

/// Three species of the surveyed library, their own meshes through the library's
/// own packing: one with the plain sway weights, two with the -1 - bend of a
/// species with a transmission class.
fn surveyed() -> Vec<Surveyed> {
    use crate::props_lib2::{LibExtras, Out, SURVEY_BASE, survey_models};
    use eo_props::survey_models::SurveyModel;
    const BARK: u32 = 4;
    let real = eo_props::survey_models::models().expect("surveyed models");
    let three = [0, real.len() / 2, real.len() - 1].map(|k| {
        let m = &real[k];
        let class = if k == 0 { 0 } else { m.transmission_class.max(1) };
        SurveyModel { row: m.row, transmission_class: class, lods: m.lods.clone() }
    });
    let (mut v, mut i, mut meshes, mut models) = (vec![], vec![], vec![], vec![]);
    let mut out = Out {
        b: crate::props_lib::Builder::default(),
        v: &mut v,
        i: &mut i,
        meshes: &mut meshes,
        models: &mut models,
        materials: &mut vec![],
        layers: &mut vec![],
        sources: &mut vec![],
        missing: &mut vec![],
    };
    survey_models::append(&mut out, &LibExtras::default(), BARK, BARK + 1, None, &three, None::<std::iter::Empty<_>>, None).expect("cooked");
    drop(out);
    (0..3u32)
        .map(|k| {
            let id = SURVEY_BASE + k;
            let model = &models[id as usize];
            let VertexBox { lo, hi, wmax, .. } = vertex_box(model, &meshes, &i, &v, false).expect("no bud words");
            let vertices = model
                .meshes
                .iter()
                .filter_map(|&m| meshes.get(m as usize))
                .flat_map(|m| [(m.first, m.count), (m.cut_first, m.cut_count)].into_iter().flat_map(|(first, count)| i[first as usize..(first + count) as usize].iter().map(|&n| (i64::from(n) + i64::from(m.base_vertex)) as usize)))
                .map(|n| {
                    let p = &v[n];
                    (p.pos, p.uv.map(|u| f32::from(u) / 65535.0), f32::from_bits(p.pad), p.material != BARK)
                })
                .collect();
            Surveyed { id, lo, hi, wmax, vertices }
        })
        .collect()
}

/// Over random trees, vertices, winds, storms and clock times: no vertex the
/// vertex stage places lies farther from its pose than the bound, and no page it
/// lies on leaves the tree out. The bound's WGSL and Rust agree.
#[test]
fn no_vertex_leaves_the_reach_bound_and_no_page_with_a_vertex_drops_it() {
    // the pose below shapes crowns, whatever this process has set for the park's trees
    let types = crate::props::pr_types_src().replace("const PR_PARK_TREE_FORMS: bool = false;", "const PR_PARK_TREE_FORMS: bool = true;");
    assert!(types.contains("const PR_PARK_TREE_FORMS: bool = true;"));
    let mut stage = shader(&format!("{types}\n{}", crate::wgsl!("props_shadow.wgsl")));
    let kernel = shader(&source());
    let mut rng = Rng(0x6c07_8965);
    let arbor = crate::props_lib2::arbor_models::ARBOR_BASE;
    use crate::props_lib2::vegetation_models as veg;
    // street, palm, species, arbor; a coastal tree, a shrub, a meadow patch and a fork
    let models = [eo_props::Model::Tree as u32, eo_props::Model::Palm as u32, crate::props_lib2::TREE_BASE + 3, arbor + 17, veg::VEG_BASE + 13, veg::V_SHRUB, veg::V_MEADOW + 6, veg::V_FORK + 1, eo_props::Model::UtilityBox as u32, eo_props::Model::LampBanner as u32,
        crate::props_lib2::SURVEY_BASE, crate::props_lib2::SURVEY_BASE + 1, crate::props_lib2::SURVEY_BASE + 2];
    let trees = surveyed();
    assert!(trees.iter().any(|t| t.vertices.iter().any(|v| v.3 && v.2 <= -1.0)), "a bend of -1 - w is among them");
    let (mut worst_h, mut worst_v, mut on_page) = (0.0f32, 0.0f32, 0);
    for round in 0..6000 {
        let model = models[round % models.len()];
        let palm = model == eo_props::Model::Palm as u32;
        // a surveyed species: always the worst storm, at the largest scale
        let tree = trees.iter().find(|t| t.id == model);
        let weather = round % 3 != 0 || tree.is_some();
        let mode = 2 | if weather { 32 } else { 0 };
        let angle = rng.f(0.0, std::f32::consts::TAU);
        let wind = [angle.cos(), angle.sin(), if tree.is_some() { 2.5 } else { rng.f(0.0, 2.5) }, 0.0];
        let (ws, rain) = (if round % 7 == 0 { 1.0 } else { rng.f(0.0, 1.0) }, if round % 5 == 0 { rng.f(0.0, 1.0) } else { 0.0 });
        let (ws, rain) = if tree.is_some() { (1.0, 1.0) } else { (ws, rain) };
        let time = rng.f(0.0, 4000.0);

        let params = stage.zeros("PrParams");
        let params = put(&stage, "PrParams", params, "mode", V::L(vec![V::U(0), V::U(0), V::U(mode), V::U(0)]));
        let params = put(&stage, "PrParams", params, "wind", V::vec(&wind));
        let params = put(&stage, "PrParams", params, "wire", V::vec(&[0.0, 0.0, 0.0, ws]));
        let params = put(&stage, "PrParams", params, "lens", V::vec(&[0.0, 0.0, time, 0.0]));
        let params = put(&stage, "PrParams", params, "extra", V::L(vec![V::U(0), V::U((rain * 1000.0) as u32), V::U(u32::MAX), V::U(0)]));
        let rain = (rain * 1000.0) as u32 as f32 * 0.001;
        stage.store(&stage.global("pr"), params);

        let pos = [rng.f(-30.0, 30.0), rng.f(0.0, 5.0), rng.f(-30.0, 30.0)];
        let scale = [rng.f(0.5, 9.0), rng.f(0.5, 9.0), rng.f(0.5, 9.0)];
        let scale = if tree.is_some() { [9.0; 3] } else { scale };
        let yaw = rng.f(-7.0, 7.0);
        let instance = stage.zeros("PrInstance");
        let instance = put(&stage, "PrInstance", instance, "pos", V::vec(&pos));
        let instance = put(&stage, "PrInstance", instance, "yaw", V::F(yaw));
        let instance = put(&stage, "PrInstance", instance, "scale", V::vec(&scale));
        let instance = put(&stage, "PrInstance", instance, "model", V::U(model));
        let (flags, grows) = super::pose(model, true);
        let shaped = flags & SHAPE != 0 && round % 4 < 2;
        let variant = (rng.f(0.0, 255.0) as u32) | if shaped { 0x4000_0000 } else { 0 };
        let instance = put(&stage, "PrInstance", instance, "variant", V::U(variant));
        // two snorm16 of value / 4: gradient, lean or crown
        let word = [rng.f(-0.2, 0.2), rng.f(-0.2, 0.2)].map(|v| (v * 32767.0) as i16);
        let pad = u32::from(word[0] as u16) | u32::from(word[1] as u16) << 16;
        let instance = put(&stage, "PrInstance", instance, "pad", V::U(pad));
        let g = word.map(|v| 4.0 * f32::from(v) / 32767.0);
        // the thinning's scale, anywhere in its range (it reads the eye)
        let thin = grows.map_or(1.0, |top| rng.f(0.0, top));
        stage.stub("pr_veg_scale", V::F(thin));

        // a vertex of a model whose box is [-1, 1] x [0, 1.4] x [-1, 1]
        let (lo, hi) = tree.map_or(([-1.0, 0.0, -1.0], [1.0, 1.4, 1.0]), |t| (t.lo, t.hi));
        let p: [f32; 3] = std::array::from_fn(|k| if round % 11 == 0 { [hi[k], lo[k]][round % 2] } else { rng.f(lo[k], hi[k]) });
        let uv = [rng.f(0.0, 1.0), rng.f(0.0, 1.0)];
        let wmax = if palm { 1.3 } else { 1.0 };
        let leaf = round % 2 == 0;
        // a plain weight, or a survey card's -1 - bend
        let w = if leaf && round % 9 == 0 { -1.0 - rng.f(0.0, 1.0) } else if palm && weather { 0.0 } else { rng.f(0.0, 1.0) };
        // a surveyed tree gives its own vertex, its uv and its word
        let (p, uv, wmax, leaf, w) = match tree {
            Some(t) => {
                let v = t.vertices[(rng.f(0.0, 0.999) * t.vertices.len() as f32) as usize];
                (v.0, v.1, t.wmax, v.3, v.2)
            }
            None => (p, uv, wmax, leaf, w),
        };
        let world = stage.call("pr_world_leaf", vec![instance, V::vec(&p), V::vec(&uv), V::F(w), V::B(leaf)]).unwrap().floats();

        let gain = if palm { 1.32 } else { 1.0 };
        let [h, v] = reach(wmax, scale[1], gain, mode, wind, ws, rain);
        let shader_reach = kernel.call("pr_caster_reach", vec![V::F(wmax), V::F(scale[1]), V::F(gain), V::U(mode), V::vec(&wind), V::F(ws), V::F(rain)]).unwrap().floats();
        assert!((shader_reach[0] - h).abs() <= 1e-4 * h.max(1.0) && (shader_reach[1] - v).abs() <= 1e-4 * v.max(1.0), "{shader_reach:?} against {h} {v}");

        let (s, c) = yaw.sin_cos();
        // what the bound's pose covers: crown, scale and thinning, turn, then shear and lean
        let shaped_p = if shaped { [p[0] * (1.0 - g[0].abs()) + p[1] * g[1] * g[0], p[1], p[2]] } else { p };
        let local: [f32; 3] = std::array::from_fn(|k| shaped_p[k] * scale[k] * thin);
        let r = [local[0] * c + local[2] * s, local[1], -local[0] * s + local[2] * c];
        let shear = if flags & SHEAR != 0 { g } else { [0.0; 2] };
        let lean = if flags & LEAN != 0 && !shaped { g } else { [0.0; 2] };
        let posed = [pos[0] + r[0] + lean[0] * r[1], pos[1] + r[1] + shear[0] * r[0] + shear[1] * r[2], pos[2] + r[2] + lean[1] * r[1]];
        let moved = [(world[0] - posed[0]).hypot(world[2] - posed[2]), (world[1] - posed[1]).abs()];
        assert!(moved[0] <= h + 2e-3 && moved[1] <= v + 2e-3, "round {round} model {model} w {w} leaf {leaf}: moved {moved:?}, bound {h} {v}");
        if h > 0.5 {
            worst_h = worst_h.max(moved[0] / h);
        }
        if v > 0.2 {
            worst_v = worst_v.max(moved[1] / v);
        }

        // a page square in x and z round a point near the vertex: it must keep the tree
        let half = rng.f(3.0, 6.0);
        let centre = [world[0] + rng.f(-0.99, 0.99) * half, world[2] + rng.f(-0.99, 0.99) * half];
        let row_x = [1.0 / half, 0.0, 0.0, -centre[0] / half];
        let row_y = [0.0, 0.0, 1.0 / half, -centre[1] / half];
        on_page += 1;
        let (lo, hi) = match grows {
            Some(top) => (lo.map(|v: f32| (v * top).min(0.0)), hi.map(|v: f32| (v * top).max(0.0))),
            None => (lo, hi),
        };
        let crown = if shaped { g } else { [0.0; 2] };
        let keeps = kernel.call("pc_meets", vec![V::vec(&pos), V::F(yaw), V::vec(&scale), V::vec(&lo), V::vec(&hi), V::vec(&[h, v]), V::vec(&crown), V::vec(&shear), V::vec(&lean), V::vec(&row_x), V::vec(&row_y)]).unwrap();
        assert_eq!(keeps, V::B(true), "round {round}: a page with a vertex dropped the tree");
    }
    // and a page far from a tree does drop it
    let none = V::vec(&[0.0; 2]);
    let far = kernel.call("pc_meets", vec![V::vec(&[0.0; 3]), V::F(0.3), V::vec(&[2.0; 3]), V::vec(&[-1.0, 0.0, -1.0]), V::vec(&[1.0, 1.4, 1.0]), V::vec(&[1.0, 0.2]), none.clone(), none.clone(), none, V::vec(&[0.25, 0.0, 0.0, -10.0]), V::vec(&[0.0, 0.0, 0.25, 0.0])]).unwrap();
    assert_eq!(far, V::B(false));
    eprintln!("largest share of the bound reached: {worst_h:.2} across, {worst_v:.2} up; {on_page} pages");
}

/// The grove's test (CPU): over random plants, winds and storms, no vertex the
/// vertex stage places lies on a page that leaves its draw out.
#[test]
fn no_grove_draw_with_a_vertex_on_a_page_is_left_out_of_it() {
    use crate::props_lib::PropVertex;
    let mut stage = shader(&format!("{}\n{}", crate::props::pr_types_src(), crate::wgsl!("props_shadow.wgsl")));
    let mut rng = Rng(0x2545_f491);
    let (mut outside, mut on_page) = (0, 0);
    for round in 0..3000 {
        let weather = round % 3 != 0;
        let mode = 2 | if weather { 32 } else { 0 };
        let angle = rng.f(0.0, std::f32::consts::TAU);
        let wind = [angle.cos(), angle.sin(), rng.f(0.0, 2.5), 0.0];
        let (ws, rain) = (rng.f(0.0, 1.0), if round % 5 == 0 { rng.f(0.0, 1.0) } else { 0.0 });
        let extra = V::L(vec![V::U(0), V::U((rain * 1000.0) as u32), V::U(u32::MAX), V::U(0)]);
        let rain = (rain * 1000.0) as u32 as f32 * 0.001;
        let params = stage.zeros("PrParams");
        let params = put(&stage, "PrParams", params, "mode", V::L(vec![V::U(0), V::U(0), V::U(mode), V::U(0)]));
        let params = put(&stage, "PrParams", params, "wind", V::vec(&wind));
        let params = put(&stage, "PrParams", params, "wire", V::vec(&[0.0, 0.0, 0.0, ws]));
        let params = put(&stage, "PrParams", params, "lens", V::vec(&[0.0, 0.0, rng.f(0.0, 4000.0), 0.0]));
        let params = put(&stage, "PrParams", params, "extra", extra);
        stage.store(&stage.global("pr"), params);

        // a plant: a leaf vertex, and the slot's box over it and its wood
        let leaf = round % 2 == 0;
        let w = if leaf && round % 9 == 0 { -1.0 - rng.f(0.0, 1.0) } else { rng.f(0.0, 1.0) };
        let p: [f32; 3] = std::array::from_fn(|k| if k == 1 { rng.f(0.0, 4.0) } else { rng.f(-2.0, 2.0) });
        let vertex = |pos, w: f32| PropVertex { pos, pad: w.to_bits(), ..PropVertex::default() };
        let b = DrawBox::of(&[vertex([0.0; 3], 0.0), vertex(p, w)]).expect("plain sway");

        let at = [rng.f(-30.0, 30.0), rng.f(0.0, 5.0), rng.f(-30.0, 30.0)];
        let instance = stage.zeros("PrInstance");
        let instance = put(&stage, "PrInstance", instance, "pos", V::vec(&at));
        let instance = put(&stage, "PrInstance", instance, "scale", V::vec(&[1.0; 3]));
        let instance = put(&stage, "PrInstance", instance, "model", V::U(eo_props::Model::Tree as u32));
        let instance = put(&stage, "PrInstance", instance, "variant", V::U((rng.f(0.0, 255.0)) as u32));
        stage.stub("pr_veg_scale", V::F(1.0));
        let uv = [rng.f(0.0, 1.0), rng.f(0.0, 1.0)];
        let world = stage.call("pr_world_leaf", vec![instance, V::vec(&p), V::vec(&uv), V::F(w), V::B(leaf)]).unwrap().floats();

        let params = Params { wind, ws, rain, mode, ..Default::default() };
        // a page square in x and z (depth in y does not clip it), columns in order
        let page = |centre: [f32; 2], half: f32| {
            let mut view = [0.0f32; 16];
            view[0] = 1.0 / half;
            view[9] = 1.0 / half;
            view[12] = -centre[0] / half;
            view[13] = -centre[1] / half;
            PageTest::new(&view, params)
        };
        let half = rng.f(3.0, 6.0);
        let near = [world[0] + rng.f(-0.999, 0.999) * half, world[2] + rng.f(-0.999, 0.999) * half];
        assert!(page(near, half).meets(Some(b), at), "round {round}: a page with a vertex left the plant out");
        on_page += 1;
        let far = [world[0] + 100.0, world[2]];
        outside += u32::from(!page(far, half).meets(Some(b), at));
        assert!(page(far, half).meets(None, at), "an unknown box is drawn");
    }
    assert!(on_page == 3000 && outside > 2900, "{outside} left out of {on_page}");
    // a bud word and a fig tag are not bounded
    let tagged = |bits| DrawBox::of(&[PropVertex { pad: bits, ..PropVertex::default() }]);
    assert!(tagged((-7.0f32).to_bits()).is_none() && tagged(0x5c00_0001).is_none() && tagged(0.5f32.to_bits()).is_some());
}

/// The Brisbane box's botanical blades (`PR_BOX_MODEL`): bud words as the
/// library packs them, placed by the vertex stage. No vertex lies farther from
/// its bud's pose than the wind's reach and the model's blade lengths, and a page
/// it lies on keeps the tree. Buds, blades and words are made here; the
/// generator's own meshes need the botanical switches.
#[test]
fn no_brisbane_box_blade_leaves_its_reach_or_a_page_that_holds_it() {
    use crate::props_lib::{GpuPropMesh, GpuPropModel, PropVertex};
    let id = crate::props_lib2::SURVEY_BASE + 4;
    let types = crate::props::pr_types_src();
    let made = format!("const PR_BOX_MODEL: u32 = {}u;", crate::props::box_model());
    assert!(types.contains(&made), "the box's constant as the shader has it");
    let types = types.replace(&made, &format!("const PR_BOX_MODEL: u32 = {id}u;"));
    let mut stage = shader(&format!("{types}\n{}", crate::wgsl!("props_shadow.wgsl")));
    stage.stub("pr_veg_scale", V::F(1.0));
    let kernel = shader(&source());
    let mut rng = Rng(0x1b87_3593);
    let model = GpuPropModel { meshes: [0, u32::MAX, u32::MAX, u32::MAX], ..Default::default() };
    for round in 0..1500 {
        let level = round % 4;
        let bud = [rng.f(-3.0, 3.0), rng.f(4.0, 10.0), rng.f(-3.0, 3.0)];
        let delta: [f32; 3] = std::array::from_fn(|_| rng.f(-0.25, 0.25));
        let word = crate::props_lib2::survey_models::pack_bud(delta, level).expect("in range");
        let p: [f32; 3] = std::array::from_fn(|k| bud[k] + delta[k]);
        let vertex = PropVertex { pos: p, pad: word, ..PropVertex::default() };
        let meshes = [GpuPropMesh { first: 0, count: 3, ..Default::default() }];
        let b = vertex_box(&model, &meshes, &[0, 0, 0], &[vertex], true).expect("a budded model");
        assert!(vertex_box(&model, &meshes, &[0, 0, 0], &[vertex], false).is_none(), "a bud word elsewhere is not bounded");

        let angle = rng.f(0.0, std::f32::consts::TAU);
        let wind = [angle.cos(), angle.sin(), 2.5, 0.0];
        let (ws, rain) = (1.0, 1.0);
        let params = stage.zeros("PrParams");
        let params = put(&stage, "PrParams", params, "mode", V::L(vec![V::U(0), V::U(0), V::U(34), V::U(0)]));
        let params = put(&stage, "PrParams", params, "wind", V::vec(&wind));
        let params = put(&stage, "PrParams", params, "wire", V::vec(&[0.0, 0.0, 0.0, ws]));
        let params = put(&stage, "PrParams", params, "lens", V::vec(&[0.0, 0.0, rng.f(0.0, 4000.0), 0.0]));
        let params = put(&stage, "PrParams", params, "extra", V::L(vec![V::U(0), V::U(1000), V::U(u32::MAX), V::U(0)]));
        stage.store(&stage.global("pr"), params);
        let pos = [rng.f(-30.0, 30.0), rng.f(0.0, 5.0), rng.f(-30.0, 30.0)];
        let scale = [rng.f(0.3, 9.0), rng.f(0.3, 9.0), rng.f(0.3, 9.0)];
        let yaw = rng.f(-7.0, 7.0);
        let instance = stage.zeros("PrInstance");
        let instance = put(&stage, "PrInstance", instance, "pos", V::vec(&pos));
        let instance = put(&stage, "PrInstance", instance, "yaw", V::F(yaw));
        let instance = put(&stage, "PrInstance", instance, "scale", V::vec(&scale));
        let instance = put(&stage, "PrInstance", instance, "model", V::U(id));
        let instance = put(&stage, "PrInstance", instance, "variant", V::U(rng.f(0.0, 255.0) as u32));
        let uv = [rng.f(0.0, 1.0), rng.f(0.0, 1.0)];
        let world = stage.call("pr_world_leaf", vec![instance, V::vec(&p), V::vec(&uv), V::F(f32::from_bits(word)), V::B(true)]).unwrap().floats();

        let flags = (((b.blade[0] * 1000.0).ceil() as u32) << 8) | (((b.blade[1] * 1000.0).ceil() as u32) << 19);
        let off = kernel.call("pc_blade", vec![V::U(flags)]).unwrap().floats();
        assert!(off[0] >= b.blade[0] - 1e-6 && off[1] >= b.blade[1] - 1e-6, "rounded up: {off:?}");
        let [h, v] = reach(b.wmax, scale[1], 1.0, 34, wind, ws, rain);
        let (h, v) = (h + off[0], v + off[1]);
        // the stored bud as the box holds it, scaled and turned
        let centre: [f32; 3] = std::array::from_fn(|k| (b.lo[k] + b.hi[k]) * 0.5 * scale[k]);
        let (s, c) = yaw.sin_cos();
        let posed = [pos[0] + centre[0] * c + centre[2] * s, pos[1] + centre[1], pos[2] - centre[0] * s + centre[2] * c];
        let moved = [(world[0] - posed[0]).hypot(world[2] - posed[2]), (world[1] - posed[1]).abs()];
        assert!(moved[0] <= h + 2e-3 && moved[1] <= v + 2e-3, "round {round}: moved {moved:?}, bound {h} {v}");

        let half = rng.f(3.0, 6.0);
        let near = [world[0] + rng.f(-0.999, 0.999) * half, world[2] + rng.f(-0.999, 0.999) * half];
        let none = V::vec(&[0.0; 2]);
        let keeps = kernel.call("pc_meets", vec![V::vec(&pos), V::F(yaw), V::vec(&scale), V::vec(&b.lo), V::vec(&b.hi), V::vec(&[h, v]), none.clone(), none.clone(), none, V::vec(&[1.0 / half, 0.0, 0.0, -near[0] / half]), V::vec(&[0.0, 0.0, 1.0 / half, -near[1] / half])]).unwrap();
        assert_eq!(keeps, V::B(true), "round {round}: a page with a blade dropped the tree");
    }
}
