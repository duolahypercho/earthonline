//! `--glass-by-material` against the cull's list: the commands, then the picture.
use super::*;
use crate::camera::Camera;
use crate::city_bins::gpu_tests::{City, SIZE, frame, hold};
use crate::look::ShaderFeatures;
use crate::{GpuContext, Renderer, RendererInit, read_mapped};
use glam::Vec3;
use std::time::{Duration, Instant};

const COLOUR: u32 = 0;
const PANE: u32 = 1;
const THIN: u32 = 2;
const GLOW: u32 = 3;
const SHEET: u32 = 4;

fn materials() -> Vec<GpuMaterial> {
    let pane = GpuMaterial { base: [0.5, 0.65, 0.7, 0.25], params: [0.08, 0.0, 0.0, 0.0], flags: HAS, ..GpuMaterial::vertex_colour() };
    vec![
        GpuMaterial::vertex_colour(),
        pane,
        GpuMaterial { flags: HAS | F_THIN_GLASS, thin_absorption: 0.12, ..pane },
        GpuMaterial { emissive: [0.4, 0.2, 0.1, 0.0], ..pane },
        GpuMaterial { base: [0.8, 0.3, 0.2, 0.5], params: [0.6, 0.0, 0.0, 0.0], flags: F_BLEND, ..pane },
    ]
}

/// Walls, then 40 panes one behind the other and beside each other, plain ones between others, and behind the
/// first eye 16 in a row, none of which hides another.
fn city() -> (City, u32) {
    let mut c = City::default();
    c.add(ObjectKind::Terrain, COLOUR, &[([-200.0, -1.0, -200.0], [200.0, 0.0, 200.0], 0xff80_8080)]);
    for k in 0..6 {
        let x = k as f32 * 2.2 - 6.0;
        c.add(ObjectKind::Building, COLOUR, &[([x, 0.0, -30.0], [x + 1.6, 3.0 + k as f32, -29.0], 0xff40_60a0 + k * 0x0010_0803)]);
    }
    let first = c.objects.len() as u32;
    for k in 0..56u32 {
        let material = [PANE, PANE, THIN, GLOW, PANE, SHEET, PANE, PANE][k as usize % 8];
        let kind = [ObjectKind::Model, ObjectKind::Landmark, ObjectKind::LandmarkNoShadow][k as usize % 3];
        // farthest first and nearest first by turns, so the table's order is neither
        let (z, x, wide) = if k < 40 {
            (-4.0 - (k * 7 % 40) as f32 * 0.55, (k % 5) as f32 * 1.1 - 3.2, 2.4)
        } else {
            (26.0, (k - 40) as f32 * 2.2 - 17.4, 1.8)
        };
        c.add(kind, material, &[([x, 0.2, z], [x + wide, 2.6, z + 0.02], 0xffd0_e0e0)]).kind |= BLEND_BIT;
    }
    (c, first)
}

fn words(ctx: &GpuContext, from: &wgpu::Buffer, offset: u64, bytes: u64) -> Vec<u32> {
    let to = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: Usage::MAP_READ | Usage::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(from, offset, &to, 0, bytes);
    ctx.queue.submit([enc.finish()]);
    bytemuck::pod_collect_to_vec(&read_mapped(ctx, &to).unwrap()[..])
}

fn set(on: bool) {
    crate::lab::set_toggles(Some([("glass_by_material".to_string(), u32::from(on).to_string())].into()));
}

fn number(r: &Renderer, key: &str) -> u64 {
    r.glass_runs_status()[key].as_u64().unwrap_or_else(|| panic!("{key}: {}", r.glass_runs_status()))
}

/// The list's commands by object, and each place's.
fn commands(ctx: &GpuContext, r: &Renderer) -> (Vec<[u32; 5]>, Vec<[u32; 5]>, u32) {
    let g = r.glass_runs.as_ref().unwrap();
    let count = words(ctx, &r.counter_buf, 4, 4)[0];
    let list = words(ctx, &r.draw_buf, u64::from(r.object_count) * DRAW_ARGS_BYTES, u64::from(count.max(1)) * DRAW_ARGS_BYTES);
    let places = g.panes.lock().unwrap().places.len() as u64;
    let own = words(ctx, &g.commands, 0, (places + 1) * DRAW_ARGS_BYTES);
    let split = |w: &[u32]| w.chunks(5).map(|c| c.try_into().unwrap()).collect::<Vec<[u32; 5]>>();
    let own = split(&own);
    (split(&list)[..count as usize].to_vec(), own[1..].to_vec(), own[0][0])
}

// A cold asynchronous build can otherwise draw the ordinary cull list
// for the entire short camera sequence. Only test code waits on the build.
impl Renderer {
    pub(crate) fn await_glass_runs(&self) {
        let glass = self.glass_runs.as_ref().expect("ordered pane commands required");
        let mut state = glass.plain.lock().unwrap();
        if let Shader::Building(rx) = &*state {
            let pipeline = rx.recv_timeout(Duration::from_secs(300)).unwrap().unwrap();
            *state = Shader::Built(pipeline);
        }
        assert!(matches!(*state, Shader::Built(_)));
    }

    pub(crate) fn check_clustered_glass_warmup(
        &self, ctx: &GpuContext, order: &[u32], draw: impl Fn(),
    ) {
        let g = self.glass_runs.as_ref().unwrap();
        let (_tx, rx) = mpsc::channel();
        let built = std::mem::replace(&mut *g.plain.lock().unwrap(), Shader::Building(rx));
        // Hold the specialized pipeline pending. The first command read waits
        // for submission, so the next draw can retire its bounded sample.
        for _ in 0..2 {
            draw();
            assert_eq!(self.submitted_glass_order(ctx), order);
        }
        let state = &self.glass_runs_status()["clustered"];
        assert_eq!(state["owner"], "ordered_general");
        let sample = &state["commands"];
        assert_eq!(sample["listed"], order.len());
        assert_eq!(sample["placed"], order.len());
        assert_eq!(sample["duplicate_places"], 0);
        assert_eq!(sample["unplaced"], 0);
        let (list, _, _) = commands(ctx, self);
        let triangles: u32 = list.iter().map(|c| c[0] / 3 * c[1]).sum();
        assert!(triangles > 0);
        assert_eq!(sample["triangles"], triangles);
        *g.plain.lock().unwrap() = built;
        set(false);
        draw();
        let fallback = &self.glass_runs_status()["clustered"];
        assert_eq!(fallback["owner"], "cull_list");
        assert!(fallback["commands"].is_null());
        set(true);
        draw();
        assert_eq!(self.submitted_glass_order(ctx), order);
        assert_eq!(self.glass_runs_status()["clustered"]["owner"], "ordered_material");
    }

    pub(crate) fn submitted_glass_order(&self, ctx: &GpuContext) -> Vec<u32> {
        assert!(number(self, "frames") > 0);
        let (list, ordered, lost) = commands(ctx, self);
        assert_eq!(lost, 0, "unplaced pane commands");
        let ids: Vec<_> = ordered.iter().filter(|c| c[0] != 0 && c[1] != 0).map(|c| c[4]).collect();
        assert_eq!(list.len(), ids.len());
        ids
    }
}

/// How many colour values differ, and the farthest by the larger one's part.
fn off(a: &[u8], b: &[u8]) -> (usize, f32) {
    let value = |c: &[u8]| crate::ambient_bake::f16_value(u16::from_le_bytes([c[0], c[1]]));
    a.chunks(2).zip(b.chunks(2)).filter(|(x, y)| x != y).fold((0, 0.0f32), |(n, most), (x, y)| {
        let (x, y) = (value(x), value(y));
        (n + 1, most.max((x - y).abs() / x.abs().max(y.abs()).max(1e-3)))
    })
}

/// Each pane's place in the last order, by its object.
fn places(g: &GlassRuns) -> std::collections::HashMap<u32, usize> {
    g.panes.lock().unwrap().ranked.iter().enumerate().map(|(place, &(_, o))| (o, place)).collect()
}

#[test]
#[ignore = "builds the glass's shaders on a ray-query GPU; run it alone"]
fn the_glass_by_material_draws_the_lists_picture_gpu() {
    let _toggles = crate::lab::test_toggles();
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let (c, first) = city();
    let materials = materials();
    crate::lab::keep_builders(true);
    ASKED.set(Some(true));
    let features = ShaderFeatures { glass_rt: true, rt_gi: true, rt_reflect: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: first,
        }).unwrap();
        r.set_occlusion(true);
        r.look.set_time_of_day(13.0);
        let g = r.glass_runs.as_ref().expect("the renderer has no runs");
        let view = |eye: [f32; 3], yaw, pitch| Camera::new(Vec3::from(eye), yaw, pitch, SIZE.0 as f32 / SIZE.1 as f32);
        // (in the last one the order of the panes cannot show)
        let views = [
            ("along the panes", view([0.3, 1.6, 0.0], 0.0, 0.0), false),
            ("across them", view([-7.0, 1.4, -9.0], 1.2, 0.0), false),
            ("between them", view([0.3, 1.5, -12.0], 0.1, 0.0), false),
            ("side by side", view([0.3, 1.6, 0.0], std::f32::consts::PI, 0.0), true),
        ];
        set(true);
        let start = Instant::now();
        while g.plain().is_none() {
            assert!(start.elapsed() < Duration::from_secs(300) && !matches!(*g.plain.lock().unwrap(), Shader::Failed), "{}", r.glass_runs_status());
            std::thread::sleep(Duration::from_millis(50));
        }
        let own = g.plain().unwrap();
        let mut compared = 0;
        for (name, cam, apart) in views {
            frame(&ctx, &r, &cam, 8);
            hold(&r, true);
            frame(&ctx, &r, &cam, 8);
            // the general shader in the plain one's place (the same bits if the order is the same), then the plain one
            let mut general = vec![];
            for (shader, pipeline) in [("general", &g.general), ("plain", &own)] {
                *g.plain.lock().unwrap() = Shader::Built(pipeline.clone());
                let mut runs = [vec![], vec![]];
                let mut ordered = true;
                for on in [false, true, true, false] {
                    set(on);
                    let before = number(&r, "frames");
                    runs[usize::from(on)].push(frame(&ctx, &r, &cam, 8).swap_remove(1).0);
                    assert_eq!(number(&r, "frames") > before, on, "{name}: the runs drew the glass, or did not, against the toggle");
                    if on {
                        let (list, own, lost) = commands(&ctx, &r);
                        assert_eq!(lost, 0, "{name}: panes without a place");
                        let mut wanted = vec![[0; 5]; own.len()];
                        let places = places(g);
                        list.iter().for_each(|c| wanted[places[&c[4]]] = *c);
                        assert_eq!(own, wanted, "{name}: a command is not in its object's place");
                    }
                    let list = commands(&ctx, &r).0;
                    assert!(list.len() >= 10, "{name}: {} panes in view", list.len());
                    let places = places(g);
                    ordered &= list.windows(2).all(|w| places[&w[0][4]] < places[&w[1][4]]);
                }
                let s = r.glass_runs_status();
                let [list, own] = &runs;
                let repeats = [off(&list[0], &list[1]).0, off(&own[0], &own[1]).0];
                let (n, most) = off(&list[0], &own[0]);
                println!("{name}, {shader}: {n} values differ, by {most:.5} at most; between equal runs {repeats:?}; list back to front: {ordered}; {s}");
                assert!(number(&r, "with_the_plain_shader") >= 10 && number(&r, "calls") > 3, "{s}");
                // (the runs keep one order, whatever the list's was)
                assert_eq!(repeats[1], 0, "{name}, {shader}: two frames by the runs differ");
                if shader == "general" {
                    general = own[0].clone();
                } else {
                    let (n, most) = off(&general, &own[0]);
                    println!("{name}: {n} values differ between the general and the plain shader, by {most:.5} at most");
                    assert!(most < 0.02 && n < general.len() / 40, "{name}: {n} values, {most}");
                }
                if ordered || apart {
                    compared += 1;
                    assert_eq!(repeats, [0; 2], "{name}");
                    assert!(if shader == "general" { n == 0 } else { most < 0.02 && n < list[0].len() / 40 }, "{name}, {shader}: {n} values, {most}");
                }
            }
            hold(&r, false);
        }
        assert!(compared >= 2, "the runs were compared with the list {compared} times");
    }));
    ASKED.set(None);
    crate::lab::set_toggles(None);
    crate::lab::keep_builders(false);
}

/// A glass door in front of a shelf of bottles, seen through the door and from behind the shelf:
/// the frame's own order gives the picture of the order given by hand, and the other order
/// another picture.
#[test]
#[ignore = "requires a ray-query GPU: builds the glass's shaders; run it alone"]
fn the_pane_in_front_is_drawn_last_gpu() {
    let _toggles = crate::lab::test_toggles();
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let materials = materials();
    let mut c = City::default();
    c.add(ObjectKind::Terrain, COLOUR, &[([-200.0, -1.0, -200.0], [200.0, 0.0, 200.0], 0xff80_8080)]);
    let first = c.objects.len() as u32;
    // the door first in the table, so the table's order is wrong from the front
    c.add(ObjectKind::Model, PANE, &[([-1.5, 0.2, -3.0], [1.5, 2.6, -2.98], 0xffd0_e0e0)]).kind |= BLEND_BIT;
    for k in 0..7u32 {
        let x = k as f32 * 0.35 - 1.1;
        c.add(ObjectKind::Model, GLOW, &[([x, 0.9, -3.6], [x + 0.2, 1.8, -3.4], 0xff30_c060)]).kind |= BLEND_BIT;
    }
    crate::lab::keep_builders(true);
    ASKED.set(Some(true));
    let features = ShaderFeatures { glass_rt: true, rt_gi: true, rt_reflect: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: first,
        }).unwrap();
        r.set_occlusion(true);
        r.look.set_time_of_day(13.0);
        let g = r.glass_runs.as_ref().expect("the renderer has no runs");
        set(true);
        let start = Instant::now();
        while g.plain().is_none() {
            assert!(start.elapsed() < Duration::from_secs(300) && !matches!(*g.plain.lock().unwrap(), Shader::Failed), "{}", r.glass_runs_status());
            std::thread::sleep(Duration::from_millis(50));
        }
        let door = first;
        let bottles: Vec<u32> = (first + 1..first + 8).collect();
        let cam = |z: f32, yaw: f32| Camera::new(Vec3::new(0.1, 1.4, z), yaw, 0.0, SIZE.0 as f32 / SIZE.1 as f32);
        for (name, cam, front) in [("through the door", cam(0.0, 0.0), true), ("from behind the shelf", cam(-7.0, std::f32::consts::PI), false)] {
            let by_hand: Vec<u32> = if front { bottles.iter().copied().chain([door]).collect() } else { [door].into_iter().chain(bottles.iter().copied()).collect() };
            // Let the camera's probe finish once. Releasing it between comparisons advances
            // the six-face capture even when the pane order is identical.
            frame(&ctx, &r, &cam, 8);
            hold(&r, true);
            let draw = |order: Option<Vec<u32>>| {
                {
                    let mut p = g.panes.lock().unwrap();
                    p.by_hand = order;
                    p.sorted_for = None;
                }
                frame(&ctx, &r, &cam, 8);
                frame(&ctx, &r, &cam, 8).swap_remove(1).0
            };
            // (the light of the scene settles over the first draws: the same order twice is the control)
            let (mut own, mut settling) = (draw(None), vec![]);
            for _ in 0..12 {
                let again = draw(None);
                settling.push(off(&own, &again));
                own = again;
                if settling.last().is_some_and(|d| d.0 == 0) {
                    break;
                }
            }
            println!("{name}: the same order twice differs by (values, most) {settling:?}");
            let hand = draw(Some(by_hand.clone()));
            let place = |a: &[u8], b: &[u8]| {
                let (w, bytes) = (SIZE.0 as usize, a.len() / (SIZE.0 * SIZE.1) as usize);
                let (mut lo, mut hi, mut n) = ([usize::MAX; 2], [0; 2], 0);
                for (i, (x, y)) in a.chunks_exact(bytes).zip(b.chunks_exact(bytes)).enumerate() {
                    if x != y {
                        n += 1;
                        for (k, v) in [i % w, i / w].into_iter().enumerate() {
                            lo[k] = lo[k].min(v);
                            hi[k] = hi[k].max(v);
                        }
                    }
                }
                (n, lo, hi)
            };
            println!("{name}: by hand {:?}, pixels {:?}", off(&own, &hand), place(&own, &hand));
            for turn in 0..3 {
                let (hand2, own2) = (draw(Some(by_hand.clone())), draw(None));
                println!("{name}, turn {turn}: by hand again {:?}, its own again {:?}, the two {:?} {:?}", off(&hand, &hand2), off(&own, &own2), off(&own2, &hand2), place(&own2, &hand2));
            }
            let other = draw(Some(by_hand.iter().rev().copied().collect()));
            println!("{name}: the wrong order {:?} {:?}", off(&own, &other), place(&own, &other));
            let wrong = draw(Some(by_hand.iter().rev().copied().collect()));
            hold(&r, false);
            assert_eq!(off(&own, &hand).0, 0, "{name}: the frame's order is not back to front");
            assert!(off(&own, &wrong).0 > 100, "{name}: the order cannot be seen, {} values differ", off(&own, &wrong).0);
        }
    }));
    ASKED.set(None);
    crate::lab::set_toggles(None);
    crate::lab::keep_builders(false);
}

/// Keep a single, consistently oriented plane, so the two eyes see opposite
/// faces of exactly the same triangles. Exercise live uploads and clearing.
#[test]
#[ignore = "requires a ray-query GPU and exclusive live settings"]
fn glass_sides_from_both_eyes_gpu() {
    use eo_data::{material_live::store, scoped::Layer};
    let _toggles = crate::lab::test_toggles();
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    store().add_settings().unwrap();
    struct Reset(Layer);
    impl Drop for Reset {
        fn drop(&mut self) { store().set_layer(std::mem::take(&mut self.0)).unwrap(); }
    }
    let _reset = Reset(store().layer().clone());
    let mut c = City::default();
    c.add(ObjectKind::Terrain, COLOUR, &[([-200., -1., -200.], [200., 0., 200.], 0xff80_8080)]);
    for z in [-9., 3.] {
        for k in 0..7 {
            let x = k as f32 - 3.;
            c.add(ObjectKind::Building, COLOUR, &[([x, 0., z], [x + 0.55, 2. + (k % 3) as f32, z + 0.25], 0xff40_60a0 + k * 0x0010_0803)]);
        }
    }
    let first = c.objects.len() as u32;
    let pane = c.add(ObjectKind::Model, PANE, &[([-1.5, 0.2, -3.02], [1.5, 2.6, -3.], 0xffd0_e0e0)]);
    pane.kind |= BLEND_BIT;
    pane.first_index += pane.index_count - 6;
    pane.index_count = 6;
    let materials = materials();
    let features = ShaderFeatures { glass_rt: true, rt_gi: true, rt_reflect: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: first,
        }).unwrap();
        r.look.set_time_of_day(13.);
        for (eye, z, yaw) in [("front", 0., 0.), ("back", -6., std::f32::consts::PI)] {
            let cam = Camera::new(Vec3::new(0.1, 1.4, z), yaw, 0., SIZE.0 as f32 / SIZE.1 as f32);
            let render = || crate::city_bins::gpu_tests::frame_colour(&ctx, &r, &cam, 8);
            render();
            hold(&r, true);
            let picture = |side: &str| {
                let mut layer = Layer::default();
                if side != "inherit" {
                    let scope = if side == "patch" { "object/surface/0,1.4,-3/0.4,0.3,0.05" }
                        else { "object/surface/0,1.4,-3/1.51,1.21,0.05" };
                    let fields = match side {
                        "frost" => serde_json::json!({"surface/optics.sides":"none", "surface/optics.frost":1.0}),
                        "opaque" | "patch" => serde_json::json!({"surface/optics.sides":"none", "surface/optics.opacity":1.0}),
                        _ => serde_json::json!({"surface/optics.sides":side}),
                    };
                    layer.at = serde_json::from_value(serde_json::json!({(scope):fields})).unwrap();
                }
                if side == "front" || side == "back" {
                    // Force a growing binding and keep the pane under test in
                    // the same spatial tree as thousands of unrelated edits.
                    let offscreen = layer.at.values().next().unwrap().clone();
                    for i in 1..=4096 {
                        layer.at.insert(format!("object/surface/{},30,-3/0.5,1,0.1", i*2), offscreen.clone());
                    }
                }
                crate::surface_optics::check_capacity(&layer).unwrap();
                {
                    let mut settings = store();
                    settings.set_layer(layer).unwrap();
                    crate::surface_optics::stage(&settings);
                }
                let pixels = render();
                if let Some(dir) = std::env::var_os("EO_GLASS_TEST_IMAGES") {
                    let path = std::path::Path::new(&dir).join(format!("{eye}-{side}.png"));
                    let mut enc = png::Encoder::new(std::fs::File::create(path).unwrap(), SIZE.0, SIZE.1);
                    enc.set_color(png::ColorType::Rgba);
                    enc.write_header().unwrap().write_image_data(&pixels).unwrap();
                }
                pixels
            };
            let both = picture("both");
            let none = picture("none");
            let matching = picture(eye);
            let other = picture(if eye == "front" { "back" } else { "front" });
            let frost = picture("frost");
            let opaque = picture("opaque");
            let patch = picture("patch");
            let clear = picture("inherit");
            hold(&r, false);
            let changed = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a,b)| a != b).count();
            println!("{eye}: {} pixels change between both and none", changed(&both, &none));
            assert!(changed(&both, &none) > 100, "{eye}: no visible reflection");
            assert_eq!(changed(&both, &matching), 0, "{eye}: enabled side");
            assert_eq!(changed(&none, &other), 0, "{eye}: disabled side");
            assert_eq!(changed(&both, &clear), 0, "{eye}: clear");
            // Horizontal edge energy of the buildings behind the middle of the pane.
            let edges = |pixels: &[u8]| -> u64 {
                let mut energy = 0u64;
                for y in 100..250 {
                    for x in 175..465 {
                        let i = 4 * (y * SIZE.0 as usize + x);
                        energy += u64::from(pixels[i].abs_diff(pixels[i + 4])).pow(2);
                    }
                }
                energy
            };
            println!("{eye}: clear {}, frosted {}, opaque {}", edges(&none), edges(&frost), edges(&opaque));
            assert!(edges(&opaque) < edges(&frost) && edges(&frost) < edges(&none));
            assert!(changed(&both, &patch) > 100 && changed(&both, &patch) < changed(&both, &opaque) / 4);
        }
    }));
}
