//! `--bus-livery` (agents_draw.wgsl `ag_livery`): off, the shader's text without its blocks; on,
//! every module the cars are drawn with; and the paint it gives at points of the body, run on the
//! CPU from the assembled shader (wgsl_cpu.rs), beside the schemes' own data (eo-agents).

use super::look_tests::without;
use super::together::{ALL, GLASS, check, features, module, module_of, name, spread, with};
use super::*;
use crate::agents::{BUS_LIVERY_SCOPED, with_car_look};
use crate::look::with_shader_features;
use crate::wgsl_cpu::{Shader, V};
use eo_agents::bus_livery::{self as livery, KEYS, encode, scheme, schemes, table};
use eo_agents::{AgentMaterial, hex_linear, hex_packed};

const NAME: &str = "ag_livery";

/// `body` with `--bus-livery` on this thread.
fn on<R>(body: impl FnOnce() -> R) -> R {
    BUS_LIVERY_SCOPED.set(Some(true));
    let out = body();
    BUS_LIVERY_SCOPED.set(None);
    out
}

#[test]
fn bus_livery_off_leaves_the_text() {
    let raw = crate::wgsl!("agents_draw.wgsl");
    let bare = without(raw, &["// sf:BUS_LIVERY"]);
    assert!(raw.contains(NAME) && !bare.contains(NAME) && !crate::agents::bus_livery(), "off by default");
    let jobs: Vec<(u32, bool, bool)> = [0, GLASS, ALL].into_iter().flat_map(|b| [(b, true, false), (b, false, false), (b, true, true)]).collect();
    spread(&jobs, |&(bits, cars, look)| {
        with_car_look(look, look, || {
            let now = module(bits, cars, features(look));
            assert!(now == module_of(&bare, bits, cars, features(look)), "{} cars {cars} look {look}: other text", name(bits));
            assert!(!now.contains(NAME));
        });
    });
}

/// The cars' and the mixed module, each list's own, the traced maps, the receiver and the windows' rays.
#[test]
fn bus_livery_compiles_in_every_module() {
    let role = |r: u32| 1u32 << (Kinds::ROLES + r);
    let opaque = Kinds(Kinds::PAINT | Kinds::LAMP | Kinds::OPAQUE | role(0) | role(3) | role(4) | role(5) | role(7) | role(8) | role(9) | role(12));
    let glass = Kinds(Kinds::GLASS | Kinds::THIN | Kinds::BLEND | role(1) | role(2) | role(6));
    let jobs: Vec<(bool, u32, u32)> = [false, true].into_iter().flat_map(|look| [0, ALL].into_iter().flat_map(move |bits| (0..3).map(move |part| (look, bits, part)))).collect();
    spread(&jobs, |&(look, bits, part)| {
        on(|| with_car_look(look, look, || {
            let what = format!("look {look}, {}", name(bits));
            if part == 0 {
                for cars in [true, false] {
                    let src = module(bits, cars, features(false));
                    assert!(src.contains("fn ag_livery("), "{what}");
                    check(&format!("{what}, cars {cars}"), &src);
                }
                return;
            }
            let (list, kinds) = [("opaque", opaque), ("glass", glass)][part as usize - 1];
            let (src, _) = specialise(&module(bits, true, features(true)), kinds).unwrap_or_else(|| panic!("{what} {list}: not specialised"));
            check(&format!("{what} {list}"), &src);
            with(bits, || {
                with_shader_features(features(true), || {
                    check(&format!("{what} traced {list}"), &crate::agents::car_rt_source(&src).expect("the --car-rt splice points"));
                    check(&format!("{what} traced maps {list}"), &crate::agents::car_rt_maps_source(&src).expect("the --car-rt-maps splice points"));
                    if part == 1 {
                        let (input, shade) = crate::car_wear::receiver_entry();
                        check(&format!("{what} receiver"), &crate::agents::opaque_receiver_source(&src, input, shade));
                    } else {
                        check(&format!("{what} window rays"), &crate::agents::car_rt_glass_source(&src).expect("the windows' splice point"));
                    }
                });
            });
        }));
    });
}

/// The shader with the schemes' table after `PAD` rows of other materials.
struct Bus(Shader);
const PAD: usize = 3;

impl Bus {
    fn new(rows: Vec<AgentMaterial>) -> Self {
        let src = on(|| module(0, true, features(false)));
        let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        let (base, emissive, params) = (s.member("Material", "base"), s.member("Material", "emissive"), s.member("Material", "params"));
        let rows = vec![AgentMaterial { base: [9.0; 4], emissive: [9.0; 4], params: [9.0; 4], ..Default::default() }; PAD].into_iter().chain(rows).map(|m| {
            let V::L(mut row) = s.zeros("Material") else { unreachable!() };
            row[base] = V::vec(&m.base);
            row[emissive] = V::vec(&m.emissive);
            row[params] = V::vec(&m.params);
            V::L(row)
        });
        let rows = V::L(rows.collect());
        s.store(&s.global("materials"), rows);
        Self(s)
    }

    /// On, the paint and its flake, the frames' paint: at `p` in bus metres (x across, y along, z up).
    fn at(&self, color: u32, table: u32, [x, y, z]: [f32; 3], px: f32) -> (bool, Vec<f32>, Vec<f32>) {
        let mark = self.0.mark();
        let out = self.0.call("ag_livery", vec![V::U(color), V::U(table), V::vec(&[x, z, -y]), V::F(px)]).unwrap();
        self.0.forget(mark);
        (out.list()[0] == V::B(true), out.list()[1].floats(), out.list()[2].floats())
    }
}

const TABLE: u32 = PAD as u32 + 1;

fn near(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
}

/// Every scheme over the whole body, a hair's pixel: the shader's colour is the scheme's own there.
#[test]
fn bus_livery_shader_paints_what_the_schemes_say() {
    let bus = Bus::new(table(&[None; 4]));
    for (i, s) in schemes().iter().enumerate() {
        // an edited base: the zones of the scheme on a paint of the bus's own
        let n = i as u8 + 1;
        let paint = encode(hex_packed(if i % 2 == 0 { s.color(0).unwrap() } else { "#3a7d44" }), n);
        let own = hex_linear(&livery::hex(paint));
        let color = |key: usize| if key == 0 { own } else { hex_linear(s.color(key).unwrap()) };
        let mut seen = [0usize; KEYS.len()];
        for x in [0.0, 1.13] {
            for y in (0..40).map(|k| -6.2 + 0.317 * k as f32) {
                for z in (0..26).map(|k| 0.31 + 0.1093 * k as f32) {
                    let p = [x, y, z];
                    let key = s.at(p);
                    seen[key] += 1;
                    let (on, coat, _) = bus.at(paint, TABLE, p, 1e-4);
                    let [r, g, b] = color(key);
                    let flake = if s.metallic(key) { 1.0 } else { 0.0 };
                    assert!(on && near(&coat, &[r, g, b, flake]), "{} at {p:?}: {coat:?}, not {} {:?}", s.id, KEYS[key], [r, g, b, flake]);
                }
            }
        }
        assert!(seen[0] > 0 && seen[1] > 0, "{}: {seen:?}", s.id);
        let (_, _, frame) = bus.at(paint, TABLE, [0.0; 3], 0.01);
        match s.frames() {
            None => assert_eq!(frame[3], 0.0, "{}: bare metal", s.id),
            Some(key) => { let [r, g, b] = color(key); assert!(near(&frame, &[r, g, b, 1.0]), "{}: {frame:?}", s.id) }
        }
    }
}

/// An edge is as wide as the pixel, and two zones that meet show none of the base between them.
#[test]
fn bus_livery_edges_are_a_pixel_wide() {
    let bus = Bus::new(table(&[None; 4]));
    let number = |id| livery::number(id).unwrap();
    let paint = |n: u8| encode(hex_packed(scheme(n).unwrap().color(0).unwrap()), n);
    let silver = number("silver-red");
    let flake = |z: f32, px: f32| bus.at(paint(silver), TABLE, [1.27, 0.0, z], px).1[3];
    assert!((flake(0.752, 0.1) - 0.5).abs() < 1e-3 && (flake(0.777, 0.1) - 0.75).abs() < 1e-3, "half, then three quarters silver");
    assert_eq!((flake(0.70, 0.1), flake(0.81, 0.1)), (0.0, 1.0));
    assert!((flake(2.63, 5.0) - (1.0 - 0.415 / 5.0 - 0.752 / 5.0)).abs() < 0.03, "a far bus keeps the bands' share");
    let new = number("red-white-2026");
    let (red, black) = (hex_linear("#b3141f"), hex_linear("#17181a"));
    for t in [0.25f32, 0.5, 0.75] {
        let (_, coat, _) = bus.at(paint(new), TABLE, [1.27, 0.0, 1.24 + (t - 0.5) * 0.04], 0.04);
        let mix: Vec<f32> = (0..3).map(|k| red[k] * (1.0 - t) + black[k] * t).collect();
        assert!(near(&coat[..3], &mix), "{coat:?}, not {mix:?}");
    }
}

/// No number, no table, or a number past the file's: the instance's colour alone.
#[test]
fn bus_livery_leaves_other_paint_alone() {
    let bus = Bus::new(table(&[None; 4]));
    let color = hex_packed("#c8202f");
    let own = |c: u32| { let [r, g, b] = hex_linear(&livery::hex(c)); vec![r, g, b, 1.0] };
    for (color, table) in [(encode(color, 0), TABLE), (encode(color, 3), 0), (color, 0)] {
        let (on, coat, frame) = bus.at(color, table, [1.27, 0.0, 2.6], 0.01);
        assert!(!on && near(&coat, &own(color)) && frame[3] == 0.0, "{coat:?}");
    }
    // and no zone is worked out for it: the loop has no turns (the interpreter cannot count them)
    assert!(crate::wgsl!("agents_draw.wgsl").contains("for (var i = select(0u, 8u, on); i > 0u;"));
    let past = encode(color, 15);
    let (_, coat, frame) = bus.at(past, TABLE, [1.27, 0.0, 2.6], 0.01);
    assert!(near(&coat[..3], &own(past)[..3]) && frame[3] == 0.0, "no zones: one colour");
}

/// `ag_livery` on the card against the same function on the processor: every scheme over the body,
/// at a near and a far bus's pixel.
#[test]
#[ignore = "requires a GPU"]
fn bus_livery_paints_the_same_on_the_card() {
    use wgpu::util::DeviceExt;
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options).expect("a GPU adapter is required");
    let src = on(|| module(0, true, features(false)))
        + "\n@group(3) @binding(40) var<storage, read> lv_in: array<vec4<f32>>;
@group(3) @binding(41) var<storage, read_write> lv_out: array<vec4<f32>>;
@compute @workgroup_size(64) fn lv_points(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 2u >= arrayLength(&lv_in)) { return; }
    let l = ag_livery(bitcast<u32>(lv_in[g.x * 2u].w), 1u, lv_in[g.x * 2u].xyz, lv_in[g.x * 2u + 1u].x);
    lv_out[g.x * 2u] = l.coat;
    lv_out[g.x * 2u + 1u] = l.frame;
}\n";
    let naga = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let at = naga.global_variables.iter().find(|(_, v)| v.name.as_deref() == Some("materials")).and_then(|(_, v)| v.binding).expect("the materials' binding");
    let rows = table(&[None; 4]);
    let mut points: Vec<[f32; 4]> = vec![];
    for (i, s) in schemes().iter().enumerate() {
        let paint = encode(hex_packed(s.color(0).unwrap()), i as u8 + 1);
        for px in [0.002, 0.08] {
            for k in 0..600 {
                let (y, z) = (-6.2 + 0.0207 * k as f32, 0.31 + (0.6180340 * k as f32).fract() * 2.9);
                points.extend([[if k % 3 == 0 { 0.4 } else { 1.27 }, z, -y, f32::from_bits(paint)], [px, 0.0, 0.0, 0.0]]);
            }
        }
    }
    let d = &ctx.device;
    let held = |data: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: data, usage: wgpu::BufferUsages::STORAGE });
    let (materials, input) = (held(bytemuck::cast_slice(&rows)), held(bytemuck::cast_slice(&points)));
    let size = points.len() as u64 * 16;
    let got = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let back = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("lv_points"), compilation_options: Default::default(), cache: None });
    let mut entries = vec![(at.group, at.binding, &materials), (3, 40, &input), (3, 41, &got)];
    entries.sort_by_key(|e| (e.0, e.1));
    let groups: Vec<_> = [at.group, 3].into_iter().map(|g| {
        let entries: Vec<_> = entries.iter().filter(|e| e.0 == g).map(|e| wgpu::BindGroupEntry { binding: e.1, resource: e.2.as_entire_binding() }).collect();
        (g, d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(g), entries: &entries }))
    }).collect();
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        for (g, bind) in &groups {
            pass.set_bind_group(*g, bind, &[]);
        }
        pass.dispatch_workgroups((points.len() as u32 / 2).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&got, 0, &back, 0, size);
    ctx.queue.submit([enc.finish()]);
    let raw = crate::read_mapped(&ctx, &back).unwrap();
    let values: &[[f32; 4]] = bytemuck::cast_slice(&raw);
    let bus = Bus::new(rows);
    for (p, g) in points.chunks(2).zip(values.chunks(2)) {
        let ([x, up, nose, paint], [px, ..]) = (p[0], p[1]);
        let (_, coat, frame) = bus.at(paint.to_bits(), TABLE, [x, -nose, up], px);
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-3);
        assert!(close(&coat, &g[0]) && close(&frame, &g[1]), "{p:?}: {g:?}, not {coat:?} {frame:?}");
    }
}
