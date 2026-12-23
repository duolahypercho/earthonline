use super::*;
use crate::look::{ShaderFeatures, with_shader_features};

const PANE: u32 = 0;
const GLOW: u32 = 1;

fn materials() -> [GpuMaterial; 2] {
    let pane = GpuMaterial { base: [0.6, 0.7, 0.7, 0.3], params: [0.1, 0.0, 0.0, 0.0], flags: HAS, ..GpuMaterial::vertex_colour() };
    [pane, GpuMaterial { emissive: [0.0, 0.2, 0.0, 0.0], ..pane }]
}

/// A one-metre box at `x`.
fn object(kind: ObjectKind, blend: bool, material: u32, x: f32) -> GpuObject {
    let mut o = GpuObject::new(kind, [x, 0.0, 0.0], [x + 1.0, 1.0, 1.0], 0, 36, 0);
    o.kind |= if blend { BLEND_BIT } else { 0 };
    o.material = material;
    o
}

fn pane(x: f32) -> GpuObject {
    object(ObjectKind::Model, true, PANE, x)
}

/// Sees x > 0.
const VIEW: [[f32; 4]; 1] = [[1.0, 0.0, 0.0, 0.0]];
const SIZE: u64 = size_of::<GpuObject>() as u64;

#[test]
fn glass_by_material_follows_the_last_switch() {
    let [on, off] = SWITCHES;
    assert!(accepts(on) && accepts(off) && !accepts("--glass"));
    assert!(!requested(["--play"].iter()));
    assert!(requested([off, on, "--play"].iter()));
    assert!(!requested([on, off].iter()));
}

#[test]
fn glass_with_anything_more_is_not_plain() {
    let [pane, glow] = materials();
    let with = |flags| GpuMaterial { flags, ..pane };
    assert!(plain(&pane) && !plain(&glow));
    assert!(plain(&with(HAS | MAY)));
    assert!(plain(&GpuMaterial { base: [1.0; 4], emissive: [0.0, 0.0, 0.0, -3.0], params: [0.9, 1.0, 2.0, 3.0], layer: 7, thin_absorption: 0.4, ..pane }));
    assert!(!plain(&GpuMaterial { rough_flatten: 0.5, ..pane }));
    assert!(!plain(&with(F_BLEND)) && !plain(&with(F_GLASS)));
    for bit in (0..32).map(|b| 1 << b).filter(|b| (HAS | MAY) & b == 0) {
        assert!(!plain(&with(HAS | bit)), "{bit:#x}");
    }
}

#[test]
fn panes_are_drawn_in_the_tables_order_with_neighbours_in_one_call() {
    let objects = [
        object(ObjectKind::Building, false, PANE, 1.0), // before the first that can be see-through
        pane(1.0),
        pane(-9.0), // out of view, between two of one shader
        object(ObjectKind::Building, false, PANE, 1.0),
        object(ObjectKind::Landmark, true, PANE, 1.0),
        object(ObjectKind::Kit, true, PANE, 1.0), // its material hangs on the vertex
        object(ObjectKind::Model, true, GLOW, 1.0),
        object(ObjectKind::LandmarkNoShadow, true, PANE, 1.0),
        object(ObjectKind::Model, true, 9, 1.0), // no such record
    ];
    let mut panes = Panes::new(&objects, &materials(), 1);
    assert_eq!(panes.table(), [0, 1, u32::MAX, 2, 3, 4, 5, 6]);
    assert_eq!(panes.runs(&VIEW), [(true, 0..3), (false, 3..5), (true, 5..6), (false, 6..7)]);
    assert_eq!(panes.runs(&[[-1.0, 0.0, 0.0, 0.0]]), [(true, 1..2)]);
    assert_eq!(Panes::new(&objects, &materials(), 1).places.len(), 7);
    // (a table whose see-through objects are all still to come)
    assert!(Panes::new(&objects, &materials(), 99).objects.is_empty());
}

#[test]
fn far_neighbours_are_two_calls() {
    for (between, calls) in [(BRIDGE, 1), (BRIDGE + 1, 2)] {
        let mut objects = vec![pane(1.0)];
        objects.extend((0..between).map(|_| pane(-9.0)));
        objects.push(pane(1.0));
        assert_eq!(Panes::new(&objects, &materials(), 0).runs(&VIEW).len(), calls);
    }
}

#[test]
fn a_written_pane_is_drawn_by_the_general_shader_until_the_table_is_settled() {
    let empty = GpuObject { index_count: 0, ..object(ObjectKind::Building, false, 0, 0.0) };
    let mut panes = Panes::new(&[empty; 4], &materials(), 1);
    panes.moved = false;
    assert_eq!(panes.runs(&VIEW), []);
    // two arrive, one of them out of view; the write starts before the panes' part of the table
    panes.write(0, bytemuck::cast_slice(&[pane(3.0), pane(1.0), pane(-9.0)]));
    assert!(panes.moved);
    assert_eq!(panes.table(), [0, 1, u32::MAX]);
    for _ in 0..VOLATILE_FRAMES {
        assert_eq!(panes.runs(&VIEW), [(false, 0..2)]);
    }
    assert_eq!(panes.runs(&VIEW), [(true, 0..1)]);
    // its material alone is written
    panes.moved = false;
    panes.write(SIZE + 44, bytemuck::bytes_of(&GLOW));
    assert_eq!(panes.objects[0].material, GLOW);
    (0..=VOLATILE_FRAMES).for_each(|_| assert_eq!(panes.runs(&VIEW), [(false, 0..1)]));
    assert!(!panes.moved, "no place changed");
    // it leaves: its place goes once no frame can hold the old record
    panes.write(SIZE, bytemuck::bytes_of(&empty));
    (0..VOLATILE_FRAMES).for_each(|_| assert_eq!(panes.runs(&VIEW), [(false, 0..1)]));
    assert!(!panes.moved);
    assert_eq!(panes.runs(&VIEW), []);
    assert!(panes.moved);
    assert_eq!(panes.table(), [u32::MAX, 0, u32::MAX]);
    // writes that touch no pane, or nothing at all
    panes.moved = false;
    panes.write(3 * SIZE, bytemuck::bytes_of(&empty));
    panes.write(0, bytemuck::bytes_of(&pane(1.0)));
    panes.write(9 * SIZE, bytemuck::bytes_of(&pane(1.0)));
    panes.write(SIZE, &[]);
    assert!(!panes.moved && panes.places.len() == 1);
}

/// A staged copy can be given up, or land after a later write: whatever the slot holds, it has a
/// place, counts as in view and has the shader that knows every material.
#[test]
fn a_slot_with_a_staged_copy_keeps_the_general_shader() {
    let mut panes = Panes::new(&[pane(1.0), pane(1.0), object(ObjectKind::Building, false, 0, 1.0)], &materials(), 0);
    panes.stage(SIZE, 2 * SIZE as usize);
    panes.write(SIZE, bytemuck::cast_slice(&[pane(-9.0), object(ObjectKind::Building, false, 0, 1.0)]));
    for _ in 0..3 * VOLATILE_FRAMES {
        assert_eq!(panes.runs(&VIEW), [(true, 0..1), (false, 1..3)]);
    }
}

/// Against the rule itself, over random tables, writes and views.
#[test]
fn every_pane_the_cull_can_find_is_in_one_call_of_its_shader() {
    let mut seed = 7u64;
    let mut any = move |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let one = |any: &mut dyn FnMut(u64) -> u64| match any(6) {
        0 => object(ObjectKind::Kit, true, PANE, any(9) as f32 - 4.0),
        1 => object(ObjectKind::Building, false, PANE, any(9) as f32 - 4.0),
        k => object(ObjectKind::Model, true, u32::from(k == 2), any(9) as f32 - 4.0),
    };
    let first = 5usize;
    let mut table: Vec<GpuObject> = (0..300).map(|_| one(&mut any)).collect();
    let mut written = vec![0u32; table.len()];
    let mut panes = Panes::new(&table, &materials(), first);
    for frame in 2..400u32 {
        for _ in 0..any(3) {
            let (at, n) = (any(300) as usize, 1 + any(4) as usize);
            let n = n.min(table.len() - at);
            for i in at..at + n {
                table[i] = one(&mut any);
                written[i] = frame;
            }
            panes.write(at as u64 * SIZE, bytemuck::cast_slice(&table[at..at + n]));
        }
        let runs = panes.runs(&VIEW);
        let places: Vec<usize> = panes.places.keys().map(|o| *o as usize).collect();
        assert!(runs.windows(2).all(|w| w[0].1.end <= w[1].1.start), "in order and apart");
        let shader = |object: usize| {
            let place = places.iter().position(|p| *p == object)? as u32;
            runs.iter().find(|(_, run)| run.contains(&place)).map(|(plain, _)| *plain)
        };
        for (i, o) in table.iter().enumerate().skip(first) {
            let fresh = written[i] > 0 && frame < written[i] + VOLATILE_FRAMES;
            let visible = o.kind & BLEND_BIT != 0 && o.max[0] >= 0.0;
            let general = fresh || o.kind != ObjectKind::Model as u32 | BLEND_BIT || o.material != PANE;
            if visible {
                assert_eq!(shader(i), Some(!general), "frame {frame}, object {i}, written {}", written[i]);
            }
        }
    }
}

#[test]
fn the_kernel_validates_and_shares_its_sizes() {
    let src = crate::wgsl!("../glass_runs.wgsl");
    crate::cache_visibility_test::validate(src);
    assert!(src.contains(&format!("const WORDS: u32 = {}u;", DRAW_ARGS_BYTES / 4)));
    assert_eq!(src.matches("@workgroup_size(64)").count(), 2);
    let module = wgpu::naga::front::wgsl::parse_str(src).unwrap();
    let (_, params) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Params")).unwrap();
    assert_eq!(params.inner.size(module.to_ctx()) as usize, size_of::<Params>());
}

/// The plain shader is the general one with its object's kind and its material read through two
/// functions; the vertex stage, so where a pane lies and its depth, is the same text.
#[test]
fn the_plain_shader_changes_what_it_reads_and_nothing_else() {
    let f = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, glass_rt: true, rt_reflect: true, unified_reflect: true, ..ShaderFeatures::ALL };
    for strip in [false, true] {
        let general = CityRecipe::blend_rt_source(f, strip);
        let own = source(&general);
        crate::cache_visibility_test::validate(&own);
        assert_eq!(own.matches("objects[inst]").count(), 1);
        assert!(!own.contains("objects[in.object]") && !own.contains("objects[object]") && !own.contains("materials[in.material]"));
        let back = own.replace("bin_object(in.object)", "objects[in.object]").replace("bin_object(object)", "objects[object]").replace("bin_material(in.material)", "materials[in.material]");
        assert!(back.starts_with(&general));
    }
    with_shader_features(f, || {
        let own = source("var m = materials[in.material]; let o = objects[in.object];");
        for line in ["    var kind = 260u;\n    if (o.kind == 265u) { kind = 265u; }\n    if (o.kind == 266u) { kind = 266u; }\n    o.kind = kind;\n", "(m.flags & 524305u) | 12u, 0.0, m.thin_absorption)"] {
            assert!(own.contains(line), "{own}");
        }
    });
}
