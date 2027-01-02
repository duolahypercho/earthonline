use super::*;
use crate::scene::Vertex;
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

/// The runs with the places in the object table's order, by hand: what neighbours share is the
/// same in any order.
fn in_table_order(panes: &mut Panes, view: &[[f32; 4]]) -> Vec<Run> {
    panes.by_hand = Some((0..1000).collect());
    panes.runs(view, [0.0; 3]).0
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
    assert_eq!(in_table_order(&mut panes, &VIEW), [(Class::Plain, 0..3), (Class::General, 3..5), (Class::Plain, 5..6), (Class::General, 6..7)]);
    assert_eq!(in_table_order(&mut panes, &[[-1.0, 0.0, 0.0, 0.0]]), [(Class::Plain, 1..2)]);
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
        assert_eq!(in_table_order(&mut Panes::new(&objects, &materials(), 0), &VIEW).len(), calls);
    }
}

#[test]
fn a_written_pane_is_drawn_by_the_general_shader_until_the_table_is_settled() {
    let empty = GpuObject { index_count: 0, ..object(ObjectKind::Building, false, 0, 0.0) };
    let mut panes = Panes::new(&[empty; 4], &materials(), 1);
    panes.moved = false;
    assert_eq!(in_table_order(&mut panes, &VIEW), []);
    // two arrive, one of them out of view; the write starts before the panes' part of the table
    panes.write(0, bytemuck::cast_slice(&[pane(3.0), pane(1.0), pane(-9.0)]));
    assert!(panes.moved);
    assert_eq!(panes.table(), [0, 1, u32::MAX]);
    for _ in 0..VOLATILE_FRAMES {
        assert_eq!(in_table_order(&mut panes, &VIEW), [(Class::General, 0..2)]);
    }
    assert_eq!(in_table_order(&mut panes, &VIEW), [(Class::Plain, 0..1)]);
    // its material alone is written
    panes.moved = false;
    panes.write(SIZE + 44, bytemuck::bytes_of(&GLOW));
    assert_eq!(panes.objects[0].material, GLOW);
    (0..=VOLATILE_FRAMES).for_each(|_| assert_eq!(in_table_order(&mut panes, &VIEW), [(Class::General, 0..1)]));
    assert!(!panes.moved, "no place changed");
    // it leaves: its place goes once no frame can hold the old record
    panes.write(SIZE, bytemuck::bytes_of(&empty));
    (0..VOLATILE_FRAMES).for_each(|_| assert_eq!(in_table_order(&mut panes, &VIEW), [(Class::General, 0..1)]));
    assert!(!panes.moved);
    assert_eq!(in_table_order(&mut panes, &VIEW), []);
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
    panes.stage(SIZE, &[0; 2 * SIZE as usize]);
    panes.write(SIZE, bytemuck::cast_slice(&[pane(-9.0), object(ObjectKind::Building, false, 0, 1.0)]));
    for _ in 0..3 * VOLATILE_FRAMES {
        assert_eq!(in_table_order(&mut panes, &VIEW), [(Class::Plain, 0..1), (Class::General, 1..3)]);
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
        panes.by_hand = None;
        let eye = [any(9) as f32 - 4.0, 0.5, any(9) as f32];
        let runs = panes.runs(&VIEW, eye).0;
        let places: Vec<usize> = panes.ranked.iter().map(|&(_, o)| o as usize).collect();
        assert_eq!(places.len(), panes.places.len());
        assert!(panes.ranked.windows(2).all(|w| w[0].0 > w[1].0 || (w[0].0 == w[1].0 && w[0].1 < w[1].1)), "frame {frame}: farthest first");
        let numbers: Vec<u32> = panes.places.keys().copied().collect();
        assert!((0..numbers.len()).all(|n| panes.ranked[panes.order[n] as usize].1 == numbers[n]), "frame {frame}: a pane's place");
        assert!(runs.windows(2).all(|w| w[0].1.end <= w[1].1.start), "in order and apart");
        let shader = |object: usize| {
            let place = places.iter().position(|p| *p == object)? as u32;
            runs.iter().find(|(_, run)| run.contains(&place)).map(|(class, _)| *class == Class::Plain)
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

/// A box from `min` to `max` as a pane, and its corners and triangles added to the arrays.
fn solid(v: &mut Vec<Vertex>, i: &mut Vec<u32>, quads: &[[[f32; 3]; 4]]) -> GpuObject {
    let (base, first) = (v.len() as i32, i.len() as u32);
    let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (q, corners) in (0..).zip(quads) {
        for &pos in corners {
            v.push(Vertex { pos, normal: 0, color: 0 });
            (0..3).for_each(|k| (min[k], max[k]) = (min[k].min(pos[k]), max[k].max(pos[k])));
        }
        i.extend([0, 1, 2, 0, 2, 3].map(|c| c + 4 * q));
    }
    let mut o = GpuObject::new(ObjectKind::Model, min, max, first, 6 * quads.len() as u32, base);
    o.kind |= BLEND_BIT;
    o
}

/// An upright pane from `a` to `b` on the ground, 2 m high.
fn wall(a: [f32; 2], b: [f32; 2]) -> [[f32; 3]; 4] {
    [[a[0], 0.0, a[1]], [b[0], 0.0, b[1]], [b[0], 2.0, b[1]], [a[0], 2.0, a[1]]]
}

/// The objects farthest first, as the panes are placed for this eye.
fn seen_from(panes: &mut Panes, eye: [f32; 3]) -> Vec<u32> {
    panes.runs(&[], eye);
    panes.ranked.iter().map(|&(_, o)| o).collect()
}

fn built(objects: &[GpuObject], v: &[Vertex], i: &[u32]) -> Panes {
    let mut panes = Panes::new(objects, &materials(), 0);
    panes.shape(v, i);
    panes
}

#[test]
fn a_pane_before_a_shelf_is_drawn_after_it_and_two_panes_swap_from_the_other_side() {
    let (mut v, mut i) = (vec![], vec![]);
    let pane = solid(&mut v, &mut i, &[wall([-1.0, -2.0], [1.0, -2.0])]);
    let shelf = solid(&mut v, &mut i, &[wall([-0.1, -2.4], [0.1, -2.4]), wall([-0.1, -2.5], [0.1, -2.5])]);
    let mut panes = built(&[pane, shelf], &v, &i);
    assert_eq!(seen_from(&mut panes, [0.0, 1.0, 0.0]), [1, 0]);
    assert_eq!(seen_from(&mut panes, [0.0, 1.0, -5.0]), [0, 1]);
}

/// A shop window at 45 degrees: its world box holds the lamp in front of it and the sign behind it.
#[test]
fn a_long_pane_at_an_angle_is_keyed_by_its_glass() {
    let (mut v, mut i) = (vec![], vec![]);
    let window = solid(&mut v, &mut i, &[wall([-10.0, 10.0], [10.0, -10.0])]);
    let lamp = solid(&mut v, &mut i, &[wall([-1.2, -0.8], [-0.8, -1.2])]);
    let behind = solid(&mut v, &mut i, &[wall([0.8, 1.2], [1.2, 0.8])]);
    let mut panes = built(&[window, lamp, behind], &v, &i);
    assert_eq!(seen_from(&mut panes, [-4.0, 1.0, -4.0]), [2, 0, 1]);
    assert_eq!(seen_from(&mut panes, [4.0, 1.0, 4.0]), [1, 0, 2]);
    // by world boxes alone the eye is inside the window's, which would go last
    let mut boxes = built(&[window, lamp, behind], &[], &[]);
    assert_eq!(seen_from(&mut boxes, [-4.0, 1.0, -4.0]), [2, 1, 0]);
}

#[test]
fn streamed_glass_uses_the_uploaded_plane_only_after_the_matching_finish() {
    let (mut v, mut i) = (vec![], vec![]);
    let base = ArenaBase { vertex: 700, index: 400, object: 1 };
    let mut window = solid(&mut v, &mut i, &[wall([-10., 10.], [10., -10.])]);
    let mut lamp = solid(&mut v, &mut i, &[wall([-1.2, -0.8], [-0.8, -1.2])]);
    let mut behind = solid(&mut v, &mut i, &[wall([0.8, 1.2], [1.2, 0.8])]);
    for o in [&mut window, &mut lamp, &mut behind] {
        o.first_index += base.index;
        o.base_vertex += base.vertex as i32;
    }
    let rows = [window, lamp, behind];
    let bytes = bytemuck::cast_slice(&rows);
    let empty = object(ObjectKind::Model, false, 0, 0.);
    let mut panes = Panes::new(&[empty; 4], &materials(), 1);
    let eye = [-4., 1., -4.];
    panes.queue_model(base, &rows, &v, &i);
    assert!(seen_from(&mut panes, eye).is_empty());
    panes.cancel_model(base.object);
    panes.write(SIZE, bytes);
    assert_eq!(seen_from(&mut panes, eye), [3, 2, 1], "box fallback after cancellation");

    panes.queue_model(base, &rows, &v, &i);
    assert_eq!(seen_from(&mut panes, eye), [3, 2, 1], "queued geometry is not resident");
    panes.write(SIZE, bytes);
    assert_eq!(seen_from(&mut panes, eye), [3, 1, 2]);
    assert_eq!(seen_from(&mut panes, [4., 1., 4.]), [2, 1, 3]);
    assert!(panes.pending_shapes.is_empty());

    // Equal bounds and arena offsets are insufficient proof of identity.
    panes.queue_model(base, &rows, &v, &i);
    let replaced = [GpuObject { lod_group: 12, ..window }, lamp, behind];
    panes.write(SIZE, bytemuck::cast_slice(&replaced));
    assert!(panes.shapes[0].is_none());
    panes.write(SIZE, bytes);
    assert_eq!(seen_from(&mut panes, eye), [3, 2, 1]);

    // Reject incomplete and non-finite local streams. A new valid model
    // can take the slot again. Returning it to ordinary geometry retires it.
    panes.queue_model(base, &rows, &v, &i[..2]);
    assert!(panes.pending_shapes.is_empty());
    let mut invalid = v.clone();
    invalid[0].pos[0] = f32::NAN;
    panes.queue_model(base, &rows, &invalid, &i);
    panes.write(SIZE, bytes);
    assert!(panes.shapes[0].is_none());
    panes.queue_model(base, &rows, &v, &i);
    panes.write(SIZE, bytes);
    assert_eq!(seen_from(&mut panes, eye), [3, 1, 2]);
    panes.queue_model(base, &[empty; 3], &v, &i);
    panes.write(SIZE, bytemuck::cast_slice(&[empty; 3]));
    assert!(panes.shapes.iter().all(Option::is_none));
    assert!(panes.pending_shapes.is_empty());
}

/// All a hall's windows in one object: the eye is inside its box, and its panes are far.
#[test]
fn an_object_of_several_panes_is_as_near_as_its_nearest_one() {
    let (mut v, mut i) = (vec![], vec![]);
    let hall = solid(&mut v, &mut i, &[wall([-20.0, -20.0], [20.0, -20.0]), wall([-20.0, 20.0], [20.0, 20.0]), wall([-20.0, -19.0], [-20.0, 19.0]), wall([20.0, -19.0], [20.0, 19.0])]);
    let door = solid(&mut v, &mut i, &[wall([-0.5, -2.0], [0.5, -2.0])]);
    let mut panes = built(&[door, hall], &v, &i);
    assert_eq!(seen_from(&mut panes, [0.0, 1.0, 0.0]), [1, 0]);
    // a written slot has other geometry than its shape was made from: its world box counts
    let moved = GpuObject { min: [-20.0, 0.0, -21.0], ..hall };
    panes.write(SIZE, bytemuck::bytes_of(&moved));
    assert_eq!(seen_from(&mut panes, [0.0, 1.0, 0.0]), [0, 1]);
}

#[test]
fn equal_keys_keep_the_objects_order_and_a_still_eye_changes_nothing() {
    let objects = vec![pane(3.0); 5];
    let mut panes = Panes::new(&objects, &materials(), 0);
    let eye = [0.0, 0.5, 0.0];
    assert!(panes.runs(&[], eye).1, "the first order is written");
    assert_eq!(panes.order, [0, 1, 2, 3, 4]);
    panes.moved = false;
    assert!(!panes.runs(&[], eye).1);
    assert!(!panes.runs(&[], [0.1, 0.5, 0.0]).1);
}

/// Prints the processor's time a frame; run with `--release --nocapture`.
#[test]
fn the_order_of_thousands_of_panes_is_timed() {
    for n in [2_000usize, 20_000] {
        let objects: Vec<GpuObject> = (0..n).map(|k| {
            let (x, z) = ((k * 7919 % 1009) as f32, (k * 104_729 % 997) as f32);
            let mut o = GpuObject::new(ObjectKind::Model, [x, 0.0, z], [x + 1.0, 2.0, z + 0.1], 0, 36, 0);
            o.kind |= BLEND_BIT;
            o
        }).collect();
        let mut panes = Panes::new(&objects, &materials(), 0);
        panes.runs(&VIEW, [0.0; 3]);
        panes.moved = false;
        let frames = if n > 2_000 { 30 } else { 200 };
        let mut times = |step: f32| {
            let mut all: Vec<f64> = (0..frames).map(|f| {
                let start = std::time::Instant::now();
                panes.runs(&VIEW, [300.0 + f as f32 * step, 2.0, 300.0]);
                start.elapsed().as_secs_f64() * 1000.0
            }).collect();
            all.sort_by(f64::total_cmp);
            (all[all.len() / 2], all[all.len() * 19 / 20])
        };
        let (still, walking, driving) = (times(0.0), times(0.025), times(0.5));
        println!("{n} panes, ms median / p95: still {:.4} / {:.4}, walking {:.4} / {:.4}, driving {:.4} / {:.4}", still.0, still.1, walking.0, walking.1, driving.0, driving.1);
    }
}

/// Eye at the origin: a door at 1 m, a bottle beside it at 1.2 m, a long pane behind both whose
/// near part is closer than the bottle.
#[test]
fn a_long_pane_behind_a_bottle_is_drawn_before_it() {
    let (mut v, mut i) = (vec![], vec![]);
    let door = solid(&mut v, &mut i, &[wall([-0.45, 1.0], [0.45, 1.0])]);
    let bottle = solid(&mut v, &mut i, &[wall([1.45, 1.2], [1.55, 1.2])]);
    let back = solid(&mut v, &mut i, &[wall([-2.2, 1.6], [2.2, 1.6])]);
    let mut panes = built(&[door, bottle, back], &v, &i);
    assert_eq!(seen_from(&mut panes, [0.0, 1.0, 0.0]), [2, 1, 0]);
    assert_eq!((panes.unsure.split, panes.unsure.crossed, panes.unsure.left), (0, 0, 0));
    // from behind, the long pane is the front one
    assert_eq!(*seen_from(&mut panes, [0.0, 1.0, 3.0]).last().unwrap(), 2);
}

/// A hall's two walls in one object, a pane between them: one wall wants it after, one before.
#[test]
fn an_object_that_would_need_two_places_is_counted() {
    let (mut v, mut i) = (vec![], vec![]);
    let walls = solid(&mut v, &mut i, &[wall([-3.0, 4.0], [3.0, 4.0]), wall([-0.5, 1.0], [0.5, 1.0])]);
    let between = solid(&mut v, &mut i, &[wall([-0.2, 2.0], [0.2, 2.0])]);
    let mut panes = built(&[walls, between], &v, &i);
    seen_from(&mut panes, [0.0, 1.0, 0.0]);
    assert_eq!(panes.unsure.split, 1);
}

#[test]
fn a_staged_pane_is_sorted_by_its_staged_box() {
    let empty = GpuObject { index_count: 0, ..object(ObjectKind::Building, false, 0, 0.0) };
    let mut panes = Panes::new(&[pane(5.0), empty], &materials(), 0);
    let eye = [0.0, 0.5, 0.5];
    // nearer than the other: drawn after it, though the table still has the empty slot
    let near = pane(1.0);
    let bytes = bytemuck::bytes_of(&near);
    // (in two parts, as the upload ring may cut a record)
    panes.stage(SIZE, &bytes[..20]);
    panes.stage(SIZE + 20, &bytes[20..]);
    assert_eq!(seen_from(&mut panes, eye), [0, 1]);
    assert_eq!(panes.objects[1], empty, "the table is not the staged record");
    panes.stage(SIZE, bytemuck::bytes_of(&pane(9.0)));
    assert_eq!(seen_from(&mut panes, eye), [1, 0]);
    panes.write(SIZE, bytemuck::bytes_of(&pane(1.0)));
    assert!(panes.staged.is_empty());
    assert_eq!(seen_from(&mut panes, eye), [0, 1]);
}

/// The recorded market's panes (`pad/small/export_panes.py` writes them): in the recorded pose no
/// wide flat pane is drawn after something it covers that lies wholly in front of it, and neither
/// there nor at the worst of the city's street poses are more pairs looked at than the limit.
#[test]
#[ignore = "requires the recorded market panes (pad/small/export_panes.py)"]
fn the_markets_wide_panes_are_behind_what_is_before_them() {
    let dir = std::env::var("HOME").unwrap() + "/Code/earth/engine10/pad/small/";
    let data = std::fs::read(dir.clone() + "market_panes.bin").expect("run pad/small/export_panes.py");
    let view = std::fs::read(dir + "market_view.bin").expect("run pad/small/export_panes.py");
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let (n, vertex_count, index_count) = (word(0), word(4), word(8));
    let eye = [12, 16, 20].map(|at| f32::from_le_bytes(data[at..at + 4].try_into().unwrap()));
    let mut at = 24;
    let mut take = |bytes: usize| {
        at += bytes;
        data[at - bytes..at].to_vec()
    };
    let objects: Vec<GpuObject> = bytemuck::pod_collect_to_vec(&take(n * size_of::<GpuObject>()));
    let vertices: Vec<Vertex> = bytemuck::pod_collect_to_vec(&take(vertex_count * size_of::<Vertex>()));
    let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&take(index_count * 4));
    let vp = glam::Mat4::from_cols_slice(&bytemuck::pod_collect_to_vec::<u8, f32>(&view[..64]));
    let planes = crate::camera::frustum_planes(vp).map(|p| p.to_array());
    let start = std::time::Instant::now();
    let mut panes = built(&objects, &vertices, &indices);
    let shaping = start.elapsed();
    panes.runs(&planes, eye);
    panes.moved = false;
    let mut times: Vec<f64> = (1..100).map(|k| {
        let start = std::time::Instant::now();
        panes.runs(&planes, [eye[0] + 0.01 * (k % 2) as f32, eye[1], eye[2]]);
        start.elapsed().as_secs_f64() * 1000.0
    }).collect();
    times.sort_by(f64::total_cmp);
    panes.runs(&planes, eye);
    let at_market = panes.unsure;
    println!("{n} panes, boxes {shaping:?}; recorded pose: a frame's order, moving, median {:.3} ms, p95 {:.3} ms; {} wide placed, {at_market:?}", times[49], times[94], panes.painted.len());
    let wrong = order::wrongly_after(&panes.ranked, |o| &panes.objects[o as usize], |o| panes.shapes[o as usize].as_ref(), eye, &planes, &panes.painted);
    println!("wide panes drawn after something wholly in front of them: {wrong:?}");
    assert!(at_market.pairs <= order::MAX_PAIRS && at_market.left == 0, "{at_market:?}");
    assert!(wrong.len() <= (at_market.split + at_market.crossed) as usize);

    // the worst street pose: beside every eighth pane of the city, at head height, four ways
    let (mut worst, mut slowest) = ((order::Unsure::default(), [0.0f32; 3], 0.0f32), 0.0f64);
    for o in objects.iter().step_by(8) {
        for quarter in 0..4 {
            let eye = [o.min[0] + 3.0, o.min[1] + 1.7, o.min[2] + 3.0];
            let yaw = quarter as f32 * std::f32::consts::FRAC_PI_2;
            let cam = crate::camera::Camera::new(glam::Vec3::from(eye), yaw, 0.0, 16.0 / 9.0);
            let planes = crate::camera::frustum_planes(cam.view_proj()).map(|p| p.to_array());
            let start = std::time::Instant::now();
            panes.runs(&planes, eye);
            slowest = slowest.max(start.elapsed().as_secs_f64() * 1000.0);
            assert!(panes.unsure.pairs <= order::MAX_PAIRS);
            if (panes.unsure.left, panes.unsure.pairs) > (worst.0.left, worst.0.pairs) {
                worst = (panes.unsure, eye, yaw);
            }
        }
    }
    println!("worst of the city's poses: eye {:?} yaw {:.2}: {:?}; slowest order {slowest:.3} ms", worst.1, worst.2, worst.0);
}
