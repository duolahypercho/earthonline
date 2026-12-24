use super::*;

fn key(n: u32) -> RtKey {
    RtKey::StaticModel(n)
}

fn geom(base: u32, count: u32) -> RtGeom {
    RtGeom { base_vertex: base, vertex_count: count, first_index: 0, index_count: 3, material: 0, kind: 0 }
}

fn at(x: f32) -> Vec<Vertex> {
    [[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]].map(|[a, b, c]: [f32; 3]| Vertex { pos: [a + x, b, c], normal: 0, color: 0 }).to_vec()
}

/// Moves over entries of one geometry each: (vertex base, count).
fn scene(entries: &[(u32, u32)]) -> (Moves, Vec<[RtGeom; 1]>) {
    let geoms: Vec<[RtGeom; 1]> = entries.iter().map(|&(b, c)| [geom(b, c)]).collect();
    let mut moves = Moves::default();
    for (i, g) in geoms.iter().enumerate() {
        moves.added(key(i as u32), g);
    }
    (moves, geoms)
}

fn write(m: &mut Moves, g: &[[RtGeom; 1]], first: u32, x: f32) -> Vec<RtKey> {
    m.write(first, &at(x), |k| match k {
        RtKey::StaticModel(i) => g.get(i as usize).map(|g| &g[..]),
        _ => None,
    })
    .into_iter()
    .map(|(k, ..)| k)
    .collect()
}

fn resident(updatable: bool, triangles: u64) -> impl Fn(RtKey) -> Option<Resident> {
    move |k| match k {
        RtKey::StaticModel(i) => Some(Resident { distance: i as f32, triangles, updatable }),
        _ => None,
    }
}

#[test]
fn moved_ray_vertices_switch_is_off_until_asked_and_the_last_one_wins() {
    let on = |a: &[&str]| requested(a.iter());
    assert!(!on(&[]) && on(&["--refit-moved-ray-vertices"]));
    assert!(!on(&["--refit-moved-ray-vertices", "--no-refit-moved-ray-vertices"]));
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--refit-moved"));
}

#[test]
fn moved_ray_vertices_mark_only_the_structures_that_read_them() {
    // two share a range, one is on another page, one takes the rest of the arena
    let (mut m, g) = scene(&[(10, 3), (10, 8), (9000, 3), (0, LONGEST + 1)]);
    assert_eq!(write(&mut m, &g, 10, 1.), [key(0), key(1)]);
    assert_eq!(write(&mut m, &g, 9000, 1.), [key(2)]);
    assert!(write(&mut m, &g, 500, 1.).is_empty());
    // the same positions again mark nothing, and ask for no build
    m.plan(1, true, resident(true, 1));
    assert!(write(&mut m, &g, 10, 1.).is_empty() && !m.owes(true));
    assert!(m.plan(2, true, resident(true, 1)).is_empty());
    // a removed entry is forgotten, and its range's next owner starts fresh
    m.removed(key(0), &g[0]);
    assert_eq!(write(&mut m, &g, 10, 2.), [key(1)]);
    m.added(key(0), &g[0]);
    assert_eq!(write(&mut m, &g, 10, 2.), [key(0), key(1)]);
}

#[test]
fn moved_ray_vertices_are_bounded_a_frame_and_the_waiting_go_first() {
    let (mut m, g) = scene(&(0..6).map(|i| (i * 10, 3)).collect::<Vec<_>>());
    let keys = |out: &[(RtKey, Step)]| out.iter().map(|&(k, _)| k).collect::<Vec<_>>();
    for i in 0..6 {
        write(&mut m, &g, i * 10, 1.);
    }
    let first = m.plan(1, true, resident(false, 10));
    assert_eq!(keys(&first), [key(0), key(1), key(2), key(3)], "the nearest four");
    assert!(first.iter().all(|&(_, s)| s == Step::Build), "the first time is a build");
    assert!(m.owes(true));
    assert_eq!(m.status()["last_update"]["waits"], 2);
    // the near ones move again: the two that waited still go before them
    for i in 0..4 {
        write(&mut m, &g, i * 10, 2.);
    }
    assert_eq!(keys(&m.plan(2, true, resident(true, 10))), [key(4), key(5), key(0), key(1)]);
    // triangles bound the frame too, and one larger than the bound goes alone
    assert_eq!(keys(&m.plan(3, true, resident(true, MOST_TRIANGLES * 2))), [key(2)]);
}

#[test]
fn moved_ray_vertices_are_refitted_only_while_passes_are_ordered() {
    let (mut m, g) = scene(&[(0, 3)]);
    write(&mut m, &g, 0, 1.);
    assert_eq!(m.plan(1, true, resident(true, 1)), [(key(0), Step::Refit)]);
    write(&mut m, &g, 0, 1.1);
    assert_eq!(m.plan(2, false, resident(true, 1)), [(key(0), Step::Build)]);
}

#[test]
fn moved_ray_vertices_are_built_again_only_after_the_motion_and_when_worn() {
    let (mut m, g) = scene(&[(0, 3), (10, 3)]);
    // one swings far (its box grows), the other barely
    for (first, x) in [(0, 0.), (10, 0.)] {
        write(&mut m, &g, first, x);
    }
    m.plan(1, true, resident(true, 1));
    write(&mut m, &g, 0, 3.);
    write(&mut m, &g, 10, 0.01);
    assert_eq!(m.plan(2, true, resident(true, 1)).len(), 2);
    assert!(m.plan(2 + IDLE - 1, true, resident(true, 1)).is_empty(), "not while it may still move");
    assert_eq!(m.plan(2 + IDLE, true, resident(true, 1)), [(key(0), Step::Again)]);
    assert!(m.plan(3 + IDLE, true, resident(true, 1)).is_empty(), "once");
    // many small refits wear it too
    for i in 0..=FULL_AFTER {
        write(&mut m, &g, 10, 0.02 + 0.0001 * i as f32);
        assert_eq!(m.plan(100 + u64::from(i), true, resident(true, 1)), [(key(1), Step::Refit)]);
    }
    assert_eq!(m.plan(1000, true, resident(true, 1)), [(key(1), Step::Again)]);
}

#[test]
fn moved_ray_vertices_without_a_resident_structure_are_left_to_the_ordinary_build() {
    let (mut m, g) = scene(&[(0, 3)]);
    write(&mut m, &g, 0, 1.);
    assert!(m.plan(1, true, |_| None).is_empty() && !m.owes(true));
}

#[test]
fn moved_ray_vertices_are_never_built_in_place_without_the_order() {
    for updatable in [false, true] {
        for step in [Step::Build, Step::Refit, Step::Again] {
            assert!(new_structure(step, updatable, false), "{step:?} {updatable}");
        }
    }
    assert!(new_structure(Step::Build, false, true));
    for step in [Step::Build, Step::Refit, Step::Again] {
        assert!(!new_structure(step, true, true), "{step:?}");
    }
}

#[test]
fn moved_ray_vertices_marks_are_built_once_and_cleared_when_the_switch_goes_off() {
    let (mut m, g) = scene(&(0..7).map(|i| (i * 10, 3)).collect::<Vec<_>>());
    // 0 is refitted, 1 only built so far; then 1 to 6 are marked, more than one frame takes
    write(&mut m, &g, 0, 1.);
    write(&mut m, &g, 10, 1.);
    m.plan(1, true, resident(false, 1));
    write(&mut m, &g, 0, 2.);
    m.plan(2, true, resident(true, 1));
    for i in 1..7 {
        write(&mut m, &g, i * 10, 3.);
    }
    assert!(m.owes(true) && m.owes(false));
    let out = m.release(resident(true, 1));
    assert_eq!(out, (0..7).map(|i| (key(i), Step::Again)).collect::<Vec<_>>());
    assert!(!m.owes(true) && !m.owes(false));
    assert!(m.release(resident(true, 1)).is_empty());
    // built once since its write, and nothing marked: nothing is owed
    write(&mut m, &g, 0, 4.);
    m.plan(3, true, resident(false, 1));
    assert!(!m.owes(false) && m.release(resident(true, 1)).is_empty());
}

/// On the card, through the scene: a door leaf (a quad before a wall) is moved
/// aside. A ray through the doorway meets the wall and a ray at the leaf's new
/// place meets the leaf. Eight more moves follow, each a refit read back by the
/// same two rays. (Rays still in flight during a refit are not covered here.)
#[test]
fn a_moved_door_leaf_is_hit_at_its_new_place_and_passed_at_its_old() {
    use crate::rt_scene::{RtScene, RtSceneInit, refit};
    use crate::scene::ObjectKind;
    use wgpu::BufferUsages as U;
    use wgpu::util::DeviceExt;
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    with(true, || {
        let (d, q) = (&ctx.device, &ctx.queue);
        // a quad 1 m wide and 2 m high, facing +z
        let quad = |x: f32, z: f32, w: f32| {
            [[x, 0., z], [x + w, 0., z], [x + w, 2., z], [x, 2., z]].map(|pos| Vertex { pos, normal: 0x7f00, color: 0xffffff })
        };
        let mut all = quad(0., 0., 1.).to_vec();
        all.extend(quad(-5., -3., 12.)); // the wall behind
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let vb = upload(bytemuck::cast_slice(&all), U::STORAGE | U::BLAS_INPUT | U::COPY_DST);
        let ib = upload(bytemuck::cast_slice(&[0u32, 1, 2, 0, 2, 3].repeat(2)), U::STORAGE | U::BLAS_INPUT);
        let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let mat = buf(256, U::STORAGE);
        let look = buf(crate::look::LOOK_UNIFORM_BYTES as u64, U::UNIFORM);
        let scene = RtScene::new(d, q, RtSceneInit {
            vertex_buf: &vb, index_buf: &ib, material_buf: &mat, look_buf: &look,
            kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1,
        });
        for (k, base, first_index) in [(0, 0, 0), (1, 4, 6)] {
            scene.add(RtKey::Cell(k, 0), vec![RtGeom {
                base_vertex: base, first_index, vertex_count: 4, index_count: 6, material: 0, kind: ObjectKind::Terrain as u32,
            }], Vec3::new(-5., 0., -3.), Vec3::new(7., 2., 0.));
        }
        let update = || {
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update(&mut enc, Vec3::new(0.5, 1., 3.));
            q.submit([enc.finish()]);
        };
        // rays along -z from z = 3, at x = 0.5 (the doorway) and x = 2.5 (aside)
        let rays: Vec<[f32; 8]> = [0.5, 2.5].map(|x| [x, 1., 3., 0., 0., 0., -1., 0.]).to_vec();
        let distances = || {
            let tlas = scene.tlas.lock().unwrap();
            refit::tests::shoot(&ctx, &tlas, &rays).iter().map(|h| f32::from_bits(h[1])).collect::<Vec<_>>()
        };
        let near = |got: Vec<f32>, want: [f32; 2]| assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-3), "{got:?}, not {want:?}");
        let place = |x: f32| {
            let leaf = quad(x, 0., 1.);
            q.write_buffer(&vb, 0, bytemuck::cast_slice(&leaf));
            scene.vertices_written(0, &leaf);
            update();
        };
        update();
        near(distances(), [3., 6.]);
        place(2.);
        near(distances(), [6., 3.]);
        assert_eq!(scene.moved_status()["since_start"]["first_builds"], 1);
        for step in 0..8 {
            place(if step % 2 == 0 { 0. } else { 2. });
            near(distances(), if step % 2 == 0 { [3., 6.] } else { [6., 3.] });
        }
        assert_eq!(scene.moved_status()["since_start"]["refits"], 8);
    });
}

#[test]
fn moving_parts_get_structures_apart_from_the_chunk_they_stand_in() {
    use crate::rt_scene::{RtKey, static_cells_apart};
    use crate::scene::{GpuObject, ObjectKind};
    // three models a metre apart in one 8 m cell, six vertices each; the middle one moves
    let indices: Vec<u32> = [0, 1, 2, 3, 4, 5].repeat(3);
    let objects: Vec<GpuObject> = (0..3)
        .map(|k| GpuObject::new(ObjectKind::Model, [k as f32, 0.0, 0.0], [k as f32 + 0.5, 1.0, 1.0], 6 * k, 6, 6 * k as i32))
        .collect();
    let cells = |moving: &[std::ops::Range<u32>]| static_cells_apart(&objects, &indices, 18, std::slice::from_ref(&(0..3)), false, false, moving);
    let bases = |cells: &[(RtKey, Vec<super::super::RtGeom>, glam::Vec3, glam::Vec3)]| -> Vec<Vec<u32>> {
        cells.iter().map(|c| c.1.iter().map(|g| g.base_vertex).collect()).collect()
    };
    assert_eq!(bases(&cells(&[])), [vec![0, 6, 12]]);
    let apart = cells(&[7..9]);
    assert_eq!(bases(&apart), [vec![0, 12], vec![6]]);
    assert!(apart.iter().all(|c| matches!(c.0, RtKey::StaticModel(_))));
    // a range that ends where an object's vertices begin does not reach it
    assert_eq!(bases(&cells(&[0..0, 18..30])), [vec![0, 6, 12]]);
}
