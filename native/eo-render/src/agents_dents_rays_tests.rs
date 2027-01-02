//! The traced copies' vertices, on the processor.
use super::*;
use eo_agents::automotive::dent_stream::{WheelSolid, car_block, clamp_to_wheels, gradients, word_offsets};

const FULL: u32 = 65535;

/// A bonnet's worth of cage points, pushed in at one corner.
fn dented() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, [WheelSolid; 4]) {
    let points: Vec<[f32; 3]> = (0..60).map(|i| [(i % 5) as f32 * 0.4 - 0.8, (i / 5 % 3) as f32 * 0.35 + 0.3, 2.1 - (i / 15) as f32 * 0.3]).collect();
    let moved: Vec<[f32; 3]> = points.iter().map(|p| {
        let near = (1.0 - (Vec3::from(*p) - Vec3::new(0.6, 0.6, 2.1)).length() / 1.2).max(0.0);
        [0.04 * near, -0.05 * near, -0.26 * near]
    }).collect();
    let mut wheels = [WheelSolid::default(); 4];
    wheels[0] = WheelSolid { centre: [-0.8, 0.33, 1.35], radius: 0.33, half_width: 0.11 };
    wheels[1] = WheelSolid { centre: [0.8, 0.33, 1.35], radius: 0.33, half_width: 0.11 };
    (points, moved, wheels)
}

fn block() -> Vec<[u32; 4]> {
    let (points, moved, wheels) = dented();
    car_block(&moved, &gradients(&points, &moved), &wheels, &[])
}

/// Weights of the vertex between four points.
fn words(a: u32) -> Words {
    [a | (30_000 << 16), (a + 1) | (20_000 << 16), (a + 5) | (10_000 << 16), (a + 15) | ((FULL - 60_000) << 16)]
}

fn vertex(p: Vec3, n: Vec3) -> Vertex {
    let q = (n * 127.0).round();
    Vertex { pos: p.to_array(), normal: u32::from_le_bytes([q.x as i8 as u8, q.y as i8 as u8, q.z as i8 as u8, 0]), color: 0x0180_4020 }
}

#[test]
fn a_vertex_moves_as_the_cage_says() {
    let (points, moved, wheels) = dented();
    let block = block();
    let mut most = 0.0f32;
    for a in 0..44u32 {
        let w = words(a);
        let rest = w.iter().fold(Vec3::ZERO, |p, w| p + Vec3::from(points[(w & 0xffff) as usize]) * ((w >> 16) as f32 / FULL as f32));
        let mut want = [word_offsets(&[w], &moved)[0]];
        clamp_to_wheels(&[rest.to_array()], &mut want, &wheels, 0.0, 0.0);
        let want = Vec3::from(want[0]);
        let got = bend(&w, &block, rest, Vec3::Z).map_or(Vec3::ZERO, |(p, _)| p - rest);
        assert!((got - want).length() < 1e-5, "{a}: {got} for {want}");
        most = most.max(got.length());
    }
    assert!(most > 0.15, "the corner is pushed in {most} m");
}

#[test]
fn a_normal_turns_with_its_surface() {
    // one gradient everywhere: x' = x + 0.3 z, so the plane facing +z leans
    let j = [0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let block = car_block(&[[0.1, 0.0, 0.0]; 60], &[j; 60], &[WheelSolid::default(); 4], &[]);
    let (_, side) = bend(&words(3), &block, Vec3::ZERO, Vec3::X).unwrap();
    // tangents (0.3, 0, 1) and (0, 1, 0) of the plane x = 0 bent
    assert!(side.dot(Vec3::new(0.3, 0.0, 1.0).normalize()).abs() < 1e-5 && (side.length() - 1.0).abs() < 1e-5, "{side}");
    let (_, front) = bend(&words(3), &block, Vec3::ZERO, Vec3::Z).unwrap();
    assert!((front - Vec3::Z).length() < 1e-5, "the plane z = 0 only slides: {front}");
}

#[test]
fn a_vertex_no_dent_reaches_is_the_same_bytes() {
    let block = block();
    // a rigid vertex (a wheel's), and one whose cage points did not move
    let far = car_block(&[[0.0; 3]; 60], &[[0.0; 9]; 60], &[WheelSolid::default(); 4], &[]);
    for (w, b) in [([0; DENT_WEIGHTS], &block), (words(4), &far)] {
        let v = Vertex { pos: [0.123, 4.5, -6.7], normal: 0x7f81_2345, color: 0x0102_0304 };
        assert_eq!(bend_vertex(&v, &w, b), v);
    }
    let v = vertex(Vec3::new(0.4, 0.65, 2.1), Vec3::Z);
    let bent = bend_vertex(&v, &words(8), &block);
    assert!(bent.pos != v.pos && bent.color == v.color, "its paint and its tag stay");
}

fn car(model: u32) -> RtAgentInstance {
    RtAgentInstance { pos: [0.0; 3], rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, model, color: 0, flags: 0, card_actor: None }
}

/// Models 3 (caged, mesh 0), 4 (no cage, mesh 1).
fn rays() -> DentedRays {
    let stream = DentStream { meshes: vec![0, NO_STREAM], weights: (0..10).map(words).collect(), models: Vec::new(), cuts: Vec::new() };
    let sources = [Source { model: 3, mesh: 0, from: vec![103, 101, 105] }, Source { model: 4, mesh: 1, from: vec![200] }];
    DentedRays::new(&stream, &sources, |mesh| [100, 200][mesh as usize]).unwrap()
}

#[test]
fn a_car_keeps_its_id_until_its_damage_changes() {
    let (rays, block) = (rays(), block());
    assert_eq!(rays.words[&3], [words(3), words(1), words(5)], "each traced vertex has its own words");
    assert!(!rays.words.contains_key(&4) && rays.largest() == 3);
    let draw = |agent, key, rev| DentDraw { agent, key, rev, block: &block };
    let vehicles = [car(3), car(4), car(3), car(3)];
    rays.list(vec![2, 5, 9, 11]);
    rays.set_with(true, &[draw(9, 90, 1), draw(5, 50, 1), draw(2, 20, 1), draw(7, 70, 1)], &vehicles);
    let first = rays.cars();
    assert_eq!(first.iter().map(|c| (c.key, c.model)).collect::<Vec<_>>(), [(90, 3), (20, 3)], "not the uncaged one, nor one that is not traced");
    assert_eq!(rays.placed(), [(2, first[0].id), (0, first[1].id)]);
    // the next frame: no car dented until it is said, then the same ids
    rays.list(vec![2, 5, 9, 11]);
    assert!(rays.placed().is_empty());
    rays.set_with(true, &[draw(2, 20, 1), draw(9, 90, 2)], &vehicles);
    let next = rays.cars();
    assert_eq!(next.iter().map(|c| c.key).collect::<Vec<_>>(), [20, 90]);
    assert_eq!(next[0].id, first[1].id);
    assert!(next[1].id != first[0].id && next[1].id >= FIRST_ID, "struck again: another copy");
    let whole = [vertex(Vec3::new(0.0, 0.6, 2.0), Vec3::Z); 3];
    let bent = rays.bent(next[1].id, &whole).unwrap();
    assert!(bent.iter().zip(&whole).all(|(b, w)| b.pos != w.pos));
    assert!(rays.bent(first[0].id, &whole).is_none() && rays.bent(next[1].id, &whole[..2]).is_none());
    // the lab's off side, and a car with scuffs alone
    rays.set_with(false, &[draw(2, 20, 1)], &vehicles);
    assert!(rays.cars().is_empty() && rays.placed().is_empty());
    let scuffs = car_block(&[], &[], &[WheelSolid::default(); 4], &[]);
    rays.set_with(true, &[DentDraw { agent: 2, key: 20, rev: 3, block: &scuffs }], &vehicles);
    assert!(rays.cars().is_empty());
}

#[test]
fn two_cars_at_one_distance_do_not_take_a_copy_from_each_other() {
    let (rays, block) = (rays(), block());
    let draw = |agent: u32| DentDraw { agent, key: u64::from(agent), rev: 1, block: &block };
    let vehicles = [car(3); 6];
    rays.list((0..6).collect());
    rays.set_with(true, &[0, 1, 2, 3, 4].map(draw), &vehicles);
    let ids = |r: &DentedRays| { let mut v: Vec<u32> = r.cars().iter().map(|c| c.id).collect(); v.sort_unstable(); v };
    let first = ids(&rays);
    rays.set_with(true, &[0, 1, 2, 4, 3].map(draw), &vehicles);
    assert_eq!(ids(&rays), first);
    // one that is clearly nearer does
    rays.set_with(true, &[4, 5, 0, 1, 2, 3].map(draw), &vehicles);
    assert!(rays.cars().iter().any(|c| c.key == 4) && rays.cars().len() == MAX_CARS);
}

/// The shader's own `ag_dent`, run on the processor, against `bend`: over the dent, beside it
/// and against a tyre, for normals that face every way.
#[test]
fn the_traced_vertex_is_where_the_shader_draws_it() {
    use crate::wgsl_cpu::{Shader, V};
    use wgpu::naga;
    let text = format!("{}\n{}\n{}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::wgsl!("agents_shadow.wgsl"));
    let text = crate::agents_dents::splice(&text).unwrap();
    let shader = Shader::new(naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text))));
    let with = |of: &str, members: &[(&str, V)]| {
        let V::L(mut all) = shader.zeros(of) else { panic!("{of}") };
        for (name, v) in members {
            all[shader.member(of, name)] = v.clone();
        }
        V::L(all)
    };
    let rows = |rows: &[[u32; 4]]| V::L(rows.iter().map(|r| V::L(r.iter().map(|&x| V::U(x)).collect())).collect());
    // agent 5 is dented, its block after eight rows of the table; its second mesh is mesh 2,
    // whose vertices start at 100 in the library and at row 1 of the weights
    let block = block();
    let mut cars = vec![[0; 4]; 8];
    cars[1][1] = 8;
    cars.extend_from_slice(&block);
    let sets: Vec<Words> = (0..44).map(words).collect();
    let mut weights = vec![[0, 0, 1, 0]];
    weights.extend_from_slice(&sets);
    shader.store(&shader.global("ag"), with("AgParams", &[("misc", rows(&[[0, 0, crate::agents_dents::MISC_DENTS_LIVE, 0]]).list()[0].clone())]));
    shader.store(&shader.global("ag_agents"), V::L((0..6).map(|i| with("AgAgent", &[("model", V::U(u32::from(i == 5)))])).collect()));
    shader.store(&shader.global("ag_models"), V::L((0..2).map(|i| with("AgModel", &[("meshes", rows(&[[0, 2 * i, 0, 0]]).list()[0].clone())])).collect()));
    shader.store(&shader.global("ag_meshes"), V::L((0..3).map(|i| with("AgMesh", &[("base_vertex", V::I(if i == 2 { 100 } else { 0 }))])).collect()));
    shader.store(&shader.global("ag_dent_cars"), rows(&cars));
    shader.store(&shader.global("ag_dent_weights"), rows(&weights));
    let (points, ..) = dented();
    let (mark, mut moved, mut turned, mut held) = (shader.mark(), 0, 0, 0);
    for (i, w) in sets.iter().enumerate() {
        for n in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::Z, Vec3::new(0.48, 0.6, 0.64)] {
            // where the cage has the vertex, and in the right front tyre's tread
            let rest = w.iter().fold(Vec3::ZERO, |p, w| p + Vec3::from(points[(w & 0xffff) as usize]) * ((w >> 16) as f32 / FULL as f32));
            for p in [rest, Vec3::new(0.78, 0.45, 1.685 + 0.002 * i as f32)] {
                let (sp, sn) = (shader.alloc(V::vec(&p.to_array())), shader.alloc(V::vec(&n.to_array())));
                shader.call("ag_dent", vec![V::U(5 | 1 << 28), V::U(100 + i as u32), sp.clone(), sn.clone()]);
                let (sp, sn) = (Vec3::from_slice(&shader.load(&sp).floats()), Vec3::from_slice(&shader.load(&sn).floats()));
                shader.forget(mark);
                let (q, m) = bend(w, &block, p, n).unwrap_or((p, n));
                assert!((q - sp).length() < 2e-6 && (m - sn).length() < 2e-6, "{i}, {n}: {q} {m}, the shader's {sp} {sn}");
                moved += usize::from((q - p).length() > 0.05);
                turned += usize::from((m - n).length() > 0.02);
                let free = w.iter().fold(Vec3::ZERO, |d, w| d + (w >> 16) as f32 / FULL as f32 * row(&block, BLOCK_HEADER_ROWS + POINT_ROWS * (w & 0xffff) as usize).truncate());
                held += usize::from((q - p - free).length() > 1e-3);
            }
        }
    }
    assert!(moved > 50 && turned > 50 && held > 10, "{moved} moved, {turned} turned, {held} held off a tyre");
}
