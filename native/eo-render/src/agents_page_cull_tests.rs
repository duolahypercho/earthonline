//! The people's balls against the vertex stage's own skinning (`ag_pose`), run
//! on the processor (wgsl_cpu): no vertex of any frame or blend leaves its ball.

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

fn parse(source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    module
}

fn put(s: &Shader, of: &str, v: V, name: &str, to: V) -> V {
    let V::L(mut l) = v else { panic!("not a struct") };
    l[s.member(of, name)] = to;
    V::L(l)
}

/// Two turns and a stretch about a moved point, as one joint's three rows.
fn joint(rng: &mut Rng) -> [[f32; 4]; 3] {
    let (a, b) = (rng.f(-3.2, 3.2), rng.f(-3.2, 3.2));
    let (s, c) = a.sin_cos();
    let (t, d) = b.sin_cos();
    let size = rng.f(0.8, 1.2);
    let m = [[c, -s * d, s * t], [s, c * d, -c * t], [0.0, t, d]];
    std::array::from_fn(|r| [m[r][0] * size, m[r][1] * size, m[r][2] * size, rng.f(-0.6, 0.6) + if r == 1 { 0.8 } else { 0.0 }])
}

#[test]
fn the_people_cull_validates() {
    parse(source());
}

#[test]
fn no_skinned_vertex_leaves_the_ball_of_its_model() {
    let mut stage = Shader::new(parse(&format!("{}\n{}\n{}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), crate::wgsl!("agents_shadow.wgsl"))));
    let kernel = Shader::new(parse(source()));
    let mut rng = Rng(0x1234_5671);
    const JOINTS: u32 = 6;
    let clip_frames = [3u32, 4, 2, 2];
    let clip_base = [0u32, 3, 7, 9];
    let (mut worst, mut checked) = (0.0f32, 0);
    for round in 0..40 {
        // one mesh of one person: its bake behind 2 joints' worth of other rows
        let skeleton = 2u32;
        let mut bones = vec![[0.0f32; 4]; skeleton as usize * 3];
        for _ in 0..11 * JOINTS {
            bones.extend(joint(&mut rng));
        }
        let vertices: Vec<AgentVertex> = (0..60)
            .map(|_| {
                let first = rng.f(0.0, 255.0) as u8;
                let second = 255 - first;
                AgentVertex {
                    pos: [rng.f(-0.5, 0.5), rng.f(0.0, 1.8), rng.f(-0.3, 0.3)],
                    joints: std::array::from_fn(|_| (rng.f(0.0, JOINTS as f32 - 0.01)) as u8),
                    weights: [first, second, 0, 0],
                    ..AgentVertex::default()
                }
            })
            .collect();
        let indices: Vec<u32> = (0..vertices.len() as u32).collect();
        let mesh = GpuMesh { first_index: 0, index_count: 60, glass_first: 60, glass_count: 0, base_vertex: 0, pad: [skeleton, JOINTS, 0] };
        let model = GpuModel { meshes: [0, NO_MESH, NO_MESH, NO_MESH], class: PERSON, ..GpuModel::default() };
        let skins = Skins { models: &[model], meshes: &[mesh], indices: &indices, vertices: &vertices, bones: &bones, clip_base, clip_frames };
        let ball = skins.balls()[0];
        assert!(ball[1] > 0.0, "a baked person is bounded");

        stage.store(&stage.global("ag_bones"), V::L(bones.iter().map(|r| V::vec(r)).collect()));
        let params = stage.zeros("AgParams");
        let params = put(&stage, "AgParams", params, "clip_frames", V::L(clip_frames.map(V::U).to_vec()));
        let params = put(&stage, "AgParams", params, "clip_base", V::L(clip_base.map(V::U).to_vec()));
        stage.store(&stage.global("ag"), params);
        let gm = stage.zeros("AgModel");
        let gm = put(&stage, "AgModel", gm, "meshes", V::L(vec![V::U(0); 4]));
        let gm = put(&stage, "AgModel", gm, "model_class", V::U(PERSON));
        stage.store(&stage.global("ag_models"), V::L(vec![gm]));
        let m = stage.zeros("AgMesh");
        let m = put(&stage, "AgMesh", m, "skeleton", V::U(skeleton));
        let m = put(&stage, "AgMesh", m, "joints", V::U(JOINTS));
        stage.store(&stage.global("ag_meshes"), V::L(vec![m]));

        // the instance: anywhere, turned, scaled, between frames and blends
        let pos = [rng.f(-30.0, 30.0), rng.f(0.0, 5.0), rng.f(-30.0, 30.0)];
        let turn: [f32; 4] = std::array::from_fn(|_| rng.f(-1.0, 1.0));
        let long = turn.iter().map(|v| v * v).sum::<f32>().sqrt();
        let rot = turn.map(|v| v / long);
        let scale = rng.f(0.7, 1.4);
        let clip = round % 4;
        let steer = if round % 5 == 0 { rng.f(1.0, 2.5) } else { rng.f(-0.5, 0.9) };
        let a = stage.zeros("AgAgent");
        let a = put(&stage, "AgAgent", a, "pos", V::vec(&pos));
        let a = put(&stage, "AgAgent", a, "rot", V::vec(&rot));
        let a = put(&stage, "AgAgent", a, "scale", V::F(scale));
        let a = put(&stage, "AgAgent", a, "clip", V::U(clip));
        let a = put(&stage, "AgAgent", a, "steer", V::F(steer));
        let a = put(&stage, "AgAgent", a, "speed", V::F(rng.f(0.0, 1.0)));
        let a = put(&stage, "AgAgent", a, "anim", V::F(rng.f(-3.0, 30.0)));
        let a = put(&stage, "AgAgent", a, "clip_phase", V::F(rng.f(-3.0, 30.0)));
        stage.store(&stage.global("ag_agents"), V::L(vec![a]));

        let b = kernel.zeros("PaAgent");
        let b = put(&kernel, "PaAgent", b, "pos", V::vec(&pos));
        let b = put(&kernel, "PaAgent", b, "rot", V::vec(&rot));
        let b = put(&kernel, "PaAgent", b, "scale", V::F(scale));
        let b = put(&kernel, "PaAgent", b, "clip", V::U(clip));
        let world_ball = kernel.call("pa_ball", vec![b.clone(), V::vec(&ball)]).unwrap().floats();
        assert!(world_ball[3] > 0.0);

        for v in &vertices {
            let p = V::vec(&v.pos);
            let joints = V::L(v.joints.iter().map(|&j| V::U(u32::from(j))).collect());
            let weights = V::vec(&v.weights.map(|w| f32::from(w) / 255.0));
            let pose = stage.call("ag_pose", vec![V::U(0), p, V::vec(&[0.0, 1.0, 0.0]), joints, weights, V::U(0)]).unwrap();
            let world = pose.list()[stage.member("AgPose", "world")].floats();
            let far = (0..3).map(|k| (world[k] - world_ball[k]).powi(2)).sum::<f32>().sqrt();
            assert!(far <= world_ball[3], "round {round} clip {clip}: {far} of {}", world_ball[3]);
            worst = worst.max(far / world_ball[3]);
            checked += 1;
        }
        // a pose past the plain clips, and a live palette, are not bounded
        let cabin = put(&kernel, "PaAgent", b, "clip", V::U(259));
        assert_eq!(kernel.call("pa_ball", vec![cabin, V::vec(&ball)]).unwrap().floats()[3], 0.0);
        let live = GpuMesh { pad: [skeleton, JOINTS, 1], ..mesh };
        assert_eq!(Skins { meshes: &[live], ..skins }.balls()[0][1], 0.0);
    }
    // and a page far from a ball does not meet it
    let far = kernel.call("pa_meets", vec![V::vec(&[0.0; 3]), V::F(2.0), V::vec(&[0.25, 0.0, 0.0, -10.0]), V::vec(&[0.0, 0.0, 0.25, 0.0])]).unwrap();
    assert_eq!(far, V::B(false));
    eprintln!("people balls: {checked} vertices, the furthest at {worst:.2} of the radius");
}
