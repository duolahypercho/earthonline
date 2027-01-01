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

#[test]
fn nanite_skinned_spans_share_animation_with_velocity_shadows_and_rays() {
    const LEAF: u32 = crate::cluster_geometry::CLUSTER_TRIANGLES as u32 * 3;
    let mut vertices = Vec::new();
    let mut indices = vec![0u32; 3];
    for (part, role) in [eo_agents::M_ROLE_BODY_SKIN, eo_agents::M_ROLE_CLOTH].into_iter().enumerate() {
        let joint = (part * 2) as u8;
        for (dx, dy) in [(0., 0.), (0.08, 0.), (0., 0.12)] {
            vertices.push(AgentVertex {
                pos: [part as f32 * 2. - 1. + dx, 1. + dy, 0.],
                normal: [0,0,127,0], joints: [joint,joint+1,0,0], weights: [85,170,0,0],
                tag: eo_agents::tag_with_role(part as u32, 0, role),
                ..Default::default()
            });
        }
        indices.extend((0..LEAF).map(|i| i % 3 + 1 + 3 * part as u32));
    }
    let mesh = GpuMesh { first_index: 3, index_count: 2 * LEAF, base_vertex: -1, pad: [0,4,0], ..Default::default() };
    let model = GpuModel { meshes: [0;4], class: PERSON, ..Default::default() };
    let bones: Vec<_> = (0..8).flat_map(|j| [
        [1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,1., if j < 4 { 0. } else { 0.04 * (j - 3) as f32 }],
    ]).collect();
    let skins = Skins { models:&[model;2], meshes:&[mesh], indices:&indices, vertices:&vertices,
        bones:&bones, clip_base:[0;4], clip_frames:[2;4] };
    let start = std::time::Instant::now();
    let (table, headers) = skins.table(4096);
    eprintln!("skinned spans: two instances share one mesh, {} bytes in {:?}", table.len()*8, start.elapsed());
    assert_eq!((headers,table.len()), (2,9));
    assert_eq!(skins.table(table.len()-1).1, 0);
    let live = GpuMesh {pad:[0,4,1],..mesh};
    assert_eq!(Skins { meshes:&[live], ..skins }.table(4096).1, 0);
    assert_eq!(Skins { bones:&bones[..20], ..skins }.table(4096).1, 0);
    let page = Shader::new(parse(source()));
    page.store(&page.global("pa"), put(&page,"PaParams",page.zeros("PaParams"),"headers",V::U(headers)));
    page.store(&page.global("pa_balls"), V::L(table.iter().map(|pair| V::L(pair.map(V::U).to_vec())).collect()));
    let velocity = crate::wgsl!("sky_velocity.wgsl").split_once("struct AgVelOut").unwrap().0;
    let ray = crate::wgsl!("rt_skin.wgsl").split_once("// BEGIN LIVE PORTRAIT").unwrap().0;
    let code = format!("{}\n{}\n{velocity}\n{ray}",crate::wgsl!("agents_types.wgsl"),crate::wgsl!("agents_common.wgsl"));
    let stage = Shader::new(parse(&code));
    let input = |s:&Shader, ty:&str, fields:&[(&str,V)]| {
        fields.iter().fold(s.zeros(ty), |v,(field,x)| put(s,ty,v,field,x.clone()))
    };
    stage.store(&stage.global("ag"),input(&stage,"AgParams",&[("clip_frames",V::L(vec![V::U(2);4]))]));
    stage.store(&stage.global("ag_models"),V::L(vec![input(&stage,"AgModel",&[("model_class",V::U(PERSON))]);2]));
    stage.store(&stage.global("ag_meshes"),V::L(vec![input(&stage,"AgMesh",&[("joints",V::U(4))])]));
    stage.store(&stage.global("ag_bones"),V::L(bones.iter().map(|r| V::vec(r)).collect()));
    stage.store(&stage.global("sk_vtx"),V::L(bytemuck::cast_slice::<_, u32>(&vertices).iter().copied().map(V::U).collect()));
    let fields = |id:u32, phase:f32| [
        ("rot",V::vec(&[0.,0.,0.,1.])), ("pos",V::vec(&[3.*id as f32,0.,0.])),
        ("scale",V::F(1.)), ("steer",V::F(2.)), ("anim",V::F(phase)),
    ];
    let agents = |phase:f32| V::L((0..2).map(|id| put(&stage,"AgAgent",input(&stage,"AgAgent",&fields(id,phase)),"model",V::U(id))).collect());
    stage.store(&stage.global("ag_prev"),V::L((0..2).map(|id| put(&stage,"AgPrevAgent",input(&stage,"AgPrevAgent",&fields(id,0.)),"valid",V::U(1))).collect()));
    for id in 0..2 {
        let phase = 0.125 + id as f32 * 0.125;
        let a = input(&page,"PaAgent",&fields(id,phase));
        let ball = page.call("pa_ball",vec![a.clone(),V::vec(&table[id as usize].map(f32::from_bits))]).unwrap();
        let job = input(&stage,"SkJob",&[("entry",V::U(id))]);
        for part in 0..2 {
            let x = id as f32 * 3. + part as f32 * 2. - 1.;
            let select = |first| page.call("pa_span",vec![a.clone(), V::U(0),V::U(first), V::U(mesh.index_count),
                V::U(mesh.base_vertex as u32),ball.clone(),V::vec(&[4.,0.,0.,-4.*x]),V::vec(&[0.,2.,0.,-2.])]).unwrap();
            assert_eq!(select(0), V::L(vec![V::U(0),V::U(2*LEAF)]), "mismatched command must fall back");
            let span = select(mesh.first_index);
            assert_eq!(span, V::L(vec![V::U(part*LEAF),V::U((part+1)*LEAF)]));
            let mut planes = vec![V::vec(&[0.,0.,0.,1.]);6];
            planes[0] = V::vec(&[1.,0.,0.,0.25-x]);
            planes[1] = V::vec(&[-1.,0.,0.,0.25+x]);
            page.store(&page.global("pa_camera"), input(&page,"PaCamera",&[
                ("planes", V::L(planes)), ("counts", V::L(vec![V::U(2),V::U(1),V::U(2),V::U(headers)])),
            ]));
            let camera = |person, base| page.call("pa_camera_span", vec![
                person, V::U(0), V::U(mesh.first_index), V::U(mesh.index_count), V::U(base),
            ]).unwrap();
            let selected = camera(a.clone(), mesh.base_vertex as u32);
            assert_eq!(&selected.list()[..2], span.list());
            assert_eq!(selected.list()[2].u(), 1);
            let full = V::L(vec![V::U(0),V::U(2*LEAF),V::U(0)]);
            assert_eq!(camera(a.clone(), 0), full);
            let unsupported = put(&page, "PaAgent", a.clone(), "clip", V::U(4));
            assert_eq!(camera(unsupported, mesh.base_vertex as u32), full);
            for &raw in &indices[(mesh.first_index + span.list()[0].u()) as usize..][..3] {
                let k=raw.checked_add_signed(mesh.base_vertex).unwrap();
                let v=&vertices[k as usize];
                let pos=V::vec(&v.pos);
                let joints=V::L(v.joints.map(|j| V::U(j.into())).to_vec());
                let weights=V::vec(&v.weights.map(|w| f32::from(w)/255.));
                let world = |time| {
                    stage.store(&stage.global("ag_agents"),agents(time));
                    let pose = stage.call("ag_pose",vec![V::U(id),pos.clone(),V::vec(&[0.,0.,1.]),joints.clone(),weights.clone(),V::U(v.tag)]).unwrap();
                    pose.list()[stage.member("AgPose","world")].clone()
                };
                let previous=world(0.);
                let now=world(phase);
                assert_ne!(now,previous);
                let ray_pose=stage.call("sk_baked_pose",vec![job.clone(),V::U(k)]).unwrap();
                assert_eq!(now,ray_pose.list()[stage.member("AgPose","world")]);
                let old=stage.call("ag_prev_world",vec![V::U(id),pos,joints,weights,V::U(v.tag),now,V::vec(&[99.;3])]).unwrap();
                assert_eq!(old,previous);
            }
        }
    }
}

#[test]
fn nanite_skinned_camera_unions_instances_without_rewriting_other_views_gpu() {
    use crate::{GpuContext, GpuOptions};
    use bytemuck::Zeroable;
    use wgpu::BufferUsages as U;
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite skinned camera: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    const LEAF: u32 = crate::cluster_geometry::CLUSTER_TRIANGLES as u32 * 3;
    let mesh = GpuMesh { first_index: 3, index_count: 2 * LEAF, base_vertex: -1, pad: [0,2,0], ..Default::default() };
    let model = GpuModel { meshes: [0;4], class: PERSON, ..Default::default() };
    let mut vertices = Vec::new();
    let mut indices = vec![0u32; 3];
    for part in 0..2u32 {
        for (dx,dy) in [(0.,0.),(0.1,0.),(0.,0.1)] {
            vertices.push(AgentVertex {
                pos:[2. * part as f32 - 1. + dx, 0.9 + dy, 0.],
                joints:[part as u8,0,0,0], weights:[255,0,0,0], ..Default::default()
            });
        }
        indices.extend((0..LEAF).map(|k| 1 + 3 * part + k % 3));
    }
    let bones = [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]].repeat(2);
    let skins = Skins { models:&[model;2], meshes:&[mesh], indices:&indices, vertices:&vertices,
        bones:&bones, clip_base:[0;4], clip_frames:[1;4] };
    let table = SkinTable::new(d, &skins, true, None);
    assert_eq!((table.meshes,table.leaves), (1,2));
    let buffer = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:None, contents, usage,
    });
    let from = U::STORAGE | U::COPY_SRC | U::COPY_DST;
    let inst = eo_agents::GpuAgent { rot:[0.,0.,0.,1.], scale:1., ..Default::default() };
    let agents = buffer(bytemuck::cast_slice(&[inst;2]), U::STORAGE | U::COPY_DST);
    let visible = buffer(bytemuck::cast_slice(&[0u32,1 | (1<<28)]), U::STORAGE);
    let mut p = super::super::AgParams::zeroed();
    p.counts = [2,1,2,2];
    p.planes[0] = [1.,0.,0.,-0.5];
    p.planes[1] = [-1.,0.,0.,1.5];
    let params = buffer(bytemuck::bytes_of(&p), U::UNIFORM);
    let command = [2*LEAF, 2, 3, u32::MAX, 0];
    let other = [24,1,30,7,8];
    let original = [command, other, command, other, command];
    let cmds = buffer(bytemuck::cast_slice(&original), from);
    let mut totals = [0u32;12];
    totals[1] = 2 * (2*LEAF / 3) + 8;
    let stats = buffer(bytemuck::cast_slice(&totals), from);
    let filter = CameraCull::new(d, table, &agents, &cmds, &visible, &params, &stats).unwrap();
    let check = |dx, clip, expected: [u32;5]| {
        let second = eo_agents::GpuAgent { model:1, pos:[dx,0.,0.], clip, ..inst };
        ctx.queue.write_buffer(&agents, 0, bytemuck::cast_slice(&[inst, second]));
        ctx.queue.write_buffer(&cmds, 0, bytemuck::cast_slice(&original));
        ctx.queue.write_buffer(&stats, 0, bytemuck::cast_slice(&totals));
        let stage = d.create_buffer(&wgpu::BufferDescriptor { label:None,
            size:cmds.size() + 20, usage:U::MAP_READ | U::COPY_DST, mapped_at_creation:false });
        let mut enc = d.create_command_encoder(&Default::default());
        filter.begin(&mut enc);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            filter.encode(&mut pass, 1);
        }
        enc.copy_buffer_to_buffer(&cmds,0,&stage,0,cmds.size());
        enc.copy_buffer_to_buffer(&stats,4,&stage,cmds.size(),4);
        enc.copy_buffer_to_buffer(&filter.counts,0,&stage,cmds.size()+4,16);
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx,&stage).unwrap());
        assert_eq!(&words[..5], &expected);
        assert_eq!(&words[5..25], original[1..].as_flattened());
        let omitted = 2 * (command[0]-expected[0])/3;
        assert_eq!(&words[25..], &[totals[1]-omitted,1,2,u32::from(omitted != 0),omitted]);
    };
    check(0., 0, [LEAF,2,3+LEAF,u32::MAX,0]);
    check(2., 0, command); // second copy needs the other half
    check(0., 4, command); // unknown motion cannot use the baked bound
}

#[test]
fn nanite_skinned_live_rig_requires_matching_palette_and_all_lods() {
    const LEAF: u32 = crate::cluster_geometry::CLUSTER_TRIANGLES as u32 * 3;
    let mesh = GpuMesh { index_count: LEAF * 2, pad: [1, 2, 1], ..Default::default() };
    let model = GpuModel { meshes: [0, 1, 0, NO_MESH], class: PERSON, ..Default::default() };
    let vertices = [
        AgentVertex { pos: [-1., 1., 0.], weights: [255, 0, 0, 0], ..Default::default() },
        AgentVertex { pos: [1., 1., 0.], joints: [1, 0, 0, 0], weights: [255, 0, 0, 0], ..Default::default() },
    ];
    let indices: Vec<u32> = (0..2 * LEAF).map(|i| i / LEAF).collect();
    let bones = [[1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,1.,0.]].repeat(3);
    let skins = Skins { models: &[model], meshes: &[mesh; 2], indices: &indices, vertices: &vertices,
        bones: &bones, clip_base: [0; 4], clip_frames: [1; 4] };
    let mut table = skins.table(4096).0;
    let ordinary = table.clone();
    assert_eq!(table[0][1], 0);
    let rig = [0, 1, 2];
    for invalid in [[0, 0, 2], [0, 1, 1], [1, 1, 2]] {
        assert!(LivePages::install(&skins, &mut table, 4096, invalid).is_none());
    }
    let foreign = GpuMesh { pad: [0, 2, 1], ..mesh };
    assert!(LivePages::install(&Skins { meshes: &[mesh, foreign], ..skins }, &mut table, 4096, rig).is_none());
    assert!(LivePages::install(&skins, &mut table, 14, rig).is_none());
    assert_eq!(table, ordinary, "no half-installed rig");
    let mut pages = LivePages::install(&skins, &mut table, 15, rig).unwrap();
    assert_eq!(table.len(), 15);
    assert_eq!(table[3][0], LIVE | 2);
    assert_eq!(table[6][0], LIVE | 2);
    assert!(pages.refit(&bones[4..]).is_none());
    let mut pose = bones[3..].to_vec();
    pose[0][3] = 5.;
    assert!(pages.refit(&pose).unwrap() >= 4.);
    for lod in [0, 4] {
        assert_eq!(f32::from_bits(pages.leaves[lod][0]), 4.);
        assert_eq!(f32::from_bits(pages.leaves[lod + 2][0]), 1.);
    }
    pages.refit(&bones[3..]).unwrap();
    assert_eq!(pages.leaves, table[pages.first..], "the last pose must not leak into the next");
}

#[test]
fn nanite_skinned_live_pose_moves_camera_and_sun_page_commands_together_gpu() {
    use crate::{GpuContext, GpuOptions};
    use bytemuck::Zeroable;
    use wgpu::BufferUsages as U;
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP live skin page GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    const LEAF: u32 = crate::cluster_geometry::CLUSTER_TRIANGLES as u32 * 3;
    let model = GpuModel { meshes: [0; 4], class: PERSON, ..Default::default() };
    let mesh = GpuMesh { first_index: 3, index_count: 2 * LEAF, base_vertex: -1, pad: [0,2,1], ..Default::default() };
    let mut vertices = Vec::new();
    let mut indices = vec![0u32; 3];
    for (j, role) in [eo_agents::M_ROLE_BODY_SKIN, eo_agents::M_ROLE_CLOTH].into_iter().enumerate() {
        for (x,y) in [(0.,0.),(0.08,0.),(0.,0.08)] {
            vertices.push(AgentVertex {
                pos: [2. * j as f32 - 1. + x, 0.8 + y, 0.],
                joints: [j as u8, 0, 0, 0], weights: [255,0,0,0],
                tag: eo_agents::tag_with_role(j as u32, 0, role), ..Default::default()
            });
        }
        indices.extend((0..LEAF).map(|i| 1 + 3 * j as u32 + i % 3));
    }
    let rest = [[1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,1.,0.]].repeat(2);
    let skins = Skins { models: &[model], meshes: &[mesh], indices: &indices, vertices: &vertices,
        bones: &rest, clip_base: [0; 4], clip_frames: [1; 4] };
    let rig = Some([0,0,2]);
    let off = SkinTable::new(d, &skins, false, rig);
    assert!(off.live.is_none() && off.leaves == 0);
    let table = SkinTable::new(d, &skins, true, rig);
    assert_eq!((table.meshes,table.leaves), (1,2));
    let buffer = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    let agent = eo_agents::GpuAgent { rot: [0.,0.,0.,1.], scale: 1., ..Default::default() };
    let agents = buffer(bytemuck::bytes_of(&agent), U::STORAGE | U::COPY_DST);
    let visible = buffer(bytemuck::cast_slice(&[0u32;9]), U::STORAGE);
    let mut p = super::super::AgParams::zeroed();
    p.counts = [1,1,1,1];
    p.planes[0] = [1.,0.,0.,-0.5];
    p.planes[1] = [-1.,0.,0.,1.5];
    let params = buffer(bytemuck::bytes_of(&p), U::UNIFORM);
    let mut views = [[0f32; 64]; 11];
    views[3][0] = 2.;
    views[3][12] = -2.;
    views[3][5] = 1.;
    // Slot 7 misses the bounded pose. The unbounded fallback still draws it.
    views[10] = views[3];
    views[10][12] = -100.;
    let pages = buffer(bytemuck::cast_slice(views.as_flattened()), U::UNIFORM);
    let full = [2*LEAF,1,3,u32::MAX,0];
    let original = [full,[0;5],full];
    let cmds = buffer(bytemuck::cast_slice(&original), U::STORAGE | U::COPY_SRC | U::COPY_DST);
    let mut totals = [0u32;12];
    totals[1] = 2*LEAF/3;
    let stats = buffer(bytemuck::cast_slice(&totals), U::STORAGE | U::COPY_DST);
    let sun = PeopleCull::new(d, &table, &agents, &cmds, &visible, &pages, 1, 1);
    let camera = CameraCull::new(d, table, &agents, &cmds, &visible, &params, &stats).unwrap();
    let read = |rows: &[[f32;4]], expected: [u32;5], fallback: bool| {
        camera.upload_pose(&ctx.queue, rows);
        ctx.queue.write_buffer(&cmds, 0, bytemuck::cast_slice(&original));
        ctx.queue.write_buffer(&stats, 0, bytemuck::cast_slice(&totals));
        let stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 60, usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        camera.begin(&mut enc);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            camera.encode(&mut pass, 1);
        }
        sun.encode(&ctx.queue, &mut enc, 0x81);
        sun.copy_caster_classes(&mut enc, &stage, 52);
        enc.copy_buffer_to_buffer(&sun.cmds, 7 * crate::DRAW_ARGS_BYTES + 4, &stage, 56, 4);
        enc.copy_buffer_to_buffer(&cmds, 0, &stage, 0, 20);
        enc.copy_buffer_to_buffer(&sun.cmds, 0, &stage, 20, 20);
        enc.copy_buffer_to_buffer(&camera.counts, 16, &stage, 40, 12);
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx,&stage).unwrap());
        assert_eq!(&words[..5], &expected);
        let mut shadow = expected;
        shadow[4] = 1;
        assert_eq!(&words[5..10], &shadow);
        assert_eq!(&words[10..13], &[1, (full[0] - expected[0]) / 3, u32::from(fallback)]);
        let classes: [u8; 4] = if fallback { [0, 0x81, 0x81, 0] } else { [1, 0, 0x81, 0x81] };
        assert_eq!(words[13].to_le_bytes(), classes);
        assert_eq!(words[14], u32::from(fallback), "slot 7 issued instances");
    };
    let cloth = [LEAF, 1, 3+LEAF, u32::MAX, 0];
    read(&rest, cloth, false);
    let mut moved = rest.clone();
    moved[0][3] = 2.;
    moved[3][3] = -2.;
    read(&moved, [LEAF,1,3,u32::MAX,0], false);
    moved[0][3] = f32::NAN;
    read(&moved, full, true);
    assert_eq!(camera.status()["live_palette"]["valid"], false);
    read(&rest, cloth, false);
    let report = &camera.status()["live_palette"];
    assert_eq!(report["valid"], true);
    assert_eq!(report["uploads"], 4);
    assert_eq!(report["fallbacks"], 1);
    // A supported draw after recovery must not overwrite the provenance
    // of the invalid draw now arriving through the asynchronous ring.
    read(&rest, cloth, false);
    let recovered = camera.status();
    assert_eq!(recovered["live_palette"]["uploads"], 5);
    assert_eq!(recovered["live_palette"]["valid"], true);
    let sample = &recovered["sample"];
    assert_eq!(sample["age"], 2);
    assert_eq!(sample["palette_at_cull"]["uploads"], 3);
    assert_eq!(sample["palette_at_cull"]["valid"], false);
    assert_eq!(sample["live_source_commands"], 1);
    assert_eq!(sample["live_bounds_commands"], 0);
    assert_eq!(sample["live_fallback_commands"], 1);
    // A non-standard clip remains unbounded even with a valid upload.
    let cabin = eo_agents::GpuAgent { clip: 4, ..agent };
    ctx.queue.write_buffer(&agents, 0, bytemuck::bytes_of(&cabin));
    read(&rest, full, true);
    let next = &camera.status()["sample"];
    assert_eq!(next["palette_at_cull"]["uploads"], 4);
    assert_eq!(next["palette_at_cull"]["valid"], true);
    assert_eq!(next["live_bounds_commands"], 1);
    assert_eq!(next["live_fallback_commands"], 0);
}
