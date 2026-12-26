//! The bound of the grass page cull against the vertex stage's own text, run on
//! the CPU: no vertex of any blade stands further from its root than `gc_reach`.

use wgpu::naga;

use super::super::Shape;
use crate::look::{NATURE_ALL, ShaderFeatures, with_shader_features};
use crate::wgsl_cpu::{Shader, V};

/// The culled caster's module, as play builds it.
fn shader(photoreal: bool) -> Shader {
    let features = ShaderFeatures { nature: NATURE_ALL, clump_sward: true, natural_grass: true, ..ShaderFeatures::ALL };
    let source = with_shader_features(features, || {
        super::super::super::sward::with_lawn_photoreal(photoreal, || super::source(&Shape::Clump.source(super::super::super::draw_wgsl())))
    });
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    let mut s = Shader::new(module);
    // (the camera's projection: only `cs_off`'s own clip is told apart below)
    s.stub("zstab_project", V::vec(&[0.0, 0.0, 0.0, 1.0]));
    s
}

/// A fixed sequence, so a failure repeats.
struct Rng(u64);
impl Rng {
    fn word(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (self.0 >> 32) as u32
    }
    fn to(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * (self.word() as f32 / u32::MAX as f32)
    }
}

fn set(s: &Shader, v: &mut V, of: &str, name: &str, to: V) {
    let V::L(l) = v else { panic!("no struct") };
    l[s.member(of, name)] = to;
}

#[test]
fn no_blade_vertex_leaves_the_reach_of_its_root() {
    for photoreal in [true, false] {
        let s = shader(photoreal);
        let mut r = Rng(7);
        let (mut drawn, mut closest) = (0u32, 0.0f32);
        for case in 0..600 {
            let root = [r.to(-20.0, 20.0), r.to(-1.0, 3.0), r.to(-20.0, 20.0)];
            let height = r.to(0.02, 0.35);
            let mut tuft = s.zeros("LbTuft");
            set(&s, &mut tuft, "LbTuft", "pos_h", V::vec(&[root[0], root[1], root[2], height]));
            // any normal and edge lean, steep ones too
            set(&s, &mut tuft, "LbTuft", "norm_xz", V::U(r.word()));
            // open ground, canopy, and the foot of a wall (above 1.5)
            let lush = if case % 4 == 0 { r.to(2.0, 3.0) } else { r.to(0.0, 1.0) };
            set(&s, &mut tuft, "LbTuft", "lush_ring", V::F(lush));
            set(&s, &mut tuft, "LbTuft", "w_scale", V::F(r.to(0.3, 3.0)));
            set(&s, &mut tuft, "LbTuft", "seed", V::F(r.to(0.0, 1.0)));
            set(&s, &mut tuft, "LbTuft", "to_crown", V::vec(&[r.to(-0.15, 0.15), r.to(-0.15, 0.15)]));
            set(&s, &mut tuft, "LbTuft", "wear", V::vec(&[r.to(0.0, 1.0), r.to(0.0, 1.0)]));
            for field in ["dan_col", "dai_col", "weed_col", "stalk_col", "leaf_drift", "clover_p"] {
                let x = r.to(0.0, 1.0);
                set(&s, &mut tuft, "LbTuft", field, V::F(x));
            }
            for field in ["pigment", "growth"] {
                let x = r.word();
                set(&s, &mut tuft, "LbTuft", field, V::U(x));
            }
            // near and far eyes: the far ones reach the width floor by distance
            let away = if case % 3 == 0 { 40.0 } else { 6.0 };
            let eye = V::vec(&[root[0] + r.to(-away, away), root[1] + r.to(0.1, 2.0), root[2] + r.to(-away, away)]);
            // a storm, and feet on and beside the tuft
            let wind = V::vec(&[r.to(-18.0, 18.0), r.to(-18.0, 18.0), r.to(0.0, 3.0), r.to(0.0, 1.0)]);
            let mut bend = s.zeros("LbBendU");
            let feet = case % 5;
            let impulses = (0..16)
                .map(|_| V::vec(&[root[0] + r.to(-0.5, 0.5), root[1] + r.to(-1.0, 1.0), root[2] + r.to(-0.5, 0.5), r.to(0.1, 1.0)]))
                .collect();
            set(&s, &mut bend, "LbBendU", "params", V::vec(&[feet as f32, r.to(0.0, 0.4), 0.0, 0.0]));
            set(&s, &mut bend, "LbBendU", "impulses", V::L(impulses));
            s.store(&s.global("lb_tufts"), V::L(vec![tuft.clone()]));
            let reach = s.call("gc_reach", vec![tuft, eye.clone(), wind.clone(), bend.clone()]).unwrap().f();
            let clock = V::F(r.to(0.001, 500.0));
            for vi in 0..60 {
                let out = s.call("grass_pose", vec![V::U(vi), V::U(0), eye.clone(), clock.clone(), wind.clone(), bend.clone()]).unwrap();
                let out = out.list();
                if out[s.member("LbOut", "clip")].floats()[2] == 2.0 {
                    continue;
                }
                let world = out[s.member("LbOut", "world")].floats();
                let far = world.iter().zip(root).map(|(w, o)| (w - o) * (w - o)).sum::<f32>().sqrt();
                assert!(far <= reach, "case {case} vertex {vi} (photoreal {photoreal}): {far} m from the root, reach {reach}");
                drawn += 1;
                closest = closest.max(far / reach);
            }
        }
        assert!(drawn > 10_000, "{drawn} vertices drawn");
        eprintln!("grass reach (photoreal {photoreal}): {drawn} vertices, the furthest at {closest:.2} of the bound");
    }
}

#[test]
fn a_page_a_point_of_the_ball_is_on_keeps_the_tuft() {
    let s = shader(true);
    let mut r = Rng(11);
    let mut kept = [0u32; 2];
    for _ in 0..3000 {
        // an orthographic page seen along a slanted sun: two rows of clip x, y
        let turn = r.to(0.0, 6.3);
        let size = r.to(0.1, 0.4);
        let row_x = [turn.cos() * size, 0.0, turn.sin() * size, r.to(-2.0, 2.0)];
        let row_y = [-turn.sin() * size * 0.6, size * 0.8, turn.cos() * size * 0.6, r.to(-2.0, 2.0)];
        let center = [r.to(-8.0, 8.0), r.to(-2.0, 2.0), r.to(-8.0, 8.0)];
        let radius = r.to(0.05, 2.0);
        let keeps = s.call("gc_meets", vec![V::vec(&center), V::F(radius), V::vec(&row_x), V::vec(&row_y)]).unwrap() == V::B(true);
        kept[usize::from(keeps)] += 1;
        for _ in 0..40 {
            let p = [r.to(-1.0, 1.0), r.to(-1.0, 1.0), r.to(-1.0, 1.0)];
            if p.iter().map(|p| p * p).sum::<f32>() > 1.0 {
                continue;
            }
            let at: Vec<f32> = center.iter().zip(p).map(|(c, p)| c + p * radius).collect();
            let on = |row: [f32; 4]| (row[0] * at[0] + row[1] * at[1] + row[2] * at[2] + row[3]).abs() <= 1.0;
            assert!(keeps || !(on(row_x) && on(row_y)), "a point on the page was left out");
        }
    }
    assert!(kept[0] > 100 && kept[1] > 100, "both outcomes: {kept:?}");
}
