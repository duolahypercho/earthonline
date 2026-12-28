//! Without a device but for one: the switch, the text it leaves alone, the numbers of the shader's
//! own functions run on the CPU, the wheels found in view, a passing car against the open shutter;
//! on the card a painted wheel turned.
use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::motion_blur::{MotionBlurParams, MotionBlurPass, shader_source};
use crate::wgsl_cpu::{Shader, V};
use eo_agents::{AgentVertex, GpuMesh, GpuModel};
use wgpu::naga;

fn shaped() -> [ShaderFeatures; 4] {
    let all = ShaderFeatures { motion_blur: true, ..ShaderFeatures::ALL };
    [ShaderFeatures { motion_blur: true, ..ShaderFeatures::NONE }, all, ShaderFeatures { foliage_velocity: true, ..all }, ShaderFeatures { foliage_velocity: false, ..all }]
}

#[test]
fn wheel_blur_is_on_in_play_and_off_it_leaves_the_text() {
    let [on, off] = SWITCHES.map(str::to_owned);
    assert!(!launched_in(&["--motion-blur".into()], false) && launched_in(&["--play".into()], true));
    assert!(launched_in(std::slice::from_ref(&on), false) && !launched_in(&[on.clone(), off.clone()], true) && launched_in(&[off, on], false));
    // 180 degrees: -v to +v, v being `shutter_scale` of the frame's way, is half a frame
    assert_eq!(2.0 * crate::motion_blur::DEFAULT_SHUTTER_SCALE, 0.5);
    for f in shaped() {
        with_shader_features(f, || {
            let bare = format!("{}\n{}", crate::look::look_common_source(), crate::look::sf_select(crate::wgsl!("motion_blur.wgsl")));
            assert!(with_enabled(false, shader_source) == bare, "off, the blur's text is as it was");
            assert!(!bare.contains("wb_") && with_enabled(true, shader_source).contains("fn wb_gather"));
        });
    }
}

#[test]
fn wheel_blur_source_validates_and_its_rows_match() {
    for f in shaped() {
        let src = with_shader_features(f, || with_enabled(true, shader_source));
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{e:?}"));
        for (name, size) in [("WbWheels", std::mem::size_of::<Wheels>()), ("WbWheel", std::mem::size_of::<Wheel>())] {
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap();
            let naga::TypeInner::Struct { span, .. } = ty.inner else { panic!("{name}") };
            assert_eq!(span as usize, size, "{name}");
        }
        assert!(src.contains(&format!("const WB_MAX: u32 = {MAX}u;")));
    }
}

fn shader() -> Shader {
    let f = ShaderFeatures { motion_blur: true, ..ShaderFeatures::NONE };
    let src = with_shader_features(f, || with_enabled(true, shader_source));
    Shader::new(naga::front::wgsl::parse_str(&src).unwrap())
}

const R: f32 = 0.33;

/// A rolling wheel stands still where it meets the road and its top runs at twice the car's
/// speed; its hub goes with the car.
#[test]
fn wheel_blur_rolls_on_the_road() {
    let s = shader();
    let turn = 0.02; // small: the arc is then as long as its chord
    let moved = [0.0, 0.0, turn * R]; // forward is +z, and the axle +x
    let now = |at: [f32; 3], share: f32| -> [f32; 3] {
        let v = s.call("wb_now", vec![V::vec(&at), V::vec(&[1.0, 0.0, 0.0]), V::F(turn), V::vec(&moved), V::F(share)]).unwrap().floats();
        [v[0], v[1], v[2]]
    };
    let gone = |at: [f32; 3]| -> f32 {
        // the way from where the point here at the shutter's start is now, to where the one at its end is
        let (a, b) = (now(at, -0.5), now(at, 0.5));
        a[2] - b[2]
    };
    let car = turn * R;
    assert!(gone([0.0, -R, 0.0]).abs() < 0.01 * car, "the contact point: {}", gone([0.0, -R, 0.0]));
    assert!((gone([0.0, R, 0.0]) / car - 2.0).abs() < 0.01, "the top");
    assert!((gone([0.0, 0.0, 0.0]) / car - 1.0).abs() < 0.01, "the hub");
    // half a turn of a wheel held still brings the point across, and never off its circle
    let half = s.call("wb_now", vec![V::vec(&[0.1, R, 0.0]), V::vec(&[1.0, 0.0, 0.0]), V::F(std::f32::consts::TAU), V::vec(&[0.0; 3]), V::F(0.5)]).unwrap().floats();
    assert!((half[0] - 0.1).abs() < 1e-5 && (half[1] + R).abs() < 1e-5 && half[2].abs() < 1e-5, "{half:?}");
}

/// Which surface a wheel's pixel is: its face, the ground seen between its spokes and its tread
/// are the wheel's; a fender in front and the road beside it are not.
#[test]
fn wheel_blur_tells_the_wheel_from_what_is_in_front_of_it() {
    let s = shader();
    // the eye looks along -z at a wheel 3 m away whose axle points at it
    let (hub, half) = ([0.0, 0.0, -3.0, R], 0.11);
    let at = |x: f32, y: f32, z: f32| {
        let ray = [x / 3.0, y / 3.0, -1.0];
        s.call("wb_point", vec![V::vec(&hub), V::vec(&[0.0, 0.0, 1.0, half]), V::vec(&[0.0, 1.0, 0.0]), V::vec(&ray), V::F(z)]).unwrap().floats()
    };
    let face = 3.0 - half;
    assert_eq!(at(0.1, 0.1, face)[3], 1.0, "the rim");
    assert_eq!(at(0.1, 0.1, face + 0.05)[3], 1.0, "a spoke set back");
    assert_eq!(at(0.1, 0.1, 9.0)[3], 1.0, "the ground between the spokes");
    assert_eq!(at(0.1, 0.2, face - 0.03)[3], 0.0, "a fender 3 cm in front");
    assert_eq!(at(0.1, 0.1, 1.5)[3], 0.0, "a person walking by");
    assert_eq!(at(0.5, 0.0, 3.0)[3], 0.0, "beside the wheel");
    assert_eq!(at(0.0, 0.95 * R, face + 0.04)[3], 1.0, "the tyre's round shoulder");
    assert_eq!(at(0.0, 0.95 * R, 9.0)[3], 0.0, "the road seen past that shoulder");
    assert_eq!(at(0.0, (0.005 - R) * 3.0 / face, face)[3], 0.0, "the road and the shadow at the contact patch");
    let p = at(0.1, 0.1, 9.0);
    assert!((p[2] - half).abs() < 1e-5, "the point is on the face: {p:?}");
    // the same wheel from the front: the axle across the view, the tread toward the eye
    let tread = |x: f32, z: f32| {
        s.call("wb_point", vec![V::vec(&hub), V::vec(&[1.0, 0.0, 0.0, half]), V::vec(&[0.0, 1.0, 0.0]), V::vec(&[x / z, 0.0, -1.0]), V::F(z)]).unwrap().floats()[3]
    };
    assert_eq!(tread(0.05, 3.0 - R), 2.0, "the tread");
    assert_eq!(tread(0.4, 3.0 - R), 0.0, "the road beside the tread");
}

/// A car under power sinks its hub 3 cm: the road then lies inside the tyre's circle and is still the
/// road (it was drawn as a black plate that ran along under the wheel); the tyre down there is not.
#[test]
fn wheel_blur_leaves_the_road_under_a_squatting_tyre() {
    let s = shader();
    let up = [0.0, 1.0, 0.0];
    // the eye 1.4 m over the road, 4 m beside the wheel; neighbours 2 mm apart
    let (eye, d) = (Vec3::new(4.0, 1.4, 0.0), 0.002);
    let faces = |at: &dyn Fn(f32, f32) -> Vec3| {
        let q = |a: f32, b: f32| V::vec(&(at(a, b) - eye).to_array());
        s.call("wb_faces_up", vec![q(0.0, 0.0), q(-d, 0.0), q(d, 0.0), q(0.0, d), q(0.0, -d), V::vec(&up)]).unwrap().f() > 0.6
    };
    assert!(faces(&|a, b| Vec3::new(-b, 0.0, a)), "the road, seen from the side");
    assert!(faces(&|a, b| Vec3::new(-b, 0.0, a + if a > 0.0 { 0.4 } else { 0.0 })), "the road at an edge");
    assert!(!faces(&|a, b| Vec3::new(0.11, 0.05 + b, a)), "the tyre's side");
    // the tread 20 degrees off its foot, from behind the car
    let tread = |a: f32, b: f32| {
        let t = 20f32.to_radians() + b / R;
        Vec3::new(a, R - R * t.cos(), -R * t.sin())
    };
    let from = Vec3::new(0.0, 1.4, -4.0);
    let q = |a: f32, b: f32| V::vec(&(tread(a, b) - from).to_array());
    let up_there = s.call("wb_faces_up", vec![q(0.0, 0.0), q(-d, 0.0), q(d, 0.0), q(0.0, d), q(0.0, -d), V::vec(&up)]).unwrap().f();
    assert!(up_there < 0.0, "the tyre's tread faces down: {up_there}");
}

fn car(pos: [f32; 3], speed: f32) -> GpuAgent {
    GpuAgent { pos, rot: [0.0, 0.0, 0.0, 1.0], speed, scale: 1.0, ..Default::default() }
}

fn four() -> Vec<Option<[Disc; 4]>> {
    let d = |x: f32, z: f32| Disc { hub: [x, R, z], radius: R, half: 0.11, ..Disc::default() };
    vec![Some([d(0.8, 1.4), d(-0.8, 1.4), d(0.8, -1.4), d(-0.8, -1.4)]), None]
}

#[test]
fn wheel_blur_finds_the_turning_wheels_in_view() {
    let size = (1920, 1080);
    let mut cam = Camera::new(glam::Vec3::new(0.0, 1.5, 0.0), 0.3, -0.1, 16.0 / 9.0);
    cam.fov_y_deg = 60.0;
    let ahead = cam.forward();
    let spot = |d: f32| { let p = cam.eye + ahead * d; [p.x, 0.0, p.z] };
    let discs = four();
    let near = in_view(&discs, &[car(spot(8.0), 20.0)], &cam, size);
    assert_eq!(near.head[0], 4);
    let vp = cam.view_proj();
    for w in &near.list[..4] {
        // the car stands along z: its forward is +z, its left +x
        assert!((w.pace[0] - 20.0 / R).abs() < 1e-3 && (w.pace[3] - 20.0).abs() < 1e-4 && w.axle[0] > 0.999);
        let hub = glam::Vec3::new(w.hub[0], w.hub[1], w.hub[2]);
        let clip = vp * (cam.eye + hub).extend(1.0);
        let px = [(clip.x / clip.w * 0.5 + 0.5) * 1920.0, (0.5 - clip.y / clip.w * 0.5) * 1080.0];
        assert!(w.rect[0] < px[0] && px[0] < w.rect[2] && w.rect[1] < px[1] && px[1] < w.rect[3]);
        // the shader's own axes (`wb_pixel`) put the hub where the camera does
        let (r, u) = (glam::Vec4::from(near.right), glam::Vec4::from(near.up));
        let deep = hub.dot(glam::Vec4::from(near.ahead).truncate());
        let mine = [(hub.dot(r.truncate()) * r.w / deep * 0.5 + 0.5) * 1920.0, (0.5 - hub.dot(u.truncate()) * u.w / deep * 0.5) * 1080.0];
        assert!((mine[0] - px[0]).abs() < 0.05 && (mine[1] - px[1]).abs() < 0.05 && (deep - clip.w).abs() < 1e-3, "{mine:?} {px:?}");
        // every point of the tyre lies in the wheel's rectangle
        for k in 0..64 {
            let (sin, cos) = (k as f32 / 64.0 * std::f32::consts::TAU).sin_cos();
            for side in [-0.11, 0.11] {
                let c = vp * (cam.eye + hub + glam::Vec3::new(side, R * sin, R * cos)).extend(1.0);
                let q = [(c.x / c.w * 0.5 + 0.5) * 1920.0, (0.5 - c.y / c.w * 0.5) * 1080.0];
                assert!(q[0] >= w.rect[0] - 0.5 && q[0] <= w.rect[2] + 0.5 && q[1] >= w.rect[1] - 0.5 && q[1] <= w.rect[3] + 0.5, "{q:?} {:?}", w.rect);
            }
        }
    }
    let none = |cars: &[GpuAgent]| in_view(&discs, cars, &cam, size).head[0];
    assert_eq!(none(&[car(spot(-8.0), 20.0)]), 0, "behind the eye");
    assert_eq!(none(&[car(spot(900.0), 20.0)]), 0, "too small to see");
    assert_eq!(none(&[GpuAgent { model: 1, ..car(spot(8.0), 20.0) }]), 0, "no wheels");
    let many: Vec<GpuAgent> = (0..40).map(|i| car(spot(6.0 + i as f32), 15.0)).collect();
    let full = in_view(&discs, &many, &cam, size);
    assert_eq!(full.head[0] as usize, MAX);
    let deep = |w: &Wheel| glam::Vec3::new(w.hub[0], w.hub[1], w.hub[2]).dot(ahead);
    assert!(full.list.windows(2).all(|p| deep(&p[0]) <= deep(&p[1]) + 1e-3), "the largest first");
    // a steered front wheel turns its axle, a rear one does not
    let turned = in_view(&discs, &[GpuAgent { steer: 0.5, ..car(spot(8.0), 5.0) }], &cam, size);
    assert_eq!(turned.list[..4].iter().filter(|w| (w.axle[0] - 0.5f32.cos()).abs() < 1e-4 && (w.axle[2] + 0.5f32.sin()).abs() < 1e-4).count(), 2);
}

/// At 10, 30, 60 and 100 mph, drawn at 30, 60 and 120 frames a second: wherever a wheel of five
/// or ten spokes turns far enough a frame to look as if it ran backward, the spokes left in the
/// smear are faint; at 10 mph at 60 frames they are whole.
#[test]
fn wheel_blur_leaves_no_backward_spin() {
    let s = shader();
    let open = crate::motion_blur::DEFAULT_SHUTTER_SCALE;
    let half = |spin: f32, disc: u32| s.call("wb_half_turn", vec![V::F(spin), V::F(open), V::U(disc)]).unwrap().f();
    // the share of the spokes' contrast left after a box smear over `2 * h`
    let left = |h: f32, spokes: f32| {
        let x = h * spokes;
        if x.abs() < 1e-4 { 1.0 } else { (x.sin() / x).abs() }
    };
    let mut old_worst = 0.0f32;
    for spokes in [5.0f32, 10.0] {
        let pitch = std::f32::consts::TAU / spokes;
        for fps in [30.0f32, 60.0, 120.0] {
            for mph in [10.0f32, 30.0, 60.0, 100.0] {
                let spin = mph * 0.44704 / R / fps;
                let backward = spin % pitch > 0.5 * pitch;
                let h = half(spin, 1);
                assert!((half(-spin, 1) + h).abs() < 1e-5, "reverse mirrors forward");
                if backward {
                    assert!(left(h, spokes) < 0.25, "{spokes} spokes, {mph} mph at {fps} fps: {} left", left(h, spokes));
                    old_worst = old_worst.max(left(half(spin, 0), spokes));
                }
            }
        }
    }
    assert!(old_worst > 0.8, "without the disc the backward spokes show: {old_worst}");
    assert!(left(half(10.0 * 0.44704 / R / 60.0, 1), 5.0) > 0.95, "slow wheels keep their spokes");
}

/// The caliper's arc is taken from its corners, and a pixel on it (or on the disc behind it
/// in that arc) is left alone while the spokes in front of it are not.
#[test]
fn wheel_blur_leaves_the_caliper_still() {
    // behind the hub (-z), 40 degrees either side, between 9 and 16 cm out
    let at = |deg: f32, r: f32| { let a = deg.to_radians(); [r * a.sin(), r * a.cos()] };
    let [middle, half, r_in, r_out] = arc(&[at(140.0, 0.09), at(180.0, 0.16), at(220.0, 0.16), at(220.0, 0.09)]).unwrap();
    assert!((middle.abs() - std::f32::consts::PI).abs() < 0.15 && (half - 0.7).abs() < 0.15 && (r_in - 0.09).abs() < 1e-5 && (r_out - 0.16).abs() < 1e-5, "{middle} {half}");
    assert!(arc(&[]).is_none());
    let s = shader();
    // a left wheel: axle +x, up +y, forward +z; the caliper's face 3 cm outboard of the hub
    let still = |p: [f32; 3]| {
        let v = s.call("wb_still", vec![V::vec(&p), V::vec(&[1.0, 0.0, 0.0]), V::vec(&[0.0, 1.0, 0.0]), V::vec(&[middle, half, r_in, r_out]), V::vec(&[1.0, 0.03, 0.0, 0.0])]).unwrap();
        matches!(v, V::B(true))
    };
    assert!(still([0.03, 0.0, -0.13]), "its face");
    assert!(still([-0.02, 0.02, -0.12]), "the disc behind it");
    assert!(!still([0.09, 0.0, -0.13]), "a spoke in front of it");
    assert!(!still([0.03, 0.0, 0.13]), "the other side of the hub");
    assert!(!still([0.03, 0.0, -0.3]), "the tyre behind");
}

/// The discs come from the parts of the mesh that turn.
#[test]
fn wheel_blur_measures_the_tyres_on_the_mesh() {
    let v = |x: f32, y: f32, z: f32, part: u32| AgentVertex { pos: [x, y, z], tag: part << 16, ..Zeroable::zeroed() };
    let vertices = vec![v(9.0, 9.0, 9.0, 1), v(0.9, 0.66, 1.4, 1), v(0.68, 0.33, 1.4, 1), v(5.0, 5.0, 5.0, 0), v(0.8, 2.0, 1.4, 5)];
    let lib = Library {
        vertices, indices: vec![0, 1, 2, 3],
        meshes: vec![GpuMesh { first_index: 0, index_count: 4, base_vertex: 1, ..Zeroable::zeroed() }],
        models: vec![
            GpuModel { meshes: [0; 4], wheel: [[0.8, 0.33, 1.4, 7.0], [0.0; 4], [0.0; 4], [0.0; 4]], class: CLASS_VEHICLE, wheel_radius: 0.33, ..Default::default() },
            GpuModel { meshes: [0; 4], class: eo_agents::CLASS_PERSON, wheel_radius: 0.33, ..Default::default() },
            GpuModel { meshes: [0; 4], class: CLASS_VEHICLE, wheel_radius: 0.0, ..Default::default() },
        ],
        ..Default::default()
    };
    let d = discs(&lib);
    let w = d[0].unwrap()[0];
    assert!((w.radius - 0.33).abs() < 1e-5 && (w.half - 0.12).abs() < 1e-5, "{w:?}");
    assert!(d[1].is_none() && d[2].is_none());
}

/// (graphics card) A painted wheel with five spokes, turned by one spoke while the shutter is
/// open, comes out as a ring; standing still it is the picture that went in, and so is everything
/// beside it and a bar in front of it.
#[test]
fn wheel_blur_smears_spokes_into_a_ring() {
    let opts = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
        eprintln!("skipped: no graphics card");
        return;
    };
    let (w, h) = (256u32, 256u32);
    let mut cam = Camera::new(glam::Vec3::ZERO, 0.0, 0.0, 1.0);
    cam.near = 0.05;
    let discs = vec![Some([Disc { hub: [0.0; 3], radius: R, half: 0.1, ..Disc::default() }, Disc::default(), Disc::default(), Disc::default()])];
    // the car stands across the view: its axle points at the eye
    let across = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
    let deep = R / (cam.fov_y_deg.to_radians() * 0.5).tan() / 0.8;
    let wheels = |speed: f32| {
        let mut all = in_view(&discs, &[GpuAgent { rot: across.to_array(), ..car([0.0, 0.0, -deep], speed) }], &cam, (w, h));
        assert_eq!(all.head[0], 1);
        all.list[0].pace[1..].fill(0.0); // it turns on the spot
        all
    };
    let (cx, cy) = (128.0f32, 128.0f32);
    let reach = 0.8 * 128.0 * deep / (deep - 0.1); // the face is nearer than the hub
    let polar = |x: u32, y: u32| { let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy); (dx.hypot(dy) / reach, dy.atan2(dx)) };
    let bar = |x: u32| (60..68).contains(&x);
    let paint = |x: u32, y: u32| -> [f32; 4] {
        let (r, a) = polar(x, y);
        if bar(x) { return [0.0, 0.0, 1.0, 3.0]; }
        if r > 1.0 { return [0.0, 1.0, 0.0, 5.0]; }
        let spoke = (a * 5.0).cos() > 0.0;
        if spoke { [1.0, 1.0, 1.0, 7.0] } else { [0.1, 0.1, 0.1, 7.0] }
    };
    let depth = |x: u32, y: u32| if bar(x) { 0.5 * deep } else if polar(x, y).0 > 1.0 { 4.0 * deep } else { deep - 0.1 };
    let dt = 1.0 / 60.0;
    let run = |speed: f32| with_shader_features(ShaderFeatures { motion_blur: true, ..ShaderFeatures::NONE }, || with_enabled(true, || {
        let mb = MotionBlurPass::new(&ctx.device);
        mb.set_wheels(&ctx.queue, &wheels(speed));
        crate::motion_blur::tests::picture(&ctx, &mb, &cam, (w, h), dt, MotionBlurParams { shutter_scale: 0.5, ..Default::default() }, &|_, _| (65000.0, 65000.0), &depth, &paint)
    }));
    let still = run(0.0);
    // one spoke (72 degrees) while the shutter is open
    let turned = run(std::f32::consts::TAU / 5.0 / (0.5 * dt) * R);
    let (mut lo, mut hi, mut sharp) = (f32::MAX, 0.0f32, Vec::new());
    for y in 0..h {
        for x in 0..w {
            let (i, (r, _)) = ((y * w + x) as usize, polar(x, y));
            let want = paint(x, y);
            assert!((0..4).all(|c| (still[i][c] - want[c]).abs() < 1e-3), "standing still, ({x},{y}): {:?}", still[i]);
            assert!((turned[i][3] - want[3]).abs() < 0.01, "alpha at ({x},{y})");
            if bar(x) || r > 1.05 { assert!((0..3).all(|c| (turned[i][c] - want[c]).abs() < 0.02), "beside the wheel ({x},{y}): {:?}", turned[i]); }
            if (0.45..0.6).contains(&r) && !bar(x) {
                lo = lo.min(turned[i][0]);
                hi = hi.max(turned[i][0]);
                if !(0.3..0.8).contains(&turned[i][0]) { sharp.push((x, y, r, turned[i][0])); }
            }
        }
    }
    println!("the ring at half the radius: {lo:.3} to {hi:.3}, the spokes were 0.1 and 1.0");
    println!("still sharp (x, y, share of the radius, value): {} pixels, {:.2?}", sharp.len(), &sharp[..sharp.len().min(12)]);
    assert!(lo > 0.3 && hi < 0.8, "{lo} {hi}");
}

/// A car drives across the view: what the blur makes of one picture, beside the picture painted
/// 128 times while the shutter is open and averaged. With the wheels on, the spokes are a ring and
/// the tyre's edge is as soft as the car's; the pixels beside the wheel stay as they were.
#[test]
fn wheel_blur_of_a_passing_car_matches_the_open_shutter() {
    const N: usize = 72;
    let size = (N as u32, N as u32);
    let mut cam = Camera::new(glam::Vec3::ZERO, 0.0, 0.0, 1.0);
    cam.near = 0.05;
    // from some metres away, where the wheel's face and its hub move alike
    cam.fov_y_deg = 15.0;
    let discs = vec![Some([Disc { hub: [0.0; 3], radius: R, half: 0.1, ..Disc::default() }, Disc::default(), Disc::default(), Disc::default()])];
    // the car stands across the view: its axle points at the eye
    let across = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
    let tan = (cam.fov_y_deg.to_radians() * 0.5).tan();
    let deep = R / tan / 0.5;
    let face = deep - 0.1;
    let to_px = 0.5 * N as f32 / tan;
    // 36 degrees of turn a frame
    let dt = 1.0 / 60.0;
    let speed = 0.2 * std::f32::consts::PI * R / dt;
    let wheels = in_view(&discs, &[GpuAgent { rot: across.to_array(), ..car([0.0, 0.0, -deep], speed) }], &cam, size);
    assert_eq!(wheels.head[0], 1);
    let side = glam::Vec3::from_slice(&wheels.list[0].pace[1..]).dot(cam.right()).signum();
    let moved = side * speed * dt * 0.5 * to_px / face;

    let f = ShaderFeatures { motion_blur: true, ..ShaderFeatures::NONE };
    let src = with_shader_features(f, || with_enabled(true, shader_source));
    let s = Shader::new(naga::front::wgsl::parse_str(&src).unwrap());
    let set = |of: &str, name: &str, member: &str, v: V| {
        let V::Ptr(slot, _) = s.global(name) else { unreachable!() };
        s.store(&V::Ptr(slot, vec![s.member(of, member)]), v);
    };
    let n = N as f32;
    set("MotionBlurUniform", "mb", "size", V::vec(&[n, n, 1.0 / n, 1.0 / n]));
    set("MotionBlurUniform", "mb", "tiles", V::vec(&[5.0, 5.0, 0.5, 48.0]));
    set("MotionBlurUniform", "mb", "cfg", V::vec(&[9.0, cam.near, cam.far, 1.0]));
    let vp = V::L(cam.view_proj().to_cols_array_2d().iter().map(|c| V::vec(c)).collect());
    set("Sky", "skyu", "vp", vp.clone());
    set("Sky", "skyu", "prev_vp", vp);
    set("Sky", "skyu", "taa", V::vec(&[1.0, 10.0, 0.1, dt]));
    set("WbWheels", "wb", "ahead", V::vec(&wheels.ahead));
    set("WbWheels", "wb", "right", V::vec(&wheels.right));
    set("WbWheels", "wb", "up", V::vec(&wheels.up));
    let V::Ptr(slot, _) = s.global("wb") else { unreachable!() };
    let list = s.member("WbWheels", "list");
    let w = &wheels.list[0];
    for (name, v) in [("hub", w.hub), ("axle", w.axle), ("pace", w.pace), ("rect", w.rect)] {
        s.store(&V::Ptr(slot, vec![list, 0, s.member("WbWheel", name)]), V::vec(&v));
    }

    // metres on the wheel's face from its hub: x to the right, y up
    let at = |k: usize| (((k % N) as f32 + 0.5 - 0.5 * n) * face / to_px, (0.5 * n - (k / N) as f32 - 0.5) * face / to_px);
    // The picture `t` frames from now, and whether the car is there: a wheel of five spokes that
    // rolls, a red body behind and above it, a green road.
    let paint = |k: usize, t: f32| -> ([f32; 3], bool) {
        let (mx, my) = at(k);
        let mx = mx - side * speed * dt * t;
        if mx.hypot(my) <= R {
            let a = my.atan2(mx) + side * speed * dt * t / R;
            let c = if mx.hypot(my) > 0.7 * R { 0.02 } else if (a * 5.0).cos() > 0.0 { 1.0 } else { 0.05 };
            ([c; 3], true)
        } else if my > 0.0 && mx.abs() < 1.8 * R { ([0.6, 0.1, 0.1], true) } else { ([0.1, 0.5, 0.1], false) }
    };
    let far = 1.5 * deep;
    let depth = |k: usize| if paint(k, 0.0).1 { face } else { far };
    let rev_z = |z: f32| cam.near / (cam.far - cam.near) * (cam.far / z - 1.0);
    s.picture("mb_depth", N, (0..N * N).map(|k| V::F(rev_z(depth(k)))).collect());
    s.picture("mb_src", N, (0..N * N).map(|k| { let c = paint(k, 0.0).0; V::vec(&[c[0], c[1], c[2], 1.0]) }).collect());
    s.picture("mb_tile_in", 5, vec![V::vec(&[moved, 0.0, 0.0, 0.0]); 25]);
    let pack = |v: &[f32]| u32::from(crate::ambient_bake::f16_bits(v[0])) | u32::from(crate::ambient_bake::f16_bits(v[1])) << 16;
    let run = |on: bool| -> Vec<Vec<f32>> {
        set("WbWheels", "wb", "head", V::L([u32::from(on), 0, 0, 0].map(V::U).to_vec()));
        // the first pass's own rule for a wheel's pixel
        let speeds = (0..N * N).map(|k| {
            let mut bits = pack(&[if paint(k, 0.0).1 { moved } else { 0.0 }, 0.0]) & !0x10000;
            let hit = s.call("wb_find", vec![V::vec(&[(k % N) as f32 + 0.5, (k / N) as f32 + 0.5]), V::F(depth(k))]).unwrap();
            if hit.list()[0] != V::I(-1) {
                let v = s.call("wb_hub_px", vec![V::I(0)]).unwrap().floats();
                assert!((v[0] - moved).abs() < 0.25 && v[1].abs() < 1e-3, "{v:?} {moved}");
                bits = pack(&v) & !0x10000 | 0x10000;
            }
            V::L(vec![V::U(bits), V::U(0), V::U(0), V::U(1)])
        });
        s.picture("mb_vel_px_in", N, speeds.collect());
        s.picture("mb_out", N, vec![V::vec(&[0.0; 4]); N * N]);
        for k in 0..N * N { s.enter("mb_blur", vec![V::L(vec![V::U((k % N) as u32), V::U((k / N) as u32), V::U(0)])]); }
        s.picture_px("mb_out").iter().map(V::floats).collect()
    };
    let (with, without) = (run(true), run(false));
    // inside the rim, the tyre's edge, the car and the road around it
    let (mut sums, mut count) = ([[0f64; 2]; 3], [0f64; 3]);
    for k in 0..N * N {
        let (mx, my) = at(k);
        let out = mx.hypot(my) / R;
        let zone = if out < 0.6 { 0 } else if (0.8..1.0).contains(&out) { 1 } else if (1.02..1.4).contains(&out) { 2 } else { continue };
        let mut truth = [0f32; 3];
        for i in 0..128 {
            // this frame is the middle of the time the blur draws, half a frame each way
            let c = paint(k, (i as f32 + 0.5) / 128.0 - 0.5).0;
            for i in 0..3 { truth[i] += c[i] / 128.0; }
        }
        let off = |v: &[f32]| (0..3).map(|c| f64::from((v[c] - truth[c]).abs())).sum::<f64>() / 3.0;
        sums[zone][0] += off(&with[k]);
        sums[zone][1] += off(&without[k]);
        count[zone] += 1.0;
    }
    let mean = [0, 1, 2].map(|z| sums[z].map(|v| v / count[z]));
    if let Ok(to) = std::env::var("EO_WHEEL_BLUR_PPM") {
        // for the eye: the picture, the straight blur, the wheels' blur
        let still: Vec<Vec<f32>> = (0..N * N).map(|k| paint(k, 0.0).0.to_vec()).collect();
        let mut out = format!("P3 {} {N} 255\n", 3 * N);
        for y in 0..N { for p in [&still, &without, &with] { for x in 0..N { for c in 0..3 { out += &format!("{} ", (p[y * N + x][c].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u32); } } } }
        std::fs::write(to, out).unwrap();
    }
    println!("the hub moves {:.1} px in half the time; mean distance from the truth with the wheels and without: inside the rim {:.4} {:.4}, the tyre's edge {:.4} {:.4}, around it {:.4} {:.4}",
        moved.abs(), mean[0][0], mean[0][1], mean[1][0], mean[1][1], mean[2][0], mean[2][1]);
    assert!(mean[0][0] < 0.5 * mean[0][1], "inside the rim: {mean:?}");
    assert!(mean[1][0] < mean[1][1], "the tyre's edge: {mean:?}");
    assert!(mean[2][0] < 1.1 * mean[2][1], "around the wheel: {mean:?}");
}
