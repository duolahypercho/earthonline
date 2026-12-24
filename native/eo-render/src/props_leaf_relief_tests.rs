//! (`--leaf-relief`) The drawn leaves' relief, run on the processor (wgsl_cpu) from the assembled
//! prop shader: what it keeps (outline, mean normal, mean colour, the far leaf) and what it costs.
//! With `EO_LEAF_DUMP=<dir>`, `leaf_relief_dump` also writes leaves' surfaces for pictures.

use crate::wgsl_cpu::{Shader, V};
use eo_props::survey_models::leaf_relief::RELIEF;
use eo_props::survey_models::leaf_shapes::{KINDS, SHAPES};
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

/// The cutout module with the drawn leaves, with their relief or without.
fn module(relief: bool) -> naga::Module {
    use crate::look::ShaderFeatures;
    let play = ShaderFeatures { cinematic: true, cinematic_shaders: true, game_cinematic: true, taa_polish: true, aaa_buildings: crate::look::AAA_ALL, nature: crate::look::NATURE_ALL, ..ShaderFeatures::ALL };
    let src = crate::look::with_shader_features(play, || {
        let draw = crate::props_yards::draw_wgsl_lit(false, true, true, false, None, true, true, true, relief);
        let draw = crate::props::marker_select(&crate::props::marker_select(&draw, "po", false), "pc", true);
        format!("{}\n{}\n{}", crate::look::props_city_base_source(), crate::props::pr_types_src(), crate::props::signal_light_select(&crate::look::sf_select(&draw)))
    });
    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    m
}

fn put(s: &Shader, of: &str, v: V, name: &str, to: V) -> V {
    let V::L(mut l) = v else { panic!("not a struct") };
    l[s.member(of, name)] = to;
    V::L(l)
}

/// What one fragment comes to.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Frag {
    cover: f32,
    /// 1 a leaf, 2 a stem, 0 nothing.
    what: f32,
    albedo: [f32; 3],
    n: [f32; 3],
    rough: f32,
    through: f32,
}

/// The green leaf under test (linear albedo, the pictures' too).
const GREEN: [f32; 3] = [0.058, 0.105, 0.030];

/// A screen's pixel steps over the polygon (x right, y up), its y running down, and the
/// canvas's texture coordinates with them (u with x, v against y).
fn screen(px: f32) -> [V; 4] {
    [V::vec(&[px, 0.0, 0.0]), V::vec(&[0.0, -px, 0.0]), V::vec(&[px, 0.0]), V::vec(&[0.0, px])]
}

/// A leaf drawn as the fragment at `p` of the polygon sees it, facing +z: `pr_lsh_draw` and, on a
/// leaf, `pr_lsh_surface` over a green surface of albedo `GREEN`.
fn frag(s: &Shader, relief: bool, kind: usize, seed: u32, tree: f32, p: [f32; 2], px: f32, under: bool) -> Frag {
    let k = s.call("pr_lsh_kind", vec![V::U(kind as u32)]).unwrap();
    let zero = V::vec(&[0.0; 4]);
    for name in ["pr_lsh", "pr_lsh_g"] {
        s.store(&s.global(name), zero.clone());
    }
    s.store(&s.global("pr_lsh_cov"), V::F(0.0));
    s.store(&s.global("pr_lsh_px"), V::F(px));
    if relief {
        s.store(&s.global("pr_lr_kind_id"), V::U(kind as u32));
        s.store(&s.global("pr_lr_tree"), V::F(tree));
        s.store(&s.global("pr_lr_out"), V::vec(&[0.0; 2]));
    }
    s.call("pr_lsh_draw", vec![V::vec(&p), V::F(px), k, V::F(seed as f32)]);
    let cover = s.load(&s.global("pr_lsh_cov")).f();
    let lsh = s.load(&s.global("pr_lsh")).floats();
    let mut out = Frag { cover, what: lsh[0], n: [0.0, 0.0, 1.0], albedo: GREEN, rough: 0.0, through: 1.0 };
    if cover <= 0.0 || lsh[0] == 0.0 {
        return out;
    }
    let shape = &SHAPES[kind];
    let mut g = s.load(&s.global("pr_lsh_g")).floats();
    g[3] = shape.gloss;
    s.store(&s.global("pr_lsh_g"), V::vec(&g));
    s.store(&s.global("pr_lsh_face"), V::F(if shape.slender >= 8.0 { 0.0 } else { 1.0 }));
    let surface = put(s, "Surface", s.zeros("Surface"), "albedo", V::vec(&GREEN));
    let surface = put(s, "Surface", surface, "n", V::vec(&[0.0, 0.0, 1.0]));
    let (surface, through) = (s.alloc(surface), s.alloc(V::F(1.0)));
    let [dpx, dpy, duvx, duvy] = screen(px);
    s.call("pr_lsh_surface", vec![surface.clone(), through.clone(), V::vec(&[0.0, 0.0, 1.0]), V::B(under), dpx, dpy, duvx, duvy]);
    let done = s.load(&surface);
    let at = |name: &str| done.list()[s.member("Surface", name)].clone();
    out.albedo.copy_from_slice(&at("albedo").floats());
    out.n.copy_from_slice(&at("n").floats());
    out.rough = at("rough").f();
    out.through = s.load(&through).f();
    out
}

/// A fragment at a place of a polygon of `kind`, both at random.
fn any(rng: &mut Rng, kind: usize) -> (u32, f32, [f32; 2]) {
    let asp = SHAPES[kind].aspect;
    (rng.f(0.0, 15.999) as u32, rng.f(0.0, 1.0), [rng.f(0.0, 1.0), rng.f(-asp, asp)])
}

#[test]
fn leaf_relief_keeps_the_outline_and_turns_only_the_leaf() {
    let (off, on) = (Shader::new(module(false)), Shader::new(module(true)));
    let marks = (off.mark(), on.mark());
    let mut rng = Rng(0x51f1);
    for kind in 0..KINDS {
        let (mut seen, mut turned, mut lengths) = (0, 0, 0.0f32);
        let (mut mean, mut was) = ([0.0f32; 2], [0.0f32; 2]);
        for _ in 0..1500 {
            let (seed, tree, p) = any(&mut rng, kind);
            let under = rng.f(0.0, 1.0) < 0.5;
            let a = frag(&off, false, kind, seed, tree, p, 0.002, under);
            let b = frag(&on, true, kind, seed, tree, p, 0.002, under);
            assert_eq!((a.cover, a.what, a.through), (b.cover, b.what, b.through), "kind {kind}: the outline moved");
            if a.what == 1.0 && a.cover > 0.5 {
                seen += 1;
                let l = b.n.iter().map(|c| c * c).sum::<f32>().sqrt();
                lengths = lengths.max((l - 1.0).abs());
                turned += usize::from(a.n.iter().zip(b.n).any(|(x, y)| (x - y).abs() > 0.02));
                for i in 0..2 {
                    was[i] += a.n[i] / a.n[2].max(0.2);
                    mean[i] += b.n[i] / b.n[2].max(0.2);
                }
                assert!((0.2..=1.0).contains(&b.rough), "kind {kind}: roughness {}", b.rough);
            } else if a.what == 2.0 {
                assert_eq!(a, b, "kind {kind}: a stem is as before");
            }
            off.forget(marks.0);
            on.forget(marks.1);
        }
        assert!(seen > 60, "kind {kind}: {seen} leaf fragments");
        assert!(lengths < 1e-4, "kind {kind}: a normal of length 1 +- {lengths}");
        assert!(turned * 4 > seen, "kind {kind}: the relief turns {turned} of {seen} normals");
        let drift: f32 = (0..2).map(|i| ((mean[i] - was[i]) / seen as f32).powi(2)).sum::<f32>().sqrt();
        assert!(drift < 0.05, "kind {kind} ({}): the mean slope moved by {drift}", SHAPES[kind].name);
    }
}

/// The yellow leaves' share, and that the green ones give back what they add: over the 16
/// numbers a polygon's leaf takes and 1024 trees, each kind's mean leaf is the green one.
#[test]
fn leaf_relief_yellows_its_share_and_keeps_the_mean() {
    let on = Shader::new(module(true));
    let mark = on.mark();
    for kind in 0..KINDS {
        let k = on.call("pr_lr_kind", vec![V::U(kind as u32)]).unwrap();
        let (mut sum, mut yellow, mut all) = ([0.0f64; 3], 0, 0);
        for seed in 0..16 {
            let own = on.call("pr_lsh_hash", vec![V::F(seed as f32), V::F(7.0)]).unwrap().f();
            for variant in 0..1024u32 {
                on.store(&on.global("pr_lsh"), V::vec(&[1.0, 0.0, 0.0, own]));
                on.store(&on.global("pr_lr_tree"), V::F((variant as f32 * 0.618034).fract()));
                let c = on.call("pr_lr_leaf", vec![k.clone(), V::vec(&GREEN)]).unwrap().floats();
                (0..3).for_each(|i| sum[i] += c[i] as f64);
                yellow += usize::from(c[0] > 2.0 * GREEN[0]);
                all += 1;
                on.forget(mark);
            }
        }
        let (share, asked) = (yellow as f32 / all as f32, RELIEF[kind].yellow);
        assert!((share - asked).abs() < 0.006, "kind {kind} ({}): {share} of the leaves yellow, {asked} asked", SHAPES[kind].name);
        for i in 0..3 {
            let r = (sum[i] / all as f64 / GREEN[i] as f64 - 1.0) as f32;
            assert!(r.abs() < 0.02, "kind {kind} ({}), channel {i}: the leaves' mean is off by {:.1} %", SHAPES[kind].name, 100.0 * r);
        }
    }
}

/// The marks are there (dead tissue where a blade is marked) and take as much as they give.
#[test]
fn leaf_relief_marks_leaves_and_keeps_the_mean() {
    let on = Shader::new(module(true));
    let mark = on.mark();
    let k = on.call("pr_lr_kind", vec![V::U(3)]).unwrap();
    let mut rng = Rng(0x6a09);
    let (mut sum, mut full, mut marked) = ([0.0f64; 2], [0usize; 2], [0usize; 2]);
    let share = RELIEF[3].marked;
    for _ in 0..1200 {
        let (own, tree) = (rng.f(0.0, 1.0), rng.f(0.0, 1.0));
        on.store(&on.global("pr_lsh"), V::vec(&[1.0, 0.0, 0.0, own]));
        on.store(&on.global("pr_lr_tree"), V::F(tree));
        let u = on.call("pr_lr_hash", vec![V::F(own * 57.9), V::F(tree * 7.7 + 4.0)]).unwrap().f();
        on.forget(mark);
        if u >= share {
            continue;
        }
        // 0 freckles, 1 bites
        let of = usize::from(u >= 0.5 * share);
        marked[of] += 1;
        for i in 0..24 {
            for j in 0..24 {
                let (t, r) = ((i as f32 + rng.f(0.0, 1.0)) / 24.0, (j as f32 + rng.f(0.0, 1.0)) / 12.0 - 1.0);
                on.store(&on.global("pr_lsh"), V::vec(&[1.0, 0.0, r, own]));
                on.store(&on.global("pr_lr_tree"), V::F(tree));
                on.store(&on.global("pr_lr_at"), V::vec(&[t * 0.6, r * 0.18, 0.6, 0.18]));
                on.store(&on.global("pr_lr_frame"), V::vec(&[1.0, 0.0, 1.0, 7.0]));
                let d = on.call("pr_lr_mark", vec![k.clone(), V::F(0.001)]).unwrap().f();
                sum[of] += d as f64;
                full[of] += usize::from(d > 0.9);
                on.forget(mark);
            }
        }
    }
    for (of, name) in ["freckles", "bites"].into_iter().enumerate() {
        let n = (marked[of] * 576) as f64;
        assert!(marked[of] > 200, "{name}: {} leaves", marked[of]);
        let (mean, dead) = (sum[of] / n, full[of] as f64 / n);
        eprintln!("leaf relief: {name}: mean {mean:.4}, dead tissue over {:.1} % of a marked blade", 100.0 * dead);
        assert!(mean.abs() < 0.004, "{name}: mean {mean}");
        assert!(dead > 0.015 && dead < 0.07, "{name}: dead tissue over {dead} of a blade");
    }
}

/// A fine pixel, one at which the sub-leaf features are fading, and one past them: the drawn
/// fragments' albedo against their leaf's own colour, whose mean the tests above hold.
#[test]
fn leaf_relief_keeps_the_mean_colour_of_every_kind() {
    let (off, on) = (Shader::new(module(false)), Shader::new(module(true)));
    let marks = (off.mark(), on.mark());
    let mut worst = 0.0f32;
    for kind in 0..KINDS {
        let k = on.call("pr_lr_kind", vec![V::U(kind as u32)]).unwrap();
        for px in [0.0015f32, 0.03, 0.09] {
            let mut rng = Rng(0x9e37 + kind as u32);
            let (mut was, mut is, mut seen) = ([0.0f64; 3], [0.0f64; 3], 0);
            while seen < 1600 {
                let (seed, _, p) = any(&mut rng, kind);
                let under = rng.f(0.0, 1.0) < 0.5;
                let a = frag(&off, false, kind, seed, 0.0, p, px, under);
                off.forget(marks.0);
                if a.what != 1.0 || a.cover <= 0.0 {
                    continue;
                }
                seen += 1;
                // the same fragment on trees of many numbers
                for _ in 0..6 {
                    let tree = rng.f(0.0, 1.0);
                    let b = frag(&on, true, kind, seed, tree, p, px, under);
                    // the leaf's own colour there, as `pr_lr_surface` mixes it in
                    let leaf = on.call("pr_lr_leaf", vec![k.clone(), V::vec(&a.albedo)]).unwrap().floats();
                    let t = ((px - 0.08) / 0.12).clamp(0.0, 1.0);
                    let whole = 1.0 - t * t * (3.0 - 2.0 * t);
                    for i in 0..3 {
                        was[i] += (a.cover * (a.albedo[i] + whole * (leaf[i] - a.albedo[i]))) as f64;
                        is[i] += (a.cover * b.albedo[i]) as f64;
                    }
                    on.forget(marks.1);
                }
            }
            for i in 0..3 {
                let r = (is[i] / was[i] - 1.0) as f32;
                worst = worst.max(r.abs());
                assert!(r.abs() < 0.02, "kind {kind} ({}), pixel {px}, channel {i}: mean albedo off by {:.1} %", SHAPES[kind].name, 100.0 * r);
            }
        }
    }
    eprintln!("leaf relief: the drawn albedo's mean is within {:.2} % of its leaves'", 100.0 * worst);
}

/// The normal of the fragment `y` from a flat, level lobed blade's midrib (no fold, no tilt of
/// its own), on a screen whose y runs down or up.
fn midrib(s: &Shader, y: f32, under: bool, down: bool) -> [f32; 3] {
    let px = 0.001;
    s.store(&s.global("pr_lsh"), V::vec(&[1.0, 0.0, y / 0.2, 0.37]));
    s.store(&s.global("pr_lsh_g"), V::vec(&[0.0, 0.0, 0.5, 0.5]));
    s.store(&s.global("pr_lsh_px"), V::F(px));
    s.store(&s.global("pr_lsh_face"), V::F(1.0));
    s.store(&s.global("pr_lr_kind_id"), V::U(3));
    s.store(&s.global("pr_lr_tree"), V::F(0.3));
    s.store(&s.global("pr_lr_at"), V::vec(&[0.3, y, 0.6, 0.2]));
    s.store(&s.global("pr_lr_frame"), V::vec(&[1.0, 0.0, 1.0, 7.0]));
    s.store(&s.global("pr_lr_foot"), V::vec(&[0.1, 0.0]));
    let surface = put(s, "Surface", s.zeros("Surface"), "albedo", V::vec(&GREEN));
    let surface = s.alloc(put(s, "Surface", surface, "n", V::vec(&[0.0, 0.0, 1.0])));
    let [dpx, mut dpy, duvx, mut duvy] = screen(px);
    if !down {
        (dpy, duvy) = (V::vec(&[0.0, px, 0.0]), V::vec(&[0.0, -px]));
    }
    s.call("pr_lr_surface", vec![surface.clone(), V::vec(&[0.0, 0.0, 1.0]), V::B(under), dpx, dpy, duvx, duvy]);
    let done = s.load(&surface);
    let mut n = [0.0; 3];
    n.copy_from_slice(&done.list()[s.member("Surface", "n")].floats());
    n
}

/// The midrib is a groove seen from above (its flanks' normals lean towards it) and stands out
/// seen from below, whichever way the screen's y runs.
#[test]
fn leaf_relief_sinks_the_midrib_above_and_raises_it_below() {
    let on = Shader::new(module(true));
    let mark = on.mark();
    // the lobed midrib's half-width at t = 0.5, its steepest
    let mw = ((0.045 - 0.03 * 0.5) * 0.2 + 0.0008) * 0.7;
    for down in [true, false] {
        for side in [1.0f32, -1.0] {
            let above = midrib(&on, side * mw, false, down);
            let below = midrib(&on, side * mw, true, down);
            assert!(above[1] * side < -0.15, "screen y down {down}, side {side}: above, the normal is {above:?}");
            assert!(below[1] * side > 0.15, "screen y down {down}, side {side}: below, the normal is {below:?}");
            on.forget(mark);
        }
    }
}

/// The kind's gloss reaches the final roughness in both places that set it, and keeps the
/// backlit glare down.
#[test]
fn leaf_relief_gloss_replaces_the_floor_but_not_the_glare() {
    let on = Shader::new(module(true));
    let gloss = |out: [f32; 2], glare: f32, dry: f32| {
        on.store(&on.global("pr_lr_out"), V::vec(&out));
        on.call("pr_lr_gloss", vec![V::F(0.6), V::F(glare), V::F(dry)]).unwrap().f()
    };
    for (out, glare, dry, want) in [([0.3, 1.0], 0.0, 1.0, 0.3), ([0.3, 1.0], 1.0, 1.0, 0.94), ([0.3, 0.0], 0.0, 1.0, 0.6), ([0.3, 1.0], 0.0, 0.0, 0.6)] {
        let got = gloss(out, glare, dry);
        assert!((got - want).abs() < 1e-5, "{out:?} glare {glare} dry {dry}: {got}, not {want}");
    }
    let lit = crate::props_yards::draw_wgsl_lit(false, true, true, false, None, true, true, true, true);
    assert!(lit.contains("s.rough = pr_lr_gloss(s.rough, back_glare, dry_w);") && lit.contains("s.rough = pr_lr_gloss(s.rough, glare, 1.0);"));
}

#[test]
fn leaf_relief_fades_into_roughness_and_then_into_the_plain_leaf() {
    let (off, on) = (Shader::new(module(false)), Shader::new(module(true)));
    let marks = (off.mark(), on.mark());
    let mut rng = Rng(0x2b7d);
    for kind in 0..KINDS {
        let mut seen = 0;
        while seen < 40 {
            let (seed, tree, p) = any(&mut rng, kind);
            // past a leaf some pixels wide nothing is left of it, the colour of a whole leaf last
            let far = frag(&on, true, kind, seed, tree, p, 0.25, false);
            assert_eq!(far, frag(&off, false, kind, seed, tree, p, 0.25, false), "kind {kind}");
            let a = frag(&off, false, kind, seed, tree, p, 0.09, false);
            let b = frag(&on, true, kind, seed, tree, p, 0.09, false);
            assert_eq!((a.n, a.rough), (b.n, b.rough), "kind {kind}: shape and gloss are gone first");
            off.forget(marks.0);
            on.forget(marks.1);
            seen += usize::from(a.what == 1.0 && a.cover > 0.0);
            // and past the close crown's reach, however fine the pixel
            on.store(&on.global("pr_lr_far"), V::F(10.5));
            let gone = frag(&on, true, kind, seed, tree, p, 0.002, false);
            assert_eq!(gone, frag(&off, false, kind, seed, tree, p, 0.002, false), "kind {kind}: at the hand-over");
            off.forget(marks.0);
            on.forget(marks.1);
        }
    }
}

/// No new step a pixel cannot resolve: the variance it loses goes into roughness, so a coarser
/// pixel of the same leaf is never much glossier.
#[test]
fn leaf_relief_turns_lost_slopes_into_roughness() {
    let on = Shader::new(module(true));
    let mark = on.mark();
    for kind in 0..KINDS {
        let mut rng = Rng(0x7c11 + kind as u32);
        let (mut fine, mut coarse, mut seen) = (0.0f32, 0.0f32, 0);
        while seen < 120 {
            let (seed, tree, p) = any(&mut rng, kind);
            let a = frag(&on, true, kind, seed, tree, p, 0.001, false);
            if a.what == 1.0 && a.cover >= 1.0 {
                let b = frag(&on, true, kind, seed, tree, p, 0.012, false);
                if b.what == 1.0 {
                    let asked = on.load(&on.global("pr_lr_out")).floats();
                    fine += a.rough.powi(4);
                    coarse += asked[0].powi(4);
                    seen += 1;
                }
            }
            on.forget(mark);
        }
        assert!(coarse > fine - 0.002 * seen as f32, "kind {kind} ({}): {coarse} under {fine}", SHAPES[kind].name);
    }
}

/// A function's arithmetic operations, built-in calls and sines, its callees' added as often
/// as it calls them (the kinds' table left out: a constant row).
fn cost(m: &naga::Module, f: naga::Handle<naga::Function>) -> (usize, usize, usize) {
    fn calls(block: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
        for s in block.iter() {
            match s {
                naga::Statement::Call { function, .. } => out.push(*function),
                naga::Statement::Block(b) => calls(b, out),
                naga::Statement::If { accept, reject, .. } => {
                    calls(accept, out);
                    calls(reject, out);
                }
                naga::Statement::Switch { cases, .. } => cases.iter().for_each(|c| calls(&c.body, out)),
                naga::Statement::Loop { body, continuing, .. } => {
                    calls(body, out);
                    calls(continuing, out);
                }
                _ => {}
            }
        }
    }
    let fun = &m.functions[f];
    let (mut ops, mut math, mut sines) = (0, 0, 0);
    if fun.name.as_deref() == Some("pr_lr_kind") {
        return (ops, math, sines);
    }
    for (_, x) in fun.expressions.iter() {
        assert!(!matches!(x, naga::Expression::ImageSample { .. } | naga::Expression::ImageLoad { .. }));
        match x {
            naga::Expression::Binary { .. } | naga::Expression::Unary { .. } | naga::Expression::Select { .. } => ops += 1,
            naga::Expression::Math { fun, .. } => {
                math += 1;
                sines += usize::from(matches!(fun, naga::MathFunction::Sin | naga::MathFunction::Cos));
            }
            _ => {}
        }
    }
    let mut called = Vec::new();
    calls(&fun.body, &mut called);
    for c in called {
        let (a, b, d) = cost(m, c);
        (ops, math, sines) = (ops + a, math + b, sines + d);
    }
    (ops, math, sines)
}

/// Off, no module holds a line of it; on, it reads no texture and discards nothing. Prints the
/// count of the added operations.
#[test]
fn leaf_relief_strips_out_and_reads_no_texture() {
    let off = crate::props_yards::draw_wgsl_lit(false, true, true, false, None, true, true, true, false);
    for text in [off, crate::props_yards::leaf_shapes_wgsl()] {
        assert!(!text.contains("pr_lr") && !text.contains("// lr:") && !text.contains("PrLrKind"));
    }
    let velocity = crate::props::prop_velocity_source_with(&crate::props::pr_types_src(), true, false);
    assert!(!velocity.contains("pr_lr") && !velocity.contains("lr:"), "the motion pass needs none of it");
    // without the drawn leaves the switch gives nothing
    let bare = |relief| crate::props_yards::draw_wgsl_lit(false, true, true, false, None, false, true, true, relief);
    assert_eq!(bare(false), bare(true));
    let file = include_str!("props_leaf_relief.wgsl");
    assert!(!file.contains("textureSample") && !file.contains("textureLoad") && !file.contains("discard;") && !file.contains("atomic"));
    assert_eq!(RELIEF.len(), KINDS);
    let m = module(true);
    let surface = m.functions.iter().find(|(_, f)| f.name.as_deref() == Some("pr_lr_surface")).expect("pr_lr_surface").0;
    let (ops, math, sines) = cost(&m, surface);
    eprintln!("leaf relief: {ops} arithmetic operations and {math} built-in calls ({sines} of them sin or cos) a near leaf fragment, inlined, every branch counted; no texture read");
    assert!(sines > 10 && ops > 200);
}

/// With `EO_LEAF_DUMP=<dir>`: leaves of six kinds, both faces, without and with the relief, at
/// 0.5, 2 and 8 m on a 720 pixel high picture of 60 degrees: each pixel's cover, what it is,
/// albedo, normal and roughness, for a picture drawn outside (nothing is lit here). The tree
/// shown is the first on which a leaf of the shoot has yellowed.
#[test]
fn leaf_relief_dump() {
    let Some(dir) = std::env::var_os("EO_LEAF_DUMP").map(std::path::PathBuf::from) else { return };
    let modules = [module(false), module(true)];
    let jobs: Vec<(usize, bool, u32, bool)> = [1usize, 3, 4, 2, 5, 9]
        .into_iter()
        .flat_map(|kind| [false, true].into_iter().flat_map(move |under| [50u32, 200, 800].into_iter().flat_map(move |cm| [false, true].into_iter().map(move |relief| (kind, under, cm, relief)))))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get().min(10)) {
            scope.spawn(|| {
                let shaders = [Shader::new(modules[0].clone()), Shader::new(modules[1].clone())];
                loop {
                    let Some(&(kind, under, cm, relief)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) else { break };
                    let s = &shaders[usize::from(relief)];
                    let mark = s.mark();
                    let shape = &SHAPES[kind];
                    // a pixel over the polygon's length (0.27 m at the kind's scale); 623 pixels a unit of tan
                    let px = cm as f32 * 0.01 / 623.5 / (0.27 * shape.scale);
                    let (w, h) = ((1.0 / px).ceil() as u32 + 2, (2.0 * shape.aspect / px).ceil() as u32 + 2);
                    let mut out: Vec<u8> = [w, h].iter().flat_map(|v| v.to_le_bytes()).collect();
                    let finder = &shaders[1];
                    let at = finder.mark();
                    let tree = (0..1024)
                        .map(|v| (v as f32 * 0.618034).fract())
                        .find(|&tree| {
                            (0..600).any(|i| {
                                let p = [(i % 30) as f32 / 30.0 + 0.017, ((i / 30) as f32 / 10.0 - 0.95) * shape.aspect];
                                let f = frag(finder, true, kind, 5, tree, p, 0.004, false);
                                finder.forget(at);
                                f.what == 1.0 && f.cover > 0.5 && f.albedo[0] > 2.5 * GREEN[0]
                            })
                        })
                        .unwrap_or(0.61);
                    for row in 0..h {
                        for col in 0..w {
                            let p = [(col as f32 - 0.5) * px, (h as f32 * 0.5 - row as f32 - 0.5) * px];
                            let f = frag(s, relief, kind, 5, tree, p, px, under);
                            s.forget(mark);
                            for v in [f.cover, f.what, f.albedo[0], f.albedo[1], f.albedo[2], f.n[0], f.n[1], f.n[2], f.rough] {
                                out.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    let name = format!("{}_{}_{cm}_{}.bin", shape.name, if under { "lower" } else { "upper" }, if relief { "after" } else { "before" });
                    std::fs::write(dir.join(name), out).unwrap();
                }
            });
        }
    });
}
