use super::*;
use crate::look::{self, with_shader_features};
use crate::rt_scene::RtKey;
use crate::wgsl_cpu::{Shader, V};

/// Everything the windows of play are drawn with, and the mirrored windows on or off.
fn with<T>(on: bool, f: impl FnOnce() -> T) -> T {
    HERE.set(Some(on));
    let out = crate::window_habits::with(true, f);
    HERE.set(None);
    out
}

fn play() -> ShaderFeatures {
    ShaderFeatures {
        hybrid_rooms: true,
        window_sunlight: true,
        window_glass: true,
        traced_windows: true,
        glass_rt: true,
        glass_detail: true,
        rt_reflect: true,
        unified_reflect: true,
        rt_refine: true,
        rt_shadows: true,
        source_lighting: true,
        sky_transport: true,
        dynamic_lighting: true,
        radiance_cache: true,
        interior_volumes: true,
        interior_pbr: true,
        uv0_maps: true,
        aaa_buildings: look::AAA_ALL,
        photoreal: false,
        ..ShaderFeatures::ALL
    }
}

#[test]
fn it_follows_surface_optics_and_the_last_explicit_switch_wins() {
    let a = |s: &[&str]| asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    assert!(!a(&[]) && a(&["--surface-optics"]) && !a(&["--surface-optics", "--no-mirrored-windows"]) && a(&["--mirrored-windows"]) && !a(&["--no-mirrored-windows"]));
    assert!(a(&["--no-mirrored-windows", "--mirrored-windows"]) && !a(&["--mirrored-windows", "--no-mirrored-windows"]));
}

#[test]
fn a_tile_s_buildings_follow_its_geometries() {
    let key = RtKey::Kit(7, 0);
    let mut rows = Rows::default();
    let geos = vec![[100, 30, 2, 5], [900, 60, 3, 9], [100, 90, 4, 5 | 1 << 31]];
    assert_eq!(rows.entries(key, geos.clone()), geos, "a tile that named none is as it was");
    rows.set(key, vec![((100, 30), row(41, 12.5, true)), ((100, 90), row(42, -3.0, false))]);
    let e = rows.entries(key, geos.clone());
    assert_eq!(e.len(), 6);
    for (k, g) in geos.iter().enumerate() {
        assert_eq!((e[k][0], e[k][1], e[k][2]), (g[0], g[1], g[2]));
        assert_eq!((e[k][3] & 255, e[k][3] >> 31), (g[3] & 255, g[3] >> 31), "its kind and its cutout");
        let more = (e[k][3] >> 8) & 0x7f_ffff;
        assert_eq!(e[k + more as usize], [[41, 12.5f32.to_bits(), 1, 0], NONE, [42, (-3.0f32).to_bits(), 0, 0]][k]);
    }
    assert_eq!(rows.entries(RtKey::Kit(7, 1), geos.clone()), geos, "the other rung has its own");
    rows.forget(key);
    assert_eq!(rows.entries(key, geos.clone()), geos);
}

/// Opaque reflections share the surface table with the raster passes.
/// The light field has its own group 1 layout.
#[test]
fn reflections_bind_the_pane_table_and_the_light_field_does_not() {
    with(true, || with_shader_features(play(), || {
        let slots = |src: String| {
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            module.global_variables.iter().filter_map(|(_, v)| {
                let slot = v.binding.as_ref()?;
                (slot.group == 1 && slot.binding == crate::look::B_SURFACE_OPTICS).then(|| v.name.clone().unwrap())
            }).collect::<Vec<_>>()
        };
        assert!(slots(crate::light_field::shader_source()).is_empty());
        assert_eq!(slots(crate::rt_reflect::shader_source()), ["op_data"]);
    }));
}

/// The opaque panes' pass, on and off, and once it reads the light cache's cells.
#[test]
fn the_opaque_panes_pass_validates_in_both_forms() {
    let build = |on: bool| with(on, || with_shader_features(play(), crate::rt_reflect::shader_source));
    let (off, on) = (build(false), build(true));
    assert!(!off.contains("mw_"), "off, none of it");
    assert_eq!(on.matches("mw_now = mw_window(hit, o, l,").count(), 1);
    for src in [&off, &on] {
        crate::cache_visibility_test::validate(src);
        crate::cache_visibility_test::validate(&crate::rt_reflect::reads_cells(src));
    }
    assert!(crate::rt_reflect::reads_cells(&on).contains("if (!mw_now.found && (br_bits() & 4u) != 0u)"));
}

/// The see-through panes' pass as the game builds it (live_game.rs `CityRecipe::blend_rt_source`).
#[test]
fn the_see_through_panes_pass_validates_in_both_forms() {
    use crate::pbr_pipeline as p;
    let f = ShaderFeatures { glass_reproject: true, rt_leaf_shadows: true, virtual_shadow_maps: true, ..play() };
    let build = |on: bool| with(on, || crate::pane_mirror::with([true; 4], || crate::live_game::CityRecipe::blend_rt_source(f, true)));
    let mask = p::PLAY_DEFAULT_MASK | p::BIT_MATERIAL_PARALLAX | p::BIT_VIRTUAL_TEXTURES;
    p::with_mask(mask, || crate::virtual_texture::with_shared_city_test(|| {
        let (off, on) = (build(false), build(true));
        assert!(!off.contains("mw_") && off.contains("fn pm_light("), "off, none of it");
        assert_eq!(on.matches("mw_now = mw_window(h, from_p, dir,").count(), 1);
        for src in [&off, &on] {
            crate::cache_visibility_test::validate(src);
        }
    }));
}

// ---- the numbers ----

/// The opaque panes' pass on the CPU at three in the afternoon, with the glass everyone has.
fn afternoon() -> Shader {
    let src = with(true, || with_shader_features(play(), crate::rt_reflect::shader_source));
    let mut s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
    s.stub("bh_hour", V::vec(&[14.0, 15.0, 0.5]));
    put(&s, "look", "Look", "rooms_work", V::vec(&[0.3, 0.0005, 0.0, 15.0 * 3600.0]));
    let first = s.named("RW_GT_ROW").u() as usize;
    let V::Ptr(look, _) = s.global("look") else { unreachable!() };
    for (k, r) in crate::glass_types::rows(false).iter().enumerate() {
        s.store(&V::Ptr(look, vec![s.member("Look", "lx"), first + k]), V::vec(r));
    }
    s
}

fn put(s: &Shader, global: &str, of: &str, name: &str, v: V) {
    let V::Ptr(slot, _) = s.global(global) else { unreachable!() };
    s.store(&V::Ptr(slot, vec![s.member(of, name)]), v);
}

fn part(s: &Shader, v: &V, of: &str, name: &str) -> V {
    v.list()[s.member(of, name)].clone()
}

fn numbers() -> impl FnMut() -> f32 {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A home's window in a wall: its lower corner, the way the wall runs and faces, its size.
struct Window {
    corner: glam::Vec3,
    along: glam::Vec3,
    out: glam::Vec3,
    size: glam::Vec2,
    group: u32,
    near: bool,
}

impl Window {
    fn random(r: &mut impl FnMut() -> f32) -> Self {
        // the facing as a vertex packs it, so both ways of asking have the same one
        let turn = r() * std::f32::consts::TAU;
        let n = glam::Vec3::new((turn.cos() * 127.0).round(), 0.0, (turn.sin() * 127.0).round());
        let out = n.normalize();
        Window {
            corner: glam::Vec3::new(r() * 400.0 - 1500.0, 20.0 + r() * 30.0, r() * 400.0 + 2000.0),
            along: glam::Vec3::new(-out.z, 0.0, out.x),
            out,
            size: glam::Vec2::new(0.9 + r() * 1.2, 1.2 + r() * 0.9),
            group: (r() * 4000.0) as u32,
            near: r() < 0.5,
        }
    }

    /// The glass's four corners in the traced scene's buffers, as rooms.rs `bake` packs its bytes: a
    /// place as a share of the size its eighths round to.
    fn place(&self, s: &Shader) {
        let steps = (self.size * 8.0).round();
        let share = ((self.size / (steps / 8.0)).min(glam::Vec2::ONE) * 255.0).round();
        let n = (self.out * 127.0).round();
        let normal = [n.x as i8, 0, n.z as i8, steps.y as i8].map(|b| b as u8);
        let mut verts = Vec::new();
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            let p = self.corner + self.along * (self.size.x * x) + glam::Vec3::Y * (self.size.y * y);
            verts.extend(p.to_array().map(|v| V::U(v.to_bits())));
            verts.push(V::U(u32::from_le_bytes(normal)));
            verts.push(V::U(u32::from_le_bytes([(share.x * x) as u8, (share.y * y) as u8, steps.x as u8, 0])));
        }
        s.store(&s.global("rt_verts"), V::L(verts));
        s.store(&s.global("rt_idx"), V::L([0, 1, 2, 0, 2, 3].map(V::U).to_vec()));
        let mut rows = Rows::default();
        rows.set(RtKey::Kit(0, 0), vec![((0, 0), row(self.group, 0.0, self.near))]);
        let geos = rows.entries(RtKey::Kit(0, 0), vec![[0, 0, 0, 5]]);
        s.store(&s.global("rt_geos"), V::L(geos.iter().map(|g| V::L(g.map(V::U).to_vec())).collect()));
        let V::L(mut mat) = s.zeros("RtMat") else { unreachable!() };
        mat[s.member("RtMat", "flags")] = V::U(8 | 1 << 8); // glass, a home's room behind it
        s.store(&s.global("rt_mats"), V::L(vec![V::L(mat)]));
    }

    /// What a ray across the street has of it at `at` (metres from its lower corner).
    fn mirrored(&self, s: &Shader, at: glam::Vec2, from: glam::Vec3) -> V {
        let p = self.corner + self.along * at.x + glam::Vec3::Y * at.y;
        let (q, d) = (at / self.size, (p - from).normalize());
        let (first, bary) = if q.x >= q.y { (0, [q.x - q.y, q.y]) } else { (3, [q.x, q.y - q.x]) };
        s.store(&s.global("mw_tri"), V::L(vec![V::U(0), V::U(first), V::U(0)]));
        s.store(&s.global("mw_bary"), V::vec(&bary));
        let V::L(mut h) = s.zeros("RtHit") else { unreachable!() };
        h[s.member("RtHit", "hit")] = V::B(true);
        h[s.member("RtHit", "t")] = V::F(p.distance(from));
        h[s.member("RtHit", "n")] = V::vec(&self.out.to_array());
        h[s.member("RtHit", "flags")] = V::U(8 | 1 << 27);
        s.call("mw_window", vec![V::L(h), V::vec(&from.to_array()), V::vec(&d.to_array()), V::F(0.01)]).unwrap()
    }

    /// The covering the window has in the street: `wi_painted` with what the card hands the painted
    /// room's shader there, then `wh_cover`.
    fn in_the_street(&self, s: &Shader, at: glam::Vec2) -> V {
        let steps = (self.size * 8.0).round();
        let share = ((self.size / (steps / 8.0)).min(glam::Vec2::ONE) * 255.0).round() / 255.0 * (at / self.size);
        let pos = self.corner + self.along * at.x + glam::Vec3::Y * at.y;
        let pane = V::vec(&[share.x, share.y, steps.x / 255.0, steps.y / 127.0]);
        let args = vec![pane, V::vec(&pos.to_array()), V::vec(&self.out.to_array()), V::U(1), V::U(self.group), V::F(0.0), s.zeros("SrFront"), V::vec(&[0.0; 4])];
        let win = s.call("wi_painted", args).unwrap();
        s.call("wh_cover", vec![part(s, &win, "WiWin", "key")]).unwrap()
    }
}

/// A window across the street, mirrored: its blind ends where it ends in the street and has that
/// blind's colour, its frame stands round it, and it gives back less light than it gets.
#[test]
fn a_mirrored_window_is_the_one_in_the_street() {
    let s = afternoon();
    let mut r = numbers();
    let (mut shades, mut framed, mut flat) = (0, 0, Vec::new());
    let mark = s.mark();
    for _ in 0..400 {
        let w = Window::random(&mut r);
        w.place(&s);
        let from = w.corner + w.along * (0.5 * w.size.x) + glam::Vec3::Y * (0.5 * w.size.y) + w.out * 15.0;
        let own = |v: &V, name: &str| part(&s, v, "MwPane", name);
        let at = |x: f32, y: f32| w.size * glam::Vec2::new(x, y);
        let cover = w.in_the_street(&s, at(0.3, 0.25));
        let of = |name: &str| part(&s, &cover, "WhCover", name);
        // the light through the glass at this slant, there and back
        let glass = s.call("rw_glass_at", vec![V::U(0), V::U(w.group), V::F(1.0)]).unwrap();
        let g = |name: &str| part(&s, &glass, "RwGlass", name);
        let through = g("tv").f() * g("inside").f();

        let middle = w.mirrored(&s, at(0.3, 0.25), from);
        assert!(own(&middle, "found") == V::B(true));
        flat.push(own(&middle, "albedo").floats()[1]);
        for (x, y) in [(0.3, 0.25), (0.02, 0.5), (0.3, 0.8), (0.5, 0.97)] {
            let v = w.mirrored(&s, at(x, y), from);
            assert!(own(&v, "albedo").floats().iter().all(|a| (0.0..0.95).contains(a)), "{:?}", own(&v, "albedo"));
            assert!((0.0..1.0).contains(&own(&v, "mirror").f()));
        }
        if !w.near {
            let edge = w.mirrored(&s, glam::Vec2::new(0.015, 0.4 * w.size.y), from);
            assert!(own(&edge, "albedo").floats()[1] > 0.4 && own(&edge, "mirror").f() < 0.02, "its painted sash: {edge:?}");
            framed += 1;
        }
        // a roller shade a third to two thirds down
        let drop = of("drop").f();
        if of("kind") == V::U(3) && (0.33..0.66).contains(&drop) {
            let col = of("col").floats();
            let tint = g("tint").floats();
            let on = own(&w.mirrored(&s, at(0.3, 1.0 - drop + 0.12), from), "albedo").floats();
            for k in 0..3 {
                let want = col[k] * 0.85 * through * tint[k];
                assert!((on[k] - want).abs() < 0.06 * want + 0.004, "the shade's own colour: {} for {want}", on[k]);
            }
            let under = own(&w.mirrored(&s, at(0.3, 1.0 - drop - 0.12), from), "albedo").floats();
            assert!(col[1] < 0.2 || under[1] < 0.7 * on[1], "the room under it is darker: {} and {}", under[1], on[1]);
            shades += 1;
        }
        s.forget(mark);
    }
    assert!(shades >= 8 && framed > 100, "{shades} shades, {framed} frames");
    flat.sort_by(f32::total_cmp);
    assert!(flat[360] > 3.0 * flat[40], "no two alike: {} to {}", flat[40], flat[360]);
}

/// A building the table does not name keeps its plain glass, and so does a wall.
#[test]
fn what_is_no_window_is_left_alone() {
    let s = afternoon();
    let w = Window::random(&mut numbers());
    w.place(&s);
    let from = w.corner + w.out * 9.0;
    let found = |s: &Shader| part(s, &w.mirrored(s, w.size * 0.4, from), "MwPane", "found");
    assert_eq!(found(&s), V::B(true));
    s.store(&s.global("rt_geos"), V::L([[0, 0, 0, 5 | 1 << 8], NONE].map(|g| V::L(g.map(V::U).to_vec())).to_vec()));
    assert_eq!(found(&s), V::B(false), "no building");
    s.store(&s.global("rt_geos"), V::L(vec![V::L([0, 0, 0, 5].map(V::U).to_vec())]));
    assert_eq!(found(&s), V::B(false), "no row");
}
