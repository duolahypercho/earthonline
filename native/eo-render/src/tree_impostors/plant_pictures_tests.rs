use super::*;
use crate::impostor_bake::{AUX_FRAME, FRAME, decode, frame_basis, frame_dir, oct_grid};
use crate::props_lib::GpuPropMesh;
use glam::{Vec2, Vec3};

fn vertex(pos: [f32; 3]) -> PropVertex {
    PropVertex { pos, normal: [0, 0, 127, 0], color: [90, 120, 60, 255], ..bytemuck::Zeroable::zeroed() }
}

/// A library of one upright square of side `side` as model `id`, drawn to `draw` m.
struct Square {
    vertices: Vec<PropVertex>,
    indices: Vec<u32>,
    meshes: Vec<GpuPropMesh>,
    models: Vec<GpuPropModel>,
    materials: Vec<PropMaterial>,
}

impl Square {
    fn new(id: u32, side: f32, draw: f32) -> Self {
        let h = 0.5 * side;
        let vertices = [[-h, 0.0, 0.0], [h, 0.0, 0.0], [h, side, 0.0], [-h, side, 0.0]].map(vertex).to_vec();
        let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; id as usize + 1];
        models[id as usize] = GpuPropModel { meshes: [0, 0, 0, NONE], lod: [draw * 0.3, draw * 0.6, 0.0, draw], center: [0.0, h, 0.0], radius: side, cast: [0; 4] };
        let material = PropMaterial { base: [1.0; 4], layer: -1, flags: P_LEAF, ..bytemuck::Zeroable::zeroed() };
        Square { vertices, indices: vec![0, 1, 2, 0, 2, 3], meshes: vec![GpuPropMesh { count: 6, ..Default::default() }], models, materials: vec![material] }
    }

    fn cooked(&self) -> Cooked<'_> {
        Cooked { vertices: &self.vertices, indices: &self.indices, meshes: &self.meshes, models: &self.models, materials: &self.materials, layers: &[], big_layers: &[] }
    }
}

#[test]
fn a_picture_is_taken_by_size_and_never_twice() {
    let shrub = crate::props_lib2::vegetation_models::V_GARDEN;
    // 2 m still 22 px where it ends at 100 m
    let big = Square::new(shrub, 2.0, 100.0);
    let got = select(&big.cooked(), |_| false);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].model, got[0].draw_m, got[0].size_m), (shrub, 100.0, 2.0));
    assert!((got[0].pixels() - 2.0 * focal_px() / 100.0).abs() < 1e-3);
    assert!((focal_px() - 1107.2).abs() < 0.5, "{}", focal_px());
    // 0.3 m is under 6 px at 60 m
    assert!(select(&Square::new(shrub, 0.3, 60.0).cooked(), |_| false).is_empty());
    // the trees' set holds it already
    assert!(select(&big.cooked(), |_| true).is_empty());
    // a model that is no plant (the street furniture of the first ids)
    assert!(select(&Square::new(0, 2.0, 100.0).cooked(), |_| false).is_empty());
}

#[test]
fn the_picture_is_the_meshs_colour_and_shape_and_the_cache_follows_it() {
    let shrub = crate::props_lib2::vegetation_models::V_GARDEN;
    let mut lib = Square::new(shrub, 2.0, 100.0);
    let c = select(&lib.cooked(), |_| false);
    let p = plants(&lib.cooked(), &c);
    let (info, albedo, aux) = bake_rgba(&p[0], 0.5);
    assert_eq!((info.flags, info.transmission, info.fade), (FLAG_PLANT, 1.0, c[0].sphere));
    assert!(albedo.len() == LEVELS as usize && aux.len() == impostor_bake::AUX_LEVELS as usize);
    // a texel wholly inside the square, seen from the horizon along +z: the vertex colour
    let g = oct_grid(Vec3::Z).round();
    let at = 4 * ((g.y as usize * FRAME as usize + 32) * SIDE as usize + g.x as usize * FRAME as usize + 32);
    // (the colour is premultiplied by the alpha, which `keep_area` may scale)
    let t = &albedo[0][at..at + 4];
    let a = t[3] as f32 / 255.0;
    assert!(a >= COVER_TEST, "{t:?}");
    for (got, want) in t[..3].iter().zip([90u8, 120, 60]) {
        let l = |v: u8| crate::props_lib::srgb_to_linear(v as f32 / 255.0);
        assert!((l(*got) / a - l(want)).abs() < 0.01, "{t:?}");
    }
    let k = key(&p, 0.5);
    assert_eq!(k, key(&p, 0.5));
    assert_ne!(k, key(&p, 0.4));
    lib.vertices[0].color[0] = 200;
    assert_ne!(k, key(&plants(&lib.cooked(), &c), 0.5));

    let dir = std::env::temp_dir().join(format!("plant-pictures-{}", std::process::id()));
    let baked = load_or_bake(plants(&lib.cooked(), &c), 0.5, Some(&dir));
    let again = load_or_bake(plants(&lib.cooked(), &c), 0.5, Some(&dir));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!baked.from_cache && again.from_cache);
    assert_eq!(baked.forms[0].info, again.forms[0].info);
    assert_eq!(baked.forms[0].albedo, again.forms[0].albedo);
    assert_eq!(baked.forms[0].aux, again.forms[0].aux);
}

#[test]
fn every_level_covers_the_share_the_mesh_covers() {
    // each view half covered by texels of a third's alpha: the test as it stands passes none
    let mut levels: Vec<Vec<u8>> = (0..LEVELS)
        .map(|l| {
            let side = (SIDE >> l) as usize;
            (0..side * side).flat_map(|k| if (k * 7919 % 101) < 50 { [30, 40, 20, 80 + (k % 40) as u8] } else { [0; 4] }).collect()
        })
        .collect();
    let area = levels[0].chunks_exact(4).map(|p| p[3] as f64 / 255.0).sum::<f64>() / f64::from(SIDE * SIDE);
    keep_area(&mut levels);
    for (l, level) in levels.iter().enumerate() {
        let side = (SIDE >> l) as usize;
        let got = level.chunks_exact(4).filter(|p| p[3] >= 128).count() as f64 / (side * side) as f64;
        assert!((got - area).abs() < 0.04, "level {l}: {got} of {area}");
    }
}

#[test]
fn the_trees_set_keeps_its_own() {
    use crate::props_lib2::{SURVEY_BASE, TREE_BASE, arbor_models::ARBOR_BASE};
    let layout = impostor_bake::Layout { street: 3, coastal: 0, arbor: 4, photoreal: false, geometry: 2 };
    assert_eq!(tree_form(&layout, TREE_BASE + 2), Some(2));
    assert_eq!(tree_form(&layout, TREE_BASE + 3), None);
    assert_eq!(tree_form(&layout, ARBOR_BASE + 1), Some(4));
    assert_eq!(tree_form(&layout, SURVEY_BASE + 1), Some(8));
    assert_eq!(tree_form(&layout, SURVEY_BASE + 2), None);
    assert_eq!(tree_form(&layout, crate::props_lib2::vegetation_models::V_GARDEN), None);
}

// ---- the step from mesh to picture, on the CPU ----

/// What a view of a plant shows, summed over its samples: the covered share, and over
/// it the colour, under a sun and under the sky.
#[derive(Clone, Copy, Default)]
struct Seen {
    area: f64,
    colour: f64,
    sun: f64,
    shade: f64,
}

impl Seen {
    fn add(&mut self, share: f32, albedo: Vec3, sun: f32, up: f32) {
        let y = f64::from(albedo.dot(Vec3::new(0.2126, 0.7152, 0.0722)) * share);
        self.area += f64::from(share);
        self.colour += y;
        self.sun += y * f64::from(sun);
        self.shade += y * f64::from(0.5 + 0.5 * up);
    }

    fn join(&mut self, o: Seen) {
        self.area += o.area;
        self.colour += o.colour;
        self.sun += o.sun;
        self.shade += o.shade;
    }

    /// The picture's over the mesh's: outline area, then the mean colour, lit and in shade.
    fn over(&self, mesh: &Seen) -> [f64; 4] {
        let mean = |s: &Seen, v: f64| v / s.area.max(1e-9);
        [self.area / mesh.area.max(1e-9), mean(self, self.colour) / mean(mesh, mesh.colour).max(1e-9), mean(self, self.sun) / mean(mesh, mesh.sun).max(1e-9), mean(self, self.shade) / mean(mesh, mesh.shade).max(1e-9)]
    }
}

/// The screen's samples round a plant seen along `-f`: `4` a pixel each way.
struct Screen {
    f: Vec3,
    right: Vec3,
    up: Vec3,
    /// Metres a pixel.
    px: f32,
    half: i32,
}

impl Screen {
    fn new(f: Vec3, radius: f32, px: f32) -> Self {
        let (right, up) = frame_basis(f);
        Screen { f, right, up, px, half: (radius / px).ceil() as i32 + 1 }
    }
    fn side(&self) -> usize {
        8 * self.half as usize
    }
    /// The sample's place on the plane through the centre (m).
    fn at(&self, x: usize, y: usize) -> Vec2 {
        let m = |v: usize| ((v as f32 + 0.5) / 4.0 - self.half as f32) * self.px;
        Vec2::new(m(x), m(y))
    }
}

/// The mesh itself: every triangle, alpha-tested at its map's finest texels.
fn mesh_seen(p: &Plant, centre: Vec3, s: &Screen, sun: Vec3, alpha_test: f32) -> Seen {
    let n = s.side();
    let mut depth = vec![f32::NEG_INFINITY; n * n];
    let mut hit = vec![(Vec3::ZERO, Vec3::ZERO); n * n];
    let m = &p.mesh;
    let (map, w, h) = (&p.maps.0, p.maps.1, p.maps.2);
    let sample = |m: f32| (m / s.px + s.half as f32) * 4.0;
    for t in m.indices.chunks_exact(3) {
        let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
        let q = ids.map(|k| Vec3::from(m.positions[k]) - centre);
        let [a, b, c] = q.map(|q| Vec2::new(sample(q.dot(s.right)), sample(q.dot(s.up))));
        let area = (b - a).perp_dot(c - a);
        if area.abs() < 1e-9 {
            continue;
        }
        let lo = a.min(b).min(c).floor().max(Vec2::ZERO);
        let hi = a.max(b).max(c).ceil().min(Vec2::splat(n as f32));
        for y in lo.y as usize..hi.y as usize {
            for x in lo.x as usize..hi.x as usize {
                let v = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w1 = (v - a).perp_dot(c - a) / area;
                let w2 = (b - a).perp_dot(v - a) / area;
                let w0 = 1.0 - w1 - w2;
                let k = y * n + x;
                let z = w0 * q[0].dot(s.f) + w1 * q[1].dot(s.f) + w2 * q[2].dot(s.f);
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 || z <= depth[k] {
                    continue;
                }
                let uv = Vec2::from(m.uvs[ids[0]]) * w0 + Vec2::from(m.uvs[ids[1]]) * w1 + Vec2::from(m.uvs[ids[2]]) * w2;
                let tx = ((uv.x * w as f32) as usize).min(w - 1);
                let ty = (((1.0 - uv.y) * h as f32) as usize).min(h - 1);
                let texel = &map[4 * (ty * w + tx)..4 * (ty * w + tx) + 4];
                let leaf = m.part[ids[0]] != 0;
                if leaf && (texel[3] as f32) < alpha_test * 255.0 {
                    continue;
                }
                let tex = Vec3::from_array(std::array::from_fn(|i| crate::props_lib::srgb_to_linear(texel[i] as f32 / 255.0)));
                let col = tex * (Vec3::from(m.colors[ids[0]]) * w0 + Vec3::from(m.colors[ids[1]]) * w1 + Vec3::from(m.colors[ids[2]]) * w2);
                let mut nrm = (Vec3::from(m.normals[ids[0]]) * w0 + Vec3::from(m.normals[ids[1]]) * w1 + Vec3::from(m.normals[ids[2]]) * w2).normalize_or(Vec3::Y);
                if nrm.dot(s.f) < 0.0 {
                    nrm = -nrm;
                }
                depth[k] = z;
                hit[k] = (col, nrm);
            }
        }
    }
    let mut out = Seen::default();
    for (d, (col, nrm)) in depth.iter().zip(&hit) {
        if *d > f32::NEG_INFINITY {
            out.add(1.0, *col, nrm.dot(sun).max(0.0), nrm.y);
        }
    }
    out
}

/// A picture's levels decoded as the sampler reads them.
struct Pages {
    albedo: Vec<Vec<[f32; 4]>>,
    aux: Vec<Vec<[f32; 4]>>,
}

impl Pages {
    fn new(albedo: &[Vec<u8>], aux: &[Vec<u8>]) -> Self {
        let lin = |v: u8| crate::props_lib::srgb_to_linear(v as f32 / 255.0);
        Pages {
            albedo: albedo.iter().map(|l| l.chunks_exact(4).map(|p| [lin(p[0]), lin(p[1]), lin(p[2]), p[3] as f32 / 255.0]).collect()).collect(),
            aux: aux.iter().map(|l| l.chunks_exact(4).map(|p| std::array::from_fn(|i| p[i] as f32 / 255.0)).collect()).collect(),
        }
    }
}

/// `textureSampleLevel` of view `g` at `p` (tree_impostors_common.wgsl `ti_page_uv`),
/// trilinear; `frame` the view's side at level 0.
fn sample(levels: &[Vec<[f32; 4]>], frame: u32, g: Vec2, p: Vec2, lod: f32) -> [f32; 4] {
    let half = 0.5 * lod.ceil().exp2() / frame as f32;
    let uv = Vec2::new(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5).clamp(Vec2::splat(half), Vec2::splat(1.0 - half));
    let uv = (g + uv) / GRID as f32;
    let one = |l: usize| {
        let side = (GRID * frame >> l) as usize;
        let t = uv * side as f32 - 0.5;
        let (x0, y0) = (t.x.floor(), t.y.floor());
        let (fx, fy) = (t.x - x0, t.y - y0);
        let at = |x: f32, y: f32| levels[l][(y.max(0.0) as usize).min(side - 1) * side + (x.max(0.0) as usize).min(side - 1)];
        let (a, b, c, d) = (at(x0, y0), at(x0 + 1.0, y0), at(x0, y0 + 1.0), at(x0 + 1.0, y0 + 1.0));
        std::array::from_fn::<f32, 4, _>(|i| (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy)
    };
    let l0 = (lod.floor() as usize).min(levels.len() - 1);
    let l1 = (l0 + 1).min(levels.len() - 1);
    let (a, b, t) = (one(l0), one(l1), lod - lod.floor());
    std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t)
}

/// The picture as tree_impostors.wgsl `ti_shade` reads it, along parallel rays.
/// `by_weight`: the plants' rule (the views' weighted share of passes), else the
/// trees' test on the blended coverage.
fn picture_seen(pages: &Pages, info: &ImpostorInfo, s: &Screen, sun: Vec3, by_weight: bool) -> Seen {
    let g = oct_grid(s.f);
    let cell = g.floor().min(Vec2::splat((GRID - 2) as f32));
    let fr = g - cell;
    let (mut va, mut w) = (cell, [1.0 - fr.x - fr.y, fr.x, fr.y]);
    if fr.x + fr.y > 1.0 {
        va = cell + 1.0;
        w = [fr.x + fr.y - 1.0, 1.0 - fr.y, 1.0 - fr.x];
    }
    let views = [va, cell + Vec2::X, cell + Vec2::Y];
    let w2 = w.map(|v| v.max(0.0) * v.max(0.0));
    let w = w2.map(|v| v / (w2[0] + w2[1] + w2[2]).max(1e-6));
    let rr = info.radius;
    let lod = (s.px / (2.0 * rr / FRAME as f32)).max(1e-4).log2().clamp(0.0, (LEVELS - 1) as f32);
    let aux_lod = (lod - 1.0).max(0.0);
    let d = -s.f / rr;
    let kmax = (0..3).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
    let mut out = Seen::default();
    for y in 0..s.side() {
        for x in 0..s.side() {
            let q = s.at(x, y);
            let o = (s.right * q.x + s.up * q.y + s.f * 4.0 * rr) / rr;
            // where the ray meets view `k`'s plane
            let ray = |k: usize| {
                let f = frame_dir(views[k].x as u32, views[k].y as u32);
                let (r, u) = frame_basis(f);
                (f, r, u, d.dot(f), o.dot(f))
            };
            let on = |p: Vec3, r: Vec3, u: Vec3| Vec2::new(p.dot(r), p.dot(u));
            {
                let (_, r, u, den, of) = ray(kmax);
                let q0 = on(o + d * (-of / den), r, u).clamp(Vec2::splat(-1.0), Vec2::ONE);
                if sample(&pages.albedo, FRAME, views[kmax], q0, (lod + 2.0).min((LEVELS - 1) as f32))[3] < 0.004 {
                    continue;
                }
            }
            let (mut col, mut cover, mut nrm, mut code, mut pass, mut all) = (Vec3::ZERO, 0.0, Vec3::ZERO, 0.0, 0.0, 0.0);
            for k in 0..3 {
                if w[k] <= 1e-4 {
                    continue;
                }
                let (f, r, u, den, of) = ray(k);
                let p0 = on(o + d * (-of / den), r, u);
                let h = sample(&pages.aux, AUX_FRAME, views[k], p0, aux_lod)[2] * 2.0 - 1.0;
                let q1 = on(o + d * ((h - of) / den), r, u);
                let a = if q1.abs().max_element() > 1.0 { [0.0; 4] } else { sample(&pages.albedo, FRAME, views[k], q1, lod) };
                let x = sample(&pages.aux, AUX_FRAME, views[k], q1, aux_lod);
                let nxy = Vec2::new(x[0], x[1]) * 2.0 - 1.0;
                let vn = r * nxy.x + u * nxy.y + f * (1.0 - nxy.length_squared()).max(0.0).sqrt();
                let wa = w[k] * a[3];
                all += w[k];
                pass += if a[3] >= COVER_TEST { w[k] } else { 0.0 };
                col += Vec3::new(a[0], a[1], a[2]) * w[k];
                cover += wa;
                nrm += vn * wa;
                code += x[3] * wa;
            }
            let share = if by_weight { pass / all.max(1e-6) } else { (cover >= COVER_TEST) as u32 as f32 };
            if share <= 0.0 {
                continue;
            }
            let inv = 1.0 / cover.max(1e-4);
            let mut n = (nrm * inv).normalize_or(Vec3::Y);
            if n.dot(s.f) < 0.0 {
                n = -n;
            }
            let (_, kappa) = decode(code * inv);
            let dif = 0.25 * (1.0 + sun.dot(s.f)) * (1.0 - kappa) + n.dot(sun).max(0.0) * kappa;
            out.add(share, col * inv, dif, n.y * kappa);
        }
    }
    out
}

/// The play look's plants, cooked as `tests/veg_family.rs` cooks them (without the
/// parts that hold no plant).
fn cooked() -> PropLibrary {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let extras = crate::props_lib2::LibExtras {
        ez: Some(&ez),
        stand_ins: true,
        species_lod: true,
        bedding: true,
        bed_edges: true,
        cycle_verge: true,
        bank_flowers: true,
        polo_hedge: true,
        verge_life: true,
        turf_fibres: true,
        switchback_plants: true,
        tree_impostors: true,
        ..Default::default()
    };
    eo_props::yards::set_enabled(true);
    eo_props::ground_plants::set_switches(eo_props::ground_plants::ALL);
    let lib = PropLibrary::cook_full(&paths.repo_root, &js, 0.3, &extras, [0.0; 4]);
    eo_props::ground_plants::set_switches(0);
    eo_props::yards::set_enabled(false);
    lib.unwrap()
}

/// Every plant the rule takes: the mesh at the middle of its own hand-over band against
/// its picture, from four sides at eye height. A report, with no limit set yet: run it with
/// `--ignored --nocapture` and it prints the whole table.
#[test]
#[ignore = "a report: cooks the whole library and bakes every plant (over a minute)"]
fn the_step_from_mesh_to_picture_keeps_outline_and_colour() {
    let lib = cooked();
    let names: std::collections::HashMap<u32, String> = crate::veg_family::catalog::list(&lib).into_iter().map(|p| (p.model, p.asset)).collect();
    let layout = impostor_bake::Layout { street: lib.tree_species.len() as u32, coastal: 0, arbor: 0, photoreal: false, geometry: 0 };
    let candidates = select(&Cooked::from(&lib), |id| tree_form(&layout, id).is_some());
    let all = plants(&Cooked::from(&lib), &candidates);
    assert!(all.len() >= 10, "{} plants", all.len());
    let each = level_bytes().iter().sum::<usize>() + std::mem::size_of::<ImpostorInfo>();
    println!("{} plants take a picture, {} bytes each, {:.1} MB", all.len(), each, (all.len() * each) as f64 / 1048576.0);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 8);
    let mut rows: Vec<(usize, [f64; 4], [f64; 4], f64)> = std::thread::scope(|scope| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = vec![];
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(p) = all.get(k) else { break };
                        let (info, albedo, aux) = bake_rgba(p, lib.alpha_test);
                        let pages = Pages::new(&albedo, &aux);
                        // the trees' own rules, for what the change buys
                        let white = Image::new(1, 1, &[255; 4]);
                        let src = Source { mesh: &p.mesh, leaves: Leaves::Own { leaf: &p.leaves, bark: &white }, transmission: 1.0, flags: 0 };
                        let (_, plain, plain_aux) = impostor_bake::bake_form_rgba(&src, &white, lib.alpha_test);
                        let plain = Pages::new(&plain, &plain_aux);
                        let c = p.candidate;
                        let px = 0.5 * (band(c.draw_m)[0] + band(c.draw_m)[1]) / focal_px();
                        let (mut mesh, mut new, mut old) = (Seen::default(), Seen::default(), Seen::default());
                        let mut worst: f64 = 0.0;
                        for azimuth in [0.0f32, 37.0, 118.0, 251.0] {
                            let (sin, cos) = azimuth.to_radians().sin_cos();
                            let f = Vec3::new(sin, 2f32.to_radians().tan(), cos).normalize();
                            // a sun 40 degrees up, 60 degrees round from the eye
                            let (ss, sc) = (azimuth + 60.0).to_radians().sin_cos();
                            let sun = Vec3::new(ss * 0.766, 0.643, sc * 0.766).normalize();
                            let s = Screen::new(f, info.radius, px);
                            let m = mesh_seen(p, Vec3::from(info.center), &s, sun, lib.alpha_test);
                            let n = picture_seen(&pages, &info, &s, sun, true);
                            worst = worst.max((n.area / m.area.max(1e-9) - 1.0).abs());
                            mesh.join(m);
                            new.join(n);
                            old.join(picture_seen(&plain, &info, &s, sun, false));
                        }
                        out.push((k, new.over(&mesh), old.over(&mesh), worst));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    rows.sort_by_key(|r| r.0);
    println!("model\tname\tpx\tarea colour sun shade (picture over mesh)\ttrees' rules\tworst view's area off");
    for (k, new, old, worst) in &rows {
        let c = all[*k].candidate;
        println!("{}\t{}\t{:.0}\t{:.2} {:.2} {:.2} {:.2}\t{:.2} {:.2} {:.2} {:.2}\t{:.2}", c.model, names.get(&c.model).map_or("?", String::as_str), c.pixels(), new[0], new[1], new[2], new[3], old[0], old[1], old[2], old[3], worst);
    }
    let spread = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        (v[0], v[v.len() / 10], v[v.len() / 2], v[v.len() * 9 / 10], v[v.len() - 1])
    };
    for (i, what) in ["area", "colour", "sun", "shade"].iter().enumerate() {
        println!("{what}: min, 10%, median, 90%, max: {:.3?}; trees' rules {:.3?}", spread(&rows.iter().map(|r| r.1[i]).collect::<Vec<_>>()), spread(&rows.iter().map(|r| r.2[i]).collect::<Vec<_>>()));
    }
}

// ---- the card ----

/// The plant switches together (`--leaf-light --measured-leaves --tree-screen-size
/// --full-far-crowns --plant-pictures --prop-room-light --tree-shadow-detail --far-canopy`), on the
/// play look: the card's own compiler builds every shader they change (the props, the far trees and
/// their pictures, the far terrain), and the pictures and the far canopy bind, with no error. The
/// CPU tests validate the same text, but only this meets the card's limits. Its own process: the
/// switches are global. Without a card it builds nothing and says so.
#[test]
fn vegetation_pipelines_build_on_the_gpu() {
    const KEY: &str = "EO_TEST_VEGETATION_GPU";
    if std::env::var_os(KEY).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tree_impostors::plant_pictures::tests::vegetation_pipelines_build_on_the_gpu", "--nocapture", "--test-threads=1"])
            .args(["--", "--far-canopy"]) // read from the command line (`far_canopy::requested`); a filter that names no test
            .env(KEY, "1")
            .output()
            .unwrap();
        let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{log}");
        let said: Vec<_> = log.lines().filter(|l| l.starts_with("vegetation gpu:")).collect();
        assert!(!said.is_empty(), "the test ran in its own process: {log}");
        for line in said {
            eprintln!("{line}");
        }
        return;
    }
    use crate::look::{AAA_ALL, NATURE_ALL, ShaderFeatures};
    use crate::scene::{GpuObject, ObjectKind, Vertex};
    let opts = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
        eprintln!("vegetation gpu: SKIPPED, no adapter, nothing built");
        return;
    };
    crate::look::set_shader_features(ShaderFeatures {
        cinematic: true,
        cinematic_shaders: true,
        game_cinematic: true,
        taa_polish: true,
        interior_volumes: true,
        aaa_buildings: AAA_ALL,
        nature: NATURE_ALL,
        ..ShaderFeatures::ALL
    });
    eo_props::survey_models::configure(true, true);
    eo_props::survey_models::set_natural_leaves(true);
    eo_props::survey_models::set_leaf_geometry(true);
    eo_props::survey_models::leaf_shapes::set(true);
    eo_props::survey_models::leaf_shapes::set_measured(true);
    eo_props::crown_light::set_enabled(true);
    crate::tree_impostors::set_enabled(true);
    crate::tree_impostors::set_by_size(true);
    crate::tree_impostors::set_full_far(true);
    crate::tree_impostors::plant_pictures::set_enabled(true);
    crate::props::set_tree_shadow_detail(true);
    crate::props_yards::set_room_light(true);
    assert!(crate::tree_impostors::enabled() && crate::props_yards::room_light_active() && crate::farshore::far_canopy::requested());

    let checked = |what: &str, build: &mut dyn FnMut()| {
        let internal = ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t = std::time::Instant::now();
        build();
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        for e in [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())].into_iter().flatten() {
            panic!("{what}: {e}");
        }
        eprintln!("vegetation gpu: {what}: built in {:.1} s", t.elapsed().as_secs_f64());
    };

    // a floor to stand on, as the other pipeline tests have
    let (mut v, mut i) = (vec![], vec![]);
    for k in 0..8 {
        let p = [if k & 1 != 0 { 20.0 } else { -20.0 }, if k & 2 != 0 { 0.0 } else { -1.0 }, if k & 4 != 0 { 20.0 } else { -20.0 }];
        v.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    let o = [GpuObject::new(ObjectKind::Terrain, [-20.0, -1.0, -20.0], [20.0, 0.0, 20.0], 0, 36, 0)];
    let r = crate::Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();

    checked("the far trees and their pictures", &mut || {
        assert!(r.attach_far_trees(&ctx) > 0, "the far trees' layer is on");
        let far = r.hlod_trees.get().unwrap();
        let ti = far.impostors().expect("the pictures' pipeline");
        let square = Square::new(crate::props_lib2::vegetation_models::V_GARDEN, 2.0, 100.0);
        let take = select(&square.cooked(), |_| false);
        let set = || load_or_bake(plants(&square.cooked(), &take), 0.5, None);
        let layout = impostor_bake::Layout { street: 1, coastal: 0, arbor: 0, photoreal: false, geometry: 0 };
        let trees = impostor_bake::ImpostorSet { layout, forms: set().forms, from_cache: false, millis: 0.0 };
        assert!(far.supply_impostors(&ctx.device, trees, &[[0.0, 1.0, 0.0, 2.0]]) > 0);
        assert!(ti.supply_plants(&ctx.device, set()) > 0);
        while !ti.ready() {
            ti.pump(&ctx.queue);
        }
        for _ in 0..64 {
            ti.update(&ctx.queue, true, [50.0, 60.0]);
        }
        assert!(ti.plants_ready());
        let tree = crate::hlod_trees::FarTree::impostor([0.0; 3], 0.0, [1.0; 3], 0, [1.0, 1.0], 0.0, 0);
        ti.set_pictured(&ctx.device, &ctx.queue, &[true, false].map(|plant| crate::tree_impostors::Pictured { tree, plant, band: plant.then_some([88.0, 100.0]) }));
    });

    checked("the far terrain with the trees' canopy", &mut || {
        let (w, h, texel_m) = (256usize, 256usize, 64.0);
        let header = eo_farshore::CookHeader {
            version: eo_farshore::COOK_VERSION.into(),
            frame: String::new(),
            origin_x: -8192.0,
            origin_z: -8192.0,
            texel_m,
            width: w,
            height: h,
            sea_level_y: eo_data::SEA_LEVEL_Y,
            heights: String::new(),
            classes: String::new(),
            shape: String::new(),
            source: String::new(),
            tiles: vec![],
            city_grid: String::new(),
        };
        let (cw, ch) = (w / 2, h / 2);
        let terrain = eo_farshore::FarTerrain { header, heights: vec![50.0; w * h], classes: vec![[0; 4]; cw * ch], shape: vec![[255, 128]; cw * ch], class_width: cw, class_height: ch, from: "test" };
        r.attach_farshore(&ctx, &crate::farshore::FarInit { terrain: &terrain, grid: [-1000.0, -1000.0, 1000.0, 1000.0], reach: [-8000.0, -8000.0, 8000.0, 8000.0], plan_scale: 1.0, height_scale: 1.0, outer: None });
        assert!(crate::farshore::shader_source_for_tests().contains("const FC_LIFT_FULL_M"), "the canopy is in the far terrain's shader");
    });

    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let lens = eo_data::CaStandards::load(&paths).unwrap().metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let lib = crate::props_lib::PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    checked("every prop pipeline", &mut || {
        crate::props::PropsGpu::new(&r.props_init(&ctx), &lib).unwrap();
    });
}
