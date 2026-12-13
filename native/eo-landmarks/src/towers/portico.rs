//! The east entrance facing Civic Center Plaza. Visual proportions from Commons:
//! Mike Hofmann, File:San_Francisco_City_Hall_2.JPG (CC BY-SA 3.0), three
//! entrances and a shared stair. Supercarwaar, File:San_Francisco_City_Hall_(front).jpg
//! (CC BY-SA 4.0), paired end columns, stacked windows, oval panels and relief.
//! The site's portico bounds and floor levels are retained. Relative proportions
//! and the subdivision of the stair are estimates from those views.

use super::{GroundGrid, MeshArrays, PI, Rgb, V3, Value, hex, n};

pub(super) fn enabled(args: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>) -> bool {
    let mut on = false;
    for arg in args {
        if arg.as_ref() == "--no-civic-entrance" {
            return false;
        }
        on |= arg.as_ref() == "--civic-entrance";
    }
    on
}

/// Batch the completed facade by finish. Only the exported gold vertex colour
/// belongs to the gilded-cladding draw, where towers3::city_hall4 applies gold F0.
/// Each indexed triangle of the window/door assembly has a single finish.
pub(super) fn batch_by_finish(out: &mut super::Out, gold: Rgb) {
    let [_, (metal_key, metal), (window_key, joinery)] = out.groups.as_mut_slice() else {
        unreachable!("City Hall has three material groups");
    };
    debug_assert!(metal_key.as_str() == "dome" && window_key.as_str() == "windows");
    let gilt = gold.map(|c| c as f32);
    let mut glass = super::Frozen {
        name: joinery.name.clone(),
        min_y: f64::INFINITY,
        max_y: f64::NEG_INFINITY,
        ..Default::default()
    };
    let mut map = Vec::with_capacity(joinery.vertices());
    for i in (0..joinery.positions.len()).step_by(3) {
        let rgb = &joinery.colors[i..i + 3];
        let is_metal = rgb == &gilt[..];
        let dst = if is_metal { &mut *metal } else { &mut glass };
        map.push((is_metal, dst.vertices() as u32));
        dst.positions
            .extend_from_slice(&joinery.positions[i..i + 3]);
        dst.normals.extend_from_slice(&joinery.normals[i..i + 3]);
        dst.colors.extend_from_slice(rgb);
        let y = joinery.positions[i + 1] as f64;
        dst.min_y = dst.min_y.min(y);
        dst.max_y = dst.max_y.max(y);
    }
    for tri in joinery.indices.chunks_exact(3) {
        let [(m, a), (n, b), (k, c)] = [tri[0], tri[1], tri[2]].map(|i| map[i as usize]);
        debug_assert!(m == n && n == k);
        let dst = if m { &mut *metal } else { &mut glass };
        dst.indices.extend_from_slice(&[a, b, c]);
    }
    *joinery = glass;
}

/// Coordinates are along the facade, outward from the base wall, and above
/// the building datum. Return the pitch of the three main column bays.
pub(super) fn build(
    stone: &mut MeshArrays,
    joinery: &mut MeshArrays,
    d: &Value,
    ground: &GroundGrid,
    outer: f64,
    p: impl Fn(f64, f64, f64) -> V3,
    block: impl Fn(&mut MeshArrays, f64, f64, f64, f64, f64, f64, Rgb),
) -> f64 {
    let (light, shade, window, gilt) = (
        hex(d, "stoneSrgb"),
        hex(d, "stoneShadeSrgb"),
        hex(d, "windowSrgb"),
        hex(d, "goldSrgb"),
    );
    let (width, depth) = (n(d, "porticoWidthM") / 2.0, n(d, "porticoDepthM"));
    let (base, col, ent) = (
        n(d, "baseStoreyM"),
        n(d, "colonnadeTopM"),
        n(d, "entablatureTopM"),
    );
    let loggia = n(d, "loggiaDepthM");
    let radius = n(d, "columnRadiusM");
    // About 180 pixels between main column centres for 344 from axis to
    // outer column in the front view. A door and both windows share each axis.
    let pitch = outer * (180.0 / 344.0);
    let face = |m: &mut MeshArrays, a, b, z, lo, hi, c| {
        m.quad(p(b, z, lo), p(a, z, lo), p(a, z, hi), p(b, z, hi), c);
    };
    let (stair, landing, wall, door) = (1.64 * pitch, loggia, 0.80 * loggia, 0.30 * loggia);
    let [x, datum, z] = p(0.0, depth, 0.0);
    let toe = ground.at(x, z) - datum;
    // The stair occupies about a fifth of the visible base storey. Keep
    // the entire run between the inboard landing and the authored front line.
    let sill = toe + (base - toe) * 0.20;
    let soffit = base - 0.5;
    let tread = |mesh: &mut MeshArrays, front, back, h| {
        mesh.quad(
            p(stair, front, h),
            p(-stair, front, h),
            p(-stair, back, h),
            p(stair, back, h),
            light,
        );
    };
    tread(stone, landing, door, sill);
    let mut prev = -0.5;
    for i in 0..10 {
        let z = depth - (depth - landing) * i as f64 / 10.0;
        let back = depth - (depth - landing) * (i + 1) as f64 / 10.0;
        let h = toe + (sill - toe) * (i + 1) as f64 / 10.0;
        face(stone, -stair, stair, z, prev, h, shade);
        tread(stone, z, back, h);
        prev = h;
    }
    for side in [-1.0, 1.0] {
        block(
            stone,
            side * (width + stair) / 2.0,
            depth / 2.0,
            -0.5,
            soffit,
            (width - stair) / 2.0,
            depth / 2.0,
            light,
        );
    }
    block(
        stone,
        0.0,
        depth / 2.0,
        soffit,
        base,
        width,
        depth / 2.0,
        shade,
    );

    // Build continuous jambs and curved soffits back to the recessed glass.
    // Each spandrel terminates at the arch. No front wall spans a doorway.
    let r = pitch * 0.30;
    let spring = sill + (base - sill) * 0.80 - r;
    let mut last = -stair;
    for x in [-pitch, 0.0, pitch] {
        face(stone, last, x - r, wall, sill, soffit, light);
        last = x + r;
        face(joinery, x - r, x + r, door, sill, spring, window);
        for a in [x - r, x + r] {
            let (lo, hi) = if a < x {
                (spring, sill)
            } else {
                (sill, spring)
            };
            stone.quad(
                p(a, door, lo),
                p(a, door, hi),
                p(a, wall, hi),
                p(a, wall, lo),
                shade,
            );
        }
        let arch = |i: i32, z, rad: f64| {
            let (s, c) = (PI * i as f64 / 12.0).sin_cos();
            p(x + rad * c, z, spring + rad * s)
        };
        for i in 0..12 {
            let a = arch(i, wall, r);
            let b = arch(i + 1, wall, r);
            let c = arch(i + 1, door, r);
            let e = arch(i, door, r);
            stone.quad(e, c, b, a, shade);
            let cap = |i: i32| p(x + r * (PI * i as f64 / 12.0).cos(), wall, soffit);
            stone.quad(a, b, cap(i + 1), cap(i), light);
            joinery.tri(p(x, door, spring), c, e, window);
            let rim = |i| arch(i, wall + radius * 0.18, r * 0.94);
            stone.quad(rim(i), rim(i + 1), b, a, shade);
        }

        // The joinery shares the panes' local frame. Extrude the front contour
        // back to the substrate. Skip its coincident back and ends buried in
        // a jamb, the sill, a rail or the arch reveal.
        let bar = radius * 0.10;
        let trim =
            |mesh: &mut MeshArrays, outline: [[f64; 2]; 4], z: f64, sides: [bool; 4], color| {
                let front = outline.map(|[s, h]| p(s, z + bar, h));
                let back = outline.map(|[s, h]| p(s, z, h));
                mesh.quad(front[0], front[1], front[2], front[3], color);
                for (j, visible) in sides.into_iter().enumerate() {
                    if visible {
                        let k = (j + 1) % 4;
                        mesh.quad(front[j], back[j], back[k], front[k], color);
                    }
                }
            };
        let panel = |left, right, lo, hi| [[right, lo], [left, lo], [left, hi], [right, hi]];
        let upright = [false, true, false, true];
        let transom = sill + (spring - sill) * 0.85;
        for offset in [-0.52 * r, 0.0, 0.52 * r] {
            trim(
                joinery,
                panel(x + offset - bar, x + offset + bar, sill, transom),
                door,
                upright,
                gilt,
            );
        }
        for y in [transom + bar, spring] {
            trim(
                joinery,
                panel(x - r, x + r, y - bar, y + bar),
                door,
                [true, false, true, false],
                gilt,
            );
        }

        // A narrow foot keeps the seven spokes separate where they meet
        // the spring rail. Intersect both tips with the actual 12 arch facets.
        for i in -3..=3 {
            let a = i as f64 * PI / 8.0;
            let root = x + bar * a.tan();
            let tip = |side: f64| {
                let theta = a + side * (0.5 * bar / r).asin();
                let facet = PI / 12.0;
                let mid = ((theta / facet).floor() + 0.5) * facet;
                let reach = r * (facet * 0.5).cos() / (theta - mid).cos();
                [x + reach * theta.sin(), spring + reach * theta.cos()]
            };
            let (left, right) = (tip(-1.0), tip(1.0));
            let lo = spring + bar;
            let contour = [
                [root + bar * 0.14, lo],
                [root - bar * 0.14, lo],
                left,
                right,
            ];
            trim(joinery, contour, door, upright, gilt);
            // Every other spoke straddles an arch vertex.
            if i % 2 == 0 {
                let z = door + bar;
                joinery.tri(
                    p(left[0], z, left[1]),
                    arch(6 - i * 3 / 2, z, r),
                    p(right[0], z, right[1]),
                    gilt,
                );
            }
        }

        // Two stacked windows in the wall behind each colonnade bay.
        let upper = |f: f64| base + f * (col - base);
        let pane = -loggia + 0.03;
        let half = pitch * 0.14;
        for (lo, hi) in [(upper(0.03), upper(0.28)), (upper(0.42), upper(0.62))] {
            face(joinery, x - half, x + half, pane, lo, hi, window);
            let mid = (lo + hi) / 2.0;
            trim(
                stone,
                panel(x - half, x + half, mid - bar, mid + bar),
                pane,
                [true; 4],
                light,
            );
            for y in [lo, hi] {
                block(
                    stone,
                    x,
                    -loggia + bar,
                    y - bar,
                    y + bar,
                    half * 1.35,
                    2.0 * bar,
                    light,
                );
            }
        }
    }
    face(stone, last, stair, wall, sill, soffit, light);

    // A shallow faceted panel gives both the oval frames and the pediment
    // relief a silhouette and real grazing shadows. Wind toward the plaza.
    let oval = |m: &mut MeshArrays,
                x: f64,
                z: f64,
                y: f64,
                rx: f64,
                ry: f64,
                tilt: f64,
                relief: f64,
                color| {
        let rim = |i: i32, scale: f64, lift: f64| {
            let (s, c) = (i as f64 * PI / 6.0).sin_cos();
            let (sy, cy) = tilt.sin_cos();
            p(
                x + scale * (rx * c * cy - ry * s * sy),
                z + lift,
                y + scale * (rx * c * sy + ry * s * cy),
            )
        };
        for i in 0..12 {
            let a = rim(i, 0.78, relief);
            let b = rim(i + 1, 0.78, relief);
            m.quad(a, b, rim(i + 1, 1.0, 0.0), rim(i, 1.0, 0.0), shade);
            m.tri(p(x, z + 1.22 * relief, y), b, a, color);
        }
    };
    let mid = base + (col - base) * 0.82;
    for x in [-pitch, 0.0, pitch] {
        oval(
            stone,
            x,
            -loggia,
            mid,
            pitch * 0.22,
            (col - base) * 0.13,
            0.0,
            radius * 0.43,
            light,
        );
    }

    // The low metal balcony screen and rail cross all three entrances.
    let rail = n(d, "balustradeM");
    let span = 1.65 * pitch;
    block(
        joinery,
        0.0,
        depth,
        base + 0.9 * rail,
        base + rail,
        span,
        radius * 0.14,
        gilt,
    );
    for i in 0..=36 {
        let x = (span - radius * 0.15) * (i as f64 / 18.0 - 1.0);
        let r = radius * if i % 6 == 0 { 0.15 } else { 0.06 };
        let section = |h| {
            let back = depth - radius * 0.10;
            [
                p(x + r, depth, h),
                p(x - r, depth, h),
                p(x - r, back, h),
                p(x + r, back, h),
            ]
        };
        // Both ends meet solids. Keep all four exposed sides.
        joinery.hexahedron(
            section(base),
            section(base + 0.9 * rail),
            gilt,
            crate::geometry::Faces {
                top: false,
                bottom: false,
            },
        );
    }

    // The east pediment has a band of rosettes below a stepped cornice.
    let front = depth + 0.3;
    let w = width + 0.4;
    let rise = n(d, "pedimentRiseM");
    let ledge = 0.12 * (ent - col);
    block(stone, 0.0, front, ent - ledge, ent, w, ledge, light);
    for i in -5..=5 {
        let x = pitch * i as f64 / 3.0;
        oval(
            stone,
            x,
            front,
            (col + ent) * 0.5,
            radius,
            radius,
            0.0,
            ledge * 0.52,
            light,
        );
    }
    for i in -6..=6 {
        let x = (w - radius) * i as f64 / 6.0;
        block(
            stone,
            x,
            front,
            ent - 1.8 * ledge,
            ent - ledge,
            radius * 0.7,
            ledge * 0.75,
            light,
        );
    }

    // Indicate the central figure, shield and flanking groups in low relief.
    // Positions and proportions within the triangle follow the front photo.
    let carve = |m: &mut MeshArrays, x: f64, y: f64, rx: f64, ry: f64, tilt, lift| {
        oval(
            m,
            x * w,
            front,
            ent + y * rise,
            rx * w,
            ry * rise,
            tilt,
            ledge * lift,
            light,
        );
    };
    carve(stone, 0.0, 0.42, 0.080, 0.32, -0.08, 1.3);
    carve(stone, 0.012, 0.745, 0.026, 0.069, 0.0, 1.5);
    carve(stone, 0.092, 0.56, 0.083, 0.053, 0.18, 1.2);
    carve(stone, -0.105, 0.37, 0.064, 0.24, 0.12, 1.6);
    for side in [-1.0, 1.0] {
        carve(stone, side * 0.235, 0.30, 0.065, 0.18, side * 0.40, 1.1);
        carve(stone, side * 0.225, 0.51, 0.024, 0.062, 0.0, 1.2);
        carve(stone, side * 0.410, 0.18, 0.19, 0.09, -side * 0.15, 1.0);
        carve(stone, side * 0.615, 0.12, 0.09, 0.053, -side * 0.13, 0.9);
    }
    pitch
}

#[test]
fn city_hall_civic_entrance_has_three_recessed_doors_and_steps() {
    use super::{Frozen, Out, city_hall_facade, v2};

    let (yes, no) = ("--civic-entrance", "--no-civic-entrance");
    assert!(!enabled(["--play-look", "--dome-cladding"]));
    assert!(enabled([yes]));
    assert!(!enabled([yes, no]));
    assert!(!enabled([no, yes]));

    let js = crate::LandmarksJs::get();
    let site = &js.buildings["city-hall"];
    let ground = js.registry["city-hall"].ground.sampled(&|_, _| Some(0.0));
    let old = city_hall_facade(site, &ground, true, true, false);
    let new = city_hall_facade(site, &ground, true, true, true);
    fn group<'a>(o: &'a Out, name: &str) -> &'a Frozen {
        &o.groups.iter().find(|(k, _)| k == name).unwrap().1
    }
    assert_eq!(old.stats, new.stats);
    assert_eq!(old.far.positions, new.far.positions);
    assert_eq!(group(&old, "dome").positions, group(&new, "dome").positions);
    let budget = &js.registry["city-hall"].budget;
    let near: usize = new.groups.iter().map(|(_, m)| m.triangles()).sum();
    eprintln!(
        "City Hall entrance and dome: {near} near and {} far triangles",
        new.far.triangles()
    );
    assert!(new.groups.len() <= n(budget, "mainDraws") as usize);
    assert!(near <= n(budget, "triangles") as usize);
    assert!(new.far.triangles() <= n(budget, "farTriangles") as usize);

    // Ray cast the emitted triangles from Civic Center Plaza. A pane behind
    // an uncut panel or a backwards-facing triangle cannot pass this check.
    let fr = &site["frame"];
    let (u, v) = (v2(&fr["u"]), v2(&fr["v"]));
    let (cx, cz, wall) = (n(fr, "cx"), n(fr, "cz"), n(fr, "hv"));
    let nearest = |mesh: &Frozen, x: f64, y: f64| {
        let point = |i: u32| {
            let q = &mesh.positions[3 * i as usize..];
            let (dx, dz) = (q[0] as f64 - cx, q[2] as f64 - cz);
            [
                dx * u[0] + dz * u[1],
                q[1] as f64,
                -dx * v[0] - dz * v[1] - wall,
            ]
        };
        let mut best = f64::NEG_INFINITY;
        for tri in mesh.indices.chunks_exact(3) {
            let (a, b, c) = (point(tri[0]), point(tri[1]), point(tri[2]));
            let (bx, by, cx, cy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
            let det = bx * cy - by * cx;
            if det >= -1e-5 {
                continue;
            }
            let s = ((x - a[0]) * cy - (y - a[1]) * cx) / det;
            let t = ((y - a[1]) * bx - (x - a[0]) * by) / det;
            if s >= -1e-6 && t >= -1e-6 && s + t <= 1.000001 {
                best = best.max(a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]));
            }
        }
        best
    };
    let (stone, glass) = (group(&new, "stone"), group(&new, "windows"));
    let solid = group(&old, "stone");
    for x in [-7.8, 0.0, 7.8] {
        for h in [3.5, 6.2, 10.8, 15.0] {
            let a = nearest(glass, x + 0.4, h);
            let b = nearest(stone, x + 0.4, h);
            assert!(
                a.is_finite() && a > b,
                "bay {x}, height {h}: glass {a}, stone {b}"
            );
        }
        let leaf = nearest(glass, x + 0.4, 3.5);
        let jamb = nearest(stone, x + 2.6, 3.5);
        assert!(leaf > 0.0 && leaf < jamb && jamb < nearest(solid, x, 3.5));
        assert!(nearest(stone, x + 2.0, 6.7) > leaf, "arched head at {x}");
    }
    let mut prev = f64::INFINITY;
    for i in 0..10 {
        let front = nearest(stone, 0.0, (i as f64 + 0.5) * 0.17);
        assert!(front > 0.0 && front < prev, "riser {i}: {front}");
        prev = front;
    }
    assert!(nearest(stone, 0.0, 27.0) > nearest(solid, 0.0, 27.0));
}

#[test]
fn city_hall_civic_entrance_batches_gilt_and_attaches_each_frame() {
    use super::{city_hall_finished, v2};
    let js = crate::LandmarksJs::get();
    let site = &js.buildings["city-hall"];
    let entry = &js.registry["city-hall"];
    let g = entry.ground.sampled(&|_, _| Some(0.0));
    let (fr, d) = (&site["frame"], &site["dimensions"]);
    let (u, v) = (v2(&fr["u"]), v2(&fr["v"]));
    let (cx, cz, wall) = (n(fr, "cx"), n(fr, "cz"), n(fr, "hv"));
    let local = |p: &[f32]| {
        let (x, z) = (p[0] as f64 - cx, p[2] as f64 - cz);
        [
            x * u[0] + z * u[1],
            p[1] as f64,
            -x * v[0] - z * v[1] - wall,
        ]
    };
    let gold = hex(d, "goldSrgb").map(|c| c as f32);
    let window = hex(d, "windowSrgb").map(|c| c as f32);
    let eps = 0.00005;
    for dome in [false, true] {
        let old = city_hall_finished(site, &g, true, dome, false);
        let new = city_hall_finished(site, &g, true, dome, true);
        let budget = &entry.budget;
        let near: usize = new.groups.iter().map(|(_, mesh)| mesh.triangles()).sum();
        assert!(near <= n(budget, "triangles") as usize);
        assert!(new.far.triangles() <= n(budget, "farTriangles") as usize);
        assert_eq!(old.far.indices, new.far.indices);
        assert_eq!(old.far.positions, new.far.positions);
        assert_eq!(old.stats, new.stats);
        assert_eq!(new.groups.len(), n(budget, "mainDraws") as usize);
        for ((name, mesh), (key, _)) in new.groups.iter().zip(&old.groups) {
            assert_eq!(name, key);
            assert_eq!(mesh.positions.len(), mesh.normals.len());
            assert_eq!(mesh.positions.len(), mesh.colors.len());
            assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices()));
            let ys = mesh.positions.chunks_exact(3).map(|q| q[1] as f64);
            assert!((ys.clone().fold(f64::INFINITY, f64::min) - mesh.min_y).abs() < eps);
            assert!((ys.fold(f64::NEG_INFINITY, f64::max) - mesh.max_y).abs() < eps);
        }
        let (stone, metal, glass) = (&new.groups[0].1, &new.groups[1].1, &new.groups[2].1);
        assert_eq!(new.groups[1].0, "dome");
        assert_eq!(new.groups[2].0, "windows");
        let roof = &old.groups[1].1;
        assert!(metal.positions.starts_with(&roof.positions));
        assert!(metal.indices.starts_with(&roof.indices));
        assert!(glass.colors.chunks_exact(3).all(|c| c == &window[..]));
        assert!(
            metal.colors[roof.colors.len()..]
                .chunks_exact(3)
                .all(|c| c == &gold[..])
        );

        // The rear of each spoke meets the pane and its foot meets the
        // rail. No triangles span under the rail or behind the glass plane.
        let base = n(d, "baseStoreyM");
        let pitch = (n(d, "porticoWidthM") / 2.0 - 2.0) * (180.0 / 344.0);
        let bar = n(d, "columnRadiusM") * 0.10;
        let back = n(d, "loggiaDepthM") * 0.30;
        let spring_top = base * 0.84 - pitch * 0.30 + bar;
        let mut contacts = 0;
        let mut balcony = false;
        for tri in metal.indices[roof.indices.len()..].chunks_exact(3) {
            let pts = [tri[0], tri[1], tri[2]].map(|i| local(&metal.positions[3 * i as usize..]));
            if pts.iter().all(|p| p[1] >= base - eps) {
                balcony = true;
                continue;
            }
            assert!(
                pts.iter()
                    .all(|p| (back - eps..=back + bar + eps).contains(&p[2]))
            );
            if pts.iter().any(|p| p[1] > spring_top + eps) {
                assert!(pts.iter().all(|p| p[1] >= spring_top - eps));
                contacts += pts
                    .iter()
                    .filter(|p| (p[1] - spring_top).abs() < eps && (p[2] - back).abs() < eps)
                    .count();
            }
        }
        assert!(balcony && contacts >= 2 * 7 * 3);

        // Both rows in all three bays have a return down to the pane.
        let pane = -n(d, "loggiaDepthM") + 0.03;
        for x in [-pitch, 0.0, pitch] {
            for t in [0.155, 0.52] {
                let y = base + t * (n(d, "colonnadeTopM") - base);
                assert!(stone.indices.chunks_exact(3).any(|tri| {
                    let pts =
                        [tri[0], tri[1], tri[2]].map(|i| local(&stone.positions[3 * i as usize..]));
                    pts.iter()
                        .all(|q| (q[0] - x).abs() <= pitch * 0.15 && (q[1] - y).abs() < bar + eps)
                        && pts.iter().any(|q| (q[2] - pane).abs() < eps)
                        && pts.iter().any(|q| (q[2] - pane - bar).abs() < eps)
                }));
            }
        }
    }
}
