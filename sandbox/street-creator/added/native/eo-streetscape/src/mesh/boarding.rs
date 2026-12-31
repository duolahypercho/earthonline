//! Cook the recorded platform and the footway that terminates on it into
//! the same tiles as the roadway. All elevations come from those tiles.
use super::*;
use crate::geom2d::{cross, dot};
use crate::ingest::{BoardingAccess, SourceNetwork};
use anyhow::{Context, Result, ensure};
use eo_data::standards::Rulebook;

type Pt = [f64; 3];
type Quad = [Pt; 4];
type Builders = BTreeMap<(i32, i32), TileBuilder>;

fn xy([x, _, z]: Pt) -> P2 {
    [x, z]
}
fn at([x, z]: P2, h: f64) -> Pt {
    [x, h, z]
}
fn plane(t: [Pt; 3], p: P2) -> Option<f64> {
    let [a, b, c] = t.map(xy);
    let det = cross(sub(b, a), sub(c, a));
    if det.abs() < 1e-10 {
        return None;
    }
    let u = cross(sub(p, a), sub(c, a)) / det;
    let v = cross(sub(b, a), sub(p, a)) / det;
    (u >= -1e-7 && v >= -1e-7 && u + v <= 1. + 1e-7)
        .then(|| t[0][1] + u * (t[1][1] - t[0][1]) + v * (t[2][1] - t[0][1]))
}

struct Support {
    curb: Vec<[Pt; 3]>,
    asphalt: Vec<[Pt; 3]>,
}

impl Support {
    fn from_world(world: &MeshWorld, b: &BoardingAccess) -> Self {
        let mut table = Self {
            curb: vec![],
            asphalt: vec![],
        };
        let radius = dist(b.access[0], b.access[1])
            + dist(b.access[1], b.access[2])
            + dist(b.corners[0], b.corners[2]);
        let c = b.access[1];
        for tile in world.tiles.values() {
            for (ix, &k) in tile.indices.chunks_exact(3).zip(&tile.surface_kinds) {
                if !matches!(
                    k,
                    SurfaceKind::Asphalt | SurfaceKind::Gutter | SurfaceKind::CurbTop
                ) {
                    continue;
                }
                let flags = tile.semantics[ix[0] as usize].flags;
                if flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND) != 0 {
                    continue;
                }
                let t = [0, 1, 2].map(|i| tile.positions[ix[i] as usize].map(f64::from));
                if !t.iter().any(|v| dist(xy(*v), c) < radius) {
                    continue;
                }
                if k == SurfaceKind::CurbTop {
                    table.curb.push(t);
                } else {
                    table.asphalt.push(t);
                }
            }
        }
        table
    }

    // First intersection of the short access leg with the actual kerb lip.
    // Taking both ends separately closes a skewed or sloping street.
    fn lip(&self, p: P2, ray: P2, max: f64) -> Option<Pt> {
        let mut nearest = None;
        let mut best = max;
        for t in &self.curb {
            for i in 0..3 {
                let a = t[i];
                let b = t[(i + 1) % 3];
                let edge = sub(xy(b), xy(a));
                let dp = sub(xy(a), p);
                let det = cross(ray, edge);
                if det.abs() < 1e-10 {
                    continue;
                }
                let s = cross(dp, edge) / det;
                let u = cross(dp, ray) / det;
                if (0.0..=1.).contains(&u) && s > 0. && s < best {
                    best = s;
                    nearest = Some(at(add(p, scale(ray, s)), a[1] + u * (b[1] - a[1])));
                }
            }
        }
        nearest
    }
}

fn signed_area(q: &[ClipVert]) -> f64 {
    if q.len() < 3 {
        return 0.;
    }
    let a = xy(q[0].pos);
    q[1..]
        .windows(2)
        .map(|p| cross(sub(xy(p[0].pos), a), sub(xy(p[1].pos), a)))
        .sum::<f64>()
        * 0.5
}

fn outside(poly: &[ClipVert], q: &[P2; 4], result: &mut Vec<Vec<ClipVert>>) {
    let sign = cross(sub(q[1], q[0]), sub(q[2], q[0])).signum();
    let mut inside = poly.to_vec();
    let first = result.len();
    for i in 0..4 {
        let a = q[i];
        let d = sub(q[(i + 1) % 4], a);
        let distance = |v: ClipVert| sign * cross(d, sub(xy(v.pos), a));
        let cut = clip_poly_halfplane(&inside, |v| -distance(v));
        if signed_area(&cut).abs() > 1e-9 {
            result.push(cut);
        }
        inside = clip_poly_halfplane(&inside, distance);
        if signed_area(&inside).abs() < 1e-9 {
            result.truncate(first);
            result.push(poly.to_vec());
            return;
        }
    }
}

/// Intersect only the ground-level road with the positive-area footprint.
/// Keep curb, guide rails and marking UVs on the original grade.
fn remove_base(world: &mut MeshWorld, top: &[Quad]) {
    let cuts = top.iter().map(|q| q.map(xy)).collect::<Vec<_>>();
    let points = cuts.iter().flatten().copied().collect::<Vec<_>>();
    let bounds = crate::geom2d::bbox(&points);
    for tile in world.tiles.values_mut() {
        let mut out = Vec::new();
        let mut kinds = Vec::new();
        for (ix, &kind) in tile.indices.chunks_exact(3).zip(&tile.surface_kinds) {
            let first = ix[0] as usize;
            let flags = tile.semantics[first].flags;
            let tri = [0, 1, 2].map(|j| ClipVert {
                pos: tile.positions[ix[j] as usize].map(f64::from),
                sem: tile.semantics[ix[j] as usize],
            });
            let overlap = crate::geom2d::bboxes_overlap(
                bounds,
                crate::geom2d::bbox(&tri.map(|p| xy(p.pos))),
                0.,
            );
            if !overlap
                || flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND) != 0
                || !matches!(
                    kind,
                    SurfaceKind::Asphalt
                        | SurfaceKind::Gutter
                        | SurfaceKind::JunctionPad
                        | SurfaceKind::Marking
                )
            {
                out.extend_from_slice(ix);
                kinds.push(kind);
                continue;
            }
            let mut polys = vec![tri.to_vec()];
            for clip in &cuts {
                let mut parts = Vec::new();
                for p in &polys {
                    outside(p, clip, &mut parts);
                }
                polys = parts;
            }
            if polys.len() == 1
                && polys[0].len() == 3
                && polys[0].iter().zip(&tri).all(|(p, t)| p.pos == t.pos)
            {
                out.extend_from_slice(ix);
                kinds.push(kind);
                continue;
            }
            for p in polys {
                for ab in p[1..].windows(2) {
                    let chunk = [p[0], ab[0], ab[1]];
                    let pts = chunk.map(|v| Vec3::from_array(v.pos.map(|f| f as f32)));
                    let normal = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
                    if normal.length_squared() < 1e-12 {
                        continue;
                    }
                    for (v, pt) in chunk.into_iter().zip(pts) {
                        out.push(tile.positions.len() as u32);
                        tile.positions.push(pt.to_array());
                        tile.normals.push(normal.normalize().to_array());
                        tile.colors.push(tile.colors[first]);
                        tile.semantics.push(v.sem);
                    }
                    kinds.push(kind);
                }
            }
        }
        tile.indices = out;
        tile.surface_kinds = kinds;
    }
}

struct Approach {
    top: Vec<Quad>,
    walls: Vec<[Pt; 2]>,
    bars: Vec<Vec<Pt>>,
    invert: f64,
    diameter: f64,
    rail_height: f64,
    interval: f64,
}

impl Approach {
    fn fit(surface: &Support, b: &BoardingAccess, rb: &Rulebook) -> Result<Self> {
        let rule = rb.stair_standards()?;
        let [sidewalk, bend, end] = b.access;
        let dir = normalize(sub(end, bend));
        let into = normalize(sub(sidewalk, bend));
        ensure!(
            dot(dir, into).abs() < 0.25,
            "unsupported boarding approach angle"
        );
        let n = scale(right_normal(dir), dot(into, right_normal(dir)).signum());
        let [a, b1, c, d] = b.corners;
        ensure!(
            dot(sub(d, a), n) > 0. && dot(sub(b1, a), dir) > 0.,
            "inverted boarding polygon"
        );
        let diam = rule.handrail_diameter_m();
        let clear = rb.sidewalk_throughway_min()?.max(rb.curb_ramp_width()?);
        // Carry the mapped platform width through its access ramp. The
        // lower turn must retain its clear width after the mandatory
        // handrail return extends past the beginning of the slope.
        let width = dist(d, a);
        let landing = (0.5 * rule.landing_depth_m)
            .max(0.5 * dist(a, b1))
            .max(0.5 * clear + 2. * diam + rule.handrail_extension_min_m);
        ensure!(width - 3. * diam >= clear, "boarding surface too narrow");
        let h = width * 0.5;
        let base = |s: f64, t: f64| add(add(bend, scale(dir, s)), scale(n, t));
        let lip = |s: f64| {
            surface
                .lip(base(s, h), into, dist(sidewalk, bend))
                .context("access leg does not reach a curb")
        };
        let l = lip(-landing)?;
        let r = lip(landing)?;
        let low = (l[1] + r[1]) * 0.5;
        let center = scale(add(add(a, b1), add(c, d)), 0.25);
        let ref_h = surface
            .asphalt
            .iter()
            .filter_map(|&t| plane(t, center))
            .max_by(f64::total_cmp)
            .context("no ground under boarding platform")?;
        let high = ref_h + b.height_m;
        let rise = high - low;
        let len = dist(bend, end);
        let mid = (landing + len) * 0.5;
        let start = mid - width * 0.5;
        let finish = mid + width * 0.5;
        let run = len - landing - width;
        ensure!(
            run > 0. && rise > 0. && rise <= rule.ramp_slope_max * run,
            "boarding approach cannot meet grade"
        );
        let mut rows = vec![];
        for (s, z) in [
            (-landing, low),
            (landing, low),
            (start, (high + low) * 0.5),
            (finish, (high + low) * 0.5),
        ] {
            rows.push([at(base(s, -h), z), at(base(s, h), z)]);
        }
        rows.push([at(a, high), at(d, high)]);
        rows.push([at(b1, high), at(c, high)]);
        let mut top = vec![[rows[0][1], l, r, rows[1][1]]];
        let mut walls = vec![
            [rows[0][1], l],
            [r, rows[1][1]],
            [rows[0][0], rows[0][1]],
            [rows[5][1], rows[5][0]],
        ];
        for (i, v) in rows.windows(2).enumerate() {
            top.push([v[0][0], v[1][0], v[1][1], v[0][1]]);
            walls.push([v[1][0], v[0][0]]);
            if i != 0 {
                walls.push([v[0][1], v[1][1]]);
            }
        }
        // Each wall is emitted from its upper edge down to the footing.
        // Mirroring the sidewalk access also mirrors the perimeter. Keep
        // every exposed face, including the two turn returns, pointing out.
        if cross(dir, n) > 0. {
            for edge in &mut walls {
                edge.swap(0, 1);
            }
        }
        let mut bars = Vec::new();
        for k in 0..2 {
            let mut path = Vec::new();
            let side = if k == 0 { 1. } else { -1. };
            let extension = rule.handrail_extension_min_m;
            let first = if k == 0 { 0 } else { 1 };
            for (i, pair) in rows.iter().enumerate().skip(first) {
                let p = pair[k];
                let mut q = add(xy(p), scale(n, side * diam));
                if i == 5 {
                    // Leave the boarding edge open to the vehicle.
                    if k == 0 {
                        continue;
                    }
                    q = add(q, scale(dir, -diam));
                }
                if i == first && k == 0 {
                    q = add(q, scale(dir, diam));
                }
                if i == first && k != 0 {
                    q = add(q, scale(dir, -extension.min(h - diam)));
                }
                path.push(at(q, p[1]));
            }
            bars.push(path);
        }
        let back = xy(*bars[1].last().unwrap());
        bars.push(vec![
            at(back, high),
            at(add(add(b1, scale(n, diam)), scale(dir, -diam)), high),
        ]);
        // The underside is fully embedded below the bordering asphalt.
        let invert = surface
            .asphalt
            .iter()
            .flatten()
            .map(|p| p[1])
            .fold(low, f64::min)
            - diam;
        Ok(Self {
            top,
            walls,
            bars,
            invert,
            diameter: diam,
            rail_height: rule.handrail_height_m(),
            interval: width,
        })
    }

    fn emit(&self, builders: &mut Builders, seed: u32, kerb: f64) {
        let mut draw = |q: Quad, kind: SurfaceKind, uv: [[f32; 2]; 4]| {
            let sem = uv.map(|uv| VertexSemantics {
                surface_kind: kind as u8,
                material_id: material_id_for(kind),
                uv,
                flags: sem_flags::NO_PARK_ZONE,
                wear_seed: seed,
                gutter_dist_m: -1.,
                wheel_path_coord: -2.,
                stop_line_dist_m: -1.,
                ..Default::default()
            });
            for ids in [[0, 1, 2], [0, 2, 3]] {
                emit_clipped_tri_to_tiles(
                    builders,
                    ids.map(|i| q[i]),
                    color_for_surface(kind),
                    kind,
                    ids.map(|i| sem[i]),
                    None,
                );
            }
        };
        // The rim is the same precast curb section as the street, flush
        // at its upper edge. Leave only the sidewalk throat open. Partition
        // each slab instead of drawing a second face over the same pavement.
        for (index, &q) in self.top.iter().enumerate() {
            let last = index + 1 == self.top.len();
            let point = |along: f64, across: f64| -> Pt {
                std::array::from_fn(|k| {
                    (1. - across) * ((1. - along) * q[0][k] + along * q[1][k])
                        + across * ((1. - along) * q[3][k] + along * q[2][k])
                })
            };
            let across = kerb / dist(xy(q[0]), xy(q[3]));
            let along = kerb / dist(xy(q[0]), xy(q[1]));
            let cuts_v = if index == 1 {
                vec![0., across, 1.]
            } else {
                vec![0., across, 1. - across, 1.]
            };
            let cuts_u = if index == 1 {
                vec![0., along, 1.]
            } else if last {
                vec![0., 1. - along, 1.]
            } else {
                vec![0., 1.]
            };
            for (i, u) in cuts_u.windows(2).enumerate() {
                for (j, v) in cuts_v.windows(2).enumerate() {
                    let curb = j == 0 || j == 2 || (index == 1 && i == 0) || (last && i == 1);
                    let panel = [
                        point(u[0], v[0]),
                        point(u[1], v[0]),
                        point(u[1], v[1]),
                        point(u[0], v[1]),
                    ];
                    let kind = if curb {
                        SurfaceKind::CurbTop
                    } else {
                        SurfaceKind::Sidewalk
                    };
                    draw(panel, kind, panel.map(|[x, _, z]| [x as f32, z as f32]));
                }
            }
        }
        for &[a, b] in &self.walls {
            let u = dist(xy(a), xy(b)) as f32;
            draw(
                [a, b, at(xy(b), self.invert), at(xy(a), self.invert)],
                SurfaceKind::CurbFace,
                [
                    [0., a[1] as f32],
                    [u, b[1] as f32],
                    [u, self.invert as f32],
                    [0., self.invert as f32],
                ],
            );
        }
        let mut posts: Vec<Pt> = Vec::new();
        for path in &self.bars {
            let normal = right_normal(normalize(sub(xy(path[1]), xy(path[0]))));
            let normals = vec![normal; path.len()];
            for (level, scale_factor) in [(self.rail_height, 1.), (self.rail_height * 0.5, 0.75)] {
                let points = path
                    .iter()
                    .map(|p| at(xy(*p), p[1] + level))
                    .collect::<Vec<_>>();
                tube::emit::<12>(
                    builders,
                    &points,
                    &normals,
                    0.5 * self.diameter * scale_factor,
                    1,
                    seed,
                    None,
                );
            }
            for pair in path.windows(2) {
                let n = (dist(xy(pair[0]), xy(pair[1])) / self.interval).ceil() as usize;
                for j in 0..=n {
                    let t = j as f64 / n as f64;
                    let base = std::array::from_fn(|i| pair[0][i] * (1. - t) + pair[1][i] * t);
                    if posts
                        .iter()
                        .any(|&pt| dist(xy(pt), xy(base)) < self.diameter)
                    {
                        continue;
                    }
                    tube::emit::<12>(
                        builders,
                        &[base, at(xy(base), base[1] + self.rail_height)],
                        &[normal; 2],
                        self.diameter * 0.6,
                        2,
                        seed,
                        None,
                    );
                    posts.push(base);
                }
            }
        }
    }
}

pub(crate) fn apply(
    world: &mut MeshWorld,
    sections: &[CorridorSection],
    source: &SourceNetwork,
    rb: &Rulebook,
) -> Result<()> {
    let mut builders = Builders::new();
    for sec in sections {
        let Some(rail) = source
            .curb_profiles
            .get(&sec.corridor_id)
            .and_then(|p| p.trackside.as_ref())
        else {
            continue;
        };
        if !sec.strips.iter().any(|s| s.kind == StripKind::Tramway) {
            continue;
        }
        for b in &rail.boarding {
            let support = Support::from_world(world, b);
            let plan = Approach::fit(&support, b, rb)
                .with_context(|| format!("boarding platform {}", b.platform_id))?;
            remove_base(world, &plan.top);
            let edge = if rail.axis_m > 0. {
                sec.kerb_width_right_m
            } else {
                sec.kerb_width_left_m
            };
            ensure!(
                edge > 0. && 2. * edge < plan.interval,
                "invalid boarding edge"
            );
            plan.emit(
                &mut builders,
                stable_id("boarding", &b.platform_id) as u32,
                edge,
            );
        }
    }
    for (key, builder) in builders {
        let mut extra = builder.finish();
        let tile = world
            .tiles
            .entry(key)
            .or_insert_with(|| StreetscapeTileMesh {
                key,
                ..Default::default()
            });
        let off = tile.positions.len() as u32;
        tile.positions.append(&mut extra.positions);
        tile.colors.append(&mut extra.colors);
        tile.normals.append(&mut extra.normals);
        tile.indices
            .extend(extra.indices.into_iter().map(|index| index + off));
        tile.semantics.append(&mut extra.semantics);
        tile.surface_kinds.append(&mut extra.surface_kinds);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn island() -> (Support, BoardingAccess, Rulebook) {
        fn slab(x: f64, z: f64, x1: f64, z1: f64, y: f64) -> Vec<[Pt; 3]> {
            let [a, b, c, d] = [[x, y, z], [x1, y, z], [x1, y, z1], [x, y, z1]];
            vec![[a, b, c], [a, c, d]]
        }
        let site = Support {
            curb: slab(-5., 5., 5., 5.15, 0.15),
            asphalt: slab(-10., 0., 25., 5., 0.),
        };
        let source = BoardingAccess {
            platform_id: "platform".into(),
            way_id: "approach".into(),
            height_m: 0.8636,
            corners: [[16., 2.], [18.4, 2.], [18.4, 4.], [16., 4.]],
            access: [[0., 6.], [0., 3.], [16., 3.]],
        };
        (site, source, Rulebook::bundled("us-ca-sf").unwrap())
    }

    #[test]
    fn boarding_surface_meets_curb_and_platform_without_a_step() {
        let (site, source, book) = island();
        let ramp = Approach::fit(&site, &source, &book).unwrap();
        let mut previous = 0.15;
        for i in 0..=180 {
            let p = if i <= 10 {
                [0., 5. - i as f64 * 0.2]
            } else {
                [(i - 10) as f64 * 0.1, 3.]
            };
            let mut heights = ramp
                .top
                .iter()
                .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
                .filter_map(|t| plane(t, p));
            let z = heights.next().expect("gap on the route to the platform");
            assert!(heights.all(|other| (z - other).abs() < 1e-7));
            let step = z - previous;
            assert!(
                step >= -1e-7
                    && step <= book.stair_standards().unwrap().ramp_slope_max * 0.1 + 1e-7
            );
            if i <= 10 {
                assert!((z - 0.15).abs() < 1e-7);
            }
            if i >= 170 {
                assert!((z - source.height_m).abs() < 1e-7);
            }
            previous = z;
        }
        assert!(ramp.invert < 0.);
    }

    #[test]
    fn boarding_faces_look_outward_on_both_sides_of_the_track() {
        for mirror in [1., -1.] {
            let (mut site, mut source, book) = island();
            for pt in source.access.iter_mut().chain(&mut source.corners) {
                pt[1] *= mirror;
            }
            for pt in site.curb.iter_mut().chain(&mut site.asphalt).flatten() {
                pt[2] *= mirror;
            }
            let ramp = Approach::fit(&site, &source, &book).unwrap();
            let inside = |p| ramp.top.iter().any(|&[a,b,c,d]| {
                plane([a,b,c],p).is_some() || plane([a,c,d],p).is_some()
            });
            for &[a,b] in &ramp.walls {
                let mid = scale(add(xy(a),xy(b)),0.5);
                // Plan projection of (b-a) cross (footing-b) in Y-up space.
                let out = scale(normalize(right_normal(sub(xy(b),xy(a)))), -0.01);
                assert!(!inside(add(mid,out)), "inward wall at {mid:?}");
                assert!(inside(sub(mid,out)), "wall detached at {mid:?}");
            }
        }
    }

    #[test]
    fn unsupported_or_unwalkable_boarding_is_rejected() {
        let (mut site, mut source, book) = island();
        source.height_m = 2.5;
        assert!(Approach::fit(&site, &source, &book).is_err());
        source.height_m = 0.8636;
        let old = source.corners;
        source.corners[3][1] = 3.;
        assert!(Approach::fit(&site, &source, &book).is_err());
        source.corners = old;
        let road = std::mem::take(&mut site.asphalt);
        assert!(Approach::fit(&site, &source, &book).is_err());
        site.asphalt = road;
        site.curb.clear();
        assert!(Approach::fit(&site, &source, &book).is_err());
    }

    #[test]
    fn road_cut_preserves_the_remaining_grade_and_texture_coordinates() {
        let poly = [[0., 0.], [10., 0.], [10., 5.], [0., 5.]].map(|[x, z]| ClipVert {
            pos: [x, x * 0.04 + z * 0.01, z],
            sem: VertexSemantics {
                uv: [x as f32, z as f32],
                ..Default::default()
            },
        });
        let mut hole = [[2., 1.], [6., 1.], [6., 3.], [2., 3.]];
        for _ in 0..2 {
            let mut result = Vec::new();
            outside(&poly, &hole, &mut result);
            let remaining: f64 = result.iter().map(|p| signed_area(p).abs()).sum();
            assert!((remaining - 42.).abs() < 1e-8);
            for v in result.iter().flatten() {
                let [x, y, z] = v.pos;
                assert!((y - x * 0.04 - z * 0.01).abs() < 1e-8);
                assert!((v.sem.uv[0] as f64 - x).abs() < 1e-6);
                assert!((v.sem.uv[1] as f64 - z).abs() < 1e-6);
            }
            hole.reverse();
        }
    }
}
