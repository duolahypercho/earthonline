//! The mapped bedding-out display at Conservatory Valley. The exact planting
//! changes with the season. Flower forms and the foraging location are inferred.
mod bed_contact;
use crate::geometry::{MeshArrays, Rgb, V3, cross, normalise, shade, srgb_hex, sub};
use crate::ground_cover::tree_hash;
use crate::plaza::footprint_bounds;
use crate::set::{Structure, plain_material};
use crate::vegetation::{Kind, Plant, TIP_NONE};
use crate::waterfront::{point_in_ring, ring_distance};
use anyhow::{Result, ensure};
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{io::Read, path::Path};

#[derive(Deserialize)]
struct Bed {
    way: u64,
    ring: Vec<[f64; 2]>,
}

type Section = [[f64; 2]; 2];

#[derive(Deserialize)]
struct Stairs {
    count: usize,
    low: Section,
    high: Section,
    lower: Vec<Section>,
    upper: Vec<Section>,
}

#[derive(Deserialize)]
struct Survey {
    beds: Vec<Bed>,
    stairs: Stairs,
}

pub struct Garden {
    pub surfaces: Vec<Structure>,
    pub treads_and_landings: Vec<[V3; 3]>,
    pub walkable: Vec<[V3; 3]>,
    pub flowers: Vec<Plant>,
    pub rails: Vec<[V3; 3]>,
}

fn finish(mesh: MeshArrays) -> Structure {
    Structure {
        name: mesh.name.clone(),
        mesh: mesh.freeze(),
        cast: false,
        footway: false,
        kit: None,
        material: plain_material(0.88, 0.0, "sidewalk"),
    }
}

fn blend(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

struct Flight {
    surfaces: Vec<Structure>,
    floor: Vec<[V3; 3]>,
    walkable: Vec<[V3; 3]>,
    rails: Vec<[V3; 3]>,
}

/// Join the flight and the returns with circular metal tubes. The collision
/// triangles use the same faces as the drawn handrail and posts.
fn rail_tube(
    mesh: &mut MeshArrays,
    barriers: &mut Vec<[V3; 3]>,
    a: V3,
    b: V3,
    side: V3,
    radius: f64,
) {
    let dir: V3 = std::array::from_fn(|i| b[i] - a[i]);
    let len = dir.iter().map(|x| x * x).sum::<f64>().sqrt();
    let dir = dir.map(|x| x / len);
    let v = [
        dir[1] * side[2] - dir[2] * side[1],
        dir[2] * side[0] - dir[0] * side[2],
        dir[0] * side[1] - dir[1] * side[0],
    ];
    let at = |base: V3, i: usize| {
        let (sn, cs) = (std::f64::consts::TAU * i as f64 / 10.0).sin_cos();
        std::array::from_fn(|k| base[k] + radius * (cs * side[k] + sn * v[k]))
    };
    let color = srgb_hex(0x38403e);
    for i in 0..10 {
        let (p, q, r, t) = (at(a, i), at(a, i + 1), at(b, i + 1), at(b, i));
        mesh.quad(p, q, r, t, color);
        barriers.extend([[p, q, r], [p, r, t]]);
    }
}

fn shaded_quad(mesh: &mut MeshArrays, q: [V3; 4], c: [Rgb; 4], n: V3) {
    let idx: [u32; 4] = std::array::from_fn(|k| mesh.vertex(q[k], n, c[k]));
    mesh.tri_idx(idx[0], idx[1], idx[2]);
    mesh.tri_idx(idx[0], idx[2], idx[3]);
}

fn flights(
    stairs: &Stairs,
    ground: &dyn Fn(f64, f64) -> f64,
    standards: &eo_data::standards::CaStandards,
) -> Result<Flight> {
    ensure!(
        (1..=128).contains(&stairs.count) && stairs.lower.len() >= 2 && stairs.upper.len() >= 2,
        "invalid Conservatory stair survey"
    );
    let scale_section = |line: Section| line.map(eo_data::groundscale::plan);
    let low = scale_section(stairs.low);
    let high = scale_section(stairs.high);
    let at = |t: f64| [blend(low[0], high[0], t), blend(low[1], high[1], t)];
    let level = |line: Section| {
        (0..=16)
            .map(|i| {
                let [x, z] = blend(line[0], line[1], i as f64 / 16.0);
                ground(x, z)
            })
            .fold(f64::NEG_INFINITY, f64::max)
            + crate::park::PAVEMENT_LIFT_M
    };
    let y0 = level(low);
    let rise = level(high) - y0;
    ensure!(rise > 0.0, "surveyed stair runs uphill");
    // Keep one uniform riser. Fit the flight over the raster's convex grade.
    let n = stairs.count;
    let lift = (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            level(at(t)) - (y0 + rise * t)
        })
        .fold(0.0, f64::max);
    let y = |i: usize| y0 + lift + rise * i as f64 / n as f64;
    let point = |[x, z]: [f64; 2], y: f64| [x, y, z];
    let mid = |line: Section| blend(line[0], line[1], 0.5);
    let mid_low = mid(low);
    let mid_high = mid(high);
    let run = (mid_high[0] - mid_low[0]).hypot(mid_high[1] - mid_low[1]);
    let axis = [(mid_high[0] - mid_low[0]) / run, (mid_high[1] - mid_low[1]) / run];
    let tread = run / n as f64;
    let step_rise = rise / n as f64;
    let out_dir = [-axis[0], 0.0, -axis[1]];
    let nosing_normal = normalise([out_dir[0] * 0.78, 0.62, out_dir[2] * 0.78]);
    let across_vec = [low[1][0] - low[0][0], low[1][1] - low[0][1]];
    let across_len = across_vec[0].hypot(across_vec[1]).max(1e-9);
    let across_dir = [across_vec[0] / across_len, 0.0, across_vec[1] / across_len];
    let orient = |mut q: [V3; 4], mut c: [Rgb; 4], want: V3| -> ([V3; 4], [Rgb; 4]) {
        let g = cross(sub(q[1], q[0]), sub(q[3], q[0]));
        if g[0] * want[0] + g[1] * want[1] + g[2] * want[2] < 0.0 {
            q.reverse();
            c.reverse();
        }
        (q, c)
    };
    let nosing_h = (step_rise * 0.28).clamp(0.020, step_rise * 0.36);
    let overhang = (tread * 0.055).clamp(0.016, 0.028);
    let shadow_h = (step_rise - nosing_h) * 0.34;
    let mut mesh = MeshArrays::new("conservatory:valley-steps");
    let mut floor = Vec::new();
    let mut walkable = Vec::new();
    let walk = |mesh: &mut MeshArrays, floor: &mut Vec<[V3; 3]>, mut q: [V3; 4], tint| {
        if (q[1][0] - q[0][0]) * (q[2][2] - q[0][2]) > (q[1][2] - q[0][2]) * (q[2][0] - q[0][0]) {
            q.reverse();
        }
        mesh.quad(q[0], q[1], q[2], q[3], tint);
        floor.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
    };
    for i in 0..n {
        let front = at(i as f64 / n as f64);
        let back = at((i + 1) as f64 / n as f64);
        let front_lip = front.map(|p| [p[0] - axis[0] * overhang, p[1] - axis[1] * overhang]);
        let y_bot = y(i);
        let y_top = y(i + 1);
        let y_lip_bot = y_top - nosing_h;
        let y_cove_bot = y_lip_bot - shadow_h;
        let step_tone = 0.985 + 0.03 * tree_hash(i as i64, 0, 71);
        let tread_front = shade(srgb_hex(0xcbc4b8), step_tone);
        let tread_back = shade(srgb_hex(0xaba498), step_tone);
        let nosing_top = shade(srgb_hex(0xd1cac0), step_tone);
        let nosing_bot = shade(srgb_hex(0xbdb6ab), step_tone);
        let soffit_col = shade(srgb_hex(0x4b4640), step_tone);
        let riser_cove = shade(srgb_hex(0x544f48), step_tone);
        let riser_mid = shade(srgb_hex(0x807970), step_tone);
        let riser_base = shade(srgb_hex(0x6e6860), step_tone);
        let cheek_col = shade(srgb_hex(0x8a837a), step_tone);

        let a = front.map(|p| point(p, y_bot));
        let cove_lo = front.map(|p| point(p, y_cove_bot));
        let cove_hi = front.map(|p| point(p, y_lip_bot));
        let lip_lo = front_lip.map(|p| point(p, y_lip_bot));
        let lip_hi = front_lip.map(|p| point(p, y_top));
        let b = front.map(|p| point(p, y_top));
        let c = back.map(|p| point(p, y_top));

        // Recessed vertical riser: lower shaded concrete body + upper under-nosing shadow cove.
        let (q, col) = orient(
            [a[0], a[1], cove_lo[1], cove_lo[0]],
            [riser_base, riser_base, riser_mid, riser_mid],
            out_dir,
        );
        shaded_quad(&mut mesh, q, col, out_dir);
        let (q, col) = orient(
            [cove_lo[0], cove_lo[1], cove_hi[1], cove_hi[0]],
            [riser_mid, riser_mid, riser_cove, riser_cove],
            out_dir,
        );
        shaded_quad(&mut mesh, q, col, out_dir);

        // Overhanging tread nosing: shadowed soffit underside + sunlit bevelled bullnose lip.
        let (q, col) = orient(
            [cove_hi[0], cove_hi[1], lip_lo[1], lip_lo[0]],
            [soffit_col; 4],
            [0.0, -1.0, 0.0],
        );
        shaded_quad(&mut mesh, q, col, [0.0, -1.0, 0.0]);
        let (q, col) = orient(
            [lip_lo[0], lip_lo[1], lip_hi[1], lip_hi[0]],
            [nosing_bot, nosing_bot, nosing_top, nosing_top],
            out_dir,
        );
        shaded_quad(&mut mesh, q, col, nosing_normal);

        // Sunlit concrete tread tapering slightly darker toward the back riser crease.
        let (q, col) = orient(
            [lip_hi[0], lip_hi[1], c[1], c[0]],
            [tread_front, tread_front, tread_back, tread_back],
            [0.0, 1.0, 0.0],
        );
        shaded_quad(&mut mesh, q, col, [0.0, 1.0, 0.0]);
        let mut floor_q = [b[0], b[1], c[1], c[0]];
        if (floor_q[1][0] - floor_q[0][0]) * (floor_q[2][2] - floor_q[0][2])
            > (floor_q[1][2] - floor_q[0][2]) * (floor_q[2][0] - floor_q[0][0])
        {
            floor_q.reverse();
        }
        floor.extend([
            [floor_q[0], floor_q[1], floor_q[2]],
            [floor_q[0], floor_q[2], floor_q[3]],
        ]);

        // Side cheeks and nosing end-caps oriented outward along both flanks.
        for side in 0..2 {
            let side_n = if side == 0 {
                [-across_dir[0], 0.0, -across_dir[2]]
            } else {
                across_dir
            };
            let foot = point(back[side], ground(back[side][0], back[side][1]));
            let base = point(front[side], ground(front[side][0], front[side][1]));
            let (q, col) = orient(
                [base, foot, c[side], b[side]],
                [cheek_col; 4],
                side_n,
            );
            shaded_quad(&mut mesh, q, col, side_n);
            let (q, col) = orient(
                [lip_lo[side], cove_hi[side], b[side], lip_hi[side]],
                [nosing_bot, nosing_bot, nosing_top, nosing_top],
                side_n,
            );
            shaded_quad(&mut mesh, q, col, side_n);
        }
    }
    // A capsule follows a continuous incline through the flight. Its lower
    // tangent stays between the nose and base of one visible riser. Share the
    // same twelve edge spans as the landings to eliminate internal contacts.
    for col in 0..12 {
        let flight_point =
            |line: Section, y: f64, i: usize| point(blend(line[0], line[1], i as f64 / 12.0), y);
        let a = flight_point(low, y(0), col);
        let b = flight_point(low, y(0), col + 1);
        let c = flight_point(high, y(n), col + 1);
        let d = flight_point(high, y(n), col);
        walkable.extend([[a, b, c], [a, c, d]]);
    }
    let landing_start = floor.len();
    // Tessellate the landings across their width so the apron follows the
    // rendered terrain, then joins the edge of the level first/last tread.
    let mut apron = MeshArrays::new("conservatory:paved-landings");
    for (lines, edge_y) in [(&stairs.lower, y(0)), (&stairs.upper, y(n))] {
        let vertex = |row: usize, col: usize| {
            let line = scale_section(lines[row]);
            let p = blend(line[0], line[1], col as f64 / 12.0);
            let h = if row == 0 {
                edge_y
            } else {
                ground(p[0], p[1]) + crate::park::PAVEMENT_LIFT_M
            };
            point(p, h)
        };
        for i in 0..lines.len() - 1 {
            for j in 0..12 {
                walk(
                    &mut apron,
                    &mut floor,
                    [
                        vertex(i, j),
                        vertex(i, j + 1),
                        vertex(i + 1, j + 1),
                        vertex(i + 1, j),
                    ],
                    srgb_hex(0x7b776e),
                );
            }
        }
    }
    walkable.extend_from_slice(&floor[landing_start..]);
    let mut steps = finish(mesh);
    steps.cast = true;
    steps.material.surface = Some("concrete".into());
    let mut paving = finish(apron);
    paving.material.surface = Some("park-path".into());
    let rail_id = "public-stair-circular-handrail";
    let [lo, hi] = standards.metric_range(rail_id, "height")?;
    let [d0, d1] = standards.metric_range(rail_id, "diameter")?;
    let radius = (d0 + d1) * 0.25;
    let top_height = (lo + hi) * 0.5 - radius;
    let extra = standards.metric_key(rail_id, "horizontalExtensionMin")?;
    let side = [-axis[1], 0.0, axis[0]];
    let pin = |distance: f64, height: f64| {
        [
            mid_low[0] + axis[0] * distance,
            height,
            mid_low[1] + axis[1] * distance,
        ]
    };
    // A tread's leading edge is one riser above the preceding tread.
    let height_at = |d: f64| y(1) + rise * d / run + top_height;
    let lower_return = pin(-tread - extra, height_at(-tread));
    let lower_slope = pin(-tread, height_at(-tread));
    let upper_slope = pin(run - tread, height_at(run - tread));
    let upper_return = pin(run - tread + extra, height_at(run - tread));
    let mut metal = MeshArrays::new("conservatory:central-handrail");
    let mut rails = Vec::new();
    for pair in [lower_return, lower_slope, upper_slope, upper_return].windows(2) {
        rail_tube(&mut metal, &mut rails, pair[0], pair[1], side, radius);
    }
    for grip in [
        lower_return,
        pin(run * 0.25, height_at(run * 0.25)),
        pin(run * 0.55, height_at(run * 0.55)),
        pin(run * 0.82, height_at(run * 0.82)),
        upper_return,
    ] {
        let base = [grip[0], ground(grip[0], grip[2]), grip[2]];
        rail_tube(&mut metal, &mut rails, base, grip, side, radius);
    }
    let mut railing = finish(metal);
    railing.cast = true;
    railing.material = plain_material(0.54, 0.42, "sidewalk");
    Ok(Flight {
        surfaces: vec![steps, paving, railing],
        floor,
        walkable,
        rails,
    })
}

pub struct Bedding<'a> {
    pub detail: bool,
    pub birds: bool,
    /// The rendered terrain lattice at the bed. Stairs keep their own surveyed grade.
    pub turf_ground: Option<&'a dyn Fn(f64, f64) -> f64>,
}

pub fn build(
    root: &Path,
    ground: &dyn Fn(f64, f64) -> f64,
    options: Bedding<'_>,
) -> Result<Garden> {
    let Bedding {
        detail: detailed,
        birds,
        turf_ground,
    } = options;
    let mut bytes = Vec::new();
    GzDecoder::new(std::fs::File::open(
        root.join("public/data/sf/conservatory-garden.bin.gz"),
    )?)
    .take(1 << 20)
    .read_to_end(&mut bytes)?;
    ensure!(
        bytes.starts_with(b"EOG1"),
        "invalid Conservatory garden data"
    );
    let Survey { beds, stairs } = serde_json::from_slice(&bytes[4..])?;
    let standards = eo_data::standards::CaStandards::load(&eo_data::DataPaths {
        repo_root: root.to_path_buf(),
    })?;
    let mut flight = flights(&stairs, ground, &standards)?;
    let ground = turf_ground.unwrap_or(ground);
    let mut earth = MeshArrays::new("conservatory:flowerbeds");
    let mut plants = Vec::new();
    const NECTAR_BED: u64 = 1_168_986_301;
    for bed in beds {
        ensure!(bed.ring.len() >= 3, "invalid flowerbed {}", bed.way);
        let ring: Vec<_> = bed
            .ring
            .into_iter()
            .map(eo_data::groundscale::plan)
            .collect();
        let ring = if turf_ground.is_some() {
            bed_contact::soften_round_border(ring)
        } else {
            ring
        };
        let bounds = footprint_bounds(&ring);
        if turf_ground.is_some() {
            bed_contact::soil_and_turf(&ring, ground, bed.way, &mut earth, &mut plants);
        } else {
            // Subdivide the polygon triangles uniformly. Shared edges remain joined on the slope.
            let mut indices = Vec::<u32>::new();
            earcut::Earcut::<f64>::new().earcut(ring.iter().copied(), &[], &mut indices);
            let span = (bounds.max_x - bounds.min_x).max(bounds.max_z - bounds.min_z);
            let steps = (span / 1.3).ceil() as usize;
            for t in indices.chunks_exact(3) {
                let a = ring[t[0] as usize];
                let mut b = ring[t[1] as usize];
                let mut c = ring[t[2] as usize];
                if (b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]) {
                    std::mem::swap(&mut b, &mut c);
                }
                let at = |i: usize, j: usize| {
                    let (u, v) = (i as f64 / steps as f64, j as f64 / steps as f64);
                    let x = a[0] + (b[0] - a[0]) * u + (c[0] - a[0]) * v;
                    let z = a[1] + (b[1] - a[1]) * u + (c[1] - a[1]) * v;
                    let rim = ring_distance(&ring, x, z);
                    [x, ground(x, z) + 0.024 + 0.085 * (rim / 0.30).min(1.0), z]
                };
                let soil = srgb_hex(0x554d39);
                for i in 0..steps {
                    for j in 0..steps - i {
                        let (p, q, r) = (at(i, j), at(i + 1, j), at(i, j + 1));
                        earth.tri(p, q, r, soil);
                        if i + j + 1 < steps {
                            earth.tri(q, at(i + 1, j + 1), r, soil);
                        }
                    }
                }
            }
        }
        let spacing = if detailed { 0.39 } else { 0.55 };
        let center = [
            (bounds.min_x + bounds.max_x) * 0.5,
            (bounds.min_z + bounds.max_z) * 0.5,
        ];
        let mut nectar: Option<(f64, [f64; 3])> = None;
        for iz in (bounds.min_z / spacing).floor() as i64..=(bounds.max_z / spacing).ceil() as i64 {
            for ix in
                (bounds.min_x / spacing).floor() as i64..=(bounds.max_x / spacing).ceil() as i64
            {
                let h = |k| tree_hash(ix, iz, k);
                let x =
                    (ix as f64 + 0.16 + 0.26 * h(2) + 0.47 * (iz.rem_euclid(2) as f64)) * spacing;
                let z = (iz as f64 + 0.22 + 0.30 * h(3)) * spacing;
                if !point_in_ring(&ring, x, z) {
                    continue;
                }
                let rim = ring_distance(&ring, x, z);
                if rim < if turf_ground.is_some() { 0.055 } else { 0.18 } {
                    continue;
                }
                let violet = (bed.way % 3 == 1) ^ (rim < 0.62);
                let y = ground(x, z)
                    + if turf_ground.is_some() {
                        bed_contact::soil_lift(rim)
                    } else {
                        0.11
                    };
                let size = (0.65 + 0.21 * h(4)) as f32;
                let flower = if detailed {
                    let form = if bed.way == NECTAR_BED {
                        2
                    } else if violet {
                        1
                    } else if bed.way % 5 == 0 {
                        2
                    } else {
                        0
                    };
                    Kind::Bedding(form)
                } else {
                    Kind::Flower(u8::from(violet))
                };
                if birds && bed.way == NECTAR_BED {
                    let distance = (x - center[0]).hypot(z - center[1]);
                    if nectar.is_none_or(|(best, _)| distance < best) {
                        // The body hovers east of a flower with its bill facing west.
                        // The first red spike is offset from its clump's root.
                        let yaw = std::f64::consts::TAU * h(1);
                        let size = f64::from(size);
                        let (reach, height) = if detailed {
                            (
                                size * 0.235 * (0.35_f64 / 8.0).sqrt(),
                                size * (0.35 + 0.10 * (2.86_f64 * 2.7).sin().abs()),
                            )
                        } else {
                            (0.0, size * 0.38)
                        };
                        let heading = 2.86 - yaw;
                        nectar = Some((
                            distance,
                            [
                                x + reach * heading.cos() + 0.072,
                                y + height - 0.019,
                                z + reach * heading.sin(),
                            ],
                        ));
                    }
                }
                plants.push(Plant {
                    kind: flower,
                    pos: [x, y, z],
                    yaw: std::f64::consts::TAU * h(1),
                    scale: if turf_ground.is_some() {
                        let spread = (1.14 + 0.20 * h(7)) as f32;
                        [size * spread, size, size * spread]
                    } else {
                        [size; 3]
                    },
                    rank: h(5) as f32,
                    tint: [1.0; 3],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                });
                if detailed || turf_ground.is_some() {
                    continue;
                }
                // Low, overlapping leaves give the clumps a body beneath the fine flower heads.
                let color = shade(srgb_hex(0x526539), 0.72 + 0.40 * h(8));
                for k in 0..5 {
                    let angle = std::f64::consts::TAU * (k as f64 / 5.0 + h(1));
                    let (sn, cs) = angle.sin_cos();
                    let l = 0.21 + 0.06 * h(k + 18);
                    let base = [x, y, z];
                    let tip = [x + l * cs, y + 0.07, z + l * sn];
                    let ridge = [x + 0.52 * l * cs, y + 0.15, z + 0.52 * l * sn];
                    let wing = |sign: f64| {
                        [
                            ridge[0] - sign * 0.06 * sn,
                            y + 0.10,
                            ridge[2] + sign * 0.06 * cs,
                        ]
                    };
                    earth.tri(base, wing(1.0), ridge, color);
                    earth.tri(ridge, wing(1.0), tip, color);
                    earth.tri(base, ridge, wing(-1.0), shade(color, 0.82));
                    earth.tri(ridge, tip, wing(-1.0), shade(color, 0.82));
                }
            }
        }
        if let Some((_, pos)) = nectar {
            plants.push(Plant {
                kind: Kind::Hummingbird,
                pos,
                yaw: -std::f64::consts::FRAC_PI_2,
                scale: [1.0; 3],
                rank: 0.0,
                tint: [1.0; 3],
                grad: [0.0; 2],
                tip: TIP_NONE,
            });
        }
    }
    let mut soil = finish(earth);
    if turf_ground.is_some() {
        soil.material.surface = Some("garden-soil".into());
    }
    flight.surfaces.push(soil);
    Ok(Garden {
        surfaces: flight.surfaces,
        treads_and_landings: flight.floor,
        walkable: flight.walkable,
        rails: flight.rails,
        flowers: plants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mapped_annuals_and_single_forager_switch_independently() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let ground = |_: f64, z: f64| 18.0 - 0.24 * z;
        for (detail, birds) in [(false, false), (true, false), (false, true), (true, true)] {
            let garden = build(
                &root,
                &ground,
                Bedding {
                    detail,
                    birds,
                    turf_ground: None,
                },
            )
            .unwrap();
            let mut forms = [0; 3];
            for plant in &garden.flowers {
                if let Kind::Bedding(form) = plant.kind {
                    forms[usize::from(form)] += 1;
                }
            }
            assert!(forms.iter().all(|&count| (count > 0) == detail));
            let birds_in_bed: Vec<_> = garden
                .flowers
                .iter()
                .filter(|plant| plant.kind == Kind::Hummingbird)
                .collect();
            assert_eq!(birds_in_bed.len(), usize::from(birds));
            if let Some(bird) = birds_in_bed.first() {
                assert_eq!(bird.scale, [1.0; 3]);
                assert!((0.18..0.65).contains(&(bird.pos[1] - ground(bird.pos[0], bird.pos[2]))));
                assert!(garden.flowers.iter().any(|plant| matches!(
                    plant.kind,
                    Kind::Bedding(2) | Kind::Flower(_)
                )
                    && (plant.pos[0] - bird.pos[0]).hypot(plant.pos[2] - bird.pos[2]) < 0.2));
            }
        }
    }

    #[test]
    fn conservatory_stair_keeps_its_surveyed_width_and_uniform_rise() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let garden = build(
            &root,
            &|_, z| -0.24 * z,
            Bedding {
                detail: false,
                birds: false,
                turf_ground: None,
            },
        )
        .unwrap();
        let flight = &garden.treads_and_landings[..36];
        let rises: Vec<_> = flight.chunks_exact(2).map(|q| q[0][0][1]).collect();
        assert!(rises.windows(2).all(|pair| pair[1] > pair[0]));
        assert!(
            rises
                .windows(3)
                .all(|r| (r[2] - 2.0 * r[1] + r[0]).abs() < 1e-8)
        );
        let tri = flight[0];
        let span =
            (tri[0][0] - tri[1][0]).hypot(tri[0][2] - tri[1][2]) / eo_data::groundscale::scale();
        assert!((14.0..17.0).contains(&span));
        assert!(garden.treads_and_landings.len() > 36 && !garden.flowers.is_empty());
        assert!(!garden.rails.is_empty());
    }

    #[test]
    fn conservatory_stair_has_tread_riser_nosing_contrast_and_centered_handrail() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let garden = build(
            &root,
            &|_, z| -0.24 * z,
            Bedding {
                detail: false,
                birds: false,
                turf_ground: None,
            },
        )
        .unwrap();
        let steps = garden
            .surfaces
            .iter()
            .find(|s| s.name == "conservatory:valley-steps")
            .expect("valley steps mesh");
        assert!(steps.cast);
        assert_eq!(steps.material.surface.as_deref(), Some("concrete"));

        let luma = |c: &[f32]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let (mut tread_sum, mut tread_n) = (0.0_f64, 0usize);
        let (mut nosing_sum, mut nosing_n) = (0.0_f64, 0usize);
        let (mut riser_min, mut riser_sum, mut riser_n) = (f64::INFINITY, 0.0_f64, 0usize);
        let mut soffit_n = 0usize;
        for (n, c) in steps
            .mesh
            .normals
            .chunks_exact(3)
            .zip(steps.mesh.colors.chunks_exact(3))
        {
            let y = f64::from(luma(c));
            if n[1] > 0.95 {
                tread_sum += y;
                tread_n += 1;
            } else if n[1] > 0.4 {
                nosing_sum += y;
                nosing_n += 1;
            } else if n[1] < -0.95 {
                soffit_n += 1;
            } else if n[2] > 0.8 {
                riser_min = riser_min.min(y);
                riser_sum += y;
                riser_n += 1;
            }
        }
        assert!(tread_n >= 18 * 4 && nosing_n >= 18 * 4 && riser_n >= 18 * 8 && soffit_n >= 18 * 4);
        let tread_mean = tread_sum / tread_n as f64;
        let nosing_mean = nosing_sum / nosing_n as f64;
        let riser_mean = riser_sum / riser_n as f64;
        assert!(
            tread_mean > riser_mean * 2.0,
            "tread luma {tread_mean:.3} should clearly exceed riser luma {riser_mean:.3}"
        );
        assert!(
            nosing_mean > riser_min * 3.5,
            "nosing luma {nosing_mean:.3} should clearly contrast with under-nosing shadow cove {riser_min:.3}"
        );

        // Verify the central handrail lies on the exact lateral midpoint of the surveyed flight.
        let low_tri = garden.treads_and_landings[0];
        let high_tri = garden.treads_and_landings[34];
        let flight_mid_low = [
            0.5 * (low_tri[0][0] + low_tri[1][0]),
            0.5 * (low_tri[0][2] + low_tri[1][2]),
        ];
        let flight_mid_high = [
            0.5 * (high_tri[0][0] + high_tri[1][0]),
            0.5 * (high_tri[0][2] + high_tri[1][2]),
        ];
        let ax = [
            flight_mid_high[0] - flight_mid_low[0],
            flight_mid_high[1] - flight_mid_low[1],
        ];
        let alen = ax[0].hypot(ax[1]);
        let lateral = [-ax[1] / alen, ax[0] / alen];
        let rail = garden
            .surfaces
            .iter()
            .find(|s| s.name == "conservatory:central-handrail")
            .expect("central handrail mesh");
        let (mut lat_min, mut lat_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in rail.mesh.positions.chunks_exact(3) {
            let d = (f64::from(p[0]) - flight_mid_low[0]) * lateral[0]
                + (f64::from(p[2]) - flight_mid_low[1]) * lateral[1];
            lat_min = lat_min.min(d);
            lat_max = lat_max.max(d);
        }
        assert!(
            (lat_min + lat_max).abs() < 0.02,
            "handrail should stay laterally centered on the flight: [{lat_min:.4}, {lat_max:.4}]"
        );
    }
}
