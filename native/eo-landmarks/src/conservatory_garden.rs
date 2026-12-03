//! The mapped bedding-out display at Conservatory Valley. The exact planting
//! changes with the season. Flower forms and the foraging location are inferred.
mod bed_contact;
use crate::geometry::{MeshArrays, Rgb, V3, cross, normalise, shade, srgb_hex, sub};
use crate::ground_cover::tree_hash;
use crate::plaza::footprint_bounds;
use crate::set::{Structure, plain_material};
use crate::vegetation::{Kind, Plant, TIP_NONE, field};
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
        let step_tone = 0.965 + 0.055 * tree_hash(i as i64, 0, 71);
        let cheek_col = shade(srgb_hex(0x888178), step_tone);
        let cheek_nosing_top = shade(srgb_hex(0xd1cac0), step_tone);
        let cheek_nosing_bot = shade(srgb_hex(0xbbb4a8), step_tone);

        let a = front.map(|p| point(p, y_bot));
        let cove_lo = front.map(|p| point(p, y_cove_bot));
        let cove_hi = front.map(|p| point(p, y_lip_bot));
        let lip_lo = front_lip.map(|p| point(p, y_lip_bot));
        let lip_hi = front_lip.map(|p| point(p, y_top));
        let b = front.map(|p| point(p, y_top));
        let c = back.map(|p| point(p, y_top));

        // Subdivide each step across 7 cast-in-place concrete bays with weathered per-slab
        // aggregate mottling, subtle foot-traffic darkening near the central approach, and
        // crisp expansion-joint control seams breaking up uniform horizontal stripes.
        let bays = 7usize;
        let lerp3 = |u: V3, v: V3, t: f64| -> V3 {
            [
                u[0] + (v[0] - u[0]) * t,
                u[1] + (v[1] - u[1]) * t,
                u[2] + (v[2] - u[2]) * t,
            ]
        };
        let joint_half = (0.009 / across_len).clamp(0.0004, 0.0025);
        for bay in 0..bays {
            let t0 = bay as f64 / bays as f64;
            let t1 = (bay + 1) as f64 / bays as f64;
            let tm = 0.5 * (t0 + t1);
            // Subtle central foot-traffic patina flanking the central handrail.
            let traffic = 1.0 - 0.055 * (1.0 - ((tm - 0.5).abs() / 0.28).min(1.0)).powi(2);
            let slab_tone =
                step_tone * traffic * (0.955 + 0.09 * tree_hash(i as i64 * 11 + bay as i64, bay as i64, 73));
            let tread_front = shade(srgb_hex(0xc9c2b5), slab_tone);
            let tread_back = shade(srgb_hex(0xa69f92), slab_tone);
            let nosing_top = shade(srgb_hex(0xd1cac0), slab_tone);
            let nosing_bot = shade(srgb_hex(0xbbb4a8), slab_tone);
            let soffit_col = shade(srgb_hex(0x49443e), slab_tone);
            let riser_cove = shade(srgb_hex(0x524d46), slab_tone);
            let riser_mid = shade(srgb_hex(0x7e776e), slab_tone);
            let riser_base = shade(srgb_hex(0x6b655d), slab_tone);
            let joint_tread = shade(srgb_hex(0x6e685f), slab_tone);
            let joint_riser = shade(srgb_hex(0x45413b), slab_tone);

            let s0 = if bay > 0 { t0 + joint_half } else { t0 };
            let s1 = if bay + 1 < bays { t1 - joint_half } else { t1 };

            let (a0, a1) = (lerp3(a[0], a[1], s0), lerp3(a[0], a[1], s1));
            let (cl0, cl1) = (lerp3(cove_lo[0], cove_lo[1], s0), lerp3(cove_lo[0], cove_lo[1], s1));
            let (ch0, ch1) = (lerp3(cove_hi[0], cove_hi[1], s0), lerp3(cove_hi[0], cove_hi[1], s1));
            let (ll0, ll1) = (lerp3(lip_lo[0], lip_lo[1], s0), lerp3(lip_lo[0], lip_lo[1], s1));
            let (lh0, lh1) = (lerp3(lip_hi[0], lip_hi[1], s0), lerp3(lip_hi[0], lip_hi[1], s1));
            let (c0, c1) = (lerp3(c[0], c[1], s0), lerp3(c[0], c[1], s1));

            // Recessed vertical riser: lower shaded concrete body + upper under-nosing shadow cove.
            let (q, col) = orient([a0, a1, cl1, cl0], [riser_base, riser_base, riser_mid, riser_mid], out_dir);
            shaded_quad(&mut mesh, q, col, out_dir);
            let (q, col) = orient([cl0, cl1, ch1, ch0], [riser_mid, riser_mid, riser_cove, riser_cove], out_dir);
            shaded_quad(&mut mesh, q, col, out_dir);

            // Overhanging tread nosing: shadowed soffit underside + sunlit bevelled bullnose lip.
            let (q, col) = orient([ch0, ch1, ll1, ll0], [soffit_col; 4], [0.0, -1.0, 0.0]);
            shaded_quad(&mut mesh, q, col, [0.0, -1.0, 0.0]);
            let (q, col) = orient([ll0, ll1, lh1, lh0], [nosing_bot, nosing_bot, nosing_top, nosing_top], out_dir);
            shaded_quad(&mut mesh, q, col, nosing_normal);

            // Sunlit concrete tread tapering slightly darker toward the back riser crease.
            let (q, col) = orient([lh0, lh1, c1, c0], [tread_front, tread_front, tread_back, tread_back], [0.0, 1.0, 0.0]);
            shaded_quad(&mut mesh, q, col, [0.0, 1.0, 0.0]);

            // Subtle dark concrete expansion-joint control crease between adjacent poured slabs.
            if bay + 1 < bays {
                let (ja0, ja1) = (lerp3(a[0], a[1], s1), lerp3(a[0], a[1], t1 + joint_half));
                let (jch0, jch1) = (lerp3(cove_hi[0], cove_hi[1], s1), lerp3(cove_hi[0], cove_hi[1], t1 + joint_half));
                let (jll0, jll1) = (lerp3(lip_lo[0], lip_lo[1], s1), lerp3(lip_lo[0], lip_lo[1], t1 + joint_half));
                let (jlh0, jlh1) = (lerp3(lip_hi[0], lip_hi[1], s1), lerp3(lip_hi[0], lip_hi[1], t1 + joint_half));
                let (jc0, jc1) = (lerp3(c[0], c[1], s1), lerp3(c[0], c[1], t1 + joint_half));
                let (q, col) = orient([ja0, ja1, jch1, jch0], [joint_riser; 4], out_dir);
                shaded_quad(&mut mesh, q, col, out_dir);
                let (q, col) = orient([jch0, jch1, jll1, jll0], [soffit_col; 4], [0.0, -1.0, 0.0]);
                shaded_quad(&mut mesh, q, col, [0.0, -1.0, 0.0]);
                let (q, col) = orient([jll0, jll1, jlh1, jlh0], [joint_tread; 4], out_dir);
                shaded_quad(&mut mesh, q, col, nosing_normal);
                let (q, col) = orient([jlh0, jlh1, jc1, jc0], [joint_tread; 4], [0.0, 1.0, 0.0]);
                shaded_quad(&mut mesh, q, col, [0.0, 1.0, 0.0]);
            }
        }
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
                [cheek_nosing_bot, cheek_nosing_bot, cheek_nosing_top, cheek_nosing_top],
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
    steps.material.surface = Some("lm-park-concrete".into());
    steps.material.surface_options = Some(serde_json::json!({ "floorY": y0 }));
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
    let flange_col = srgb_hex(0x2d3433);
    for (grip, tread_d) in [
        (lower_return, -tread - extra),
        (pin(run * 0.25, height_at(run * 0.25)), run * 0.25),
        (pin(run * 0.55, height_at(run * 0.55)), run * 0.55),
        (pin(run * 0.82, height_at(run * 0.82)), run * 0.82),
        (upper_return, run - tread + extra),
    ] {
        let base = [grip[0], ground(grip[0], grip[2]), grip[2]];
        rail_tube(&mut metal, &mut rails, base, grip, side, radius);
        // Anchored cast-iron circular mounting flange seated cleanly onto the tread/landing.
        let seat_y = if tread_d < 0.0 {
            y(0)
        } else if tread_d >= run {
            y(n)
        } else {
            y(((tread_d / tread).floor() as usize + 1).min(n))
        };
        metal.lathe(
            grip[0],
            grip[2],
            &[
                [radius * 2.35, seat_y],
                [radius * 2.35, seat_y + 0.018],
                [radius * 1.48, seat_y + 0.032],
                [radius * 1.10, seat_y + 0.056],
            ],
            10,
            flange_col,
            None,
            None,
        );
    }
    let mut railing = finish(metal);
    railing.cast = true;
    railing.material = plain_material(0.46, 0.72, "sidewalk");
    railing.material.surface = Some("lm-forged-iron".into());
    railing.material.surface_options = Some(serde_json::json!({ "floorY": y0 }));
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
        let spacing = if detailed { 0.34 } else { 0.55 };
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
                // Break up rigid planting-lattice rows with full-cell jitter + smooth organic drift.
                let (x, z) = if detailed {
                    let bx = (ix as f64 + 0.06 + 0.88 * h(2)) * spacing;
                    let bz = (iz as f64 + 0.06 + 0.88 * h(3)) * spacing;
                    let wx = (field(bx, bz, 1.75, 311) - 0.5) * 0.28;
                    let wz = (field(bx, bz, 1.75, 312) - 0.5) * 0.28;
                    (bx + wx, bz + wz)
                } else {
                    (
                        (ix as f64 + 0.16 + 0.26 * h(2) + 0.47 * (iz.rem_euclid(2) as f64))
                            * spacing,
                        (iz as f64 + 0.22 + 0.30 * h(3)) * spacing,
                    )
                };
                if !point_in_ring(&ring, x, z) {
                    continue;
                }
                let rim = ring_distance(&ring, x, z);
                let edge_wave = field(x, z, 1.35, 331);
                let min_rim = if turf_ground.is_some() {
                    0.042 + 0.065 * edge_wave
                } else if detailed {
                    0.14 + 0.075 * edge_wave
                } else {
                    0.18
                };
                if rim < min_rim {
                    continue;
                }
                let dist_center = (x - center[0]).hypot(z - center[1]);
                let vigor = field(x, z, 2.05, 321);
                let clump = field(x, z, 0.88, 322);
                // Subtle organic breathing pockets of redwood mulch & shed petals between dense bloom drifts.
                if detailed
                    && clump < 0.16
                    && h(12) < 0.30
                    && !(bed.way == NECTAR_BED && dist_center < 1.25)
                {
                    continue;
                }
                let border_band = if detailed {
                    0.50 + 0.30 * field(x, z, 1.65, 337)
                } else {
                    0.62
                };
                let mut violet = (bed.way % 3 == 1) ^ (rim < border_band);
                if detailed && (rim - border_band).abs() < 0.20 && h(14) < 0.26 {
                    violet = !violet;
                }
                let y = ground(x, z)
                    + if turf_ground.is_some() {
                        bed_contact::soil_lift(rim)
                    } else {
                        0.11
                    };
                let size = if detailed {
                    let s = 0.54 + 0.42 * (0.56 * h(4) + 0.44 * vigor);
                    // Keep center scarlet sage of NECTAR_BED inside hummingbird hover height range.
                    if bed.way == NECTAR_BED && dist_center < 1.35 {
                        s.clamp(0.64, 0.90) as f32
                    } else {
                        s as f32
                    }
                } else {
                    (0.65 + 0.21 * h(4)) as f32
                };
                let accent_patch = field(x, z, 1.25, 343);
                let flower = if detailed {
                    let form = if bed.way == NECTAR_BED {
                        if dist_center < 1.35 {
                            2
                        } else if rim < 0.62 + 0.16 * edge_wave && accent_patch > 0.60 && h(15) < 0.44
                        {
                            // Royal-violet pansy edging clusters hugging the crimson salvia border.
                            1
                        } else if accent_patch < 0.24 && rim > 0.42 && h(16) < 0.28 {
                            // Occasional sunlit golden-amber marigold accents tucked in natural pockets.
                            0
                        } else {
                            2
                        }
                    } else if violet {
                        if accent_patch > 0.78 && h(15) < 0.14 { 0 } else { 1 }
                    } else if bed.way % 5 == 0 {
                        if rim < 0.55 && accent_patch > 0.64 && h(15) < 0.24 { 1 } else { 2 }
                    } else if accent_patch > 0.74 && h(15) < 0.14 {
                        2
                    } else {
                        0
                    };
                    Kind::Bedding(form)
                } else {
                    Kind::Flower(u8::from(violet))
                };
                let yaw = std::f64::consts::TAU * h(1);
                let spread = if turf_ground.is_some() {
                    (1.02 + 0.34 * h(7)) as f32
                } else if detailed {
                    (0.94 + 0.28 * h(7)) as f32
                } else {
                    1.0
                };
                let scale = [size * spread, size, size * spread];
                if birds
                    && bed.way == NECTAR_BED
                    && matches!(flower, Kind::Bedding(2) | Kind::Flower(_))
                {
                    if nectar.is_none_or(|(best, _)| dist_center < best) {
                        // The body hovers east of a flower with its bill facing west.
                        // The first red spike is offset from its clump's root.
                        let size_xz = f64::from(scale[0]);
                        let size_y = f64::from(scale[1]);
                        let (reach, height) = if detailed {
                            (
                                size_xz * 0.235 * (0.35_f64 / 8.0).sqrt(),
                                size_y * (0.35 + 0.10 * (2.86_f64 * 2.7).sin().abs()),
                            )
                        } else {
                            (0.0, size_y * 0.38)
                        };
                        let heading = 2.86 - yaw;
                        nectar = Some((
                            dist_center,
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
                    yaw,
                    scale,
                    rank: h(5) as f32,
                    tint: [1.0; 3],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                });
                // Emit tight organic companion sub-clumps in high-vigor drifts so blooms cluster naturally.
                if detailed && vigor > 0.52 && clump > 0.48 && h(13) < 0.38 {
                    let sub_ang = h(17) * std::f64::consts::TAU;
                    let sub_r = 0.13 + 0.09 * h(18);
                    let sx = x + sub_ang.cos() * sub_r;
                    let sz = z + sub_ang.sin() * sub_r;
                    if point_in_ring(&ring, sx, sz) {
                        let srim = ring_distance(&ring, sx, sz);
                        if srim >= min_rim {
                            let sy = ground(sx, sz)
                                + if turf_ground.is_some() {
                                    bed_contact::soil_lift(srim)
                                } else {
                                    0.11
                                };
                            let sub_h = (size * (0.64 + 0.24 * h(19) as f32)).clamp(0.42, 0.86);
                            let sub_sp = (0.94 + 0.30 * h(20)) as f32;
                            plants.push(Plant {
                                kind: flower,
                                pos: [sx, sy, sz],
                                yaw: std::f64::consts::TAU * h(21),
                                scale: [sub_h * sub_sp, sub_h, sub_h * sub_sp],
                                rank: h(22) as f32,
                                tint: [1.0; 3],
                                grad: [0.0; 2],
                                tip: TIP_NONE,
                            });
                        }
                    }
                }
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
        assert_eq!(steps.material.surface.as_deref(), Some("lm-park-concrete"));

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
        assert_eq!(rail.material.surface.as_deref(), Some("lm-forged-iron"));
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
