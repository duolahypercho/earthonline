//! Island platforms beneath Mission Street. The paired tracks, platform
//! lengths, rail level, boarding edge and tactile width use the route and
//! dimensions shared with the other BART stops. Fixture sizes, tile patterns
//! and circulation cores are inferred from the platform photographs.
//!
//! https://commons.wikimedia.org/wiki/File:Platform_at_16th_Street_Mission_station,_September_2017.JPG
//! https://commons.wikimedia.org/wiki/File:Antioch_train_at_16th_Street_Mission_station,_October_2020.jpg
//! https://commons.wikimedia.org/wiki/File:BART_16th_Street_Mission_platform_January_2026_2.jpg
//! https://commons.wikimedia.org/wiki/File:New_trains_at_24th_Street_Mission_station,_February_2019.jpg
//! https://commons.wikimedia.org/wiki/File:24th_Street_Mission_Station_2975_13.JPG

use super::{
    BED, CookedBody, Finish, Finish::*, HEIGHT, LENGTH, Section, WALL, WARNING, hex_linear,
    platform, platform_support, portal, suspended_board, track,
};
use glam::Vec3;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Station {
    Sixteenth,
    TwentyFourth,
}
use Station::*;

// Local coordinates of one track. PlatformFit compresses the island
// beyond the tactile strip to roughly 0.58 and 0.48 respectively.
// The two mapped straightaways diverge by up to 0.5 m from end to end.
// Return the floor and ceiling past the centre on a slight pitch so
// adjacent leaves meet without a light leak or coplanar overlap.
const LAP: f32 = 0.84;
const SOFFIT: f32 = 4.65;
const BEAM: f32 = 4.39;
const CORE_HALF: f32 = 1.695;
const CORE_SHIFT: f32 = 0.434;

impl Station {
    fn finish(self, s: Section) -> CookedBody {
        let mut b = s.finish(true, true);
        // Use the scanned smooth stone family for the glazed faces. The
        // relief of the usual street herringbone would cut across the joints.
        let colors = match self {
            Sixteenth => ["8b952e", "3a6f8c", "adc947", "a75b40", "99513b"],
            TwentyFourth => ["df741e", "bf4632", "f4ba47", "ae6047", "9d513d"],
        };
        for (f, color) in [Ceramic, Patina, Frost, Paver, Brick]
            .into_iter()
            .zip(colors)
        {
            if let Some(m) = b.materials.get_mut(f as usize) {
                let [r, g, blue] = hex_linear(color);
                m.base = [r, g, blue, 1.];
                m.params = [
                    if matches!(f, Paver | Brick) {
                        0.29
                    } else {
                        0.22
                    },
                    0.,
                    0.,
                    2.,
                ];
                b.material_names[f as usize] = "rail:glazed-tile".into();
            }
        }
        b.materials[Light as usize].emissive = [5.45, 4.89, 3.87, 0.];
        b.materials[Wayfinding as usize].params[3] = 17.;
        // Distinguish the joints of quarry tiles from the smooth wall glaze.
        for tile in [Paver, Brick] {
            b.materials[tile as usize].params[2] = -2.;
        }
        b
    }
}

pub(crate) fn hall(place: Station) -> CookedBody {
    let [edge, h, width] = platform(true, false);
    let back = edge + width;
    let mut s = track(true, false, true);
    platform_support(&mut s, edge, h, width, false);
    quarry_floor(&mut s, place, edge, h, back);
    track_wall(&mut s, h);
    ceiling(&mut s, back);
    let mut b = place.finish(s);
    // Recessed light boxes on the wall across the tracks.
    b.materials[Terrazzo as usize].params[2] = -3.;
    b
}

fn quarry_floor(s: &mut Section, place: Station, edge: f32, h: f32, back: f32) {
    let seam = edge + WARNING;
    s.run(Steel, edge - 0.003, h - 0.056, 0.006, 0.032);
    s.run(Conduit, seam + 0.014, h - 0.02, 0.028, 0.04);
    // A single tactile material continues across joints. The black panels
    // follow the stopped cars, independent of how this bay is stretched.
    s.run(Warning, edge + WARNING * 0.5, h - 0.02, WARNING, 0.04);
    let start = seam + 0.028;
    let cols = if place == Sixteenth { 12 } else { 10 };
    let step = (back - start) / cols as f32;
    let joint = Vec3::new(LAP, -0.012, 0.);
    s.rect(
        Paver,
        Vec3::new(back, h, 0.) + joint * 0.5,
        Vec3::Z * LENGTH,
        joint,
    );
    s.rect(
        Invert,
        Vec3::new((start + back) * 0.5, h - 0.002, 0.),
        Vec3::Z * LENGTH,
        Vec3::X * (back - start),
    );
    for col in 0..cols {
        let x = start + (col as f32 + 0.5) * step;
        for row in 0..40 {
            let z = -LENGTH * 0.5 + (row as f32 + 0.5) * 0.2;
            let mat = if (row * 17 + col * 7 + col * row) % 19 < 4 {
                Brick
            } else {
                Paver
            };
            s.rect(
                mat,
                Vec3::new(x, h, z),
                Vec3::Z * 0.196,
                Vec3::X * (step - 0.007),
            );
        }
    }
}

fn track_wall(s: &mut Section, h: f32) {
    // Deep lit bays with splayed reveals below the cast concrete haunch.
    // Keep their front faces well behind the covered contact rail.
    let x = -WALL;
    let sill = h - 0.19;
    let top = h + 1.99;
    s.run(Invert, x - 0.12, (BED + sill) * 0.5, 0.24, sill - BED);
    s.run(Oxide, x + 0.025, sill - 0.068, 0.05, 0.136);
    for z in [-2., 2.] {
        let at = |depth: f32, y: f32, u: f32| Vec3::new(x - depth, y, z + u);
        let centre = (top + sill) * 0.5;
        s.rect(
            Terrazzo,
            at(0.47, centre, 0.),
            Vec3::NEG_Z * 2.36,
            Vec3::Y * (top - sill),
        );
        for dir in [-1., 1.] {
            let a = at(0., sill, 1.49 * dir);
            let b = at(0.47, sill, 1.18 * dir);
            s.rect(
                Concrete,
                (a + b) * 0.5 + Vec3::Y * (top - sill) * 0.5,
                (b - a) * dir,
                Vec3::Y * (top - sill),
            );
            s.rect(
                Concrete,
                at(0., centre, dir * 1.745),
                Vec3::NEG_Z * 0.51,
                Vec3::Y * (top - sill),
            );
        }
        for (y, sign) in [(sill, -1.), (top, 1.)] {
            let v = sign * 1.49;
            let u = sign * 1.18;
            s.face(
                Concrete,
                [at(0., y, -v), at(0., y, v), at(0.47, y, u), at(0.47, y, -u)],
            );
        }
        s.block(
            Steel,
            at(0.26, top - 0.035, 0.).to_array(),
            [0.198, 0.07, 1.96],
        );
        s.block(
            Light,
            at(0.26, top - 0.087, 0.).to_array(),
            [0.155, 0.034, 1.884],
        );
        for dz in [-0.6, 0., 0.6] {
            s.rect(
                Invert,
                at(0.467, centre, dz),
                Vec3::NEG_Z * 0.006,
                Vec3::Y * (top - sill),
            );
        }
    }
    let profile = [
        (0., top),
        (0.165, 3.064),
        (0.328, 3.268),
        (0.424, 3.665),
        (0.46, 4.054),
        (0.46, HEIGHT),
    ];
    for pair in profile.windows(2) {
        let at = |(u, y)| Vec3::new(x + u, y, 0.);
        let (a, b) = (at(pair[0]), at(pair[1]));
        s.rect(Concrete, (a + b) * 0.5, Vec3::NEG_Z * LENGTH, b - a);
    }
    for (y, width) in [(4.093, 0.067), (4.24, 0.052), (4.36, 0.045)] {
        s.run(Conduit, x + 0.50, y, width, width);
    }
    for z in [-2., 2.] {
        s.block(Steel, [x + 0.55, 4.234, z], [0.024, 0.412, 0.046]);
    }
}

// A suspended bank of conduits under the transverse girders, between
// the diffuser rows. The island fit halves the authored X radius.
fn conduits(s: &mut Section) {
    let y = BEAM - 0.08;
    let x = 2.91;
    for (dx, radius) in [(-0.19, 0.043), (0., 0.035), (0.19, 0.028)] {
        let point = |i: usize| {
            let (sin, cos) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            Vec3::new(
                x + dx + cos * radius * 1.85,
                y - 0.043 + radius * (1. + sin),
                0.,
            )
        };
        for i in 0..8 {
            let (a, b) = (point(i), point(i + 1));
            s.rect(Conduit, (a + b) * 0.5, Vec3::NEG_Z * LENGTH, b - a);
        }
    }
    for z in [-2., 2.] {
        s.block(Steel, [x, y - 0.057, z], [0.666, 0.028, 0.057]);
        for side in [-1., 1.] {
            let rod = x + side * 0.302;
            s.block(Steel, [rod, y + 0.0185, z], [0.025, 0.123, 0.014]);
            s.block(Conduit, [rod, y - 0.082, z], [0.051, 0.022, 0.028]);
        }
    }
}

fn ceiling(s: &mut Section, back: f32) {
    conduits(s);
    let lip = 1.687;
    let outer = -WALL + 0.46;
    s.rect(
        Invert,
        Vec3::new((lip + outer) * 0.5, HEIGHT, 0.),
        Vec3::NEG_Z * LENGTH,
        Vec3::X * (lip - outer),
    );
    s.run(Concrete, lip - 0.131, 4.719, 0.262, 0.762);
    s.run(Conduit, lip - 0.211, 4.308, 0.074, 0.06);
    s.run(
        Soffit,
        (lip + back) * 0.5,
        SOFFIT + 0.046,
        back - lip,
        0.092,
    );
    let joint = Vec3::new(LAP, 0.015, 0.);
    s.rect(
        Soffit,
        Vec3::new(back, SOFFIT, 0.) + joint * 0.5,
        Vec3::NEG_Z * LENGTH,
        joint,
    );
    for i in 1..6 {
        s.run(
            Conduit,
            lip + (back - lip) * i as f32 / 6.,
            SOFFIT - 0.002,
            0.01,
            0.004,
        );
    }
    for z in [-2., 2.] {
        // Broad transverse girders with the lamps tucked between them.
        let front = lip;
        s.block(
            Concrete,
            [(front + back) * 0.5, (SOFFIT + BEAM) * 0.5, z],
            [back - front, SOFFIT - BEAM, 0.738],
        );
        s.rect(
            Concrete,
            Vec3::new(back, BEAM, z) + joint * 0.5,
            Vec3::NEG_Z * 0.738,
            joint,
        );
        for sign in [-1., 1.] {
            let a = Vec3::new(back, BEAM, z + sign * 0.369);
            let b = a + joint;
            s.rect(
                Concrete,
                (a + b) * 0.5 + Vec3::Y * ((SOFFIT - BEAM) * 0.5),
                joint * sign,
                Vec3::Y * (SOFFIT - BEAM),
            );
        }
        for x in [2.28, 4.482] {
            // Two half-length units keep the diffusers and end caps
            // clear of the module joint at either end.
            for side in [-1., 1.] {
                let mid = z + side * 1.18;
                s.block(Steel, [x, SOFFIT - 0.054, mid], [0.416, 0.108, 1.607]);
                s.block(Light, [x, SOFFIT - 0.136, mid], [0.34, 0.056, 1.554]);
            }
            s.block(Steel, [x, BEAM - 0.04, z], [0.405, 0.08, 0.711]);
            s.block(Light, [x, BEAM - 0.098, z], [0.344, 0.036, 0.689]);
        }
        for i in 0..8 {
            s.block(
                Conduit,
                [3.35, SOFFIT - 0.005, z + 0.67 + i as f32 * 0.041],
                [0.528, 0.01, 0.022],
            );
        }
    }
}

pub(crate) fn end() -> CookedBody {
    // Join the paired end walls using a folded cover over the island joint.
    let [edge, _, width] = platform(true, false);
    let back = edge + width;
    let mut s = portal(back, HEIGHT);
    for sign in [-1., 1.] {
        let delta = Vec3::new(LAP, 0., -sign * 0.015);
        s.rect(
            Concrete,
            Vec3::new(back, (HEIGHT + BED) * 0.5, sign * 0.06) + delta * 0.5,
            delta * sign,
            Vec3::Y * (HEIGHT - BED),
        );
    }
    s.finish(true, true)
}

fn glaze(i: usize, j: usize, n: usize) -> Finish {
    let drift = match j {
        0..=2 => -2,
        3..=4 => -1,
        5..=6 => 0,
        _ => 1,
    };
    let lane = (i as i32 - n as i32 / 2 - drift).rem_euclid(13);
    match lane {
        0 | 1 if j < 7 => Patina,
        2 if j < 6 => Frost,
        11 | 12 if j < 8 => Ceramic,
        10 if j < 4 => Frost,
        _ => Tile,
    }
}

fn tiles(s: &mut Section, origin: Vec3, across: Vec3, n: usize, rows: usize) {
    // Glazed vertical rectangles on dark joints. The coloured bands
    // turn on two different courses and wrap onto the return.
    let rise = Vec3::Y * ((SOFFIT - origin.y) / rows as f32);
    let step = across / n as f32;
    for j in 0..rows {
        for i in 0..n {
            let f = glaze(i, j, n);
            let p = origin + rise * (j as f32 + 0.5) + step * (i as f32 + 0.5);
            s.rect(f, p, step * 0.964, rise * 0.982);
        }
    }
}

fn service_core(s: &mut Section, x: f32, h: f32) {
    let depth = 1.142;
    let base = h + 0.135;
    let half = CORE_HALF;
    s.block(Paver, [x, h + 0.0675, 0.], [2. * half, 0.135, 2. * depth]);
    s.block(
        Dark,
        [x, (SOFFIT + base) * 0.5, 0.],
        [2. * half - 0.008, SOFFIT - base, 2. * depth - 0.008],
    );
    let pos = |u, y, z| Vec3::new(x + u, h + y, z);
    for side in [-1., 1.] {
        tiles(
            s,
            Vec3::new(x + side * half, base, side * depth),
            Vec3::NEG_Z * (2. * side * depth),
            14,
            11,
        );
    }
    tiles(
        s,
        Vec3::new(x + half, base, -depth),
        Vec3::NEG_X * (2. * half),
        12,
        11,
    );
    tiles(
        s,
        Vec3::new(x - half, base, depth),
        Vec3::X * (2. * half),
        12,
        11,
    );
    // The transverse information box, flanked by an emergency intercom
    // and two differently coloured public call stations.
    s.block(
        Dark,
        pos(0., 2.796, -depth - 0.067).to_array(),
        [2.713, 0.635, 0.134],
    );
    s.rect(
        Departure,
        pos(0., 2.796, -depth - 0.137),
        Vec3::NEG_X * 2.60,
        Vec3::Y * 0.46,
    );
    for i in 0..9 {
        s.block(
            Conduit,
            pos(0., 3.19 + i as f32 * 0.019, -depth - 0.014).to_array(),
            [0.303, 0.011, 0.028],
        );
    }
    for side in [-1., 1.] {
        let u = side * 0.443;
        let f = if side < 0. { Steel } else { Warning };
        s.block(
            f,
            pos(u, 1.451, -depth - 0.085).to_array(),
            [0.49, 0.515, 0.17],
        );
        s.block(
            Dark,
            pos(u, 1.451, -depth - 0.178).to_array(),
            [0.223, 0.371, 0.016],
        );
        s.block(
            Conduit,
            pos(u, 1.451, -depth - 0.245).to_array(),
            [0.114, 0.22, 0.073],
        );
        for dy in [-0.115, 0.115] {
            s.block(
                Dark,
                pos(u, 1.451 + dy, -depth - 0.245).to_array(),
                [0.158, 0.087, 0.13],
            );
        }
        s.block(
            Steel,
            pos(u - 0.026, 1.1, -depth - 0.199).to_array(),
            [0.016, 0.24, 0.017],
        );
        s.block(
            Amber,
            pos(u + 0.174, 1.583, -depth - 0.172).to_array(),
            [0.043, 0.074, 0.009],
        );
    }
    // The reverse side has centre-parting brushed doors recessed into
    // the frame. Leave the full width of the threshold open on the deck.
    s.block(
        Conduit,
        pos(0., 1.17, depth + 0.049).to_array(),
        [2.406, 2.34, 0.098],
    );
    for sign in [-1., 1.] {
        s.block(
            Steel,
            pos(sign * 0.52, 1.079, depth + 0.107).to_array(),
            [1.026, 2.141, 0.018],
        );
        s.block(
            Steel,
            pos(sign * 1.136, 1.124, depth + 0.141).to_array(),
            [0.114, 2.248, 0.09],
        );
        s.block(
            Dark,
            pos(sign * 0.955, 1.64, depth + 0.117).to_array(),
            [0.035, 0.384, 0.003],
        );
    }
    s.block(
        Dark,
        pos(0., 2.248, depth + 0.112).to_array(),
        [0.681, 0.137, 0.028],
    );
    s.block(
        Amber,
        pos(-0.12, 2.248, depth + 0.134).to_array(),
        [0.062, 0.091, 0.016],
    );
    s.block(
        Steel,
        pos(1.403, 1.06, depth + 0.015).to_array(),
        [0.185, 0.404, 0.03],
    );
    s.block(
        Amber,
        pos(1.403, 1.106, depth + 0.032).to_array(),
        [0.073, 0.047, 0.005],
    );
    // Cantilevered stone slab with a dark recessed plinth, clear of
    // the phone cabinets and the two passenger lanes.
    s.block(
        Invert,
        pos(0., 0.152, -2.98).to_array(),
        [1.09, 0.304, 1.004],
    );
    s.block(
        Terrazzo,
        pos(0., 0.369, -2.98).to_array(),
        [1.887, 0.13, 1.769],
    );
    s.block(
        Tile,
        pos(0., 0.448, -2.98).to_array(),
        [1.857, 0.028, 1.738],
    );
}

// The upper treads sit above eye level. Carry the contrasting nosing
// down the front, over a recessed drip edge as seen from the platform.
// https://commons.wikimedia.org/wiki/File:North_stairs_on_16th_Street_Mission_station_platform,_December_2020.jpg
// https://commons.wikimedia.org/wiki/File:South_stairs_on_16th_Street_Mission_station_platform,_December_2020.jpg
const FLIGHT: usize = 9;
const TURN: f32 = 0.62;
const RISE: f32 = 0.17;
const RUN: f32 = 0.299;
const FIRST: f32 = -3.22;
const STAIR_HALF: f32 = CORE_HALF - 0.255;

fn utility_cabinet(s: &mut Section, x: f32, h: f32, sign: f32, front: f32) {
    // The back of the stair carries the same glazed inlay as the
    // telephone core. Mount the locker ahead of the grout surface.
    let depth = 3.747;
    let p = |u, y, z| Vec3::new(x + u * sign, h + y, (depth + z) * sign);
    let width = 2. * CORE_HALF;
    s.block(
        Invert,
        [
            x,
            (SOFFIT + h) * 0.5,
            sign * ((front + depth) * 0.5 - 0.002),
        ],
        [width, SOFFIT - h, depth - front - 0.004],
    );
    s.block(
        Paver,
        p(0., 0.0675, 0.012).to_array(),
        [width, 0.135, 0.032],
    );
    tiles(
        s,
        p(-CORE_HALF, 0.135, 0.),
        Vec3::X * (sign * width),
        12,
        11,
    );
    s.block(
        Conduit,
        p(0., 1.172, 0.038).to_array(),
        [1.932, 2.074, 0.076],
    );
    s.block(Dark, p(0., 1.172, 0.078).to_array(), [1.816, 1.974, 0.008]);
    for side in [-1., 1.] {
        let u = side * 0.45;
        s.block(Soffit, p(u, 1.172, 0.095).to_array(), [0.876, 1.938, 0.026]);
        // Flush vent slots in the lower third, and offset latch plates.
        for i in 0..7 {
            s.rect(
                Conduit,
                p(u, 0.363 + i as f32 * 0.039, 0.110),
                Vec3::X * (sign * 0.608),
                Vec3::Y * 0.021,
            );
        }
        s.block(
            Conduit,
            p(side * 0.129, 1.122, 0.116).to_array(),
            [0.124, 0.33, 0.016],
        );
        s.block(
            Steel,
            p(side * 0.129, 1.122, 0.144).to_array(),
            [0.046, 0.215, 0.04],
        );
        for y in [0.455, 1.91] {
            s.block(
                Steel,
                p(side * 0.892, y, 0.12).to_array(),
                [0.084, 0.15, 0.024],
            );
        }
    }
    s.block(
        Conduit,
        p(0., 2.663, 0.096).to_array(),
        [2.156, 0.122, 0.192],
    );
    s.block(Light, p(0., 2.586, 0.113).to_array(), [1.943, 0.032, 0.142]);
}

fn exit_blades(s: &mut Section, x: f32, h: f32, sign: f32) {
    // A pair of arrows bracket the opening above the lower landing.
    for side in [-1., 1.] {
        let p = |u, y, z| {
            Vec3::new(
                x + side * 2.897 + sign * u,
                h + y,
                (FIRST - 0.508 + z) * sign,
            )
        };
        s.block(Dark, p(0., 2.982, 0.).to_array(), [2.617, 0.294, 0.134]);
        s.rect(
            Exit,
            p(0., 2.982, -0.068),
            Vec3::NEG_X * (sign * 2.526),
            Vec3::Y * 0.235,
        );
        for dir in [-1., 1.] {
            let rod = SOFFIT - h - 3.129;
            s.block(
                Conduit,
                p(dir * 0.88, 3.129 + rod * 0.5, 0.).to_array(),
                [0.056, rod, 0.036],
            );
        }
        let arrow = side * sign;
        for (i, c) in "EXIT".chars().enumerate() {
            for (row, bits) in super::glyph(c).into_iter().enumerate() {
                for k in 0..5 {
                    if bits & (16 >> k) == 0 {
                        continue;
                    }
                    let u = (i as f32 * 6. + k as f32 - 11.) * 0.044;
                    s.rect(
                        Light,
                        p(arrow * 0.283 - u, 2.982 + (3. - row as f32) * 0.023, -0.07),
                        Vec3::NEG_X * (sign * 0.044),
                        Vec3::Y * 0.023,
                    );
                }
            }
        }
        s.rect(
            Light,
            p(-arrow * 0.721, 2.982, -0.07),
            Vec3::new(-side * 0.237, 0.139, 0.),
            Vec3::new(sign * 0.032, arrow * 0.02, 0.),
        );
        s.rect(
            Light,
            p(-arrow * 0.74, 3.047, -0.071),
            Vec3::NEG_X * (sign * 0.24),
            Vec3::Y * 0.025,
        );
        s.rect(
            Light,
            p(-arrow * 0.839, 2.982, -0.071),
            Vec3::NEG_X * (sign * 0.047),
            Vec3::Y * 0.142,
        );
    }
}

fn stairs(s: &mut Section, x: f32, h: f32, sign: f32) {
    let half = STAIR_HALF;
    let level = 2. * FLIGHT as f32 * RISE;
    let top = FIRST + 2. * FLIGHT as f32 * RUN + TURN;
    let p = |u, y, z| Vec3::new(x + u, h + y, z * sign);
    let span = Vec3::NEG_X * (sign * 2. * half);
    for i in 0..2 * FLIGHT {
        let z = FIRST + i as f32 * RUN + if i >= FLIGHT { TURN } else { 0. };
        let y = i as f32 * RISE;
        let length = RUN + if i + 1 == FLIGHT { TURN } else { 0. };
        let edge = |rise: f32, depth: f32| p(0., y + rise, z + depth);
        for (mat, a, b) in [
            (Brick, edge(0., 0.), edge(RISE - 0.048, 0.)),
            (Dark, edge(RISE - 0.048, 0.), edge(RISE - 0.034, -0.019)),
            (
                Oxide,
                edge(RISE - 0.034, -0.019),
                edge(RISE - 0.007, -0.019),
            ),
            (Oxide, edge(RISE - 0.007, -0.019), edge(RISE, -0.012)),
            (Oxide, edge(RISE, -0.012), edge(RISE, 0.042)),
            (Paver, edge(RISE, 0.042), edge(RISE, length)),
        ] {
            s.rect(mat, (a + b) * 0.5, span, b - a);
        }
    }

    let height = SOFFIT - h;
    let last = 3.621;
    let mid = (top + last) * 0.5;
    s.block(
        Concrete,
        p(0., level * 0.5, mid).to_array(),
        [half * 2., level, last - top],
    );
    utility_cabinet(s, x, h, sign, last);
    // The lower stringer levels off on the middle landing. The upper
    // one rises into the reveal below the transverse mezzanine beam.
    let landing = FIRST + FLIGHT as f32 * RUN;
    let first_half = FLIGHT as f32 * RISE;
    let cap = 1.106;
    let meet = landing + TURN + (BEAM - h - first_half - cap - 0.056) * RUN / RISE;
    let lip = BEAM - 0.012;
    s.block(
        Invert,
        [x, (lip + SOFFIT) * 0.5, (meet + last) * sign * 0.5],
        [half * 2., SOFFIT - lip, last - meet],
    );
    s.block(
        Conduit,
        [x, lip - 0.02, (meet + 0.047) * sign],
        [half * 2., 0.04, 0.094],
    );
    let profile = [
        (FIRST - 0.331, cap),
        (FIRST, cap),
        (landing, cap + first_half),
        (landing + TURN, cap + first_half),
        (meet, BEAM - h - 0.056),
        (top, BEAM - h - 0.056),
    ];
    for side in [-1., 1.] {
        let inside = half * side;
        let outside = CORE_HALF * side;
        let dir = sign * side;
        for (i, w) in profile.windows(2).enumerate() {
            let [(z0, y0), (z1, y1)] = [w[0], w[1]];
            for (u, normal) in [(inside, -dir), (outside, dir)] {
                let mut face = [p(u, 0., z0), p(u, y0, z0), p(u, y1, z1), p(u, 0., z1)];
                if normal < 0. {
                    face.reverse();
                }
                s.face(Concrete, face);
            }
            let delta = p(0., y1, z1) - p(0., y0, z0);
            // Pale stone coping and a recessed steel grip. Each follows
            // the complete run, including the level returns at the landing.
            for (mat, u, dy, wide, tall) in [
                (
                    Tile,
                    (inside + outside) * 0.5,
                    0.028,
                    CORE_HALF - half,
                    0.056,
                ),
                (Steel, inside - side * 0.076, -0.152, 0.152, 0.052),
            ] {
                if i == 4 && mat == Steel {
                    continue;
                }
                let m = p(u, (y0 + y1) * 0.5 + dy, (z0 + z1) * 0.5);
                let up = Vec3::Y * tall;
                let across = Vec3::X * wide;
                for q in [-1., 1.] {
                    s.rect(mat, m + up * (0.5 * q), delta, across * (q * sign));
                    s.rect(mat, m + across * (0.5 * q), up, delta * (q * sign));
                }
                if i == 0 {
                    s.rect(mat, m - delta * 0.5, across * (-sign), up);
                }
                if mat == Steel && i == 3 {
                    s.rect(mat, m + delta * 0.5, across * sign, up);
                }
            }
        }
        s.rect(
            Concrete,
            p((inside + outside) * 0.5, cap * 0.5, FIRST - 0.331),
            Vec3::NEG_X * ((CORE_HALF - half) * sign),
            Vec3::Y * cap,
        );
        s.block(
            Concrete,
            p((outside + inside) * 0.5, height * 0.5, mid).to_array(),
            [CORE_HALF - half, height, last - top],
        );
        // Inlaid glazed panel on the exterior face of the service return.
        let origin = p(
            outside + side * 0.004,
            0.135,
            if dir > 0. { last } else { top },
        );
        tiles(s, origin, Vec3::NEG_Z * (side * (last - top)), 5, 11);

        // The glazed field steps up the outside of the stringer. The
        // recessed map case stays inside the existing parapet clearance.
        let across = Vec3::NEG_Z * side;
        let start = -1.05;
        let pitch = (top - start) / 16.;
        let face = outside + side * 0.004;
        s.rect(
            Paver,
            p(face, 0.0675, (top + start) * 0.5),
            across * (top - start),
            Vec3::Y * 0.135,
        );
        for i in 0..16 {
            let z = start + pitch * (i as f32 + 0.5);
            let rows = if i < 4 {
                3
            } else if i < 8 {
                5
            } else {
                7
            };
            for j in 0..rows {
                let y = 0.135 + (j as f32 + 0.5) * 0.32;
                s.rect(
                    glaze(i, j, 16),
                    p(face, y, z),
                    across * (pitch - 0.006),
                    Vec3::Y * 0.314,
                );
            }
        }
        for (finish, depth, width, height) in [
            (Steel, 0.006, 1.25, 1.14),
            (Dark, 0.008, 1.22, 1.11),
            (StationMap, 0.010, 1.10, 0.99),
        ] {
            s.rect(
                finish,
                p(outside + side * depth, 1.49, top - 0.97),
                across * width,
                Vec3::Y * height,
            );
        }
    }
    exit_blades(s, x, h, sign);
}

/// A fixed-interval board never stretches with the length of a track
/// module. The host gives the island furniture to one of the two ways.
/// The opposite way carries only its own wall sign and hanging blade.
pub(crate) fn board(place: Station, marker: i32) -> CookedBody {
    let [edge, h, width] = platform(true, false);
    let mut s = Section::default();
    suspended_board(&mut s, edge - 0.18, h);
    if place == Sixteenth {
        // The high black nameplate under the girder is visible from the
        // island even with a train covering the lower wall sign.
        let center = Vec3::new(1.640, 4.176, -2.40);
        s.block(Dark, center.to_array(), [0.044, 0.332, 2.64]);
        s.rect(
            Display,
            center + Vec3::X * 0.025,
            Vec3::NEG_Z * 2.52,
            Vec3::Y * (2.52 * 0.117),
        );
    }
    for z in [-1.67, 1.67] {
        s.block(Conduit, [-WALL - 0.229, h + 1.65, z], [0.52, 0.375, 0.094]);
    }
    super::board(&mut s, -WALL + 0.091, h + 1.65, 4.16, &[1.]);
    let x = edge + width + CORE_SHIFT;
    match marker {
        1 => service_core(&mut s, x, h),
        2 => stairs(&mut s, x, h, 1.),
        3 => stairs(&mut s, x, h, -1.),
        _ => {}
    }
    let mut b = place.finish(s);
    if matches!(marker, 2 | 3) {
        // Worn bronze anti-slip inserts use the shared scanned metal finish.
        let nosing = &mut b.materials[Oxide as usize];
        nosing.base = [0.65, 0.406, 0.15, 1.];
        nosing.params = [0.32, 0.48, 0., 3.];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_mission_halls_clear_the_train_and_the_paired_platform() {
        let [edge, h, width] = platform(true, false);
        for place in [Sixteenth, TwentyFourth] {
            let hall = hall(place);
            assert!(hall.triangles < 3200);
            assert!(hall.max[0] >= edge + width + LAP - 0.001);
            for v in &hall.vertices {
                let [x, y, z] = v.pos;
                assert!(z.abs() <= LENGTH * 0.5 + 0.0001);
                if y > 0.16 && y < 3.865 {
                    assert!(x.abs() > 1.60);
                }
                if y > h + 0.001 && y < h + 2.35 {
                    assert!(x < edge);
                }
            }
            for marker in 0..=3 {
                let b = board(place, marker);
                assert!(b.triangles < 2200);
                assert!(b.min[2] >= -4. && b.max[2] <= 4.);
                for v in &b.vertices {
                    let [x, y, _] = v.pos;
                    if x > 0. && y < h + 2.35 {
                        assert!(marker != 0);
                        assert!(x > edge + width - 1.55);
                        assert!(x < edge + width + 2.14);
                    }
                }
            }
        }
    }

    #[test]
    fn rail_mission_maps_face_outward_at_reading_height() {
        let [edge, h, width] = platform(true, false);
        let center = edge + width + CORE_SHIFT;
        for place in [Sixteenth, TwentyFourth] {
            for marker in [2, 3] {
                let stairs = board(place, marker);
                let mut sides = [0; 2];
                for quad in stairs.vertices.chunks_exact(4) {
                    if quad[0].tag != StationMap as u32 {
                        continue;
                    }
                    let [a, b, _, d] = std::array::from_fn(|i| Vec3::from(quad[i].pos));
                    let side = (a.x - center).signum();
                    assert!((b - a).cross(d - a).x * side > 1.);
                    assert!(((b - a).length() / (d - a).length() - 720. / 648.).abs() < 0.001);
                    assert!(a.y < h + 1. && d.y > h + 1.95);
                    assert!(quad[0].uv[1] > quad[3].uv[1]);
                    sides[usize::from(side > 0.)] += 1;
                }
                assert_eq!(sides, [1, 1]);
            }
        }
    }

    #[test]
    fn rail_mission_upper_steps_show_a_lip_from_below() {
        let h = platform(true, false)[1];
        for (marker, sign) in [(2, 1.), (3, -1.)] {
            let b = board(Sixteenth, marker);
            // The front edge must face the lower landing even on treads
            // above the passenger's eye where the top faces disappear.
            let mut lips = vec![];
            let mut colored_tiles = 0;
            for quad in b.vertices.chunks_exact(4) {
                let first = &quad[0];
                if first.tag == Oxide as u32
                    && first.normal[2] as f32 * sign < 0.
                    && (quad[3].pos[1] - first.pos[1]) > 0.02
                {
                    lips.push(first.pos);
                }
                if first.tag == Ceramic as u32
                    && first.pos[2] * sign > 3.7
                    && first.normal[2] as f32 * sign > 0.
                {
                    colored_tiles += 1;
                }
            }
            assert_eq!(lips.len(), 2 * FLIGHT);
            assert!(lips.last().unwrap()[1] > h + 3.);
            assert!(colored_tiles > 0);
            for (i, pair) in lips.windows(2).enumerate() {
                let distance = (pair[1][2] - pair[0][2]) * sign;
                let expected = if i + 1 == FLIGHT { RUN + TURN } else { RUN };
                assert!((distance - expected).abs() < 0.001);
            }
        }
    }

    #[test]
    fn rail_mission_station_tile_palettes_and_stair_directions() {
        let a = board(Sixteenth, 1);
        let b = board(TwentyFourth, 1);
        for f in [Ceramic, Frost, Patina] {
            assert!(a.vertices.iter().any(|v| v.tag == f as u32));
            let (first, second) = (&a.materials[f as usize], &b.materials[f as usize]);
            assert_ne!(first.base, second.base);
            assert_eq!(first.params[3], 2.);
            assert_eq!(second.params[3], 2.);
        }
        for (marker, dir) in [(2, 1.), (3, -1.)] {
            let stairs = board(Sixteenth, marker);
            let mut z = stairs
                .vertices
                .iter()
                .filter(|v| v.tag == Exit as u32)
                .map(|v| v.pos[2]);
            assert!(z.next().unwrap() * dir < -3.);
        }
    }
}
