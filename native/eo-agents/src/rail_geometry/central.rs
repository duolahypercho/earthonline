//! Central Subway island platforms. Each track draws its half of an open
//! train hall. The circulation bays are on the fixed sign stations, so a
//! short joint in the track can never squash a stair or duplicate a lift.
//! Architectural proportions from public platform photographs, interpreted
//! within the game's rail datum and measured spacing between the two ways.
//!
//! https://www.sfmta.com/projects/central-subway-project
//! https://commons.wikimedia.org/wiki/File:Chinatown_Rose_Pak_platform_on_opening_day_with_train.jpg
//! https://commons.wikimedia.org/wiki/File:Incomplete_panels_at_Chinatown_station,_November_2022.jpg
//! https://commons.wikimedia.org/wiki/File:Two_trains_at_Chinatown_station,_November_2022.jpg
//! https://commons.wikimedia.org/wiki/File:Platform_of_Union_Square_Market_Street_station,_November_2022.jpg
//! https://commons.wikimedia.org/wiki/File:Platform_at_Yerba_Buena_Moscone_station,_November_2022.jpg

use super::{
    BED, CookedBody, Finish::*, LENGTH, Section, WALL, bench, platform, platform_deck, portal,
    track,
};
use glam::Vec3;
use std::f32::consts::FRAC_PI_2;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Station {
    Chinatown,
    UnionSquare,
    Moscone,
}
use Station::*;

// The two mapped ways diverge slightly over the length of the island.
// PlatformFit leaves at least 0.32 m and at most 0.61 m between halves
// at these three stations. Span this joint with pitched trim. The two
// leaves meet at a crease, not a pair of flickering coplanar faces.
const LAP: f32 = 0.49;
const VAULT: f32 = 7.36;
const SLAB: f32 = 6.85;

pub(crate) fn hall(place: Station) -> CookedBody {
    let [edge, h, width] = platform(false, false);
    let back = edge + width;
    let mut s = track(false, false, true);
    platform_deck(&mut s, edge, h, width, false, Terrazzo);
    let pitch = Vec3::new(LAP, -0.016, 0.);
    s.rect(
        Conduit,
        Vec3::new(back, h, 0.) + pitch * 0.5,
        Vec3::Z * LENGTH,
        pitch,
    );

    let crown = if place == Chinatown {
        barrel(&mut s, back, h);
        VAULT
    } else {
        box_hall(&mut s, place, back, h);
        SLAB
    };
    s.rect(
        Dark,
        Vec3::new(back, crown, 0.) + pitch * 0.5,
        Vec3::NEG_Z * LENGTH,
        pitch,
    );
    let mut body = s.finish(false, true);
    // Pale floor with a smooth return under the continuous light strip.
    let floor = &mut body.materials[Terrazzo as usize];
    floor.base = [0.662, 0.636, 0.594, 1.];
    floor.params[0] = 0.254;
    body
}

fn strip(s: &mut Section, x: f32, top: f32) {
    s.run(Steel, x, top - 0.09, 0.166, 0.18);
    s.run(Dark, x, top - 0.191, 0.149, 0.022);
    for z in [-3., -1., 1., 3.] {
        s.block(Light, [x, top - 0.215, z], [0.103, 0.026, 1.942]);
        s.block(Conduit, [x, top + 0.014, z], [0.174, 0.028, 0.04]);
    }
}

// The arched lining springs from low dark skirting and continues over
// the island to its mirror. A dark liner shows through the panel joints.
// Each acoustic panel owns one UV rectangle for ag_rail_finish.
fn barrel(s: &mut Section, back: f32, h: f32) {
    let skirt = h - 0.05;
    let spring = h + 2.1;
    s.run(Invert, -WALL - 0.06, (skirt + BED) * 0.5, 0.12, skirt - BED);
    let panel = |s: &mut Section, a: Vec3, b: Vec3| {
        let span = b - a;
        let n = Vec3::NEG_Z.cross(span).normalize();
        let mid = (a + b) * 0.5;
        s.rect(Dark, mid, Vec3::NEG_Z * LENGTH, span);
        for z in [-3., -1., 1., 3.] {
            s.rect(
                Perforated,
                mid + n * 0.012 + Vec3::Z * z,
                Vec3::NEG_Z * 1.966,
                span - span.normalize() * 0.027,
            );
        }
    };
    let lower = |i| Vec3::new(-WALL, skirt + (spring - skirt) * (i as f32 / 5.), 0.);
    for i in 0..5 {
        panel(s, lower(i), lower(i + 1));
    }
    // A quarter ellipse, sampled at nearly equal arc lengths so the
    // punched sheets retain their pitch from the haunch to the crown.
    let at = |i| {
        let f = i as f32 / 24.;
        let a = FRAC_PI_2 * (f + 0.11 * (f * 2. * FRAC_PI_2).sin());
        Vec3::new(
            back - (back + WALL) * a.cos(),
            spring + (VAULT - spring) * a.sin(),
            0.,
        )
    };
    for i in 0..24 {
        panel(s, at(i), at(i + 1));
    }
    let x = 2.;
    let top = 5.008;
    let y = spring + (VAULT - spring) * (1. - ((back - x) / (back + WALL)).powi(2)).sqrt();
    strip(s, x, top);
    for z in [-3., 1.] {
        s.block(Conduit, [x, (y + top) * 0.5, z], [0.022, y - top, 0.023]);
        s.block(Steel, [x, y - 0.051, z], [0.09, 0.101, 0.085]);
    }
}

// The light-coloured round transverse beams and exposed concrete in
// Union Square contrast with Moscone's polished metal and sea-green glass.
// https://commons.wikimedia.org/wiki/File:Northbound_test_train_at_Union_Square_Market_Street_station,_November_2022.jpg
// https://commons.wikimedia.org/wiki/File:Shuttle_train_at_Yerba_Buena_Moscone_station,_November_2022.jpg
fn box_hall(s: &mut Section, place: Station, back: f32, h: f32) {
    let union = place == UnionSquare;
    let center = (back - WALL) * 0.5;
    let span = back + WALL;
    s.run(
        if union { Concrete } else { Dark },
        center,
        SLAB + 0.06,
        span,
        0.12,
    );
    s.run(
        if union { Concrete } else { Steel },
        -WALL - 0.06,
        (SLAB + BED) * 0.5,
        0.12,
        SLAB - BED,
    );
    let low = h - 0.12;
    s.run(Invert, -WALL + 0.032, (low + BED) * 0.5, 0.064, low - BED);
    let top = 4.89;
    for z in [-3., -1., 1., 3.] {
        s.rect(
            Conduit,
            Vec3::new(-WALL + 0.003, (low + top) * 0.5, z),
            Vec3::Y * (top - low),
            Vec3::Z * 0.016,
        );
    }
    if union {
        for y in [h + 0.39, h + 0.69, h + 0.99] {
            s.run(Conduit, -WALL + 0.087, y, 0.083, 0.085);
        }
        for z in [-2., 2.] {
            s.block(Steel, [-WALL + 0.029, h + 0.69, z], [0.058, 0.918, 0.061]);
            let at = |i| {
                let theta = i as f32 * FRAC_PI_2 / 3.;
                Vec3::new(
                    center,
                    SLAB - 0.37 + 0.37 * theta.cos(),
                    z + 0.37 * theta.sin(),
                )
            };
            for i in 0..12 {
                let (a, b) = (at(i), at(i + 1));
                s.rect(Soffit, (a + b) * 0.5, b - a, Vec3::X * span);
            }
            for x in [0.13, 3.89] {
                s.block(Conduit, [x, SLAB - 0.81, z], [3.75, 0.14, 0.28]);
                s.block(Light, [x, SLAB - 0.898, z], [3.55, 0.036, 0.114]);
            }
        }
        strip(s, -2.07, top + 0.27);
        s.run(Conduit, -WALL + 0.115, top + 0.112, 0.23, 0.063);
    } else {
        s.run(Dark, -0.17, 5.26, 4.26, 0.38);
        for x in [1.29, 1.38, 1.47, 1.56] {
            s.run(Conduit, x, 5.023, 0.057, 0.094);
        }
        strip(s, 1.75, 5.07);
        s.run(Frost, 1.98, 6.149, 0.103, 1.402);
        s.run(Steel, 1.98, 5.45, 0.15, 0.068);
        for z in [-2., 2.] {
            s.block(
                Concrete,
                [(2.04 + back) * 0.5, SLAB - 0.375, z],
                [back - 2.04, 0.75, 0.488],
            );
            s.block(Conduit, [1.98, 6.15, z], [0.115, 1.4, 0.015]);
        }
        s.block(Light, [4.32, SLAB - 0.031, 0.], [2.94, 0.062, 2.51]);
        s.block(Conduit, [-WALL + 0.021, h + 0.76, 0.], [0.042, 1.47, 1.46]);
        for z in [-0.346, 0.346] {
            s.block(Steel, [-WALL + 0.05, h + 0.76, z], [0.016, 1.397, 0.676]);
            s.rect(
                Dark,
                Vec3::new(-WALL + 0.061, h + 0.82, z * 0.37),
                Vec3::Y * 0.179,
                Vec3::Z * 0.032,
            );
        }
    }
}

pub(crate) fn end() -> CookedBody {
    let [edge, h, width] = platform(false, false);
    let back = edge + width;
    let mut s = portal(back, VAULT);
    for side in [-1., 1.] {
        let at = |x, y, z| Vec3::new(x, y, z * side);
        let mut cheek = [
            at(back, BED, 0.06),
            at(back + LAP, BED, 0.01),
            at(back + LAP, VAULT, 0.01),
            at(back, VAULT, 0.06),
        ];
        if side < 0. {
            cheek.reverse();
        }
        s.face(Concrete, cheek);
        s.block(
            Conduit,
            at(2.675, h + 0.639, 0.112).to_array(),
            [0.87, 1.278, 0.104],
        );
        s.block(
            Steel,
            at(2.675, h + 0.639, 0.172).to_array(),
            [0.781, 1.195, 0.016],
        );
        s.rect(
            Dark,
            at(2.675, h + 0.996, 0.182),
            Vec3::X * side * 0.52,
            Vec3::Y * 0.15,
        );
        for y in [0.916, 1.655] {
            s.block(
                Conduit,
                at(-2.128, y, 0.116).to_array(),
                [0.359, 0.06, 0.112],
            );
        }
        s.block(
            Conduit,
            at(-1.848, 1.234, 0.15).to_array(),
            [0.228, 1.106, 0.179],
        );
        s.block(
            Call,
            at(-1.848, 1.531, 0.265).to_array(),
            [0.114, 0.114, 0.051],
        );
    }
    s.finish(false, true)
}

// Small enamel line badges on the wayfinding panels. Preserve the
// station's live proportional lettering on the long black insert.
fn wayfinding(s: &mut Section, h: f32, vault: bool, back: f32) {
    let y = h + 1.61;
    let x = -WALL + 0.081;
    s.block(Dark, [x, y, 0.], [0.071, 0.431, 3.757]);
    s.rect(
        Display,
        Vec3::new(x + 0.039, y, -0.153),
        Vec3::NEG_Z * 3.16,
        Vec3::Y * 0.37,
    );
    s.rect(
        Band,
        Vec3::new(x + 0.039, y, 1.629),
        Vec3::NEG_Z * 0.315,
        Vec3::Y * 0.315,
    );
    for z in [-1.583, 1.583] {
        s.block(Conduit, [-WALL + 0.025, y, z], [0.051, 0.325, 0.074]);
    }
    for (dy, w, height) in [(0.093, 0.205, 0.043), (-0.023, 0.048, 0.189)] {
        s.rect(
            Tile,
            Vec3::new(x + 0.041, y + dy, 1.629),
            Vec3::NEG_Z * w,
            Vec3::Y * height,
        );
    }

    let x = 3.36;
    let y = h + 2.765;
    s.block(Dark, [x, y, 0.], [1.94, 0.445, 0.125]);
    s.block(Conduit, [x, y + 0.238, 0.], [1.947, 0.031, 0.144]);
    for sign in [-1., 1.] {
        let rod = x + sign * 0.704;
        let tip = if vault {
            let spring = h + 2.1;
            spring + (VAULT - spring) * (1. - ((back - rod) / (back + WALL)).powi(2)).sqrt()
        } else {
            SLAB
        };
        let start = y + 0.2535;
        s.block(
            Conduit,
            [rod, (start + tip) * 0.5, 0.],
            [0.024, tip - start, 0.024],
        );
        s.block(Steel, [rod, start + 0.051, 0.], [0.053, 0.102, 0.053]);
        let at = |dx, dy, z| Vec3::new(x + sign * dx, y + dy, sign * z);
        let along = Vec3::X * sign;
        s.rect(
            Wayfinding,
            at(0.123, 0.022, 0.065),
            along * 1.594,
            Vec3::Y * 0.19,
        );
        s.rect(
            Conduit,
            at(0., -0.132, 0.065),
            along * 1.824,
            Vec3::Y * 0.012,
        );
        s.rect(
            Call,
            at(-0.798, 0.022, 0.065),
            along * 0.195,
            Vec3::Y * 0.195,
        );
        s.rect(
            Tile,
            at(-0.798, 0.073, 0.067),
            along * 0.127,
            Vec3::Y * 0.026,
        );
        s.rect(
            Tile,
            at(-0.798, 0.004, 0.067),
            along * 0.027,
            Vec3::Y * 0.112,
        );
    }
}

// Glass lift landings bookend the paired cores. Their narrow side
// frames remain in the existing bench lane, outside passenger paths.
// https://commons.wikimedia.org/wiki/File:Elevators_on_the_platform_at_Yerba_Buena_Moscone_station,_November_2022.jpg
// https://commons.wikimedia.org/wiki/File:Platform_elevators_at_Union_Square_Market_Street_station,_November_2022.jpg
fn lift(s: &mut Section, back: f32, h: f32, vault: bool) {
    let x = back - 1.41;
    let width = 1.482;
    let roof = if vault { 7.32 } else { SLAB };
    let mid = x + width * 0.5;
    let y = (roof + h) * 0.5;
    s.block(Conduit, [back + 0.041, y, 0.], [0.062, roof - h, 2.57]);
    s.block(Conduit, [mid, h + 0.067, 0.], [width, 0.134, 2.574]);
    s.block(Steel, [mid, h + 2.464, 0.], [width, 0.442, 2.574]);
    s.block(Steel, [mid, roof - 0.184, 0.], [width, 0.368, 2.574]);
    s.rect(
        Wayfinding,
        Vec3::new(x - 0.004, h + 2.474, 0.),
        Vec3::Z * 2.25,
        Vec3::Y * 0.268,
    );
    for side in [-1., 1.] {
        let z = 1.258 * side;
        s.block(Steel, [x + 0.031, y, z], [0.062, roof - h, 0.064]);
        s.block(Conduit, [mid, y, z], [0.045, roof - h, 0.046]);
        s.rect(
            Bottle,
            Vec3::new(mid, y, z),
            Vec3::X * width * side,
            Vec3::Y * (roof - h),
        );
        for dy in [0.33, 1.148, 2.07, 3.066, 4.47] {
            s.block(
                Steel,
                [mid, h + dy, z + side * 0.032],
                [0.081, 0.056, 0.029],
            );
        }
        s.block(
            Steel,
            [x + 0.039, h + 1.19, 0.75 * side],
            [0.078, 2.118, 0.063],
        );
        s.block(
            Conduit,
            [x + 0.066, h + 1.19, 0.979 * side],
            [0.079, 2.112, 0.374],
        );
        s.rect(
            Bottle,
            Vec3::new(x + 0.09, h + 1.19, 0.366 * side),
            Vec3::Z * 0.715,
            Vec3::Y * 2.109,
        );
        s.block(
            Steel,
            [x + 0.093, h + 1.19, 0.017 * side],
            [0.042, 2.112, 0.028],
        );
        s.rect(
            Frost,
            Vec3::new(x + 0.064, h + 0.918, 0.364 * side),
            Vec3::Z * 0.687,
            Vec3::Y * 0.057,
        );
        s.block(Light, [mid, h + 2.21, 0.467 * side], [0.884, 0.066, 0.071]);
    }
    s.block(Dark, [x + 0.016, h + 1.269, 0.98], [0.022, 0.323, 0.154]);
    s.block(Amber, [x - 0.003, h + 1.275, 0.98], [0.016, 0.057, 0.057]);
    let top = roof - 0.368;
    let base = h + 2.685;
    s.rect(
        Bottle,
        Vec3::new(x + 0.035, (base + top) * 0.5, 0.),
        Vec3::Z * 2.461,
        Vec3::Y * (top - base),
    );
    s.block(Steel, [x + 0.036, base + 0.158, 0.], [0.069, 0.052, 2.462]);
    let start = s.0.vertices.len();
    bench(s, back - 1., h);
    for v in &mut s.0.vertices[start..] {
        v.pos[2] += 2.759;
    }
}

// The left-running platform frames have opposite local Z directions.
// For each half of the island the stairs rise towards its own outer
// sign marker. The inclined glazed side screens stand on steel shoes.
// https://commons.wikimedia.org/wiki/File:Stairs_from_platform_at_Chinatown_station,_November_2022.jpg
// https://commons.wikimedia.org/wiki/File:Looking_up_the_north_platform_escalators_at_Chinatown_station,_November_2022.jpg
fn stairs(s: &mut Section, back: f32, h: f32, direction: f32) {
    let x = back - 0.664;
    let w = 1.232;
    let steps = 21;
    let rise = 0.168;
    let run = 0.306;
    let length = steps as f32 * run;
    let bottom = -length * 0.5;
    let top = bottom + length;
    let level = h + steps as f32 * rise;
    let at = |x, y, z| Vec3::new(x, y, z * direction);
    for i in 0..steps {
        let z = bottom + i as f32 * run;
        let y = h + i as f32 * rise;
        s.rect(
            Conduit,
            at(x, y + rise * 0.5, z),
            Vec3::NEG_X * direction * w,
            Vec3::Y * rise,
        );
        s.rect(
            Steel,
            at(x, y + rise, z + 0.014),
            Vec3::Z * 0.028,
            Vec3::X * w,
        );
        s.rect(
            Tile,
            at(x, y + rise, z + (run + 0.028) * 0.5),
            Vec3::Z * (run - 0.028),
            Vec3::X * w,
        );
    }
    let landing = (top + 3.89) * 0.5;
    s.block(
        Conduit,
        at(x, (h + level) * 0.5, landing).to_array(),
        [w, level - h, 3.89 - top],
    );
    // Top landing turns behind a return rather than exposing the cut
    // edge of the model below the ceiling.
    s.block(
        Steel,
        at(x, (h + level) * 0.5, 3.92).to_array(),
        [w + 0.224, level - h, 0.06],
    );
    for side in [-1., 1.] {
        let edge = x + side * (w * 0.5 + 0.05);
        let across = Vec3::X * 0.095;
        let delta = at(0., level - h, length);
        let shift = Vec3::Y * 0.5;
        let a = at(edge, h, bottom);
        let b = at(edge, level, top);
        let mut face = [a, b, at(edge, h, top), at(edge, h, bottom + 0.134)];
        // Sides below the stringer taper towards the bottom landing.
        face[0].y += rise;
        face[1].y += rise;
        if side * direction < 0. {
            face.reverse();
        }
        s.face(Steel, face);
        for dy in [0.171, 1.019] {
            let p = (a + b) * 0.5 + Vec3::Y * dy;
            let cap = if dy < 0.5 { Steel } else { Dark };
            let up = Vec3::Y * 0.079;
            for q in [-1., 1.] {
                s.rect(cap, p + up * (q * 0.5), delta, across * (q * direction));
                s.rect(cap, p + across * (q * 0.5), up, delta * (q * direction));
            }
        }
        s.rect(
            Bottle,
            (a + b) * 0.5 + shift * 1.19,
            Vec3::Y * 0.804,
            delta * side * direction,
        );
        for (p, y) in [(bottom, h), (top, level)] {
            s.block(
                Steel,
                at(edge, y + 0.516, p).to_array(),
                [0.101, 1.032, 0.092],
            );
        }
        for i in 0..4 {
            let t = i as f32 / 4.;
            let u = bottom + t * length;
            let y = h + t * (level - h);
            s.block(
                Steel,
                at(edge, y + 0.186, u).to_array(),
                [0.113, 0.109, 0.105],
            );
        }
        s.block(
            Conduit,
            at(edge, level * 0.5 + h * 0.5, landing).to_array(),
            [0.101, level - h, 3.89 - top],
        );
    }
    // Backlit exit blade over the first step.
    for dx in [-0.7, 0.7] {
        s.block(
            Steel,
            at(x + dx, h + 1.539, bottom - 0.137).to_array(),
            [0.102, 3.078, 0.115],
        );
    }
    let y = h + 2.989;
    s.block(
        Steel,
        at(x, y, bottom - 0.137).to_array(),
        [1.30, 0.178, 0.11],
    );
    s.block(
        Exit,
        at(x, y, bottom - 0.202).to_array(),
        [0.448, 0.186, 0.021],
    );
    for (i, c) in "EXIT".chars().enumerate() {
        for (j, row) in super::glyph(c).into_iter().enumerate() {
            for k in 0..5 {
                if row & (16 >> k) == 0 {
                    continue;
                }
                let dx = (i as f32 * 6. + k as f32 - 11.) * 0.016;
                let dy = (3. - j as f32) * 0.019;
                s.rect(
                    Tile,
                    at(x - direction * dx, y + dy, bottom - 0.215),
                    Vec3::NEG_X * direction * 0.016,
                    Vec3::Y * 0.019,
                );
            }
        }
    }
}

pub(crate) fn board(vault: bool, index: i32) -> CookedBody {
    let mut s = Section::default();
    let [edge, h, width] = platform(false, false);
    let back = edge + width;
    wayfinding(&mut s, h, vault, back);
    if index == 0 {
        lift(&mut s, back, h, vault);
    } else {
        stairs(&mut s, back, h, index.signum() as f32);
    }
    s.finish(false, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_central_subway_keeps_the_island_open_and_the_wire_clear() {
        let [edge, h, width] = platform(false, false);
        let back = edge + width;
        for place in [Chinatown, UnionSquare, Moscone] {
            let b = hall(place);
            let holes = b
                .vertices
                .iter()
                .filter(|v| v.tag == Perforated as u32)
                .count();
            assert_eq!(holes, if place == Chinatown { 29 * 4 * 4 } else { 0 });
            assert!(b.triangles < 3000);
            for v in &b.vertices {
                let [x, y, z] = v.pos;
                assert!(z.abs() <= LENGTH * 0.5);
                if y > h + 0.001 && y < h + 2.3 {
                    assert!(x < edge, "no divider or posts across the island");
                }
                if x.abs() < 0.6 && y > 0.1 && y < 4.61 {
                    assert!(
                        matches!(v.tag,t if t==Steel as u32 || t==Dark as u32 || t==Oxide as u32)
                    );
                }
            }
        }
        for vault in [false, true] {
            for j in -1..=1 {
                let b = board(vault, j);
                assert!(b.triangles < 2000);
                assert!(b.min[2] >= -LENGTH * 0.5 && b.max[2] <= LENGTH * 0.5);
                assert!(b.max[0] <= back + 0.11, "keep the two cores separate");
                for v in &b.vertices {
                    if v.pos[1] < h + 2.3 {
                        assert!(v.pos[0] < edge || v.pos[0] > back - 1.55);
                    }
                }
            }
        }
    }
}
