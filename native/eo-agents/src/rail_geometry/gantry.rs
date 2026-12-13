//! Twin-track catenary support at 4th & King. The origin is the centre
//! of the island at rail level. Only the cross-track axis scales on site.
//! Caltrain gives a 30–50 ft pole range. Use the low end at this terminal.
//! https://www.caltrain.com/projects/electrification/construction
//! https://commons.wikimedia.org/wiki/File:Stadler_KISS_trainsets_in_SF_4th_St_station_(August_2024).jpg
//! https://commons.wikimedia.org/wiki/File:Caltrain_KISS_leaving_Millbrae_station,_August_2024.jpg
//! The striped foot, galvanized crossbeam, droppers and articulated arms
//! follow those views. The profile and braces are visual approximations.

use super::{CookedBody, Finish::*, Section, platform};
use glam::Vec3;

pub const HALF_SPAN: f32 = 3.85;
const HEIGHT: f32 = 30. * 0.3048;
const BEAM: f32 = 7.63;
const TIP: f32 = HALF_SPAN + 0.33;
// Top surfaces of the two longitudinal runs in rail_geometry::track.
const CONTACT: f32 = 5.59 + 0.018;
const MESSENGER: f32 = 5.59 + 0.31 + 0.0095;

fn mast(s: &mut Section, h: f32) {
    // Concrete plinth, anchor plate, exposed nuts and a striped guard.
    // A narrow shoe fits between the two rows of benches.
    s.block(Concrete, [0., h + 0.084, 0.], [0.37, 0.168, 0.42]);
    s.block(Conduit, [0., h + 0.187, 0.], [0.35, 0.038, 0.39]);
    for x in [-0.143, 0.143] {
        for z in [-0.16, 0.16] {
            s.block(Oxide, [x, h + 0.229, z], [0.038, 0.046, 0.038]);
        }
    }
    s.block(Dark, [0., h + 0.756, 0.], [0.23, 1.1, 0.248]);
    for i in 0..5 {
        let y = h + 0.32 + i as f32 * 0.22;
        for side in [-1., 1.] {
            s.rect(
                Warning,
                Vec3::new(0., y, 0.126 * side),
                Vec3::X * side * 0.23,
                Vec3::Y * 0.095,
            );
            s.rect(
                Warning,
                Vec3::new(0.117 * side, y, 0.),
                Vec3::NEG_Z * side * 0.248,
                Vec3::Y * 0.095,
            );
        }
    }
    // The two shed fascias meet here. Separate shoes bear on the
    // underside and over the raised roof seams, clear of both gutters.
    let underside = h + 3.112;
    let ridge = h + 3.402;
    let foot = h + 1.306;
    let top = h + HEIGHT;
    for (low, high) in [(foot, underside), (ridge, top)] {
        s.block(
            Steel,
            [0., (low + high) * 0.5, 0.],
            [0.194, high - low, 0.212],
        );
    }
    s.block(Conduit, [0., underside - 0.026, 0.], [0.32, 0.052, 0.4]);
    s.block(Conduit, [0., ridge + 0.034, 0.], [0.37, 0.068, 0.46]);
    s.block(Steel, [0., ridge + 0.10, 0.], [0.263, 0.064, 0.28]);
    s.block(Soffit, [0., top + 0.013, 0.], [0.216, 0.026, 0.235]);
}

fn beam(s: &mut Section) {
    // Thin web with paired lattice stiffeners inside the flange edges.
    // Keep the shallow continuous silhouette of the terminal portals.
    for side in [-1., 1.] {
        let x = side * (TIP + 0.11) * 0.5;
        let span = TIP - 0.11;
        s.block(Conduit, [x, BEAM, 0.], [span, 0.232, 0.07]);
        for dy in [-0.135, 0.135] {
            s.block(Steel, [x, BEAM + dy, 0.], [span, 0.038, 0.202]);
        }
        for z in [-0.061, 0.061] {
            let joint = |i: usize| {
                let along = 0.11 + span * (i as f32 / 8.);
                Vec3::new(
                    side * along,
                    BEAM + if i % 2 == 0 { -0.118 } else { 0.118 },
                    z,
                )
            };
            for i in 0..8 {
                s.brace(Steel, joint(i), joint(i + 1), 0.036, 0.049);
            }
        }
        s.block(
            Conduit,
            [side * (TIP + 0.014), BEAM, 0.],
            [0.028, 0.338, 0.219],
        );
        for z in [-0.129, 0.129] {
            for dy in [-0.12, 0.12] {
                s.block(Conduit, [side * 0.071, BEAM + dy, z], [0.036, 0.036, 0.022]);
            }
        }
    }
    s.block(Steel, [0., BEAM, 0.], [0.22, 0.406, 0.236]);
}

// A ribbed insulator interrupts each steel tube. The two end fittings
// follow the actual inclination of the arm.
fn arm(s: &mut Section, a: Vec3, b: Vec3) {
    let axis = (b - a).normalize();
    s.brace(Steel, a, b, 0.032, 0.032);
    let joint = a + axis * 0.46;
    s.brace(
        Conduit,
        joint - axis * 0.203,
        joint + axis * 0.203,
        0.052,
        0.052,
    );
    for i in -3..=3 {
        let at = joint + axis * (i as f32 * 0.055);
        s.brace(Dark, at - axis * 0.012, at + axis * 0.012, 0.098, 0.098);
    }
}

fn suspension(s: &mut Section, side: f32) {
    let x = side * (HALF_SPAN - 1.66);
    let wire = side * HALF_SPAN;
    let low = 5.97;
    let high = BEAM - 0.154;
    s.block(
        Conduit,
        [x, (high + low) * 0.5, 0.],
        [0.085, high - low, 0.082],
    );
    s.block(Steel, [x, high - 0.042, 0.], [0.21, 0.084, 0.182]);
    for y in [6.08, 6.92] {
        s.block(Steel, [x, y, 0.], [0.139, 0.089, 0.142]);
    }
    let contact = Vec3::new(wire, CONTACT + 0.021, 0.);
    let upper = Vec3::new(wire, MESSENGER + 0.025, 0.);
    let elbow = Vec3::new(wire - side * 0.48, 5.81, 0.);
    let mount = Vec3::new(x, 6.92, 0.);
    s.brace(
        Conduit,
        mount,
        Vec3::new(x - side * 0.53, high, 0.),
        0.044,
        0.046,
    );
    arm(s, mount, upper);
    arm(s, Vec3::new(x, 6.08, 0.), elbow);
    s.block(Conduit, elbow.to_array(), [0.081, 0.067, 0.073]);
    s.brace(Steel, elbow, contact, 0.021, 0.026);
    s.brace(Conduit, elbow, mount.lerp(upper, 0.71), 0.015, 0.015);
    // Both clamps meet their wire from above. Nothing projects down
    // into the swept pantograph path under the contact wire.
    s.block(Oxide, contact.to_array(), [0.062, 0.042, 0.118]);
    s.block(Conduit, upper.to_array(), [0.087, 0.05, 0.146]);
}

pub fn caltrain() -> CookedBody {
    let mut s = Section::default();
    mast(&mut s, platform(false, true)[1]);
    beam(&mut s);
    for side in [-1., 1.] {
        suspension(&mut s, side);
    }
    s.finish(false, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_caltrain_gantry_seats_on_the_island_and_meets_both_wires() {
        let body = caltrain();
        let h = platform(false, true)[1];
        assert!((body.min[1] - h).abs() < 1e-5);
        assert!(body.triangles < 1400);
        for v in &body.vertices {
            let [x, y, _] = v.pos;
            if y < CONTACT - 1e-5 {
                assert!(x.abs() < 0.2, "keep both tracks and passenger paths clear");
            }
            assert!(
                y <= h + 3.112 + 1e-5 || y >= h + 3.402 - 1e-5,
                "keep the shed roof clear"
            );
        }
        for side in [-1., 1.] {
            for y in [CONTACT, MESSENGER] {
                let seated = body.vertices.chunks_exact(4).any(|quad| {
                    let center = (Vec3::from(quad[0].pos) + Vec3::from(quad[2].pos)) * 0.5;
                    quad[0].normal[1] < 0
                        && (center.x - side * HALF_SPAN).abs() < 1e-5
                        && (center.y - y).abs() < 1e-5
                });
                assert!(seated);
            }
        }
    }
}
