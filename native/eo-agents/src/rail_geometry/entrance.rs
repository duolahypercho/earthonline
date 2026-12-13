//! Market Street entrance canopies. Local +Z runs down the well. The
//! installer stretches the 10 m open run to the mapped length. The glass
//! stands outside the existing coping, folded gates and bronze guard.
//!
//! https://www.bart.gov/about/planning/sfentrances
//! https://www.bart.gov/sites/default/files/2024-12/beale.main_.12.24.pdf
//! https://www.bart.gov/sites/default/files/images/basic_page/SFEntrance_0.jpg
//! The Powell prototype and the completed Montgomery canopies inform the
//! steel fascia, shallow curved liner, point-fixed glass and gate cabinet.
//! Profiles, lighting placement and overhangs are visual estimates.

use super::{CookedBody, Finish::*, Section};
use glam::Vec3;
use std::f32::consts::TAU;

const SIDE: f32 = 2.157;
const FRONT: f32 = 0.18;
const BACK: f32 = 10.52;
const EAVE: f32 = 2.692;
const DECK: f32 = 3.767;

fn underside(x: f32) -> f32 {
    3.418 + 0.177 * (x / EAVE).powi(2)
}

fn roof(s: &mut Section) {
    let front = -1.92;
    let back = BACK + 0.65;
    let run = back - front;
    let mid = (back + front) * 0.5;
    let top = DECK - 0.054;
    s.rect(Conduit, Vec3::new(0., DECK, mid), Vec3::Z * run, Vec3::X * (2. * EAVE));
    // A shallow transverse curve catches the light at the perimeter and
    // leaves room for the retracted gate drum above the passage.
    for i in -6..6 {
        let x = EAVE * (i as f32 / 6.);
        let r = EAVE * ((i + 1) as f32 / 6.);
        let a = Vec3::new(x, underside(x), front);
        let b = Vec3::new(r, underside(r), front);
        let d = Vec3::Z * run;
        s.face(Soffit, [a, b, b + d, a + d]);
        for (z, q) in [(front, -1.), (back, 1.)] {
            let c = Vec3::new(x, top, z);
            let e = Vec3::new(r, top, z);
            let mut p = [Vec3::new(x, a.y, z), Vec3::new(r, b.y, z), e, c];
            if q < 0. {
                p.reverse();
            }
            s.face(Dark, p);
            s.rect(Steel, (c + e) * 0.5 + Vec3::Y * 0.027, Vec3::X * (r - x) * q, Vec3::Y * 0.054);
        }
    }
    for sign in [-1., 1.] {
        let x = sign * EAVE;
        let low = underside(x);
        s.rect(
            Dark,
            Vec3::new(x, (low + top) * 0.5, mid),
            Vec3::NEG_Z * (run * sign),
            Vec3::Y * (top - low),
        );
        s.rect(Steel, Vec3::new(x, top + 0.027, mid), Vec3::NEG_Z * (run * sign), Vec3::Y * 0.054);
        let x = sign * 1.481;
        let y = underside(x);
        s.block(Conduit, [x, y - 0.013, mid], [0.092, 0.037, run - 0.38]);
        for j in 0..6 {
            let pitch = (run - 0.4) / 6.;
            s.rect(
                Light,
                Vec3::new(x, y - 0.033, front + 0.2 + (j as f32 + 0.5) * pitch),
                Vec3::X * 0.047,
                Vec3::Z * (pitch - 0.07),
            );
        }
    }
}

fn column(s: &mut Section, x: f32, z: f32) {
    // Round steel posts and larger collars where they meet the base shoe.
    for (bottom, top, radius, finish) in [
        (0., 0.167, 0.131, Conduit),
        (0.167, 0.213, 0.131, Rail),
        (0.213, underside(x) + 0.02, 0.106, Steel),
    ] {
        let point = |i: usize, y| {
            let theta = i as f32 * TAU / 12.;
            Vec3::new(x + radius * theta.cos(), y, z + radius * theta.sin())
        };
        for i in 0..12 {
            s.face(finish, [point(i, bottom), point(i, top), point(i + 1, top), point(i + 1, bottom)]);
        }
    }
}

fn glazing(s: &mut Section, start: Vec3, end: Vec3, count: usize) {
    let span = end - start;
    let normal = span.cross(Vec3::Y).normalize();
    let step = span / count as f32;
    let sill = 0.217;
    let head = 3.362;
    let mid = (start + end) * 0.5;
    let axis = span.abs();
    for (y, h, w, finish) in [
        (0.083, 0.166, 0.122, Conduit),
        (0.192, 0.052, 0.132, Steel),
        (head + 0.022, 0.052, 0.106, Steel),
    ] {
        s.block(finish, (mid + Vec3::Y * y).to_array(), (axis + normal.abs() * w + Vec3::Y * h).to_array());
    }
    for i in 0..count {
        let center = start + (i as f32 + 0.5) * step;
        s.rect(
            Bottle,
            center + Vec3::Y * ((sill + head) * 0.5),
            step - step.normalize() * 0.013,
            Vec3::Y * (head - sill),
        );
        // The sightline stripe and the denser edge of each laminated
        // sheet remain visible in a clear view through the enclosure.
        for sign in [-1., 1.] {
            s.rect(
                Patina,
                center + Vec3::Y * 1.436 + normal * (0.003 * sign),
                step * (0.945 * sign),
                Vec3::Y * 0.014,
            );
        }
        if i == 0 {
            continue;
        }
        let edge = start + i as f32 * step;
        s.block(Patina, (edge + Vec3::Y * ((head + sill) * 0.5)).to_array(), [0.017, head - sill, 0.017]);
        for y in [0.372, 3.193] {
            s.block(
                Steel,
                (edge + Vec3::Y * y).to_array(),
                (step.normalize().abs() * 0.117 + Vec3::Y * 0.063 + normal.abs() * 0.046).to_array(),
            );
        }
    }
}

fn cabinet(s: &mut Section) {
    // Offset outboard to clear the existing 200 mm gate post.
    let x = SIDE + 0.109;
    let z = -0.259;
    let forward = Vec3::NEG_Z;
    s.block(Conduit, [x, 0.071, FRONT], [0.579, 0.142, 0.851]);
    s.block(Steel, [x, 1.375, FRONT], [0.551, 2.51, 0.876]);
    s.block(Rail, [x, 2.641, FRONT], [0.555, 0.022, 0.88]);
    let plate = |u: f32, y: f32, d: f32| Vec3::new(x - u, y, z - d);
    s.rect(Wayfinding, plate(0., 0.999, 0.003), Vec3::NEG_Y * 1.444, Vec3::NEG_X * 0.174);
    // Paired BART letterforms over the continuous red Muni ribbon.
    s.rect(Soffit, plate(0., 2.218, 0.005), Vec3::NEG_X * 0.42, Vec3::Y * 0.319);
    for sign in [-1., 1.] {
        let ink = if sign < 0. { Dark } else { Band };
        let pos = |i: usize, r: f32| {
            let a = i as f32 * TAU / 16.;
            plate(sign * 0.083 + r * a.cos(), 2.176 + r * a.sin(), 0.011 + 0.001 * sign)
        };
        for i in 0..16 {
            s.face(ink, [pos(i, 0.097), pos(i + 1, 0.097), pos(i + 1, 0.053), pos(i, 0.053)]);
        }
        let h = if sign < 0. { 0.272 } else { 0.191 };
        s.rect(ink, plate(sign * 0.159, 2.08 + h * 0.5, 0.015), Vec3::NEG_X * 0.051, Vec3::Y * h);
    }
    for i in 0..5 {
        let u = i as f32 * 0.078 - 0.195;
        for (a, b) in [
            ((u, 1.813), (u, 1.969)),
            ((u, 1.969), (u + 0.02, 1.978)),
            ((u + 0.02, 1.978), (u + 0.059, 1.819)),
            ((u + 0.059, 1.819), (u + 0.078, 1.813)),
        ] {
            let d = plate(b.0, b.1, 0.) - plate(a.0, a.1, 0.);
            let mid = (plate(a.0, a.1, 0.009) + plate(b.0, b.1, 0.009)) * 0.5;
            s.rect(Call, mid, d, forward.cross(d).normalize() * 0.017);
        }
    }
    s.rect(Call, plate(0.195, 1.891, 0.009), Vec3::NEG_X * 0.017, Vec3::Y * 0.156);
    for side in [-1., 1.] {
        let p = Vec3::new(x + 0.279 * side, 0.63, FRONT);
        s.rect(Conduit, p, Vec3::NEG_Z * 0.579 * side, Vec3::Y * 0.754);
        s.rect(Steel, p + Vec3::X * (0.004 * side), Vec3::NEG_Z * 0.563 * side, Vec3::Y * 0.736);
        s.rect(
            Dark,
            p + Vec3::new(0.007 * side, 0.271, -0.176),
            Vec3::NEG_Z * 0.087 * side,
            Vec3::Y * 0.018,
        );
    }
}

pub(crate) fn canopy() -> CookedBody {
    let mut s = Section::default();
    roof(&mut s);
    for side in [-1., 1.] {
        let x = side * SIDE;
        for z in [FRONT, BACK] {
            column(&mut s, x, z);
        }
        let from = Vec3::new(x, 0., FRONT + if side > 0. { 0.437 } else { 0.086 });
        let to = Vec3::new(x, 0., BACK - 0.084);
        glazing(&mut s, from, to, 7);
    }
    glazing(&mut s, Vec3::new(-SIDE + 0.084, 0., BACK), Vec3::new(SIDE - 0.084, 0., BACK), 3);
    cabinet(&mut s);
    for x in [-1.123, 1.123] {
        s.block(Steel, [x, 3.258, FRONT], [0.041, 0.471, 0.052]);
    }
    s.block(Dark, [0., 2.863, FRONT], [2.749, 0.401, 0.153]);
    s.block(Rail, [0., 2.657, FRONT], [2.749, 0.011, 0.158]);
    for side in [-1., 1.] {
        let p = Vec3::new(0., 2.867, FRONT + 0.079 * side);
        s.rect(Wayfinding, p, Vec3::X * 2.636 * side, Vec3::Y * 0.311);
        s.rect(Band, p - Vec3::Y * 0.177, Vec3::X * 2.636 * side, Vec3::Y * 0.021);
        s.rect(Amber, p + Vec3::new(1.345 * side, 0.151, 0.), Vec3::X * 0.016 * side, Vec3::Y * 0.016);
    }
    s.finish(true, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_entrance_canopy_preserves_the_open_well_and_gate_headroom() {
        let m = canopy();
        let mut glass = 0;
        for tri in m.opaque.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| m.vertices[tri[i] as usize]);
            let [p, q, r] = [a, b, c].map(|v| Vec3::from(v.pos));
            let n = Vec3::new(a.normal[0] as f32, a.normal[1] as f32, a.normal[2] as f32);
            assert!((q - p).cross(r - p).dot(n) > 0.);
            let lo = p.min(q).min(r);
            let hi = p.max(q).max(r);
            assert!(lo.x > 1.95 || hi.x < -1.95 || lo.z > 10.4 || lo.y > 2.59);
            if a.tag == Bottle as u32 {
                glass += 1;
            }
        }
        assert_eq!(glass, 2 * (7 + 7 + 3));
        assert!(m.min[2] < 0. && m.max[2] > 10.);
    }
}
