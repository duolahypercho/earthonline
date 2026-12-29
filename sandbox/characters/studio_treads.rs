// SPDX-License-Identifier: Apache-2.0
//! A visible, world-fixed section of the studio's analytic walking surface.
//! The same indexed geometry receives lighting, depth and shadow passes.
use super::Take;
use anyhow::{Result, ensure};
use eo_render::scene::{GpuObject, ObjectKind, Scene, Vertex, rgba};
use glam::Vec3;

const HALF_WIDTH: f32 = 0.8;
use super::RUN;
const TOP: u32 = rgba(142, 145, 148);
const RISER: u32 = rgba(100, 104, 108);
const SIDE: u32 = rgba(82, 87, 92);
const NOSE: u32 = rgba(192, 195, 198);
const MARK: u32 = rgba(92, 98, 104);

// A strip runs between two (z, y) stations. Walking toward +Z gives an
// up-facing tread. A positive rise with no run faces back toward -Z.
fn strip(stage: &mut Scene, a: [f32; 2], b: [f32; 2], color: u32) {
    if a == b {
        return;
    }
    let [z0, y0] = a;
    let [z1, y1] = b;
    let w = HALF_WIDTH;
    let normal = Vec3::new(0., z1 - z0, y0 - y1).normalize();
    quad(
        stage,
        [[-w, y0, z0], [-w, y1, z1], [w, y1, z1], [w, y0, z0]],
        normal,
        color,
    );
    if z0 == z1 {
        return;
    }
    let base = stage.world_min[1];
    let side = if color == MARK { RISER } else { SIDE };
    quad(
        stage,
        [[-w, base, z0], [-w, base, z1], [-w, y1, z1], [-w, y0, z0]],
        -Vec3::X,
        side,
    );
    quad(
        stage,
        [[w, base, z1], [w, base, z0], [w, y0, z0], [w, y1, z1]],
        Vec3::X,
        side,
    );
}

fn quad(stage: &mut Scene, points: [[f32; 3]; 4], n: Vec3, color: u32) {
    let normal = eo_assets::glb::pack_normal(n);
    let first = stage.vertices.len() as u32;
    stage
        .vertices
        .extend(points.map(|pos| Vertex { pos, normal, color }));
    stage.indices.extend([0, 1, 2, 2, 3, 0].map(|i| first + i));
}

/// Call once on stage::scene(false), before constructing the renderer.
/// The actor's mark is z=0 at tick zero, including for downhill travel.
pub(super) fn install(stage: &mut Scene, take: &Take, travel_end_m: f64) -> Result<()> {
    ensure!(
        stage.objects.len() == 1
            && stage.vertices.len() == 54
            && stage.indices.len() == 156
            && stage.indices.starts_with(&[0, 1, 2, 2, 1, 3]),
        "expected a fresh neutral sweep without an awning"
    );
    ensure!(
        (0.0..=15. * 3.6).contains(&travel_end_m)
            && take.grade.abs() <= 0.35
            && take.step.abs() <= 0.2
            && take.grade * take.step == 0.,
        "invalid walking surface or travel"
    );

    // Keep room for the swing foot at either end. Sample stair heights at
    // tread centres, never on a floating-point half-step boundary.
    let stairs = take.step != 0.;
    let pitch = if stairs { RUN } else { 0.5 };
    let pad = (1.5 / pitch).ceil() as i32;
    let first = -pad;
    let last = (travel_end_m / pitch).ceil() as i32 + pad;
    let z0 = (f64::from(first) - 0.5) * pitch;
    let z1 = (f64::from(last) + 0.5) * pitch;
    let y0 = take.ground(if stairs { f64::from(first) * pitch } else { z0 }) as f32;
    let y1 = take.ground(if stairs { f64::from(last) * pitch } else { z1 }) as f32;

    // Retain the curved sweep below the deck. A single object and material
    // keep the same native shadow and reflection paths as the neutral stage.
    let extrema = take.profile_mm.iter().map(|&mm| f32::from(mm) / 1000.)
        .fold((y0.min(y1), y0.max(y1)), |(lo, hi), y| (lo.min(y), hi.max(y)));
    let base = extrema.0 - 0.25;
    let high = stage.world_max[1] + extrema.1;
    let front = stage.world_max[2].max(z1 as f32 + 2.);
    for v in &mut stage.vertices {
        v.pos[1] = if v.pos[1] == stage.world_max[1] {
            high
        } else {
            v.pos[1] + base
        };
        if v.pos[2] == stage.world_max[2] {
            v.pos[2] = front;
        }
    }
    stage.world_min[1] = base;
    stage.world_max[1] = high;
    stage.world_max[2] = front;

    strip(stage, [z0 as f32, base], [z0 as f32, y0], RISER);
    for k in first..=last {
        let center = f64::from(k) * pitch;
        let a = (f64::from(k) - 0.5) * pitch;
        let b = (f64::from(k) + 0.5) * pitch;
        if stairs {
            let y = take.ground(center) as f32;
            if k != first {
                let previous = take.ground(f64::from(k - 1) * pitch) as f32;
                strip(stage, [a as f32, previous], [a as f32, y], RISER);
            }
            // Mark the exposed high edge with a flush 20 mm band.
            let up = take.step > 0.;
            let edge_z = if up { a + 0.02 } else { b - 0.02 };
            let edge = [edge_z as f32, y];
            strip(stage, [a as f32, y], edge, if up { NOSE } else { TOP });
            strip(stage, edge, [b as f32, y], if up { TOP } else { NOSE });
        } else {
            let at = |z| [z as f32, take.ground(z) as f32];
            let left = at(center - 1. / 128.);
            let right = at(center + 1. / 128.);
            strip(stage, at(a), left, TOP);
            // The centre and the two ends coincide with 250 mm knots.
            strip(stage, left, at(center), MARK);
            strip(stage, at(center), right, MARK);
            strip(stage, right, at(b), TOP);
        }
    }
    strip(stage, [z1 as f32, y1], [z1 as f32, base], RISER);
    stage.objects[0] = GpuObject::new(
        ObjectKind::Landmark,
        stage.world_min,
        stage.world_max,
        0,
        u32::try_from(stage.indices.len())?,
        0,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walking_faces_match_the_solver_and_face_outward() {
        for (grade, step) in [(0., 0.), (0.12, 0.), (-0.12, 0.), (0., 0.15), (0., -0.15)] {
            let take = Take {
                grade,
                step,
                ..Default::default()
            };
            let mut stage = super::super::super::stage::scene(false);
            let start = stage.indices.len();
            install(&mut stage, &take, 13.).unwrap();
            let object = stage.objects[0];
            assert_eq!(object.index_count as usize, stage.indices.len());
            for v in &stage.vertices {
                for i in 0..3 {
                    assert!((object.min[i]..=object.max[i]).contains(&v.pos[i]));
                }
            }
            let mut marks = 0;
            let mut risers = 0;
            for tri in stage.indices[start..].chunks_exact(3) {
                let [a, b, c] =
                    [0, 1, 2].map(|i| Vec3::from_array(stage.vertices[tri[i] as usize].pos));
                let n = (b - a).cross(c - a).normalize();
                let p = (a + b + c) / 3.;
                assert!(n.is_finite());
                if n.y.abs() > 0.5 {
                    assert!(n.y > 0.);
                    assert!((f64::from(p.y) - take.ground(f64::from(p.z))).abs() < 1e-5);
                    if matches!(stage.vertices[tri[0] as usize].color, MARK | NOSE) {
                        marks += 1;
                    }
                } else if n.z.abs() > 0.5 && (0.0..13.).contains(&p.z) {
                    assert!(f64::from(n.z) * step < 0.);
                    let z = f64::from(p.z);
                    assert_ne!(take.ground(z - 1e-5), take.ground(z + 1e-5));
                    risers += 1;
                }
            }
            assert!(marks > 0);
            assert_eq!(risers > 0, step != 0.);
        }
    }
}
