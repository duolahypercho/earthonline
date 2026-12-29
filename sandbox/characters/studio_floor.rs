// SPDX-License-Identifier: Apache-2.0
//! A half-metre scale on the native sweep for travelling shots.
use anyhow::{Result, ensure};
use eo_render::scene::{GpuObject, ObjectKind, Scene, Vertex, rgba};

// Both edges of every 15.625 mm stripe are exact in f32. Adjacent quads
// share positions but have independent colours, including at crossings.
fn cuts(lo: f32, hi: f32) -> Vec<f32> {
    const HALF: f32 = 1. / 128.;
    let mut edges = vec![lo];
    let mut center = lo + 0.5;
    while center < hi {
        edges.extend([center - HALF, center + HALF]);
        center += 0.5;
    }
    edges.push(hi);
    edges
}

pub fn grid(stage: &mut Scene) -> Result<()> {
    let floor = Vertex {
        pos: [0.; 3],
        normal: eo_assets::glb::pack_normal(glam::Vec3::Y),
        color: rgba(128, 130, 132),
    };
    let corners = [
        [-16., 0., 12.],
        [26., 0., 12.],
        [-16., 0., -2.],
        [26., 0., -2.],
    ];
    let object = GpuObject::new(
        ObjectKind::Landmark,
        stage.world_min,
        stage.world_max,
        0,
        u32::try_from(stage.indices.len())?,
        0,
    );
    ensure!(
        stage.world_min == [-16., 0., -3.]
            && stage.world_max == [26., 7., 12.]
            && matches!(
                (stage.vertices.len(), stage.indices.len()),
                (54, 156) | (58, 168)
            )
            && stage.objects.as_slice() == [object]
            && stage
                .vertices
                .starts_with(&corners.map(|pos| Vertex { pos, ..floor }))
            && stage.indices.starts_with(&[0, 1, 2, 2, 1, 3]),
        "expected the unmodified neutral sweep floor"
    );

    let xs = cuts(corners[0][0], corners[1][0]);
    let zs = cuts(corners[2][2], corners[0][2]);
    let quads = (xs.len() - 1) * (zs.len() - 2);
    stage.vertices.reserve(xs.len() + 4 * quads);
    stage.indices.reserve(3 * xs.len() + 6 * quads);
    // Replace only the floor triangles. Keep the original object's shadow
    // and material settings, bounds, curved backdrop and optional awning.
    stage.indices.drain(..6);
    // End the lines at the last cross stripe. The narrow neutral margin
    // shares the bend's entire edge (2,3) so it cannot crack under motion.
    let base = stage.vertices.len() as u32;
    for &x in &xs {
        stage.vertices.push(Vertex {
            pos: [x, 0., zs[1]],
            ..floor
        });
    }
    let end = base + xs.len() as u32 - 1;
    for i in base..end {
        stage.indices.extend([i, i + 1, 2]);
    }
    stage.indices.extend([2, end, 3]);

    for (row, z) in zs.windows(2).enumerate().skip(1) {
        for (col, x) in xs.windows(2).enumerate() {
            let color = if row % 2 == 1 || col % 2 == 1 {
                rgba(110, 112, 114)
            } else {
                floor.color
            };
            let a = stage.vertices.len() as u32;
            for (x, z) in [(x[0], z[1]), (x[1], z[1]), (x[0], z[0]), (x[1], z[0])] {
                stage.vertices.push(Vertex {
                    pos: [x, 0., z],
                    color,
                    ..floor
                });
            }
            stage.indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
    stage.objects[0].index_count = stage.indices.len() as u32;
    Ok(())
}
