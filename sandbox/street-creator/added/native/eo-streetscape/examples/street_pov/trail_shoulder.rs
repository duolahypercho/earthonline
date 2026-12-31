//! Join the upper cut and lower fill of an unpaved path to the terrain
//! before cliff limiting. Never change a road, a path or a buried grid node.
use super::{GlbMeshBucket, SurfaceTag};
use eo_streetscape::geom2d::project_point_to_segment;
use std::collections::BTreeMap;

pub(super) struct Grid<'a> {
    pub dim: usize,
    pub step_m: f64,
    pub datum: f64,
    pub y: &'a mut [f64],
    pub occupied: &'a [bool],
}

fn meet(old: f64, pavement: f64, distance: f64) -> f64 {
    // Match the exposed 12 mm pavement edge in lot_grade::cut_cell.
    // A 1:2 soil bank is the upper envelope. Do not blend across levels.
    if (old - pavement).abs() > 1. || distance > 1. {
        return old;
    }
    let rim = pavement - 0.012;
    old.clamp(rim - 0.5 * distance, rim + 0.5 * distance)
}

pub(super) fn fit(
    grid: Grid<'_>,
    source: &BTreeMap<&str, BTreeMap<&str, Vec<usize>>>,
    street: &BTreeMap<SurfaceTag, GlbMeshBucket>,
    halo: &BTreeMap<SurfaceTag, GlbMeshBucket>,
) {
    let mut nearest = BTreeMap::<usize, (f64, f64)>::new();
    let mid = (grid.dim / 2) as f64;
    let coord = |v: f32| (mid + v as f64 / grid.step_m).round() as i32;
    let to_local = |k: i32| (k as f64 - mid) * grid.step_m;
    for (name, buckets) in [("street_sidewalk", street), ("halo_sidewalk", halo)] {
        let Some(parts) = source.get(name) else {
            continue;
        };
        let Some(mesh) = buckets.get(&SurfaceTag::Sidewalk) else {
            continue;
        };
        for kind in ["compacted", "gravel"] {
            let Some(faces) = parts.get(kind) else {
                continue;
            };
            for &ti in faces {
                let tri = [0, 1, 2].map(|i| mesh.positions[mesh.indices[ti * 3 + i] as usize]);
                for j in 0..3 {
                    let a = tri[j];
                    let b = tri[(j + 1) % 3];
                    let x0 = coord(a[0].min(b[0])) - 1;
                    let x1 = coord(a[0].max(b[0])) + 1;
                    let z0 = coord(a[2].min(b[2])) - 1;
                    let z1 = coord(a[2].max(b[2])) + 1;
                    for row in z0.max(0)..=z1.min(grid.dim as i32 - 1) {
                        for col in x0.max(0)..=x1.min(grid.dim as i32 - 1) {
                            let idx = row as usize * grid.dim + col as usize;
                            if grid.occupied[idx] {
                                continue;
                            }
                            let p = [to_local(col), to_local(row)];
                            let (_, t, d) = project_point_to_segment(
                                p,
                                [a[0] as f64, a[2] as f64],
                                [b[0] as f64, b[2] as f64],
                            );
                            if d > 1. || nearest.get(&idx).is_some_and(|&(prev, _)| prev <= d) {
                                continue;
                            }
                            let y = grid.datum + a[1] as f64 + t * (b[1] - a[1]) as f64;
                            if (grid.y[idx] - y).abs() <= 1. {
                                nearest.insert(idx, (d, y));
                            }
                        }
                    }
                }
            }
        }
    }
    for (idx, (d, z)) in nearest {
        grid.y[idx] = meet(grid.y[idx], z, d);
    }
}

#[test]
fn two_sided_trail_earthwork_keeps_other_levels_and_gentle_ground() {
    for old in [9.82, 10.18] {
        assert!((meet(old, 10., 0.02) - 10.).abs() <= 0.022001);
    }
    assert_eq!(meet(10.11, 10., 0.40), 10.11);
    assert_eq!(meet(7.5, 10., 0.02), 7.5);
    assert_eq!(meet(10.8, 10., 1.2), 10.8);
}
