//! Precast sign foundations on raised traffic islands. The pad is an
//! inferred construction detail. The source of a pole stays in the inventory.
use super::{P2, SpatialTriGrid, SurfaceTag, sign_support_surface};
use anyhow::{Result, ensure};
use eo_streetscape::mesh::WalkExtension;
use std::f64::consts::TAU;

// The narrow bedding joint follows the grade. A flat bearing surface
// keeps the socket plumb. The concrete apron uses the pedestrian paving
// mesh, so terrain, native and camera builds all get the same vertices.
pub(super) fn island_base(
    extension: &mut WalkExtension,
    street: &SpatialTriGrid,
    at: P2,
    plates: &[serde_json::Value],
    paired_island: bool,
) -> Result<()> {
    let Some((height, SurfaceTag::Median)) = street.raycast_down(at[0], at[1], 80.0) else {
        return Ok(());
    };
    ensure!(
        sign_support_surface(SurfaceTag::Median, plates) || paired_island,
        "Not an island fixture"
    );
    extension.precast_from.get_or_insert(extension.triangles.len());
    extension.triangles.extend(base(at, height, |x, y| {
        match street.raycast_down(x, y, height + 1.) {
            Some((h, SurfaceTag::Median)) => Some(h),
            _ => None,
        }
    })?);
    Ok(())
}

fn base(
    [x, y]: P2,
    height: f64,
    sample: impl Fn(f64, f64) -> Option<f64>,
) -> Result<Vec<[[f64; 3]; 3]>> {
    const N: usize = 24;
    const EXTENT: f64 = 0.42;
    let mut z = height;
    let mut bed = Vec::with_capacity(N);
    let mut outer = Vec::with_capacity(N);
    for i in 0..N {
        let (dy, dx) = (TAU * i as f64 / N as f64).sin_cos();
        for radius in [0.12, 0.24, 0.36, EXTENT] {
            let Some(h) = sample(x + radius * dx, y + radius * dy) else {
                anyhow::bail!("Island footing extends off the raised surface at {x}, {y}");
            };
            ensure!(
                (h - height).abs() <= 0.05,
                "Island discontinuity under footing"
            );
            z = z.max(h);
            let pt = [x + radius * dx, y + radius * dy, h];
            if radius == 0.36 {
                bed.push(pt);
            } else if radius == EXTENT {
                outer.push(pt);
            }
        }
    }
    let cap = z + 0.018;
    // On a slope, a fixed chamfer leaves a near-vertical downhill rim.
    // Keep a 0.60 m level bearing disk and use the rest of the verified
    // island footprint for the sloped return. Inscribe the bearing disk
    // inside the polygon, including at the midpoints of its edges.
    let rise = cap - bed.iter().map(|p| p[2]).fold(height, f64::min);
    let radius = if rise > 0.053 {
        bed = outer;
        EXTENT
    } else {
        0.36
    };
    let bearing = if rise < 0.035 {
        0.322
    } else {
        0.301 / (std::f64::consts::PI / N as f64).cos()
    };
    let bevel = radius - bearing;
    let lowest = bed.iter().map(|p| p[2]).fold(height, f64::min);
    ensure!(cap - lowest < bevel, "Insufficient room for island return");
    let top = |i: usize| {
        let [a, b, _] = bed[i];
        [
            x + (a - x) * bearing / radius,
            y + (b - y) * bearing / radius,
            cap,
        ]
    };
    let mut tris = Vec::with_capacity(3 * N);
    for i in 0..N {
        let j = (i + 1) % N;
        // Never bridge a seam or bury the outer ring in a steeper slope.
        let mid = [0, 1, 2].map(|k| (bed[i][k] + bed[j][k]) * 0.5);
        ensure!(
            sample(mid[0], mid[1]).is_some_and(|h| (h - mid[2]).abs() <= 0.001),
            "Uneven joint at island base"
        );
        tris.push([[x, y, cap], top(i), top(j)]);
        tris.push([top(i), bed[i], bed[j]]);
        tris.push([top(i), bed[j], top(j)]);
    }
    Ok(tris)
}

#[test]
fn island_footing_sits_level_on_grade_without_extending_into_lanes() {
    let at = [2., 1.];
    let deck = |x: f64, y: f64| 4. + (x - 2.) * 0.04 + (y - 1.) * 0.01;
    let tris = base(at, 4., |x, y| Some(deck(x, y))).unwrap();
    for triangle in tris.chunks_exact(3) {
        let cap = &triangle[0];
        for [x, y, z] in *cap {
            assert!(z > deck(x, y) && (z - cap[0][2]).abs() < 1e-8);
        }
        let [x, y, z] = triangle[1][1];
        assert!((z - deck(x, y)).abs() < 1e-8);
        for &[a, b, c] in triangle {
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(area.is_finite() && area > 1e-7);
        }
    }
    assert!(base(at, 4., |x, y| (x < 2.3).then(|| deck(x, y))).is_err());
}

#[test]
fn uphill_socket_has_a_supported_cap_and_a_continuous_bed() {
    let deck = |x: f64, y: f64| 4.5 + 0.11 * x - 0.02 * y;
    let pieces = base([0., 0.], 4.5, |x, y| Some(deck(x, y))).unwrap();
    for section in pieces.chunks_exact(3) {
        let socket = section[0];
        for [x, y, h] in socket {
            assert!((h - socket[0][2]).abs() < 1e-8 && h > deck(x, y));
        }
        let [x, y, _] = socket[1];
        assert!(x.hypot(y) * (std::f64::consts::PI / 24.).cos() >= 0.30);
        let [x, y, z] = section[1][1];
        assert!((x.hypot(y) - 0.42).abs() < 1e-8 && (z - deck(x, y)).abs() < 1e-8);
        for side in &section[1..] {
            let u = [0, 1, 2].map(|k| side[1][k] - side[0][k]);
            let v = [0, 1, 2].map(|k| side[2][k] - side[0][k]);
            let nz = u[0] * v[1] - u[1] * v[0];
            let fall = (u[1] * v[2] - u[2] * v[1]).hypot(u[2] * v[0] - u[0] * v[2]);
            assert!(nz > 0. && fall < nz);
        }
    }
    assert!(base([0., 0.], 4.5, |x, _| Some(4.5 + 0.23 * x)).is_err());
}
