//! Mesh measurements used by the city and isolated resident simulations.
//! Supply positions in the same frame as the seats and the table centre.
use glam::{Mat3, Vec3};

// The measure is a serving centre, as required by register_table_meal.
// Life47's serving is 64 mm tall with a maximum horizontal radius of 93 mm.
pub(super) const HALF_HEIGHT: f64 = 0.032;
pub(super) const RADIUS: f64 = 0.093;
const EDGE_MARGIN: f64 = 0.020;
pub(super) const FIT: f64 = 0.020;
pub(super) type Triangle = [[f64; 3]; 3];

/// Return the actual upper surface at this world XZ. Use both windings:
/// the mesh may be mirrored, and underside triangles can share the same XZ.
pub(super) fn height(triangles: &[Triangle], [x, z]: [f64; 2]) -> Option<f64> {
    triangles
        .iter()
        .filter_map(|&[a, b, c]| {
            let ab = [b[0] - a[0], b[2] - a[2]];
            let ac = [c[0] - a[0], c[2] - a[2]];
            let det = ab[0] * ac[1] - ab[1] * ac[0];
            if det.abs() < 1e-12 {
                return None;
            }
            let u = ((x - a[0]) * ac[1] - (z - a[2]) * ac[0]) / det;
            let v = (ab[0] * (z - a[2]) - ab[1] * (x - a[0])) / det;
            if u < -1e-7 || v < -1e-7 || u + v > 1. + 1e-7 {
                return None;
            }
            let y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]);
            y.is_finite().then_some(y)
        })
        .max_by(f64::total_cmp)
}

/// Require the centre and a complete perimeter of the serving to sit
/// on the same loaded top, at the authored table's height.
fn tabletop(triangles: &[Triangle], centre: [f64; 2], expected: f64) -> Option<f64> {
    let top = height(triangles, centre)?;
    if !expected.is_finite() || (top - expected).abs() > FIT {
        return None;
    }
    for i in 0..20 {
        let (s, c) = (i as f64 * std::f64::consts::TAU / 20.).sin_cos();
        let y = height(triangles, [centre[0] + RADIUS * c, centre[1] + RADIUS * s])?;
        if (y - top).abs() > 0.003 {
            return None;
        }
    }
    Some(top)
}

pub(super) struct Furniture {
    pub(super) origin: [f64; 3],
    pub(super) triangles: Vec<Triangle>,
    pub(super) table: bool,
}

pub(super) fn world_triangles(
    positions: &[[f32; 3]],
    indices: &[u32],
    linear: Mat3,
    at: Vec3,
) -> Option<Vec<Triangle>> {
    if indices.is_empty() || indices.len() % 3 != 0 {
        return None;
    }
    let points: Vec<_> = positions
        .iter()
        .map(|&v| (at + linear * Vec3::from_array(v)).as_dvec3().to_array())
        .collect();
    if !points.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    indices
        .chunks_exact(3)
        .map(|tri| {
            Some([
                *points.get(tri[0] as usize)?,
                *points.get(tri[1] as usize)?,
                *points.get(tri[2] as usize)?,
            ])
        })
        .collect()
}

// Conservative broad phase for another placed object above the tabletop.
// An overlapping triangle rejects the mark even if its bounding box is
// larger than its actual footprint. Never slide a mark off its support.
fn blocked(triangles: &[Triangle], grip: [f64; 3]) -> bool {
    let extent = [RADIUS, HALF_HEIGHT, RADIUS];
    triangles.iter().any(|tri| {
        (0..3).all(|axis| {
            tri.iter().any(|p| p[axis] > grip[axis] - extent[axis])
                && tri.iter().any(|p| p[axis] < grip[axis] + extent[axis])
        })
    })
}

pub(super) fn serving(
    seat: [f64; 3],
    heading: f64,
    centre: [f64; 3],
    radius: f64,
    expected: f64,
    items: &[Furniture],
) -> Result<[f64; 3], &'static str> {
    let mut matches = items
        .iter()
        .filter(|item| item.table && (0..3).all(|i| (centre[i] - item.origin[i]).abs() <= FIT));
    let table = matches.next().ok_or("missing_loaded_table")?;
    if matches.next().is_some() {
        return Err("ambiguous_table");
    }
    let dx = seat[0] - centre[0];
    let dz = seat[2] - centre[2];
    let distance = dx.hypot(dz);
    let offset = radius - RADIUS - EDGE_MARGIN;
    if !(offset > 0. && distance > radius && expected.is_finite()) {
        return Err("invalid_table_or_seat");
    }
    let xz = [
        centre[0] + dx * offset / distance,
        centre[2] + dz * offset / distance,
    ];
    let top = tabletop(&table.triangles, xz, expected).ok_or("unsupported_surface")?;
    let grip = [xz[0], top + HALF_HEIGHT, xz[1]];
    let (sin, cos) = heading.sin_cos();
    let dx = grip[0] - seat[0];
    let dz = grip[2] - seat[2];
    let forward = dx * sin + dz * cos;
    let lateral = dz * sin - dx * cos;
    let up = grip[1] - seat[1];
    // Mirror Seat::within_reach and the actual right-hand reach sphere.
    // The native registration repeats both checks against the live slot.
    if !(0.20..=0.72).contains(&forward)
        || !(-0.15..=0.42).contains(&lateral)
        || !(0.55..=1.).contains(&up)
        || forward.hypot(lateral - 0.18).hypot(up - 1.03) > 0.75
    {
        return Err("unreachable");
    }
    if items
        .iter()
        .any(|item| !std::ptr::eq(item, table) && blocked(&item.triangles, grip))
    {
        return Err("blocked_surface");
    }
    Ok(grip)
}
