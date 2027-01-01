//! One conservative surface mask per registered opaque body. Each cell
//! touched by a triangle is marked, including sub-cell panels. A shell
//! leaves gaps open for sky rays, without assuming a watertight model.
use super::{Library, Vec3, bounds, opaque};

pub(super) const SIDE: usize = 16;
const WORDS: usize = SIDE * SIDE * SIDE / 32;
const ROWS: usize = WORDS / 8;
type Row = [u32; 8];

// Header rows are indexed by the draw model ID. Their XYZ halves store
// the existing bounds and the spare words store model count and the row
// of the occupancy bits. A zero row means use only the measured box.
pub(super) struct Table {
    pub rows: Vec<Row>,
    pub registered: u32,
    pub mesh_models: u32,
}

pub(super) fn table(lib: &Library, max_bytes: u64) -> Option<Table> {
    let count = u32::try_from(lib.models.len()).ok()?;
    let limit = usize::try_from(max_bytes / size_of::<Row>() as u64).ok()?;
    if lib.models.len() > limit {
        return None;
    }
    let mut rows = vec![[0; 8]; lib.models.len()];
    let (mut registered, mut mesh_models) = (0, 0);
    for (id, model) in lib.models.iter().enumerate() {
        let Some(b) = bounds(lib, model) else {
            continue;
        };
        let mut header = b.map(f32::to_bits);
        if rows.len() + ROWS <= limit
            && let Some((mesh, indices)) = opaque(lib, model)
            && let Some(grid) = cook(lib, mesh, indices, b)
        {
            header[7] = u32::try_from(rows.len()).ok()?;
            rows.extend(grid.chunks_exact(8).map(|v| <Row>::try_from(v).unwrap()));
            mesh_models += 1;
        }
        rows[id] = header;
        registered += 1;
    }
    if registered == 0 {
        return None;
    }
    // Read before indexing a header, even if model zero is a non-vehicle.
    rows[0][3] = count;
    Some(Table {
        rows,
        registered,
        mesh_models,
    })
}

fn cook(
    lib: &Library,
    mesh: &eo_agents::GpuMesh,
    indices: &[u32],
    [x, y, z, _, hx, hy, hz, _]: [f32; 8],
) -> Option<[u32; WORDS]> {
    // A single planar sheet cannot establish a 3D body. Keep its measured
    // fallback instead of treating it as an empty or closed volume.
    if !indices.len().is_multiple_of(3) {
        return None;
    }
    let half = Vec3::splat(SIDE as f32 * 0.5);
    let scale = half / Vec3::new(hx, hy, hz);
    let cell = |index: u32| {
        let slot = usize::try_from(i64::from(mesh.base_vertex) + i64::from(index)).ok()?;
        let p = (Vec3::from(lib.vertices.get(slot)?.pos) - Vec3::new(x, y, z)) * scale + half;
        p.is_finite().then_some(p)
    };
    let mut grid = [0; WORDS];
    let mut plane = None;
    let mut depth = false;
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (cell(tri[0])?, cell(tri[1])?, cell(tri[2])?);
        let normal = (b - a).cross(c - a);
        let Some(n) = normal.try_normalize() else {
            continue;
        };
        let (origin, axis) = *plane.get_or_insert((a, n));
        depth |= [a, b, c].iter().any(|&p| axis.dot(p - origin).abs() > 1e-4);
        raster(&mut grid, [a, b, c], n);
    }
    depth.then_some(grid)
}

fn raster(grid: &mut [u32; WORDS], [a, b, c]: [Vec3; 3], normal: Vec3) {
    // Separating axes for a triangle against the unit cell. Its coordinate
    // axes are handled by the loop bounds. Leave a rounding margin on a
    // shared face so a ray along a seam cannot miss both adjacent cells.
    const MARGIN: f32 = 1e-5;
    let mut axes = [Vec3::ZERO; 10];
    axes[0] = normal;
    for (i, edge) in [b - a, c - b, a - c].into_iter().enumerate() {
        for (j, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            axes[1 + i * 3 + j] = edge.cross(axis);
        }
    }
    let spans = axes.map(|axis| {
        let p = Vec3::new(axis.dot(a), axis.dot(b), axis.dot(c));
        let radius = axis.abs().element_sum() * (0.5 + MARGIN);
        (p.min_element() - radius, p.max_element() + radius)
    });
    let cell = |p: Vec3| {
        p.floor()
            .clamp(Vec3::ZERO, Vec3::splat((SIDE - 1) as f32))
            .as_uvec3()
    };
    let lo = cell(a.min(b).min(c) - Vec3::splat(MARGIN));
    let hi = cell(a.max(b).max(c) + Vec3::splat(MARGIN));
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let center = Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5);
                let id = x as usize + SIDE * (y as usize + SIDE * z as usize);
                let bit = 1 << (id % 32);
                if grid[id / 32] & bit == 0
                    && axes.iter().zip(&spans).all(|(axis, &(min, max))| {
                        let d = axis.dot(center);
                        min <= d && d <= max
                    })
                {
                    grid[id / 32] |= bit;
                }
            }
        }
    }
}

#[test]
fn lumen_software_vehicle_subcell_panel_covers_both_sides_of_a_seam() {
    let mut grid = [0; WORDS];
    let a = Vec3::new(0., 0., 8.);
    let b = Vec3::new(16., 0., 8.);
    let c = Vec3::new(0., 16., 8.);
    raster(&mut grid, [a, b, c], Vec3::Z);
    let hit = |x: usize, y: usize, z: usize| {
        let id = x + SIDE * (y + SIDE * z);
        grid[id / 32] & (1 << (id % 32)) != 0
    };
    for z in [7, 8] {
        assert!(hit(2, 2, z) && hit(7, 7, z));
        assert!(!hit(15, 15, z));
    }
    assert!(!hit(2, 2, 6) && !hit(2, 2, 9));
}
