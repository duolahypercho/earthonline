//! First-person inspection on the resident street mesh. This example has no
//! streamed city or Rapier world. Use the native street tags, the exact triangles
//! sent to the renderer, and the same footprint index as eo-street.
use super::{Camera, Geometry, ObjectKind, Patch, Result, Value, street};
use anyhow::{Context, ensure};
use eo_street::{BuildingIndex, point_in_ring};
use glam::{DVec2, DVec3, Vec3Swizzles};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    time::Instant,
};
use winit::keyboard::KeyCode;

// Match the guided camera's 1.60 m eye and eo-player's standing capsule,
// walking speed and maximum climb angle. Inspectors do not jump or run.
const EYE: f64 = 1.60;
const RADIUS: f64 = 0.35;
const HEIGHT: f64 = 1.80;
const SPEED: f64 = 1.60;
const STEP: f64 = 0.04;
const CELL: f64 = 2.0;
const SOLE: f64 = 0.18;

#[derive(Clone, Copy)]
struct Obstacle {
    a: DVec2,
    b: DVec2,
    radius: f64,
    bottom: f64,
    top: f64,
}

fn distance(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let v = b - a;
    let t = ((p - a).dot(v) / v.length_squared().max(1e-12)).clamp(0., 1.);
    p.distance(a + t * v)
}

pub(super) struct Scene {
    lots: BuildingIndex,
    posts: Vec<Obstacle>,
    contract: PathBuf,
}

impl Scene {
    pub(super) fn new(
        patch: &Patch,
        folder: &Path,
        signs: bool,
        signals: bool,
        trees: bool,
    ) -> Result<Self> {
        let [ox, oy, oz] = patch.origin;
        let rings = patch.footprints["buildings"]
            .as_array()
            .context("missing lots")?
            .iter()
            .map(|row| -> Result<Vec<[f64; 2]>> {
                let ring: Vec<[f64; 2]> = serde_json::from_value(row["footprint_xy"].clone())?;
                ensure!(ring.len() >= 3, "short building outline");
                Ok(ring.into_iter().map(|[x, y]| [ox + x, oz - y]).collect())
            })
            .collect::<Result<_>>()?;
        let selection = folder.join("placed_trees.json");
        let selected = if trees && selection.try_exists()? {
            let data: Value = serde_json::from_slice(&std::fs::read(selection)?)?;
            Some(
                data["trees"]
                    .as_array()
                    .context("missing selected trees")?
                    .iter()
                    .filter_map(|tree| tree["id"].as_str().map(str::to_owned))
                    .collect::<std::collections::HashSet<_>>(),
            )
        } else {
            None
        };
        let mut posts = Vec::new();
        for record in patch.furniture["props"]
            .as_array()
            .context("missing furniture")?
        {
            let include = match record["kind"].as_str() {
                // A mast-mounted plate has no separate shaft on the pavement.
                Some("sign") => {
                    signs
                        && !record["mast_attachment"].is_object()
                        && !(signals && record["ped_attachment"].is_object())
                }
                Some("signal_pole" | "signal_mast_arm") => signals,
                Some("tree") => {
                    trees
                        && selected.as_ref().is_none_or(|ids| {
                            record["id"].as_str().is_some_and(|id| ids.contains(id))
                        })
                }
                _ => false,
            };
            if !include {
                continue;
            }
            let [x, y, z]: [f64; 3] = serde_json::from_value(record["pos_xyz"].clone())?;
            let at = DVec2::new(ox + x, oz - y);
            let bottom = oy + z;
            let radius = record["radius_m"].as_f64().context("missing post radius")?;
            let height = record["height_m"].as_f64().context("missing post height")?;
            ensure!(radius > 0. && height > 0., "invalid street obstacle");
            posts.push(Obstacle {
                a: at,
                b: at,
                radius,
                bottom,
                top: bottom + height,
            });
            if let Some(plates) = record["plates"].as_array() {
                for plate in plates {
                    let [dx, dy]: [f64; 2] = serde_json::from_value(plate["face"].clone())?;
                    let [w, h]: [f64; 2] = serde_json::from_value(plate["size"].clone())?;
                    let center = bottom + plate["center_m"].as_f64().context("plate height")?;
                    let normal = DVec2::new(dx, -dy);
                    let mid = at + normal * 0.067;
                    let span = normal.perp() * (w * 0.5);
                    posts.push(Obstacle {
                        a: mid - span,
                        b: mid + span,
                        radius: 0.01,
                        bottom: center - h * 0.5,
                        top: center + h * 0.5,
                    });
                }
            }
        }
        Ok(Self {
            lots: BuildingIndex::new(rings),
            posts,
            contract: folder.join("contract.json"),
        })
    }

    fn crossings(&self) -> Result<Vec<Vec<[f64; 2]>>> {
        if !self.contract.try_exists()? {
            return Ok(Vec::new());
        }
        let bytes = std::fs::read(&self.contract)?;
        let data: Value = serde_json::from_slice(&bytes)?;
        let Some(records) = data["pedestrian_graph"]["crosswalks"].as_array() else {
            return Ok(Vec::new());
        };
        records
            .iter()
            .filter(|r| r["level_id"] == 0)
            .map(|r| {
                let ring: Vec<[f64; 2]> = serde_json::from_value(r["polygon_2d"].clone())?;
                ensure!(
                    ring.len() >= 3 && ring.iter().flatten().all(|v| v.is_finite()),
                    "invalid crossing"
                );
                Ok(ring)
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Path,
    Boarding,
    Lane,
    Paint,
    Wall,
    Curb,
    CurbTop,
}

#[derive(Clone, Copy)]
struct Face {
    indices: [u32; 3],
    kind: Kind,
}

impl Face {
    fn points(self, geometry: &Geometry) -> [DVec3; 3] {
        self.indices
            .map(|i| DVec3::from_array(geometry.vertices[i as usize].pos.map(f64::from)))
    }

    fn height(self, geometry: &Geometry, point: DVec2) -> Option<f64> {
        let [a, b, c] = self.points(geometry);
        let (u, v) = (b - a, c - a);
        let d = point - a.xz();
        let det = u.xz().perp_dot(v.xz());
        if det.abs() < 1e-10 {
            return None;
        }
        let t = d.perp_dot(v.xz()) / det;
        let s = u.xz().perp_dot(d) / det;
        (t >= -1e-6 && s >= -1e-6 && t + s <= 1. + 1e-6).then_some(a.y + u.y * t + v.y * s)
    }

    // Contact with the edge of a neighbouring slab, at the same grade.
    fn meets(self, geometry: &Geometry, q: DVec2, height: f64, slope: DVec2) -> bool {
        let p = self.points(geometry);
        (0..3).any(|i| {
            let a = p[i];
            let edge = p[(i + 1) % 3] - a;
            let t =
                ((q - a.xz()).dot(edge.xz()) / edge.xz().length_squared().max(1e-12)).clamp(0., 1.);
            let point = a + t * edge;
            let delta = point.xz() - q;
            delta.length() <= SOLE && (point.y - height - slope.dot(delta)).abs() <= 0.02
        })
    }

    fn blocks(self, geometry: &Geometry, feet: DVec3) -> bool {
        let p = self.points(geometry);
        let min = p[0].min(p[1]).min(p[2]);
        let max = p[0].max(p[1]).max(p[2]);
        // Only the vertical face of a traversable step can pass the
        // sole. Both treads still have to support a full footprint in
        // stand(). Plain curbs, tall faces and cheek walls remain solid.
        if matches!(self.kind, Kind::Curb)
            && max.y - min.y <= SOLE
            && max.y <= feet.y + SOLE + 0.015
            && self.indices.iter().all(|&v| {
                geometry.semantics[v as usize].flags & street::sem_flags::STAIR_RISER != 0
            })
        {
            return false;
        }
        let sole = feet.y + 0.055;
        let head = feet.y + HEIGHT;
        if max.y < sole || min.y > head {
            return false;
        }
        let q = feet.xz();
        if self
            .height(geometry, q)
            .is_some_and(|h| (sole..=head).contains(&h))
        {
            return true;
        }
        // Only the part alongside the player can obstruct movement. At a
        // sloping foundation the far end of a triangle can be metres higher
        // than its local top, which may be buried entirely beneath the walk.
        let knee = feet.y + 0.24;
        let curb = matches!(self.kind, Kind::Curb | Kind::CurbTop);
        if !curb && max.y >= knee && touches_band(p, q, knee, head, RADIUS) {
            return true;
        }
        touches_band(p, q, sole, if curb { head } else { knee }, SOLE)
    }
}

// Slice the triangle against the vertical span of the body. Two parallel
// planes can turn a triangle into at most five vertices. No per-step allocation.
fn touches_band(triangle: [DVec3; 3], q: DVec2, low: f64, high: f64, radius: f64) -> bool {
    let mut poly = [DVec3::ZERO; 5];
    poly[..3].copy_from_slice(&triangle);
    let mut count = 3;
    for (limit, sign) in [(low, 1.), (high, -1.)] {
        let input = poly;
        let n = count;
        count = 0;
        for i in 0..n {
            let a = input[i];
            let b = input[(i + 1) % n];
            let inside = (a.y - limit) * sign >= 0.;
            if inside {
                poly[count] = a;
                count += 1;
            }
            if inside != ((b.y - limit) * sign >= 0.) {
                poly[count] = a.lerp(b, (limit - a.y) / (b.y - a.y));
                count += 1;
            }
        }
    }
    (0..count).any(|i| distance(q, poly[i].xz(), poly[(i + 1) % count].xz()) < radius)
}

type Cell = (i32, i32);

fn cell(p: DVec2) -> Cell {
    ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32)
}

#[derive(Default)]
pub(super) struct Grid {
    cells: HashMap<Cell, Vec<Face>>,
    crossings: Vec<Vec<[f64; 2]>>,
}

impl Grid {
    pub(super) fn build(geometry: &Geometry) -> Result<Self> {
        use street::sem_kind as sk;
        let mut grid = Self {
            crossings: geometry
                .walk
                .as_ref()
                .context("missing walk records")?
                .crossings()?,
            ..Default::default()
        };
        // The boarding cook gives the entire approach and its handrails a
        // common seed. Only the no-parking panels of that assembly are flush.
        let guarded: HashSet<_> = geometry
            .semantics
            .iter()
            .filter(|sem| sem.surface_kind == sk::HANDRAIL)
            .map(|sem| sem.wear_seed)
            .collect();
        for obj in geometry.playable_objects() {
            let kit = obj.kind == ObjectKind::Kit as u32;
            if !kit
                && obj.kind != ObjectKind::Street as u32
                && obj.kind != ObjectKind::StreetPaint as u32
            {
                continue;
            }
            let start = obj.first_index as usize;
            for tri in geometry.indices[start..start + obj.index_count as usize].chunks_exact(3) {
                let indices = [0, 1, 2].map(|i| tri[i] + obj.base_vertex as u32);
                let sem = geometry.semantics[indices[0] as usize];
                let kind = if kit || geometry.solid_furniture.contains(&obj.first_index) {
                    Kind::Wall
                } else {
                    match sem.surface_kind {
                        sk::SIDEWALK | sk::CURB_TOP
                            if sem.flags & street::sem_flags::NO_PARK_ZONE != 0
                                && guarded.contains(&sem.wear_seed) =>
                        {
                            Kind::Boarding
                        }
                        sk::SIDEWALK
                        | sk::CURB_RAMP
                        | sk::DRIVEWAY_APRON
                        | sk::MEDIAN
                        | sk::PLAZA => Kind::Path,
                        sk::ASPHALT | sk::GUTTER | sk::JUNCTION_PAD | sk::BIKE_LANE => Kind::Lane,
                        sk::MARKING
                            if grid.crossings.is_empty()
                                && sem.flags & street::sem_flags::CROSSWALK != 0 =>
                        {
                            Kind::Paint
                        }
                        sk::CURB_TOP => Kind::CurbTop,
                        sk::CURB_FACE => Kind::Curb,
                        sk::RETAINING_WALL | sk::HANDRAIL => Kind::Wall,
                        _ => continue,
                    }
                };
                let mut face = Face { indices, kind };
                let [a, b, c] = face.points(geometry);
                let min = a.min(b).min(c);
                let max = a.max(b).max(c);
                let normal = (b - a).cross(c - a);
                if normal.length_squared() < 1e-18 {
                    continue;
                }
                if matches!(kind, Kind::Path | Kind::Boarding)
                    && normal.y.abs() < normal.xz().length()
                {
                    face.kind = Kind::Wall;
                }
                let pad = match face.kind {
                    Kind::Wall | Kind::Curb | Kind::CurbTop => RADIUS,
                    Kind::Boarding | Kind::Path if !guarded.is_empty() => SOLE,
                    _ => 0.,
                };
                let lo = cell(min.xz() - DVec2::splat(pad));
                let hi = cell(max.xz() + DVec2::splat(pad));
                for i in lo.0..=hi.0 {
                    for j in lo.1..=hi.1 {
                        grid.cells.entry((i, j)).or_default().push(face);
                    }
                }
            }
        }
        ensure!(!grid.cells.is_empty(), "no resident walk polygons");
        Ok(grid)
    }

    fn faces(&self, p: DVec2) -> &[Face] {
        self.cells
            .get(&cell(p))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    fn crossing(&self, p: DVec2) -> bool {
        self.crossings
            .iter()
            .any(|ring| point_in_ring(p.x, p.y, ring))
    }

    // The existing kerb at the sidewalk entrance remains in the mesh.
    // Admit only the part sandwiched between the walk and the ramp at grade.
    fn boarding_lip(&self, geometry: &Geometry, q: DVec2, height: f64) -> bool {
        let faces = self.faces(q);
        [Kind::Boarding, Kind::Path].into_iter().all(|kind| {
            faces
                .iter()
                .any(|f| f.kind == kind && f.meets(geometry, q, height, DVec2::ZERO))
        })
    }

    // Some ramp wings reach across a skewed crossing. Test continuity at
    // the pavement edge, accounting for the grade between the sample point
    // and the joint. A raised kerb retains its step at that same joint.
    fn crossing_lip(&self, geometry: &Geometry, q: DVec2, height: f64, lip: Face) -> bool {
        if !self.crossing(q) {
            return false;
        }
        let [a, b, c] = lip.points(geometry);
        let normal = (b - a).cross(c - a);
        if normal.y.abs() < 1e-10 || normal.y.abs() < normal.xz().length() {
            return false;
        }
        let slope = -normal.xz() / normal.y;
        // A neighbouring lane can start in the next spatial cell.
        let lo = cell(q - DVec2::splat(SOLE));
        let hi = cell(q + DVec2::splat(SOLE));
        for x in lo.0..=hi.0 {
            for z in lo.1..=hi.1 {
                if let Some(faces) = self.cells.get(&(x, z))
                    && faces
                        .iter()
                        .any(|f| f.kind == Kind::Lane && f.meets(geometry, q, height, slope))
                {
                    return true;
                }
            }
        }
        false
    }

    fn floor(&self, geometry: &Geometry, q: DVec2, hint: f64) -> Option<f64> {
        self.faces(q)
            .iter()
            .filter_map(|face| {
                if matches!(face.kind, Kind::Wall | Kind::Curb | Kind::Paint) {
                    return None;
                }
                let y = face.height(geometry, q)?;
                if (y - hint).abs() > 0.24
                    || (face.kind == Kind::CurbTop
                        && !self.boarding_lip(geometry, q, y)
                        && !self.crossing_lip(geometry, q, y, *face))
                    || (face.kind == Kind::Lane
                        && !self.crossing(q)
                        && !(self.crossings.is_empty()
                            && self.faces(q).iter().any(|mark| {
                                mark.kind == Kind::Paint
                                    && mark
                                        .height(geometry, q)
                                        .is_some_and(|paint| (paint - y).abs() < 0.1)
                            })))
                {
                    return None;
                }
                Some(y)
            })
            .reduce(f64::max)
    }

    fn stand(&self, geometry: &Geometry, pos: DVec2, hint: f64) -> Option<DVec3> {
        let y = self.floor(geometry, pos, hint)?;
        let feet = DVec3::new(pos.x, y, pos.y);
        let scene = geometry.walk.as_ref()?;
        if scene.lots.contains(pos.x, pos.y)
            || scene.lots.push_outside(pos.x, pos.y, RADIUS).is_some()
        {
            return None;
        }
        if scene.posts.iter().any(|p| {
            p.bottom < y + HEIGHT && p.top > y && distance(pos, p.a, p.b) < p.radius + RADIUS
        }) {
            return None;
        }
        if self.faces(pos).iter().any(|f| {
            matches!(f.kind, Kind::Wall | Kind::Curb | Kind::CurbTop) && f.blocks(geometry, feet)
        }) {
            return None;
        }
        // Support the sole on more than a single vertex. No bridging voids,
        // steep changes or a lane edge when walking diagonally.
        for angle in 0..8 {
            let direction = DVec2::from_angle(std::f64::consts::FRAC_PI_4 * angle as f64);
            let h = self.floor(geometry, pos + direction * SOLE, y)?;
            if (h - y).abs() > SOLE + 0.015 {
                return None;
            }
        }
        Some(feet)
    }

    fn start(&self, geometry: &Geometry, camera: Camera) -> Option<DVec3> {
        let point = camera.eye.as_dvec3() - DVec3::Y * EYE;
        if let Some(feet) = self.stand(geometry, point.xz(), point.y) {
            return Some(feet);
        }
        for i in 1..=3 {
            for j in 0..16 {
                let offset =
                    DVec2::from_angle(j as f64 * std::f64::consts::TAU / 16.) * (0.10 * i as f64);
                if let Some(feet) = self.stand(geometry, point.xz() + offset, point.y) {
                    return Some(feet);
                }
            }
        }
        None
    }

    fn advance(&self, geometry: &Geometry, feet: &mut DVec3, delta: DVec2) {
        let count = (delta.length() / STEP).ceil() as usize;
        if count == 0 {
            return;
        }
        let step = delta / count as f64;
        for _ in 0..count {
            let origin = feet.xz();
            let next = self
                .stand(geometry, origin + step, feet.y)
                .or_else(|| self.stand(geometry, origin + DVec2::new(step.x, 0.), feet.y))
                .or_else(|| self.stand(geometry, origin + DVec2::new(0., step.y), feet.y));
            if let Some(point) = next {
                *feet = point;
            }
        }
    }
}

// The replay's orientation controls remain active. Store only the new feet
// and held keys; signal updates continue to use the paused replay time.
pub(super) struct Walker {
    feet: DVec3,
    held: [bool; 4],
    last: Instant,
}

pub(super) fn movement(key: KeyCode) -> Option<usize> {
    match key {
        KeyCode::KeyW => Some(0),
        KeyCode::KeyA => Some(1),
        KeyCode::KeyS => Some(2),
        KeyCode::KeyD => Some(3),
        _ => None,
    }
}

impl Walker {
    pub(super) fn begin(
        grid: &Grid,
        geometry: &Geometry,
        camera: Camera,
        now: Instant,
    ) -> Option<Self> {
        Some(Self {
            feet: grid.start(geometry, camera)?,
            held: [false; 4],
            last: now,
        })
    }

    pub(super) fn input(&mut self, key: usize, down: bool, now: Instant) {
        if !self.moving() {
            self.last = now;
        }
        self.held[key] = down;
    }

    pub(super) fn stop(&mut self) {
        self.held.fill(false);
    }

    pub(super) fn moving(&self) -> bool {
        self.held.iter().any(|&v| v)
    }

    pub(super) fn update(
        &mut self,
        grid: &Grid,
        geometry: &Geometry,
        camera: &mut Camera,
        now: Instant,
    ) {
        let dt = now
            .saturating_duration_since(self.last)
            .as_secs_f64()
            .min(0.1);
        self.last = now;
        let [w, a, s, d] = self.held.map(|v| f64::from(u8::from(v)));
        let forward = camera.forward().xz().as_dvec2().normalize_or_zero();
        let direction = ((w - s) * forward + (d - a) * forward.perp()).normalize_or_zero();
        grid.advance(geometry, &mut self.feet, direction * (SPEED * dt));
        camera.eye = (self.feet + DVec3::Y * EYE).as_vec3();
        // See a panel even when a shoulder is within the guided lens's
        // half-metre near plane.
        camera.near = 0.10;
    }
}
#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::{GpuObject, MaterialTable, StreetPalette, Vertex, camera, facades, ground};
    use glam::Vec3;
    use std::time::Duration;

    pub(crate) fn example() -> Geometry {
        let mut geometry = Geometry {
            walk: Some(Scene {
                lots: BuildingIndex::new(vec![vec![[3., 0.], [5., 0.], [5., 3.], [3., 3.]]]),
                posts: vec![Obstacle {
                    a: DVec2::new(2., 2.),
                    b: DVec2::new(2., 2.),
                    bottom: 0.,
                    top: 2.5,
                    radius: 0.04,
                }],
                contract: PathBuf::new(),
            }),
            ..Default::default()
        };
        let mut add = |kind, points: [[f32; 3]; 4]| {
            let n = geometry.vertices.len() as u32;
            for pos in points {
                geometry.vertices.push(Vertex {
                    pos,
                    normal: 0,
                    color: 0,
                });
                geometry.semantics.push(street::StreetVertexSemantics {
                    surface_kind: kind,
                    ..Default::default()
                });
            }
            geometry.indices.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
        };
        add(
            street::sem_kind::SIDEWALK,
            [[0., 0., 0.], [5., 0., 0.], [5., 0.5, 5.], [0., 0.5, 5.]],
        );
        add(
            street::sem_kind::ASPHALT,
            [[0., 0.5, 5.], [5., 0.5, 5.], [5., 0.5, 8.], [0., 0.5, 8.]],
        );
        add(
            street::sem_kind::HANDRAIL,
            [[0., 0.3, 3.], [2., 0.3, 3.], [2., 1.3, 3.], [0., 1.3, 3.]],
        );
        add(
            street::sem_kind::CURB_FACE,
            [[0., 0., 0.], [0., 0.5, 5.], [0., 0.65, 5.], [0., 0.15, 0.]],
        );
        add(
            street::sem_kind::CURB_TOP,
            [
                [0., 0.15, 0.],
                [0., 0.65, 5.],
                [0.15, 0.65, 5.],
                [0.15, 0.15, 0.],
            ],
        );
        geometry.objects.push(GpuObject::new(
            ObjectKind::Street,
            [0.; 3],
            [5., 2., 8.],
            0,
            geometry.indices.len() as u32,
            0,
        ));
        geometry
    }

    #[test]
    fn keeps_both_feet_on_paving_and_avoids_obstacles() -> Result<()> {
        let geometry = example();
        let mut grid = Grid::build(&geometry)?;
        let mut feet = grid.stand(&geometry, DVec2::new(1., 1.), 0.1).unwrap();
        grid.advance(&geometry, &mut feet, DVec2::new(-2., 0.));
        assert!(feet.x >= SOLE + 0.15);
        let floor = grid.floor(&geometry, DVec2::new(0.08, 1.), 0.25).unwrap();
        assert!(
            (floor - 0.1).abs() < 0.001,
            "raised kerb accepted as a floor"
        );
        grid.advance(&geometry, &mut feet, DVec2::new(0., -5.));
        assert!(feet.z >= SOLE);
        assert!(grid.stand(&geometry, DVec2::new(2., 2.), 0.2).is_none());
        assert!(grid.stand(&geometry, DVec2::new(2.77, 1.5), 0.15).is_none());
        assert!(grid.stand(&geometry, DVec2::new(1., 3.), 0.3).is_none());
        assert!(grid.stand(&geometry, DVec2::new(2.5, 6.), 0.5).is_none());
        grid.crossings
            .push(vec![[1.8, 4.8], [3.2, 4.8], [3.2, 7.5], [1.8, 7.5]]);
        assert!(grid.stand(&geometry, DVec2::new(2.5, 6.), 0.5).is_some());
        assert!(grid.stand(&geometry, DVec2::new(1.4, 6.), 0.5).is_none());
        assert!(grid.stand(&geometry, DVec2::new(2.5, 6.), -0.1).is_none());
        Ok(())
    }

    #[test]
    fn stair_requires_two_supported_treads_and_flags() -> Result<()> {
        let walk = |rise: f32, riser: bool, gap: f32| -> Result<f64> {
            let mut geometry = example();
            geometry.indices.truncate(18);
            geometry.vertices.truncate(12);
            geometry.semantics.truncate(12);
            geometry.objects[0].index_count = 18;
            for (i, (kind, quad)) in [
                (
                    street::sem_kind::SIDEWALK,
                    [[0., 0., 0.], [1., 0., 0.], [1., 0., 1.5], [0., 0., 1.5]],
                ),
                (
                    street::sem_kind::SIDEWALK,
                    [
                        [1. + gap, rise, 0.],
                        [2., rise, 0.],
                        [2., rise, 1.5],
                        [1. + gap, rise, 1.5],
                    ],
                ),
                (
                    street::sem_kind::CURB_FACE,
                    [[1., 0., 0.], [1., 0., 1.5], [1., rise, 1.5], [1., rise, 0.]],
                ),
            ]
            .into_iter()
            .enumerate()
            {
                for (j, pos) in quad.into_iter().enumerate() {
                    let k = i * 4 + j;
                    geometry.vertices[k].pos = pos;
                    geometry.semantics[k].surface_kind = kind;
                    geometry.semantics[k].flags = if riser && i == 2 {
                        street::sem_flags::STAIR_RISER
                    } else {
                        0
                    };
                }
            }
            let grid = Grid::build(&geometry)?;
            let mut feet = grid.stand(&geometry, DVec2::new(0.5, 0.75), 0.).unwrap();
            grid.advance(&geometry, &mut feet, DVec2::X);
            let reached = feet.y;
            grid.advance(&geometry, &mut feet, -DVec2::X);
            assert!(feet.y.abs() < 1e-6);
            Ok(reached)
        };
        assert!((walk(0.16, true, 0.)? - 0.16).abs() < 1e-5);
        assert_eq!(walk(0.16, false, 0.)?, 0.);
        assert_eq!(walk(0.22, true, 0.)?, 0.);
        assert_eq!(walk(0.16, true, 0.22)?, 0.);
        Ok(())
    }

    #[test]
    fn sloped_kerb_lip_must_meet_the_road_within_the_crossing() -> Result<()> {
        let mut g = example();
        g.indices.truncate(18);
        g.vertices.truncate(12);
        g.semantics.truncate(12);
        g.objects[0].index_count = 18;
        let joint = 2.02;
        for (i, (kind, x0, y0, x1, y1)) in [
            (street::sem_kind::CURB_RAMP, 0.0, 0.05, 1.87, 0.028),
            (street::sem_kind::CURB_TOP, 1.87, 0.028, joint, 0.01),
            (street::sem_kind::ASPHALT, joint, 0.0, 3.0, 0.0),
        ]
        .into_iter()
        .enumerate()
        {
            for (j, pos) in [[x0, y0, 0.], [x1, y1, 0.], [x1, y1, 1.5], [x0, y0, 1.5]]
                .into_iter()
                .enumerate()
            {
                g.vertices[4 * i + j].pos = pos;
                g.semantics[4 * i + j].surface_kind = kind;
            }
        }
        let mut grid = Grid::build(&g)?;
        let seam = DVec2::new(1.90, 0.75);
        assert!(grid.stand(&g, seam, 0.025).is_none());
        grid.crossings
            .push(vec![[1.7, 0.2], [3., 0.2], [3., 1.3], [1.7, 1.3]]);
        let mut feet = grid.stand(&g, DVec2::new(1.5, 0.75), 0.04).unwrap();
        grid.advance(&g, &mut feet, DVec2::X);
        assert!(feet.x > 2.49);
        grid.advance(&g, &mut feet, -DVec2::X);
        assert!((feet.x - 1.5).abs() < 0.001);
        // Same footprint inside the crossing, this time with a raised kerb.
        for v in &mut g.vertices[4..8] {
            v.pos[1] += 0.14;
        }
        assert!(grid.stand(&g, seam, 0.16).is_none());
        Ok(())
    }

    #[test]
    fn sloping_foundation_only_blocks_at_local_height() {
        let mut geometry = example();
        let face = Face {
            indices: [0, 1, 2],
            kind: Kind::Wall,
        };
        for (v, pos) in
            geometry
                .vertices
                .iter_mut()
                .zip([[0., -0.2, 0.], [4., 1., 0.], [4., -0.6, 0.]])
        {
            v.pos = pos;
        }
        assert!(!face.blocks(&geometry, DVec3::new(0.3, 0., 0.)));
        assert!(face.blocks(&geometry, DVec3::new(3., 0., 0.3)));
        assert!(!face.blocks(&geometry, DVec3::new(3., 0., 0.36)));
        assert!(!face.blocks(&geometry, DVec3::new(3., 1., 0.)));
    }

    #[test]
    fn input_is_camera_relative_and_clamps_long_pauses() -> Result<()> {
        let geometry = example();
        let grid = Grid::build(&geometry)?;
        let mut camera = Camera::new(
            Vec3::new(1., 1.7, 1.),
            std::f32::consts::FRAC_PI_2,
            -0.9,
            16. / 9.,
        );
        let now = Instant::now();
        let mut walker = Walker::begin(&grid, &geometry, camera, now).unwrap();
        walker.input(movement(KeyCode::KeyW).unwrap(), true, now);
        walker.input(movement(KeyCode::KeyD).unwrap(), true, now);
        walker.update(&grid, &geometry, &mut camera, now + Duration::from_secs(10));
        let offset = f64::from(camera.eye.x) - 1.;
        assert!((offset - SPEED * 0.1 / (2.0f64).sqrt()).abs() < 0.0001);
        assert!((f64::from(camera.eye.z) - 1. - offset).abs() < 0.0001);
        assert!((f64::from(camera.eye.y) - EYE - f64::from(camera.eye.z) * 0.1).abs() < 0.0001);
        walker.stop();
        let rest = camera.eye;
        walker.update(&grid, &geometry, &mut camera, now + Duration::from_secs(11));
        assert_eq!(rest, camera.eye);
        Ok(())
    }

    #[test]
    fn boarding_access_is_walkable_in_both_directions() -> Result<()> {
        let Some(folder) = std::env::var_os("EO_WALK_CHECK_DIR") else {
            return Ok(());
        };
        let dir = Path::new(&folder).join("place_06");
        let path = dir.join("boarding_probes.json");
        if !path.try_exists()? {
            return Ok(());
        }
        let samples: Vec<(String, [f64; 3])> = serde_json::from_slice(&std::fs::read(path)?)?;
        let route: Vec<_> = samples
            .into_iter()
            .filter(|(kind, _)| kind == "walk")
            .map(|(_, xyz)| DVec3::from_array(xyz))
            .collect();
        ensure!(route.len() > 2, "empty boarding survey");
        let mut materials = MaterialTable::new();
        let palette = StreetPalette::new(materials.street());
        let mut geometry = Geometry::default();
        eo_street::sandbox::run_with_ground(
            vec![dir.join("street.eo.json.gz")],
            ground,
            |file, patch, key, mesh| {
                if geometry.walk.is_none() {
                    geometry.walk =
                        Some(Scene::new(patch, file.parent().unwrap(), true, true, true)?);
                    facades::add(&mut geometry, &mut materials, patch)?;
                }
                geometry.add(key, mesh, palette)
            },
        )?;
        geometry.protect_public_walk();
        let grid = Grid::build(&geometry)?;
        for reverse in [false, true] {
            let start = if reverse {
                route[route.len() - 1]
            } else {
                route[0]
            };
            let mut feet = grid
                .stand(&geometry, start.xz(), start.y)
                .context("missing boarding start")?;
            let now = Instant::now();
            let mut camera = Camera::new((feet + DVec3::Y * EYE).as_vec3(), 0., 0., 16. / 9.);
            let mut walker =
                Walker::begin(&grid, &geometry, camera, now).context("boarding camera start")?;
            let mut max_error = 0.0f64;
            for i in 0..route.len() {
                let n = if reverse { route.len() - 1 - i } else { i };
                let target = route[n];
                let delta = target.xz() - feet.xz();
                grid.advance(&geometry, &mut feet, delta);
                let floor = grid.stand(&geometry, feet.xz(), feet.y);
                walker.feet = feet;
                walker.update(&grid, &geometry, &mut camera, now);
                let eye_error = (f64::from(camera.eye.y) - target.y - EYE).abs();
                max_error = max_error.max(eye_error);
                ensure!(eye_error < 0.003, "boarding eye error {eye_error}");
                ensure!(
                    floor == Some(feet) && feet.distance(target) < 0.003,
                    "boarding at sample {n} reverse={reverse}: expected {target}, got {feet}"
                );
            }
            println!(
                "boarding {} grounded samples reverse={reverse}, max eye error {max_error:.5} m",
                route.len()
            );
        }
        // The halfway landing is flat, with a handrail on each side.
        let i = route.len() * 3 / 5;
        let middle = route[i];
        let across = (route[i + 1] - route[i - 1]).xz().normalize().perp();
        for direction in [across, -across] {
            let mut feet = grid
                .stand(&geometry, middle.xz(), middle.y)
                .context("landing")?;
            grid.advance(&geometry, &mut feet, direction * 2.);
            let reach = (feet.xz() - middle.xz()).dot(direction);
            println!("boarding lateral reach {reach:.3} m");
            ensure!((0.4..0.8).contains(&reach), "missing landing guard");
            let shoulder = feet + DVec3::new(direction.x, 0., direction.y) * 0.05;
            ensure!(
                grid.faces(shoulder.xz()).iter().any(|face| {
                    geometry.semantics[face.indices[0] as usize].surface_kind
                        == street::sem_kind::HANDRAIL
                        && face.blocks(&geometry, shoulder)
                }),
                "landing stopped short of the physical rail"
            );
        }
        Ok(())
    }

    #[test]
    fn entrance_approaches() -> Result<()> {
        let Some(folder) = std::env::var_os("EO_WALK_CHECK_DIR") else {
            return Ok(());
        };
        let mut materials = MaterialTable::new();
        let palette = StreetPalette::new(materials.street());
        let mut failed_sites = Vec::new();
        for site in 1..=6 {
            let dir = Path::new(&folder).join(format!("place_{site:02}"));
            let mut geometry = Geometry::default();
            let mut entries = vec![];
            eo_street::sandbox::run_with_ground(
                vec![dir.join("street.eo.json.gz")],
                ground,
                |file, patch, key, mesh| {
                    if geometry.walk.is_none() {
                        geometry.walk =
                            Some(Scene::new(patch, file.parent().unwrap(), true, true, true)?);
                        facades::add(&mut geometry, &mut materials, patch)?;
                        let game =
                            |[x, y]: [f64; 2]| DVec2::new(patch.origin[0] + x, patch.origin[2] - y);
                        for (id, doors) in &patch.frontage.entrances {
                            for door in doors.iter().filter(|d| d.kind != "garage") {
                                let mut points =
                                    door.axis.iter().copied().map(game).collect::<Vec<_>>();
                                let last = points.len() - 1;
                                let tail = (points[last] - points[last - 1]).normalize();
                                let normal = DVec2::new(door.out[0], -door.out[1]);
                                points[0] += normal * (RADIUS + 0.02);
                                points[last] += tail
                                    * if door.source == "shared_yard" {
                                        -RADIUS - 0.02
                                    } else {
                                        0.52
                                    };
                                entries.push((
                                    id.clone(),
                                    door.source.clone(),
                                    game(door.at),
                                    normal,
                                    game(door.axis[last]),
                                    tail,
                                    points,
                                ));
                            }
                        }
                    }
                    geometry.add(key, mesh, palette)
                },
            )?;
            geometry.protect_public_walk();
            let grid = Grid::build(&geometry)?;
            let scene = geometry.walk.as_ref().unwrap();
            let mut traced = 0;
            let mut max_stop = 0.0f64;
            let mut extension_misses = 0;
            for (id, source, door, normal, endpoint, tail, points) in &entries {
                let target = points[0];
                let start = *points.last().unwrap();
                let foot = |q: DVec2| {
                    grid.faces(q)
                        .iter()
                        .filter(|f| matches!(f.kind, Kind::Path | Kind::Boarding))
                        .filter_map(|f| f.height(&geometry, q))
                        .max_by(f64::total_cmp)
                };
                let mut feet = if let Some(feet) =
                    foot(start).and_then(|y| grid.stand(&geometry, start, y))
                {
                    feet
                } else {
                    // The straight extension is an extra probe beyond the end
                    // of the registered public approach. Preserve the miss,
                    // and require a real walk out and back along the public
                    // sidewalk before admitting the door.
                    extension_misses += 1;
                    println!(
                        "entry {site} {id} {source} extension blocked {start} height {:?}",
                        foot(start)
                    );
                    if source == "shared_yard" {
                        continue;
                    }
                    let Some(end) =
                        foot(*endpoint).and_then(|y| grid.stand(&geometry, *endpoint, y))
                    else {
                        println!("entry {site} {id} registered endpoint blocked {endpoint}");
                        continue;
                    };
                    let mut arrival = None;
                    for side in [1., -1.] {
                        let lateral = tail.perp() * (0.52 * side);
                        let mut outer = end;
                        grid.advance(&geometry, &mut outer, lateral);
                        if outer.xz().distance(*endpoint + lateral) > 0.03
                            || foot(outer.xz()).is_none()
                        {
                            continue;
                        }
                        let back = *endpoint - outer.xz();
                        grid.advance(&geometry, &mut outer, back);
                        if outer.xz().distance(*endpoint) < 0.03 {
                            arrival = Some(outer);
                            println!("entry {site} {id} clear public turn {side} at {endpoint}");
                            break;
                        }
                    }
                    let Some(feet) = arrival else {
                        println!("entry {site} {id} blocked public turn at {endpoint}");
                        continue;
                    };
                    feet
                };
                for &waypoint in points.iter().rev().skip(1) {
                    let delta = waypoint - feet.xz();
                    grid.advance(&geometry, &mut feet, delta);
                    // A single long diagonal input can slide along a curb.
                    // Reapply the remaining target as a player would on the
                    // next frames, without moving through a blocked point.
                    for _ in 0..4 {
                        let remaining = waypoint - feet.xz();
                        if remaining.length() <= 0.001 {
                            break;
                        }
                        let prior = feet;
                        grid.advance(&geometry, &mut feet, remaining.clamp_length_max(STEP));
                        if feet == prior {
                            break;
                        }
                    }
                }
                let gap = feet.xz().distance(target);
                if gap > 0.03 {
                    let check = feet.xz() + (target - feet.xz()).normalize() * 0.04;
                    let q = foot(check).unwrap_or(feet.y);
                    let blockers = grid
                        .faces(check)
                        .iter()
                        .filter(|f| {
                            matches!(f.kind, Kind::Wall | Kind::Curb | Kind::CurbTop)
                                && f.blocks(&geometry, DVec3::new(check.x, q, check.y))
                        })
                        .take(1)
                        .map(|f| geometry.semantics[f.indices[0] as usize].surface_kind)
                        .collect::<Vec<_>>();
                    println!(
                        "entry {site} {id} {source} gap {gap:.3} blocker {blockers:?} foot {:?} stand {} near {:?}",
                        foot(check),
                        grid.stand(&geometry, check, q).is_some(),
                        scene.lots.push_outside(check.x, check.y, RADIUS)
                    );
                    continue;
                }
                // Press forward across the reveal repeatedly, checking
                // the camera capsule cannot enter the neighbouring lot.
                for _ in 0..40 {
                    grid.advance(&geometry, &mut feet, -*normal * STEP);
                    ensure!(
                        !scene.lots.contains(feet.x, feet.z)
                            && scene
                                .lots
                                .push_outside(feet.x, feet.z, RADIUS - 0.001)
                                .is_none(),
                        "inside {id} at {feet}"
                    );
                }
                let stop = (feet.xz() - *door).dot(*normal);
                ensure!(
                    !scene.lots.contains(feet.x, feet.z) && stop >= RADIUS - 0.01,
                    "inside {id}"
                );
                max_stop = max_stop.max(stop);
                traced += 1;
            }
            println!(
                "entry {site} passed {traced}/{} max stop {max_stop:.3} extension misses {extension_misses}",
                entries.len()
            );
            if traced != entries.len() {
                failed_sites.push(site);
            }
        }
        ensure!(
            failed_sites.is_empty(),
            "blocked entrance approaches at {failed_sites:?}"
        );
        Ok(())
    }

    #[test]
    fn resident_patches() -> Result<()> {
        let Some(folder) = std::env::var_os("EO_WALK_CHECK_DIR") else {
            return Ok(());
        };
        let mut materials = MaterialTable::new();
        let palette = StreetPalette::new(materials.street());
        for site in 1..=6 {
            let path = Path::new(&folder).join(format!("place_{site:02}/street.eo.json.gz"));
            let mut geometry = Geometry::default();
            let mut cameras = vec![];
            let mut tiles = 0;
            let mut street_faces = 0;
            let mut max_radius = 0.0f64;
            eo_street::sandbox::run_with_ground(vec![path], ground, |file, patch, key, mesh| {
                if cameras.is_empty() {
                    geometry.walk =
                        Some(Scene::new(patch, file.parent().unwrap(), true, true, true)?);
                    facades::add(&mut geometry, &mut materials, patch)?;
                    cameras = (0..patch.camera.len())
                        .map(|n| camera(patch, n))
                        .collect::<Result<Vec<_>>>()?;
                }
                if mesh
                    .layers
                    .iter()
                    .any(|layer| *layer != eo_street::Layer::Ground)
                {
                    tiles += 1;
                    street_faces += mesh.indices.len() / 3;
                    for &ix in &mesh.indices {
                        let p = mesh.positions[ix as usize];
                        max_radius = max_radius.max(
                            (f64::from(p[0]) - patch.origin[0])
                                .hypot(f64::from(p[2]) - patch.origin[2]),
                        );
                    }
                }
                geometry.add(key, mesh, palette)
            })?;
            println!(
                "street extent {site} {tiles} tiles {street_faces} triangles {max_radius:.4} m"
            );
            let start = Instant::now();
            geometry.protect_public_walk();
            let grid = Grid::build(&geometry)?;
            let millis = start.elapsed().as_secs_f64() * 1000.;
            let count = grid.cells.values().map(Vec::len).sum::<usize>();
            let mut starts = 0;
            let mut direct = 0;
            let mut crossed = 0;
            let mut blocked = 0;
            let mut max_dy = 0.0f64;
            let mut moved = 0;
            let mut missed = vec![];
            for (i, cam) in cameras.iter().enumerate() {
                let goal = cam.eye.as_dvec3() - DVec3::Y * EYE;
                if grid.stand(&geometry, goal.xz(), goal.y).is_some() {
                    direct += 1;
                }
                let Some(feet) = grid.start(&geometry, *cam) else {
                    missed.push(i);
                    continue;
                };
                starts += 1;
                max_dy = max_dy.max((feet.y - goal.y).abs());
                if grid.crossing(feet.xz()) {
                    crossed += 1;
                }
                if i % 60 == 0 {
                    for j in 0..4 {
                        let mut p = feet;
                        let dir = DVec2::from_angle(j as f64 * std::f64::consts::FRAC_PI_2);
                        for _ in 0..40 {
                            let before = p;
                            grid.advance(&geometry, &mut p, dir * 0.05);
                            assert!(grid.stand(&geometry, p.xz(), p.y).is_some());
                            if p == before {
                                blocked += 1;
                                break;
                            }
                            moved += 1;
                        }
                    }
                }
            }
            println!(
                "walk {site} {millis:.1} ms {count} refs {} cells {} crossings {starts} start {direct} direct {crossed} cross {moved} steps {blocked} blocked max_y {max_dy:.3} missed {:?}..{:?}",
                grid.cells.len(),
                grid.crossings.len(),
                missed.first(),
                missed.last()
            );
            ensure!(
                starts == cameras.len() && direct == cameras.len() && moved > 0 && blocked > 0,
                "incomplete walks at {site}"
            );
            let mut feet = grid.start(&geometry, cameras[0]).unwrap();
            let mut max_deviation = 0.0_f64;
            let mut hold = 0;
            for cam in cameras.iter().skip(1) {
                let goal = cam.eye.as_dvec3() - DVec3::Y * EYE;
                let adjust = (goal.xz() - feet.xz()).clamp_length_max(0.06);
                let before = feet;
                grid.advance(&geometry, &mut feet, adjust);
                if feet == before {
                    hold += 1;
                }
                max_deviation = max_deviation.max(goal.xz().distance(feet.xz()));
                assert!(grid.stand(&geometry, feet.xz(), feet.y).is_some());
            }
            let end = feet
                .xz()
                .distance(cameras.last().unwrap().eye.as_dvec3().xz());
            println!(
                "trace {site} max deviation {max_deviation:.3} m {hold} stalled steps endpoint {end:.4} m"
            );
            ensure!(
                hold == 0 && end < 0.005 && max_deviation < 0.005,
                "route interrupted at {site}"
            );
            let mut close = 0;
            let mut measured = 0;
            for post in &geometry.walk.as_ref().unwrap().posts {
                if post.a != post.b {
                    continue;
                }
                let target = DVec3::new(post.a.x, post.bottom, post.a.y);
                if grid.floor(&geometry, target.xz(), target.y).is_some() {
                    assert!(grid.stand(&geometry, target.xz(), target.y).is_none());
                    close += 1;
                }
                for i in 0..8 {
                    let dir = DVec2::from_angle(std::f64::consts::FRAC_PI_4 * i as f64);
                    if let Some(mut feet) = grid.stand(&geometry, target.xz() + dir * 0.9, target.y)
                    {
                        grid.advance(&geometry, &mut feet, -dir * 1.2);
                        assert!(feet.xz().distance(target.xz()) >= RADIUS + post.radius - 0.001);
                        measured += 1;
                        break;
                    }
                }
            }
            println!("obstacles {site} {close} direct posts {measured} approaches");
            ensure!(measured > 0 && close > 0, "no active posts at {site}");
        }
        Ok(())
    }
}
