//! Golden Gate Park's open-data footprint, lakes and pedestrian bridges.
//! The site reuses the shipped OSM polygons and the elevation grid. The
//! bridge profiles are reconstructions of the two arches described in the
//! National Register nomination, with their alignment and width supplied
//! by the existing street plan. No imagery is used for geometry or textures.

mod north_bank;
mod cycle_verge;

use crate::geometry::{MeshArrays, Rgb, V3, cross, shade, srgb_hex, sub};
use crate::ground_cover::{ParkTree, tree_hash};
use crate::park_relief::ParkRelief;
use crate::plaza::{Area, Bounds, footprint_bounds};
use crate::set::{Structure, flat_mesh, plain_material};
use crate::waterfront::{point_in_ring, ring_distance};
use anyhow::{Context, Result, ensure};
use eo_data::{ElevationGrid, LandCover};
use std::path::Path;

const PARK: &str = "osm-green-w158602261";
const BLUE_HERON: &str = "osm-water-r12908";
const WATER_CLEARANCE_M: f64 = 0.26;
const TREE_COVER: u8 = 10;
pub const PAVEMENT_LIFT_M: f64 = 0.065;

/// OpenStreetMap footways in the shipped street plan, south then north.
pub const BRIDGE_WAYS: [(&str, &str); 2] = [
    ("sf-street-61154847", "rustic-stone-bridge"),
    ("sf-street-182780479", "roman-bridge"),
];

/// The lakeshore paths and both halves of the oval Polo Field track.
pub const PAVING_WAYS: [&str; 6] = [
    "1208196258",
    "1208196259",
    "55413737",
    "31148288",
    "476283407",
    "476283408",
];

pub struct PathSite {
    pub polo_track: bool,
    pub points: Vec<[f64; 2]>,
    pub width: f64,
}

pub struct BridgeSite {
    pub name: &'static str,
    pub ends: [[f64; 2]; 2],
    pub clear_width: f64,
}

type Triangle = [V3; 3];

#[derive(Default)]
pub struct BridgeCollision {
    pub deck: Vec<Triangle>,
    pub parapets: Vec<Triangle>,
}

struct Outline {
    area: Area,
    bounds: Bounds,
}

impl Outline {
    fn new(area: Area) -> Self {
        let bounds = footprint_bounds(&area.polygon);
        Self { area, bounds }
    }

    fn contains(&self, x: f64, z: f64) -> bool {
        let b = self.bounds;
        x >= b.min_x
            && x <= b.max_x
            && z >= b.min_z
            && z <= b.max_z
            && point_in_ring(&self.area.polygon, x, z)
            && !self.area.holes.iter().any(|r| point_in_ring(r, x, z))
    }

    fn edge_distance(&self, x: f64, z: f64) -> f64 {
        std::iter::once(&self.area.polygon)
            .chain(&self.area.holes)
            .map(|r| ring_distance(r, x, z))
            .fold(f64::INFINITY, f64::min)
    }
}

struct Lake {
    littoral: Option<crate::park_lakes::Littoral>,
    outline: Outline,
    level: f64,
}

impl Lake {
    fn from_area(area: Area, elevation: &ElevationGrid) -> Result<Self> {
        let outline = Outline::new(area);
        let b = outline.bounds;
        // Use DEM cell centres in the lake core to avoid the ground and trees
        // on a bank entering the estimate. Small ponds use their interior.
        let m = &elevation.meta;
        let step = m.cell_size;
        let first = |min: f64, origin: f64| ((min - origin) / step - 0.5).ceil() as i64;
        let mut core = Vec::new();
        let mut interior = Vec::new();
        for iz in first(b.min_z, m.origin_z)..=first(b.max_z, m.origin_z) {
            for ix in first(b.min_x, m.origin_x)..=first(b.max_x, m.origin_x) {
                let x = m.origin_x + (ix as f64 + 0.5) * step;
                let z = m.origin_z + (iz as f64 + 0.5) * step;
                if outline.contains(x, z)
                    && let Some(y) = elevation.sample(x, z)
                {
                    interior.push(y);
                    if outline.edge_distance(x, z) >= step {
                        core.push(y);
                    }
                }
            }
        }
        // A narrow pond can fit between four grid centres. Fall back to its
        // polygon centroid, which uses the same elevation datum as the land.
        let samples = if core.is_empty() {
            &mut interior
        } else {
            &mut core
        };
        samples.sort_by(f64::total_cmp);
        let [cx, cz] = crate::geometry::ring_centroid(&outline.area.polygon);
        let level = samples
            .get(samples.len() / 2)
            .copied()
            .or_else(|| elevation.sample(cx, cz))
            .with_context(|| format!("no elevation for {}", outline.area.id))?;
        Ok(Self {
            outline,
            level,
            littoral: None,
        })
    }

    fn surface(&self) -> Structure {
        let a = &self.outline.area;
        if let Some(littoral) = &self.littoral {
            return Structure {
                name: "golden-gate-park:water".into(),
                cast: false,
                footway: false,
                kit: None,
                material: crate::data::Material {
                    surface: Some("lake-littoral".into()),
                    ..plain_material(0.17, 0.0, "sidewalk")
                },
                mesh: littoral.mesh(&a.id, self.level),
            };
        }
        let mut points = a.polygon.clone();
        let mut holes = Vec::with_capacity(a.holes.len());
        for hole in &a.holes {
            holes.push(points.len() as u32);
            points.extend(hole);
        }
        let mut indices = Vec::new();
        earcut::Earcut::<f64>::new().earcut(points.iter().copied(), &holes, &mut indices);
        let positions: Vec<_> = points.iter().map(|&[x, z]| [x, self.level, z]).collect();
        for t in indices.chunks_exact_mut(3) {
            let [a, b, c] = [
                points[t[0] as usize],
                points[t[1] as usize],
                points[t[2] as usize],
            ];
            if (b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]) {
                t.swap(1, 2);
            }
        }
        Structure {
            name: "golden-gate-park:water".into(),
            cast: false,
            footway: false,
            kit: None,
            material: crate::data::Material {
                surface: Some("inland-water".into()),
                ..plain_material(0.17, 0.0, "sidewalk")
            },
            mesh: flat_mesh(&a.id, &positions, &indices, srgb_hex(0x294043)),
        }
    }
}

pub struct Park {
    pub relief: ParkRelief,
    pub cycle_grade: Option<ParkRelief>,
    outline: Outline,
    lakes: Vec<Lake>,
    bridges: Vec<BridgeSite>,
    paths: Vec<PathSite>,
    path_bounds: Vec<Bounds>,
}

impl Park {
    pub fn load(
        repo: &Path,
        elevation: &ElevationGrid,
        bridges: Vec<BridgeSite>,
        paths: Vec<PathSite>,
    ) -> Result<Self> {
        let (greens, water) = crate::plaza::load_areas(repo)?;
        let outline = Outline::new(
            greens
                .into_iter()
                .find(|g| g.id == PARK)
                .context("Golden Gate Park footprint missing")?,
        );
        let lakes: Vec<_> = water
            .into_iter()
            .filter(|a| {
                let b = footprint_bounds(&a.polygon);
                outline.contains((b.min_x + b.max_x) * 0.5, (b.min_z + b.max_z) * 0.5)
            })
            .map(|a| Lake::from_area(a, elevation))
            .collect::<Result<_>>()?;
        ensure!(
            lakes.iter().any(|p| p.outline.area.id == BLUE_HERON),
            "Blue Heron Lake footprint missing"
        );
        Ok(Self {
            path_bounds: paths.iter().map(|p| footprint_bounds(&p.points)).collect(),
            relief: ParkRelief::load(repo)?,
            cycle_grade: None,
            outline,
            lakes,
            bridges,
            paths,
        })
    }

    /// Resolve the same mapped water identifiers as the level and island masks.
    pub fn load_littoral(&mut self, root: &Path) -> Result<()> {
        let mut surveyed = crate::park_lakes::load(root)?;
        for lake in &mut self.lakes {
            lake.littoral = Some(crate::park_lakes::for_lake(
                &mut surveyed,
                &lake.outline.area.id,
            )?);
        }
        ensure!(surveyed.is_empty(), "unmatched park lake geometry");
        Ok(())
    }

    /// Lower the DEM's hydro-flattened cells beneath their rendered water.
    /// The same cap applies to the collision ground and preserves all islands.
    pub fn ground_under_water(&self, x: f64, z: f64, y: f64) -> f64 {
        let b = self.outline.bounds;
        if x < b.min_x || x > b.max_x || z < b.min_z || z > b.max_z {
            return y;
        }
        self.lakes
            .iter()
            .filter(|l| l.outline.contains(x, z))
            .fold(y, |y, lake| y.min(lake.level - WATER_CLEARANCE_M))
    }

    pub fn lake_level_at(&self, x: f64, z: f64) -> Option<f64> {
        self.lakes
            .iter()
            .find(|lake| lake.outline.contains(x, z))
            .map(|lake| lake.level)
    }

    /// Foraging locations on two mapped lakes, at the lake mesh's own level.
    /// A complete swimming loop and both birds must clear banks and islands.
    pub fn waterfowl(&self) -> Vec<crate::vegetation::Plant> {
        use crate::vegetation::{Kind, Plant, TIP_NONE};
        let mut birds = Vec::new();
        for (id, anchor, yaw) in [
            (BLUE_HERON, [-5053.0, 1113.0], 0.65),
            ("osm-water-r2165709", [-7266.0, 924.0], 2.18),
        ] {
            let Some(lake) = self.lakes.iter().find(|lake| lake.outline.area.id == id) else {
                continue;
            };
            let [x, z] = eo_data::groundscale::plan(anchor);
            for (form, dx, dz) in [(0, 0.0, 0.0), (1, 1.72, 0.85)] {
                let (x, z) = (x + dx, z + dz);
                if !lake.outline.contains(x, z) || lake.outline.edge_distance(x, z) < 1.65 {
                    continue;
                }
                birds.push(Plant {
                    kind: Kind::Mallard(form),
                    pos: [x, lake.level, z],
                    yaw,
                    scale: [1.0; 3],
                    rank: if form == 0 { 0.11 } else { 0.59 },
                    tint: [1.0; 3],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                });
            }
        }
        birds
    }

    fn natural_lakes(&self) -> impl Iterator<Item = &Lake> {
        self.lakes.iter().filter(|lake| {
            matches!(lake.outline.area.id.trim_start_matches("osm-water-"),
                "r12908" | "r1439751" | "r1439752" | "r1439753" | "r2165709"
                | "w100844313" | "w100844604" | "w100844658" | "w910257043"
                | "w265332416" | "r2792384" | "w105078955")
        })
    }

    /// Mapped extents include each island. Constructed pools keep their original terrain.
    pub fn bank_bounds(&self) -> impl Iterator<Item = [f64; 4]> {
        self.natural_lakes().map(|lake| {
            let b = lake.outline.bounds;
            [b.min_x, b.min_z, b.max_x, b.max_z]
        })
    }

    pub fn surveyed_ground(&self, x: f64, z: f64, coarse: f64) -> f64 {
        let base = self.relief.ground(x, z, coarse);
        self.cycle_grade.as_ref().map_or(base, |g| g.ground(x, z, base))
    }

    /// The naturalistic lakes and Huntington Falls headwater reservoir. Keep the model yacht
    /// lake, casting ponds and constructed garden pools on their built finishes.
    pub fn bank_margins(&self) -> crate::park_margins::Margins {
        self.bank_margins_with_track(false)
    }

    pub fn bank_margins_with_track(&self, mown_verge: bool) -> crate::park_margins::Margins {
        let mut margins = crate::park_margins::Margins::new(self.bounds());
        for lake in self.natural_lakes() {
            for ring in std::iter::once(&lake.outline.area.polygon).chain(&lake.outline.area.holes) {
                margins.bank(ring, lake.level);
            }
        }
        for path in &self.paths {
            for rows in path.sections().windows(2) {
                margins.trail_edge(rows[1][0], rows[0][0]);
                margins.trail_edge(rows[0][4], rows[1][4]);
                if path.polo_track {
                    margins.paved_interior(rows[0][2], rows[1][2], path.width * 0.5);
                    if mown_verge {
                        for i in [0, 4] {
                            margins.mown_shoulder(rows[0][i], rows[1][i]);
                        }
                    }
                }
            }
        }
        margins
    }

    /// Keep the hilltop waterworks free of planted emergent reed beds.
    pub fn headpond_bounds(&self) -> Option<Bounds> {
        self.lakes
            .iter()
            .find(|l| l.outline.area.id == "osm-water-w105078955")
            .map(|l| l.outline.bounds)
    }

    pub fn bounds(&self) -> Bounds {
        self.outline.bounds
    }

    pub fn contains(&self, x: f64, z: f64) -> bool {
        self.outline.contains(x, z)
    }

    /// Keep tree trunks and rocks outside pedestrian corridors.
    pub fn blocks_planting(&self, x: f64, z: f64) -> bool {
        let b = self.outline.bounds;
        if x < b.min_x || x > b.max_x || z < b.min_z || z > b.max_z {
            return false;
        }
        self.paths.iter().zip(&self.path_bounds).any(|(path, b)| {
            let margin = path.width * 0.5 + 0.6;
            if x < b.min_x - margin
                || x > b.max_x + margin
                || z < b.min_z - margin
                || z > b.max_z + margin
            {
                return false;
            }
            path.points
                .windows(2)
                .any(|p| span_distance(p[0], p[1], x, z) <= path.width * 0.5 + 0.6)
        }) || self.bridges.iter().any(|bridge| {
            span_distance(bridge.ends[0], bridge.ends[1], x, z) <= bridge.clear_width * 0.5 + 0.75
        })
    }

    pub fn build(
        &self,
        land: Option<&LandCover>,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
        water: bool,
        shoreline_ground: &dyn Fn(f64, f64) -> f64,
    ) -> (Vec<Structure>, BridgeCollision, Vec<ParkTree>) {
        self.build_with_woodland(land, ground, blocked, water, shoreline_ground, true)
    }

    pub fn build_with_woodland(
        &self,
        land: Option<&LandCover>,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
        water: bool,
        shoreline_ground: &dyn Fn(f64, f64) -> f64,
        inferred_woodland: bool,
    ) -> (Vec<Structure>, BridgeCollision, Vec<ParkTree>) {
        self.build_with_track_ground(land, ground, blocked, water, shoreline_ground, inferred_woodland, None)
    }

    pub fn cycle_edge_blades(&self, lawn: &dyn Fn(f64, f64) -> f64, with_tillers: bool, mut emit: impl FnMut(crate::vegetation::Plant)) {
        for path in self.paths.iter().filter(|path| path.polo_track) {
            cycle_verge::blades(path, lawn, with_tillers, &mut emit);
        }
    }

    pub fn build_with_track_ground(
        &self,
        land: Option<&LandCover>,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
        water: bool,
        shoreline_ground: &dyn Fn(f64, f64) -> f64,
        inferred_woodland: bool,
        cycle_ground: Option<&dyn Fn(f64, f64) -> f64>,
    ) -> (Vec<Structure>, BridgeCollision, Vec<ParkTree>) {
        let base_ground = ground;
        let ground = &|x, z| self.relief.ground(x, z, base_ground(x, z));
        let base_blocked = blocked;
        let blocked = &|x, z| base_blocked(x, z) || self.blocks_planting(x, z);
        let mut structures = Vec::new();
        let mut collision = BridgeCollision::default();
        if water {
            structures.extend(self.lakes.iter().map(Lake::surface));
            let lake = self
                .lakes
                .iter()
                .find(|lake| lake.outline.area.id == BLUE_HERON)
                .expect("checked when loading");
            if let Some(shore) = lake.shore_stones(shoreline_ground, blocked, self.bridges.first())
            {
                structures.push(shore);
            }
        }
        let mut trees = Vec::new();
        if let Some(land) = land {
            if inferred_woodland {
                trees = woodland(&self.outline, land, ground, &|x, z| {
                    blocked(x, z) || self.lakes.iter().any(|l| l.outline.contains(x, z))
                });
            }
            if let Some(bridge) = self.bridges.first() {
                let lake = self
                    .lakes
                    .iter()
                    .find(|l| l.outline.area.id == BLUE_HERON)
                    .expect("checked when loading");
                structures.push(lake.understory(bridge, land, ground, blocked));
            }
        }
        let bridge_water_y = self
            .lakes
            .iter()
            .find(|l| l.outline.area.id == BLUE_HERON)
            .map(|l| l.level);
        for bridge in &self.bridges {
            structures.extend(bridge.build(ground, bridge_water_y, &mut collision));
        }
        let mut paths = MeshArrays::new("golden-gate-park:path-paving");
        let mut track = MeshArrays::new("golden-gate-park:polo-cycle-track");
        for path in &self.paths {
            let mesh = if path.polo_track {
                &mut track
            } else {
                &mut paths
            };
            let sections = path.sections();
            if let Some(lawn) = cycle_ground.filter(|_| path.polo_track) {
                let track_ground = if self.cycle_grade.is_some() { lawn } else { ground };
                let rows = sections.into_iter().map(|row| cycle_verge::seated_row(row, track_ground, lawn));
                Self::pave_rows(mesh, rows, &mut collision.deck);
            } else {
                let rows = sections.into_iter().map(|row| {
                    row.map(|[x,z]| [x, ground(x,z) + PAVEMENT_LIFT_M, z])
                });
                Self::pave_rows(mesh, rows, &mut collision.deck);
            }
        }
        for (pavement, surface) in [(paths, "park-path"), (track, "park-polo-track")] {
            if pavement.indices.is_empty() {
                continue;
            }
            structures.push(Structure {
                name: pavement.name.clone(),

                cast: false,
                footway: false,
                kit: None,
                material: crate::data::Material {
                    surface: Some(surface.into()),
                    ..plain_material(0.92, 0.0, "sidewalk")
                },
                mesh: pavement.freeze(),
            });
        }
        (structures, collision, trees)
    }
}

fn span_distance(a: [f64; 2], b: [f64; 2], x: f64, z: f64) -> f64 {
    let [dx, dz] = [b[0] - a[0], b[1] - a[1]];
    let t = ((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz).max(f64::EPSILON);
    let t = t.clamp(0.0, 1.0);
    (x - a[0] - t * dx).hypot(z - a[1] - t * dz)
}

impl PathSite {
    /// Both city road records refer to halves of the same uninterrupted cycling oval.
    pub fn restore_cycle_oval(root: &Path, paths: &mut Vec<Self>) -> Result<()> {
        let indices: Vec<_> = paths.iter().enumerate().filter(|(_, path)| path.polo_track)
            .map(|(index, _)| index).collect();
        let [first, second] = indices.as_slice() else {
            anyhow::bail!("expected both halves of the Polo Fields cycling oval");
        };
        let (a, b) = (&paths[*first], &paths[*second]);
        ensure!(a.width == b.width && a.points.last() == b.points.first()
            && b.points.last() == a.points.first(), "cycling ways must share width and endpoints");
        let file = root.join("public/data/sf/golden-gate-park-cycle-alignment.json");
        let ring: Vec<[f64; 2]> = serde_json::from_reader(std::fs::File::open(&file)
            .with_context(|| format!("opening {}", file.display()))?)?;
        ensure!(ring.len() >= 4 && ring.first() == ring.last()
            && ring.iter().flatten().all(|v| v.is_finite())
            && ring.windows(2).all(|span| span[0] != span[1]), "invalid cycling oval");
        let ring: Vec<_> = ring.into_iter().map(eo_data::groundscale::plan).collect();
        // The city rounds the original OSM nodes to the nearest decimetre.
        let same_node = |p: [f64; 2], q: [f64; 2]| {
            (p[0] - q[0]).hypot(p[1] - q[1]) < 0.08 * eo_data::groundscale::scale()
        };
        ensure!(a.points.first().is_some_and(|&q| same_node(ring[0], q))
            && b.points.first().is_some_and(|&q| ring.iter().any(|&p| same_node(p, q))),
            "full cycling oval disagrees with the city endpoints");
        paths[*first].points = ring;
        paths.remove(*second);
        Ok(())
    }

    fn sections(&self) -> Vec<[[f64; 2]; 5]> {
        let mut stations = Vec::new();
        for pair in self.points.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let d = [b[0] - a[0], b[1] - a[1]];
            let count = (d[0].hypot(d[1]) / 0.85).ceil() as usize;
            stations.extend((0..count).map(|i| {
                let t = i as f64 / count as f64;
                [a[0] + t * d[0], a[1] + t * d[1]]
            }));
        }
        stations.extend(self.points.last().copied());
        let closed = self.polo_track && stations.len() > 3 && stations.first() == stations.last();
        stations
            .iter()
            .enumerate()
            .map(|(i, &[x, z])| {
                // The repeated endpoint of a closed oval has one common cross section.
                let end = stations.len() - 1;
                let a = stations[if closed && i == 0 { end - 1 } else { i.saturating_sub(1) }];
                let b = stations[if closed && i == end { 1 } else { (i + 1).min(end) }];
                let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(f64::EPSILON);
                let offset = [
                    -(b[1] - a[1]) * self.width / (2.0 * len),
                    (b[0] - a[0]) * self.width / (2.0 * len),
                ];
                [-1.0, -0.5, 0.0, 0.5, 1.0].map(|s| [x + s * offset[0], z + s * offset[1]])
            })
            .collect()
    }
}

impl Park {
    fn pave_rows<const N: usize>(
        mesh: &mut MeshArrays, rows: impl Iterator<Item = [V3; N]>, surface: &mut Vec<Triangle>,
    ) {
        let mut rows = rows;
        let Some(mut previous) = rows.next() else { return };
        let asphalt = srgb_hex(0x7b776e);
        for (i, next) in rows.enumerate() {
            for k in 0..N - 1 {
                let [a, b, c, d] = [previous[k], previous[k + 1], next[k + 1], next[k]];
                mesh.quad(
                    a,
                    b,
                    c,
                    d,
                    shade(asphalt, 0.98 + 0.06 * tree_hash(i as i64, 0, 92)),
                );
                surface.extend([[a, b, c], [a, c, d]]);
            }
            previous = next;
        }
    }
}

impl Lake {
    fn understory(
        &self,
        bridge: &BridgeSite,
        land: &LandCover,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
    ) -> Structure {
        let [a, b] = bridge.ends;
        let [cx, cz] = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let mut mesh = MeshArrays::new("golden-gate-park:lakeshore-understory");
        // Irregular groups at the woodland edge, off the mapped footways.
        let spacing = 2.8;
        for iz in -34..=34 {
            for ix in -34..=34 {
                let hash = |s| tree_hash(ix, iz, s);
                if hash(185) > 0.51 {
                    continue;
                }
                let x = cx + (ix as f64 + hash(181)) * spacing;
                let z = cz + (iz as f64 + hash(182)) * spacing;
                let y = ground(x, z);
                if !matches!(land.class_at(x, z), 10 | 20 | 30)
                    || blocked(x, z)
                    || self.outline.contains(x, z)
                    || self.outline.edge_distance(x, z) > 24.0
                    || y < self.level - 0.06
                    || y > self.level + 9.0
                {
                    continue;
                }
                let size = 0.38 + 0.70 * hash(184);
                let color = shade(srgb_hex(0x54733b), 0.69 + 0.61 * hash(183));
                for leaf in 0..8 {
                    let phase = hash(187) * std::f64::consts::TAU + leaf as f64 * 2.39996;
                    let (s, c) = phase.sin_cos();
                    let scale = size * (0.59 + 0.46 * tree_hash(ix, iz, 200 + leaf));
                    let frond = |t: f64, offset: f64| {
                        let reach = scale * t;
                        [
                            x + c * reach - s * offset,
                            y + scale * (1.7 * t - 0.94 * t * t),
                            z + s * reach + c * offset,
                        ]
                    };
                    // Alternating tapered leaflets with a lighter midrib.
                    for i in 1..9 {
                        let t = f64::from(i) / 10.0;
                        let w = scale * (0.16 * (std::f64::consts::PI * t).sin() + 0.011);
                        for side in [-1.0, 1.0] {
                            let root = frond(t, 0.0);
                            let tip = frond(t + 0.10, side * w);
                            let base = frond(t + 0.068, 0.0);
                            let ridge = frond(t + 0.052, side * w * 0.48);
                            if side > 0.0 {
                                mesh.tri(root, ridge, tip, color);
                                mesh.tri(ridge, base, tip, shade(color, 0.84));
                            } else {
                                mesh.tri(root, tip, ridge, color);
                                mesh.tri(ridge, tip, base, shade(color, 0.84));
                            }
                        }
                    }
                }
            }
        }
        Structure {
            name: mesh.name.clone(),
            cast: false,
            footway: false,
            kit: None,
            material: plain_material(0.86, 0.0, "sidewalk"),
            mesh: mesh.freeze(),
        }
    }

    fn shore_stones(
        &self,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
        bridge: Option<&BridgeSite>,
    ) -> Option<Structure> {
        let [start, end] = bridge?.ends;
        let mut mesh = MeshArrays::new("golden-gate-park:shore-stone");
        for ring in std::iter::once(&self.outline.area.polygon).chain(&self.outline.area.holes) {
            for (i, (&a, &b)) in ring.iter().zip(ring.iter().cycle().skip(1)).enumerate() {
                let d = [b[0] - a[0], b[1] - a[1]];
                let count = (d[0].hypot(d[1]) / 1.3).ceil() as i64;
                for j in 0..count {
                    let hash = |salt| tree_hash(i as i64, j, salt);
                    let t = (j as f64 + 0.25 + hash(84) * 0.4) / count as f64;
                    let (x, z) = (a[0] + t * d[0], a[1] + t * d[1]);
                    let bridge_distance =
                        (x - (start[0] + end[0]) * 0.5).hypot(z - (start[1] + end[1]) * 0.5);
                    if !(8.0..=105.0).contains(&bridge_distance) || blocked(x, z) || hash(85) < 0.30
                    {
                        continue;
                    }
                    // Seat each stone in the same DEM bank as the path. Clamping
                    // its base to the lake level used to leave stones in mid-air.
                    let y = ground(x, z);
                    if !(self.level - 0.4..=self.level + 0.8).contains(&y) {
                        continue;
                    }
                    let r = 0.24 + hash(86) * 0.55;
                    let h = 0.12 + hash(87) * 0.30;
                    let stone = crate::rocks::Stone {
                        c: [x, y + 0.19 * h, z],
                        r: [r, h, r * (0.55 + 0.42 * hash(90))],
                        yaw: hash(89) * std::f64::consts::TAU,
                        tilt: [0.15 * (hash(92) - 0.5), 0.20 * (hash(93) - 0.5)],
                        seed: (hash(94) * u32::MAX as f64) as u32,
                        tone: shade(srgb_hex(0x656154), 0.80 + hash(88) * 0.41),
                        angular: false,
                        faceted: false,
                        bed: ([x, y - 0.03, z], [0.0, 1.0, 0.0]),
                    };
                    // Both wetting thresholds coincide with the still freshwater level.
                    crate::rocks::stone_mesh(&mut mesh, &stone, self.level, [0.0, 0.0]);
                }
            }
        }
        Some(Structure {
            name: mesh.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: crate::data::Material {
                surface: Some("lake-stone".into()),
                ..plain_material(0.95, 0.0, "facade-masonry")
            },
            mesh: mesh.freeze(),
        })
    }
}

/// The National Register nomination, section 7 (Vegetation), records small
/// single-species stands and mixed groups of Monterey cypress, Monterey pine
/// and eucalyptus. Individual stems and stand boundaries are inferred.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroveForm {
    pub species: u8,
    pub width: f32,
    pub height: f32,
    pub tint: f32,
}

impl GroveForm {
    pub fn at(x: f64, z: f64) -> Self {
        use crate::vegetation::{field, hash};
        let plan = eo_data::groundscale::scale();
        // Both the far cards and streamed meshes choose from the same surveyed
        // position, including when the city's horizontal scale changes.
        let (x, z) = (
            (x / plan * 8.0).round() / 8.0,
            (z / plan * 8.0).round() / 8.0,
        );
        let (i, j) = ((x * 8.0) as i64, (z * 8.0) as i64);
        let stand = field(x, z, 58.0, 320);
        let individual = hash(i, j, 321);
        let mix = 0.55 * stand + 0.45 * individual;
        let species = if mix < 0.43 {
            0
        } else if mix < 0.62 {
            1
        } else {
            2
        };
        let age = 0.58 + 0.54 * hash(i, j, 322) as f32;
        let spread = 0.82 + 0.38 * hash(i, j, 323) as f32;
        Self {
            species,
            width: age * spread,
            height: age * (0.88 + 0.21 * hash(i, j, 324) as f32),
            tint: 0.86 + 0.28 * hash(i, j, 325) as f32,
        }
    }

    pub fn plant(self, t: ParkTree) -> crate::vegetation::Plant {
        use crate::vegetation::{Kind, Plant, TIP_NONE, TREE_LEAF_TINT};
        Plant {
            kind: Kind::Tree(self.species),
            pos: [t.x, t.y, t.z],
            yaw: t.yaw,
            scale: [self.width, self.height, self.width],
            rank: 0.0,
            tint: TREE_LEAF_TINT[self.species as usize].map(|c| c * self.tint),
            grad: [0.0; 2],
            tip: TIP_NONE,
        }
    }
}

/// Tree sites shared by the streamed models and distant canopy.
fn woodland(
    outline: &Outline,
    land: &LandCover,
    ground: &dyn Fn(f64, f64) -> f64,
    blocked: &dyn Fn(f64, f64) -> bool,
) -> Vec<ParkTree> {
    let b = outline.bounds;
    let mut trees = Vec::new();
    const SPACING_M: f64 = 13.0;
    for iz in (b.min_z / SPACING_M).floor() as i64..=(b.max_z / SPACING_M).ceil() as i64 {
        for ix in (b.min_x / SPACING_M).floor() as i64..=(b.max_x / SPACING_M).ceil() as i64 {
            let hash = |salt| tree_hash(ix, iz, salt);
            let x = (ix as f64 + 0.1 + hash(51) * 0.8) * SPACING_M;
            let z = (iz as f64 + 0.1 + hash(52) * 0.8) * SPACING_M;
            if land.class_at(x, z) != TREE_COVER || !outline.contains(x, z) || blocked(x, z) {
                continue;
            }
            let y = ground(x, z);
            let tall = hash(54);
            trees.push(ParkTree {
                x,
                y: y - 0.14,
                z,
                scale: 1.45 + tall * 1.05,
                yaw: hash(58) * std::f64::consts::TAU,
                species: if tall > 0.72 {
                    "park-pine"
                } else if tall > 0.3 {
                    "park-oak"
                } else {
                    "park-ash"
                },
            });
        }
    }
    trees
}

/// Emit a planar quad oriented so its geometric normal aligns with `outward`.
fn oriented_quad(mesh: &mut MeshArrays, q: [V3; 4], outward: V3, color: Rgb) {
    let n = cross(sub(q[1], q[0]), sub(q[3], q[0]));
    if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] <= 1e-18 {
        return;
    }
    let dot = n[0] * outward[0] + n[1] * outward[1] + n[2] * outward[2];
    if dot >= 0.0 {
        mesh.quad(q[0], q[1], q[2], q[3], color);
    } else {
        mesh.quad(q[3], q[2], q[1], q[0], color);
    }
}

/// Emit a watertight 6-face masonry stone block (`b`: bottom loop, `t`: matching top loop),
/// orienting every face strictly outward from the block centroid.
/// Indices `1` (`s1` cheek) and `3` (`s0` cheek) can be shaded darker (`shade_ends`) or
/// omitted (`emit_end0`/`emit_end1`) when adjacent blocks butt continuously with zero seam.
#[allow(clippy::too_many_arguments)]
fn solid_block_opts(
    mesh: &mut MeshArrays,
    b: [V3; 4],
    t: [V3; 4],
    color: Rgb,
    shade_top: f64,
    shade_bot: f64,
    shade_ends: f64,
    emit_end0: bool,
    emit_end1: bool,
) {
    let mut c = [0.0; 3];
    for p in b.iter().chain(t.iter()) {
        c[0] += p[0] * 0.125;
        c[1] += p[1] * 0.125;
        c[2] += p[2] * 0.125;
    }
    let emit = |mesh: &mut MeshArrays, q: [V3; 4], col: Rgb| {
        let mid = [
            (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25,
            (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25,
            (q[0][2] + q[1][2] + q[2][2] + q[3][2]) * 0.25,
        ];
        oriented_quad(mesh, q, sub(mid, c), col);
    };
    for i in 0..4 {
        if (i == 3 && !emit_end0) || (i == 1 && !emit_end1) {
            continue;
        }
        let j = (i + 1) % 4;
        let col = if i == 1 || i == 3 {
            shade(color, shade_ends)
        } else {
            color
        };
        emit(mesh, [b[i], b[j], t[j], t[i]], col);
    }
    emit(mesh, t, shade(color, shade_top));
    emit(mesh, b, shade(color, shade_bot));
}

fn solid_block(
    mesh: &mut MeshArrays,
    b: [V3; 4],
    t: [V3; 4],
    color: Rgb,
    shade_top: f64,
    shade_bot: f64,
) {
    solid_block_opts(mesh, b, t, color, shade_top, shade_bot, 1.0, true, true);
}

fn bridge_structure(
    name: String,
    surface: &str,
    roughness: f64,
    floor_y: f64,
    mesh: MeshArrays,
) -> Structure {
    Structure {
        name,
        cast: true,
        footway: false,
        kit: None,
        material: crate::data::Material {
            surface: Some(surface.into()),
            surface_options: Some(serde_json::json!({ "floorY": floor_y })),
            ..plain_material(roughness, 0.0, "sidewalk")
        },
        mesh: mesh.freeze(),
    }
}

impl BridgeSite {
    /// Build sculpted historic stone bridge structures (`rustic-stone-bridge` or
    /// `roman-bridge`) with distinct PBR surface tags (`park-bridge-rustic`,
    /// `park-bridge-roman`, `park-bridge-cobble`, `park-bridge-brick`), 3D radial
    /// arch ring voussoirs & proud keystone, overhanging parapet capstones,
    /// flared shoreline wing-wall abutments, and cobblestone approach aprons.
    pub fn build(
        &self,
        ground: &dyn Fn(f64, f64) -> f64,
        lake_level: Option<f64>,
        collision: &mut BridgeCollision,
    ) -> Vec<Structure> {
        let [a, b] = self.ends;
        let d = [b[0] - a[0], b[1] - a[1]];
        let length = d[0].hypot(d[1]);
        let fwd = [d[0] / length, d[1] / length];
        let side = [-d[1] / length, d[0] / length];
        let grade = [ground(a[0], a[1]), ground(b[0], b[1])];
        let rustic = self.name == BRIDGE_WAYS[0].1;
        let half = self.clear_width * 0.5;
        let parapet = if rustic { 0.47 } else { 0.32 };
        let shoulder = half + parapet;
        let rise = length * if rustic { 0.11 } else { 0.065 };
        let y0 = grade[0].min(grade[1]) - 1.6;
        let floor_y = lake_level.unwrap_or(y0 + 1.6);
        // Anchor the arch springline cleanly below the lake waterline (even when
        // bank trailheads sit 3-4 m above Blue Heron Lake, as on Roman Bridge),
        // and plunge solid stone abutment footings deeply into the lakebed & banks.
        let arch_spring = match lake_level {
            Some(wl) => y0.min(wl - 0.45),
            None => y0 - 1.0,
        };
        let y_foot = arch_spring - 1.5;
        let wall_h = if rustic { 0.60 } else { 0.64 };

        let top = |s: f64| grade[0] * (1.0 - s) + grade[1] * s + 4.0 * rise * s * (1.0 - s);
        let arch = |s: f64| {
            let u = (2.0 * s - 1.0).abs();
            (arch_spring
                + (top(0.5) - arch_spring - 0.54) * (1.0 - (u / 0.78).powi(2)).max(0.0).sqrt())
                .min(top(s) - 0.42)
        };
        let p = |s: f64, v: f64, y: f64| {
            [
                a[0] + s * d[0] + v * side[0],
                y,
                a[1] + s * d[1] + v * side[1],
            ]
        };

        let mut stone_mesh = MeshArrays::new(self.name);
        let mut cobble_mesh = MeshArrays::new(&format!("{}:cobble", self.name));
        let mut brick_mesh = rustic.then(|| MeshArrays::new(&format!("{}:brick-arch", self.name)));

        let mut spans = (length / 0.55).ceil().max(13.0) as usize;
        if spans % 2 == 0 {
            spans += 1;
        }
        // Earthy SF red-chert/fieldstone base for 1893 Rustic Stone Bridge;
        // weathered warm sandstone/limestone ashlar base for 1894 Roman Bridge.
        let stone_base = srgb_hex(if rustic { 0x9a8272 } else { 0xc8bfab });
        let cobble_base = srgb_hex(0x8d877d);
        let brick_base = srgb_hex(0x8e4c3b);

        let push = |out: &mut Vec<Triangle>, q: [V3; 4]| {
            out.push([q[0], q[1], q[2]]);
            out.push([q[0], q[2], q[3]]);
        };

        // 1. Main bridge spans: cobblestone deck, vaulted arch soffit, spandrels,
        // inner parapets, collision envelopes, and Roman deck stringcourse molding.
        for i in 0..spans {
            let s0 = i as f64 / spans as f64;
            let s1 = (i + 1) as f64 / spans as f64;
            let (d0, d1) = (top(s0), top(s1));
            let (f0, f1) = (arch(s0), arch(s1));

            // Walkable collision deck keeps the exact mapped clear width.
            let col_deck = [
                p(s0, -half, d0),
                p(s0, half, d0),
                p(s1, half, d1),
                p(s1, -half, d1),
            ];
            push(&mut collision.deck, col_deck);

            // Rendered cobble deck tucks 3 cm beneath the inner parapet bases (zero light seam).
            let deck_v = half + 0.03;
            let vis_deck = [
                p(s0, -deck_v, d0),
                p(s0, deck_v, d0),
                p(s1, deck_v, d1),
                p(s1, -deck_v, d1),
            ];
            oriented_quad(
                &mut cobble_mesh,
                vis_deck,
                [0.0, 1.0, 0.0],
                shade(cobble_base, 0.94 + 0.12 * tree_hash(i as i64, 2, 68)),
            );

            // Vaulted arch barrel soffit strictly across the curved open waterway
            // (anchored below waterline at the springline piers so no soffit edge hovers).
            let block_var = 0.88 + 0.18 * tree_hash(i as i64, 2, 56);
            if f0 > arch_spring + 0.005 || f1 > arch_spring + 0.005 {
                let soffit_w = shoulder - 0.01;
                let df_ds = (f1 - f0) / ((s1 - s0) * length).max(1e-6);
                let soffit_out = [df_ds * fwd[0], -1.0, df_ds * fwd[1]];
                let soffit_q = [
                    p(s0, -soffit_w, f0),
                    p(s1, -soffit_w, f1),
                    p(s1, soffit_w, f1),
                    p(s0, soffit_w, f0),
                ];
                if let Some(brick) = brick_mesh.as_mut() {
                    oriented_quad(
                        brick,
                        soffit_q,
                        soffit_out,
                        shade(brick_base, 0.86 + 0.16 * tree_hash(i as i64, 7, 61)),
                    );
                } else {
                    oriented_quad(
                        &mut stone_mesh,
                        soffit_q,
                        soffit_out,
                        shade(stone_base, 0.82 * block_var),
                    );
                }
            }

            let wall_col = shade(stone_base, block_var);
            let wb0 = if f0 <= arch_spring + 0.02 { y_foot } else { f0 };
            let wb1 = if f1 <= arch_spring + 0.02 { y_foot } else { f1 };
            for sign in [-1.0, 1.0] {
                let outer = shoulder * sign;
                let inner = half * sign;
                let n_out = [side[0] * sign, 0.0, side[1] * sign];
                let n_in = [-n_out[0], 0.0, -n_out[2]];

                // Exterior spandrel + parapet masonry face (plunges to y_foot at abutment haunches).
                oriented_quad(
                    &mut stone_mesh,
                    [
                        p(s0, outer, wb0),
                        p(s1, outer, wb1),
                        p(s1, outer, d1 + wall_h),
                        p(s0, outer, d0 + wall_h),
                    ],
                    n_out,
                    shade(wall_col, 0.92),
                );

                // Inner parapet face tucked cleanly into the cobble deck.
                oriented_quad(
                    &mut stone_mesh,
                    [
                        p(s0, inner, d0 - 0.04),
                        p(s1, inner, d1 - 0.04),
                        p(s1, inner, d1 + wall_h),
                        p(s0, inner, d0 + wall_h),
                    ],
                    n_in,
                    shade(wall_col, 0.96),
                );

                // Parapet collision barrier matches full waist-high coping crest.
                let rail_col = [
                    p(s0, inner, d0),
                    p(s1, inner, d1),
                    p(s1, inner, d1 + wall_h + 0.16),
                    p(s0, inner, d0 + wall_h + 0.16),
                ];
                let rail_col = if sign < 0.0 {
                    rail_col
                } else {
                    [rail_col[1], rail_col[0], rail_col[3], rail_col[2]]
                };
                push(&mut collision.parapets, rail_col);

                // Roman Bridge continuous classical deck-level stringcourse molding (zero internal seams).
                if !rustic {
                    let v_in = outer - sign * 0.02;
                    let v_out = outer + sign * 0.062;
                    let v_bevel = outer + sign * 0.046;
                    let yb0 = d0 - 0.13;
                    let yb1 = d1 - 0.13;
                    let yt0 = d0 + 0.03;
                    let yt1 = d1 + 0.03;
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            p(s0, v_in, yb0),
                            p(s1, v_in, yb1),
                            p(s1, v_out, yb1),
                            p(s0, v_out, yb0),
                        ],
                        [
                            p(s0, v_in, yt0),
                            p(s1, v_in, yt1),
                            p(s1, v_bevel, yt1),
                            p(s0, v_bevel, yt0),
                        ],
                        shade(stone_base, 1.04),
                        1.08,
                        0.74,
                        0.62,
                        i == 0,
                        i + 1 == spans,
                    );
                }
            }
        }

        // Solid masonry abutment piers/haunches at both ends (s <= 0.118 and s >= 0.882),
        // plunging below the lakebed (y_foot) and anchoring 1.2 m back into both banks so
        // neither bridge soffit nor spandrel ever cuts off in mid-air above shoreline slopes.
        let bank_tuck = 1.20 / length;
        for (sa, sb) in [(-bank_tuck, 0.118), (0.882, 1.0 + bank_tuck)] {
            let y_top = top(sa.clamp(0.0, 1.0)).min(top(sb.clamp(0.0, 1.0))) - 0.08;
            let abut_w = shoulder - 0.004;
            solid_block(
                &mut stone_mesh,
                [
                    p(sa, -abut_w, y_foot),
                    p(sb, -abut_w, y_foot),
                    p(sb, abut_w, y_foot),
                    p(sa, abut_w, y_foot),
                ],
                [
                    p(sa, -abut_w, y_top),
                    p(sb, -abut_w, y_top),
                    p(sb, abut_w, y_top),
                    p(sa, abut_w, y_top),
                ],
                shade(stone_base, 0.84),
                0.90,
                0.70,
            );
        }

        // 2. Tightly-butted sculpted 3D radial arch ring voussoirs + proud trapezoidal keystone
        // (zero open vertical slits; any stepped keystone/rusticated cheeks shaded dark).
        let s_min = 0.115;
        let s_max = 0.885;
        let mut n_v = ((length * 0.90) / 0.50).round().clamp(15.0, 27.0) as usize;
        if n_v % 2 == 0 {
            n_v += 1;
        }
        let mid_v = n_v / 2;
        let arch_radial = |s: f64| -> (f64, f64) {
            let eps = 0.004;
            let sa = (s - eps).max(0.111);
            let sb = (s + eps).min(0.889);
            let ds_m = (sb - sa) * length;
            let dy = arch(sb) - arch(sa);
            let l = ds_m.hypot(dy).max(1e-6);
            (-dy / l, ds_m / l)
        };

        for vi in 0..n_v {
            let is_key = vi == mid_v;
            let vs0 = s_min + (s_max - s_min) * (vi as f64 / n_v as f64);
            let vs1 = s_min + (s_max - s_min) * ((vi + 1) as f64 / n_v as f64);
            let (r0s, r0y) = arch_radial(vs0);
            let (r1s, r1y) = arch_radial(vs1);
            let (in_y0, in_y1) = (arch(vs0), arch(vs1));
            // Tuck intrados 1.5 cm inside the barrel curve so no light leaks.
            let s_in0 = vs0 - 0.015 * r0s / length;
            let y_in0 = in_y0 - 0.015 * r0y;
            let s_in1 = vs1 - 0.015 * r1s / length;
            let y_in1 = in_y1 - 0.015 * r1y;

            for sign in [-1.0, 1.0] {
                let outer = shoulder * sign;
                let h_ring = if rustic {
                    if is_key {
                        0.55
                    } else {
                        0.38 + 0.09 * tree_hash(vi as i64, sign as i64, 301)
                    }
                } else if is_key {
                    0.54
                } else {
                    0.40
                };
                let proj = if rustic {
                    if is_key {
                        0.105
                    } else {
                        0.068 + 0.020 * tree_hash(vi as i64, sign as i64, 302)
                    }
                } else if is_key {
                    0.102
                } else {
                    0.062
                };
                let key_flare = if is_key {
                    (if rustic { 0.038 } else { 0.034 }) / length
                } else {
                    0.0
                };
                let s_out0 = (vs0 + h_ring * r0s / length - key_flare).clamp(0.01, 0.99);
                let s_out1 = (vs1 + h_ring * r1s / length + key_flare).clamp(0.01, 0.99);
                let max_y0 = if rustic {
                    top(s_out0) + wall_h - 0.03
                } else if is_key {
                    top(s_out0) + 0.04
                } else {
                    top(s_out0) - 0.14
                };
                let max_y1 = if rustic {
                    top(s_out1) + wall_h - 0.03
                } else if is_key {
                    top(s_out1) + 0.04
                } else {
                    top(s_out1) - 0.14
                };
                let y_out0 = (in_y0 + h_ring * r0y).min(max_y0);
                let y_out1 = (in_y1 + h_ring * r1y).min(max_y1);

                let v_back = outer - sign * 0.03;
                let v_front = outer + sign * proj;
                let v_col = shade(
                    stone_base,
                    if is_key {
                        1.05
                    } else {
                        0.93 + 0.12 * tree_hash(vi as i64, sign as i64, 305)
                    },
                );
                // Continuous arch ring on Roman (only keystone & ring ends emit radial cheeks);
                // stepped rusticated stones on Rustic use deeply shaded mortar cheeks (0.48x).
                let end0 = rustic || is_key || vi == 0;
                let end1 = rustic || is_key || vi + 1 == n_v;
                solid_block_opts(
                    &mut stone_mesh,
                    [
                        p(s_in0, v_back, y_in0),
                        p(s_in1, v_back, y_in1),
                        p(s_in1, v_front, y_in1),
                        p(s_in0, v_front, y_in0),
                    ],
                    [
                        p(s_out0, v_back, y_out0),
                        p(s_out1, v_back, y_out1),
                        p(s_out1, v_front, y_out1),
                        p(s_out0, v_front, y_out0),
                    ],
                    v_col,
                    1.04,
                    0.72,
                    0.48,
                    end0,
                    end1,
                );

                // Classical molded cap crown atop the Roman Bridge keystone.
                if !rustic && is_key {
                    let cap_s0 = (s_out0 - 0.020 / length).clamp(0.01, 0.99);
                    let cap_s1 = (s_out1 + 0.020 / length).clamp(0.01, 0.99);
                    let v_cap = v_front + sign * 0.020;
                    let yb = y_out0.min(y_out1) - 0.01;
                    let yt = yb + 0.055;
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            p(cap_s0, v_back, yb),
                            p(cap_s1, v_back, yb),
                            p(cap_s1, v_cap, yb),
                            p(cap_s0, v_cap, yb),
                        ],
                        [
                            p(cap_s0, v_back, yt),
                            p(cap_s1, v_back, yt),
                            p(cap_s1, v_front + sign * 0.008, yt),
                            p(cap_s0, v_front + sign * 0.008, yt),
                        ],
                        shade(stone_base, 1.07),
                        1.08,
                        0.72,
                        0.52,
                        true,
                        true,
                    );
                }
            }
        }

        // 3. Continuous sculpted overhanging parapet capstones (zero open vertical slits or
        // merlon notches: smoothly undulating rugged boulder coping on Rustic; crisp continuous
        // 2-tier molded overhanging cornice coping on Roman), spanning cleanly between corner piers.
        let cap_pad = (0.12 / length).min(0.08);
        let cap_span = (1.0 - 2.0 * cap_pad).max(0.2);
        let cap_len = if rustic { 0.88 } else { 1.15 };
        let n_caps = ((length * cap_span) / cap_len).round().max(5.0) as usize;
        for ci in 0..n_caps {
            let cs0 = cap_pad + cap_span * (ci as f64 / n_caps as f64);
            let cs1 = cap_pad + cap_span * ((ci + 1) as f64 / n_caps as f64);
            let yb0 = top(cs0) + wall_h - 0.015;
            let yb1 = top(cs1) + wall_h - 0.015;
            let first_cap = ci == 0;
            let last_cap = ci + 1 == n_caps;
            for sign in [-1.0, 1.0] {
                let outer = shoulder * sign;
                let inner = half * sign;
                let c_col = shade(
                    stone_base,
                    0.96 + 0.12 * tree_hash(ci as i64, sign as i64, 405),
                );
                if rustic {
                    // Shared-station organic stone wave so adjacent rough-hewn capstones butt
                    // continuously without bright slits or notched castle-battlement teeth.
                    let rustic_station = |k: usize| {
                        let hk = tree_hash(k as i64, sign as i64, 401);
                        let ok = tree_hash(k as i64, sign as i64, 402);
                        let tk = tree_hash(k as i64, sign as i64, 403);
                        let over_out = 0.056 + 0.022 * ok;
                        let over_in = 0.026 + 0.012 * ok;
                        let t_lo = 0.098 + 0.022 * hk;
                        let t_hi = 0.048 + 0.024 * tk;
                        (inner - sign * over_in, outer + sign * over_out, t_lo, t_hi)
                    };
                    let (v0a, v1a, tlo0, thi0) = rustic_station(ci);
                    let (v0b, v1b, tlo1, thi1) = rustic_station(ci + 1);
                    // Lower continuous overhanging rough-hewn flagstone slab.
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            p(cs0, v0a, yb0),
                            p(cs1, v0b, yb1),
                            p(cs1, v1b, yb1),
                            p(cs0, v1a, yb0),
                        ],
                        [
                            p(cs0, v0a + sign * 0.014, yb0 + tlo0),
                            p(cs1, v0b + sign * 0.014, yb1 + tlo1),
                            p(cs1, v1b - sign * 0.018, yb1 + tlo1),
                            p(cs0, v1a - sign * 0.018, yb0 + tlo0),
                        ],
                        c_col,
                        1.04,
                        0.72,
                        0.55,
                        first_cap,
                        last_cap,
                    );
                    // Upper continuous chamfered rustic boulder ridge crest.
                    let bv0a = v0a + sign * 0.036;
                    let bv1a = v1a - sign * 0.042;
                    let bv0b = v0b + sign * 0.036;
                    let bv1b = v1b - sign * 0.042;
                    let tv0a = bv0a + sign * 0.042;
                    let tv1a = bv1a - sign * 0.045;
                    let tv0b = bv0b + sign * 0.042;
                    let tv1b = bv1b - sign * 0.045;
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            p(cs0, bv0a, yb0 + tlo0 - 0.006),
                            p(cs1, bv0b, yb1 + tlo1 - 0.006),
                            p(cs1, bv1b, yb1 + tlo1 - 0.006),
                            p(cs0, bv1a, yb0 + tlo0 - 0.006),
                        ],
                        [
                            p(cs0, tv0a, yb0 + tlo0 + thi0),
                            p(cs1, tv0b, yb1 + tlo1 + thi1),
                            p(cs1, tv1b, yb1 + tlo1 + thi1),
                            p(cs0, tv1a, yb0 + tlo0 + thi0),
                        ],
                        shade(c_col, 1.03),
                        1.08,
                        0.80,
                        0.55,
                        first_cap,
                        last_cap,
                    );
                } else {
                    // Classical Roman continuous 2-tier molded overhanging cornice coping.
                    let v0 = inner - sign * 0.038;
                    let v1 = outer + sign * 0.068;
                    let t_lo = 0.062;
                    let t_hi = 0.058;
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            p(cs0, v0, yb0),
                            p(cs1, v0, yb1),
                            p(cs1, v1, yb1),
                            p(cs0, v1, yb0),
                        ],
                        [
                            p(cs0, v0, yb0 + t_lo),
                            p(cs1, v0, yb1 + t_lo),
                            p(cs1, v1, yb1 + t_lo),
                            p(cs0, v1, yb0 + t_lo),
                        ],
                        shade(c_col, 1.02),
                        1.06,
                        0.74,
                        0.58,
                        first_cap,
                        last_cap,
                    );
                    let uv0 = inner - sign * 0.018;
                    let uv1 = outer + sign * 0.036;
                    let tv0 = uv0 + sign * 0.026;
                    let tv1 = uv1 - sign * 0.028;
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            p(cs0, uv0, yb0 + t_lo - 0.005),
                            p(cs1, uv0, yb1 + t_lo - 0.005),
                            p(cs1, uv1, yb1 + t_lo - 0.005),
                            p(cs0, uv1, yb0 + t_lo - 0.005),
                        ],
                        [
                            p(cs0, tv0, yb0 + t_lo + t_hi),
                            p(cs1, tv0, yb1 + t_lo + t_hi),
                            p(cs1, tv1, yb1 + t_lo + t_hi),
                            p(cs0, tv1, yb0 + t_lo + t_hi),
                        ],
                        shade(c_col, 1.05),
                        1.10,
                        0.84,
                        0.58,
                        first_cap,
                        last_cap,
                    );
                }
            }
        }

        // 4. Corner piers, flared shoreline wing-wall abutments, terminal stone newel piers,
        // and flared cobblestone approach aprons at BOTH shoreline ends.
        let flare = if rustic {
            26.0_f64.to_radians()
        } else {
            24.0_f64.to_radians()
        };
        let wing_len = if rustic { 2.25 } else { 2.10 };
        let apron_len = 1.65_f64.min(length * 0.25);

        for (end_idx, out_dir) in [(0usize, -1.0_f64), (1usize, 1.0_f64)] {
            let e_pt = self.ends[end_idx];
            let fwd_e = [out_dir * fwd[0], out_dir * fwd[1]];

            // 4a. Flared cobblestone approach apron blending bridge end cleanly onto bank.
            let apron_steps = 4usize;
            let apron_xy = |u: f64, v_signed: f64| {
                [
                    e_pt[0] + u * fwd_e[0] + v_signed * side[0],
                    e_pt[1] + u * fwd_e[1] + v_signed * side[1],
                ]
            };
            let apron_y = |u: f64, v_signed: f64, t: f64| {
                if t <= 1e-6 {
                    return grade[end_idx];
                }
                let [wx, wz] = apron_xy(u, v_signed);
                let g = ground(wx, wz);
                let target = g + 0.050 * (1.0 - 0.70 * t);
                let blend = t * t * (3.0 - 2.0 * t);
                grade[end_idx] * (1.0 - blend) + target * blend
            };
            let apron_hw = |u: f64| half + 0.03 + (u - 0.34).max(0.0) * flare.tan();
            for k in 0..apron_steps {
                let t0 = k as f64 / apron_steps as f64;
                let t1 = (k + 1) as f64 / apron_steps as f64;
                let (u0, u1) = (apron_len * t0, apron_len * t1);
                let (hw0, hw1) = (apron_hw(u0), apron_hw(u1));
                let c00 = apron_xy(u0, -hw0);
                let c10 = apron_xy(u1, -hw1);
                let c11 = apron_xy(u1, hw1);
                let c01 = apron_xy(u0, hw0);
                let y00 = apron_y(u0, -hw0, t0);
                let y10 = apron_y(u1, -hw1, t1);
                let y11 = apron_y(u1, hw1, t1);
                let y01 = apron_y(u0, hw0, t0);
                let col = shade(
                    cobble_base,
                    0.93 + 0.11 * tree_hash(end_idx as i64 * 10 + k as i64, 5, 73),
                );
                let skirt = 0.14;
                solid_block(
                    &mut cobble_mesh,
                    [
                        [c00[0], y00 - skirt, c00[1]],
                        [c10[0], y10 - skirt, c10[1]],
                        [c11[0], y11 - skirt, c11[1]],
                        [c01[0], y01 - skirt, c01[1]],
                    ],
                    [
                        [c00[0], y00, c00[1]],
                        [c10[0], y10, c10[1]],
                        [c11[0], y11, c11[1]],
                        [c01[0], y01, c01[1]],
                    ],
                    col,
                    1.0,
                    0.75,
                );
            }

            // 4b. Left & right corner piers, flared wing walls, and terminal shore piers.
            for sign in [-1.0_f64, 1.0_f64] {
                let lat_e = [sign * side[0], sign * side[1]];
                let pt_e = |u: f64, v: f64, y: f64| {
                    [
                        e_pt[0] + u * fwd_e[0] + v * lat_e[0],
                        y,
                        e_pt[1] + u * fwd_e[1] + v * lat_e[1],
                    ]
                };

                // Corner bridge pier / classical pilaster at transition to wing wall.
                let pier_out = if rustic { 0.085 } else { 0.105 };
                let pier_u0 = -0.14;
                let pier_u1 = 0.40;
                let pier_v0 = half - 0.01;
                let pier_v1 = shoulder + pier_out;
                let pier_c = pt_e(0.5 * (pier_u0 + pier_u1), 0.5 * (pier_v0 + pier_v1), 0.0);
                let pier_bot = (ground(pier_c[0], pier_c[2]) - 1.40).min(y_foot);
                let pier_top = grade[end_idx] + wall_h + if rustic { 0.14 } else { 0.18 };
                let pier_col = shade(
                    stone_base,
                    0.96 + 0.08 * tree_hash(end_idx as i64, sign as i64, 501),
                );
                solid_block(
                    &mut stone_mesh,
                    [
                        pt_e(pier_u0, pier_v0, pier_bot),
                        pt_e(pier_u1, pier_v0, pier_bot),
                        pt_e(pier_u1, pier_v1, pier_bot),
                        pt_e(pier_u0, pier_v1, pier_bot),
                    ],
                    [
                        pt_e(pier_u0, pier_v0, pier_top),
                        pt_e(pier_u1, pier_v0, pier_top),
                        pt_e(pier_u1, pier_v1, pier_top),
                        pt_e(pier_u0, pier_v1, pier_top),
                    ],
                    pier_col,
                    1.06,
                    0.75,
                );
                // Overhanging pier cap + chamfered crown block.
                let po = if rustic { 0.055 } else { 0.068 };
                let pc_h = if rustic { 0.10 } else { 0.07 };
                solid_block(
                    &mut stone_mesh,
                    [
                        pt_e(pier_u0 - po, pier_v0 - po * 0.5, pier_top - 0.01),
                        pt_e(pier_u1 + po, pier_v0 - po * 0.5, pier_top - 0.01),
                        pt_e(pier_u1 + po, pier_v1 + po, pier_top - 0.01),
                        pt_e(pier_u0 - po, pier_v1 + po, pier_top - 0.01),
                    ],
                    [
                        pt_e(pier_u0 - po * 0.6, pier_v0 - po * 0.3, pier_top + pc_h),
                        pt_e(pier_u1 + po * 0.6, pier_v0 - po * 0.3, pier_top + pc_h),
                        pt_e(pier_u1 + po * 0.6, pier_v1 + po * 0.6, pier_top + pc_h),
                        pt_e(pier_u0 - po * 0.6, pier_v1 + po * 0.6, pier_top + pc_h),
                    ],
                    shade(pier_col, 1.04),
                    1.10,
                    0.74,
                );
                // Stepped stone crown atop corner pier.
                let crown_in = 0.07;
                let crown_h = if rustic { 0.065 } else { 0.075 };
                solid_block(
                    &mut stone_mesh,
                    [
                        pt_e(pier_u0 + 0.01, pier_v0 + 0.02, pier_top + pc_h - 0.005),
                        pt_e(pier_u1 - 0.01, pier_v0 + 0.02, pier_top + pc_h - 0.005),
                        pt_e(pier_u1 - 0.01, pier_v1 - 0.01, pier_top + pc_h - 0.005),
                        pt_e(pier_u0 + 0.01, pier_v1 - 0.01, pier_top + pc_h - 0.005),
                    ],
                    [
                        pt_e(pier_u0 + crown_in, pier_v0 + crown_in, pier_top + pc_h + crown_h),
                        pt_e(pier_u1 - crown_in, pier_v0 + crown_in, pier_top + pc_h + crown_h),
                        pt_e(pier_u1 - crown_in, pier_v1 - crown_in, pier_top + pc_h + crown_h),
                        pt_e(pier_u0 + crown_in, pier_v1 - crown_in, pier_top + pc_h + crown_h),
                    ],
                    shade(pier_col, 1.07),
                    1.12,
                    0.82,
                );

                // Flared shoreline wing-wall abutment descending smoothly into bank.
                let w_dir = [
                    flare.cos() * fwd_e[0] + flare.sin() * lat_e[0],
                    flare.cos() * fwd_e[1] + flare.sin() * lat_e[1],
                ];
                let w_out = [
                    -flare.sin() * fwd_e[0] + flare.cos() * lat_e[0],
                    -flare.sin() * fwd_e[1] + flare.cos() * lat_e[1],
                ];
                let w_origin = [
                    e_pt[0] + 0.34 * fwd_e[0] + half * lat_e[0],
                    e_pt[1] + 0.34 * fwd_e[1] + half * lat_e[1],
                ];
                let pt_w = |l: f64, t_off: f64, y: f64| {
                    [
                        w_origin[0] + l * w_dir[0] + t_off * w_out[0],
                        y,
                        w_origin[1] + l * w_dir[1] + t_off * w_out[1],
                    ]
                };
                let tip_pt = pt_w(wing_len, parapet * 0.5, 0.0);
                let g_tip = ground(tip_pt[0], tip_pt[2]);
                let start_top = grade[end_idx] + wall_h - 0.02;
                let end_top = (g_tip + 0.44)
                    .min(start_top - 0.14)
                    .max(g_tip + 0.28);

                let wing_segs = 4usize;
                for wi in 0..wing_segs {
                    let f0 = wi as f64 / wing_segs as f64;
                    let f1 = (wi + 1) as f64 / wing_segs as f64;
                    let (l0, l1) = (wing_len * f0, wing_len * f1);
                    let ht0 = start_top * (1.0 - f0) + end_top * f0;
                    let ht1 = start_top * (1.0 - f1) + end_top * f1;
                    let mid_w = pt_w(0.5 * (l0 + l1), parapet * 0.5, 0.0);
                    let w_bot = (ground(mid_w[0], mid_w[2]) - 1.40).min(y_foot + 0.35);
                    let w_col = shade(
                        stone_base,
                        0.92 + 0.12 * tree_hash(end_idx as i64 * 10 + wi as i64, sign as i64, 520),
                    );
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            pt_w(l0, 0.0, w_bot),
                            pt_w(l1, 0.0, w_bot),
                            pt_w(l1, parapet, w_bot),
                            pt_w(l0, parapet, w_bot),
                        ],
                        [
                            pt_w(l0, 0.0, ht0),
                            pt_w(l1, 0.0, ht1),
                            pt_w(l1, parapet, ht1),
                            pt_w(l0, parapet, ht0),
                        ],
                        w_col,
                        1.04,
                        0.74,
                        0.68,
                        wi == 0,
                        wi + 1 == wing_segs,
                    );
                    // Wing-wall inner collision barrier oriented inward toward the approach walkway.
                    let mut w_col_q = [
                        pt_w(l0, 0.0, w_bot.max(ht0 - 1.2)),
                        pt_w(l1, 0.0, w_bot.max(ht1 - 1.2)),
                        pt_w(l1, 0.0, ht1 + 0.14),
                        pt_w(l0, 0.0, ht0 + 0.14),
                    ];
                    let wn = cross(sub(w_col_q[1], w_col_q[0]), sub(w_col_q[3], w_col_q[0]));
                    if wn[0] * (-w_out[0]) + wn[2] * (-w_out[1]) < 0.0 {
                        w_col_q = [w_col_q[1], w_col_q[0], w_col_q[3], w_col_q[2]];
                    }
                    push(&mut collision.parapets, w_col_q);

                    // Continuous overhanging wing-wall coping capstone (zero vertical slits).
                    let wo = if rustic { 0.055 } else { 0.060 };
                    let cap_h = if rustic { 0.12 } else { 0.10 };
                    solid_block_opts(
                        &mut stone_mesh,
                        [
                            pt_w(l0, -wo * 0.6, ht0 - 0.015),
                            pt_w(l1, -wo * 0.6, ht1 - 0.015),
                            pt_w(l1, parapet + wo, ht1 - 0.015),
                            pt_w(l0, parapet + wo, ht0 - 0.015),
                        ],
                        [
                            pt_w(l0, -wo * 0.25, ht0 + cap_h),
                            pt_w(l1, -wo * 0.25, ht1 + cap_h),
                            pt_w(l1, parapet + wo * 0.55, ht1 + cap_h),
                            pt_w(l0, parapet + wo * 0.55, ht0 + cap_h),
                        ],
                        shade(w_col, 1.06),
                        1.10,
                        0.74,
                        0.58,
                        wi == 0,
                        wi + 1 == wing_segs,
                    );
                }

                // Grounded terminal shoreline newel pier / stone bollard at flared wing end.
                let tip_len = if rustic { 0.56 } else { 0.46 };
                let tl0 = wing_len - 0.06;
                let tl1 = wing_len + tip_len;
                let tw0 = -0.06;
                let tw1 = parapet + 0.10;
                let tip_bot = (g_tip - 1.45).min(y_foot + 0.45);
                let tip_top = end_top + if rustic { 0.16 } else { 0.18 };
                let tip_col = shade(stone_base, 0.98);
                solid_block(
                    &mut stone_mesh,
                    [
                        pt_w(tl0, tw0, tip_bot),
                        pt_w(tl1, tw0, tip_bot),
                        pt_w(tl1, tw1, tip_bot),
                        pt_w(tl0, tw1, tip_bot),
                    ],
                    [
                        pt_w(tl0, tw0, tip_top),
                        pt_w(tl1, tw0, tip_top),
                        pt_w(tl1, tw1, tip_top),
                        pt_w(tl0, tw1, tip_top),
                    ],
                    tip_col,
                    1.06,
                    0.74,
                );
                let to = 0.05;
                let tc_h = if rustic { 0.09 } else { 0.075 };
                solid_block(
                    &mut stone_mesh,
                    [
                        pt_w(tl0 - to, tw0 - to, tip_top - 0.01),
                        pt_w(tl1 + to, tw0 - to, tip_top - 0.01),
                        pt_w(tl1 + to, tw1 + to, tip_top - 0.01),
                        pt_w(tl0 - to, tw1 + to, tip_top - 0.01),
                    ],
                    [
                        pt_w(tl0 + 0.03, tw0 + 0.03, tip_top + tc_h),
                        pt_w(tl1 - 0.03, tw0 + 0.03, tip_top + tc_h),
                        pt_w(tl1 - 0.03, tw1 - 0.03, tip_top + tc_h),
                        pt_w(tl0 + 0.03, tw1 - 0.03, tip_top + tc_h),
                    ],
                    shade(tip_col, 1.06),
                    1.12,
                    0.76,
                );
            }
        }

        let mut out = Vec::with_capacity(if rustic { 3 } else { 2 });
        out.push(bridge_structure(
            self.name.into(),
            if rustic {
                "park-bridge-rustic"
            } else {
                "park-bridge-roman"
            },
            if rustic { 0.90 } else { 0.86 },
            floor_y,
            stone_mesh,
        ));
        out.push(bridge_structure(
            format!("{}:cobble", self.name),
            "park-bridge-cobble",
            0.88,
            floor_y,
            cobble_mesh,
        ));
        if let Some(brick) = brick_mesh {
            out.push(bridge_structure(
                format!("{}:brick-arch", self.name),
                "park-bridge-brick",
                0.90,
                floor_y,
                brick,
            ));
        }
        out
    }
}

#[cfg(test)]
mod grove_tests {
    use super::*;

    #[test]
    fn both_sides_of_the_cycling_oval_meet_at_its_closing_station() {
        let root = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&root).unwrap();
        let mut paths: Vec<_> = ["476283407", "476283408"].into_iter().map(|id| PathSite {
            polo_track: true,
            points: city.roads.iter().find(|road| road.id == id).unwrap().points64.clone(),
            width: 1.0, // Fixture width in world units.
        }).collect();
        let mapped_segments: usize = paths.iter().map(|path| path.points.len() - 1).sum();
        PathSite::restore_cycle_oval(&root.repo_root, &mut paths).unwrap();
        assert_eq!(paths.len(), 1);
        let path = &paths[0];
        assert!(path.points.len() - 1 > mapped_segments);
        let rows = path.sections();
        assert_eq!(rows.first(), rows.last(), "both pavement rims must join without a wedge");
        assert!(rows.iter().all(|row| {
            let [x, z] = [row[4][0] - row[0][0], row[4][1] - row[0][1]];
            (x.hypot(z) - path.width).abs() < 1e-9
        }));
    }

    #[test]
    fn lakeside_groves_mix_three_repeatable_crowns_at_human_scale() {
        let scale = eo_data::groundscale::scale();
        let mut counts = [0; 3];
        for ix in 0..28 {
            for iz in 0..18 {
                let (x, z) = (
                    (-5220.0 + 9.0 * ix as f64) * scale,
                    (990.0 + 11.0 * iz as f64) * scale,
                );
                let f = GroveForm::at(x, z);
                assert_eq!(f, GroveForm::at(x as f32 as f64, z as f32 as f64));
                counts[f.species as usize] += 1;
                let (h, r) = crate::vegetation::FAR_TREE_SIZE[f.species as usize];
                assert!(
                    (7.0..45.0).contains(&(f.height * h)) && (2.5..15.0).contains(&(f.width * r))
                );
            }
        }
        assert!(
            counts.iter().all(|&n| n > 10),
            "lakeshore species counts {counts:?}"
        );
    }

    #[test]
    fn rustic_and_roman_bridges_emit_distinct_4k_surfaces_sculpted_details_and_intact_collision() {
        let lake_y = 66.25;
        // High shoreline banks (3.2 m above Blue Heron Lake, matching Roman Bridge) so the test
        // also proves abutments and arch springlines anchor deeply below lake_y with zero hover.
        let ground = |x: f64, _z: f64| lake_y + 3.20 + 0.015 * x;

        for (name, want_stone, want_brick) in [
            (BRIDGE_WAYS[0].1, "park-bridge-rustic", true),
            (BRIDGE_WAYS[1].1, "park-bridge-roman", false),
        ] {
            let site = BridgeSite {
                name,
                ends: [[0.0, 0.0], [16.0, 0.0]],
                clear_width: 3.4,
            };
            let mut col = BridgeCollision::default();
            let parts = site.build(&ground, Some(lake_y), &mut col);

            let surfaces: Vec<Option<&str>> = parts
                .iter()
                .map(|s| s.material.surface.as_deref())
                .collect();
            assert!(
                surfaces.contains(&Some(want_stone)),
                "{name}: missing {want_stone} in {surfaces:?}"
            );
            assert!(
                surfaces.contains(&Some("park-bridge-cobble")),
                "{name}: missing park-bridge-cobble in {surfaces:?}"
            );
            assert_eq!(
                surfaces.contains(&Some("park-bridge-brick")),
                want_brick,
                "{name}: unexpected brick arch surface presence in {surfaces:?}"
            );

            for part in &parts {
                assert_eq!(
                    part.material
                        .surface_options
                        .as_ref()
                        .and_then(|o| o.get("floorY"))
                        .and_then(|v| v.as_f64()),
                    Some(lake_y),
                    "{}: floorY must carry exact lake waterline",
                    part.name
                );
                assert!(part.mesh.triangles() > 0, "{} has no triangles", part.name);
                assert!(
                    part.mesh.positions.iter().all(|v| v.is_finite())
                        && part.mesh.normals.iter().all(|v| v.is_finite()),
                    "{} has non-finite geometry",
                    part.name
                );
                for n in part.mesh.normals.chunks_exact(3) {
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    assert!((len - 1.0).abs() < 1e-3, "{} non-unit normal {n:?}", part.name);
                }
            }

            // Verify sculpted architecture & deep below-waterline anchoring on the primary masonry mesh.
            let stone = &parts[0].mesh;
            let half = site.clear_width * 0.5;
            let shoulder = half + if want_brick { 0.47 } else { 0.32 };
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_abs_z_mid = 0.0_f32;
            let mut max_abs_z_wing = 0.0_f32;
            for p in stone.positions.chunks_exact(3) {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_y = min_y.min(p[1]);
                if (6.5..=9.5).contains(&p[0]) {
                    max_abs_z_mid = max_abs_z_mid.max(p[2].abs());
                }
                if p[0] < -0.5 || p[0] > 16.5 {
                    max_abs_z_wing = max_abs_z_wing.max(p[2].abs());
                }
            }
            assert!(
                f64::from(min_y) < lake_y - 1.5,
                "{name}: masonry abutments must plunge below lake waterline ({min_y:.2} vs {lake_y:.2})"
            );
            if want_brick {
                let brick_min_y = parts[2]
                    .mesh
                    .positions
                    .chunks_exact(3)
                    .map(|p| p[1])
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    f64::from(brick_min_y) < lake_y,
                    "{name}: brick arch soffit must reach cleanly below waterline ({brick_min_y:.2} vs {lake_y:.2})"
                );
            }
            assert!(
                min_x < -1.8 && max_x > 17.8,
                "{name}: flared wing walls must extend cleanly onto both banks (x in {min_x:.2}..{max_x:.2})"
            );
            assert!(
                f64::from(max_abs_z_mid) > shoulder + 0.08,
                "{name}: keystone/voussoirs & capstones must protrude past spandrel shoulder ({max_abs_z_mid:.3} vs {shoulder:.3})"
            );
            assert!(
                f64::from(max_abs_z_wing) > shoulder + 0.55,
                "{name}: wing walls must flare outward past shoulder ({max_abs_z_wing:.3} vs {shoulder:.3})"
            );

            // Verify cobblestone approach aprons extend beyond both ends of the span.
            let cobble = &parts[1].mesh;
            let c_min_x = cobble.positions.chunks_exact(3).map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let c_max_x = cobble.positions.chunks_exact(3).map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            assert!(
                c_min_x < -1.0 && c_max_x > 17.0,
                "{name}: cobble approach aprons must extend past bridge ends ({c_min_x:.2}..{c_max_x:.2})"
            );

            // Verify collision deck & parapets stay intact and continuous across the clear width.
            assert!(col.deck.len() >= 26, "{name}: collision deck too sparse");
            assert!(col.parapets.len() >= 52, "{name}: collision parapets too sparse");
            for tri in &col.deck {
                let n = cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]));
                assert!(n[1] > 0.0, "{name}: collision deck triangle must face upward");
                for v in tri {
                    assert!(
                        v[2].abs() <= half + 1e-6,
                        "{name}: deck collision width exceeded clear_width ({v:?})"
                    );
                }
            }
        }
    }
}
