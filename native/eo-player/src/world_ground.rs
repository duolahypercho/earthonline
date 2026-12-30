//! Composite world ground provider (`WorldGround`):
//!
//! Combines:
//! 1. The city's high-resolution ground (`StreetGround` or `ElevationGround`)
//!    inside the local elevation grid;
//! 2. In-city 1 m / 2 m hill relief — from the live rendered `eo_data::detail_ground`
//!    provider when present (matching `eo-render/src/terrain_detail.rs` verbatim),
//!    or directly from cooked `eo_hills::relief::Relief` (`<cache>/hills/relief-v1.bin`)
//!    for headless physics tests and dedicated servers — with adaptive per-tile
//!    heightfield spacing (`tile_spacing_m`) aligned directly to the 2 m / 2.5 m
//!    relief lattice;
//! 3. Solid collision triangles (`OutcropColliders`) for placed CC0 scanned rock
//!    outcrops (`eo_landmarks::rocks::scan`, `--hill-outcrops` and coastal bluffs)
//!    merged into `SurfaceMesh` per tile;
//! 4. A regional/planetary DEM fallback (`RegionalDem`, by default `FarshoreDem`
//!    wrapping `eo_farshore::FarTerrain`) outside the SF elevation grid and across
//!    coastal nodata holes, with a smooth C1 border blend over the outer two grid
//!    cells so Marin Headlands, Mount Tamalpais, Angel Island, East Bay hills and
//!    San Bruno Mountain all have solid collision floors.
//!
//! `RegionalDem` is intentionally minimal so future planetary DEM tile streaming
//! (e.g. Copernicus GLO-30 / national LiDAR tiles) plugs into the exact same
//! `WorldGround` pipeline.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use eo_data::{ElevationGrid, SEA_FLOOR_Y};
use eo_landmarks::rocks::scan::{self, Library, Placed};

use crate::tuning;
use crate::world::{GroundProvider, SurfaceMesh, TILE_SIZE_M, TileKey};

/// Width of the border blend band inside the city elevation grid's outermost
/// cell centres, in grid cells.
pub const BORDER_BLEND_CELLS: f64 = 2.0;

/// Diagnostic kill switch (`--no-mountain-collision`) that restores the legacy
/// SF-grid-only ground provider for A/B measurement and verification.
pub fn mountain_collision_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == "--no-mountain-collision"))
}

/// Regional or planetary DEM height source beyond the local city elevation grid.
///
/// Implementations return drawn game `y` (plan scale and height scale already
/// applied) at game `(x, z)`, or `None` outside the source's coverage.
pub trait RegionalDem: Send + Sync {
    fn sample_game(&self, x: f64, z: f64) -> Option<f64>;
}

/// A fixed generation of the planetary near surface for a city collision
/// cook. Keep the existing inner street provider and border blend in
/// WorldGround. A miss delegates to optional far-shore coverage, or None
/// so the caller can wait for detail before admitting a body.
pub struct PlanetDem {
    surface: Surface,
    frame: eo_data::geo::GeoFrame,
    fallback: Option<Arc<dyn RegionalDem>>,
}

enum Surface {
    Fixed(eo_data::planet::NearSurface),
    // The SF physics island stays at the player even while the camera
    // visits another continent. Only collision cooks outside SF use this
    // bounded working set. Source rasters are shared with the view.
    City { grid: Arc<ElevationGrid>, stream: std::sync::Mutex<eo_data::planet::Stream> },
}

impl PlanetDem {
    pub fn city(terrain: Arc<eo_data::planet::Terrain>, grid: Arc<ElevationGrid>, frame: eo_data::geo::GeoFrame,
                fallback: Option<Arc<dyn RegionalDem>>) -> anyhow::Result<Self> {
        use eo_data::planet::{Stream, TileStore};
        let stream = Stream::new(TileStore::new(terrain,None),640)?;
        Ok(Self { surface: Surface::City { grid, stream: std::sync::Mutex::new(stream) }, frame, fallback })
    }

    pub fn new(surface: eo_data::planet::NearSurface, frame: eo_data::geo::GeoFrame, fallback: Option<Arc<dyn RegionalDem>>) -> Self {
        Self { surface: Surface::Fixed(surface), frame, fallback }
    }
}

impl RegionalDem for PlanetDem {
    fn sample_game(&self, x: f64, z: f64) -> Option<f64> {
        let (lat, lon) = self.frame.lat_lon(x, z);
        let p = eo_data::planet::GeoPos::new(lat, lon, 0.0)?;
        match &self.surface {
            Surface::Fixed(surface) => surface.sample_msl(p),
            Surface::City { grid, stream } => {
                // Preserve surveyed water and nodata policy inside the city.
                if grid.sample(x,z).is_some() { return self.fallback.as_ref()?.sample_game(x,z); }
                let mut stream = stream.lock().ok()?;
                let id = eo_data::planet::CellId::at(p,eo_data::planet::DETAIL_LEVEL)?;
                if stream.focus() != Some(id) {
                    stream.pump(p,id,640).ok()?;
                }
                stream.detail_surface(p)?.geodetic().map(|v| v.height()-stream.store().geoid_m())
            }
        }
            .map(|h| eo_data::groundscale::lift_by(h + eo_data::SEA_LEVEL_Y, self.frame.height_scale))
            .or_else(|| self.fallback.as_ref()?.sample_game(x, z))
    }
}

/// Cooked USGS 3DEP regional terrain (`eo_farshore::FarTerrain`) as a
/// [`RegionalDem`], matching `farshore.wgsl`'s `fs_lift(fs_height)` sampling.
pub struct FarshoreDem {
    terrain: Arc<eo_farshore::FarTerrain>,
    plan_scale: f64,
    height_scale: f64,
    /// Extent in game metres: `[min_x, min_z, max_x, max_z]`.
    extent: [f64; 4],
}

impl FarshoreDem {
    /// Wrap a cooked farshore terrain at the process's current ground plan and
    /// height scales (`eo_data::groundscale`).
    pub fn new(terrain: Arc<eo_farshore::FarTerrain>) -> Self {
        Self::with_scales(
            terrain,
            eo_data::groundscale::scale(),
            eo_data::groundscale::height_scale(),
        )
    }

    /// Wrap a cooked farshore terrain with explicit plan and height scales.
    pub fn with_scales(
        terrain: Arc<eo_farshore::FarTerrain>,
        plan_scale: f64,
        height_scale: f64,
    ) -> Self {
        let h = &terrain.header;
        let extent = [
            h.origin_x * plan_scale,
            h.origin_z * plan_scale,
            (h.origin_x + h.width as f64 * h.texel_m) * plan_scale,
            (h.origin_z + h.height as f64 * h.texel_m) * plan_scale,
        ];
        Self { terrain, plan_scale, height_scale, extent }
    }

    pub fn terrain(&self) -> &Arc<eo_farshore::FarTerrain> {
        &self.terrain
    }

    pub fn extent(&self) -> [f64; 4] {
        self.extent
    }
}

impl RegionalDem for FarshoreDem {
    fn sample_game(&self, x: f64, z: f64) -> Option<f64> {
        if !(x >= self.extent[0]
            && x <= self.extent[2]
            && z >= self.extent[1]
            && z <= self.extent[3])
        {
            return None;
        }
        let y = self.terrain.sample_game(x, z, self.plan_scale, self.height_scale);
        y.is_finite().then_some(y)
    }
}

/// Headless 2 m hill-relief sampler backed directly by `eo_hills::relief::Relief`
/// (`<cache>/hills/relief-v1.bin`). Matches `eo-render/src/terrain_detail.rs`'s
/// block selection (`COOKED_BUILT_MAX`, `COOKED_RELIEF_MIN`, `COOKED_GREEN_MIN`
/// via `eo_landmarks::ground_cover`), edge fade (`EDGE_FADE_M = 24 m`), `cell_tri`
/// interpolation and `±MAX_RELIEF_M` clamp when the renderer's
/// `eo_data::detail_ground` is not installed (headless tests and dedicated servers).
pub struct HillRelief {
    relief: Arc<eo_hills::relief::Relief>,
    cover: Option<Arc<eo_landmarks::ground_cover::GroundCover>>,
    kept: HashSet<(i64, i64)>,
    origin_x: f64,
    origin_z: f64,
    step_m: f64,
    patch_m: f64,
    edge_fade_m: f64,
    height_scale: f64,
}

impl HillRelief {
    /// Block-selection constants mirrored from `eo-render/src/terrain_detail.rs`.
    pub const COOKED_BUILT_MAX: f32 = 0.2;
    pub const COOKED_RELIEF_MIN: f32 = 0.5;
    pub const COOKED_GREEN_MIN: f64 = 0.5;
    pub const EDGE_FADE_M: f64 = 24.0;
    pub const OPEN_TONES: [&'static str; 6] = [
        "wildGrass",
        "dryGrass",
        "wildScrub",
        "understory",
        "bareEarth",
        "bareRock",
    ];

    fn is_hill_tone(tone: &str) -> bool {
        Self::OPEN_TONES.contains(&tone) || tone == "grass"
    }

    /// Wrap cooked hill relief at the process's current ground plan and height scales.
    pub fn new(relief: Arc<eo_hills::relief::Relief>) -> Self {
        Self::with_scales(
            relief,
            eo_data::groundscale::scale(),
            eo_data::groundscale::height_scale(),
        )
    }

    fn load_ground_cover() -> Option<Arc<eo_landmarks::ground_cover::GroundCover>> {
        static COVER: OnceLock<Option<Arc<eo_landmarks::ground_cover::GroundCover>>> =
            OnceLock::new();
        COVER
            .get_or_init(|| {
                let paths = eo_data::DataPaths::discover().ok()?;
                eo_landmarks::ground_cover::GroundCover::load(&paths.repo_root)
                    .ok()
                    .map(Arc::new)
            })
            .clone()
    }

    /// Wrap cooked hill relief with explicit plan and height scales.
    pub fn with_scales(
        relief: Arc<eo_hills::relief::Relief>,
        plan_scale: f64,
        height_scale: f64,
    ) -> Self {
        let h = relief.header();
        let patch_cells = h.patch_cells as i64;
        let pw = (h.grid_width as i64) / patch_cells;
        let ph = (h.grid_height as i64) / patch_cells;
        let cell = h.cell_m * plan_scale;
        let step_m = cell / h.steps as f64;
        let patch_m = h.patch_cells as f64 * cell;
        let origin_x = h.origin_x * plan_scale;
        let origin_z = h.origin_z * plan_scale;
        let mut on_deck: HashSet<(i64, i64)> = HashSet::new();
        for (i, j) in eo_data::decks::table().into_iter().flat_map(|t| t.cells()) {
            let (i, j) = (i as i64, j as i64);
            for ki in [i / patch_cells, (i - 1).div_euclid(patch_cells)] {
                for kj in [j / patch_cells, (j - 1).div_euclid(patch_cells)] {
                    on_deck.insert((ki, kj));
                }
            }
        }
        let cover = Self::load_ground_cover();
        let green = |k: &(i64, i64)| -> f64 {
            let Some(c) = cover.as_deref() else {
                return 0.0;
            };
            let (x0, z0) = (origin_x + k.0 as f64 * patch_m, origin_z + k.1 as f64 * patch_m);
            let hit = (0..16)
                .filter(|s| {
                    let sx = x0 + ((s % 4) as f64 + 0.5) * patch_m / 4.0;
                    let sz = z0 + ((s / 4) as f64 + 0.5) * patch_m / 4.0;
                    c.tone_name_at(sx, sz).is_some_and(Self::is_hill_tone)
                })
                .count();
            hit as f64 / 16.0
        };
        let kept: HashSet<(i64, i64)> = relief
            .keys()
            .filter(|k| {
                !on_deck.contains(k)
                    && k.0 >= 0
                    && k.1 >= 0
                    && k.0 < pw
                    && k.1 < ph
                    && relief.info(k.0, k.1).is_some_and(|b| {
                        b.built_share <= Self::COOKED_BUILT_MAX
                            && b.max_abs_m >= Self::COOKED_RELIEF_MIN
                    })
                    && green(k) >= Self::COOKED_GREEN_MIN
            })
            .collect();
        Self {
            origin_x,
            origin_z,
            step_m,
            patch_m,
            edge_fade_m: Self::EDGE_FADE_M,
            height_scale,
            relief,
            cover,
            kept,
        }
    }

    /// Open `<cache>/hills/relief-v1.bin` unless `--no-city-relief` was passed.
    pub fn open_cached() -> Option<Self> {
        if std::env::args().any(|a| a == "--no-city-relief") {
            return None;
        }
        let path = eo_hills::relief::file_path(&eo_hills::cache_dir());
        if !path.is_file() {
            return None;
        }
        eo_hills::relief::Relief::open(&path).ok().map(|r| Self::new(Arc::new(r)))
    }

    /// Whether any kept relief block overlaps `[min[0], max[0]] x [min[1], max[1]]`.
    pub fn overlaps(&self, min: [f64; 2], max: [f64; 2]) -> bool {
        let px0 = ((min[0] - self.origin_x) / self.patch_m).floor() as i64;
        let px1 = ((max[0] - self.origin_x) / self.patch_m).floor() as i64;
        let pz0 = ((min[1] - self.origin_z) / self.patch_m).floor() as i64;
        let pz1 = ((max[1] - self.origin_z) / self.patch_m).floor() as i64;
        for pz in pz0..=pz1 {
            for px in px0..=px1 {
                if self.kept.contains(&(px, pz)) {
                    return true;
                }
            }
        }
        false
    }

    /// Sample the scaled, clamped, edge-faded relief delta (game metres) at `(x, z)`.
    /// Returns `0.0` outside kept relief blocks.
    pub fn delta_y(&self, x: f64, z: f64) -> f64 {
        let fx = (x - self.origin_x) / self.step_m;
        let fz = (z - self.origin_z) / self.step_m;
        if !(fx >= 0.0 && fz >= 0.0) {
            return 0.0;
        }
        let n = (eo_hills::relief::PATCH_CELLS * eo_hills::relief::STEPS) as i64;
        let (ix, iz) = (fx.floor() as i64, fz.floor() as i64);
        let key = (ix.div_euclid(n), iz.div_euclid(n));
        if !self.kept.contains(&key) {
            return 0.0;
        }
        if let Some(c) = self.cover.as_deref()
            && c.tone_name_at(x, z).is_some_and(|t| !Self::is_hill_tone(t))
        {
            return 0.0;
        }
        let Some(block) = self.relief.block(key.0, key.1) else {
            return 0.0;
        };
        let (i, j) = ((ix - key.0 * n) as usize, (iz - key.1 * n) as usize);
        let (u, v) = ((fx - ix as f64) as f32, (fz - iz as f64) as f32);
        let side = eo_hills::relief::SIDE;
        let at = |a: usize, b: usize| -> f32 {
            let cm = block[b.min(side - 1) * side + a.min(side - 1)];
            let r = (cm as f64 * 0.01 * self.height_scale)
                .clamp(-eo_hills::relief::MAX_RELIEF_M, eo_hills::relief::MAX_RELIEF_M);
            r as f32
        };
        let raw = eo_hills::relief::cell_tri(
            at(i, j),
            at(i + 1, j),
            at(i, j + 1),
            at(i + 1, j + 1),
            u,
            v,
        ) as f64;
        // Fade to zero across `EDGE_FADE_M` toward any missing neighbour block.
        let (bx0, bz0) = (
            self.origin_x + key.0 as f64 * self.patch_m,
            self.origin_z + key.1 as f64 * self.patch_m,
        );
        let (lx, lz) = (x - bx0, z - bz0);
        let span = self.patch_m;
        let missing = |dx: i64, dz: i64| !self.kept.contains(&(key.0 + dx, key.1 + dz));
        let mut edge_d = f64::MAX;
        for (dx, dz, e) in [(-1, 0, lx), (1, 0, span - lx), (0, -1, lz), (0, 1, span - lz)] {
            if missing(dx, dz) {
                edge_d = edge_d.min(e);
            }
        }
        for (dx, dz, cu, cv) in [
            (-1, -1, 0.0, 0.0),
            (1, -1, span, 0.0),
            (-1, 1, 0.0, span),
            (1, 1, span, span),
        ] {
            if missing(dx, dz) {
                edge_d = edge_d.min(((lx - cu).powi(2) + (lz - cv).powi(2)).sqrt());
            }
        }
        let fade = if edge_d < self.edge_fade_m {
            smoothstep(0.0, self.edge_fade_m, edge_d.max(0.0))
        } else {
            1.0
        };
        raw * fade
    }

    pub fn kept_blocks(&self) -> usize {
        self.kept.len()
    }
}

/// Spatial tile index of placed scanned rock outcrops (`eo_landmarks::rocks::scan`)
/// cooked into per-tile `SurfaceMesh` triangles on tile-cooker threads.
pub struct OutcropColliders {
    lib: Arc<Library>,
    placed: Arc<Placed>,
    /// Precomputed rim-sunk local vertex positions per `Kind` (matching `rock_draw.wgsl`).
    sunk: Vec<Vec<[f32; 3]>>,
    /// Tile -> indices into `placed.pieces` whose world AABB overlaps that tile.
    by_tile: HashMap<TileKey, Vec<u32>>,
    walkable_cos_min: f64,
}

impl OutcropColliders {
    /// Build a tile index over `placed` using `lib`, excluding any rock that
    /// obstructs swept tunnel lanes in `openings` (matching `eo-render`'s
    /// `drawn_rocks` filter).
    pub fn new(
        lib: Arc<Library>,
        placed: Arc<Placed>,
        openings: Option<&eo_street::road_openings::RoadOpenings>,
    ) -> Self {
        let sunk: Vec<Vec<[f32; 3]>> = lib.kinds.iter().map(scan::rim_sunk_positions).collect();
        let openings = openings.filter(|o| !o.is_empty());
        let mut by_tile: HashMap<TileKey, Vec<u32>> = HashMap::new();
        for (idx, piece) in placed.pieces.iter().enumerate() {
            let Some(kind) = lib.kinds.get(piece.kind as usize) else {
                continue;
            };
            let (lo, hi) = scan::piece_world_bounds(piece, kind);
            if let Some(o) = openings
                && o.overlaps_bounds(lo, hi)
                && Self::piece_obstructs_openings(piece, kind, &sunk[piece.kind as usize], o)
            {
                continue;
            }
            let k0 = TileKey::of(lo[0], lo[2]);
            let k1 = TileKey::of(hi[0], hi[2]);
            for tz in k0.z..=k1.z {
                for tx in k0.x..=k1.x {
                    by_tile.entry(TileKey { x: tx, z: tz }).or_default().push(idx as u32);
                }
            }
        }
        Self {
            lib,
            placed,
            sunk,
            by_tile,
            walkable_cos_min: tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos(),
        }
    }

    /// Wait for any in-flight `hills::late_pass` re-seat and index the process-wide
    /// placed scanned rocks, if loaded.
    pub fn from_global(
        openings: Option<&eo_street::road_openings::RoadOpenings>,
    ) -> Option<Self> {
        scan::wait_hills_ready();
        let placed = scan::placed()?;
        if placed.pieces.is_empty() {
            return None;
        }
        let lib = scan::library()?;
        Some(Self::new(lib, placed, openings))
    }

    fn piece_obstructs_openings(
        piece: &scan::Piece,
        kind: &scan::Kind,
        sunk_positions: &[[f32; 3]],
        openings: &eo_street::road_openings::RoadOpenings,
    ) -> bool {
        let lod_idx = scan::collision_lod_index(piece, kind, 0.14);
        let Some(indices) = kind.mesh.lods.get(lod_idx) else {
            return false;
        };
        let world_of = |vi: usize| {
            let p = sunk_positions[vi];
            let scaled = [0, 1, 2].map(|i| f64::from(p[i]) * piece.scale[i]);
            let r = scan::quat_rotate(piece.rot, scaled);
            [piece.pos[0] + r[0], piece.pos[1] + r[1], piece.pos[2] + r[2]]
        };
        indices.chunks_exact(3).any(|tri| {
            openings.obstructed_by([
                world_of(tri[0] as usize),
                world_of(tri[1] as usize),
                world_of(tri[2] as usize),
            ])
        })
    }

    /// Append walkable (`street`) and steep (`barrier`) rock triangles belonging
    /// to `key` into `out`.
    pub fn append_tile(&self, key: TileKey, out: &mut SurfaceMesh) {
        let Some(ids) = self.by_tile.get(&key) else {
            return;
        };
        let (tx0, tz0) = key.origin();
        let bounds = [tx0, tz0, tx0 + TILE_SIZE_M, tz0 + TILE_SIZE_M];
        for &id in ids {
            let piece = &self.placed.pieces[id as usize];
            let kind = &self.lib.kinds[piece.kind as usize];
            scan::piece_collision_triangles(
                piece,
                kind,
                &self.sunk[piece.kind as usize],
                Some(bounds),
                self.walkable_cos_min,
                &mut out.street,
                &mut out.barrier,
            );
        }
    }

    pub fn tile_count(&self) -> usize {
        self.by_tile.len()
    }

    pub fn piece_count(&self) -> usize {
        self.placed.pieces.len()
    }
}

/// Highest upward-facing rendered surface `y` of any placed CC0 scanned rock
/// outcrop directly above/below game `(x, z)` (matching `rock_draw.wgsl`'s
/// rim-sunk LOD-0 mesh). Used to seat characters and cameras cleanly atop
/// rock ledges without clipping into or hovering above the scan.
pub fn outcrop_top_y(x: f64, z: f64) -> Option<f64> {
    scan::wait_hills_ready();
    let placed = scan::placed()?;
    let lib = scan::library()?;
    let mut best: Option<f64> = None;
    for piece in &placed.pieces {
        let Some(kind) = lib.kinds.get(piece.kind as usize) else {
            continue;
        };
        let (lo, hi) = scan::piece_world_bounds(piece, kind);
        if x < lo[0] || x > hi[0] || z < lo[2] || z > hi[2] {
            continue;
        }
        let Some(indices) = kind.mesh.lods.first() else {
            continue;
        };
        let sunk = scan::rim_sunk_positions(kind);
        let world_of = |vi: usize| {
            let p = sunk[vi];
            let scaled = [0, 1, 2].map(|i| f64::from(p[i]) * piece.scale[i]);
            let r = scan::quat_rotate(piece.rot, scaled);
            [piece.pos[0] + r[0], piece.pos[1] + r[1], piece.pos[2] + r[2]]
        };
        for tri in indices.chunks_exact(3) {
            let a = world_of(tri[0] as usize);
            let b = world_of(tri[1] as usize);
            let c = world_of(tri[2] as usize);
            let min_x = a[0].min(b[0]).min(c[0]);
            let max_x = a[0].max(b[0]).max(c[0]);
            let min_z = a[2].min(b[2]).min(c[2]);
            let max_z = a[2].max(b[2]).max(c[2]);
            if x < min_x || x > max_x || z < min_z || z > max_z {
                continue;
            }
            let v0x = b[0] - a[0];
            let v0z = b[2] - a[2];
            let v1x = c[0] - a[0];
            let v1z = c[2] - a[2];
            let denom = v0x * v1z - v1x * v0z;
            if denom.abs() < 1e-9 {
                continue;
            }
            let px = x - a[0];
            let pz = z - a[2];
            let u = (px * v1z - v1x * pz) / denom;
            let v = (v0x * pz - px * v0z) / denom;
            if u < -1e-6 || v < -1e-6 || (u + v) > 1.0 + 1e-6 {
                continue;
            }
            // Check upward surface normal (allow double-sided open shells with |ny| > 0.25).
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            let nl = (nx * nx + ny * ny + nz * nz).sqrt();
            if nl < 1e-9 || (ny.abs() / nl) < 0.25 {
                continue;
            }
            let y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]);
            best = Some(best.map_or(y, |cur| cur.max(y)));
        }
    }
    best
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Composite collision ground uniting the city's ground provider, in-city 2 m
/// hill relief, scanned rock outcrops, and regional mountain DEMs beyond the
/// city elevation grid and across coastal nodata holes.
pub struct WorldGround {
    inner: Arc<dyn GroundProvider>,
    elevation: Arc<ElevationGrid>,
    regional: Option<Arc<dyn RegionalDem>>,
    /// Live rendered detail-ground provider (`eo_data::detail_ground`) when available.
    detail_provider: Option<eo_data::detail_ground::Provider>,
    detail_coverage: Option<eo_data::detail_ground::Coverage>,
    /// Direct cooked 2 m hill-relief fallback when `detail_provider` is absent.
    hill_relief: Option<Arc<HillRelief>>,
    /// Placed CC0 scanned rock outcrop triangles indexed per tile.
    outcrops: Option<Arc<OutcropColliders>>,
    /// Inner valid cell-centre rectangle `[ix0, iz0, ix1, iz1]` in game metres,
    /// where `StreetWorld::carpet_y` samples only in-bounds grid vertices.
    inner_box: [f64; 4],
    /// Width of the smooth border handoff band inward from `inner_box`, metres.
    blend_m: f64,
}

impl WorldGround {
    pub fn new(
        inner: Arc<dyn GroundProvider>,
        elevation: Arc<ElevationGrid>,
        regional: Option<Arc<dyn RegionalDem>>,
    ) -> Self {
        let m = &elevation.meta;
        let half = 0.5 * m.cell_size;
        let inner_box = [
            m.origin_x + half,
            m.origin_z + half,
            elevation.max_x() - half,
            elevation.max_z() - half,
        ];
        let blend_m = (BORDER_BLEND_CELLS * m.cell_size).max(1.0);
        Self {
            inner,
            elevation,
            regional,
            detail_provider: None,
            detail_coverage: None,
            hill_relief: None,
            outcrops: None,
            inner_box,
            blend_m,
        }
    }

    /// Convenience constructor wrapping `eo_farshore::FarTerrain` when present.
    pub fn with_farshore(
        inner: Arc<dyn GroundProvider>,
        elevation: Arc<ElevationGrid>,
        farshore: Option<Arc<eo_farshore::FarTerrain>>,
    ) -> Self {
        let regional = farshore.map(|t| Arc::new(FarshoreDem::new(t)) as Arc<dyn RegionalDem>);
        Self::new(inner, elevation, regional)
    }

    /// Attach the live rendered `eo_data::detail_ground` provider when one has
    /// been installed in this process, leaving headless worlds without a
    /// renderer bit-identical to their inner `StreetGround`.
    pub fn with_installed_detail_ground(mut self) -> Self {
        if let Some(p) = eo_data::detail_ground::provider() {
            self.detail_provider = Some(p);
            self.detail_coverage = eo_data::detail_ground::coverage();
        }
        self
    }

    /// Attach the live rendered `eo_data::detail_ground` provider when installed,
    /// otherwise fall back to cooked `<cache>/hills/relief-v1.bin` (`HillRelief`).
    pub fn with_detail_or_cached_relief(mut self) -> Self {
        if let Some(p) = eo_data::detail_ground::provider() {
            self.detail_provider = Some(p);
            self.detail_coverage = eo_data::detail_ground::coverage();
        } else if let Some(hr) = HillRelief::open_cached() {
            self.hill_relief = Some(Arc::new(hr));
        }
        self
    }

    /// Attach an explicit cooked `HillRelief` sampler (for tests and tools).
    pub fn with_hill_relief(mut self, relief: Arc<HillRelief>) -> Self {
        self.hill_relief = Some(relief);
        self
    }

    /// Attach an explicit detail-ground provider and coverage predicate (for tests).
    pub fn with_detail_provider(
        mut self,
        provider: eo_data::detail_ground::Provider,
        coverage: Option<eo_data::detail_ground::Coverage>,
    ) -> Self {
        self.detail_provider = Some(provider);
        self.detail_coverage = coverage;
        self
    }

    /// Attach placed scanned rock outcrop colliders (`--hill-outcrops`, bluffs, boulders).
    pub fn with_outcrops(mut self, outcrops: Option<Arc<OutcropColliders>>) -> Self {
        self.outcrops = outcrops;
        self
    }

    /// Signed distance inward from the outermost valid city cell centres:
    /// positive inside the city grid, `<= 0` on or outside its rim.
    fn distance_inside_city(&self, x: f64, z: f64) -> f64 {
        let [x0, z0, x1, z1] = self.inner_box;
        (x - x0).min(x1 - x).min(z - z0).min(z1 - z)
    }

    /// Sample the city ground with in-city 2 m relief applied (live detail ground
    /// first, else cooked `HillRelief` above sea level).
    fn sample_city_with_relief(&self, x: f64, z: f64) -> f64 {
        if let Some(detail) = &self.detail_provider
            && let Some(h) = detail(x, z)
            && h.is_finite()
        {
            return h;
        }
        let base = self.inner.ground_y(x, z);
        if let Some(hr) = &self.hill_relief
            && base > eo_water::SEA_LEVEL_Y + 0.5
        {
            return base + hr.delta_y(x, z);
        }
        base
    }

    /// Sample `sample_city_with_relief` with `(x, z)` safely clamped strictly
    /// inside `inner_box` so `StreetWorld::carpet_y` never reads an out-of-bounds
    /// `SEA_FLOOR_Y` neighbour vertex.
    fn sample_inner_safe(&self, x: f64, z: f64) -> f64 {
        let [x0, z0, x1, z1] = self.inner_box;
        let eps = 1e-4;
        let sx = x.clamp(x0 + eps, (x1 - eps).max(x0 + eps));
        let sz = z.clamp(z0 + eps, (z1 - eps).max(z0 + eps));
        self.sample_city_with_relief(sx, sz)
    }
}

impl GroundProvider for WorldGround {
    fn hard_paving_y(&self, x: f64, z: f64) -> Option<f64> {
        self.inner.hard_paving_y(x, z)
    }

    fn ground_y(&self, x: f64, z: f64) -> f64 {
        let d_in = self.distance_inside_city(x, z);
        let Some(regional) = &self.regional else {
            return if d_in > 0.0 && self.elevation.has_data(x, z) {
                self.sample_city_with_relief(x, z)
            } else {
                self.inner.ground_y(x, z)
            };
        };
        if d_in <= 0.0 {
            return regional.sample_game(x, z).unwrap_or_else(|| self.inner.ground_y(x, z));
        }
        let has_city_data = self.elevation.has_data(x, z);
        if d_in >= self.blend_m {
            if has_city_data {
                return self.sample_city_with_relief(x, z);
            }
            let inner_y = self.inner.ground_y(x, z);
            if inner_y <= SEA_FLOOR_Y + 0.5
                && let Some(far_y) = regional.sample_game(x, z)
                && far_y > eo_water::SEA_LEVEL_Y + 0.5
            {
                return far_y;
            }
            return inner_y;
        }
        let Some(far_y) = regional.sample_game(x, z) else {
            return self.sample_inner_safe(x, z);
        };
        if !has_city_data
            && self.inner.ground_y(x, z) <= SEA_FLOOR_Y + 0.5
            && far_y > eo_water::SEA_LEVEL_Y + 0.5
        {
            return far_y;
        }
        let city_y = self.sample_inner_safe(x, z);
        let t = smoothstep(0.0, self.blend_m, d_in);
        far_y + (city_y - far_y) * t
    }

    fn traffic_plan(&self) -> eo_data::sim_source::TrafficPlan {
        self.inner.traffic_plan()
    }

    fn arrival_road_y(&self, x: f64, z: f64, near_y: f64) -> Option<f64> {
        self.inner.arrival_road_y(x, z, near_y)
    }

    fn arrival_grade_y(&self, x: f64, z: f64) -> Option<f64> {
        self.inner.arrival_grade_y(x, z)
    }

    fn arrival_on_ground_skirt(&self, x: f64, z: f64, y: f64) -> bool {
        self.inner.arrival_on_ground_skirt(x, z, y)
    }

    fn water_column(&self, x: f64, z: f64) -> Option<(f64, f64)> {
        self.inner.water_column(x, z)
    }

    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let inner = self.inner.surface_tile(key);
        let Some(outcrops) = &self.outcrops else {
            return inner;
        };
        let mut mesh = inner.unwrap_or_default();
        let before = mesh.street.len() + mesh.barrier.len();
        outcrops.append_tile(key, &mut mesh);
        if mesh.street.is_empty() && mesh.barrier.is_empty() && before == 0 {
            None
        } else {
            Some(mesh)
        }
    }

    fn tile_spacing_m(&self, key: TileKey) -> Option<f64> {
        let (tx0, tz0) = key.origin();
        // Margin ensures both sides of any tile boundary carrying relief use the
        // exact relief lattice so neighbouring heightfields remain crack-free.
        let margin = 4.0 * eo_data::groundscale::scale();
        let min = [tx0 - margin, tz0 - margin];
        let max = [tx0 + TILE_SIZE_M + margin, tz0 + TILE_SIZE_M + margin];
        if let Some(cov) = &self.detail_coverage {
            if cov(min, max) {
                return Some(crate::world::relief_spacing_m());
            }
        } else if let Some(hr) = &self.hill_relief {
            if hr.overlaps(min, max) {
                return Some(crate::world::relief_spacing_m());
            }
        } else if self.detail_provider.is_some() {
            // Custom detail provider without coverage predicate: align inside city.
            let [ix0, iz0, ix1, iz1] = self.inner_box;
            if max[0] >= ix0 && min[0] <= ix1 && max[1] >= iz0 && min[1] <= iz1 {
                return Some(crate::world::relief_spacing_m());
            }
        }
        self.inner.tile_spacing_m(key)
    }

    fn multi_level(&self) -> bool {
        self.inner.multi_level()
    }

    fn has_landmark_roads(&self) -> bool {
        self.inner.has_landmark_roads()
    }

    fn terrain_cuts_in(&self, min: [f64; 2], max: [f64; 2]) -> Vec<&eo_structures::TerrainCut> {
        self.inner.terrain_cuts_in(min, max)
    }

    fn terrain_cut(&self, x: f64, z: f64) -> Option<f64> {
        self.inner.terrain_cut(x, z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{BuildingSet, ElevationGround, cook_tile};
    use eo_data::ElevationMeta;

    struct ConstDem(f64);
    impl RegionalDem for ConstDem {
        fn sample_game(&self, _x: f64, _z: f64) -> Option<f64> {
            Some(self.0)
        }
    }

    fn synthetic_grid(w: usize, h: usize, val: f32) -> Arc<ElevationGrid> {
        let nodata = -32768i32;
        Arc::new(ElevationGrid {
            meta: ElevationMeta {
                version: eo_data::SF_ELEVATION_GRID_VERSION.into(),
                origin_x: 0.0,
                origin_z: 0.0,
                cell_size: 8.0,
                width: w,
                height: h,
                nodata,
            },
            lidar: vec![val; w * h],
            topobathy: vec![nodata as i16; w * h],
            height_scale: 1.0,
        })
    }

    #[test]
    fn blends_smoothly_across_city_border_and_falls_back_to_regional_dem() {
        let grid = synthetic_grid(16, 16, 10.0);
        let inner: Arc<dyn GroundProvider> = Arc::new(ElevationGround(grid.clone()));
        let wg = WorldGround::new(inner, grid, Some(Arc::new(ConstDem(50.0))));
        // Deep interior: exact city elevation.
        assert!((wg.ground_y(64.0, 64.0) - 10.0).abs() < 1e-6);
        // Outside city grid: exact regional DEM (not SEA_FLOOR_Y).
        assert!((wg.ground_y(-100.0, 64.0) - 50.0).abs() < 1e-6);
        assert!((wg.ground_y(200.0, 64.0) - 50.0).abs() < 1e-6);
        // Midpoint of the 16 m blend band (inner_box x0 = 4.0 -> midpoint at x = 12.0): halfway.
        let mid = wg.ground_y(12.0, 64.0);
        assert!((mid - 30.0).abs() < 1e-6, "expected 30.0, got {mid}");
        // Monotonic across the border with zero discontinuity.
        let mut prev = wg.ground_y(0.0, 64.0);
        for i in 1..=40 {
            let x = i as f64 * 0.5;
            let cur = wg.ground_y(x, 64.0);
            assert!(cur <= prev + 1e-9, "non-monotonic at x={x}: {prev} -> {cur}");
            assert!((prev - cur).abs() < 3.0, "cliff seam at x={x}: {prev} -> {cur}");
            prev = cur;
        }
    }

    #[test]
    fn coastal_nodata_hole_inside_grid_uses_regional_dem() {
        let mut grid = (*synthetic_grid(16, 16, 12.0)).clone();
        // Carve a 2x2 nodata hole in the interior.
        for cz in 7..=8 {
            for cx in 7..=8 {
                grid.lidar[cz * 16 + cx] = f32::NAN;
            }
        }
        let grid = Arc::new(grid);
        let inner: Arc<dyn GroundProvider> = Arc::new(ElevationGround(grid.clone()));
        let wg = WorldGround::new(inner, grid, Some(Arc::new(ConstDem(42.0))));
        // Inside the nodata hole (cell 7 -> x in [56, 64], centre 60): regional DEM rescues it.
        assert!((wg.ground_y(60.0, 60.0) - 42.0).abs() < 1e-6);
        // Outside the hole: city elevation stays untouched.
        assert!((wg.ground_y(36.0, 36.0) - 12.0).abs() < 1e-6);
    }

    #[test]
    fn adaptive_relief_tile_snaps_to_relief_lattice_and_hits_knob_exactly() {
        let grid = synthetic_grid(32, 32, 20.0);
        let inner: Arc<dyn GroundProvider> = Arc::new(ElevationGround(grid.clone()));
        let sp = crate::world::relief_spacing_m();
        let s = eo_data::groundscale::scale();
        // Pick an exact relief vertex inside tile (0, 0) away from its edges.
        let first_x = crate::world::ELEVATION_ORIGIN_SURVEYED_M[0] * s + 4.0 * s;
        let first_z = crate::world::ELEVATION_ORIGIN_SURVEYED_M[1] * s + 4.0 * s;
        let knob_x = first_x + ((64.0 - first_x) / sp).round() * sp;
        let knob_z = first_z + ((64.0 - first_z) / sp).round() * sp;
        let detail: eo_data::detail_ground::Provider = Arc::new(move |x, z| {
            let d = (x - knob_x).hypot(z - knob_z);
            (d < 0.01).then_some(23.5)
        });
        let cov: eo_data::detail_ground::Coverage =
            Arc::new(|min, max| min[0] <= 128.0 && max[0] >= 0.0 && min[1] <= 128.0 && max[1] >= 0.0);
        let wg = WorldGround::new(inner, grid, None).with_detail_provider(detail, Some(cov));
        let tile = cook_tile(TileKey { x: 0, z: 0 }, &wg, &BuildingSet::empty());
        assert!((tile.heights.spacing - sp).abs() < 1e-9, "got {}", tile.heights.spacing);
        // The single-vertex 3.5 m knob on the relief lattice must be sampled verbatim.
        let h = tile.heights.height_at(knob_x, knob_z).expect("inside tile");
        assert!((h - 23.5).abs() < 1e-4, "expected 23.5 at ({knob_x}, {knob_z}), got {h}");
        // Adjacent non-relief tile keeps the default spacing.
        assert_eq!(wg.tile_spacing_m(TileKey { x: 5, z: 5 }), None);
    }
}
