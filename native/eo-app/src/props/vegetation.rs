//! The props tiles' vegetation and hill rock: the drawn ground the plants
//! stand on (the scene's own terrain vertices, so a plant meets the surface
//! the frame draws, not a resampling of it), what grows where (the open
//! spaces' green tones, the land-cover raster, the far land north of the
//! strait), and the plants as props instances (`eo_landmarks::vegetation`
//! places them; eo-render's `props_lib2::vegetation_models` draws them).

mod palace;
mod ground_ring;
pub(super) use ground_ring::GroundRing;

use eo_landmarks::vegetation::{Cover, Kind, Lithology, Plant, Site, Switches};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2::vegetation_models as vm;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Steeper than this the sand tone is a cliff, not a beach (degrees; a dry
/// sand dune's angle of repose is about 34 degrees: INFERRED threshold).
pub const SAND_CLIFF_DEG: f64 = 34.0;

/// The fine layer's cell (m) and how near it loads and drops (3D, m): the
/// grass's draw distance (`vegetation_models::THIN`, 100 m) and a margin.
pub const FINE_CELL_M: f64 = 32.0;
pub const FINE_LOAD_M: f32 = 104.0;
pub const FINE_DROP_M: f32 = 120.0;

/// The terrain's drawn vertices (heights and colours) on the elevation grid:
/// vertex (i, j) at (ox + (i + 0.5) cell, oz + (j + 0.5) cell), the cells
/// split along the (i + 1, j)-(i, j + 1) diagonal, as `scene::build_scene`
/// lays them.
pub struct TerrainGrid {
    pub ox: f64,
    pub oz: f64,
    pub cell: f64,
    pub w: usize,
    pub h: usize,
    pub y: Vec<f32>,
    pub rgba: Vec<u32>,
}

impl TerrainGrid {
    /// Copy the terrain tiles' vertices out of the scene.
    pub fn from_scene(scene: &eo_render::scene::Scene, meta: &eo_data::ElevationMeta) -> Option<Self> {
        let (w, h) = (meta.width + 1, meta.height + 1);
        let mut g = TerrainGrid { ox: meta.origin_x, oz: meta.origin_z, cell: meta.cell_size, w, h, y: vec![f32::NAN; w * h], rgba: vec![0; w * h] };
        let side = eo_render::scene::TILE_CELLS + 1;
        let mut tiles = 0;
        for o in &scene.objects {
            if o.kind & 255 != eo_render::scene::ObjectKind::Terrain as u32 {
                continue;
            }
            let base = o.base_vertex as usize;
            let Some(tile) = scene.vertices.get(base..base + side * side) else { continue };
            g.copy_lattice_vertices(tile, side);
            tiles += 1;
        }
        (tiles > 0).then_some(g)
    }

    fn copy_lattice_vertices(&mut self, tile: &[eo_render::scene::Vertex], side: usize) {
        // The renderer reuses the 33-by-33 topology for coarse tiles and
        // quarter-spacing relief patches. Only copy vertices on the elevation
        // lattice, at their actual coordinates. A fine patch occupies eight
        // coarse cells and must never move props in the next three patches.
        let first = tile[0].pos;
        let cx = ((f64::from(first[0]) - self.ox) / self.cell - 0.5).round() as i64;
        let cz = ((f64::from(first[2]) - self.oz) / self.cell - 0.5).round() as i64;
        let step = f64::from(tile[1].pos[0] - first[0]);
        let stride = (self.cell / step).round().max(1.) as usize;
        for (j, vz) in (0..side).step_by(stride).enumerate() {
            for (i, vx) in (0..side).step_by(stride).enumerate() {
                if let Some(k) = self.at(cx + i as i64, cz + j as i64) {
                    let v = tile[vz * side + vx];
                    self.y[k] = v.pos[1];
                    self.rgba[k] = v.color;
                }
            }
        }
    }

    fn at(&self, i: i64, j: i64) -> Option<usize> {
        (i >= 0 && j >= 0 && (i as usize) < self.w && (j as usize) < self.h).then(|| j as usize * self.w + i as usize)
    }

    /// The cell and the fractions inside it.
    fn locate(&self, x: f64, z: f64) -> Option<(i64, i64, f64, f64)> {
        let fx = (x - self.ox) / self.cell - 0.5;
        let fz = (z - self.oz) / self.cell - 0.5;
        let (i, j) = (fx.floor() as i64, fz.floor() as i64);
        self.at(i + 1, j + 1)?;
        self.at(i, j)?;
        Some((i, j, fx - i as f64, fz - j as f64))
    }

    /// The drawn ground's height at (x, z): the triangle the scene draws there.
    pub fn height(&self, x: f64, z: f64) -> Option<f64> {
        let (i, j, u, v) = self.locate(x, z)?;
        let y = |a: i64, b: i64| self.y[self.at(a, b).unwrap()] as f64;
        let (y00, y10, y01, y11) = (y(i, j), y(i + 1, j), y(i, j + 1), y(i + 1, j + 1));
        let h = if u + v <= 1.0 { y00 + u * (y10 - y00) + v * (y01 - y00) } else { y11 + (1.0 - u) * (y01 - y11) + (1.0 - v) * (y10 - y11) };
        h.is_finite().then_some(h)
    }

    /// The terrain's vertex colour at (x, z), bilinear: linear RGB (the
    /// vertex bytes decode with a 2.2 power, as draw.wgsl reads them) and the
    /// lowest alpha byte of the four (under 255: beach sand).
    pub fn colour(&self, x: f64, z: f64) -> Option<([f32; 3], u8)> {
        let (i, j, u, v) = self.locate(x, z)?;
        let mut c = [0.0f32; 3];
        let mut a = 255u8;
        for (di, dj, wt) in [(0, 0, (1.0 - u) * (1.0 - v)), (1, 0, u * (1.0 - v)), (0, 1, (1.0 - u) * v), (1, 1, u * v)] {
            let p = self.rgba[self.at(i + di, j + dj).unwrap()];
            for k in 0..3 {
                c[k] += ((((p >> (8 * k)) & 255) as f32 / 255.0).powf(2.2)) * wt as f32;
            }
            a = a.min((p >> 24) as u8);
        }
        Some((c, a))
    }
}

/// Game x, z of a geographic point (the sheet's formula: the surveyed frame
/// times the ground-plan scale).
fn game_xz(lat: f64, lon: f64) -> (f64, f64) {
    let f = eo_data::Frame::sf();
    let s = eo_data::groundscale::scale();
    ((lon - f.center_lon) * f.m_per_deg_lon * s, (f.center_lat - lat) * f.m_per_deg_lat * s)
}

/// Longitude and latitude of a game point (the inverse of `game_xz`).
pub fn lon_lat(x: f64, z: f64) -> (f64, f64) {
    let f = eo_data::Frame::sf();
    let s = eo_data::groundscale::scale();
    (f.center_lon + x / (f.m_per_deg_lon * s), f.center_lat - z / (f.m_per_deg_lat * s))
}

/// The NAIP tiles' true geometry. Each tile was cut by the image service's
/// `exportImage` from a box 2048 x `GRID.dlon` wide by 2048 x `GRID.dlat`
/// high into 2048 x 2048 pixels, and the service keeps a pixel square in
/// degrees: it widened each box north-south about its centre, so a tile's
/// pixel is `GRID.dlon` degrees in latitude too and neighbouring tile rows
/// overlap by 2048 (1 - dlat / dlon) = 424 rows. Measured: tile r001's first
/// row is tile r000's row 1624 (mean absolute difference 1.5 grey levels over
/// 60 x 800 pixels; the same 1624 between r001/r002 and r002/r003), as the
/// widening predicts. The seam's `GRID.pixel` reads latitude with `GRID.dlat`
/// (up to 212 rows, 160 m, off at a tile's north and south edges; hand-off
/// to the survey reader's owner): this finds the right pixel and names it in
/// `GRID`'s rows so `Naip::sample_rgb` reads it. (column, row) or None outside
/// the delivered tile rows.
pub fn naip_pixel(lon: f64, lat: f64) -> Option<(i64, i64)> {
    use eo_farshore::survey::naip::GRID;
    let n = GRID.tile as f64;
    let tile_lat = n * GRID.dlat;
    let t = ((GRID.north - lat) / tile_lat).floor();
    let c = ((lon - GRID.west) / GRID.dlon).floor();
    if t < 0.0 || t >= GRID.rows as f64 || c < 0.0 || c >= (GRID.cols * GRID.tile) as f64 {
        return None;
    }
    let centre = GRID.north - (t + 0.5) * tile_lat;
    let r = (n / 2.0 + (centre - lat) / GRID.dlon).floor().clamp(0.0, n - 1.0);
    Some((c as i64, t as i64 * GRID.tile as i64 + r as i64))
}

/// The NAIP pixel's north-south size on the ground (m): `GRID.dlon` degrees
/// of latitude (see [`naip_pixel`]), 0.754 m; east-west it is 0.6 m.
pub const NAIP_ROW_M: f64 = 6.816516843464343e-06 * 110_574.0;
pub const NAIP_COL_M: f64 = 0.6;

/// A NAIP box of `side` game metres at ground-plan scale `scale`: (columns,
/// rows), each odd, 1 to 15.
pub fn naip_box(side: f64, scale: f64) -> (i64, i64) {
    let odd = |v: f64| {
        let k = (v.round() as i64).clamp(1, 15);
        if k % 2 == 0 { k + 1 } else { k }
    };
    let real = side / scale;
    (odd(real / NAIP_COL_M), odd(real / NAIP_ROW_M))
}

/// The NAIP shares (`eo_landmarks::vegetation::naip_shares`) in a box of
/// side `side` game metres round (x, z) on ground of `slope_deg`: odd in
/// columns and rows ([`naip_box`]) about the pixel holding (x, z), with the
/// two-pixel margin the classifier's 5 x 5 brightness reads (None outside the
/// image). The planting reads it; so can the terrain's tone.
/// (`--no-city-planting`) A park's open share (low plus bare) in the image over which its
/// ground is unmown grassland, not lawn, when it is not green either (INFERRED: the cured
/// summer grass of the hills' parks reads 0.9-1.0 low or bare, a watered lawn's lush and
/// green shares 0.3 and more).
const WILD_PARK_OPEN: f32 = 0.6;
const WILD_PARK_LUSH: f32 = 0.3;
/// Minimum low-vegetation (grass) share in the NAIP box so pure bare concrete/gravel
/// promenades (`n.bare >= 0.6, n.low < 0.35`) in formal civic plazas never read as wild
/// annual grassland.
const WILD_PARK_LOW_MIN: f32 = 0.35;
/// Minimum terrain slope (degrees) for a lower-elevation park (below `WILD_HILL_REAL_M`)
/// to be treated as unmanaged wild hillside rather than a manicured urban park or square.
const WILD_PARK_SLOPE_DEG: f64 = 12.0;
/// Real elevation (m) above which SF hill summits (Twin Peaks, Bernal Heights, Corona
/// Heights, Mt. Davidson, Tank Hill, upper McLaren Park) are natural coastal grassland.
const WILD_HILL_REAL_M: f64 = 105.0;
/// Clearance margin (m) from hardscape (streets, sidewalks, kerbs, ramps, buildings, paved
/// plazas, Ferry Building forecourt) for wild grass/meadow patch centers so ~1.1 m blade
/// patches do not poke through adjacent concrete sidewalk slabs or plaza pavers.
const GRASS_HARDSCAPE_MARGIN_M: f64 = 0.35;

pub fn naip_shares_at(n: &eo_farshore::survey::naip::Naip, x: f64, z: f64, side: f64, slope_deg: f64) -> Option<eo_landmarks::vegetation::Naip> {
    let (lon, lat) = lon_lat(x, z);
    let (c0, r0) = naip_pixel(lon, lat)?;
    let (kc, kr) = naip_box(side, eo_data::groundscale::scale());
    let (w, h) = (kc + 4, kr + 4);
    let mut px = Vec::with_capacity((w * h) as usize);
    for j in 0..h {
        for i in 0..w {
            px.push(naip_rgb(n, c0 + i - w / 2, r0 + j - h / 2));
        }
    }
    if px.iter().filter(|p| p.is_some()).count() < px.len() / 2 {
        return None;
    }
    eo_landmarks::vegetation::naip_shares(&px, w as usize, h as usize, slope_deg)
}

/// Whether the survey reader's `GRID.pixel` already reads the widened tiles
/// (the hand-off applied): it then agrees with [`naip_pixel`] at tile r001's
/// first row, which the unwidened grid puts 157 rows away.
fn reader_registered() -> bool {
    use eo_farshore::survey::naip::GRID;
    let lon = GRID.west + 100.5 * GRID.dlon;
    let lat = GRID.north - 1.5 * GRID.tile as f64 * GRID.dlat + 1023.5 * GRID.dlon;
    GRID.pixel(lon, lat).map(|(c, r)| (c as i64, r as i64)) == naip_pixel(lon, lat)
}

/// One NAIP pixel by its (column, `GRID` row) of [`naip_pixel`] (None outside the image).
fn naip_rgb(n: &eo_farshore::survey::naip::Naip, c: i64, r: i64) -> Option<[u8; 3]> {
    use eo_farshore::survey::naip::GRID;
    static REGISTERED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if c < 0 || r < 0 {
        return None;
    }
    let lon = GRID.west + (c as f64 + 0.5) * GRID.dlon;
    let lat = if *REGISTERED.get_or_init(reader_registered) {
        // the pixel's true latitude: its tile's centre, square pixels of dlon degrees.
        let (t, rr) = ((r / GRID.tile as i64) as f64, (r % GRID.tile as i64) as f64);
        GRID.north - (t + 0.5) * GRID.tile as f64 * GRID.dlat + (GRID.tile as f64 / 2.0 - rr - 0.5) * GRID.dlon
    } else {
        GRID.north - (r as f64 + 0.5) * GRID.dlat
    };
    n.sample_rgb(lon, lat)
}

/// The annual grass's colour on the season model's day (linear): the far
/// layer's green and cured-grass albedos (`eo_render::farshore`) mixed by
/// `eo_look::season::current()`, mottled +-15 % as the far land's tone is.
pub fn season_grass(x: f64, z: f64) -> [f32; 3] {
    // (`grass/wild.cured`, a live setting; the season's where unset)
    let d = eo_render::veg_family::catalog::plant_settings::cured(x, z, f64::from(eo_look::season::current())) as f32;
    let m = 0.85 + 0.3 * eo_landmarks::ground_cover::ground_mottle(x, z) as f32;
    let (g, c) = (eo_render::farshore::FAR_GRASS_GREEN, eo_render::farshore::FAR_GRASS_GOLDEN);
    [0, 1, 2].map(|k| (g[k] + (c[k] - g[k]) * d) * m)
}

/// A box round the Presidio of San Francisco (lat 37.7865..37.8105 N, lon
/// -122.4870..-122.4460 W, rounded, INFERRED): only a bound. The park itself is
/// its mapped polygon in the greens (`PRESIDIO_POINT`); the box takes in the
/// Presidio Heights and Lake Street blocks, whose yard trees are not the forest.
fn presidio() -> (f64, f64, f64, f64) {
    let (x0, z1) = game_xz(37.7865, -122.4870);
    let (x1, z0) = game_xz(37.8105, -122.4460);
    (x0, z0, x1, z1)
}

/// A point inside the Presidio: the Main Post's parade ground (37.7989 N,
/// 122.4662 W, Presidio Trust maps). The largest park green round it is the
/// Presidio's mapped polygon (OSM relation 8346137 in sf-lots-parks, 6.05 km2).
const PRESIDIO_POINT: (f64, f64) = (37.7989, -122.4662);

/// Baker Beach's strip, which the Presidio's mapped polygon leaves out but whose
/// planted cypress stands behind the beach are the Presidio's (NPS Baker Beach):
/// inside the box, within this of the shore and north of Lobos Creek's mouth,
/// the Presidio's south-west corner (lat 37.7885 N, INFERRED), so Sea Cliff's
/// yards stay out.
const BAKER_STRIP_SHORE_M: f64 = 300.0;
const BAKER_STRIP_SOUTH_LAT: f64 = 37.7885;

/// The SF side's serpentinite: the coastal bluffs from Fort Point to Baker
/// Beach (NPS Baker Beach, Presidio Trust Marshall's Beach): west of lon
/// -122.4770, north of Baker Beach's south end (`BAKER_STRIP_SOUTH_LAT`) and
/// within `SERPENTINE_SHORE_M` of the shore (the bluff band, INFERRED).
/// Elsewhere south of the strait the rock is the Franciscan sandstone.
/// (`--no-city-lithology`) These boxes are the fallback: where the city's bedrock map
/// has a bedrock unit, it decides ([`VegGround::lithology_at`]).
fn serpentine_bound() -> (f64, f64) {
    (game_xz(37.80, -122.4770).0, game_xz(BAKER_STRIP_SOUTH_LAT, -122.48).1)
}
pub const SERPENTINE_SHORE_M: f64 = eo_landmarks::flora::BLUFF_SHORE_M;

/// (Docs/HILLS-PLAN.md H7) The switch that keeps the boxes alone for the rock: without
/// it the city's bedrock map (`native/assets/sf-lithology-v1.json.gz`, the USGS geologic
/// maps' units) decides wherever it maps bedrock.
pub const CITY_LITHOLOGY_SWITCH: &str = "--no-city-lithology";

/// A paved plaza polygon (`ground == "paved"` in `sf-lots-parks.json.gz`), in game metres.
struct PavedPoly {
    ring: Vec<[f64; 2]>,
    holes: Vec<Vec<[f64; 2]>>,
    min: [f64; 2],
    max: [f64; 2],
}

/// Oriented bounding box of the Ferry Building paved forecourt (Harry Bridges Plaza and
/// side walks out to `ferry_building::FORECOURT_M`, in game metres).
#[derive(Clone, Copy)]
struct FerryForecourt {
    o: [f64; 2],
    u: [f64; 2],
    n: [f64; 2],
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
}

impl FerryForecourt {
    fn from_spec() -> Self {
        let sp = eo_landmarks::ferry_building::spec();
        let s = eo_data::groundscale::scale();
        let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
        let r = &sp.record;
        let (nw, nb, sb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_bay), sc(r.south_west));
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut n = [-u[1], u[0]];
        if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        let local = |p: [f64; 2]| {
            let (dx, dz) = (p[0] - nw[0], p[1] - nw[1]);
            [dx * u[0] + dz * u[1], dx * n[0] + dz * n[1]]
        };
        let depth = -local(nb)[1].min(local(sb)[1]);
        let length = local(sw)[0].max(local(sb)[0]);
        let f = eo_landmarks::ferry_building::FORECOURT_M;
        Self { o: nw, u, n, u_min: -f, u_max: length + f, v_min: -depth, v_max: f }
    }

    fn contains(&self, x: f64, z: f64) -> bool {
        let (dx, dz) = (x - self.o[0], z - self.o[1]);
        let lu = dx * self.u[0] + dz * self.u[1];
        if lu < self.u_min || lu > self.u_max {
            return false;
        }
        let lv = dx * self.n[0] + dz * self.n[1];
        lv >= self.v_min && lv <= self.v_max
    }
}

/// Grid-indexed hardscape plazas: every `ground == "paved"` area in `sf-lots-parks.json.gz`
/// plus the Ferry Building forecourt. Ensures no wild grass blades or coastal scrub spawn
/// on Embarcadero Plaza, Harry Bridges Plaza, Union Square, or any other paved plaza.
struct PavedPlazas {
    polys: Vec<PavedPoly>,
    cells: HashMap<(i64, i64), Vec<u32>>,
    ferry: FerryForecourt,
}

impl PavedPlazas {
    const CELL: f64 = 64.0;

    fn from_areas(greens: &[eo_landmarks::plaza::Area]) -> Self {
        let mut polys = Vec::new();
        let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for g in greens {
            if g.ground != "paved" || g.polygon.len() < 3 {
                continue;
            }
            let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for p in &g.polygon {
                mn[0] = mn[0].min(p[0]);
                mn[1] = mn[1].min(p[1]);
                mx[0] = mx[0].max(p[0]);
                mx[1] = mx[1].max(p[1]);
            }
            let idx = polys.len() as u32;
            for r in (mn[1] / Self::CELL).floor() as i64..=(mx[1] / Self::CELL).floor() as i64 {
                for c in (mn[0] / Self::CELL).floor() as i64..=(mx[0] / Self::CELL).floor() as i64 {
                    cells.entry((c, r)).or_default().push(idx);
                }
            }
            polys.push(PavedPoly { ring: g.polygon.clone(), holes: g.holes.clone(), min: mn, max: mx });
        }
        Self { polys, cells, ferry: FerryForecourt::from_spec() }
    }

    fn contains(&self, x: f64, z: f64) -> bool {
        if self.ferry.contains(x, z) {
            return true;
        }
        let Some(list) = self.cells.get(&((x / Self::CELL).floor() as i64, (z / Self::CELL).floor() as i64)) else {
            return false;
        };
        for &idx in list {
            let p = &self.polys[idx as usize];
            if x < p.min[0] || x > p.max[0] || z < p.min[1] || z > p.max[1] {
                continue;
            }
            if eo_landmarks::waterfront::point_in_ring(&p.ring, x, z)
                && !p.holes.iter().any(|h| h.len() >= 3 && eo_landmarks::waterfront::point_in_ring(h, x, z))
            {
                return true;
            }
        }
        false
    }
}

/// The Presidio's mapped park polygon: the largest park green holding
/// `PRESIDIO_POINT` (None when not found).
fn presidio_ring_from(greens: &[eo_landmarks::plaza::Area]) -> Option<Vec<[f64; 2]>> {
    let (px, pz) = game_xz(PRESIDIO_POINT.0, PRESIDIO_POINT.1);
    let area = |r: &[[f64; 2]]| (0..r.len()).map(|i| r[i][0] * r[(i + 1) % r.len()][1] - r[(i + 1) % r.len()][0] * r[i][1]).sum::<f64>().abs() / 2.0;
    greens
        .iter()
        .filter(|g| g.kind == "park" && g.polygon.len() >= 3 && eo_landmarks::waterfront::point_in_ring(&g.polygon, px, pz))
        .max_by(|a, b| area(&a.polygon).total_cmp(&area(&b.polygon)))
        .map(|g| g.polygon.clone())
}

/// The source footprint where a portal or an open approach replaces soil.
pub(crate) fn portal_ground(roads: Option<&Arc<eo_structures::StructureWorld>>) -> Option<&Arc<eo_structures::StructureWorld>> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| !std::env::args().any(|a| a == "--no-tunnel-plant-clearance"));
    roads.filter(|w| enabled && !w.terrain_cuts().is_empty())
}

pub(crate) fn retain_rooted(roads: &eo_structures::StructureWorld, plants: &mut Vec<Plant>) {
    plants.retain(|p| roads.terrain_cut_at(p.pos[0], p.pos[2]).is_none());
}

/// (`--mown-grass`, ground_tone.rs) The box the terrain's lawn tone reads the city planting
/// map over (m, game): a terrain vertex's 8 m cell and a little more, so a path through a
/// lawn does not read as its open ground.
const LAWN_TONE_BOX_M: f64 = 12.0;

/// (`--mown-grass`, ground_tone.rs) Whether the city planting map (the summer NAIP image's
/// shares) shows (x, z) as anything but the cured or bare open ground `wild_park` finds:
/// an irrigated lawn, or trees over one. False with no map or no image there.
pub fn irrigated_at(x: f64, z: f64) -> bool {
    let Some(c) = city_planting() else { return false };
    let gs = eo_data::groundscale::scale();
    c.shares(x / gs, z / gs, LAWN_TONE_BOX_M / gs).is_some_and(|n| !(n.low + n.bare >= WILD_PARK_OPEN && n.lush < WILD_PARK_LUSH && n.green < WILD_PARK_LUSH))
}

/// What the plants read: the drawn terrain, the street world (footprints,
/// paved surfaces), the open spaces' greens, the land cover, the shore field.
/// (`--no-city-planting`, Docs/HILLS-PLAN.md H6a) The hill builder's planting map
/// (eo-hills `planting`), read once for every reader: the vegetation's ground
/// ([`VegGround`]) and the park trees of both tiers ([`park_tree_canopy_ok`]).
/// None with `--no-naip-planting` or `--no-city-planting`, or without the map.
pub fn city_planting() -> Option<&'static eo_hills::planting::Planting> {
    static P: std::sync::OnceLock<Option<eo_hills::planting::Planting>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        if !eo_landmarks::vegetation::gg3().naip_planting || std::env::args().any(|a| a == "--no-city-planting") {
            return None;
        }
        let p = eo_hills::planting::file_path(&eo_hills::cache_dir());
        if !p.is_file() {
            eprintln!("vegetation: no city planting map at {} (eo-hills cook planting)", p.display());
            return None;
        }
        match eo_hills::planting::Planting::open(&p) {
            Ok(c) => {
                eprintln!("vegetation: the city planting map (eo-hills planting) plants by the NAIP rules outside the survey");
                Some(c)
            }
            Err(e) => {
                eprintln!("vegetation: the city planting map is not used ({e:#})");
                None
            }
        }
    })
    .as_ref()
}

/// The switch of [`park_tree_canopy_ok`].
pub const CITY_CANOPY_TREES_SWITCH: &str = "--no-city-canopy-trees";

/// (`--no-city-canopy-trees`, Docs/HILLS-PLAN.md H6c) Whether a park tree of the
/// greens' lattice may stand at (x, z) (game metres): where the city planting map
/// has the aerial image, only under its canopy (the share of canopy pixels in the
/// [`NAIP_TREE_BOX_M`](eo_landmarks::vegetation::NAIP_TREE_BOX_M) box round the
/// trunk at least [`NAIP_TREE_CANOPY`](eo_landmarks::vegetation::NAIP_TREE_CANOPY),
/// the coastal trees' rule), so a park's open grassland (McLaren's, Bernal's
/// slopes) carries no tree the photograph does not show; elsewhere, and with the
/// switch, the lattice as it was. The near tier and the distant trees both read it.
pub fn park_tree_canopy_ok(x: f64, z: f64) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::args().any(|a| a == CITY_CANOPY_TREES_SWITCH)) {
        return true;
    }
    let Some(c) = city_planting() else { return true };
    let gs = eo_data::groundscale::scale();
    c.shares(x / gs, z / gs, eo_landmarks::vegetation::NAIP_TREE_BOX_M / gs).is_none_or(|n| n.canopy >= eo_landmarks::vegetation::NAIP_TREE_CANOPY)
}

pub struct VegGround {
    pub(super) ground_ring: GroundRing,
    palace_lagoon: Option<eo_landmarks::plaza::Area>,
    palace_park: Option<eo_landmarks::plaza::Area>,
    pub(super) palace_width: Option<f64>,
    /// The wooded park uses its own tree sites, with ground plants between them.
    park: Option<Arc<crate::park::Preview>>,
    pub grid: Arc<TerrainGrid>,
    pub street: Arc<eo_street::StreetWorld>,
    portal_ground: Option<Arc<eo_structures::StructureWorld>>,
    pub land: Option<eo_data::LandCover>,
    pub water: Option<Arc<eo_water::WaterData>>,
    pub switches: Switches,
    /// The round-3 switches (`eo_landmarks::vegetation::gg3`).
    pub g3: eo_landmarks::vegetation::Gg3,
    /// The 0.6 m NAIP image (survey group A1, read through `EO_SURVEY_ROOT`;
    /// None without it or with `--no-naip-planting`: the round-2 rules).
    naip: Option<eo_farshore::survey::naip::Naip>,
    /// (`--no-city-planting`, Docs/HILLS-PLAN.md H6a) the hill builder's planting map: the
    /// same NAIP rules' class counts from the citywide 0.3 m tiles (eo-hills `planting`),
    /// read wherever the survey's image is not.
    city: Option<&'static eo_hills::planting::Planting>,
    /// (`--no-city-lithology`, Docs/HILLS-PLAN.md H7) the city's bedrock map (eo-data
    /// `lithology`), in surveyed plan metres.
    bedrock: Option<eo_data::lithology::LithologyMap>,
    presidio: (f64, f64, f64, f64),
    /// The Presidio's mapped park polygon (game metres), if the greens were read.
    presidio_ring: Option<Vec<[f64; 2]>>,
    /// Grid-indexed paved plazas (`ground == "paved"`) and Ferry Building forecourt.
    paved_plazas: PavedPlazas,
    baker_south_z: f64,
    serpentine: (f64, f64),
    /// The 128 m props tiles with land on them (the ones without a street tile plant vegetation only).
    pub tiles: HashSet<(i32, i32)>,
    /// Regional cooked farshore DEM for close-up coastal grassland/scrub on Marin,
    /// Mt. Tamalpais, Angel Island, East Bay hills and San Bruno Mountain (`None` with
    /// `--no-mountain-collision`).
    farshore: Option<Arc<eo_farshore::FarTerrain>>,
}

impl VegGround {
    pub fn new(grid: Arc<TerrainGrid>, street: Arc<eo_street::StreetWorld>, portal_ground: Option<Arc<eo_structures::StructureWorld>>, land: Option<eo_data::LandCover>, water: Option<Arc<eo_water::WaterData>>, farshore: Option<Arc<eo_farshore::FarTerrain>>, switches: Switches, repo_root: &std::path::Path, park: Option<Arc<crate::park::Preview>>, palace_garden: bool) -> Self {
        let tm = eo_street::STREET_TILE_M;
        let mut tiles = HashSet::new();
        for j in 0..grid.h {
            for i in 0..grid.w {
                let y = grid.y[j * grid.w + i];
                if y.is_finite() && (y as f64) > eo_water::SEA_LEVEL_Y + 0.5 {
                    let (x, z) = (grid.ox + (i as f64 + 0.5) * grid.cell, grid.oz + (j as f64 + 0.5) * grid.cell);
                    tiles.insert(((x / tm).floor() as i32, (z / tm).floor() as i32));
                }
            }
        }
        // the shore distance the coastal trees' species mix and the trees' sand test read
        // (eo_landmarks::vegetation: the first install wins; the far tier estimates it
        // from the drawn sea until then, eo-render hlod_trees `shore_estimate`).
        if let Some(w) = water.clone() {
            eo_landmarks::vegetation::install_shore_distance(Box::new(move |x, z| w.field.signed_at(x, z).abs()));
        }
        let (greens, lakes) = eo_landmarks::plaza::load_areas(repo_root)
            .map_err(|e| eprintln!("vegetation: greens not read ({e:#})"))
            .unwrap_or_default();
        let palace_lagoon = if palace_garden { lakes.into_iter().find(|a| a.id == palace::LAGOON) } else { None };
        let palace_park = if palace_lagoon.is_some() && eo_landmarks::palace::garden() {
            greens.iter().find(|a| a.id == "osm-green-w69422745").cloned()
        } else {
            None
        };
        let presidio_ring = presidio_ring_from(&greens);
        let paved_plazas = PavedPlazas::from_areas(&greens);
        if presidio_ring.is_none() {
            eprintln!("vegetation: the Presidio's park polygon not found in the greens; its coastal stands follow the mapped woods only");
        }
        let g3 = eo_landmarks::vegetation::gg3();
        let naip = if g3.naip_planting {
            match eo_farshore::survey::Root::discover() {
                Some(root) => Some(eo_farshore::survey::naip::Naip::open(&root)),
                None => {
                    eprintln!("vegetation: no external/survey or {} folder; planting by the round-2 rules (no NAIP image)", eo_farshore::survey::ROOT_ENV);
                    None
                }
            }
        } else {
            None
        };
        let city = city_planting();
        let bedrock = if std::env::args().any(|a| a == CITY_LITHOLOGY_SWITCH) {
            None
        } else {
            let t = std::time::Instant::now();
            match eo_data::lithology::LithologyMap::load(&eo_data::DataPaths { repo_root: repo_root.to_path_buf() }) {
                Ok(m) => {
                    eprintln!("vegetation: the rock by the city's bedrock map ({}, USGS geologic maps; read in {:.0} ms)", m.version, t.elapsed().as_secs_f64() * 1e3);
                    Some(m)
                }
                Err(e) => {
                    eprintln!("vegetation: the city's bedrock map is not used ({e:#}); the rock by its boxes");
                    None
                }
            }
        };
        let palace_width = crate::palace_walk_width(&street);
        VegGround { ground_ring: Default::default(), palace_lagoon, palace_park, palace_width, park, grid, street, portal_ground, land, water, switches, g3, naip, city, bedrock, presidio: presidio(), presidio_ring, paved_plazas, baker_south_z: game_xz(BAKER_STRIP_SOUTH_LAT, -122.48).1, serpentine: serpentine_bound(), tiles, farshore }
    }

    /// Inside the Presidio: its mapped park polygon, or Baker Beach's strip.
    pub fn in_presidio(&self, x: f64, z: f64) -> bool {
        let (x0, z0, x1, z1) = self.presidio;
        if !(x >= x0 && x <= x1 && z >= z0 && z <= z1) {
            return false;
        }
        if self.presidio_ring.as_ref().is_some_and(|r| eo_landmarks::waterfront::point_in_ring(r, x, z)) {
            return true;
        }
        z < self.baker_south_z && self.shore_m(x, z) < BAKER_STRIP_SHORE_M
    }

    /// The shore distance at (x, z) (m; the shore field's magnitude, 1 km without it).
    pub fn shore_m(&self, x: f64, z: f64) -> f64 {
        self.water.as_ref().map(|w| w.field.signed_at(x, z).abs()).unwrap_or(1e3)
    }

    /// Regional farshore mountain height (game m) at `(x, z)` when available.
    fn farshore_height(&self, x: f64, z: f64) -> Option<f64> {
        let fs = self.farshore.as_ref()?;
        let hd = &fs.header;
        let ps = eo_data::groundscale::scale();
        let hs = eo_data::groundscale::height_scale();
        let sx = x / ps;
        let sz = z / ps;
        let pad = eo_farshore::OUTER_TAPER_M;
        if sx < hd.origin_x + pad || sx > hd.origin_x + hd.width as f64 * hd.texel_m - pad
            || sz < hd.origin_z + pad || sz > hd.origin_z + hd.height as f64 * hd.texel_m - pad
        {
            return None;
        }
        let y = fs.sample_game(x, z, ps, hs);
        y.is_finite().then_some(y)
    }

    /// Close-up California coastal vegetation site on a farshore mountain peak
    /// outside the SF elevation grid (Marin Headlands, Mt. Tamalpais, Angel Island,
    /// East Bay hills, San Bruno Mountain).
    fn farshore_site(&self, x: f64, z: f64) -> Option<Site> {
        let fs = self.farshore.as_ref()?;
        let sea = eo_water::SEA_LEVEL_Y;
        let y = self.farshore_height(x, z)?;
        if y < sea + 1.2 {
            return None;
        }
        let hd = &fs.header;
        let ps = eo_data::groundscale::scale();
        let hs = eo_data::groundscale::height_scale();
        let sx = x / ps;
        let sz = z / ps;
        let ci = (((sx - hd.origin_x) / (hd.texel_m * 2.0)).floor() as isize).clamp(0, fs.class_width.saturating_sub(1) as isize) as usize;
        let cj = (((sz - hd.origin_z) / (hd.texel_m * 2.0)).floor() as isize).clamp(0, fs.class_height.saturating_sub(1) as isize) as usize;
        let [urban, lake, wood, marsh] = fs.classes.get(cj * fs.class_width + ci).copied().unwrap_or([0; 4]);
        if urban > 96 || lake > 96 || marsh > 128 {
            return None;
        }
        let d = 2.0;
        let h = |dx: f64, dz: f64| fs.sample_game(x + dx, z + dz, ps, hs);
        let gx = (h(d, 0.0) - h(-d, 0.0)) / (2.0 * d);
        let gz = (h(0.0, d) - h(0.0, -d)) / (2.0 * d);
        let l = (gx * gx + 1.0 + gz * gz).sqrt();
        let normal = [-gx / l, 1.0 / l, -gz / l];
        let slope = gx.hypot(gz).atan().to_degrees();
        let r = 12.0;
        let ring: f64 = (0..8)
            .map(|k| (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos())
            .map(|(sn, cs)| h(cs * r, sn * r))
            .sum::<f64>()
            / 8.0;
        let hollow_m = ring - y;
        let cover = if slope > 40.0 {
            Some(Cover::Bare)
        } else if wood > 110 || (slope > 22.0 && hollow_m > 0.3) {
            Some(Cover::Scrub)
        } else {
            Some(Cover::WildGrass)
        };
        let lithology = if z < -5000.0 { Lithology::Chert } else { Lithology::Sandstone };
        let shore_m = self.water.as_ref().map(|w| w.field.signed_at(x, z).abs()).unwrap_or(500.0);
        Some(Site { y, normal, ground: season_grass(x, z), cover, lithology, shore_m, hollow_m })
    }

    /// Lock-free O(1) terrain elevation for render-thread streaming distance
    /// checks (`PropsRuntime::pump_ring`): avoids synchronous
    /// `street.overlay_height` tile builds on the render thread while still
    /// resolving SF terrain and regional farshore peaks.
    pub fn fast_height(&self, x: f64, z: f64) -> Option<f64> {
        self.grid.height(x, z).or_else(|| self.farshore_height(x, z))
    }

    pub(super) fn fine_center(&self, (x, z): (i32, i32)) -> Option<f64> {
        self.fast_height((x as f64 + 0.5) * FINE_CELL_M, (z as f64 + 0.5) * FINE_CELL_M)
    }

    /// The drawn ground's height at (x, z): the detail ground where one is
    /// set (`eo_data::detail_ground`, none yet), else the terrain triangle,
    /// or the street ground's triangle where it is drawn over it (eo-street
    /// `ground`, `--street-ground`: the terrain is lower and hidden there),
    /// falling back to cooked regional farshore terrain outside SF.
    pub fn ground_y(&self, x: f64, z: f64) -> Option<f64> {
        let y = eo_data::detail_ground::height(x, z)
            .or_else(|| self.grid.height(x, z))
            .or_else(|| self.farshore_height(x, z))?;
        Some(self.street.overlay_height(x, z).map_or(y, |o| y.max(o)))
    }

    /// The cliff over a beach (`--no-cliff-rock-cover`: never): the ground the
    /// sand limit takes from a beach and draws as cliff (eo-app ground_tone:
    /// steeper than `SAND_SLOPE_MAX` across 12 m, inland of the shoreline,
    /// within `BEACH_SAND_REACH_M` of a mapped beach). Rock cover: nothing grows
    /// on it (`vegetation::plantable`). `s` is the signed shore distance.
    pub fn cliff_band(&self, x: f64, z: f64, s: f64) -> bool {
        if !self.g3.cliff_rock_cover || s >= 0.0 || !eo_landmarks::features::shore_ground("beach-sand-limit") {
            return false;
        }
        let h = |dx: f64, dz: f64| self.grid.height(x + dx, z + dz);
        let slope = match (h(-6.0, 0.0), h(6.0, 0.0), h(0.0, -6.0), h(0.0, 6.0)) {
            (Some(a), Some(b), Some(c), Some(d)) => (b - a).hypot(d - c) / 12.0,
            _ => return false,
        };
        slope > eo_landmarks::ground_cover::SAND_SLOPE_MAX && eo_landmarks::ground_cover::installed().is_some_and(|c| c.near_mapped_beach(x, z))
    }

    /// The NAIP shares in a box of side `side` m (game) round (x, z) (None: no
    /// image there, or `--no-naip-planting`): the box in real metres (the
    /// ground-plan scale), odd in columns (0.6 m) and rows ([`NAIP_ROW_M`]) so it
    /// is centred on the pixel holding (x, z), at most 15 a side, with the two-pixel
    /// margin the classifier's 5 x 5 brightness reads.
    pub fn naip_at(&self, x: f64, z: f64, side: f64) -> Option<eo_landmarks::vegetation::Naip> {
        if let Some(n) = self.naip.as_ref().filter(|_| self.in_survey(x, z)) {
            return naip_shares_at(n, x, z, side, self.site_slope_deg(x, z).unwrap_or(0.0));
        }
        // (`--no-city-planting`) the city planting map, in surveyed plan metres
        let gs = eo_data::groundscale::scale();
        self.city?.shares(x / gs, z / gs, side / gs)
    }

    /// Whether (x, z) is inside the survey's NAIP image and the image is read.
    fn in_survey(&self, x: f64, z: f64) -> bool {
        let (lon, lat) = lon_lat(x, z);
        self.naip.is_some() && naip_pixel(lon, lat).is_some()
    }

    /// Whether (x, z) is inside a NAIP image that is read (`--no-naip-planting`: never): the
    /// survey's, or (`--no-city-planting`) the city planting map's.
    pub fn in_naip(&self, x: f64, z: f64) -> bool {
        self.in_survey(x, z) || self.city.is_some_and(|c| {
            let gs = eo_data::groundscale::scale();
            c.shares(x / gs, z / gs, 2.0).is_some()
        })
    }

    /// True if `(x, z)` lies on hardscape (building footprint, street/sidewalk/kerb/ramp
    /// paving, paved plaza polygon, Ferry Building forecourt, or park-blocked hardscape).
    pub fn is_hardscape(&self, x: f64, z: f64) -> bool {
        self.street.buildings.contains(x, z)
            || self.street.paved_at(x, z).is_some()
            || self.paved_plazas.contains(x, z)
            || self.palace_width.is_some_and(|w| eo_landmarks::palace::approach_paved(x, z, w))
            || self.park.as_ref().is_some_and(|p| p.blocks_planting(x, z))
    }

    /// True if `(x, z)` lies on natural hills, coastal slopes, Presidio, Marin Headlands, or
    /// explicitly mapped wild OSM cover (meadow/grassland/scrub/wood/duneScrub/dryGrass) —
    /// NOT flat manicured urban civic squares, plazas, or downtown parks.
    fn is_natural_hill_or_slope(&self, x: f64, z: f64, y: f64, slope_deg: f64) -> bool {
        let wild_hill = y > eo_data::groundscale::lift_by(WILD_HILL_REAL_M, eo_data::groundscale::height_scale());
        if wild_hill || slope_deg >= WILD_PARK_SLOPE_DEG || self.in_presidio(x, z) {
            return true;
        }
        let sea = eo_water::SEA_LEVEL_Y;
        if self.water.as_ref().is_some_and(|w| w.field.signed_at(x, z) > crate::ground_tone::FAR_LAND_SHORE_M && y > sea + crate::ground_tone::FAR_LAND_ABOVE_SEA_M) {
            return true;
        }
        eo_landmarks::ground_cover::installed().is_some_and(|c| {
            c.meadow_at(x, z) || matches!(c.tone_name_at(x, z), Some("understory" | "duneScrub" | "dryGrass"))
        })
    }

    /// (`--no-city-planting`) A mapped park's ground the image shows as cured open grassland,
    /// not an irrigated lawn or a gravel/concrete civic promenade: restricted to actual hills,
    /// sloped hillsides, and the Presidio (Bernal Heights, McLaren, Twin Peaks, coastal bluffs)
    /// so flat urban civic squares and plazas (Civic Center Plaza, Washington Square, Alamo
    /// Square, etc.) stay manicured lawns.
    fn wild_park(&self, x: f64, z: f64, y: f64, slope: f64) -> bool {
        let wild_hill = y > eo_data::groundscale::lift_by(WILD_HILL_REAL_M, eo_data::groundscale::height_scale());
        if !(wild_hill || slope >= WILD_PARK_SLOPE_DEG || self.in_presidio(x, z)) {
            return false;
        }
        self.city.is_some()
            && self.naip_at(x, z, eo_landmarks::vegetation::NAIP_TREE_BOX_M).is_some_and(|n| {
                n.low >= WILD_PARK_LOW_MIN
                    && n.low + n.bare >= WILD_PARK_OPEN
                    && n.lush < WILD_PARK_LUSH
                    && n.green < WILD_PARK_LUSH
            })
    }

    /// The drawn ground's slope at (x, z) across one grid cell (degrees).
    fn site_slope_deg(&self, x: f64, z: f64) -> Option<f64> {
        let c = self.grid.cell;
        let y = self.ground_y(x, z)?;
        let h = |dx: f64, dz: f64| self.ground_y(x + dx, z + dz).unwrap_or(y);
        let (gx, gz) = ((h(c, 0.0) - h(-c, 0.0)) / (2.0 * c), (h(0.0, c) - h(0.0, -c)) / (2.0 * c));
        Some((gx * gx + gz * gz).sqrt().atan().to_degrees())
    }

    /// (`--no-city-grass`, Docs/HILLS-PLAN.md H6b) Whether (x, z) is the city's natural hill
    /// ground for the annual grassland's canopy (`eo_landmarks::vegetation::MEADOW_ANNUAL`):
    /// the city planting map is read (`--no-city-planting` off), outside the Golden Gate
    /// survey image box, off hardscape and tended urban lawns, and on actual natural hills,
    /// unmanaged slopes, or explicitly mapped wild cover.
    fn city_grass_at(&self, x: f64, z: f64) -> bool {
        if self.city.is_none() || !eo_landmarks::vegetation::city_grass() {
            return false;
        }
        let (lon, lat) = lon_lat(x, z);
        if naip_pixel(lon, lat).is_some() {
            return false;
        }
        if self.is_hardscape(x, z) {
            return false;
        }
        if eo_landmarks::ground_cover::installed().is_some_and(|c| c.tended_lawn_at(x, z)) {
            return false;
        }
        let Some(y) = self.ground_y(x, z) else { return false };
        let slope = self.site_slope_deg(x, z).unwrap_or(0.0);
        self.is_natural_hill_or_slope(x, z, y, slope)
    }

    /// The round-3 planting context for `plant_coarse_with` / `plant_fine_with`.
    pub fn extra(&self) -> eo_landmarks::vegetation::Extra<'_> {
        eo_landmarks::vegetation::Extra {
            g3: self.g3,
            g2: eo_landmarks::vegetation::grass2(),
            g3x: eo_landmarks::vegetation::grass3(),
            fl: eo_landmarks::flora::flora(),
            naip: Box::new(move |x, z, side| self.naip_at(x, z, side)),
            annual: Box::new(move |x, z| self.city_grass_at(x, z)),
        }
    }

    /// Whether a park tree may stand at (x, z) (round 3): on plantable ground
    /// (`--no-cliff-rock-cover`), under canopy in the NAIP image (`--no-naip-planting`).
    pub fn tree_ground_ok(&self, x: f64, z: f64) -> bool {
        if self.g3.cliff_rock_cover && self.site(x, z).is_some_and(|s| s.cover.is_some_and(|c| !eo_landmarks::vegetation::plantable(c, self.g3))) {
            return false;
        }
        eo_landmarks::vegetation::naip_tree_ok(&self.extra(), x, z)
    }

    /// The rock at (x, z) (`far`: the land north of the strait; `s` the signed shore
    /// distance): (`--no-city-lithology`, Docs/HILLS-PLAN.md H7) the city's bedrock map
    /// where it maps a bedrock unit (its chert, serpentinite and greenstone as they are,
    /// its sandstone, melange and other bedrock as sandstone), else the boxes: chert
    /// north of the strait, the Presidio's serpentinite bluff band, sandstone elsewhere
    /// (on the map's Quaternary deposits, whose blocks are the rock under them, and off it).
    pub fn lithology_at(&self, x: f64, z: f64, far: bool, s: f64) -> Lithology {
        use eo_data::lithology::RockClass;
        let gs = eo_data::groundscale::scale();
        match self.bedrock.as_ref().and_then(|m| m.class_at(x / gs, z / gs)) {
            Some(RockClass::Chert) => return Lithology::Chert,
            Some(RockClass::Serpentinite) => return Lithology::Serpentinite,
            Some(RockClass::Greenstone) => return Lithology::Greenstone,
            Some(RockClass::Sandstone | RockClass::Other) => return Lithology::Sandstone,
            Some(RockClass::Surficial | RockClass::Water) | None => {}
        }
        if far {
            Lithology::Chert
        } else if x < self.serpentine.0 && z < self.serpentine.1 && s.abs() < SERPENTINE_SHORE_M {
            Lithology::Serpentinite
        } else {
            Lithology::Sandstone
        }
    }

    /// The road and portal structure replace the soil in an excavation.
    /// The land over the enclosed bore remains available for planting.
    pub fn fine_root_clearance(&self, plants: &mut Vec<Plant>) {
        if let Some(roads) = &self.portal_ground {
            retain_rooted(roads, plants);
        }
    }

    /// The drawn ground at (x, z) and what grows there (None: nothing can).
    pub fn site(&self, x: f64, z: f64) -> Option<Site> {
        let sea = eo_water::SEA_LEVEL_Y;
        let Some((ground, alpha)) = self.grid.colour(x, z) else {
            return self.farshore_site(x, z);
        };
        let y = self.ground_y(x, z)?;
        if y < sea + 0.4 {
            return None;
        }
        let c = self.grid.cell;
        let h = |dx: f64, dz: f64| self.ground_y(x + dx, z + dz).unwrap_or(y);
        let (gx, gz) = ((h(c, 0.0) - h(-c, 0.0)) / (2.0 * c), (h(0.0, c) - h(0.0, -c)) / (2.0 * c));
        // what grows is classified on the 8 m grid's slope (the mapped cover and the land cover
        // are drawn at that scale, and a lawn is mown whatever its 2 m relief); the detail ground
        // (eo_data::detail_ground) gives the seat, its height and gradient, only
        let g8 = |dx: f64, dz: f64| self.grid.height(x + dx, z + dz);
        let slope = match (g8(c, 0.0), g8(-c, 0.0), g8(0.0, c), g8(0.0, -c)) {
            (Some(a), Some(b), Some(d), Some(e)) => ((a - b) / (2.0 * c)).hypot((d - e) / (2.0 * c)).atan().to_degrees(),
            _ => (gx * gx + gz * gz).sqrt().atan().to_degrees(),
        };
        // beach sand (ground_tone.rs puts the shore distance in the alpha byte): nothing grows,
        // but a steep face over the beach is a cliff the sand tone runs up (the sand limit is
        // the shore ground's to draw): rock there (INFERRED: steeper than a dune's 34 degree
        // angle of repose, `SAND_CLIFF_DEG`, and clear of the swash).
        // So is a mapped bare-rock green the sand tone reaches (the serpentinite at Marshall's and
        // Baker): its rock is drawn.
        let mapped_rock = alpha < 250 && y > sea + 1.0 && eo_landmarks::ground_cover::installed().is_some_and(|c| c.tone_name_at(x, z) == Some("bareRock"));
        let sand_cliff = alpha < 250 && !mapped_rock && slope > SAND_CLIFF_DEG && y > sea + 3.0;
        if alpha < 250 && !sand_cliff && !mapped_rock {
            return None;
        }
        // the shore field: negative inland of the city's rings, positive out over the water
        // and on the far land north of the strait (ground_tone.rs `far_land`).
        let s = self.water.as_ref().map(|w| w.field.signed_at(x, z)).unwrap_or(-1e3);
        let far = s > crate::ground_tone::FAR_LAND_SHORE_M && y > sea + crate::ground_tone::FAR_LAND_ABOVE_SEA_M;
        if !far && s > -1.5 {
            return None; // the water, the shore line itself
        }
        if self.is_hardscape(x, z) {
            return None;
        }
        // Keep grass and scrub off concrete retaining skirts / tilted road-cut aprons
        // beside elevated sidewalks and hillside roadways (e.g. Twin Peaks Overlook).
        if [(1.2, 0.0), (-1.2, 0.0), (0.0, 1.2), (0.0, -1.2), (2.2, 0.0), (-2.2, 0.0), (0.0, 2.2), (0.0, -2.2)]
            .into_iter()
            .any(|(dx, dz)| self.street.paved_at(x + dx, z + dz).is_some_and(|py| (py - y) > 0.18))
        {
            return None;
        }
        let class = self.land.as_ref().map(|l| l.class_at(x, z)).unwrap_or(0);
        // Mown park turf uses the near grass pass. Let the dedicated bank
        // geometry handle rushes instead of planting annual meadow patches
        // across the adjoining path or out into open water.
        let cover = if self.palace_park.as_ref().is_some_and(|park| {
            let scale = eo_data::groundscale::scale();
            (-2606. * scale..-2404. * scale).contains(&x) && (-2920. * scale..-2621. * scale).contains(&z)
                && eo_landmarks::waterfront::point_in_ring(&park.polygon, x, z)
                && !park.holes.iter().any(|ring| eo_landmarks::waterfront::point_in_ring(ring, x, z))
        }) {
            Some(Cover::Lawn)
        } else if mapped_rock {
            Some(Cover::Rock)
        } else if sand_cliff || self.cliff_band(x, z, s) {
            Some(Cover::Cliff)
        } else if far {
            match class {
                10 => Some(Cover::TallScrub),
                20 | 90 => Some(Cover::Scrub),
                30 | 40 | 100 | 0 => Some(Cover::WildGrass),
                60 => Some(Cover::Bare),
                _ => None,
            }
        } else {
            let green = eo_landmarks::ground_cover::installed().and_then(|c| c.tone_name_at(x, z).map(|n| (n, c.tree_class_at(x, z), c.meadow_at(x, z), c.tended_lawn_at(x, z))));
            let canopy = self.park.as_ref().filter(|p| p.contains(x, z)).and_then(|p| p.ground_sample(x, z));
            // (`--mown-grass`) OSM's `landuse=grass` is mown grass: only a meadow or grassland is
            // wild by its tag; mapped manicured lawns and irrigated lawn-dominated urban parks
            // (Mission Dolores Park, Alamo Square, etc., outside the Presidio) stay mown lawns
            // even on steep slopes or where the summer aerial image sees picnic blankets, worn
            // turf or walkway shoulders. Wild hill parks (Bernal, McLaren, Twin Peaks) keep their
            // annual grassland and coastal scrub.
            let mown = eo_landmarks::ground_cover::mown_grass();
            // Wild SF hill summits above 105 m real elevation (Twin Peaks, Bernal Heights,
            // Corona Heights, Mt. Davidson, Glen Canyon ridge, Tank Hill, McLaren Park)
            // are natural coastal grassland rather than irrigated mown lawns.
            let wild_hill = y > eo_data::groundscale::lift_by(WILD_HILL_REAL_M, eo_data::groundscale::height_scale());
            match green {
                Some(("wildGrass" | "dryGrass", _, _, _)) if class == 10 && canopy.is_some_and(|s| s.canopy > 0.62) => Some(Cover::WoodGreen),
                Some((name, tc, meadow, tended_lawn)) => match name {
                    "grass" if tc == 2 && class == 10 && self.park.as_ref().is_some_and(|p| p.contains(x, z)) => Some(Cover::WoodGreen),
                    "grass" if wild_hill => Some(Cover::WildGrass),
                    "grass" if tc == 7 && (meadow || !mown) => Some(Cover::WildGrass),
                    // the Presidio's park polygon spans forest, scrub and bluffs: there the land cover
                    // decides; a park's slope too steep to mow (INFERRED 18 degrees) is wild grass.
                    "grass" if self.in_presidio(x, z) && class == 10 => Some(Cover::Wood),
                    "grass" if self.in_presidio(x, z) && (class == 20 || class == 90) => Some(Cover::Scrub),
                    "grass" if mown && tended_lawn && !meadow && !self.in_presidio(x, z) => Some(Cover::Lawn),
                    "grass" if slope > 18.0 || (self.in_presidio(x, z) && class == 60) => Some(Cover::WildGrass),
                    "grass" if self.wild_park(x, z, y, slope) => Some(Cover::WildGrass),
                    "grass" => Some(Cover::Lawn),
                    "understory" if tc == 1 => Some(Cover::WoodGreen),
                    "understory" => Some(Cover::Scrub),
                    "duneScrub" => Some(Cover::DuneScrub),
                    "dryGrass" => Some(Cover::WildGrass),
                    // Flat urban `bareEarth` / `wornDirt` (decomposed-granite civic plaza
                    // centers like Civic Center Plaza w941346736, dirt courts/infields) stays
                    // bare; only natural hills, slopes, and the Presidio carry wild cover.
                    "bareEarth" | "wornDirt" if wild_hill || slope >= WILD_PARK_SLOPE_DEG || self.in_presidio(x, z) => Some(Cover::Bare),
                    "bareRock" => Some(Cover::Rock),
                    _ => None,
                },
                None => {
                    let presidio = self.in_presidio(x, z);
                    // Outside mapped parks and the Presidio, only natural hills and slopes
                    // carry wild grassland/scrub from raw 10 m WorldCover so flat downtown
                    // waterfront strips, plaza edges, and urban courtyards stay clean.
                    let natural = presidio || wild_hill || slope >= WILD_PARK_SLOPE_DEG;
                    match class {
                        10 if presidio => Some(Cover::Wood),
                        20 | 90 if natural => Some(Cover::Scrub),
                        30 | 100 if natural => Some(Cover::WildGrass),
                        60 if natural => Some(Cover::Bare),
                        _ => None,
                    }
                }
            }
        };
        // Keep wild grass/meadow/scrub patch centers slightly clear of hardscape edges so
        // ~1.1 m blade patches do not poke through adjacent concrete sidewalk slabs or pavers.
        if matches!(cover, Some(Cover::WildGrass | Cover::Scrub | Cover::TallScrub | Cover::DuneScrub | Cover::Bare)) {
            let m = GRASS_HARDSCAPE_MARGIN_M;
            if [(m, 0.0), (-m, 0.0), (0.0, m), (0.0, -m)].into_iter().any(|(dx, dz)| self.is_hardscape(x + dx, z + dz)) {
                return None;
            }
        }
        let l = (gx * gx + 1.0 + gz * gz).sqrt();
        let normal = [-gx / l, 1.0 / l, -gz / l];
        let r = 12.0;
        let ring: f64 = (0..8).map(|k| (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos()).map(|(sn, cs)| h(cs * r, sn * r)).sum::<f64>() / 8.0;
        let lithology = self.lithology_at(x, z, far, s);
        // round 3 (`--no-naip-planting`): on the open ground the NAIP image plants, the blades
        // take the season's grass (eo_look::season on the day, the far layer's green and
        // cured-grass albedos, which the terrain's far land uses too), not the drawn
        // ground's tone: that is a paved grey or a summer straw wherever the terrain's
        // own classes or its load-time season disagree with the image and the date.
        let ground = match cover {
            Some(Cover::WildGrass | Cover::Scrub | Cover::TallScrub | Cover::DuneScrub | Cover::Bare) if self.in_naip(x, z) => season_grass(x, z),
            _ => ground,
        };
        Some(Site { y, normal, ground, cover, lithology, shore_m: s.abs(), hollow_m: ring - y })
    }
}

/// The render model of a plant.
fn model_of(k: Kind) -> u32 {
    match k {
        Kind::Tree(i) => vm::V_TREE + i as u32,
        Kind::Shrub(i) => vm::V_SHRUB + i as u32,
        Kind::Grass => vm::V_GRASS,
        Kind::Tuft => vm::V_TUFT,
        Kind::Verge(form) => eo_render::props_lib2::VERGE_LIFE_BASE + form as u32,
        Kind::WornTurf(i) => eo_render::props_lib2::WORN_TURF_BASE + u32::from(i),
        Kind::CutTurf => eo_render::props_lib2::CUT_TURF,
        Kind::TeaTree(i) => eo_render::props_lib2::TEA_TREE_BASE + u32::from(i),
        Kind::SeepMonkeyflower(i) => eo_render::props_lib2::MONKEYFLOWER_BASE + u32::from(i),
        Kind::Bedding(i) => eo_render::props_lib2::BEDDING_BASE + u32::from(i),
        Kind::Mallard(i) => eo_render::props_lib2::MALLARD_BASE + u32::from(i),
        Kind::Hummingbird => eo_render::props_lib2::HUMMINGBIRD,
        Kind::Flower(i) => vm::V_FLOWER + i as u32,
        Kind::Rock(i) => vm::V_ROCK + (i as u32 % vm::V_ROCKS),
        Kind::ForkedTree(i) => vm::V_FORK + i as u32,
        Kind::Bank(form) => vm::V_BANK + form as u32,
        Kind::Meadow(i) => vm::V_MEADOW + (i as u32).min(vm::V_MEADOWS - 1),
        Kind::ParkSpecimen(i) => vm::V_SPECIMEN + (i as u32).min(vm::V_SPECIMENS - 1),
    }
}

/// A linear tint as the lamp word props_draw.wgsl unpacks (sRGB of tint / 4; alpha 255, never 0).
pub fn pack_tint(t: [f32; 3]) -> u32 {
    let e = |v: f32| {
        let l = (v / 4.0).clamp(0.0, 1.0);
        let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u32
    };
    e(t[0]) | (e(t[1]) << 8) | (e(t[2]) << 16) | (255 << 24)
}

/// The ground gradient as the pad word props_types.wgsl unpacks (`unpack2x16snorm` x 4).
pub fn pack_grad(g: [f32; 2]) -> u32 {
    let q = |v: f32| ((v / 4.0).clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    q(g[0]) | (q(g[1]) << 16)
}

pub(crate) mod observed;

fn plant_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Tree(_) => "coastal tree",
        Kind::Shrub(_) => "coastal shrub",
        Kind::Grass => "grass bunch",
        Kind::Tuft => "grass tuft",
        Kind::CutTurf => "clipped park turf",
        Kind::Verge(form) => form.name(),
        Kind::WornTurf(_) => "worn trackside turf",
        Kind::TeaTree(_) => "Polo Fields hedge",
        Kind::SeepMonkeyflower(_) => "seep monkeyflower",
        Kind::Bedding(_) => "Conservatory bedding",
        Kind::Mallard(_) => "mallard",
        Kind::Hummingbird => "Anna's hummingbird",
        Kind::Flower(_) => "wildflowers",
        Kind::Rock(_) => "hill rock",
        Kind::ForkedTree(_) => "forked park tree",
        Kind::Bank(form) => ["park cattail", "bank willow", "woodland fern", "lake rush"][form as usize],
        Kind::Meadow(i) => ["meadow sward", "meadow wild oats", "meadow fescue", "meadow clover and forbs", "meadow ice plant", "meadow thatch", "scrub coyote brush", "scrub sagebrush", "scrub bush lupine", "bare soil", "scrub poison oak", "scrub monkeyflower", "scrub coffeeberry", "scrub toyon", "seed stalks", "bluff buckwheat", "bluff herbs", "mustard", "bloom", "annual grassland"][(i as usize).min(19)],
        Kind::ParkSpecimen(i) => ["park fan palm", "park tall fan palm", "park date palm", "park blossom tree", "park hedge shrub", "park flax agave", "park fan palm b", "park medium fan palm", "park weeping eucalyptus", "park fan palm c"][(i as usize).min(9)],
    }
}

/// The plants as props instances (`slope` carries the rank, `lamp` the tint).
pub fn instances(plants: &[Plant], out: &mut Vec<GpuPropInstance>, counts: &mut std::collections::HashMap<&'static str, usize>) {
    for p in plants {
        let name = plant_name(p.kind);
        *counts.entry(name).or_insert(0) += 1;
        out.push(instance(p));
    }
}

pub(super) fn instance(p: &Plant) -> GpuPropInstance {
    let crown=match p.kind {
        Kind::Tree(sp) | Kind::ForkedTree(sp) if p.grad[0]!=0.0 => {
            let (h,r)=eo_landmarks::vegetation::FAR_TREE_SIZE[sp as usize];
            Some(pack_grad([p.grad[0],r/h]))
        }
        _=>None,
    };
    GpuPropInstance {
        pos: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
        yaw: p.yaw as f32,
        scale: p.scale,
        model: model_of(p.kind),
        variant: (p.rank * 255.0) as u32 | if crown.is_some() {1<<30} else {0}
            | if matches!(p.kind, Kind::Shrub(_)) && p.tip == eo_landmarks::headland::TIP_FAR_SCRUB { vm::FAR_SCRUB_BIT } else {0},
        // the alpha byte carries the grass tip word (eo_landmarks::vegetation::meadow_tip; 255 none).
        lamp: (pack_tint(p.tint) & 0x00ff_ffff) | ((p.tip as u32) << 24),
        slope: p.rank,
        pad: crown.unwrap_or_else(||pack_grad(p.grad)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fine_patch_heights_stay_inside_the_patch_footprint() {
        let mut ground = TerrainGrid { ox: 0., oz: 0., cell: 8., w: 40, h: 40,
            y: vec![f32::NAN; 1600], rgba: vec![0; 1600] };
        let side = eo_render::scene::TILE_CELLS + 1;
        let tile: Vec<_> = (0..side*side).map(|i| {
            let (x,z) = (4.+2.*(i%side) as f32, 4.+2.*(i/side) as f32);
            eo_render::scene::Vertex { pos: [x, x+z, z], normal: 0, color: 0xffffffff }
        }).collect();
        ground.copy_lattice_vertices(&tile, side);
        assert_eq!(ground.y[8*40+8], 136.);
        assert!(ground.y[8*40+9].is_nan());
        assert_eq!(ground.height(32., 32.), Some(64.));
    }

    #[test]
    fn tint_packs_as_the_shader_unpacks() {
        let w = pack_tint([1.0, 0.25, 4.0]);
        let un = |b: u32| {
            let s = ((w >> (8 * b)) & 255) as f32 / 255.0;
            (if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }) * 4.0
        };
        assert!((un(0) - 1.0).abs() < 0.02 && (un(1) - 0.25).abs() < 0.01 && (un(2) - 4.0).abs() < 0.01);
        assert_eq!(w >> 24, 255);
    }

    #[test]
    fn gradient_packs_as_snorm16_quarters() {
        let w = pack_grad([1.0, -2.0]);
        let un = |v: u32| (v as u16 as i16) as f32 / 32767.0 * 4.0;
        assert!((un(w & 0xffff) - 1.0).abs() < 1e-3 && (un(w >> 16) + 2.0).abs() < 1e-3);
    }

    #[test]
    fn naip_rows_follow_the_widened_tiles() {
        use eo_farshore::survey::naip::GRID;
        let tl = GRID.tile as f64 * GRID.dlat;
        let lon = GRID.west + 100.5 * GRID.dlon;
        // a tile's requested centre is its middle row.
        let centre = |t: f64| GRID.north - (t + 0.5) * tl;
        assert_eq!(naip_pixel(lon, centre(0.0)), Some((100, 1024)));
        assert_eq!(naip_pixel(lon, centre(3.0)), Some((100, 3 * 2048 + 1024)));
        // tile r001's first row (its centre plus 1023.5 square pixels) is r000's row 1624.
        assert_eq!(naip_pixel(lon, centre(1.0) + 1023.5 * GRID.dlon), Some((100, 1624)));
        // a tile's requested north edge is its row 211 (1024 (1 - dlat / dlon), half the overlap).
        assert_eq!(naip_pixel(lon, GRID.north - 1e-9).map(|p| p.1), Some(211));
        assert_eq!(naip_pixel(lon, GRID.north + 1e-6), None);
        assert_eq!(naip_pixel(GRID.west - 1e-6, centre(0.0)), None);
    }

    #[test]
    fn naip_boxes_are_odd_and_in_real_metres() {
        // the 3 m (game) plant box at the 1.25 ground scale: 2.4 m real, 4 columns of
        // 0.6 m (odd: 5) by 3.2 rows of 0.754 m (3); at scale 1.0: 5 by 4 (odd: 5).
        assert_eq!(naip_box(3.0, 1.25), (5, 3));
        assert_eq!(naip_box(3.0, 1.0), (5, 5));
        // the 6 m tree box: 4.8 m real, 8 by 6.4 (9, 7); at 1.0: 10 by 8 (11, 9).
        assert_eq!(naip_box(6.0, 1.25), (9, 7));
        assert_eq!(naip_box(6.0, 1.0), (11, 9));
        assert_eq!(naip_box(100.0, 1.25), (15, 15));
        assert!((NAIP_ROW_M - 0.7537).abs() < 1e-3);
    }

    #[test]
    fn the_tree_sand_berm_is_the_ground_tones() {
        assert_eq!(eo_landmarks::ground_cover::SAND_BERM_SURVEYED_M, crate::ground_tone::BERM_CREST_SURVEYED_M);
    }

    #[test]
    fn the_grid_draws_the_scene_triangle() {
        let g = TerrainGrid { ox: 0.0, oz: 0.0, cell: 10.0, w: 2, h: 2, y: vec![0.0, 10.0, 0.0, 0.0], rgba: vec![0xffff_ffff; 4] };
        // vertices at cell centres: (5, 5) 0, (15, 5) 10, (5, 15) 0, (15, 15) 0.
        assert_eq!(g.height(5.0, 5.0), Some(0.0));
        assert!((g.height(15.0 - 1e-9, 5.0).unwrap() - 10.0).abs() < 1e-6);
        // on the diagonal from (15, 5) to (5, 15) the height is linear between them.
        assert!((g.height(10.0, 10.0).unwrap() - 5.0).abs() < 1e-9);
        // past the diagonal the upper triangle (with (15, 15)) answers.
        assert!((g.height(14.0, 14.0).unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(g.height(-1.0, 5.0), None);
    }

    #[test]
    fn paved_plazas_exclude_paved_areas_holes_and_ferry_forecourt() {
        let areas = vec![
            eo_landmarks::plaza::Area {
                id: "osm-green-test-plaza".into(),
                kind: "park".into(),
                ground: "paved".into(),
                surface: "paving_stones".into(),
                polygon: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]],
                holes: vec![vec![[40.0, 40.0], [60.0, 40.0], [60.0, 60.0], [40.0, 60.0]]],
            },
            eo_landmarks::plaza::Area {
                id: "osm-green-test-lawn".into(),
                kind: "park".into(),
                ground: "vegetated".into(),
                surface: String::new(),
                polygon: vec![[200.0, 0.0], [300.0, 0.0], [300.0, 100.0], [200.0, 100.0]],
                holes: vec![],
            },
        ];
        let plazas = PavedPlazas::from_areas(&areas);
        assert!(plazas.contains(10.0, 10.0), "inside paved plaza");
        assert!(!plazas.contains(50.0, 50.0), "inside unpaved hole of paved plaza");
        assert!(!plazas.contains(250.0, 50.0), "vegetated park is not a paved plaza");
        // Ferry Building forecourt point (just in front of the plaza facade).
        let f = &plazas.ferry;
        let fx = f.o[0] + f.u[0] * 20.0 + f.n[0] * 10.0;
        let fz = f.o[1] + f.u[1] * 20.0 + f.n[1] * 10.0;
        assert!(plazas.contains(fx, fz), "Ferry Building forecourt is excluded as hardscape");
    }
}
