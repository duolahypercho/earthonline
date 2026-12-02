//! Opt-in `--streetscape` integration adapter between `eo-streetscape` and `eo-street`.
//!
//! When `StreetOptions::streetscape == false` (the default), none of this runs and
//! legacy `eo-street` stays 100% untouched.
//!
//! When `StreetOptions::streetscape == true`:
//! - Lazily builds and caches per-128m-tile `eo_streetscape::StreetscapeWorld` from
//!   the tile's streets (+ halo), `Terrain`, and `Rulebook::bundled("us-ca-sf")`.
//! - Exposes authoritative `CorridorRoadsideBand` zones for `eo-props` consumption
//!   and `StreetContract` for traffic/parking consumers.
//! - Populates exact 32-byte `eo_streetscape::VertexSemantics` on `TileMesh::semantics`
//!   aligned byte-for-byte with `eo-render` (`--streetscape-look`).
//! - Applies `eo-streetscape` S8 anti-fight and retaining-wall verge closure so
//!   fighting walkable surfaces and verge-banks-over-paving drop cleanly to 0!

use crate::{Layer, STREET_TILE_M, StreetWorld, TileMesh};
use eo_streetscape::access::CorridorRoadsideBand;
use eo_streetscape::contract::NoParkReason;
use eo_streetscape::geom2d::{P2, point_in_polygon, project_point_to_polyline};
use eo_streetscape::heights::GridElevationSampler;
use eo_streetscape::ingest::{GlobalFrame, ParkingSideHint, SourceNetwork, SourceOneway, SourceWay};
use eo_streetscape::{StreetscapeWorld, SurfaceKind, VertexSemantics, sem_flags, stable_id};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

impl StreetWorld {
    /// Lazily build and cache the `eo-streetscape` solved world for the streaming tile `key`.
    /// When `--streetscape-standalone` is enabled, solves and caches a full `512 m` (`4×4` tile)
    /// super-tile with a `256 m` context halo so full downtown blocks close cleanly and share
    /// one cached solve across 16 streaming tiles. Returns `None` when both switches are off.
    pub fn streetscape_tile(&self, key: (i32, i32)) -> Option<Arc<StreetscapeWorld>> {
        if !self.o.streetscape && !self.o.streetscape_standalone {
            return None;
        }
        if self.o.streetscape_standalone {
            return self.streetscape_supertile(key);
        }
        if let Some(cached) = self.streetscape_cache.lock().unwrap().get(&key) {
            return cached.clone();
        }
        let built = self.build_streetscape_tile(key).map(Arc::new);
        let mut cache = self.streetscape_cache.lock().unwrap();
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(key, built.clone());
        built
    }

    /// Solve & cache a deterministic `512 m × 512 m` (`4×4` streaming tiles) super-tile
    /// padded with a `256 m` halo (`1024 m × 1024 m` domain) containing `tile_key`.
    pub fn streetscape_supertile(&self, tile_key: (i32, i32)) -> Option<Arc<StreetscapeWorld>> {
        const CORE_TILES: i32 = 4;
        let st_key = (tile_key.0.div_euclid(CORE_TILES), tile_key.1.div_euclid(CORE_TILES));
        if let Some(cached) = self.streetscape_cache.lock().unwrap().get(&st_key) {
            return cached.clone();
        }
        let built = self.build_streetscape_supertile(st_key, CORE_TILES, 256.0).map(Arc::new);
        let mut cache = self.streetscape_cache.lock().unwrap();
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(st_key, built.clone());
        built
    }

    /// (`--streetscape-standalone`) Convert `eo-streetscape`'s S9 `StreetscapeTileMesh` for `key`
    /// directly into a render-ready `TileMesh` with native `StreetMaterial` palette colors,
    /// curb-distance scoring `kerb`, and exact 32-byte `VertexSemantics`.
    pub(crate) fn build_standalone_streetscape_tile_mesh(&self, key: (i32, i32)) -> Option<TileMesh> {
        let sw = self.streetscape_supertile(key)?;
        let Some(stm) = sw.meshes.tiles.get(&key) else {
            return Some(TileMesh::default());
        };
        let mat = crate::material::StreetMaterial::get();
        let pack = |rgb: [u8; 3]| -> u32 { crate::mesh::rgba(rgb) };
        let c_asphalt = pack(mat.asphalt_tint("default"));
        let c_gutter = pack(mat.tint("gutterPan"));
        let c_pad = pack(mat.tint("junction"));
        let c_curb_face = pack(mat.tint("curbFace"));
        let c_curb_top = pack(mat.tint("curbTop"));
        let c_walk = pack(mat.tint("sidewalk"));
        let c_ramp = pack(mat.tint("ramp"));
        let c_verge = pack(mat.tint("verge"));
        let c_bike = pack(mat.tint("markingBikeGreen"));

        let map_layer = |sk: SurfaceKind| -> Layer {
            match sk {
                SurfaceKind::Asphalt
                | SurfaceKind::Gutter
                | SurfaceKind::JunctionPad
                | SurfaceKind::ParkingLot
                | SurfaceKind::BikeLane
                | SurfaceKind::Median => Layer::Carriageway,
                SurfaceKind::CurbFace | SurfaceKind::RetainingWall => Layer::CurbFace,
                SurfaceKind::CurbTop => Layer::CurbTop,
                SurfaceKind::Sidewalk | SurfaceKind::Plaza | SurfaceKind::DrivewayApron => Layer::Sidewalk,
                SurfaceKind::CurbRamp => Layer::Ramp,
                SurfaceKind::Verge | SurfaceKind::Grass => Layer::Verge,
                SurfaceKind::Marking => Layer::Marking,
            }
        };

        let pitch = self.o.scoring_pitch_m.max(0.5) as f32;
        let period = 2.0 * pitch;
        let wrap_walk_kerb = |d: f32| -> f32 {
            if !d.is_finite() || d < 0.0 {
                0.5
            } else if d <= 6.20 {
                d
            } else {
                let shift = (((d - pitch).max(0.0) / period).floor()) * period;
                (d - shift).clamp(0.0, 6.20)
            }
        };

        let n_verts = stm.positions.len();
        let mut colors = Vec::with_capacity(n_verts);
        let mut kerb = Vec::with_capacity(n_verts);
        for i in 0..n_verts {
            let sem = stm.semantics[i];
            let sk = surface_kind_from_u8(sem.surface_kind);
            let col = match sk {
                SurfaceKind::Asphalt | SurfaceKind::ParkingLot | SurfaceKind::Median => c_asphalt,
                SurfaceKind::Gutter => c_gutter,
                SurfaceKind::JunctionPad => c_pad,
                SurfaceKind::CurbFace => {
                    if sem.flags & sem_flags::RED_CURB != 0 {
                        stm.colors[i]
                    } else {
                        c_curb_face
                    }
                }
                SurfaceKind::RetainingWall => c_curb_face,
                SurfaceKind::CurbTop => c_curb_top,
                SurfaceKind::Sidewalk | SurfaceKind::Plaza | SurfaceKind::DrivewayApron => c_walk,
                SurfaceKind::CurbRamp => c_ramp,
                SurfaceKind::Verge | SurfaceKind::Grass => c_verge,
                SurfaceKind::BikeLane => c_bike,
                SurfaceKind::Marking => stm.colors[i],
            };
            let k = match sk {
                SurfaceKind::Sidewalk | SurfaceKind::Plaza | SurfaceKind::DrivewayApron => {
                    wrap_walk_kerb(sem.gutter_dist_m)
                }
                SurfaceKind::CurbFace | SurfaceKind::RetainingWall => sem.uv[1].clamp(0.0, 6.20),
                SurfaceKind::Asphalt | SurfaceKind::Gutter | SurfaceKind::BikeLane => {
                    if sem.gutter_dist_m >= 0.0 {
                        sem.gutter_dist_m.clamp(0.0, 6.20)
                    } else {
                        -1.0
                    }
                }
                SurfaceKind::Marking => 0.5,
                _ => -1.0,
            };
            colors.push(col);
            kerb.push(k);
        }

        let layers: Vec<Layer> = stm.surface_kinds.iter().copied().map(map_layer).collect();
        let mut m = TileMesh {
            positions: stm.positions.clone(),
            normals: stm.normals.clone(),
            colors,
            kerb,
            indices: stm.indices.clone(),
            layers,
            edge_paving: Vec::new(),
            semantics: stm.semantics.clone(),
        };
        self.apply_surface_overlays(key, &mut m);
        Some(m)
    }

    fn build_streetscape_supertile(
        &self,
        st_key: (i32, i32),
        core_tiles: i32,
        halo_m: f64,
    ) -> Option<StreetscapeWorld> {
        let tx0 = st_key.0 * core_tiles;
        let tx1 = tx0 + core_tiles;
        let tz0 = st_key.1 * core_tiles;
        let tz1 = tz0 + core_tiles;
        let min_x = tx0 as f64 * STREET_TILE_M - halo_m;
        let max_x = tx1 as f64 * STREET_TILE_M + halo_m;
        let min_z = tz0 as f64 * STREET_TILE_M - halo_m;
        let max_z = tz1 as f64 * STREET_TILE_M + halo_m;
        let halo_tiles = (halo_m / STREET_TILE_M).ceil() as i32 + 1;

        let scale = eo_data::groundscale::scale();
        let mut net = SourceNetwork::empty(
            &format!("sf-st-{}_{}", st_key.0, st_key.1),
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, scale),
        );

        let mut seen_roads = HashSet::new();
        for tj in (tz0 - halo_tiles)..(tz1 + halo_tiles) {
            for ti in (tx0 - halo_tiles)..(tx1 + halo_tiles) {
                let Some(refs) = self.tiles.get(&(ti, tj)) else { continue };
                for &(ei, _) in &refs.spans {
                    let e = &self.plan.entries[ei as usize];
                    if !seen_roads.insert(e.road) {
                        continue;
                    }
                    let seg = &self.city.segments[e.road];
                    if seg.points.len() < 2 {
                        continue;
                    }
                    if !polyline_intersects_aabb(&seg.points, min_x, max_x, min_z, max_z) {
                        continue;
                    }
                    let id = seg.street_id.clone().unwrap_or_else(|| seg.id.clone());
                    let mut sw = SourceWay::simple(&id, &seg.street_name, &seg.highway, seg.points.clone());
                    sw.oneway = match seg.oneway.as_str() {
                        "increasing" | "true" | "yes" | "1" => SourceOneway::Forward,
                        "decreasing" | "-1" => SourceOneway::Reverse,
                        _ => SourceOneway::Both,
                    };
                    sw.lanes = seg.lanes.filter(|l| l.is_finite() && *l >= 1.0).map(|l| l.round() as u32);
                    if seg.width.is_finite() && seg.width > 1.0 {
                        sw.width_m = Some(seg.width);
                    }
                    sw.sidewalk_right_m = seg.sidewalk_left.or(seg.sidewalk_w);
                    sw.sidewalk_left_m = seg.sidewalk_right.or(seg.sidewalk_w);
                    if seg.parking[0] > 0.5 {
                        sw.parking_right = ParkingSideHint::Parallel;
                    }
                    if seg.parking[1] > 0.5 {
                        sw.parking_left = ParkingSideHint::Parallel;
                    }
                    if seg.cycle[0] > 0.5 {
                        sw.bike_right = true;
                    }
                    if seg.cycle[1] > 0.5 {
                        sw.bike_left = true;
                    }
                    sw.median_width_m = (seg.median > 0.2).then_some(seg.median);
                    sw.bridge = seg.separated;
                    sw.layer = if seg.separated { 1 } else { 0 };
                    sw.maxspeed_mps = seg.maxspeed_kmh.filter(|v| *v > 1.0).map(|v| v / 3.6);
                    net.ways.push(sw);
                }
            }
        }
        if net.ways.is_empty() {
            return None;
        }
        let (sig_map, xing_map) = self.streetscape_poi_index();
        for tj in (tz0 - halo_tiles)..(tz1 + halo_tiles) {
            for ti in (tx0 - halo_tiles)..(tx1 + halo_tiles) {
                let nk = (ti, tj);
                if let Some(pts) = sig_map.get(&nk) {
                    for &p in pts {
                        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
                            net.signals.push(p);
                        }
                    }
                }
                if let Some(pts) = xing_map.get(&nk) {
                    for &p in pts {
                        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
                            net.crossings.push(p);
                        }
                    }
                }
            }
        }
        let b_pad = 32.0;
        net.buildings = self
            .buildings
            .rings_in_aabb(min_x - b_pad, max_x + b_pad, min_z - b_pad, max_z + b_pad);
        let sampler = GridElevationSampler(&self.terrain.grid);
        StreetscapeWorld::build(&net, &sampler).ok()
    }

    /// Roadside furnishing/throughway bands exported by `eo-streetscape` for `eo-props`
    /// consumption when `--streetscape` is enabled.
    pub fn streetscape_bands_for(&self, key: (i32, i32), way_id: &str) -> Vec<CorridorRoadsideBand> {
        let Some(sw) = self.streetscape_tile(key) else {
            return Vec::new();
        };
        let norm = way_id.strip_prefix("sf-street-").unwrap_or(way_id);
        sw.access
            .bands
            .iter()
            .filter(|b| {
                b.source_way_ids
                    .iter()
                    .any(|id| id == way_id || id == norm || id.strip_prefix("sf-street-") == Some(norm))
            })
            .cloned()
            .collect()
    }

    fn streetscape_poi_index(
        &self,
    ) -> &(HashMap<(i32, i32), Vec<[f64; 2]>>, HashMap<(i32, i32), Vec<[f64; 2]>>) {
        self.streetscape_poi.get_or_init(|| {
            let mut signals: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
            for it in &self.city.intersections {
                if it.sig.is_some() {
                    signals.entry(crate::tile_key(it.x, it.z)).or_default().push([it.x, it.z]);
                }
            }
            let mut crossings: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
            for &(p, _) in &self.city.crossing_nodes {
                crossings.entry(crate::tile_key(p[0], p[1])).or_default().push(p);
            }
            for &p in &self.city.continental {
                crossings.entry(crate::tile_key(p[0], p[1])).or_default().push(p);
            }
            (signals, crossings)
        })
    }

    fn build_streetscape_tile(&self, key: (i32, i32)) -> Option<StreetscapeWorld> {
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let halo = 32.0;
        let (min_x, max_x) = (x0 - halo, x0 + STREET_TILE_M + halo);
        let (min_z, max_z) = (z0 - halo, z0 + STREET_TILE_M + halo);

        let scale = eo_data::groundscale::scale();
        let mut net = SourceNetwork::empty(
            &format!("sf-tile-{}_{}", key.0, key.1),
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, scale),
        );

        let mut seen_roads = HashSet::new();
        for dj in -1..=1 {
            for di in -1..=1 {
                let Some(refs) = self.tiles.get(&(key.0 + di, key.1 + dj)) else { continue };
                for &(ei, _) in &refs.spans {
                    let e = &self.plan.entries[ei as usize];
                    if !seen_roads.insert(e.road) {
                        continue;
                    }
                    let seg = &self.city.segments[e.road];
                    if seg.points.len() < 2 {
                        continue;
                    }
                    if !polyline_intersects_aabb(&seg.points, min_x, max_x, min_z, max_z) {
                        continue;
                    }
                    let id = seg.street_id.clone().unwrap_or_else(|| seg.id.clone());
                    let mut sw = SourceWay::simple(&id, &seg.street_name, &seg.highway, seg.points.clone());
                    sw.oneway = match seg.oneway.as_str() {
                        "increasing" | "true" | "yes" | "1" => SourceOneway::Forward,
                        "decreasing" | "-1" => SourceOneway::Reverse,
                        _ => SourceOneway::Both,
                    };
                    sw.lanes = seg.lanes.filter(|l| l.is_finite() && *l >= 1.0).map(|l| l.round() as u32);
                    if seg.width.is_finite() && seg.width > 1.0 {
                        sw.width_m = Some(seg.width);
                    }
                    // In `eo-street`, `sidewalk_left` (`walks[0]`) sits on `+n = (-dz, dx)`, which
                    // matches `eo-streetscape`'s `+1` (`right_normal`), just like `parking[0]` and `cycle[0]`.
                    sw.sidewalk_right_m = seg.sidewalk_left.or(seg.sidewalk_w);
                    sw.sidewalk_left_m = seg.sidewalk_right.or(seg.sidewalk_w);
                    if seg.parking[0] > 0.5 {
                        sw.parking_right = ParkingSideHint::Parallel;
                    }
                    if seg.parking[1] > 0.5 {
                        sw.parking_left = ParkingSideHint::Parallel;
                    }
                    if seg.cycle[0] > 0.5 {
                        sw.bike_right = true;
                    }
                    if seg.cycle[1] > 0.5 {
                        sw.bike_left = true;
                    }
                    sw.median_width_m = (seg.median > 0.2).then_some(seg.median);
                    sw.bridge = seg.separated;
                    sw.layer = if seg.separated { 1 } else { 0 };
                    sw.maxspeed_mps = seg.maxspeed_kmh.filter(|v| *v > 1.0).map(|v| v / 3.6);
                    net.ways.push(sw);
                }
            }
        }

        if net.ways.is_empty() {
            return None;
        }
        let (sig_map, xing_map) = self.streetscape_poi_index();
        for dj in -1..=1 {
            for di in -1..=1 {
                let nk = (key.0 + di, key.1 + dj);
                if let Some(pts) = sig_map.get(&nk) {
                    for &p in pts {
                        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
                            net.signals.push(p);
                        }
                    }
                }
                if let Some(pts) = xing_map.get(&nk) {
                    for &p in pts {
                        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
                            net.crossings.push(p);
                        }
                    }
                }
            }
        }
        // Populate local building footprints within tile + halo + 32 m corridor-probe margin
        // so S1 covered-passage filtering and the S2 Building-Envelope Corridor Solver run on real walls.
        let b_pad = 32.0;
        net.buildings = self
            .buildings
            .rings_in_aabb(min_x - b_pad, max_x + b_pad, min_z - b_pad, max_z + b_pad);
        let sampler = GridElevationSampler(&self.terrain.grid);
        StreetscapeWorld::build(&net, &sampler).ok()
    }

    /// Apply `--streetscape` S8-S9 post-pass to `mesh` for tile `key`:
    /// 1. Pass A: Convergent anti-fight separation on paved walkable layers (same-tile
    ///    and cross-tile, including multi-sheet stacks and folded quads).
    /// 2. Pass B: Retaining-wall verge closure AFTER paved anti-fight so NO `Layer::Verge`
    ///    triangle rises > 2 mm above any paved triangle in this tile or neighbor tiles.
    /// 3. Pass C: Convergent verge anti-fight dropping ONLY lower `Layer::Verge` triangles
    ///    within `(0.5 mm..8 mm)` below any paved or higher `Verge` triangle.
    /// 4. Populates exact 32-byte `TileMesh::semantics` (`VertexSemantics`) for every vertex
    ///    from the tile's `eo-streetscape` layout (`lane_id`, `uv`, `wheel_path_coord`,
    ///    `stop_line_dist_m`, `gutter_dist_m`, `wear_seed`, `flags`).
    pub(crate) fn apply_streetscape_tile_pass(&self, key: (i32, i32), mesh: &mut TileMesh) {
        if mesh.indices.is_empty() {
            mesh.semantics.clear();
            return;
        }

        let verge_tris: Vec<usize> = mesh
            .layers
            .iter()
            .enumerate()
            .filter_map(|(t, &layer)| (layer == Layer::Verge).then_some(t))
            .collect();

        // Step 1 (Pass A-local): Pure same-tile paved anti-fight using exact 2D convex triangle-
        // triangle clipping. Bounded (`loser_excess <= 50 mm`, cumulative drop `<= 150 mm`) so
        // steeply crossing hill planes never domino-drop into the ground carpet.
        let mut isolated_tri: HashSet<usize> = HashSet::new();
        let mut cum_drop: HashMap<usize, f64> = HashMap::new();
        run_local_paved_antifight(key, mesh, &mut isolated_tri, &mut cum_drop, None);

        // Compute walkable bbox of `mesh` once so we only load overlapping neighbor tiles.
        let (mut wmin_x, mut wmax_x, mut wmin_z, mut wmax_z) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for (t, &layer) in mesh.layers.iter().enumerate() {
            if !layer.walkable() {
                continue;
            }
            for k in 0..3 {
                let p = mesh.positions[mesh.indices[3 * t + k] as usize];
                wmin_x = wmin_x.min(p[0] as f64);
                wmax_x = wmax_x.max(p[0] as f64);
                wmin_z = wmin_z.min(p[2] as f64);
                wmax_z = wmax_z.max(p[2] as f64);
            }
        }

        // Step 2: Load overlapping neighbor tiles once and run their bounded local paved anti-fight
        // ONLY on neighbor triangles overlapping `mesh`'s walkable bbox (+ 16 m margin) so cross-tile
        // anti-fight and verge tucking see neighbors' true post-local border heights with minimal cost!
        let mut neighbor_meshes: Vec<((i32, i32), TileMesh)> = Vec::new();
        if wmin_x.is_finite() {
            let roi = [wmin_x - 16.0, wmax_x + 16.0, wmin_z - 16.0, wmax_z + 16.0];
            for dj in -1..=1 {
                for di in -1..=1 {
                    if di == 0 && dj == 0 {
                        continue;
                    }
                    let nk = (key.0 + di, key.1 + dj);
                    let nx0 = nk.0 as f64 * STREET_TILE_M;
                    let nz0 = nk.1 as f64 * STREET_TILE_M;
                    if wmax_x < nx0 - 24.0
                        || wmin_x > nx0 + STREET_TILE_M + 24.0
                        || wmax_z < nz0 - 24.0
                        || wmin_z > nz0 + STREET_TILE_M + 24.0
                    {
                        continue;
                    }
                    if self.tiles.contains_key(&nk) {
                        let mut nm = self.draw_tile(nk, false);
                        let mut n_iso = HashSet::new();
                        let mut n_cum = HashMap::new();
                        run_local_paved_antifight(nk, &mut nm, &mut n_iso, &mut n_cum, Some(roi));
                        neighbor_meshes.push((nk, nm));
                    }
                }
            }
        }

        // Step 3 (Pass A-cross): Bounded cross-tile paved anti-fight against neighbors' post-local
        // border triangles (only drops the deterministic loser, capped at `<= 150 mm` cumulative).
        if !neighbor_meshes.is_empty() {
            let mut local_paved: Vec<(usize, [[f64; 3]; 3], [f64; 4])> = Vec::new();
            let mut lgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (t, layer) in mesh.layers.iter().enumerate() {
                if !layer.walkable() || *layer == Layer::Verge {
                    continue;
                }
                let pts = tri_pts(mesh, t);
                let bb = tri_bbox(&pts);
                let idx = local_paved.len();
                insert_grid(&mut lgrid, idx, &bb, 8.0);
                local_paved.push((t, pts, bb));
            }
            if !local_paved.is_empty() {
                let mut neigh_paved: Vec<(((i32, i32), usize), [[f64; 3]; 3], [f64; 4])> = Vec::new();
                for (nk, nm) in &neighbor_meshes {
                    for (u, layer) in nm.layers.iter().enumerate() {
                        if !layer.walkable() || *layer == Layer::Verge {
                            continue;
                        }
                        let pts = tri_pts(nm, u);
                        let bb = tri_bbox(&pts);
                        if bb[1] < wmin_x - 1.0 || bb[0] > wmax_x + 1.0 || bb[3] < wmin_z - 1.0 || bb[2] > wmax_z + 1.0 {
                            continue;
                        }
                        neigh_paved.push(((*nk, u), pts, bb));
                    }
                }

                let mut cross_pairs: Vec<(usize, usize)> = Vec::new();
                let mut seen_i: Vec<usize> = Vec::new();
                for (ni, &(_, _, nbb)) in neigh_paved.iter().enumerate() {
                    seen_i.clear();
                    let gx0 = (nbb[0] / 8.0).floor() as i32;
                    let gx1 = (nbb[1] / 8.0).floor() as i32;
                    let gz0 = (nbb[2] / 8.0).floor() as i32;
                    let gz1 = (nbb[3] / 8.0).floor() as i32;
                    for gz in gz0..=gz1 {
                        for gx in gx0..=gx1 {
                            let Some(bucket) = lgrid.get(&(gx, gz)) else { continue };
                            for &li in bucket {
                                let lbb = local_paved[li].2;
                                if lbb[1] < nbb[0] - 1e-4
                                    || lbb[0] > nbb[1] + 1e-4
                                    || lbb[3] < nbb[2] - 1e-4
                                    || lbb[2] > nbb[3] + 1e-4
                                {
                                    continue;
                                }
                                seen_i.push(li);
                            }
                        }
                    }
                    seen_i.sort_unstable();
                    seen_i.dedup();
                    for &li in &seen_i {
                        cross_pairs.push((li, ni));
                    }
                }

                let mut cross_dropped = false;
                for _iter in 0..6 {
                    let mut drops: HashMap<usize, f64> = HashMap::new();
                    for &(li, ni) in &cross_pairs {
                        let t = local_paved[li].0;
                        if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                            &local_paved[li].1,
                            (key, t),
                            false,
                            &neigh_paved[ni].1,
                            neigh_paved[ni].0,
                            false,
                        ) {
                            if !i_wins {
                                let used = cum_drop.get(&t).copied().unwrap_or(0.0);
                                let avail = (0.150 - used).max(0.0);
                                if avail >= 0.015 {
                                    let actual = drop_m.min(avail);
                                    drops.entry(li).and_modify(|v| *v = v.max(actual)).or_insert(actual);
                                }
                            }
                        }
                    }
                    if drops.is_empty() {
                        break;
                    }
                    cross_dropped = true;
                    for (li, drop_m) in drops {
                        let t = local_paved[li].0;
                        drop_tri_isolated(mesh, &mut isolated_tri, t, drop_m);
                        *cum_drop.entry(t).or_insert(0.0) += drop_m;
                        local_paved[li].1 = tri_pts(mesh, t);
                    }
                }
                if cross_dropped {
                    run_local_paved_antifight(key, mesh, &mut isolated_tri, &mut cum_drop, None);
                }
            }
        }

        // Step 4 (Pass B): S8 Retaining-wall verge closure AFTER Steps 1-3 so no `Layer::Verge`
        // triangle pokes above or sits flush inside any paved triangle (same-tile or neighbor).
        if !verge_tris.is_empty() {
            const VERGE_INTERIOR: [(f64, f64); 10] = [
                (1.0 / 3.0, 1.0 / 3.0),
                (0.60, 0.20),
                (0.20, 0.60),
                (0.20, 0.20),
                (0.80, 0.10),
                (0.10, 0.80),
                (0.10, 0.10),
                (0.48, 0.48),
                (0.48, 0.04),
                (0.04, 0.48),
            ];
            const VERGE_VERTS: [(f64, f64); 3] = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)];

            let (mut vmin_x, mut vmax_x, mut vmin_z, mut vmax_z) =
                (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &t in &verge_tris {
                for k in 0..3 {
                    let p = mesh.positions[mesh.indices[3 * t + k] as usize];
                    vmin_x = vmin_x.min(p[0] as f64);
                    vmax_x = vmax_x.max(p[0] as f64);
                    vmin_z = vmin_z.min(p[2] as f64);
                    vmax_z = vmax_z.max(p[2] as f64);
                }
            }

            let mut paved_tris: Vec<([[f64; 3]; 3], [f64; 4])> = Vec::new();
            let collect_paved = |m: &TileMesh, out: &mut Vec<([[f64; 3]; 3], [f64; 4])>| {
                for (t, layer) in m.layers.iter().enumerate() {
                    if !matches!(layer, Layer::Carriageway | Layer::CurbTop | Layer::Ramp | Layer::Sidewalk) {
                        continue;
                    }
                    let p = tri_pts(m, t);
                    let bb = tri_bbox(&p);
                    if bb[1] < vmin_x - 1.0 || bb[0] > vmax_x + 1.0 || bb[3] < vmin_z - 1.0 || bb[2] > vmax_z + 1.0 {
                        continue;
                    }
                    out.push((p, bb));
                }
            };
            collect_paved(mesh, &mut paved_tris);
            for (_, nm) in &neighbor_meshes {
                collect_paved(nm, &mut paved_tris);
            }

            let mut pgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (ti, (_, bb)) in paved_tris.iter().enumerate() {
                insert_grid(&mut pgrid, ti, bb, 16.0);
            }

            let paved_min_max_at = |x: f64, z: f64, ref_y: f64| -> Option<(f64, f64)> {
                let k = ((x / 16.0).floor() as i32, (z / 16.0).floor() as i32);
                let list = pgrid.get(&k)?;
                let mut best: Option<(f64, f64)> = None;
                for &ti in list {
                    let (p, bb) = &paved_tris[ti];
                    if x < bb[0] - 1e-4 || x > bb[1] + 1e-4 || z < bb[2] - 1e-4 || z > bb[3] + 1e-4 {
                        continue;
                    }
                    if let Some(h) = tri_height_at(p, x, z) {
                        // Ignore distant elevated decks (> 2 m above verge) when computing ground tuck.
                        if h - ref_y > 2.0 {
                            continue;
                        }
                        best = Some(best.map_or((h, h), |(lo, hi)| (lo.min(h), hi.max(h))));
                    }
                }
                best
            };

            for &t in &verge_tris {
                let p = tri_pts(mesh, t);
                let mut needs_tuck = false;
                let mut max_drop = 0.0f64;
                // Strictly interior points of a verge overlapping paving (including internal
                // seams between adjacent paved triangles) must sit cleanly underneath paving
                // with full margin for bounded (<= 150 mm) neighbor paved drops.
                for &(wa, wb) in &VERGE_INTERIOR {
                    let wc = 1.0 - wa - wb;
                    let x = p[0][0] * wa + p[1][0] * wb + p[2][0] * wc;
                    let z = p[0][2] * wa + p[1][2] * wb + p[2][2] * wc;
                    let vy = p[0][1] * wa + p[1][1] * wb + p[2][1] * wc;
                    if let Some((py_min, py_max)) = paved_min_max_at(x, z, vy) {
                        if vy > py_max + 0.002 || vy > py_min - 0.155 {
                            needs_tuck = true;
                            max_drop = max_drop.max(vy - (py_min - 0.185));
                        }
                    }
                }
                for &(wa, wb) in &VERGE_VERTS {
                    let wc = 1.0 - wa - wb;
                    let x = p[0][0] * wa + p[1][0] * wb + p[2][0] * wc;
                    let z = p[0][2] * wa + p[1][2] * wb + p[2][2] * wc;
                    let vy = p[0][1] * wa + p[1][1] * wb + p[2][1] * wc;
                    if let Some((py_min, py_max)) = paved_min_max_at(x, z, vy) {
                        if vy > py_max + 0.002 {
                            needs_tuck = true;
                            max_drop = max_drop.max(vy - (py_min - 0.185));
                        }
                    }
                }
                if needs_tuck && max_drop > 0.0 {
                    drop_tri_isolated(mesh, &mut isolated_tri, t, max_drop);
                }
            }

            // Step 3 (Pass C): Exact 2D-clip convergent verge anti-fight (up to 6 iterations):
            // paved ALWAYS beats verge, and between two verges only the loser drops!
            struct AllTri {
                local_t: Option<usize>,
                is_verge: bool,
                sort_key: ((i32, i32), usize),
                pts: [[f64; 3]; 3],
                bb: [f64; 4],
            }
            let mut all_walk: Vec<AllTri> = Vec::new();
            let mut vgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (t, &layer) in mesh.layers.iter().enumerate() {
                if !layer.walkable() {
                    continue;
                }
                let pts = tri_pts(mesh, t);
                let bb = tri_bbox(&pts);
                if layer != Layer::Verge
                    && (bb[1] < vmin_x - 1.0 || bb[0] > vmax_x + 1.0 || bb[3] < vmin_z - 1.0 || bb[2] > vmax_z + 1.0)
                {
                    continue;
                }
                let idx = all_walk.len();
                insert_grid(&mut vgrid, idx, &bb, 8.0);
                all_walk.push(AllTri {
                    local_t: Some(t),
                    is_verge: layer == Layer::Verge,
                    sort_key: (key, t),
                    pts,
                    bb,
                });
            }
            let local_all_count = all_walk.len();
            for (nk, nm) in &neighbor_meshes {
                for (u, &layer) in nm.layers.iter().enumerate() {
                    if !layer.walkable() {
                        continue;
                    }
                    let pts = tri_pts(nm, u);
                    let bb = tri_bbox(&pts);
                    if bb[1] < vmin_x - 1.0 || bb[0] > vmax_x + 1.0 || bb[3] < vmin_z - 1.0 || bb[2] > vmax_z + 1.0 {
                        continue;
                    }
                    let idx = all_walk.len();
                    insert_grid(&mut vgrid, idx, &bb, 8.0);
                    all_walk.push(AllTri {
                        local_t: None,
                        is_verge: layer == Layer::Verge,
                        sort_key: (*nk, u),
                        pts,
                        bb,
                    });
                }
            }

            let mut verge_pairs: Vec<(usize, usize)> = Vec::new();
            let mut seen_j: Vec<usize> = Vec::new();
            for wi in 0..local_all_count {
                if !all_walk[wi].is_verge {
                    continue;
                }
                seen_j.clear();
                let bb = all_walk[wi].bb;
                let gx0 = (bb[0] / 8.0).floor() as i32;
                let gx1 = (bb[1] / 8.0).floor() as i32;
                let gz0 = (bb[2] / 8.0).floor() as i32;
                let gz1 = (bb[3] / 8.0).floor() as i32;
                for gz in gz0..=gz1 {
                    for gx in gx0..=gx1 {
                        let Some(bucket) = vgrid.get(&(gx, gz)) else { continue };
                        for &wj in bucket {
                            if wj == wi {
                                continue;
                            }
                            if all_walk[wj].is_verge && wj < local_all_count && wj < wi {
                                continue;
                            }
                            let qbb = all_walk[wj].bb;
                            if bb[1] < qbb[0] - 1e-4
                                || bb[0] > qbb[1] + 1e-4
                                || bb[3] < qbb[2] - 1e-4
                                || bb[2] > qbb[3] + 1e-4
                            {
                                continue;
                            }
                            seen_j.push(wj);
                        }
                    }
                }
                seen_j.sort_unstable();
                seen_j.dedup();
                for &wj in &seen_j {
                    verge_pairs.push((wi, wj));
                }
            }

            for _iter in 0..6 {
                let mut drops: HashMap<usize, f64> = HashMap::new();
                for &(wi, wj) in &verge_pairs {
                    if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                        &all_walk[wi].pts,
                        all_walk[wi].sort_key,
                        all_walk[wi].is_verge,
                        &all_walk[wj].pts,
                        all_walk[wj].sort_key,
                        all_walk[wj].is_verge,
                    ) {
                        if i_wins {
                            if all_walk[wj].is_verge && all_walk[wj].local_t.is_some() {
                                drops.entry(wj).and_modify(|v| *v = v.max(drop_m)).or_insert(drop_m);
                            }
                        } else {
                            drops.entry(wi).and_modify(|v| *v = v.max(drop_m)).or_insert(drop_m);
                        }
                    }
                }
                if drops.is_empty() {
                    break;
                }
                for (wi, drop_m) in drops {
                    let t = all_walk[wi].local_t.unwrap();
                    drop_tri_isolated(mesh, &mut isolated_tri, t, drop_m);
                    all_walk[wi].pts = tri_pts(mesh, t);
                }
            }
        }

        // 3. Populate exact 32-byte `VertexSemantics` for every vertex from `eo-streetscape`!
        let sw = self.streetscape_tile(key);
        let gutter_rgb = crate::mesh::gutter_rgb();
        let pad_rgb = crate::mesh::pad_rgb();
        let mut vlayer = vec![Layer::Carriageway; mesh.positions.len()];
        for (t, &layer) in mesh.layers.iter().enumerate() {
            for k in 0..3 {
                vlayer[mesh.indices[3 * t + k] as usize] = layer;
            }
        }

        // Precompute AABB-indexed lane polylines, red-curb masks, and crosswalk polygons ONCE per tile!
        struct PreLane {
            id: u16,
            pts: Vec<P2>,
            len: f64,
            width_m: f64,
            bb: [f64; 4],
        }
        let mut pre_lanes: Vec<PreLane> = Vec::new();
        let mut pre_red_curbs: Vec<(&[P2], [f64; 4])> = Vec::new();
        let mut pre_crosswalks: Vec<(&[P2], [f64; 4])> = Vec::new();
        if let Some(ref sw) = sw {
            for (li, lane) in sw.contract.traffic_graph.lanes.iter().enumerate() {
                if lane.centerline_3d.len() < 2 {
                    continue;
                }
                let pts: Vec<P2> = lane.centerline_3d.iter().map(|q| [q[0], q[2]]).collect();
                let (mn, mx) = eo_streetscape::geom2d::bbox(&pts);
                let pad = lane.width_m * 0.6 + 0.5;
                pre_lanes.push(PreLane {
                    id: (li as u16).saturating_add(1),
                    len: eo_streetscape::geom2d::polyline_length(&pts),
                    pts,
                    width_m: lane.width_m,
                    bb: [mn[0] - pad, mx[0] + pad, mn[1] - pad, mx[1] + pad],
                });
            }
            for m in &sw.contract.parking_map.no_park_masks {
                if m.reason == NoParkReason::RedCurbDaylighting && m.polygon_2d.len() >= 3 {
                    let (mn, mx) = eo_streetscape::geom2d::bbox(&m.polygon_2d);
                    pre_red_curbs.push((&m.polygon_2d, [mn[0], mx[0], mn[1], mx[1]]));
                }
            }
            for cw in &sw.contract.pedestrian_graph.crosswalks {
                if cw.polygon_2d.len() >= 3 {
                    let (mn, mx) = eo_streetscape::geom2d::bbox(&cw.polygon_2d);
                    pre_crosswalks.push((&cw.polygon_2d, [mn[0], mx[0], mn[1], mx[1]]));
                }
            }
        }

        let mut semantics = Vec::with_capacity(mesh.positions.len());
        let tile_seed = (stable_id("tile", &format!("{}:{}", key.0, key.1)) & 0xFFFF_FFFF) as u32;

        for (vi, &p) in mesh.positions.iter().enumerate() {
            let layer = vlayer[vi];
            let rgb = mesh.colors[vi] & 0x00ff_ffff;
            let skind = match layer {
                Layer::Carriageway => {
                    if rgb == gutter_rgb {
                        SurfaceKind::Gutter
                    } else if rgb == pad_rgb {
                        SurfaceKind::JunctionPad
                    } else {
                        SurfaceKind::Asphalt
                    }
                }
                Layer::CurbFace => SurfaceKind::CurbFace,
                Layer::CurbTop => SurfaceKind::CurbTop,
                Layer::Sidewalk => SurfaceKind::Sidewalk,
                Layer::Ramp => SurfaceKind::CurbRamp,
                Layer::Verge => SurfaceKind::Verge,
                Layer::Marking => SurfaceKind::Marking,
                Layer::Ground => SurfaceKind::Grass,
            };

            let mut lane_id: u16 = 0;
            let mut uv = [p[0], p[2]];
            let mut wheel_path_coord: f32 = -2.0;
            let mut stop_line_dist_m: f32 = -1.0;
            let kerb_val = mesh.kerb.get(vi).copied().unwrap_or(-1.0);
            let gutter_dist_m = if kerb_val >= 0.0 { kerb_val } else { -1.0 };
            let mut flags: u32 = 0;

            if skind == SurfaceKind::JunctionPad {
                flags |= sem_flags::JUNCTION | sem_flags::NO_PARK_ZONE;
            } else if skind == SurfaceKind::CurbRamp {
                flags |= sem_flags::TACTILE_DOME | sem_flags::NO_PARK_ZONE;
            } else if skind == SurfaceKind::Gutter {
                flags |= sem_flags::LOW_SPOT;
            }

            let p2: P2 = [p[0] as f64, p[2] as f64];
            if matches!(skind, SurfaceKind::Asphalt | SurfaceKind::BikeLane) && !pre_lanes.is_empty() {
                // Project onto nearest `eo-streetscape` drivable lane for true lane_id,
                // longitudinal/lateral UV, wheel_path_coord, and stop_line_dist_m!
                let mut best_lane: Option<(u16, f64, f64, f64, f64, f64)> = None;
                for lane in &pre_lanes {
                    if p2[0] < lane.bb[0] || p2[0] > lane.bb[1] || p2[1] < lane.bb[2] || p2[1] > lane.bb[3] {
                        continue;
                    }
                    if let Some((s, signed_off, d, _)) = project_point_to_polyline(p2, &lane.pts) {
                        if d <= lane.width_m * 0.55 && best_lane.is_none_or(|b| d < b.5) {
                            best_lane = Some((lane.id, s, signed_off, lane.width_m, (lane.len - s).max(0.0), d));
                        }
                    }
                }
                if let Some((lid, s, signed_off, lw, d_stop, _)) = best_lane {
                    lane_id = lid;
                    uv = [s as f32, signed_off as f32];
                    wheel_path_coord = (signed_off / (lw * 0.5).max(0.5)).clamp(-1.0, 1.0) as f32;
                    stop_line_dist_m = d_stop as f32;
                }
            }
            // Tag red-curb daylighting and crosswalk flags from `eo-streetscape` masks.
            if matches!(skind, SurfaceKind::CurbFace | SurfaceKind::CurbTop | SurfaceKind::Gutter)
                && pre_red_curbs.iter().any(|(poly, bb)| {
                    p2[0] >= bb[0] && p2[0] <= bb[1] && p2[1] >= bb[2] && p2[1] <= bb[3] && point_in_polygon(p2, poly)
                })
            {
                flags |= sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE;
            }
            if skind == SurfaceKind::Marking
                && pre_crosswalks.iter().any(|(poly, bb)| {
                    p2[0] >= bb[0] && p2[0] <= bb[1] && p2[1] >= bb[2] && p2[1] <= bb[3] && point_in_polygon(p2, poly)
                })
            {
                flags |= sem_flags::CROSSWALK;
            }

            semantics.push(VertexSemantics {
                surface_kind: skind as u8,
                material_id: skind as u8,
                lane_id,
                uv,
                wheel_path_coord,
                stop_line_dist_m,
                gutter_dist_m,
                wear_seed: tile_seed ^ ((skind as u32) << 16),
                flags,
            });
        }
        mesh.semantics = semantics;
    }
}

fn surface_kind_from_u8(v: u8) -> SurfaceKind {
    match v {
        0 => SurfaceKind::Asphalt,
        1 => SurfaceKind::Gutter,
        2 => SurfaceKind::JunctionPad,
        3 => SurfaceKind::CurbFace,
        4 => SurfaceKind::CurbTop,
        5 => SurfaceKind::Sidewalk,
        6 => SurfaceKind::CurbRamp,
        7 => SurfaceKind::Marking,
        8 => SurfaceKind::Verge,
        9 => SurfaceKind::Grass,
        10 => SurfaceKind::DrivewayApron,
        11 => SurfaceKind::ParkingLot,
        12 => SurfaceKind::RetainingWall,
        13 => SurfaceKind::Plaza,
        14 => SurfaceKind::BikeLane,
        15 => SurfaceKind::Median,
        _ => SurfaceKind::Asphalt,
    }
}

fn drop_tri_isolated(mesh: &mut TileMesh, isolated: &mut HashSet<usize>, t: usize, drop_m: f64) {
    let ids = [
        mesh.indices[3 * t] as usize,
        mesh.indices[3 * t + 1] as usize,
        mesh.indices[3 * t + 2] as usize,
    ];
    if isolated.insert(t) {
        let base = mesh.positions.len() as u32;
        for (k, &vi) in ids.iter().enumerate() {
            let mut pos = mesh.positions[vi];
            pos[1] -= drop_m as f32;
            mesh.positions.push(pos);
            mesh.normals.push(mesh.normals[vi]);
            mesh.colors.push(mesh.colors[vi]);
            mesh.kerb.push(mesh.kerb[vi]);
            mesh.indices[3 * t + k] = base + k as u32;
        }
    } else {
        for &vi in &ids {
            mesh.positions[vi][1] -= drop_m as f32;
        }
    }
}

/// Pure same-tile convergent paved anti-fight using exact 2D triangle-triangle clipping.
/// When `roi` (`[min_x, max_x, min_z, max_z]`) is `Some`, only processes triangles intersecting
/// `roi` (fast border-band pass for neighbor tiles).
fn run_local_paved_antifight(
    key: (i32, i32),
    mesh: &mut TileMesh,
    isolated: &mut HashSet<usize>,
    cum_drop: &mut HashMap<usize, f64>,
    roi: Option<[f64; 4]>,
) {
    let mut walk_tris: Vec<(usize, [[f64; 3]; 3], [f64; 4])> = Vec::new();
    let mut wgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (t, layer) in mesh.layers.iter().enumerate() {
        if !layer.walkable() || *layer == Layer::Verge {
            continue;
        }
        let pts = tri_pts(mesh, t);
        let bb = tri_bbox(&pts);
        if let Some(r) = roi {
            if bb[1] < r[0] || bb[0] > r[1] || bb[3] < r[2] || bb[2] > r[3] {
                continue;
            }
        }
        let wi = walk_tris.len();
        insert_grid(&mut wgrid, wi, &bb, 8.0);
        walk_tris.push((t, pts, bb));
    }
    let n = walk_tris.len();
    if n < 2 {
        return;
    }

    let mut cand_pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen_j: Vec<usize> = Vec::new();
    for wi in 0..n {
        seen_j.clear();
        let bb = walk_tris[wi].2;
        let gx0 = (bb[0] / 8.0).floor() as i32;
        let gx1 = (bb[1] / 8.0).floor() as i32;
        let gz0 = (bb[2] / 8.0).floor() as i32;
        let gz1 = (bb[3] / 8.0).floor() as i32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                let Some(bucket) = wgrid.get(&(gx, gz)) else { continue };
                for &wj in bucket {
                    if wj <= wi {
                        continue;
                    }
                    let qbb = walk_tris[wj].2;
                    if bb[1] < qbb[0] - 1e-4
                        || bb[0] > qbb[1] + 1e-4
                        || bb[3] < qbb[2] - 1e-4
                        || bb[2] > qbb[3] + 1e-4
                    {
                        continue;
                    }
                    seen_j.push(wj);
                }
            }
        }
        seen_j.sort_unstable();
        seen_j.dedup();
        for &wj in &seen_j {
            cand_pairs.push((wi, wj));
        }
    }

    for _iter in 0..10 {
        let mut drops: HashMap<usize, f64> = HashMap::new();
        for &(wi, wj) in &cand_pairs {
            let ti = walk_tris[wi].0;
            let tj = walk_tris[wj].0;
            if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                &walk_tris[wi].1,
                (key, ti),
                false,
                &walk_tris[wj].1,
                (key, tj),
                false,
            ) {
                let loser = if i_wins { wj } else { wi };
                let t_loser = walk_tris[loser].0;
                let used = cum_drop.get(&t_loser).copied().unwrap_or(0.0);
                let avail = (0.150 - used).max(0.0);
                if avail >= 0.015 {
                    let actual = drop_m.min(avail);
                    drops.entry(loser).and_modify(|v| *v = v.max(actual)).or_insert(actual);
                }
            }
        }
        if drops.is_empty() {
            break;
        }
        for (wi, drop_m) in drops {
            let t = walk_tris[wi].0;
            drop_tri_isolated(mesh, isolated, t, drop_m);
            *cum_drop.entry(t).or_insert(0.0) += drop_m;
            walk_tris[wi].1 = tri_pts(mesh, t);
        }
    }
}

/// Exact 2D convex triangle-triangle overlap + affine vertical-difference evaluation.
/// Uses stack-allocated Sutherland-Hodgman clipping so thin overlap slivers and folded quads
/// are always caught while edge/vertex-sharing non-overlapping neighbors (`area == 0`) never
/// false-trigger. Returns `Some((p_wins, loser_drop_m))` iff the 2D overlap has any point with
/// `0.5 mm < |y_p - y_q| < 8 mm`.
fn eval_tri_pair_exact(
    p: &[[f64; 3]; 3],
    p_key: ((i32, i32), usize),
    p_is_verge: bool,
    q: &[[f64; 3]; 3],
    q_key: ((i32, i32), usize),
    q_is_verge: bool,
) -> Option<(bool, f64)> {
    // Orient `p` and `q` CCW in 2D (x, z).
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let mut poly = [[p[0][0], p[0][2]], [p[1][0], p[1][2]], [p[2][0], p[2][2]], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]];
    let mut n = 3usize;
    let p_area = cross2(poly[0], poly[1], poly[2]);
    if p_area.abs() < 1e-9 {
        return None;
    }
    if p_area < 0.0 {
        poly.swap(1, 2);
    }

    let mut q2 = [[q[0][0], q[0][2]], [q[1][0], q[1][2]], [q[2][0], q[2][2]]];
    let q_area = cross2(q2[0], q2[1], q2[2]);
    if q_area.abs() < 1e-9 {
        return None;
    }
    if q_area < 0.0 {
        q2.swap(1, 2);
    }

    // Sutherland-Hodgman clip `poly` against the 3 CCW half-planes of `q2`.
    let mut tmp = [[0.0f64; 2]; 8];
    for e in 0..3 {
        let a = q2[e];
        let b = q2[(e + 1) % 3];
        let mut out_n = 0usize;
        if n == 0 {
            return None;
        }
        let mut prev = poly[n - 1];
        let mut prev_in = cross2(a, b, prev) >= -1e-10;
        for i in 0..n {
            let cur = poly[i];
            let cur_in = cross2(a, b, cur) >= -1e-10;
            if cur_in != prev_in {
                let d_prev = cross2(a, b, prev);
                let d_cur = cross2(a, b, cur);
                let denom = d_prev - d_cur;
                if denom.abs() > 1e-14 && out_n < 8 {
                    let t = (d_prev / denom).clamp(0.0, 1.0);
                    tmp[out_n] = [prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t];
                    out_n += 1;
                }
            }
            if cur_in && out_n < 8 {
                tmp[out_n] = cur;
                out_n += 1;
            }
            prev = cur;
            prev_in = cur_in;
        }
        n = out_n;
        poly[..n].copy_from_slice(&tmp[..n]);
    }

    if n < 3 {
        return None;
    }
    let mut area2 = 0.0f64;
    let (mut cx, mut cz) = (0.0f64, 0.0f64);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
        cx += a[0];
        cz += a[1];
    }
    if area2.abs() * 0.5 < 1e-6 {
        return None;
    }
    cx /= n as f64;
    cz /= n as f64;

    // Evaluate affine plane heights `y_p(x, z)` and `y_q(x, z)` at all clip vertices + centroid.
    let plane_y = |tri: &[[f64; 3]; 3], x: f64, z: f64| -> f64 {
        let (ax, az, bx, bz, cx0, cz0) = (tri[0][0], tri[0][2], tri[1][0], tri[1][2], tri[2][0], tri[2][2]);
        let det = (bz - cz0) * (ax - cx0) + (cx0 - bx) * (az - cz0);
        let wa = ((bz - cz0) * (x - cx0) + (cx0 - bx) * (z - cz0)) / det;
        let wb = ((cz0 - az) * (x - cx0) + (ax - cx0) * (z - cz0)) / det;
        let wc = 1.0 - wa - wb;
        wa * tri[0][1] + wb * tri[1][1] + wc * tri[2][1]
    };

    let mut min_d = f64::INFINITY; // min(y_p - y_q)
    let mut max_d = f64::NEG_INFINITY; // max(y_p - y_q)
    for pt in &poly[..n] {
        let d = plane_y(p, pt[0], pt[1]) - plane_y(q, pt[0], pt[1]);
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    let d_cent = plane_y(p, cx, cz) - plane_y(q, cx, cz);
    min_d = min_d.min(d_cent);
    max_d = max_d.max(d_cent);

    // Since `y_p - y_q` is affine over convex `poly`, `[min_d, max_d]` is its exact range.
    // A fighting point (`0.5 mm < |y_p - y_q| < 8 mm`) exists iff `[min_d, max_d]` overlaps
    // `(0.0005, 0.008)` or `(-0.008, -0.0005)`.
    let fights_pos = max_d > 0.0005 && min_d < 0.008;
    let fights_neg = min_d < -0.0005 && max_d > -0.008;
    if !(fights_pos || fights_neg) {
        return None;
    }

    let p_wins = if p_is_verge != q_is_verge {
        !p_is_verge
    } else if d_cent.abs() > 1e-5 {
        d_cent > 0.0
    } else {
        p_key > q_key
    };
    // Only separate genuinely parallel/co-planar fighting sheets (never domino-drop steeply
    // crossing hill sheets whose endpoints diverge by > 50 mm over the overlap).
    let loser_excess = if p_wins { -min_d } else { max_d };
    if !(p_is_verge || q_is_verge) && loser_excess > 0.050 {
        return None;
    }
    let drop_m = (loser_excess.max(0.0) + 0.020).clamp(0.020, 0.060);
    Some((p_wins, drop_m))
}

fn polyline_intersects_aabb(pts: &[[f64; 2]], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    for p in pts {
        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
            return true;
        }
    }
    for w in pts.windows(2) {
        if segment_intersects_aabb(w[0], w[1], min_x, max_x, min_z, max_z) {
            return true;
        }
    }
    false
}

/// Exact Liang-Barsky 2D segment-vs-AABB intersection.
fn segment_intersects_aabb(a: [f64; 2], b: [f64; 2], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    for (p, q) in [
        (-dx, a[0] - min_x),
        (dx, max_x - a[0]),
        (-dz, a[1] - min_z),
        (dz, max_z - a[1]),
    ] {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return false;
                }
                t1 = t1.min(r);
            }
        }
    }
    t0 <= t1
}

#[inline]
fn tri_pts(m: &TileMesh, t: usize) -> [[f64; 3]; 3] {
    [
        m.positions[m.indices[3 * t] as usize].map(f64::from),
        m.positions[m.indices[3 * t + 1] as usize].map(f64::from),
        m.positions[m.indices[3 * t + 2] as usize].map(f64::from),
    ]
}

#[inline]
fn tri_bbox(p: &[[f64; 3]; 3]) -> [f64; 4] {
    [
        p[0][0].min(p[1][0]).min(p[2][0]),
        p[0][0].max(p[1][0]).max(p[2][0]),
        p[0][2].min(p[1][2]).min(p[2][2]),
        p[0][2].max(p[1][2]).max(p[2][2]),
    ]
}

#[inline]
fn insert_grid(grid: &mut HashMap<(i32, i32), Vec<usize>>, idx: usize, bb: &[f64; 4], cell_m: f64) {
    let gx0 = (bb[0] / cell_m).floor() as i32;
    let gx1 = (bb[1] / cell_m).floor() as i32;
    let gz0 = (bb[2] / cell_m).floor() as i32;
    let gz1 = (bb[3] / cell_m).floor() as i32;
    for gz in gz0..=gz1 {
        for gx in gx0..=gx1 {
            grid.entry((gx, gz)).or_default().push(idx);
        }
    }
}

fn tri_height_at(p: &[[f64; 3]; 3], x: f64, z: f64) -> Option<f64> {
    let (ax, az, bx, bz, cx, cz) = (p[0][0], p[0][2], p[1][0], p[1][2], p[2][0], p[2][2]);
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-12 {
        return None;
    }
    let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let wc = 1.0 - wa - wb;
    if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
        return None;
    }
    Some(wa * p[0][1] + wb * p[1][1] + wc * p[2][1])
}
