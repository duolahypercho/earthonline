//! Planet-scale deterministic super-tile solver (`1024 m` core + `384 m` halo).
//!
//! Solves `eo-streetscape` S0–S9 across a `1024 m × 1024 m` super-tile (an `8 × 8`
//! block of `128 m` streaming tiles) padded with a `384 m` context halo so full
//! city blocks, dead-end alleys, multi-leg junctions, and interchanges close cleanly
//! before clipping emitted meshes strictly to the owned `8 × 8` streaming tiles.

use crate::geom2d::{P2, bbox};
use crate::heights::ElevationSampler;
use crate::ingest::SourceNetwork;
use crate::mesh::{StreetscapeTileMesh, TILE_M};
use crate::validate::{ValidationReport, validate_world};
use crate::StreetscapeWorld;
use anyhow::Result;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Number of `128 m` streaming tiles per super-tile edge (`8 * 128 m = 1024 m`).
pub const SUPERTILE_TILES: i32 = 8;
/// Core side length of one super-tile in world metres (`1024.0 m`).
pub const SUPERTILE_CORE_M: f64 = SUPERTILE_TILES as f64 * TILE_M;
/// Default halo margin around each super-tile core (`384.0 m`, covering full SF blocks).
pub const SUPERTILE_HALO_M: f64 = 384.0;

/// Map any `128 m` streaming tile key `(tx, tz)` to its owning super-tile key `(sx, sz)`.
#[inline]
pub fn supertile_key_for_tile(tile_key: (i32, i32)) -> (i32, i32) {
    (
        tile_key.0.div_euclid(SUPERTILE_TILES),
        tile_key.1.div_euclid(SUPERTILE_TILES),
    )
}

/// Specification of one deterministic super-tile solve domain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperTileSpec {
    pub key: (i32, i32),
    pub core_tiles: i32,
    pub halo_m: f64,
}

impl SuperTileSpec {
    pub fn standard(key: (i32, i32)) -> Self {
        Self {
            key,
            core_tiles: SUPERTILE_TILES,
            halo_m: SUPERTILE_HALO_M,
        }
    }

    /// Inclusive-exclusive `128 m` streaming tile index bounds `[tx0..tx1) x [tz0..tz1)`.
    pub fn tile_bounds(&self) -> ((i32, i32), (i32, i32)) {
        let tx0 = self.key.0 * self.core_tiles;
        let tz0 = self.key.1 * self.core_tiles;
        ((tx0, tx0 + self.core_tiles), (tz0, tz0 + self.core_tiles))
    }

    /// Core world AABB `(min_xz, max_xz)` owned by this super-tile.
    pub fn core_aabb(&self) -> (P2, P2) {
        let ((tx0, tx1), (tz0, tz1)) = self.tile_bounds();
        (
            [tx0 as f64 * TILE_M, tz0 as f64 * TILE_M],
            [tx1 as f64 * TILE_M, tz1 as f64 * TILE_M],
        )
    }

    /// Full solve AABB `(min_xz, max_xz)` including the context halo.
    pub fn solve_aabb(&self) -> (P2, P2) {
        let (mn, mx) = self.core_aabb();
        (
            [mn[0] - self.halo_m, mn[1] - self.halo_m],
            [mx[0] + self.halo_m, mx[1] + self.halo_m],
        )
    }

    pub fn owns_tile(&self, tile_key: (i32, i32)) -> bool {
        let ((tx0, tx1), (tz0, tz1)) = self.tile_bounds();
        tile_key.0 >= tx0 && tile_key.0 < tx1 && tile_key.1 >= tz0 && tile_key.1 < tz1
    }
}

/// Solved super-tile output: full halo-solved `StreetscapeWorld` plus the strictly
/// owned `128 m` streaming tile meshes (halo tiles stripped for zero seam duplication).
#[derive(Clone, Debug)]
pub struct SuperTileOutput {
    pub spec: SuperTileSpec,
    pub world: StreetscapeWorld,
    pub owned_tiles: BTreeMap<(i32, i32), StreetscapeTileMesh>,
    pub validation: ValidationReport,
}

fn intersects_aabb(pts: &[P2], mn: P2, mx: P2) -> bool {
    if pts.is_empty() {
        return false;
    }
    let (pmn, pmx) = bbox(pts);
    pmx[0] >= mn[0] && pmn[0] <= mx[0] && pmx[1] >= mn[1] && pmn[1] <= mx[1]
}

/// Filter a larger `SourceNetwork` to the exact bounded solve domain (`core + halo`)
/// of `spec` so solving depends ONLY on local features inside `spec.solve_aabb()`.
pub fn slice_source_for_supertile(source: &SourceNetwork, spec: SuperTileSpec) -> SourceNetwork {
    let (mn, mx) = spec.solve_aabb();
    let bldg_pad = 32.0;
    let bmn = [mn[0] - bldg_pad, mn[1] - bldg_pad];
    let bmx = [mx[0] + bldg_pad, mx[1] + bldg_pad];

    let mut out = SourceNetwork::empty(
        &format!("{}-st-{}_{}", source.name, spec.key.0, spec.key.1),
        &source.rulebook_id,
        source.frame,
    );
    for w in &source.ways {
        if intersects_aabb(&w.points, mn, mx) {
            out.ways.push(w.clone());
        }
    }
    for &p in &source.signals {
        if p[0] >= mn[0] && p[0] <= mx[0] && p[1] >= mn[1] && p[1] <= mx[1] {
            out.signals.push(p);
        }
    }
    for &p in &source.crossings {
        if p[0] >= mn[0] && p[0] <= mx[0] && p[1] >= mn[1] && p[1] <= mx[1] {
            out.crossings.push(p);
        }
    }
    for &p in &source.hydrants {
        if p[0] >= mn[0] && p[0] <= mx[0] && p[1] >= mn[1] && p[1] <= mx[1] {
            out.hydrants.push(p);
        }
    }
    for d in &source.driveways {
        if intersects_aabb(&[d.curb_point, d.inner_point], mn, mx) {
            out.driveways.push(d.clone());
        }
    }
    for lot in &source.lots {
        if intersects_aabb(&lot.polygon, mn, mx) {
            out.lots.push(lot.clone());
        }
    }
    for t in &source.trees {
        if t.pos[0] >= mn[0] && t.pos[0] <= mx[0] && t.pos[1] >= mn[1] && t.pos[1] <= mx[1] {
            out.trees.push(t.clone());
        }
    }
    for b in &source.buildings {
        if intersects_aabb(b, bmn, bmx) {
            out.buildings.push(b.clone());
        }
    }
    out
}

/// Solve one deterministic super-tile (`S0–S9`) and clip emitted `128 m` meshes strictly
/// to `spec.tile_bounds()`.
pub fn build_supertile(
    spec: SuperTileSpec,
    source: &SourceNetwork,
    rb: &Rulebook,
    terrain: &dyn ElevationSampler,
) -> Result<SuperTileOutput> {
    let world = StreetscapeWorld::build_with_rulebook(source, rb, terrain)?;
    let validation = validate_world(&world);
    let owned_tiles = world
        .meshes
        .tiles
        .iter()
        .filter(|&(&k, _)| spec.owns_tile(k))
        .map(|(&k, m)| (k, m.clone()))
        .collect();
    Ok(SuperTileOutput {
        spec,
        world,
        owned_tiles,
        validation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heights::{FlatElevation, GridElevationSampler};
    use crate::ingest::{GlobalFrame, ParkingSideHint, SourceWay};
    use crate::SurfaceKind;
    use std::collections::HashMap;

    #[test]
    fn worldwide_three_city_blocks_with_buildings_and_alleys_zero_errors() {
        // Identical Rust code, zero region-specific branches, tested across:
        // - us-ca-sf (RHT, CA MUTCD, 1.0x and 1.25x scale)
        // - jp-tokyo (LHT, Japan Road Structure Ordinance, kerb-free alley)
        // - nl-amsterdam (RHT, CROW separated cycletracks)
        for (rb_id, lat, lon, scale, kerb_free_alley, bike_sep) in [
            ("us-ca-sf", 37.7780, -122.4194, 1.0, false, false),
            ("us-ca-sf", 37.7780, -122.4194, 1.25, false, false),
            ("jp-tokyo", 35.6895, 139.6917, 1.0, true, false),
            ("nl-amsterdam", 52.3676, 4.9041, 1.0, false, true),
        ] {
            let rb = Rulebook::bundled(rb_id).unwrap();
            let mut src = SourceNetwork::empty(
                &format!("city-{rb_id}-{scale}"),
                rb_id,
                GlobalFrame::at_lat_lon(lat, lon, scale),
            );
            // 2x1 urban blocks [0..240] x [0..120] with a dead-end alley and recessed + tight buildings.
            let mut south = SourceWay::simple("s", "Main Ave", "secondary", vec![[0.0, 0.0], [240.0, 0.0]]);
            south.lanes = Some(4);
            south.bike_left = bike_sep;
            south.bike_right = bike_sep;
            south.bike_separated = bike_sep;
            south.parking_left = ParkingSideHint::Parallel;
            south.parking_right = ParkingSideHint::Parallel;

            let mut north = SourceWay::simple("n", "North St", "residential", vec![[0.0, 120.0], [240.0, 120.0]]);
            north.lanes = Some(2);
            north.parking_left = ParkingSideHint::Parallel;
            north.parking_right = ParkingSideHint::Parallel;

            let w0 = SourceWay::simple("w0", "1st St", "residential", vec![[0.0, 0.0], [0.0, 120.0]]);
            let w1 = SourceWay::simple("w1", "2nd St", "tertiary", vec![[120.0, 0.0], [120.0, 120.0]]);
            let w2 = SourceWay::simple("w2", "3rd St", "residential", vec![[240.0, 0.0], [240.0, 120.0]]);

            let mut alley = SourceWay::simple("al", "Midblock Alley", "service", vec![[60.0, 0.0], [60.0, 52.0]]);
            alley.kerb_free = kerb_free_alley;

            src.ways.extend([south, north, w0, w1, w2, alley]);
            src.signals.push([120.0, 0.0]);

            // Buildings in both blocks (some tight, some recessed 12 m behind sidewalk).
            src.buildings.push(vec![[14.0, 62.0], [50.0, 62.0], [50.0, 102.0], [14.0, 102.0]]);
            src.buildings.push(vec![[72.0, 62.0], [105.0, 62.0], [105.0, 102.0], [72.0, 102.0]]);
            src.buildings.push(vec![[136.0, 26.0], [224.0, 26.0], [224.0, 102.0], [136.0, 102.0]]);

            let spec = SuperTileSpec::standard((0, 0));
            let out = build_supertile(spec, &src, &rb, &FlatElevation(0.0)).unwrap();
            assert!(
                out.validation.is_zero_error(),
                "{rb_id} (scale {scale}) failed core validation: {:?}",
                out.validation
            );
            assert_eq!(out.world.blocks.blocks.len(), 2, "{rb_id}: both blocks (including alley-indented block) must survive");
            assert_eq!(out.validation.building_in_carriageway, 0, "{rb_id}: building_in_carriageway");
            assert_eq!(out.validation.building_in_sidewalk, 0, "{rb_id}: building_in_sidewalk");
            assert_eq!(out.validation.unpaved_urban_frontage_gaps, 0, "{rb_id}: unpaved_urban_frontage_gaps");
            assert_eq!(out.validation.traffic_lane_out_of_asphalt, 0, "{rb_id}: traffic_lane_out_of_asphalt");
            assert!(!out.owned_tiles.is_empty(), "{rb_id}: must emit owned 128 m tiles");
        }
    }

    #[test]
    fn adjacent_sf_supertiles_agree_across_shared_boundary_seam() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = GridElevationSampler(&elev);
        let rb = Rulebook::bundled("us-ca-sf").unwrap();

        // Two adjacent 512 m (4x4 tiles) super-tiles meeting on x = 0 in downtown SF (with 256 m halo).
        let spec_l = SuperTileSpec { key: (-1, -1), core_tiles: 4, halo_m: 256.0 };
        let spec_r = SuperTileSpec { key: (0, -1), core_tiles: 4, halo_m: 256.0 };

        let src_l = SourceNetwork::from_sf_sim_source(
            "sf-st-l",
            &sim,
            Some(&city),
            Some(([-256.0, -256.0], 640.0)),
        );
        let src_r = SourceNetwork::from_sf_sim_source(
            "sf-st-r",
            &sim,
            Some(&city),
            Some(([256.0, -256.0], 640.0)),
        );
        let slice_l = slice_source_for_supertile(&src_l, spec_l);
        let slice_r = slice_source_for_supertile(&src_r, spec_r);

        let out_l = build_supertile(spec_l, &slice_l, &rb, &sampler).unwrap();
        let out_r = build_supertile(spec_r, &slice_r, &rb, &sampler).unwrap();

        assert!(out_l.validation.is_zero_error(), "left SF super-tile failed: {:?}", out_l.validation);
        assert!(out_r.validation.is_zero_error(), "right SF super-tile failed: {:?}", out_r.validation);
        assert_eq!(out_l.validation.building_in_sidewalk, 0);
        assert_eq!(out_r.validation.building_in_sidewalk, 0);
        assert!(
            out_l.world.blocks.blocks.len() + out_r.world.blocks.blocks.len() >= 10,
            "expected >= 10 enclosed downtown SF blocks across 2 super-tiles, got {} + {}",
            out_l.world.blocks.blocks.len(),
            out_r.world.blocks.blocks.len()
        );

        // Verify shared seam zone (`|x| <= 16 m`) between tile column -1 (out_l) and column 0 (out_r):
        // matching (x, z, surface_kind) vertices from corridors/blocks straddling the seam must agree within 2 cm!
        let mut seam_l: HashMap<(i64, i64, u8), f32> = HashMap::new();
        for (&(tx, _), tile) in &out_l.owned_tiles {
            if tx != -1 {
                continue;
            }
            for (vi, p) in tile.positions.iter().enumerate() {
                let sk = tile.semantics[vi].surface_kind;
                if matches!(sk, x if x == SurfaceKind::CurbFace as u8 || x == SurfaceKind::RetainingWall as u8) {
                    continue;
                }
                if p[0].abs() <= 16.0 {
                    let k = ((p[0] as f64 * 100.0).round() as i64, (p[2] as f64 * 100.0).round() as i64, sk);
                    seam_l.insert(k, p[1]);
                }
            }
        }
        let mut matched = 0usize;
        let mut max_step = 0.0f32;
        for (&(tx, _), tile) in &out_r.owned_tiles {
            if tx != 0 {
                continue;
            }
            for (vi, p) in tile.positions.iter().enumerate() {
                let sk = tile.semantics[vi].surface_kind;
                if matches!(sk, x if x == SurfaceKind::CurbFace as u8 || x == SurfaceKind::RetainingWall as u8) {
                    continue;
                }
                if p[0].abs() <= 16.0 {
                    let k = ((p[0] as f64 * 100.0).round() as i64, (p[2] as f64 * 100.0).round() as i64, sk);
                    if let Some(&yl) = seam_l.get(&k) {
                        matched += 1;
                        max_step = max_step.max((yl - p[1]).abs());
                    }
                }
            }
        }
        eprintln!(
            "SF adjacent super-tiles seam check: blocks={} + {}, owned_tiles={} + {}, seam_matched_verts={matched}, max_step={max_step:.4}m",
            out_l.world.blocks.blocks.len(),
            out_r.world.blocks.blocks.len(),
            out_l.owned_tiles.len(),
            out_r.owned_tiles.len()
        );
        assert!(matched >= 10, "expected >= 10 shared seam vertices across adjacent SF super-tiles, got {matched}");
        assert!(max_step <= 0.02, "cross-super-tile seam vertical step {max_step:.4}m exceeded 2 cm");
    }
}
