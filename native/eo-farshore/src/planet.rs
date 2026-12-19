//! Regional inputs shared by the planetary client and server.
use crate::{EDGE_BLEND_M, FarTerrain, OUTER_TAPER_M};
use eo_data::{DataPaths, Frame, SEA_LEVEL_Y, planet::*};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub fn terrain(paths: &DataPaths, bay: Option<Arc<FarTerrain>>) -> anyhow::Result<Terrain> {
    let mut terrain = Terrain::new(Relief::load(paths)?, 0.)?.with_sea_surface();
    if let Some(raster) = bay {
        // Use the public decimetre precision on a fresh cook as on a cache hit.
        let raster = if raster.from == "baked" {
            Arc::new(crate::decode(&crate::encode(&raster)?)?)
        } else {
            raster
        };
        terrain.mount(Bay::new(raster))?;
    }
    terrain.mount(SfSurvey::load(paths, EDGE_BLEND_M)?)?;
    Ok(terrain)
}

// Reuse the regional cooker and its own cache unchanged. Its interior
// already incorporates the SF survey. Mount the original survey last so
// the 8 m samples override the 32 m regional raster inside the grid.
pub struct Bay {
    raster: Arc<FarTerrain>,
    version: [u8; 32],
    radius: f64,
}

impl Bay {
    pub fn new(raster: Arc<FarTerrain>) -> Self {
        let h = &raster.header;
        let x = h
            .origin_x
            .abs()
            .max((h.origin_x + h.width as f64 * h.texel_m).abs());
        let z = h
            .origin_z
            .abs()
            .max((h.origin_z + h.height as f64 * h.texel_m).abs());
        let mut hash = Sha256::new();
        hash.update(include_str!("planet.rs"));
        hash.update(serde_json::to_vec(h).unwrap());
        for v in &raster.heights {
            hash.update(v.to_le_bytes());
        }
        Self {
            raster,
            version: hash.finalize().into(),
            radius: 1.1 * x.hypot(z),
        }
    }
}

impl Region for Bay {
    fn name(&self) -> &str {
        "us-ca-bay"
    }
    fn revision(&self, id: CellId) -> Option<[u8; 32]> {
        let f = Frame::sf();
        let center = GeoPos::new(f.center_lat, f.center_lon, 0.).unwrap();
        may_overlap(id, center, self.radius).then_some(self.version)
    }
    fn sample(&self, p: GeoPos) -> Option<Overlay> {
        let (x, z) = Frame::sf().to_plan(p.lon(), p.lat());
        let h = &self.raster.header;
        let dx = x - h.origin_x;
        let dz = z - h.origin_z;
        let inside = dx
            .min(dz)
            .min(h.texel_m * h.width as f64 - dx)
            .min(h.texel_m * h.height as f64 - dz);
        if inside <= 0. {
            return None;
        }
        let t = (inside / OUTER_TAPER_M).min(1.);
        Some(Overlay {
            height_msl: self.raster.sample_surveyed(x, z) - SEA_LEVEL_Y,
            weight: t * t * (3. - 2. * t),
        })
    }
}
