//! Coarse relief plus independently revisioned local surveys. All sources
//! sample in MSL metres. The pilot approximates the geoid by a constant
//! separation, explicitly supplied by the caller, including for the sea.

use super::{CellId, GeoPos, Relief};
use crate::{DataPaths, ElevationGrid, Frame, SEA_LEVEL_Y, geo::WGS84_A};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};

/// Region boundaries need not follow the global tree. Return None beyond
/// the outer fade. A zero-weight edge must agree with the underlying layer.
pub trait Region: Send + Sync {
    fn name(&self) -> &str;
    /// Content, projection and sampler revision. None only if no point of
    /// this cell can touch the layer, including the blend band.
    fn revision(&self, cell: CellId) -> Option<[u8; 32]>;
    fn sample(&self, point: GeoPos) -> Option<Overlay>;
}

pub struct Overlay {
    pub height_msl: f64,
    pub weight: f64,
}

/// Conservative test for a region enclosed by a sphere in ECEF. The
/// quadratic face mapping has derivative <= 4/3. Normalizing a cube face
/// cannot stretch it. Allow for both axes and the ellipsoid's curvature.
pub fn may_overlap(cell: CellId, center: GeoPos, radius_m: f64) -> bool {
    let cell_radius = 2.0 * WGS84_A / (1u32 << cell.level()) as f64;
    center.ecef().distance(cell.point([0.5; 2]).ecef()) <= radius_m + cell_radius
}

pub struct Terrain {
    global: Relief,
    pub(super) sea_surface: bool,
    geoid_m: f64,
    regions: Vec<Box<dyn Region>>,
}

impl Terrain {
    pub fn new(global: Relief, geoid_m: f64) -> Result<Self> {
        ensure!(geoid_m.is_finite(), "invalid geoid separation");
        Ok(Self {
            global,
            sea_surface: false,
            geoid_m,
            regions: Vec::new(),
        })
    }

    /// Surface navigation uses a still sea over negative relief. Preserve
    /// signed soundings for identification and the default seafloor cook.
    /// This approximation also floods inland depressions below sea level.
    pub fn with_sea_surface(mut self) -> Self {
        self.sea_surface = true;
        self
    }

    /// Mount from coarse to detailed, before opening a stream.
    pub fn mount(&mut self, region: impl Region + 'static) -> Result<()> {
        ensure!(
            !region.name().is_empty() && !self.regions.iter().any(|r| r.name() == region.name()),
            "duplicate or empty region"
        );
        self.regions.push(Box::new(region));
        Ok(())
    }

    pub fn sample_msl(&self, p: GeoPos) -> f64 {
        let mut height = self.global.height_msl(p);
        for region in &self.regions {
            if let Some(Overlay { height_msl, weight }) = region.sample(p) {
                height += (height_msl - height) * weight;
            }
        }
        height
    }

    pub(crate) fn revision(&self, cell: CellId) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(self.global.digest);
        if self.sea_surface {
            hash.update(b"sea-v1");
        }
        hash.update(self.geoid_m.to_le_bytes());
        for r in &self.regions {
            if let Some(digest) = r.revision(cell) {
                hash.update((r.name().len() as u64).to_le_bytes());
                hash.update(r.name().as_bytes());
                hash.update(digest);
            }
        }
        hash.finalize().into()
    }

    pub fn geoid_m(&self) -> f64 {
        self.geoid_m
    }
}

/// Legacy survey extent, not an administrative boundary. The original
/// raster stays untouched all the way to the last sample. Outside, fade
/// the clamped edge into the next layer over the regional blend width.
pub struct SfSurvey {
    pub(crate) grid: ElevationGrid,
    digest: [u8; 32],
    fade: f64,
    radius: f64,
}

impl SfSurvey {
    pub fn load(paths: &DataPaths, fade: f64) -> Result<Self> {
        ensure!(fade.is_finite() && fade > 0., "invalid blend band");
        let bytes = crate::read_maybe_gzip(&paths.sf("sf-elevation.bin.gz"))?;
        let grid = ElevationGrid::decode(&bytes)?;
        let mut hash = Sha256::new();
        hash.update(&bytes);
        hash.update(fade.to_le_bytes());
        let x = grid.meta.origin_x.abs().max(grid.max_x().abs());
        let z = grid.meta.origin_z.abs().max(grid.max_z().abs());
        // Margin covers the legacy projection's local scale distortion.
        let radius = (x.hypot(z) + fade) * 1.1;
        Ok(Self {
            grid,
            digest: hash.finalize().into(),
            fade,
            radius,
        })
    }

    pub fn grid(&self) -> &ElevationGrid {
        &self.grid
    }
}

impl Region for SfSurvey {
    fn name(&self) -> &str {
        "us-ca-sf"
    }
    fn revision(&self, cell: CellId) -> Option<[u8; 32]> {
        let f = Frame::sf();
        let center = GeoPos::new(f.center_lat, f.center_lon, 0.).unwrap();
        may_overlap(cell, center, self.radius).then_some(self.digest)
    }
    fn sample(&self, p: GeoPos) -> Option<Overlay> {
        let (x, z) = Frame::sf().to_plan(p.lon(), p.lat());
        let ex = x.clamp(self.grid.meta.origin_x, self.grid.max_x());
        let ez = z.clamp(self.grid.meta.origin_z, self.grid.max_z());
        let t = (x - ex).hypot(z - ez) / self.fade;
        if t >= 1. {
            return None;
        }
        let height_msl = self.grid.sample_surveyed(ex, ez)? - SEA_LEVEL_Y;
        Some(Overlay {
            height_msl,
            weight: 1. - t * t * (3. - 2. * t),
        })
    }
}
