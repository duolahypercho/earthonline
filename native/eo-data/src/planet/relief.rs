use super::GeoPos;
use crate::DataPaths;
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};

/// Bounded global pilot level from scripts/world-data/build-planet-relief.py.
/// The heights are terrain or bathymetry relative to EGM2008, not ellipsoid
/// heights or a water mask. The survey remains a separate overlay.
pub struct Relief {
    west: f64,
    south: f64,
    step: f64,
    heights: Vec<i16>,
    poles: [f64; 2],
    pub digest: [u8; 32],
}

const W: usize = 720;
const H: usize = 360;

impl Relief {
    pub fn load(paths: &DataPaths) -> Result<Self> {
        let dir = paths.repo_root.join("public/data/planet");
        let b = std::fs::read(dir.join("relief.bin"))?;
        let notice = std::fs::read_to_string(dir.join("relief.NOTICE.txt"))?;
        let digest = Sha256::digest(&b);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        ensure!(
            notice
                .lines()
                .any(|l| l == format!("relief.bin SHA-256 {hex}")),
            "planet relief digest mismatch"
        );
        Self::decode(&b, digest.into())
    }

    fn decode(b: &[u8], digest: [u8; 32]) -> Result<Self> {
        ensure!(
            b.len() == 36 + 2 * W * H
                && &b[..4] == b"EOR1"
                && b[4..8] == (W as u32).to_le_bytes()
                && b[8..12] == (H as u32).to_le_bytes(),
            "invalid relief grid"
        );
        let west = f64::from_le_bytes(b[12..20].try_into()?);
        let south = f64::from_le_bytes(b[20..28].try_into()?);
        let step = f64::from_le_bytes(b[28..36].try_into()?);
        ensure!(
            step == 0.5 && (-180.0..-179.5).contains(&west) && south > -90.0 && south < -89.5,
            "invalid relief coordinates"
        );
        let heights: Vec<_> = b[36..]
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect();
        let poles = [0, H - 1].map(|j| {
            heights[j * W..(j + 1) * W]
                .iter()
                .map(|&v| v as f64)
                .sum::<f64>()
                / W as f64
        });
        Ok(Self {
            west,
            south,
            step,
            heights,
            poles,
            digest,
        })
    }

    /// Wrap columns across 180°, taper the last half row to a single polar value.
    pub fn height_msl(&self, point: GeoPos) -> f64 {
        let x = ((point.lon - self.west) / self.step).rem_euclid(W as f64);
        let y = (point.lat - self.south) / self.step;
        let i = x.floor() as usize % W;
        let row = |j: usize| {
            let at = |k| self.heights[j * W + k] as f64;
            at(i) * (1.0 - x.fract()) + at((i + 1) % W) * x.fract()
        };
        let max = (H - 1) as f64;
        if y < 0.0 {
            return row(0)
                + (self.poles[0] - row(0)) * (self.south - point.lat) / (self.south + 90.0);
        }
        if y >= max {
            let north = self.south + max * self.step;
            return row(H - 1)
                + (self.poles[1] - row(H - 1)) * (point.lat - north) / (90.0 - north);
        }
        let j = y as usize;
        row(j) * (1.0 - y.fract()) + row(j + 1) * y.fract()
    }
}
