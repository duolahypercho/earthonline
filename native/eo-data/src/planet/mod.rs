//! World positions are WGS84 ellipsoidal or double-precision ECEF metres.
//! Cell IDs partition the surface, independent of altitude. An origin change
//! affects local consumers only. Never integrate movement into a render offset.

mod cell;
mod relief;
mod scene;
mod stream;
mod terrain;
mod tile;
pub use cell::{CellId, Edge};
pub use relief::Relief;
pub use scene::{Instance, ObjectId, Placement, Resource};
pub use stream::{ChangeSet, DETAIL_LEVEL, NearSurface, Stream, anchor_range_mm, level_for_range};
pub use terrain::{Overlay, Region, SfSurvey, Terrain, may_overlap};
pub use tile::{Bounds, INTERVALS, Patch, Tile, TileStore};

use crate::{
    ElevationGrid,
    geo::{self, GeoFrame},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoPos {
    lat: f64,
    lon: f64,
    h: f64,
}

impl GeoPos {
    /// Degrees and metres above the WGS84 ellipsoid. A unique longitude for
    /// each pole and the date line keeps ownership independent of spelling.
    pub fn new(lat: f64, lon: f64, h: f64) -> Option<Self> {
        if !(-90.0..=90.0).contains(&lat) || !lon.is_finite() || !h.is_finite() {
            return None;
        }
        let lon = if lat.abs() == 90.0 {
            0.0
        } else if (-180.0..180.0).contains(&lon) {
            lon
        } else {
            let l = lon.rem_euclid(360.0);
            if l >= 180.0 { l - 360.0 } else { l }
        };
        Some(Self { lat, lon, h })
    }

    pub fn lat(self) -> f64 {
        self.lat
    }
    pub fn lon(self) -> f64 {
        self.lon
    }
    pub fn height(self) -> f64 {
        self.h
    }

    pub fn ecef(self) -> Ecef {
        Ecef(geo::ecef(self.lat, self.lon, self.h))
    }

    /// The caller supplies ellipsoid minus MSL height at the point. The SF
    /// game datum, historical plan scale and ground lift stay in GeoFrame.
    pub fn from_game(
        frame: &GeoFrame,
        xyz: [f64; 3],
        grid: Option<&ElevationGrid>,
        geoid_m: f64,
    ) -> Option<Self> {
        let (lat, lon, alt) = frame.from_game(xyz, grid);
        Self::new(lat, lon, alt + geoid_m)
    }

    pub fn to_game(
        self,
        frame: &GeoFrame,
        grid: Option<&ElevationGrid>,
        geoid_m: f64,
    ) -> geo::GamePoint {
        frame.to_game(self.lat, self.lon, self.h - geoid_m, grid)
    }
}

/// Authoritative positions survive changes of render, simulation or network zone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ecef(pub [f64; 3]);

impl Ecef {
    /// For surface, undersea and orbital positions. There is no unique
    /// geodetic surface normal deep inside the ellipsoid.
    pub fn geodetic(self) -> Option<GeoPos> {
        let [x, y, z] = self.0;
        if x.hypot(y).hypot(z) < geo::WGS84_A * geo::WGS84_F * 2.0 {
            return None;
        }
        let (lat, lon, h) = geo::geodetic(self.0);
        GeoPos::new(lat, lon, h)
    }

    pub fn distance(self, other: Self) -> f64 {
        let d = [0, 1, 2].map(|i| self.0[i] - other.0[i]);
        dot(d, d).sqrt()
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Right-handed east/up/south. Use independently for camera, physics island
/// and network interest zone. The anchor includes height, even in orbit.
#[derive(Clone, Copy, Debug)]
pub struct LocalFrame {
    origin: Ecef,
    axes: [[f64; 3]; 3],
}

impl LocalFrame {
    pub fn at(anchor: GeoPos) -> Self {
        let [east, north, up] = geo::enu_basis(anchor.lat, anchor.lon);
        Self {
            origin: anchor.ecef(),
            axes: [east, up, north.map(|x| -x)],
        }
    }

    pub fn local(self, point: Ecef) -> [f64; 3] {
        let d = [0, 1, 2].map(|i| point.0[i] - self.origin.0[i]);
        self.axes.map(|axis| dot(axis, d))
    }

    pub fn world(self, local: [f64; 3]) -> Ecef {
        let d = self.vector(local);
        Ecef([0, 1, 2].map(|i| self.origin.0[i] + d[i]))
    }

    fn vector(self, local: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|i| dot(self.axes.map(|a| a[i]), local))
    }

    /// Rotate velocities, normals and directions without translating them.
    pub fn rotate_into(self, other: Self, vector: [f64; 3]) -> [f64; 3] {
        let v = self.vector(vector);
        other.axes.map(|a| dot(a, v))
    }

    /// Returns the old frame when a rebase is needed. Convert transient
    /// positions with new.local(old.world(p)) before the next fixed step.
    pub fn follow(&mut self, eye: GeoPos) -> Option<Self> {
        if self.origin.distance(eye.ecef()) <= 1024.0 {
            return None;
        }
        Some(std::mem::replace(self, Self::at(eye)))
    }
}

#[cfg(test)]
mod tests;
