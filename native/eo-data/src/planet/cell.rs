use super::{GeoPos, LocalFrame};
use crate::geo::enu_basis;

/// Three face bits, then Morton quadrants (v,u), a sentinel 1, and zero
/// padding. The sentinel moves two bits per level. Order is stable across
/// platforms. This is a native key, not an interchange format.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct CellId(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Edge {
    MinU,
    MaxU,
    MinV,
    MaxV,
}

impl Edge {
    pub const ALL: [Self; 4] = [Self::MinU, Self::MaxU, Self::MinV, Self::MaxV];

    /// Point on the edge, ordered by increasing free coordinate.
    pub fn uv(self, t: f64) -> [f64; 2] {
        match self {
            Self::MinU => [0., t],
            Self::MaxU => [1., t],
            Self::MinV => [t, 0.],
            Self::MaxV => [t, 1.],
        }
    }
}

// Signed one-based ECEF axes (normal, u, v), u cross v = normal.
// Use the geodetic normal so a vertical flight never changes cells.
const AXES: [[i8; 3]; 6] = [
    [1, 2, 3],
    [2, -1, 3],
    [3, 1, 2],
    [-1, -2, 3],
    [-2, 1, 3],
    [-3, 1, -2],
];
fn axis_index(axis: i8) -> usize {
    axis.unsigned_abs() as usize - 1
}

fn warp(s: f64) -> f64 {
    s * (2.0 + s.abs()) / 3.0
}
fn unwarp(u: f64) -> f64 {
    3.0 * u / (1.0 + (1.0 + 3.0 * u.abs()).sqrt())
}

impl CellId {
    pub const MAX_LEVEL: u8 = 30;

    pub fn roots() -> [Self; 6] {
        [0, 1, 2, 3, 4, 5].map(|f| Self((f << 61) | (1 << 60)))
    }

    pub fn raw(self) -> u64 {
        self.0
    }

    pub fn from_raw(key: u64) -> Option<Self> {
        let bit = key.trailing_zeros();
        (key >> 61 < 6 && bit <= 60 && bit % 2 == 0).then_some(Self(key))
    }

    pub fn level(self) -> u8 {
        30 - self.0.trailing_zeros() as u8 / 2
    }

    pub fn from_xy(face: u8, level: u8, x: u32, y: u32) -> Option<Self> {
        if face >= 6 || level > Self::MAX_LEVEL || (x | y) >= 1 << level {
            return None;
        }
        let mut path = face as u64;
        for i in (0..level).rev() {
            path = path << 2 | (((y >> i) & 1) << 1 | ((x >> i) & 1)) as u64;
        }
        Some(Self(((path << 1) | 1) << (60 - 2 * level)))
    }

    pub fn xy(self) -> (u8, u32, u32) {
        let (mut x, mut y) = (0, 0);
        let mut bits = (self.0 >> self.0.trailing_zeros()) >> 1;
        for i in 0..self.level() {
            x |= (bits as u32 & 1) << i;
            y |= ((bits as u32 >> 1) & 1) << i;
            bits >>= 2;
        }
        (bits as u8, x, y)
    }

    pub fn parent(self) -> Option<Self> {
        if self.level() == 0 {
            return None;
        }
        let marker = 4 << self.0.trailing_zeros();
        Some(Self((self.0 & !(marker - 1)) | marker))
    }

    pub fn children(self) -> Option<[Self; 4]> {
        if self.level() == Self::MAX_LEVEL {
            return None;
        }
        let step = (1u64 << self.0.trailing_zeros()) >> 2;
        Some([0, 1, 2, 3].map(|q| Self(self.0 - 3 * step + q * 2 * step)))
    }

    pub fn at(pos: GeoPos, level: u8) -> Option<Self> {
        Self::locate(pos, level).map(|(id, _)| id)
    }

    /// Canonical owner and coordinates in its closed unit square.
    pub fn locate(pos: GeoPos, level: u8) -> Option<(Self, [f64; 2])> {
        if level > Self::MAX_LEVEL {
            return None;
        }
        let mut normal = enu_basis(pos.lat, pos.lon)[2];
        // Canonical axes at the poles, zero meridians and the date line.
        for x in &mut normal {
            if x.abs() < 2.0 * f64::EPSILON {
                *x = 0.0;
            }
        }
        let axis = (0..3)
            .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
            .unwrap();
        let face = axis + if normal[axis] < 0.0 { 3 } else { 0 };
        let [_, u, v] = AXES[face];
        let n = 1u32 << level;
        let bin = |a: i8| {
            let s = unwarp(a.signum() as f64 * normal[axis_index(a)] / normal[axis].abs());
            let r = ((s + 1.0) * 0.5).clamp(0., 1.) * n as f64;
            let i = (r as u32).min(n - 1);
            (i, r - i as f64)
        };
        let (x, s) = bin(u);
        let (y, t) = bin(v);
        Some((Self::from_xy(face as u8, level, x, y)?, [s, t]))
    }

    /// Closed cell, from [0,0] to [1,1]. Dyadic samples coincide exactly
    /// across levels and face boundaries, even where edge order reverses.
    pub fn point(self, uv: [f64; 2]) -> GeoPos {
        let (face, x, y) = self.xy();
        let n = (1u32 << self.level()) as f64;
        let mut p = [0.0; 3];
        let s = |i: u32, t: f64| warp(2.0 * (i as f64 + t) / n - 1.0);
        for (axis, value) in AXES[face as usize]
            .into_iter()
            .zip([1.0, s(x, uv[0]), s(y, uv[1])])
        {
            p[axis_index(axis)] = if value == 0.0 {
                0.0
            } else {
                axis.signum() as f64 * value
            };
        }
        let [x, y, z] = p;
        GeoPos::new(
            z.atan2(x.hypot(y)).to_degrees(),
            y.atan2(x).to_degrees(),
            0.0,
        )
        .unwrap()
    }

    pub fn frame(self) -> LocalFrame {
        LocalFrame::at(self.point([0.5; 2]))
    }

    /// Adjacent cell, its matching edge, and whether to reverse the samples.
    /// Integer topology avoids epsilon nudges and ambiguity at cube corners.
    pub fn across(self, edge: Edge) -> (Self, Edge, bool) {
        use Edge::*;
        let (face, x, y) = self.xy();
        let last = (1 << self.level()) - 1;
        let same = |x, y, back| {
            (
                Self::from_xy(face, self.level(), x, y).unwrap(),
                back,
                false,
            )
        };
        let [normal, u, v] = AXES[face as usize];
        let (next, along, t) = match edge {
            MinU if x > 0 => return same(x - 1, y, MaxU),
            MaxU if x < last => return same(x + 1, y, MinU),
            MinV if y > 0 => return same(x, y - 1, MaxV),
            MaxV if y < last => return same(x, y + 1, MinV),
            MinU => (-u, v, y),
            MaxU => (u, v, y),
            MinV => (-v, u, x),
            MaxV => (v, u, x),
        };
        let f = AXES.iter().position(|a| a[0] == next).unwrap();
        let [_, a, b] = AXES[f];
        let reverse = a == -along || b == -along;
        let i = if reverse { last - t } else { t };
        let (x, y, back) = if a == normal {
            (last, i, MaxU)
        } else if a == -normal {
            (0, i, MinU)
        } else if b == normal {
            (i, last, MaxV)
        } else {
            (i, 0, MinV)
        };
        (
            Self::from_xy(f as u8, self.level(), x, y).unwrap(),
            back,
            reverse,
        )
    }
}
