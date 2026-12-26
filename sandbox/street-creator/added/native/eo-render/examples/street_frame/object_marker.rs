//! California Type P object markers, SI-sized plates with inch artwork.
//! CA Standard Sign Specifications (2012 update, sheet 77), CA MUTCD
//! 2026 Figure 2C-17, OM3-R / OM3-L. The atlas is top-down.

use super::{CELL, SIDE};
use eo_props::sign_atlas;
use std::f64::consts::SQRT_2;

#[derive(Clone, Copy)]
pub(super) enum Marker {
    Left,
    Right,
}

impl Marker {
    pub(super) fn from_record(plate: &serde_json::Value, legend: &str) -> Option<Self> {
        let [w, h]: [f64; 2] = serde_json::from_value(plate.get("size")?.clone()).ok()?;
        if (w / 0.0254 - 12.).abs() > 1e-7 || (h / 0.0254 - 36.).abs() > 1e-7 {
            return None;
        }
        match (plate.get("code")?.as_str()?, legend) {
            ("TYPE-P(CA).0002", "TYPE P RIGHT") => Some(Self::Right),
            ("TYPE-P(CA).0001", "TYPE P LEFT") => Some(Self::Left),
            _ => None,
        }
    }

    /// None is outside the one-inch chamfer. The stripe width is measured
    /// perpendicular to the stripe, independently of the atlas aspect.
    fn yellow(self, x: f64, y: f64) -> Option<bool> {
        if x.min(12. - x) + y.min(36. - y) < 1. {
            return None;
        }
        let across = match self {
            Self::Left => 12. - x,
            Self::Right => x,
        };
        let band = ((y - across - 1.) / SQRT_2).rem_euclid(8.);
        Some(band < 4.)
    }

    fn texel(self, u: usize, v: usize, black: [u8; 4], yellow: [u8; 4]) -> [u8; 4] {
        const N: usize = 4;
        let position = |p: usize, sub: usize| {
            ((p as f64 - 1. + (sub as f64 + 0.5) / N as f64) / (CELL - 2) as f64).clamp(0., 1.)
        };
        let mut sum = [0_u32; 4];
        for j in 0..N {
            for i in 0..N {
                let x = position(u, i) * 12.;
                let y = (1. - position(v, j)) * 36.;
                let Some(on) = self.yellow(x, y) else {
                    continue;
                };
                let ink = if on { yellow } else { black };
                for (s, c) in sum.iter_mut().zip(ink) {
                    *s += u32::from(c);
                }
            }
        }
        sum.map(|v| ((v + (N * N / 2) as u32) / (N * N) as u32) as u8)
    }

    pub(super) fn draw(
        self,
        art: &sign_atlas::art::SignArt,
        target: &mut [u8],
        x: usize,
        y: usize,
    ) {
        let yellow = art.colour("yellow").unwrap_or([242, 188, 12, 255]);
        let black = art.colour("black").unwrap_or([18, 20, 22, 255]);
        for v in 0..CELL {
            for u in 0..CELL {
                let dst = ((y + v) * SIDE + x + u) * 4;
                target[dst..dst + 4].copy_from_slice(&self.texel(u, v, black, yellow));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_markers_have_opposite_slopes_and_four_inch_stripes() {
        let mut plate = serde_json::json!({"code":"TYPE-P(CA).0002","size":[0.3048,0.9144]});
        let right = Marker::from_record(&plate, "TYPE P RIGHT").unwrap();
        assert!(Marker::from_record(&plate, "TYPE P LEFT").is_none());
        plate["code"] = serde_json::json!("TYPE-P(CA).0001");
        let left = Marker::from_record(&plate, "TYPE P LEFT").unwrap();
        plate["size"] = serde_json::json!([0.4572, 0.6096]);
        assert!(Marker::from_record(&plate, "TYPE P LEFT").is_none());
        for v in 0..CELL {
            for u in 0..CELL {
                assert_eq!(
                    right.texel(u, v, [0, 0, 0, 255], [255, 236, 0, 255]),
                    left.texel(CELL - 1 - u, v, [0, 0, 0, 255], [255, 236, 0, 255])
                );
            }
        }
        assert_eq!(right.yellow(0.10, 0.10), None);
        // Check a whole bright band rising from the left edge to the right.
        for x in [1., 5., 10.] {
            assert_eq!(right.yellow(x, x + 3.), Some(true));
            assert_eq!(right.yellow(x, x + 3. + 4. * SQRT_2), Some(false));
            assert_eq!(right.yellow(x, x + 3. + 8. * SQRT_2), Some(true));
        }
        assert!(Marker::from_record(&plate, "PROVISIONAL CODE").is_none());
    }
}
