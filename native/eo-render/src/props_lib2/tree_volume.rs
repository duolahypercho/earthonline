//! Fit the renderer's leaf panels after growth, wind and crown-light baking.
//! Only the packed mesh changes. Leaf area, joint positions and the shared
//! indices for colour, depth, velocity, shadows and tracing stay intact.
use crate::props_lib::PropVertex;
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ENABLED.get() {
        return true;
    }
    ENABLED.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! { static TEST_ENABLED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)}; }

#[cfg(test)]
pub(crate) fn enable_for_test_thread() {
    TEST_ENABLED.set(true);
}

// Each side's inset at the top and bottom, as a fraction of the full width.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Fit([[f32; 2]; 2]);

impl Fit {
    /// Fit two supporting lines to the entire nonzero mask. Expand each
    /// texel by a level-two texel for filtering. A linear inequality holds
    /// over the padded row if it holds at its two ends. Never cross the stem.
    fn new(rgba: &[u8], stride: usize, x: usize, y: usize, w: usize, h: usize) -> Self {
        let guard = 1 << 2;
        let mut rows = Vec::with_capacity(h);
        for j in 0..h {
            let start = 4 * ((y + j) * stride + x);
            let mut pixels = rgba[start..start + 4 * w].chunks_exact(4);
            let Some(left) = pixels.clone().position(|c| c[3] != 0) else {
                continue;
            };
            let right = pixels.rposition(|c| c[3] != 0).unwrap();
            rows.push((
                [left, w - 1 - right].map(|v| v.saturating_sub(guard) as i32),
                j.saturating_sub(guard) as i32,
                (j + 1 + guard).min(h) as i32,
            ));
        }
        if rows.is_empty() {
            return Self::default();
        }
        let half = (w as i32 - 1) / 2;
        let h = h as i32;
        Self(std::array::from_fn(|side| {
            let mut best = [0, 0];
            for slope in -half..=half {
                let mut top = half - slope.max(0);
                for &(gap, lo, hi) in &rows {
                    let t = if slope > 0 { hi } else { lo };
                    top = top.min((gap[side] * h - slope * t).div_euclid(h));
                    if 2 * top + slope <= best[0] + best[1] {
                        break;
                    }
                }
                if top >= 0 && top + slope >= 0 && 2 * top + slope > best[0] + best[1] {
                    best = [top, top + slope];
                }
            }
            best.map(|n| n as f32 / w as f32)
        }))
    }

    // From the UV footprint of survey_models::foliage::tile. The last tile
    // carries the individual blade canvases and must never be clipped.
    pub(super) fn survey(rgba: &[u8]) -> [Self; 15] {
        std::array::from_fn(|i| {
            Self::new(rgba, 2048, (i % 4) * 512 + 6, (i / 4) * 512 + 6, 500, 500)
        })
    }

    pub(super) fn arbor(rgba: &[u8], tile: usize) -> [Self; 2] {
        std::array::from_fn(|i| Self::new(rgba, tile, i * tile / 2, 0, tile / 2, tile))
    }

    /// Indices for the two ends of each row (top first), plus any fold.
    /// Move UV and position by the same fraction so the shoot stays in place.
    fn apply(self, v: &mut [PropVertex], rows: [[usize; 2]; 2], folds: Option<[usize; 2]>) {
        let p = |i: usize| Vec3::from_array(v[i].pos);
        let centre = rows.iter().flatten().map(|&i| p(i)).sum::<Vec3>() * 0.25;
        let diameter = (p(rows[0][0]) - p(rows[1][1]))
            .length()
            .max((p(rows[0][1]) - p(rows[1][0])).length())
            .max(f32::EPSILON);
        for (j, row) in rows.into_iter().enumerate() {
            let old = row.map(|i| v[i]);
            for side in 0..2 {
                let a = old[side];
                let b = folds.map_or(old[1 - side], |f| v[f[j]]);
                let t = self.0[side][j] * if folds.is_some() { 2. } else { 1. };
                let point = Vec3::from_array(a.pos).lerp(Vec3::from_array(b.pos), t);
                let dst = &mut v[row[side]];
                dst.pos = point.to_array();
                dst.uv[0] = (a.uv[0] as f32 + t * (b.uv[0] as f32 - a.uv[0] as f32)).round() as u16;
                let weight = f32::from_bits(a.pad);
                dst.pad = (weight + t * (f32::from_bits(b.pad) - weight)).to_bits();
                // A spherical cap tangent to the original clump normal at its
                // centre. Project the offset into the tangent plane so neither
                // the fold nor the back face can invert the parent normal.
                let n = Vec3::new(a.normal[0] as f32, a.normal[1] as f32, a.normal[2] as f32)
                    .normalize_or(Vec3::Y);
                let d = (point - centre) / diameter;
                let rounded = (n + (d - n * d.dot(n))).normalize_or(n);
                for (c, x) in dst.normal[..3].iter_mut().zip(rounded.to_array()) {
                    *c = (x * 127.).round() as i8;
                }
            }
        }
    }
}

/// Arbor's group has two halves side by side. The grown forms use a
/// four-vertex panel, the original near form folds along the stem.
pub(super) fn arbor(v: &mut [PropVertex], fits: &[Fit; 2], folded: bool) {
    let stride = if folded { 6 } else { 4 };
    for card in v.chunks_exact_mut(stride) {
        let fit = fits[usize::from(card[0].uv[0] >= 32768)];
        if folded {
            fit.apply(card, [[3, 5], [0, 4]], Some([2, 1]));
        } else {
            fit.apply(card, [[3, 2], [0, 1]], None);
        }
    }
}

/// Measured shoots use a six-vertex fold, four vertices at the last level.
/// Skip intervening blade vertices by tile, including those in the close mesh.
pub(super) fn survey(mut v: &mut [PropVertex], fits: &[Fit; 15], folded: bool) {
    let stride = if folded { 6 } else { 4 };
    while v.len() >= stride {
        let [u, t] = v[0].uv;
        let cell = (t >> 14) * 4 + (u >> 14);
        if cell == 15 {
            v = &mut v[1..];
            continue;
        }
        let (card, rest) = v.split_at_mut(stride);
        if folded {
            fits[cell as usize].apply(card, [[4, 5], [1, 2]], Some([3, 0]));
        } else {
            fits[cell as usize].apply(card, [[2, 3], [0, 1]], None);
        }
        v = rest;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props_lib::decode_png;

    #[test]
    fn tree_volume_keeps_every_covered_texel() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/vegetation");
        for (file, count, cols, width, height, margin) in [
            ("survey-sprays-v1.png", 15, 4, 512, 512, 6),
            ("arbor/arbor-cards-albedo-v2.png", 12, 6, 256, 512, 0),
        ] {
            let (stride, _, pixels) = decode_png(&std::fs::read(root.join(file)).unwrap()).unwrap();
            let mut removed = 0.;
            let w = width - 2 * margin;
            let h = height - 2 * margin;
            for i in 0..count {
                let x = (i % cols) * width + margin;
                let y = (i / cols) * height + margin;
                let fit = Fit::new(&pixels, stride, x, y, w, h);
                removed += 0.5 * fit.0.iter().flatten().sum::<f32>();
                for j in 0..h {
                    let row = 4 * ((y + j) * stride + x);
                    for (k, texel) in pixels[row..row + w * 4].chunks_exact(4).enumerate() {
                        if texel[3] == 0 {
                            continue;
                        }
                        for (side, gap) in [k, w - k - 1].into_iter().enumerate() {
                            let [top, bottom] = fit.0[side];
                            for t in [j, j + 1] {
                                let edge = (top + (bottom - top) * t as f32 / h as f32) * w as f32;
                                assert!(edge <= gap as f32 + 1e-4, "{file} tile {i}, ({k},{j})");
                            }
                        }
                    }
                }
            }
            assert!(removed > 0.);
            eprintln!(
                "{file}: {count} masks, {:.2}% less panel area (unweighted)",
                100. * removed / count as f32
            );
        }
    }

    #[test]
    fn tree_volume_keeps_the_fold_uv_wind_and_light_channels() {
        let mut card = [(0.5, 1.), (0., 1.), (1., 1.), (0.5, 0.), (0., 0.), (1., 0.)].map(
            |(x, y): (f32, f32)| PropVertex {
                pos: [x, y, 0.],
                uv: [(x * 16000.) as u16, (y * 16000.) as u16],
                normal: [0, 0, 127, 62],
                pad: (-x).to_bits(),
                color: [4, 5, 6, 9],
                material: 87,
            },
        );
        survey(&mut card, &[Fit([[0.2, 0.1], [0.3, 0.1]]); 15], true);
        assert_eq!(card[0].pos, [0.5, 1., 0.]);
        assert_eq!(card[3].pos, [0.5, 0., 0.]);
        assert!(card[4].normal[0] < 0 && card[5].normal[0] > 0);
        for v in card {
            assert!((v.pos[0] - v.uv[0] as f32 / 16000.).abs() < 1e-5);
            assert!((v.pos[0] + f32::from_bits(v.pad)).abs() < 1e-5);
            assert_eq!((v.normal[3], v.color[3], v.material), (62, 9, 87));
            let [x, y, z, _] = v.normal;
            assert!((Vec3::new(x as f32, y as f32, z as f32).length() - 127.).abs() < 1.);
        }
    }
}
