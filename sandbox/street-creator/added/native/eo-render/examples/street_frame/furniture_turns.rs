//! Recorded turn restrictions, using the same R3-2 proportions as the
//! reference scene's inventory_sign_art.turn_symbol. Coordinates are on
//! the measured blank, with the origin at its lower left.
use super::{CELL, SIDE};
use anyhow::{Context, Result, ensure};
use eo_props::{shop_lettering, sign_atlas::art::SignArt};
use serde_json::Value;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Yield,
    UTurn,
    Combined,
    Timed,
}
impl Turn {
    pub fn from_record(plate: &Value, label: &str) -> Option<Self> {
        let code = plate["code"].as_str()?.split('.').next()?;
        match (code, label) {
            ("R10-12", "LEFT TURN YIELD ON GREEN (SYM)") => Some(Self::Yield),
            ("R3-4", "NO U TURN (SYM)") => Some(Self::UTurn),
            ("R3-18", "NO LEFT TURN (SYM)/NO U TURN (SYM)") => Some(Self::Combined),
            ("R33(CA)", "NO LEFT TURN (SYM) 4PM-6PM EXC SUN") => Some(Self::Timed),
            _ => None,
        }
    }
}
type Point = [f64; 2];
type Ink = [u8; 4];
const SAMPLES: usize = 4;
const RES: usize = CELL * SAMPLES;
struct Face {
    pixels: Vec<Ink>,
}
impl Face {
    fn new(white: Ink, black: Ink) -> Self {
        let mut pixels = vec![white; RES * RES];
        for v in 0..RES {
            for u in 0..RES {
                let margin = u.min(v).min(RES - u - 1).min(RES - v - 1);
                if (3 * SAMPLES..5 * SAMPLES).contains(&margin) {
                    pixels[v * RES + u] = black;
                }
            }
        }
        Self { pixels }
    }
    // Even-odd scanlines support the concave turn shafts without splitting
    // them into triangles. Every fill is clipped to the one atlas cell.
    fn polygon(&mut self, points: &[Point], ink: Ink) {
        let mut hits = Vec::with_capacity(points.len());
        for row in 0..RES {
            let y = 1. - (row as f64 + 0.5) / RES as f64;
            hits.clear();
            for k in 0..points.len() {
                let [a, b] = points[k];
                let [c, d] = points[(k + 1) % points.len()];
                if (b > y) != (d > y) {
                    hits.push(a + (y - b) * (c - a) / (d - b));
                }
            }
            hits.sort_by(f64::total_cmp);
            for pair in hits.chunks_exact(2) {
                let x = |v: f64| (v * RES as f64 - 0.5).ceil().clamp(0., RES as f64) as usize;
                self.pixels[row * RES + x(pair[0])..row * RES + x(pair[1])].fill(ink);
            }
        }
    }
    fn line(
        &mut self,
        letters: &shop_lettering::LetterFonts,
        text: &str,
        cy: f64,
        h: f64,
        w: f64,
        aspect: f64,
        ink: Ink,
    ) -> Result<()> {
        let mask = shop_lettering::rasterise_cell(
            letters,
            &shop_lettering::CellSpec {
                text,
                face: shop_lettering::FACE_BOLD,
                stacked: false,
                aspect: (aspect * w / h) as f32,
            },
        )
        .context("missing turn legend font")?;
        let width = shop_lettering::CELL_W as usize;
        let height = shop_lettering::CELL_H as usize;
        let mut bounds = [width, height, 0, 0];
        for (i, p) in mask.chunks_exact(2).enumerate() {
            if p[0] == 0 {
                continue;
            }
            bounds[0] = bounds[0].min(i % width);
            bounds[1] = bounds[1].min(i / width);
            bounds[2] = bounds[2].max(i % width + 1);
            bounds[3] = bounds[3].max(i / width + 1);
        }
        let [left, top, right, bottom] = bounds;
        ensure!(left < right && top < bottom, "empty turn legend");
        // The lettering raster already stretches the requested box to CELL_W.
        let actual_w = w * (right - left) as f64 / width as f64;
        for row in 0..RES {
            let v = ((row as f64 + 0.5) / RES as f64 - 1. + cy) / h + 0.5;
            if !(0.0..1.0).contains(&v) {
                continue;
            }
            let b = top + (v * (bottom - top) as f64) as usize;
            for col in 0..RES {
                let u = ((col as f64 + 0.5) / RES as f64 - 0.5) / actual_w + 0.5;
                if !(0.0..1.0).contains(&u) {
                    continue;
                }
                let a = left + (u * (right - left) as f64) as usize;
                let alpha = mask[2 * (b * width + a)] as u16;
                let dst = &mut self.pixels[row * RES + col];
                for k in 0..3 {
                    dst[k] = ((ink[k] as u16 * alpha + dst[k] as u16 * (255 - alpha)) / 255) as u8;
                }
            }
        }
        Ok(())
    }
    fn copy_to(&self, target: &mut [u8], x: usize, y: usize) -> Result<()> {
        ensure!(
            x + CELL <= SIDE && y + CELL <= SIDE && target.len() >= SIDE * SIDE * 4,
            "invalid atlas bounds"
        );
        for row in 0..CELL {
            for col in 0..CELL {
                let mut sum = [0u32; 4];
                for v in 0..SAMPLES {
                    for u in 0..SAMPLES {
                        let px = self.pixels[(row * SAMPLES + v) * RES + col * SAMPLES + u];
                        for k in 0..4 {
                            sum[k] += u32::from(px[k]);
                        }
                    }
                }
                let p = ((y + row) * SIDE + x + col) * 4;
                let avg = sum.map(|t| (t / (SAMPLES * SAMPLES) as u32) as u8);
                target[p..p + 4].copy_from_slice(&avg);
            }
        }
        Ok(())
    }
}

fn point(x: f64, y: f64, r: f64, theta: f64) -> Point {
    [x + r * theta.cos(), y + r * theta.sin()]
}
fn draw_symbol(face: &mut Face, kind: Turn, aspect: f64, black: Ink, red: Ink) {
    let timed = kind == Turn::Timed;
    let (size, cy) = if timed { (0.91, 0.638) } else { (0.98, 0.5) };
    let mut mark = |ink: Ink, points: &[Point]| {
        let polygon: Vec<_> = points
            .iter()
            .map(|&[x, y]| [0.5 + (x - 0.5) * size, cy + (y - 0.5) * size * aspect])
            .collect();
        face.polygon(&polygon, ink);
    };
    if timed {
        let mut stem = vec![[0.562, 0.235], [0.668, 0.235], [0.668, 0.584]];
        stem.extend((1..=12).map(|i| point(0.584, 0.584, 0.084, PI * i as f64 / 24.)));
        stem.extend([
            [0.374, 0.668],
            [0.374, 0.563],
            [0.540, 0.563],
            [0.562, 0.540],
        ]);
        mark(black, &stem);
        mark(
            black,
            &[
                [0.187, 0.615],
                [0.396, 0.754],
                [0.416, 0.739],
                [0.381, 0.615],
                [0.416, 0.491],
                [0.396, 0.476],
            ],
        );
    } else {
        let combined = kind == Turn::Combined;
        let (x, y, outer, inner, end, tip, head) = if combined {
            (0.515, 0.587, 0.188, 0.093, 0.474, 0.273, 0.104)
        } else {
            (0.5, 0.552, 0.203, 0.097, 0.413, 0.220, 0.133)
        };
        let mut bend = vec![[x + outer, 0.217]];
        bend.extend((0..=28).map(|i| point(x, y, outer, PI * i as f64 / 28.)));
        bend.extend([[x - outer, end], [x - inner, end]]);
        bend.extend(
            (0..=28)
                .rev()
                .map(|i| point(x, y, inner, PI * i as f64 / 28.)),
        );
        bend.push([x + inner, 0.217]);
        mark(black, &bend);
        let shaft = x - (outer + inner) * 0.5;
        mark(
            black,
            &[
                [shaft, tip],
                [shaft + head, end + 0.02],
                [shaft, end - 0.015],
                [shaft - head, end + 0.02],
            ],
        );
        if combined {
            mark(
                black,
                &[
                    [0.61, 0.327],
                    [0.665, 0.327],
                    [0.665, 0.420],
                    [0.350, 0.420],
                    [0.350, 0.327],
                ],
            );
            mark(
                black,
                &[
                    [0.178, 0.374],
                    [0.374, 0.495],
                    [0.341, 0.374],
                    [0.374, 0.251],
                ],
            );
        }
    }
    // FHWA R3-2: 31.5 inch ring, 25.5 inch opening on a 36 inch blank.
    let ring = |r: f64, i: usize| point(0.5, 0.5, r, TAU * i as f64 / 64.);
    for i in 0..64 {
        mark(
            red,
            &[
                ring(0.4375, i),
                ring(0.354167, i),
                ring(0.354167, i + 1),
                ring(0.4375, i + 1),
            ],
        );
    }
    mark(
        red,
        &[
            [0.171, 0.770],
            [0.230, 0.829],
            [0.829, 0.230],
            [0.770, 0.171],
        ],
    );
}

pub fn draw(
    art: &SignArt,
    letters: &shop_lettering::LetterFonts,
    kind: Turn,
    size: [f64; 2],
    target: &mut [u8],
    x: usize,
    y: usize,
) -> Result<()> {
    let aspect = size[0] / size[1];
    ensure!(
        aspect.is_finite() && aspect > 0.,
        "invalid turn panel aspect"
    );
    let black = art.colour("black")?;
    let mut face = Face::new(art.colour("white")?, black);
    if kind == Turn::Yield {
        for (text, cy, h, w) in [
            ("LEFT TURN", 0.833, 0.128, 0.85),
            ("YIELD", 0.634, 0.154, 0.76),
            ("ON", 0.452, 0.126, 0.46),
        ] {
            face.line(letters, text, cy, h, w, aspect, black)?;
        }
        // The reference uses a separate signal green, not the guide-panel green.
        for (ink, r) in [(black, 0.184), ([22, 151, 80, 255], 0.165)] {
            let disk: Vec<_> = (0..48)
                .map(|i| {
                    let [u, v] = point(0., 0., r, TAU * i as f64 / 48.);
                    [0.5 + u, 0.21 + v * aspect]
                })
                .collect();
            face.polygon(&disk, ink);
        }
    } else {
        draw_symbol(&mut face, kind, aspect, black, art.colour("red")?);
        if kind == Turn::Timed {
            face.line(letters, "4 PM–6 PM", 0.226, 0.085, 0.82, aspect, black)?;
            face.line(letters, "EXCEPT SUN", 0.108, 0.072, 0.82, aspect, black)?;
        }
    }
    face.copy_to(target, x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const RECORDS: [(&str, &str, [f64; 2], Turn); 4] = [
        (
            "R10-12.0001",
            "LEFT TURN YIELD ON GREEN (SYM)",
            [0.762, 0.9144],
            Turn::Yield,
        ),
        ("R3-4", "NO U TURN (SYM)", [0.6096, 0.6096], Turn::UTurn),
        (
            "R3-18.0002",
            "NO LEFT TURN (SYM)/NO U TURN (SYM)",
            [0.762, 0.762],
            Turn::Combined,
        ),
        (
            "R33(CA)",
            "NO LEFT TURN (SYM) 4PM-6PM EXC SUN",
            [0.6096, 0.9144],
            Turn::Timed,
        ),
    ];

    #[test]
    fn only_matching_codes_and_legends() {
        for (code, label, _, kind) in RECORDS {
            let plate = json!({"code":code});
            assert_eq!(Turn::from_record(&plate, label), Some(kind));
            assert_eq!(Turn::from_record(&plate, "NO LEFT TURN"), None);
            assert_eq!(Turn::from_record(&json!({"code":"R3-2"}), label), None);
        }
    }

    #[test]
    fn measured_faces_in_atlas() -> Result<()> {
        let art = SignArt::load_fallback().context("sign palette")?;
        let letters = shop_lettering::LetterFonts::system().context("sign lettering")?;
        let (white, black, red) = (
            art.colour("white")?,
            art.colour("black")?,
            art.colour("red")?,
        );
        let mut atlas = vec![0; SIDE * SIDE * 4];
        let mut cells = Vec::with_capacity(4 * CELL * CELL * 4);
        for (i, (_, _, size, turn)) in RECORDS.into_iter().enumerate() {
            let (x, y) = (20 + i * CELL, 40);
            draw(&art, &letters, turn, size, &mut atlas, x, y)?;
            let start = cells.len();
            for row in y..y + CELL {
                let offset = (row * SIDE + x) * 4;
                cells.extend_from_slice(&atlas[offset..offset + CELL * 4]);
            }
            let cell = &cells[start..];
            let at = |u: f64, v: f64| -> [u8; 4] {
                let col = (u * CELL as f64) as usize;
                let row = ((1. - v) * CELL as f64) as usize;
                let p = (row * CELL + col) * 4;
                cell[p..p + 4].try_into().unwrap()
            };
            assert!(cell.chunks_exact(4).all(|p| p[3] == 255));
            match turn {
                Turn::Yield => {
                    assert_eq!(at(0.50, 0.21), [22, 151, 80, 255]);
                    assert_eq!(at(0.675, 0.21), black);
                    assert!(!cell.chunks_exact(4).any(|p| p == red));
                }
                Turn::UTurn | Turn::Combined => {
                    assert_eq!(at(0.89, 0.50), red);
                    assert_eq!(at(0.50, 0.50), red);
                    assert_eq!(at(0.66, 0.55), black);
                    assert_eq!(
                        at(0.238, 0.374),
                        if turn == Turn::Combined { black } else { white }
                    );
                }
                Turn::Timed => {
                    assert_eq!(at(0.50, 0.638), red);
                    assert_eq!(at(0.86, 0.638), red);
                    assert_eq!(at(0.61, 0.65), black);
                }
            }
            let rows: &[(f64, f64)] = match turn {
                Turn::Timed => &[(0.182, 0.27), (0.07, 0.147)],
                Turn::Yield => &[(0.77, 0.9), (0.56, 0.71), (0.39, 0.52)],
                _ => &[],
            };
            for &(low, high) in rows {
                let pixels = (1.0 - high) * CELL as f64;
                let first = pixels.ceil() as usize;
                let end = ((1.0 - low) * CELL as f64) as usize;
                assert!(
                    cell.chunks_exact(4 * CELL)
                        .skip(first)
                        .take(end - first)
                        .flat_map(|r| r[10 * 4..(CELL - 10) * 4].chunks_exact(4))
                        .any(|p| p[0] < 100),
                    "empty legend on {turn:?} at {low}"
                );
            }
        }
        assert_eq!(
            atlas.chunks_exact(4).filter(|p| p[3] != 0).count(),
            4 * CELL * CELL
        );
        // Optional bounded readback: four top-first RGBA cells in RECORDS order.
        if let Some(path) = std::env::var_os("EO_TURN_ART_TEST_OUT") {
            std::fs::write(path, cells)?;
        }
        Ok(())
    }
}
