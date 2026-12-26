//! Build pedestrian sign panels from the same code-and-legend recipes as
//! the offline walkthrough. Coordinates on the plate run from bottom to top.
use super::{CELL, SIDE};
use anyhow::{Context, Result, ensure};
use eo_props::shop_lettering::{self as letters, CellSpec, LetterFonts};
use serde_json::Value;
use std::sync::OnceLock;

type Ink = [u8; 3];
type Shape = (String, Vec<[f32; 2]>);
type Line = (String, String, f32, f32, f32, f32);

pub fn artwork(plate: &Value, legend: &str) -> Option<&'static Value> {
    static DATA: OnceLock<Vec<Value>> = OnceLock::new();
    let data = DATA.get_or_init(|| {
        serde_json::from_str(include_str!("crossing_faces.json"))
            .expect("checked pedestrian legends")
    });
    data.iter().find(|row| {
        row["code"] == plate["code"]
            && row["legend"] == legend
            && row["arrow_dir"] == plate["arrow_dir"]
    })
}

fn ink(name: &str) -> Result<Ink> {
    Ok(match name {
        "black" => [17, 18, 20],
        "ivory" => [247, 246, 236],
        "red" => [193, 31, 36],
        "fluorescent" => [204, 223, 43],
        _ => anyhow::bail!("missing pedestrian sign colour {name}"),
    })
}

fn inside(poly: &[[f32; 2]], x: f32, y: f32) -> bool {
    let mut hit = false;
    let mut end = *poly.last().expect("validated ring");
    for &[u, v] in poly {
        if (v > y) != (end[1] > y) && x < u + (y - v) * (end[0] - u) / (end[1] - v) {
            hit = !hit;
        }
        end = [u, v];
    }
    hit
}

pub fn draw(
    art: &Value,
    fonts: &LetterFonts,
    size: [f32; 2],
    target: &mut [u8],
    x: usize,
    y: usize,
) -> Result<()> {
    let [w, h] = size;
    ensure!(
        w > 0. && h > 0. && x + CELL <= SIDE && (y + CELL) * SIDE * 4 <= target.len(),
        "invalid crossing sign slot"
    );
    let background = ink(art["background"].as_str().context("missing panel colour")?)?;
    let marks: Vec<Shape> = serde_json::from_value(art["marks"].clone())?;
    let mut shapes = Vec::new();
    for (name, points) in marks {
        ensure!(
            points.len() >= 3 && points.iter().flatten().all(|v| (0.0..=1.).contains(v)),
            "invalid crossing sign outline"
        );
        shapes.push((ink(&name)?, points));
    }
    let border = ink(art["border"].as_str().unwrap_or("black"))?;
    let at = |u, v| ((y + v) * SIDE + x + u) * 4;
    for v in 0..CELL {
        for u in 0..CELL {
            let mut rgb = [0u32; 3];
            for dv in [0.25, 0.75] {
                for du in [0.25, 0.75] {
                    let a = (u as f32 + du) / CELL as f32;
                    let b = 1. - (v as f32 + dv) / CELL as f32;
                    let edge = (w * a.min(1. - a)).min(h * b.min(1. - b));
                    let color = if edge < 0.011 {
                        border
                    } else {
                        shapes
                            .iter()
                            .rev()
                            .find(|(_, p)| inside(p, a, b))
                            .map(|s| s.0)
                            .unwrap_or(background)
                    };
                    for k in 0..3 {
                        rgb[k] += color[k] as u32;
                    }
                }
            }
            let i = at(u, v);
            target[i..i + 3].copy_from_slice(&rgb.map(|f| ((f + 2) / 4) as u8));
            target[i + 3] = 255;
        }
    }
    let lines: Vec<Line> = serde_json::from_value(art["lines"].clone())?;
    let extra: String = lines
        .iter()
        .flat_map(|l| l.0.chars())
        .filter(|c| !c.is_ascii())
        .collect();
    let fallback = LetterFonts::supporting_text(&extra);
    for (word, color, cx, cy, width, height) in lines {
        let color = ink(&color)?;
        let spec = CellSpec {
            text: &word,
            face: letters::FACE_CONDENSED,
            stacked: false,
            aspect: w * width / (h * height),
        };
        let mask = letters::rasterise_cell(fonts, &spec)
            .or_else(|| letters::rasterise_cell(fallback.as_ref()?, &spec));
        let Some(mask) = mask else {
            // On hosts without a CJK font the English legend and WALK symbol
            // still convey the instruction. Never print missing-glyph boxes.
            ensure!(!word.is_ascii(), "missing Latin legend for {word}");
            eprintln!("No local glyphs for {word}, keeping English crossing legend");
            continue;
        };
        let x0 = ((cx - width * 0.5) * CELL as f32).round() as usize;
        let y0 = ((1. - cy - height * 0.5) * CELL as f32).round() as usize;
        let nx = (width * CELL as f32).round() as usize;
        let ny = (height * CELL as f32).round() as usize;
        ensure!(
            nx > 0 && ny > 0 && x0 + nx <= CELL && y0 + ny <= CELL,
            "text leaves its plate"
        );
        for v in 0..ny {
            for u in 0..nx {
                // Reduce the shop text mask by area to keep thin strokes when
                // only a few rows of the shared atlas are available.
                let mut coverage = 0u32;
                let mut samples = 0u32;
                let mw = letters::CELL_W as usize;
                let mh = letters::CELL_H as usize;
                for j in v * mh / ny..(v + 1) * mh / ny {
                    for i in u * mw / nx..(u + 1) * mw / nx {
                        coverage += mask[(j * mw + i) * 2] as u32;
                        samples += 1;
                    }
                }
                let alpha = coverage / samples.max(1);
                let i = at(x0 + u, y0 + v);
                for k in 0..3 {
                    target[i + k] =
                        ((target[i + k] as u32 * (255 - alpha) + color[k] as u32 * alpha + 127)
                            / 255) as u8;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opposite_limits_of_the_same_curb_zone_keep_their_own_arrow() {
        let label = "TA (SYM) PLO AT ALL TIMES (5 MIN)";
        let mut p = serde_json::json!({"code":"R38(SF)1.0001"});
        assert!(artwork(&p, label).is_none());
        let tips = ["LEFT ARROW", "RIGHT ARROW", "DOWN ARROW"].map(|a| {
            p["arrow_dir"] = Value::from(a);
            let art = artwork(&p, label).unwrap();
            let s: Vec<Shape> = serde_json::from_value(art["marks"].clone()).unwrap();
            s.last().unwrap().1[3]
        });
        assert!(tips[0][0] < 0.2 && tips[1][0] > 0.8);
        assert!(tips[2][1] < 0.12 && tips[2][0] == 0.5);
    }

    #[test]
    fn crossing_signs_follow_the_record_and_stay_inside_their_tile() {
        let plate = serde_json::json!({"code":"R1-6.0001"});
        assert!(artwork(&plate, "STOP").is_none());
        let art = artwork(&plate, "STATE LAW YIELD TO PEDS (SYM)").unwrap();
        let Some(fonts) = LetterFonts::system() else {
            return;
        };
        let mut pixels = vec![0; (CELL + 3) * SIDE * 4];
        draw(art, &fonts, [0.3048, 0.9144], &mut pixels, 1, 2).unwrap();
        let rgba = |x: usize, y: usize| &pixels[(y * SIDE + x) * 4..(y * SIDE + x + 1) * 4];
        assert_eq!(rgba(0, 4)[3], 0);
        assert_eq!(rgba(1 + CELL, 4)[3], 0);
        assert_eq!(rgba(CELL / 2, CELL + 2)[3], 0);
        assert_eq!(rgba(5, 12), [204, 223, 43, 255]);
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|p| p[0] > 160 && p[1] < 90)
                .count()
                > 120
        );
        let bilingual = artwork(
            &serde_json::json!({"code":"R62(SF).0002"}),
            "START CROSSING ONLY ON (PED SYM)SIGNAL/CHINESE SAME MESSAGE",
        )
        .unwrap();
        draw(bilingual, &fonts, [0.6096, 0.4572], &mut pixels, 1, 2).unwrap();
        assert!(pixels.chunks_exact(4).all(|p| p[0] <= 160 || p[1] >= 90));
        assert!(
            pixels
                .chunks_exact(4)
                .filter(|p| p[3] == 255 && p[0] < 80)
                .count()
                > 1100
        );
    }
}
