//! Text contrast by WCAG 2.2 (SC 1.4.3, "Contrast (Minimum)", and its definitions of relative
//! luminance and contrast ratio, https://www.w3.org/TR/WCAG22/): the derivation of the play
//! HUD's halo (`PLAY_TEXT_HALO`) and the measurement of a frame the window drew
//! (`measure_text`, eo-app's `play-counters.json`).

/// SC 1.4.3: text below 18 pt (24 px), or 14 pt bold, needs 4.5:1. The HUD's clock and street
/// line are smaller than that.
pub const WCAG_TEXT_MIN: f64 = 4.5;

/// An sRGB channel (0..255) in linear light (WCAG 2.2's definition, IEC 61966-2-1).
pub fn linear(c: u8) -> f64 {
    let c = f64::from(c) / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// WCAG 2.2's relative luminance of an sRGB colour.
pub fn relative_luminance([r, g, b]: [u8; 3]) -> f64 {
    0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
}

/// WCAG 2.2's contrast ratio of two relative luminances.
pub fn ratio(a: f64, b: f64) -> f64 {
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// The palest surround that keeps text of luminance `text` at `min`:1 (light text on dark).
pub fn max_surround(text: f64, min: f64) -> f64 {
    (text + 0.05) / min - 0.05
}

/// Luminance of the SDR preview written next to an HDR still. Above
/// three quarters of SDR white the curve rolls smoothly toward white.
pub fn preview_luminance(y: f32) -> f32 {
    let excess = (y - 0.75).max(0.0);
    y.min(0.75) + excess / (1.0 + 4.0 * excess)
}

/// The standard normal's cumulative distribution, 0.5 erfc(-x / sqrt 2), with the same
/// Abramowitz and Stegun 7.1.26 erfc the UI shader uses (ui.wgsl `erfc_approx`).
pub fn gauss_cdf(x: f64) -> f64 {
    let erfc = |z: f64| {
        let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
        let y = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429)))) * (-z * z).exp();
        if z >= 0.0 { y } else { 2.0 - y }
    };
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// A line of light text measured in a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextContrast {
    /// Glyph core pixels, and the background pixels next to the ink.
    pub glyph_px: usize,
    pub ring_px: usize,
    /// Pixels too pale to keep 4.5:1 against the glyphs (`max_surround`): inside the line box
    /// (the ink, anti-aliased edges included) and in the margin round it (`MARGIN_PX`), where
    /// no ink is drawn: there they are background that fails, a halo too small or missing.
    pub pale_in_box: usize,
    pub pale_in_margin: usize,
    /// The glyph cores' median luminance; the background's median and 90th percentile.
    pub glyph: f64,
    pub ring_median: f64,
    pub ring_p90: f64,
}

/// The margin round the line box that is searched for pale background, pixels.
pub const MARGIN_PX: usize = 4;

impl TextContrast {
    /// The ratio of the glyphs to the pale side of the background next to the ink.
    pub fn ratio_p90(&self) -> f64 {
        ratio(self.glyph, self.ring_p90)
    }
    pub fn ratio_median(&self) -> f64 {
        ratio(self.glyph, self.ring_median)
    }
    /// The verdict: the ring keeps `min`:1 at its pale side and no pale pixel is in the margin.
    pub fn passes(&self, min: f64) -> bool {
        self.ratio_p90() >= min && self.pale_in_margin == 0
    }
}

/// Measures light text in an RGBA8 frame (`w` x `h`, rows packed) whose line box is
/// `[x, y, w, h]` (pixels, e.g. `HudReadout::clock_box`).
///
/// - The glyph's luminance: the median of its cores, the box's pixels at least 0.98 of its
///   96th percentile.
/// - Ink: every pixel of the box too pale to keep 4.5:1 against that (`max_surround`), the
///   anti-aliased strokes included (a thin stroke never reaches the core's luminance).
/// - The background next to the text: the ring 2 and 3 px from the ink, in the box and its
///   margin.
/// - A leak: any pixel of the margin (`MARGIN_PX` round the box, where no ink is drawn) too pale.
///
/// None if the box is off the frame or holds no glyph.
pub fn measure_text(rgba: &[u8], w: usize, h: usize, line_box: [f32; 4]) -> Option<TextContrast> {
    let x0 = line_box[0].floor().max(0.0) as usize;
    let y0 = line_box[1].floor().max(0.0) as usize;
    let x1 = ((line_box[0] + line_box[2]).ceil() as usize).min(w);
    let y1 = ((line_box[1] + line_box[3]).ceil() as usize).min(h);
    if x1 <= x0 || y1 <= y0 || rgba.len() < w * h * 4 {
        return None;
    }
    let lum = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        relative_luminance([rgba[i], rgba[i + 1], rgba[i + 2]])
    };
    let q = |a: &[f64], f: f64| a[((a.len() as f64 * f) as usize).min(a.len() - 1)];
    let mut in_box: Vec<f64> = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| lum(x, y)).collect();
    in_box.sort_by(f64::total_cmp);
    let core_thr = q(&in_box, 0.96) * 0.98;
    let mut cores: Vec<f64> = in_box.iter().copied().filter(|l| *l >= core_thr).collect();
    cores.sort_by(f64::total_cmp);
    let glyph = q(&cores, 0.5);
    let pale = max_surround(glyph, WCAG_TEXT_MIN);
    let m = MARGIN_PX;
    let (mx0, my0, mx1, my1) = (x0.saturating_sub(m), y0.saturating_sub(m), (x1 + m).min(w), (y1 + m).min(h));
    let (mw, mh) = (mx1 - mx0, my1 - my0);
    let inside = |x: usize, y: usize| x >= x0 && x < x1 && y >= y0 && y < y1;
    let (mut pale_in_box, mut pale_in_margin) = (0, 0);
    let mut dist = vec![u8::MAX; mw * mh];
    for y in my0..my1 {
        for x in mx0..mx1 {
            if lum(x, y) > pale {
                if inside(x, y) {
                    pale_in_box += 1;
                    dist[(y - my0) * mw + (x - mx0)] = 0;
                } else {
                    pale_in_margin += 1;
                }
            }
        }
    }
    // Manhattan distance to the nearest ink pixel, up to 3
    for d in 0..3u8 {
        let prev = dist.clone();
        for y in 0..mh {
            for x in 0..mw {
                if prev[y * mw + x] != u8::MAX {
                    continue;
                }
                let near = (x > 0 && prev[y * mw + x - 1] == d)
                    || (x + 1 < mw && prev[y * mw + x + 1] == d)
                    || (y > 0 && prev[(y - 1) * mw + x] == d)
                    || (y + 1 < mh && prev[(y + 1) * mw + x] == d);
                if near {
                    dist[y * mw + x] = d + 1;
                }
            }
        }
    }
    let mut ring: Vec<f64> = (0..mh)
        .flat_map(|y| (0..mw).map(move |x| (x, y)))
        .filter(|(x, y)| matches!(dist[y * mw + x], 2 | 3))
        .map(|(x, y)| lum(mx0 + x, my0 + y))
        .collect();
    if cores.is_empty() || ring.is_empty() {
        return None;
    }
    ring.sort_by(f64::total_cmp);
    Some(TextContrast {
        glyph_px: cores.len(), ring_px: ring.len(), pale_in_box, pale_in_margin,
        glyph, ring_median: q(&ring, 0.5), ring_p90: q(&ring, 0.9),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG's own end points, and the normal CDF the halo's coverage uses.
    #[test]
    fn the_wcag_numbers_and_the_normal_cdf() {
        assert!((ratio(1.0, 0.0) - 21.0).abs() < 1e-12);
        assert!((ratio(relative_luminance([255; 3]), relative_luminance([0; 3])) - 21.0).abs() < 1e-12);
        assert!((ratio(1.0, max_surround(1.0, 4.5)) - 4.5).abs() < 1e-12);
        assert!((gauss_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((gauss_cdf(2.5) - 0.99379).abs() < 1e-4);
        assert!((gauss_cdf(-1.0) - 0.15866).abs() < 1e-4);
    }

    /// Bars with dim anti-aliased strokes on a dark patch pass (the strokes are ink, not
    /// background); the same on the pale field fail; a dark patch that stops 1 px out of the line
    /// box leaves pale pixels in the margin and fails.
    #[test]
    fn measure_text_reads_the_ink_against_its_background() {
        let (w, h) = (40usize, 24usize);
        let frame = |bg: u8, patch: u8, patch_pad: usize| {
            let mut px = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let in_line = (10..30).contains(&x) && (8..16).contains(&y);
                    let core = in_line && x % 4 == 0;
                    let stroke = in_line && x % 4 == 1; // a thin anti-aliased stroke
                    let near = (10 - patch_pad..30 + patch_pad).contains(&x) && (8 - patch_pad..16 + patch_pad).contains(&y);
                    let v = if core { 255 } else if stroke { 150 } else if near { patch } else { bg };
                    px[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[v, v, v, 255]);
                }
            }
            px
        };
        let lb = [10.0, 8.0, 20.0, 8.0];
        let dark = measure_text(&frame(230, 0, 8), w, h, lb).unwrap();
        assert!(dark.passes(WCAG_TEXT_MIN) && dark.ratio_p90() > 20.0 && dark.pale_in_margin == 0, "{dark:?}");
        let pale = measure_text(&frame(230, 230, 8), w, h, lb).unwrap();
        assert!(!pale.passes(WCAG_TEXT_MIN), "{pale:?}");
        let tight = measure_text(&frame(230, 0, 1), w, h, lb).unwrap();
        assert!(!tight.passes(WCAG_TEXT_MIN) && tight.pale_in_margin > 0, "{tight:?}");
        assert!(measure_text(&frame(0, 0, 0), w, h, [100.0, 0.0, 5.0, 5.0]).is_none());
    }
}
