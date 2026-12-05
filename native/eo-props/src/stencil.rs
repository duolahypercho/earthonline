//! (`--garage-bays`) Words painted on a floor through a stencil: the letters of the sign art's
//! Overpass Bold (the US highway alphabet's open-licence face, `sign_atlas::art`), each counter
//! (the hole in an A, B, D, O, P, R, 0, 4, 6, 8, 9) bridged as a cut stencil bridges it, so every
//! piece of paint is one outline without a hole: a kit prism's top (eo-kit parts carry no holes).
//!
//! The words are drawn to a fine bitmap (`PX_PER_CAP` rows a cap), each enclosed counter is cut
//! by a vertical bridge through its middle out to the paper above and below it, and each piece's
//! edge is traced round its pixels and straightened (collinear runs merged, then Douglas-Peucker
//! within `SIMPLIFY_PX`). The bridge's width is a share of the cap height (`BRIDGE_SHARE`,
//! INFERRED from stencils' look: about 1/2 in on a 12 in letter).

use crate::sign_atlas::art::{cap_height_em, glyph_path, root, Manifest};
use ab_glyph::FontVec;
use std::sync::OnceLock;
use tiny_skia::{FillRule, Paint, Pixmap, Transform};

/// The bitmap's rows a cap height: about 2.5 mm a pixel on a 12 in letter.
pub const PX_PER_CAP: f64 = 120.0;
/// A bridge's width over the cap height (INFERRED: a cut stencil's 1/2 in on 12 in letters).
pub const BRIDGE_SHARE: f64 = 0.045;
/// How far a straightened edge may leave the traced pixels' edge, pixels: one pixel's stair
/// steps go (2.5 mm on a 12 in letter, under a brush's edge) and a word stays a few hundred
/// triangles, not thousands.
pub const SIMPLIFY_PX: f64 = 1.0;

/// Overpass Bold from the sign art's folder, read alone and checked against the manifest's
/// SHA-256 (None without the folder or on a mismatch: no words).
pub fn bold_face() -> Option<&'static FontVec> {
    static F: OnceLock<Option<FontVec>> = OnceLock::new();
    F.get_or_init(|| {
        let man = Manifest::get();
        let id = man.raw["fonts"]["bold"].as_str()?;
        let file = man.file(id)?;
        let bytes = std::fs::read(root()?.join(&file.path)).ok()?;
        if crate::data::sha256_hex(&bytes) != file.sha256 {
            eprintln!("stencil: {} fails its SHA-256; no stencilled words", file.path);
            return None;
        }
        FontVec::try_from_vec(bytes).ok()
    })
    .as_ref()
}

/// The pieces of paint of `text` stencilled with letters `cap` metres high (outlines in metres:
/// x along the text from its left, y up from its baseline, counter-clockwise), and the text's
/// width. Empty for nothing to draw.
pub fn stencil(font: &FontVec, text: &str, cap: f64) -> (Vec<Vec<[f64; 2]>>, f64) {
    let em = PX_PER_CAP / cap_height_em(font);
    let Some(path) = glyph_path(font, text, em) else { return (vec![], 0.0) };
    let b = path.bounds();
    let pad = 4.0;
    let (w, h) = ((b.width() as f64 + 2.0 * pad).ceil() as u32, (b.height() as f64 + 2.0 * pad).ceil() as u32);
    let Some(mut pix) = Pixmap::new(w.max(1), h.max(1)) else { return (vec![], 0.0) };
    let mut paint = Paint::default();
    paint.set_color_rgba8(255, 255, 255, 255);
    paint.anti_alias = false;
    let (ox, oy) = (pad as f32 - b.left(), pad as f32 - b.top());
    pix.fill_path(&path, &paint, FillRule::Winding, Transform::from_translate(ox, oy), None);
    let (w, h) = (w as usize, h as usize);
    let mut ink: Vec<bool> = pix.data().chunks_exact(4).map(|p| p[3] > 127).collect();
    let bridge = ((BRIDGE_SHARE * PX_PER_CAP).round() as usize).max(2);
    for _ in 0..4 {
        let holes = counters(&ink, w, h);
        if holes.is_empty() {
            break;
        }
        for hole in holes {
            cut_bridge(&mut ink, w, h, &hole, bridge);
        }
    }
    // pixel (x, y) -> metres: x from the ink's left, y up from the baseline (path y 0)
    let m = cap / PX_PER_CAP;
    let (x0, base) = (pad, oy as f64);
    let to_m = |p: [f64; 2]| [(p[0] - x0) * m, (base - p[1]) * m];
    let mut out = vec![];
    for comp in components(&ink, w, h) {
        if comp.len() < 4 {
            continue;
        }
        let ring = trace(&comp, w);
        let ring = simplify(&ring, SIMPLIFY_PX);
        if ring.len() >= 3 {
            // traced clockwise on the page (y down), still clockwise once y is up: reversed
            out.push(ring.into_iter().rev().map(to_m).collect());
        }
    }
    (out, b.width() as f64 * m)
}

/// Each enclosed counter: the paper's pixels that cannot reach the bitmap's edge (4-connected).
fn counters(ink: &[bool], w: usize, h: usize) -> Vec<Vec<usize>> {
    let mut outside = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1])).filter(|&i| !ink[i]).collect();
    for &i in &stack {
        outside[i] = true;
    }
    while let Some(i) = stack.pop() {
        for j in neighbours(i, w, h) {
            if !ink[j] && !outside[j] {
                outside[j] = true;
                stack.push(j);
            }
        }
    }
    let mut seen = outside;
    let mut out = vec![];
    for i in 0..w * h {
        if ink[i] || seen[i] {
            continue;
        }
        let mut comp = vec![i];
        seen[i] = true;
        let mut k = 0;
        while k < comp.len() {
            for j in neighbours(comp[k], w, h) {
                if !ink[j] && !seen[j] {
                    seen[j] = true;
                    comp.push(j);
                }
            }
            k += 1;
        }
        out.push(comp);
    }
    out
}

/// Cuts a vertical bridge `bw` pixels wide through a counter's middle: in each of its columns the
/// ink from the counter up to the paper above it and down to the paper below it is cleared.
fn cut_bridge(ink: &mut [bool], w: usize, h: usize, hole: &[usize], bw: usize) {
    let (mut x0, mut x1) = (usize::MAX, 0);
    for &i in hole {
        x0 = x0.min(i % w);
        x1 = x1.max(i % w);
    }
    let cx = (x0 + x1) / 2;
    let left = cx.saturating_sub(bw / 2);
    for x in left..(left + bw).min(w) {
        let rows: Vec<usize> = hole.iter().filter(|&&i| i % w == x).map(|&i| i / w).collect();
        let (Some(&top), Some(&bottom)) = (rows.iter().min(), rows.iter().max()) else { continue };
        let mut y = top;
        while y > 0 && ink[(y - 1) * w + x] {
            y -= 1;
            ink[y * w + x] = false;
        }
        let mut y = bottom;
        while y + 1 < h && ink[(y + 1) * w + x] {
            y += 1;
            ink[y * w + x] = false;
        }
    }
}

fn neighbours(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten()
}

/// The ink's 4-connected pieces, each a set of pixel indices.
fn components(ink: &[bool], w: usize, h: usize) -> Vec<std::collections::HashSet<usize>> {
    let mut seen = vec![false; w * h];
    let mut out = vec![];
    for i in 0..w * h {
        if !ink[i] || seen[i] {
            continue;
        }
        let mut comp = vec![i];
        seen[i] = true;
        let mut k = 0;
        while k < comp.len() {
            for j in neighbours(comp[k], w, h) {
                if ink[j] && !seen[j] {
                    seen[j] = true;
                    comp.push(j);
                }
            }
            k += 1;
        }
        out.push(comp.into_iter().collect());
    }
    out
}

/// The outline of a piece without holes, along its pixels' outer edges (corners at whole pixel
/// coordinates, y down), the piece kept on the walker's right; at a corner two pieces' pixels
/// share diagonally the walk turns to stay in this piece.
fn trace(comp: &std::collections::HashSet<usize>, w: usize) -> Vec<[f64; 2]> {
    let has = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w && comp.contains(&(y as usize * w + x as usize));
    // the top-left pixel: its top edge is on the outline, walked left to right
    let start = *comp.iter().min_by_key(|&&i| (i / w, i % w)).unwrap();
    let (sx, sy) = ((start % w) as i64, (start / w) as i64);
    let (mut x, mut y, mut dir) = (sx, sy, 0u8); // at corner (x, y) heading +x (0 +x, 1 +y, 2 -x, 3 -y)
    let mut out = vec![[x as f64, y as f64]];
    for _ in 0..4 * comp.len() + 8 {
        // the pixels ahead-left and ahead-right of the edge from (x, y) in `dir`
        let (l, r) = match dir {
            0 => (has(x, y - 1), has(x, y)),
            1 => (has(x, y), has(x - 1, y)),
            2 => (has(x - 1, y), has(x - 1, y - 1)),
            _ => (has(x - 1, y - 1), has(x, y - 1)),
        };
        // keep the piece on the right: turn right when the right is paper, left when ahead-left is ink
        dir = if !r { (dir + 1) % 4 } else if l { (dir + 3) % 4 } else { dir };
        if !r || l {
            continue;
        }
        match dir {
            0 => x += 1,
            1 => y += 1,
            2 => x -= 1,
            _ => y -= 1,
        }
        if (x, y) == (sx, sy) {
            break;
        }
        out.push([x as f64, y as f64]);
    }
    out
}

/// Straightens a traced outline: drops corners on a straight run, then Douglas-Peucker within
/// `eps` pixels (closed: split at the two farthest-apart corners).
fn simplify(ring: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    let n = ring.len();
    if n < 4 {
        return ring.to_vec();
    }
    let mut kept: Vec<[f64; 2]> = vec![];
    for i in 0..n {
        let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if cross.abs() > 1e-9 {
            kept.push(b);
        }
    }
    if kept.len() < 4 {
        return kept;
    }
    let far = (1..kept.len()).max_by(|&i, &j| {
        let d = |k: usize| (kept[k][0] - kept[0][0]).hypot(kept[k][1] - kept[0][1]);
        d(i).total_cmp(&d(j))
    });
    let far = far.unwrap_or(kept.len() / 2);
    let mut a: Vec<[f64; 2]> = kept[..=far].to_vec();
    let mut b: Vec<[f64; 2]> = kept[far..].to_vec();
    b.push(kept[0]);
    a = dp(&a, eps);
    b = dp(&b, eps);
    a.pop();
    b.pop();
    a.extend(b);
    a
}

fn dp(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let (a, b) = (pts[0], pts[pts.len() - 1]);
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l = dx.hypot(dy).max(1e-12);
    let (mut worst, mut at) = (0.0, 0);
    for (i, p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / l;
        if d > worst {
            worst = d;
            at = i;
        }
    }
    if worst <= eps {
        return vec![a, b];
    }
    let mut left = dp(&pts[..=at], eps);
    left.pop();
    left.extend(dp(&pts[at..], eps));
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the sign art's face: RESERVED and CAR SHARE stencilled 12 in high come out as
    /// hole-free pieces (every counter bridged: more pieces than letters with counters), each a
    /// simple outline counter-clockwise, within the text's box, the paint's area a fair share of it.
    #[test]
    fn the_words_come_out_as_bridged_pieces() {
        let Some(font) = bold_face() else {
            eprintln!("no sign art: skipped");
            return;
        };
        let cap = 0.3048;
        for (text, letters, bridged) in [("RESERVED", 8, 3), ("CAR SHARE", 8, 3)] {
            let (pieces, width) = stencil(font, text, cap);
            assert!(pieces.len() >= letters + bridged, "{text}: {} pieces", pieces.len());
            assert!(width > 4.0 * cap && width < 9.0 * cap, "{text}: {width:.2} m wide");
            let mut paint = 0.0;
            for p in &pieces {
                let area: f64 = (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum::<f64>() / 2.0;
                assert!(area > 0.0, "{text}: a piece clockwise");
                paint += area;
                for q in p {
                    assert!(q[0] >= -0.01 && q[0] <= width + 0.01 && q[1] >= -0.02 && q[1] <= cap * 1.02, "{text}: {q:?} outside");
                }
                // simple: no two edges cross
                let n = p.len();
                for i in 0..n {
                    for j in i + 2..n {
                        if (i == 0 && j == n - 1) || n < 4 {
                            continue;
                        }
                        let (a, b, c, d) = (p[i], p[(i + 1) % n], p[j], p[(j + 1) % n]);
                        let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
                        let cross = o(a, b, c) * o(a, b, d) < 0.0 && o(c, d, a) * o(c, d, b) < 0.0;
                        assert!(!cross, "{text}: a piece crosses itself");
                    }
                }
            }
            let share = paint / (width * cap);
            let triangles: usize = pieces.iter().map(|p| p.len() - 2).sum();
            eprintln!("{text}: {} pieces, {triangles} triangles, {width:.2} m wide, paint {share:.2} of its box", pieces.len());
            assert!(triangles < 40 * letters, "{text}: {triangles} triangles");
            assert!(share > 0.2 && share < 0.8, "{text}: paint {share:.2} of its box");
        }
    }
}
