//! The crown's light at each card (moved from `mesh.rs`'s `emit_cards`):
//! what a leaf inside the crown still sees of the sky and the ground.
//!
//! Its channels (spec 5.5, fixed by V0): `tone` goes into the vertex colour
//! as tint x tone in the legacy range [0.4, 1] (the regular props path reads
//! the colour as albedo; the leaf pipeline reads the tone as the crown's light,
//! props_leaf_pbr.wgsl); `vis_sky` into the vertex normal's w (snorm8, 1-127;
//! 0 = no bake, the leaf shader falls back to the tone); `vis_ground` and the
//! bent crown normal `crown_n` into the form's side channels (`form.rs`).
//!
//! Today's light is a heuristic, verbatim: darker inside the crown and low in
//! it, as the ez forms bake theirs. No bake: `vis_sky` and `vis_ground` 0, no
//! bent normal. The bake through the tree's own leaf-area grid is `--crown-bake`
//! (W1-CROWN), until then carried and inert (`LIVE`).

use super::foliage::Card;
use super::skeleton::{Envelope, V3};

/// (`--crown-bake`) The crown light is baked here (W1-CROWN sets this when it lands): until then
/// the switch is carried but inert (`cook::CookFlags::effective`).
pub(super) const LIVE: bool = false;

/// One card's light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CardLight {
    /// The crown's light at the card, 0.4 deep in the crown to 1 on its shell.
    pub tone: f64,
    /// The share of the sky and of the ground the card sees, quantised 1-127 (0: no bake).
    pub vis_sky: u8,
    pub vis_ground: u8,
    /// The bent crown normal (zero: none).
    pub crown_n: [f32; 3],
}

/// The light at each of a level's cards, `mids` their middles (in the cards' order).
pub(super) fn light(env: &Envelope, cards: &[&Card], mids: &[V3]) -> Vec<CardLight> {
    cards.iter().zip(mids).map(|(c, &mid)| CardLight { tone: tone(env, c, mid), vis_sky: 0, vis_ground: 0, crown_n: [0.0; 3] }).collect()
}

/// The crown's light at a card: darker inside the crown and low in it.
fn tone(env: &Envelope, c: &Card, mid: V3) -> f64 {
    let hy = 0.5 * (env.y1 - env.y0);
    let yc = env.y0 + hy;
    let dy = ((mid[1] - yc) / hy.max(1e-3)).clamp(-1.0, 1.0);
    (0.5 + 0.48 * c.rho.min(1.0) + 0.1 * dy + 0.05 * c.jitter).clamp(0.4, 1.0)
}

/// (`--arbor2`) The crown's light at each of a level's cards from the crown's own leaves: their
/// area (`areas`, m^2 each, at the level's scale) splatted into a leaf area density on a grid, then
/// from each card's middle the sky it still sees through the others (Beer-Lambert,
/// T = exp(-G * sum of LAD * ds) with G 0.5 for leaves facing every way; Monsi and Saeki 1953),
/// over 16 cosine-weighted directions of the upper hemisphere. `tone` is that visibility mapped
/// onto today's tones (`TONE_FLOOR` + `TONE_SPAN` x vis, at most 1), so a clump's exposed cards stand
/// brighter and the crown's depths and a clump's underside darker, in the range the leaf shader's
/// occlusion and sun-in-crown were set against (props_leaf_pbr.wgsl); `crown_n` is the direction out of the
/// surrounding foliage (down the density's gradient, toward the sky it sees), so a card is shaded
/// as part of its own clump rather than of one smooth shell. No `vis_sky` (the shaders read none).
/// The grown crowns' tone at no sky seen, and its rise to a card that sees all of it. Mapped
/// straight (0.4 + 0.6 vis), the grown crowns' tone came to a mean of 0.56-0.61 (their cards see
/// 0.25-0.34 of the sky on average, a tenth of them under 0.09), against today's 0.86-0.91, and the
/// shader reads the tone twice (the ambient's occlusion and the sun inside the crown), so the
/// leaves drew 30-43 % darker in the play look. Matched to today's forms instead (their tone's mean
/// and its 10th-90th percentile spread, `tests_arbor2::tone_probe`), the shading keeps the order of
/// the crown's own visibility. Physically the floor is the light the crown's own lit leaves pass on
/// to a card that sees no sky, which a sky-only visibility leaves out.
pub(super) const TONE_FLOOR: f64 = 0.77;
pub(super) const TONE_SPAN: f64 = 0.36;

pub(super) fn from_leaves(mids: &[V3], areas: &[f64]) -> Vec<CardLight> {
    use std::collections::HashMap;
    const CELL: f64 = 0.45;
    const G: f64 = 0.5;
    let key = |p: V3| ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32, (p[2] / CELL).floor() as i32);
    let mut lad: HashMap<(i32, i32, i32), f64> = HashMap::new();
    let vol = CELL * CELL * CELL;
    for (p, a) in mids.iter().zip(areas) {
        // trilinear splat, so the density is smooth across cells
        let f = [p[0] / CELL - 0.5, p[1] / CELL - 0.5, p[2] / CELL - 0.5];
        let b = [f[0].floor(), f[1].floor(), f[2].floor()];
        let t = [f[0] - b[0], f[1] - b[1], f[2] - b[2]];
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let w = (if dx == 1 { t[0] } else { 1.0 - t[0] }) * (if dy == 1 { t[1] } else { 1.0 - t[1] }) * (if dz == 1 { t[2] } else { 1.0 - t[2] });
                    *lad.entry((b[0] as i32 + dx, b[1] as i32 + dy, b[2] as i32 + dz)).or_default() += w * a / vol;
                }
            }
        }
    }
    let at = |p: V3| lad.get(&key(p)).copied().unwrap_or(0.0);
    // 16 directions, cosine-weighted over the upper hemisphere (a Fibonacci spiral)
    let dirs: Vec<V3> = (0..16)
        .map(|i| {
            let u = (i as f64 + 0.5) / 16.0;
            let r = u.sqrt();
            let phi = i as f64 * 2.399_963_229_728_653;
            [r * phi.cos(), (1.0 - u).sqrt(), r * phi.sin()]
        })
        .collect();
    let step = 0.7 * CELL;
    mids.iter()
        .map(|&m| {
            let mut vis = 0.0;
            for d in &dirs {
                let mut tau = 0.0;
                let mut s = 0.6 * CELL;
                while s < 9.0 && tau < 6.0 {
                    let q = [m[0] + d[0] * s, m[1] + d[1] * s, m[2] + d[2] * s];
                    tau += G * at(q) * step;
                    s += step;
                }
                vis += (-tau).exp();
            }
            vis /= dirs.len() as f64;
            // out of the foliage: down the density's gradient, toward the sky
            let h = CELL;
            let g = [at([m[0] + h, m[1], m[2]]) - at([m[0] - h, m[1], m[2]]), at([m[0], m[1] + h, m[2]]) - at([m[0], m[1] - h, m[2]]), at([m[0], m[1], m[2] + h]) - at([m[0], m[1], m[2] - h])];
            let gl = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let n = if gl > 1e-6 { [-g[0] / gl, -g[1] / gl + 0.35, -g[2] / gl] } else { [0.0, 1.0, 0.0] };
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
            CardLight { tone: (TONE_FLOOR + TONE_SPAN * vis).min(1.0), vis_sky: 0, vis_ground: 0, crown_n: [(n[0] / nl) as f32, (n[1] / nl) as f32, (n[2] / nl) as f32] }
        })
        .collect()
}
