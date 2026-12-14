//! The leaf half of a level (moved from `mesh.rs`'s `build_forms`): the
//! cards a level draws, their scale and their geometry. `mesh.rs` grows the
//! wood and calls `leaves` with the triangles its budget leaves the leaves
//! (`budget.rs`).
//!
//! One card per stem from the skeleton, the species' card (its size times the
//! card's own and the level's leaf scale), folded along its stem at the near
//! level (two halves, `FOLD_DEG` apart, four triangles: a spray has depth seen
//! edge on), flat past it. A card's vertex colour is the crown's light at its
//! place (`crown_bake.rs`: darker inside the crown and low in it, as the ez
//! forms bake theirs), its normal bent toward the crown's outward one; its
//! side channels (`form.rs`) carry its id (`card_id`: hashed from its index in
//! the skeleton, so the same card has the same id at every level), the crown
//! bake's visibilities and its card's layer (`CardOptics::card_layer`).
//!
//! The leaf scale is the ez cook's crown search: the near level's cards are
//! kept (outer and higher first) or scaled up (to `NEAR_SCALE_CAP` of their
//! true size) until the crown's cover (`EzData::crown_cover` measure: opaque
//! card area over the crown's side silhouette) is the species' `cover`, at
//! least the rule's `minCover`; the mid and far levels keep fewer, larger
//! cards to the same cover. Cards wholly or partly under the walk's leaf
//! clearance (`street_tree_min_leaf_clearance_m`) are dropped, as the ez
//! forms prune theirs.
//!
//! (`--arbor-fit`) The near level's cards are never larger than the species'
//! true leaf (`Crown::true_leaf`, `fit::true_leaf_scale`): the level's leaf
//! scale goes no higher, and a card whose own size takes it past that is held
//! there, so the crown search fills the crown with true-size cards (a crown it
//! cannot fill at the level's budget is drawn thinner).

use super::cards::CardOptics;
use super::crown_bake;
use super::foliage::Card;
use super::form::{FormOut, LeafSide, Level};
use super::hero::ArborSpecies;
use super::skeleton::{Skeleton, V3, add, cross, dot, mul, norm, rotate, sub};
use crate::eztree::EzData;

/// A near card's fold along its stem (degrees between the halves' normals).
const FOLD_DEG: f64 = 34.0;
/// How far the crown search may scale a level's cards (times their true size).
const NEAR_SCALE_CAP: f64 = 1.5;
const MID_SCALE_CAP: f64 = 2.8;
const FAR_SCALE_CAP: f64 = 4.2;
/// The leaf normal's weights (outward, card, up) when the export has none (`EZ_CROWN_NORMAL`).
const CROWN_NORMAL: [f64; 3] = [0.5, 0.5, 0.2];

/// (`--crown-v2`) The crown v2 is built here (W1-CROWN sets this when it lands): until then
/// the switch is carried but inert, and the cook's effective flags (`cook::CookFlags::effective`)
/// leave it off, so the cook, its key and the budgets are the base's.
pub(super) const CROWN_V2_LIVE: bool = false;

/// A card's id seed: splitmix64 of its index in the skeleton's list.
pub(super) fn card_hash(index: u32) -> u64 {
    let mut z = (index as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The card id a leaf vertex carries (`form::SideChannels::card_id`, eo-render `colour.a`):
/// 0-254 (255 is wood or none, `form::NO_CARD`).
pub(super) fn card_id(hash: u64) -> u8 {
    (hash % 255) as u8
}

/// A level's cards: the triangles a card takes, how far the crown search may scale them, and
/// whether they fold along their stems.
fn level_cards(level: Level) -> (usize, f64, bool) {
    match level {
        Level::Near => (4, NEAR_SCALE_CAP, true),
        Level::Mid => (2, MID_SCALE_CAP, false),
        Level::Far => (2, FAR_SCALE_CAP, false),
    }
}

/// A variant's crown, prepared once for its three levels: its cards ranked best first (outer and
/// higher), those under the walk's leaf clearance at the near level's largest scale gone; the
/// cover the levels aim for; the walk's leaf clearance; the leaf normal's weights; (`--arbor-fit`)
/// the largest a near card may draw.
pub(super) struct Crown<'a> {
    ranked: Vec<&'a Card>,
    target: f64,
    clearance: f64,
    crown_normal: [f64; 3],
    /// (`--arbor-fit`) The most a near card's size times the level's leaf scale may be: its
    /// longest leaf the species' longest true leaf (`fit::true_leaf_scale`); None: no hold.
    true_leaf: Option<f64>,
}

impl<'a> Crown<'a> {
    pub(super) fn new(sk: &'a Skeleton, optics: &CardOptics, sp: &ArborSpecies, ez: &EzData, true_leaf: Option<f64>) -> Self {
        let crown_normal = match ez.crown_normal {
            Some(c) if ez.crown_normals_enabled => [c.outward, c.card, c.up],
            _ => CROWN_NORMAL,
        };
        let clearance = ez.street.min_leaf_clearance_m;
        let target = sp.cover.max(ez.crown_cover.min_cover);
        // the cards under the walk's leaf clearance go (at the near level's largest scale, not
        // held to the true leaf: the mid and far levels rank the same cards with the fit as without)
        let mut ranked: Vec<&Card> = sk
            .cards
            .iter()
            .filter(|c| {
                let g = card_geo(c, optics, NEAR_SCALE_CAP, true, None);
                [g.lb, g.rb, g.lt, g.rt, g.b, g.t].iter().all(|p| p[1] >= clearance)
            })
            .collect();
        ranked.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        Crown { ranked, target, clearance, crown_normal, true_leaf }
    }
}

/// What a level's leaves came to: the cards drawn, their scale after the crown search, the
/// crown's cover.
pub(super) struct Leaves {
    pub cards: usize,
    pub scale: f64,
    pub cover: f64,
}

/// A level's leaves into `out`, inside `room` triangles (what the level's budget leaves them:
/// `budget::LevelBudget::leaf_room`).
pub(super) fn leaves(out: &mut FormOut, level: Level, room: usize, crown: &Crown, sk: &Skeleton, optics: &CardOptics) -> Leaves {
    let (mut per_card, cap, mut fold) = level_cards(level);
    let compact_arbor2 = sk.leaf_light && sk.env.y1 < 7.5;
    if sk.leaf_light {
        // (`--arbor2`) the cards v2 are clumps whose leaves carry their own turn in the normal
        // map: drawn flat (two triangles, four corners each), twice as many in the near level's room
        (per_card, fold) = (2, false);
    }
    let room = room / per_card;
    // (`--arbor-fit`) the near level's cards no larger than the species' true leaf: the level's
    // scale no higher, and a card its own size takes past it held there
    let hold = if level == Level::Near { crown.true_leaf } else { None };
    let cap = hold.map_or(cap, |m| cap.min(m));
    let pool = spread(&crown.ranked, room.min(crown.ranked.len()));
    let thin_floor = if compact_arbor2 { 0.78 } else { 0.55 };
    let (chosen, scale, _) = crown_search(&pool, optics, crown.target, room, cap, level == Level::Near, hold, thin_floor);
    // the cards under the walk's leaf clearance at this level's scale go
    let clearance = crown.clearance;
    let drawn: Vec<&Card> = chosen
        .into_iter()
        .filter(|c| {
            let g = card_geo(c, optics, scale, fold, hold);
            [g.lb, g.rb, g.lt, g.rt, g.b, g.t].iter().all(|p| p[1] >= clearance)
        })
        .collect();
    let n = drawn.len();
    let cover = cover_of(&drawn, optics, scale, hold);
    emit_cards(out, &drawn, optics, scale, fold, sk, crown.crown_normal, hold);
    Leaves { cards: n, scale, cover }
}

/// A card's drawn width and height at `scale` (`hold`: the most its size times the scale may be).
fn card_wh(c: &Card, optics: &CardOptics, scale: f64, hold: Option<f64>) -> (f64, f64) {
    match hold {
        None => (optics.card_m[0] * c.size * scale, optics.card_m[1] * c.size * scale),
        Some(m) => {
            let k = (c.size * scale).min(m);
            (optics.card_m[0] * k, optics.card_m[1] * k)
        }
    }
}

/// A card's four corners and middle line, at a scale.
struct CardGeo {
    lb: V3,
    rb: V3,
    lt: V3,
    rt: V3,
    b: V3,
    t: V3,
    n_l: V3,
    n_r: V3,
}

fn card_geo(c: &Card, optics: &CardOptics, scale: f64, fold: bool, hold: Option<f64>) -> CardGeo {
    let (w, h) = card_wh(c, optics, scale, hold);
    // a scaled card keeps its middle where the true-size card's is (a far level's large cards
    // fill the crown, they do not stand out of it)
    let h0 = optics.card_m[1] * c.size;
    let side = norm(cross(c.up, c.normal));
    let half = if fold { (FOLD_DEG * 0.5).to_radians() } else { 0.0 };
    // each half turned toward the face about the stem: a shallow V open to the light
    let sl = rotate(mul(side, -1.0), c.up, half);
    let sr = rotate(side, c.up, -half);
    let b = add(c.at, mul(c.up, 0.5 * (h0 - h)));
    let t = add(b, mul(c.up, h));
    let lb = add(b, mul(sl, w * 0.5));
    let rb = add(b, mul(sr, w * 0.5));
    CardGeo { lb, rb, lt: add(lb, mul(c.up, h)), rt: add(rb, mul(c.up, h)), b, t, n_l: norm(cross(c.up, sl)), n_r: norm(cross(sr, c.up)) }
}

/// Opaque card area over the crown's side silhouette (geometry.js `crownCoverOf`), for the
/// cards `keep` at `scale` (`hold`: `card_wh`'s).
fn cover_of(cards: &[&Card], optics: &CardOptics, scale: f64, hold: Option<f64>) -> f64 {
    if cards.is_empty() {
        return 0.0;
    }
    let mut area = 0.0;
    let (mut y0, mut y1, mut reach) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for c in cards {
        let (w, h) = card_wh(c, optics, scale, hold);
        area += w * h;
        let g = card_geo(c, optics, scale, false, hold);
        for p in [g.lb, g.rb, g.lt, g.rt] {
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
            reach = reach.max(p[0].hypot(p[2]));
        }
    }
    let silhouette = std::f64::consts::PI * reach * (y1 - y0).max(1e-3) / 2.0;
    area * optics.opaque_fraction / silhouette.max(1e-6)
}

/// The crown search for one level: of the cards ranked best first, how many to keep and at what
/// scale to reach `target` (keep at most `max_cards`; scale at most `cap`). When thinning a dense
/// near pool, spreads evenly across the ranked list so inner and lower crown fill stays cohesive.
/// `hold`: `card_wh`'s.
#[allow(clippy::too_many_arguments)]
fn crown_search<'a>(ranked: &[&'a Card], optics: &CardOptics, target: f64, max_cards: usize, cap: f64, thin: bool, hold: Option<f64>, thin_floor: f64) -> (Vec<&'a Card>, f64, f64) {
    let n0 = ranked.len().min(max_cards).max(1.min(ranked.len()));
    let mut chosen = if n0 < ranked.len() { spread(ranked, n0) } else { ranked[..n0].to_vec() };
    let mut scale = 1.0;
    let mut cover = cover_of(&chosen, optics, scale, hold);
    if thin && cover > target * 1.08 && chosen.len() > 1 {
        // Too dense: keep a representative subset spread across both outer and inner crown
        // rather than slicing off the inner/lower half, respecting `thin_floor`.
        let floor = (chosen.len() as f64 * thin_floor) as usize;
        let want = ((chosen.len() as f64 * target / cover).ceil() as usize).max(floor).max(1);
        if want < chosen.len() {
            chosen = spread(&chosen, want);
            cover = cover_of(&chosen, optics, scale, hold);
        }
    }
    let mut pass = 0;
    while pass < 6 && cover < target && scale < cap {
        let step = (target / cover.max(1e-3)).sqrt() * 1.02;
        scale = ((scale * step).min(cap) * 1000.0).round() / 1000.0;
        cover = cover_of(&chosen, optics, scale, hold);
        pass += 1;
    }
    (chosen, scale, cover)
}

/// The cards drawn at a level, evenly spread through the ranked list (so a level with fewer
/// cards still fills the crown, not only its best-ranked side).
fn spread<'a>(ranked: &[&'a Card], n: usize) -> Vec<&'a Card> {
    if n >= ranked.len() {
        return ranked.to_vec();
    }
    (0..n).map(|i| ranked[(i as f64 * ranked.len() as f64 / n as f64) as usize]).collect()
}

#[allow(clippy::too_many_arguments)]
fn emit_cards(out: &mut FormOut, cards: &[&Card], optics: &CardOptics, scale: f64, fold: bool, sk: &Skeleton, crown_normal: [f64; 3], hold: Option<f64>) {
    let env = &sk.env;
    let geos: Vec<CardGeo> = cards.iter().map(|c| card_geo(c, optics, scale, fold, hold)).collect();
    // the crown's light at each card (crown_bake.rs), at its middle
    let mids: Vec<V3> = geos.iter().map(|g| add(g.b, mul(sub(g.t, g.b), 0.5))).collect();
    let light = if sk.leaf_light {
        let size = |c: &Card| match hold {
            None => scale * c.size,
            Some(m) => (scale * c.size).min(m),
        };
        let areas: Vec<f64> = cards.iter().map(|c| optics.card_m[0] * optics.card_m[1] * optics.opaque_fraction * size(c).powi(2)).collect();
        crown_bake::from_leaves(&mids, &areas)
    } else {
        crown_bake::light(env, cards, &mids)
    };
    for (k, c) in cards.iter().enumerate() {
        let (g, mid, l) = (&geos[k], mids[k], &light[k]);
        // the card drawn for its group (`CardOptics::pick`, seeded by the card's own id) and its
        // part of the species' tile
        let hash = card_hash(c.index);
        let pick = optics.pick(c.card as usize, hash);
        let uv = optics.card_uv(pick);
        let (u0, u1, v0, v1) = (uv[0], uv[2], uv[1], uv[3]);
        let col = sk.leaf_tint.map(|t| (l.tone * t).min(1.0));
        let side = LeafSide { card_id: card_id(hash), vis_sky: l.vis_sky, vis_ground: l.vis_ground, crown_n: l.crown_n, layer: optics.card_layer(pick) };
        // (bent toward its own clump's outside where the light is baked from the leaves)
        let out_n = if l.crown_n != [0.0; 3] { l.crown_n.map(|v| v as f64) } else { env.outward(mid) };
        let bend = |face: V3| -> V3 {
            let s = if dot(face, out_n) < 0.0 { -1.0 } else { 1.0 };
            norm(add(add(mul(out_n, crown_normal[0]), mul(face, s * crown_normal[1])), [0.0, crown_normal[2], 0.0]))
        };
        let base = out.m.positions.len() as u32;
        if fold {
            let (nl, nr) = (bend(g.n_l), bend(g.n_r));
            let nm = norm(add(nl, nr));
            out.leaf(g.lb, nl, [u0, v0], col, &side); // 0
            out.leaf(g.b, nm, [(u0 + u1) * 0.5, v0], col, &side); // 1
            out.leaf(g.t, nm, [(u0 + u1) * 0.5, v1], col, &side); // 2
            out.leaf(g.lt, nl, [u0, v1], col, &side); // 3
            out.leaf(g.rb, nr, [u1, v0], col, &side); // 4
            out.leaf(g.rt, nr, [u1, v1], col, &side); // 5
            // counter-clockwise seen from the face (the leaves' upper side)
            out.m.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3, base + 1, base + 4, base + 5, base + 1, base + 5, base + 2]);
        } else {
            let n = bend(c.normal);
            out.leaf(g.lb, n, [u0, v0], col, &side);
            out.leaf(g.rb, n, [u1, v0], col, &side);
            out.leaf(g.rt, n, [u1, v1], col, &side);
            out.leaf(g.lt, n, [u0, v1], col, &side);
            out.m.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}
