//! (`--measured-leaves`) One rule for every survey species and every level:
//! a blade is as long as the species' own, and the crown carries the leaf area
//! measured on city trees of its kind. The outer crown is drawn leaf by leaf,
//! the inner share as fewer spray cards. Same shoots, wood rule and colour at
//! each level, so the crown neither thins nor changes colour when they switch.
//!
//! `TABLE` (measured_table.rs, written by scripts/vegetation/
//! build-measured-leaves.py, which holds the rules and every source) is one row
//! a survey model: [species row, blade length mm (0: unknown), scale x1000,
//! leaf area index x100]:
//! - blade length: the middle of a published leaf (compound: leaflet) length.
//!   Known for 95 of the 306 rows, 68 of them from the script's own list; the
//!   other 211 use the kind's guess, `FALLBACK_CM`;
//! - leaf area index: the median of the measured trees of the species near its
//!   median San Francisco trunk (73 rows, at least 8 trees each), else the leaf
//!   area and crown equations of the USDA Urban Tree Database (RDS-2016-0005);
//! - scale: how much the instance enlarges the 6 m x 10 m model, (2 D/6 + H/10)/3.
//!
//! The model is built at 6 m across, so a model leaf is the species' length over
//! the scale, and the model's leaf area is the index times its own ground circle.
//! An index outside `LAI` (a few rare names matched to a poor record) is held to
//! it. Colour is the species' albedo alone, varied by shoot and by leaf; no
//! position in the crown darkens a leaf (crown shade is the lighting's to add).
use super::*;
use crate::survey_models::leaf_shapes;

#[path = "measured_table.rs"]
mod measured_table;
use measured_table::TABLE;
/// The index held to the range the city records mostly span.
const LAI: (f32, f32) = (1.0, 6.0);
/// (`--full-crowns`) No crown holds less than this, the least with which every shape fills its
/// outline as city trees do: 0.83 on average, 0.76 for the light class (McPherson et al. 2018,
/// 11,024 US street trees photographed from the side). Some rows' index comes from a few trees
/// of a dry coast: with Brisbane box's 1.31 the sky showed through a crown that is closed in
/// every photo of the species in San Francisco.
const FULL_LAI: f32 = 3.0;
#[cfg(test)]
pub(in crate::survey_models) static TRIAL_LAI: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
fn full_lai() -> f32 {
    #[cfg(test)]
    if let trial @ 1.. = TRIAL_LAI.load(std::sync::atomic::Ordering::Relaxed) {
        return trial as f32 * 0.01;
    }
    FULL_LAI
}
/// (`--full-crowns`) The shoots that may become limbs of the close, near and middle wood.
const LIMBS: [usize; 3] = [90, 20, 0];
/// Blade (a compound leaf: leaflet) length where the table has none, by
/// `family` kind: the middles of the ranges read in leaf_shapes.rs. INFERRED.
const FALLBACK_CM: [f32; 15] = [9.5, 12.5, 5.5, 18.5, 13., 4., 7.5, 7.5, 2.5, 7., 3.75, 17.5, 11.5, 2., 5.];
/// A canvas's drawn blade over its polygon's length, and the share of the
/// polygon it covers, by kind: props_leaf_shapes.wgsl `pr_lsh_draw` sampled on
/// the CPU (one layer; 6 seeds, 160 x 96 points).
const CANVAS_BLADE: [f32; 15] = [0.243, 0.305, 0.187, 0.741, 0.741, 0.123, 0.185, 0.272, 0.115, 0.183, 0.110, 0.381, 0.329, 0.068, 0.196];
const CANVAS_COVER: [f32; 15] = [0.437, 0.526, 0.468, 0.525, 0.428, 0.428, 0.330, 0.353, 0.361, 0.219, 0.275, 0.366, 0.514, 0.258, 0.421];
/// A spray tile's printed blade over the tile's side (the median blade of
/// scripts/vegetation/bake-survey-sprays.py `layout`), and its alpha cover
/// (survey-sprays-v1.provenance.json).
const SPRAY_BLADE: [f32; 15] = [0.058, 0.057, 0.044, 0.056, 0.049, 0.049, 0.046, 0.047, 0.028, 0.056, 0.078, 0.077, 0.063, 0.034, 0.028];
const SPRAY_COVER: [f32; 15] = [0.362, 0.354, 0.341, 0.366, 0.372, 0.369, 0.364, 0.353, 0.279, 0.350, 0.346, 0.372, 0.294, 0.282, 0.345];
/// The close tier's polygons at most (6 triangles each) and its inner cards.
const CLOSE_POLYGONS: usize = 4500;
const CLOSE_CARDS: usize = 720;
/// (`--full-crowns`) The polygons at most: the branches take some 2,700 triangles more, and with
/// `CLOSE_POLYGONS` a big crown's cards had none left (130 cards of 1.9 m where 600 stood).
const FULL_POLYGONS: usize = 3900;
/// The mean reach of a close shoot's tip past its centre, model metres
/// (`close`: 0.22 plus up to 0.29).
const TIP_REACH_M: f32 = 0.365;
/// The share of the close crown's shoots, outermost first, that show single leaves.
const OUTER: f32 = 0.7;
/// Each distance's triangle cap (survey_models.rs), cards at least and at most,
/// and a card's longest side.
const CAP: [usize; 3] = [2500, 420, 80];
const CARDS: [(usize, usize); 3] = [(96, 258), (40, 56), (10, 18)];
const CARD_MAX_M: [f32; 3] = [2.2, 2.8, 3.4];
/// The longest side of a crown's cards once it uses all it may have (a dense needle crown):
/// at the far level two thirds of the 6 m crown, so it does not thin with distance.
const CARD_FULL_M: [f32; 3] = [2.2, 2.8, 4.0];
/// The close tier's inner cards stay small enough to read as sprays beside
/// its single leaves, each turned its own way about its stem: cards of twice
/// this side showed as flat slabs across the crown. A large-leaved kind's
/// printed blade is then under its own. Only a crown that needs more than
/// `CLOSE_CARDS` of this side grows them, at most to `CLOSE_CARD_FULL_M`.
const CLOSE_CARD_M: f32 = 0.6;
const CLOSE_CARD_FULL_M: f32 = 1.2;

/// The species' numbers in model space.
#[derive(Clone, Copy)]
pub(super) struct Species {
    /// `family`'s kind.
    group: u8,
    /// A blade's length, model metres.
    blade: f32,
    /// The crown's one-sided leaf area, model square metres.
    area: f32,
}

// Inspection specimens carry their own crown records outside the street
// survey. Keep using those records at every distance, including the wood.
pub(in crate::survey_models) fn applies(row: usize) -> bool {
    leaf_shapes::measured() && crate::survey_models::index(row).is_some()
}

pub(super) fn species(crown: &Crown, tree: &Growth) -> Result<Species> {
    let group = family(&tree.key, &crown.kind);
    let row = TABLE
        .iter()
        .find(|r| r[0] as usize == tree.row)
        .ok_or_else(|| anyhow::anyhow!("no leaf measure for {}", tree.key))?;
    let metres = if row[1] == 0 {
        FALLBACK_CM[group as usize] * 0.01
    } else {
        row[1] as f32 * 0.001
    };
    Ok(Species {
        group,
        blade: metres / scale_of(row),
        area: area(row),
    })
}

fn scale_of(row: &[u16; 4]) -> f32 {
    (row[2] as f32 * 0.001).clamp(0.5, 2.5)
}

/// The instance scale a species' blades and leaf area are sized for.
pub(in crate::survey_models) fn scale(row: usize) -> Option<f32> {
    TABLE.iter().find(|r| r[0] as usize == row).map(scale_of)
}

fn area(row: &[u16; 4]) -> f32 {
    let mut lai = (row[3] as f32 * 0.01).clamp(LAI.0, LAI.1);
    if leaf_shapes::full() {
        lai = lai.max(full_lai());
    }
    lai * std::f32::consts::PI * (WIDTH * 0.5).powi(2)
}

/// The leaf area a species-table row's crown holds, model square metres of one side.
pub fn leaf_area(row: usize) -> Option<f32> {
    TABLE.iter().find(|r| r[0] as usize == row).map(area)
}

fn oklab([r, g, b]: V) -> V {
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn linear([l, a, b]: V) -> V {
    let x = (l + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let y = (l - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
    let z = (l - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    [
        4.076_741_7 * x - 3.307_711_6 * y + 0.230_969_94 * z,
        -1.268_438 * x + 2.609_757_4 * y - 0.341_319_4 * z,
        -0.004_196_086 * x - 0.703_418_6 * y + 1.707_614_7 * z,
    ]
    .map(|v| v.clamp(0., 1.))
}

// Lit street foliage spans Oklab L 0.51..0.64 (+-11 % of its middle), C
// 0.050..0.088 (+-27 %) and h 120..129 (+-4.5 degrees). A photo's span holds
// light as well as leaf, so the albedo takes no more than that: a shoot most of
// the chroma and hue, a leaf the rest, around the species' own colour.
// `roll`: lightness, chroma, hue, each 0..1.
fn vary(color: V, roll: [f32; 3], l: f32, c: f32, h: f32) -> V {
    let [x, a, b] = oklab(color);
    let [rl, rc, rh] = roll.map(|v| v * 2. - 1.);
    let k = 1. + c * rc;
    let (sin, cos) = (h * rh).to_radians().sin_cos();
    linear([x * (1. + l * rl), k * (a * cos - b * sin), k * (a * sin + b * cos)])
}

fn albedo(tree: &Growth) -> V {
    tree.rgb.map(|x| ((x as f32 / 255. + 0.055) / 1.055).powf(2.4))
}

/// A shoot's colour, the same at every distance: by the species and the shoot.
fn shoot_color(tree: &Growth, seed: u64) -> V {
    let [a, b, c, _] = variation(seed, 97);
    vary(albedo(tree), [a, b, c], 0.055, 0.2, 3.)
}

/// How far each half of a folded card leans back from its face (radians; 60 degrees
/// between the halves), and how far a card turns about its stem either way. A real
/// spray holds its leaves all round the shoot, so it has depth from every side; a flat
/// card seen from its edge is a line, and a crown of them showed spikes and shelves
/// (blind review, 2026-12-23: every critic named them). JUDGED, on four species: flat
/// cards show 22-35 % of their leaf nearly edge-on to a level view, these 4-11 %.
const FOLD: f32 = std::f32::consts::FRAC_PI_6;
const TURN: f32 = 1.2;

/// A spray card: a square of the kind's spray tile, its stem at `base`.
/// `fold`: two halves folded back along the stem (4 triangles), the stem's foot the
/// first vertex, as the arbor's near cards (arbor/card_geo.rs); else one flat panel (2).
fn card(mesh: &mut EzMesh, group: u8, base: V, dir: V, normal: V, out: V, side_len: f32, color: V, fold: bool) {
    let cell = tile(group);
    let right = side(normal, dir);
    let mut n = unit(cross(dir, right));
    if dot(n, out) < 0. {
        n = mul(n, -1.);
    }
    let lit = unit(add(mul(out, 0.71), mul(n, 0.29)));
    let first = mesh.positions.len() as u32;
    let (lean, ways): (f32, &[f32]) = if fold { (FOLD, &[0., -1., 1.]) } else { (0., &[-1., 1.]) };
    for v in [0., 1.] {
        let p = add(base, mul(dir, side_len * v));
        for &way in ways {
            let half = add(mul(right, way * lean.cos()), mul(n, -way.abs() * lean.sin()));
            let q = fit(add(p, mul(half, side_len * 0.5)));
            let normal = unit(add(lit, mul(right, way * 0.15)));
            vertex(mesh, q, normal, color, 1, cell, 0.5 + 0.5 * way, v);
        }
    }
    let row = ways.len() as u32;
    let panels: &[[u32; 2]] = if fold { &[[1, 0], [0, 2]] } else { &[[0, 1]] };
    for [l, r] in panels.iter().map(|p| p.map(|k| first + k)) {
        mesh.indices.extend([l, l + row, r, r, l + row, r + row]);
    }
}

/// The bare twig from the wood to a card's stem: one tapering triangle.
fn twig_to(mesh: &mut EzMesh, root: V, end: V, normal: V, bark: AtlasRect) {
    let first = mesh.positions.len() as u32;
    let arm = side(normal, unit(sub(end, root)));
    for (p, u, v) in [(add(root, mul(arm, -0.008)), 0., 0.), (add(root, mul(arm, 0.008)), 1., 0.), (end, 0.5, 1.)] {
        vertex(mesh, p, normal, [0.57, 0.53, 0.39], 0, bark, u, v);
    }
    mesh.indices.extend([first, first + 1, first + 2]);
}

/// The one-sided area of `indices`' triangles.
fn surface(positions: &[V], indices: &[u32]) -> f32 {
    indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| positions[t[k] as usize]);
            let n = cross(sub(b, a), sub(c, a));
            0.5 * dot(n, n).sqrt()
        })
        .sum()
}

/// The leaf share of a card's or a single blade's polygon, by kind.
pub(in crate::survey_models) fn cover(group: usize, blade: bool) -> f32 {
    if blade { CANVAS_COVER[group.min(14)] } else { SPRAY_COVER[group.min(14)] }
}

/// The longest side a card may have in a mesh of at most `cap` triangles.
pub(in crate::survey_models) fn longest_card(cap: usize) -> f32 {
    CAP.iter().position(|&c| c == cap).map_or(CLOSE_CARD_FULL_M, |level| CARD_FULL_M[level])
}

/// Cards' count and side for `area` square metres of leaf: the species' true
/// printed blade where the counts allow, else the nearest size that keeps the area.
fn cards_for(group: u8, blade: f32, area: f32, (low, high): (usize, usize), longest: f32, full: f32) -> (usize, f32) {
    let g = group as usize;
    let true_side = blade / SPRAY_BLADE[g];
    let n = (area / (SPRAY_COVER[g] * true_side * true_side)).round() as usize;
    // never so few that a card would pass its longest side
    let fewest = (area / (SPRAY_COVER[g] * longest * longest)).ceil() as usize;
    let n = n.max(fewest).max(low).min(high);
    let longest = if n == high { full } else { longest };
    (n, (area / (SPRAY_COVER[g] * n.max(1) as f32)).sqrt().min(longest))
}

struct Sprig {
    anchor: V,
    centre: V,
    growth: V,
    normal: V,
    out: V,
    parent: usize,
}

fn sprig(s: &[i16; 12], pos: &[i16; 3], level: usize) -> Sprig {
    let centre = mul(pos.map(f32::from), 0.001);
    let radial = unit(sub(centre, [0., 6.7, 0.]));
    Sprig {
        anchor: mul(read(s), 0.001),
        centre,
        growth: unit(read(&s[3..])),
        normal: unit(read(&s[6..])),
        out: unit([radial[0], radial[1] * 0.78 + 0.38, radial[2]]),
        parent: if level < 2 { s[10 + level] as usize } else { 0 },
    }
}

// Where a card of `len` about `at` begins and which way it runs: with the
// shoot, turned out and drooping as its kind's sprays do.
fn lay(s: &Sprig, group: u8, at: V, len: f32) -> (V, V) {
    let down = droop(group);
    let dir = unit(add(add(s.growth, mul(s.out, 0.35)), [0., -down, 0.]));
    let base = fit(add(at, mul(dir, -0.5 * len)));
    (base, dir)
}

// How far a kind's leaves hang from their shoot: eucalypts and the weeping
// kinds are pendent, a plane's blade hangs on its long petiole. The kinds'
// inclination is not measured here: INFERRED.
fn droop(group: u8) -> f32 {
    match group {
        10 | 11 => 0.85,
        3 | 4 => 0.45,
        _ => 0.18,
    }
}

/// Where a level's card stands, and which way it runs: near and middle, out where the close
/// crown's shoots carry their leaves, so the outline stays as ragged and the crown fills about
/// as much of it (scripts/vegetation/measure-shade-factor.py). The far level's few cards are
/// short of the area there is to hold.
fn card_at(s: &Sprig, group: u8, level: usize, len: f32) -> (V, V) {
    let outward = unit(sub(s.centre, [0., 6.55, 0.]));
    let reach = if level < 2 { TIP_REACH_M } else { 0. };
    lay(s, group, add(s.centre, mul(unit(add(s.growth, mul(outward, 0.32))), reach)), len)
}

/// Where a close shoot's leaves begin and end, and its outward direction.
fn close_shoot(raw: &[i16; 12], pos: &[i16; 3], seed: u64) -> (Sprig, ramify::Shoot, V) {
    let s = sprig(raw, pos, 0);
    let outward = unit(sub(s.centre, [0., 6.55, 0.]));
    let heading = unit(add(s.growth, mul(outward, 0.32)));
    let reach = 0.22 + variation(seed, 0)[1] * 0.29;
    let shoot = ramify::Shoot { joint: inside(add(s.centre, mul(heading, -0.2))), tip: inside(add(s.centre, mul(heading, reach))) };
    (s, shoot, outward)
}

/// (`--full-crowns`) What carries the shoots of a level (`close`: the close tier); the far level
/// has too few cards for wood of their own.
pub(in crate::survey_models) fn net(crown: &Crown, tree: &Growth, level: usize, close: bool, nodes: &[[i16; 5]]) -> Result<Option<ramify::Net>> {
    let own = crate::survey_models::botanical_box() && tree.key == box_tree::KEY;
    if !leaf_shapes::full() || level > 1 || own || !applies(tree.row) {
        return Ok(None);
    }
    let shoots: Vec<ramify::Shoot> = if close {
        let all = crown.sprigs.iter().zip(&tree.leaves).take(SHOOTS).enumerate();
        all.map(|(i, (raw, pos))| close_shoot(raw, pos, crate::arbor::instance_hash(crown.row as f64, i as f64)).1).collect()
    } else {
        let sp = species(crown, tree)?;
        let (low, high) = CARDS[level];
        let (n, len) = cards_for(sp.group, sp.blade, sp.area, (low, high.min(crown.sprigs.len())), CARD_MAX_M[level], CARD_FULL_M[level]);
        let cards = crown.sprigs.iter().zip(&tree.leaves).take(n);
        cards
            .map(|(raw, pos)| {
                let (joint, dir) = card_at(&sprig(raw, pos, level), sp.group, level, len);
                ramify::Shoot { joint, tip: fit(add(joint, mul(dir, 0.6 * len))) }
            })
            .collect()
    };
    let size = scale(tree.row).unwrap_or(1.);
    ramify::grow(nodes, &shoots, size, LIMBS[if close { 0 } else { level + 1 }]).map(Some)
}

/// The near, middle and far levels: spray cards only, all the crown's area.
pub(in crate::survey_models) fn reduced(
    crown: &Crown,
    tree: &Growth,
    mesh: &mut EzMesh,
    level: usize,
    nodes: &[[i16; 5]],
    net: Option<&ramify::Net>,
) -> Result<()> {
    ensure!(
        crown.row == tree.row && tree.leaves.len() == crown.sprigs.len(),
        "foliage count disagrees for {}",
        tree.key
    );
    let sp = species(crown, tree)?;
    let bark = EzData::get()?.bark;
    let wood = branches(nodes);
    let each = [5, 5, 3][level];
    let room = CAP[level].saturating_sub(mesh.triangles()) / each;
    let (low, high) = CARDS[level];
    let high = high.min(room).min(crown.sprigs.len());
    let (n, len) = cards_for(sp.group, sp.blade, sp.area, (low, high), CARD_MAX_M[level], CARD_FULL_M[level]);
    let mut cards = Vec::with_capacity(n);
    for (i, (s, pos)) in crown.sprigs.iter().zip(&tree.leaves).take(n).enumerate() {
        let s = sprig(s, pos, level);
        let (base, dir) = card_at(&s, sp.group, level, len);
        if let Some(net) = net {
            // `None`: the card's twig is a limb of the skeleton
            if let Some(Some(limb)) = net.limbs.get(i) {
                limb.blade(mesh, base, s.normal, bark);
            }
        } else {
            let root = attachment(&wood, base, s.parent);
            ensure!(
                root[1] >= 4.379 && root.iter().all(|x| x.is_finite()),
                "missing canopy support for {}",
                tree.key
            );
            twig_to(mesh, root, base, s.normal, bark);
        }
        let seed = crate::arbor::instance_hash(crown.row as f64, i as f64);
        let turn = (2. * variation(seed, 100)[0] - 1.) * TURN;
        let across = side(s.normal, dir);
        let turned = add(mul(across, turn.sin()), mul(cross(dir, across), turn.cos()));
        let face = if level < 2 { turned } else { s.normal };
        cards.push((s, base, dir, face, seed));
    }
    mesh.user.wood_vertex_count = mesh.positions.len() as u32;
    mesh.user.wood_triangles = mesh.triangles() as u32;
    for (s, base, dir, face, seed) in cards {
        card(mesh, sp.group, base, dir, face, s.out, len, shoot_color(tree, seed), level < 2);
    }
    Ok(())
}

/// The close tier: the outer shoots leaf by leaf at the species' blade length,
/// the inner ones as spray cards. The impostors' bake (`leaf_shapes::baking`)
/// cuts nothing out, so it takes plain polygons alone, sized to the whole area.
pub(super) fn close(
    crown: &Crown,
    tree: &Growth,
    mesh: &mut EzMesh,
    nodes: &[[i16; 5]],
    bark: AtlasRect,
    net: Option<&ramify::Net>,
) -> Result<()> {
    let sp = species(crown, tree)?;
    let group = sp.group;
    let g = group as usize;
    let shaped = leaf_shapes::enabled();
    let baking = leaf_shapes::baking();
    let supports = branches(nodes);
    let bark_colour = if crate::survey_models::stem::species_bark() {
        crate::survey_models::stem::vertex_colour(&tree.key)
    } else {
        wood(&tree.key, 0.03, 6.)
    };
    let mut twigs = Vec::with_capacity(SHOOTS);
    let mut sprigs = Vec::with_capacity(SHOOTS);
    // the same shoots and wood as the crown without the switch
    for (i, (raw, pos)) in crown.sprigs.iter().zip(&tree.leaves).take(SHOOTS).enumerate() {
        let seed = crate::arbor::instance_hash(crown.row as f64, i as f64);
        if let Some(net) = net {
            let (s, shoot, outward) = close_shoot(raw, pos, seed);
            let limb = net.limbs.get(i).ok_or_else(|| anyhow::anyhow!("a close shoot without wood for {}", tree.key))?;
            if let Some(limb) = limb {
                limb.stem(mesh, &shoot, s.normal, bark, bark_colour);
            }
            twigs.push(Twig {
                root: limb.map_or(shoot.joint, |l| l.root),
                joint: shoot.joint,
                tip: shoot.tip,
                outward,
                normal: s.normal,
                variant: raw[9] as usize,
                seed,
            });
            sprigs.push(s);
            continue;
        }
        let roll = variation(seed, 0);
        let s = sprig(raw, pos, 0);
        let c = s.centre;
        let outward = unit(sub(c, [0., 6.55, 0.]));
        let heading = unit(add(s.growth, mul(outward, 0.32)));
        let root = attachment(&supports, add(s.anchor, mul(heading, -0.28)), raw[10] as usize);
        ensure!(
            root[1] >= 4.379 && root.iter().all(|x| x.is_finite()),
            "no close support {}",
            tree.key
        );
        let twig = Twig {
            root,
            joint: inside(mix(root, add(c, mul(heading, -0.16)), 0.87)),
            tip: inside(add(c, mul(heading, 0.22 + roll[1] * 0.29))),
            outward,
            normal: s.normal,
            variant: raw[9] as usize,
            seed,
        };
        twig.stem(mesh, bark);
        twigs.push(twig);
        sprigs.push(s);
    }
    mesh.user.wood_vertex_count = mesh.positions.len() as u32;
    mesh.user.wood_triangles = mesh.triangles() as u32;
    ensure!(!twigs.is_empty(), "no close shoots {}", tree.key);

    // outermost first: the eye sees these leaf by leaf
    let outer_of = |t: &Twig| {
        let p = sub(t.tip, [0., 7.2, 0.]);
        (p[0] * p[0] + p[2] * p[2]) / 9. + p[1] * p[1] / 7.84
    };
    let mut order: Vec<usize> = (0..twigs.len()).collect();
    order.sort_by(|&a, &b| outer_of(&twigs[b]).total_cmp(&outer_of(&twigs[a])));

    let length = sp.blade / if shaped { CANVAS_BLADE[g] } else { 1. };
    let shape_of = |t: &Twig, j: usize| -> Result<[i16; 9]> {
        let shapes = crown
            .variants
            .get(t.variant)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| anyhow::anyhow!("no close blades for {}", tree.key))?;
        Ok(shapes[(j + t.variant) % shapes.len()])
    };
    let slim = matches!(group, 9..=14);
    let narrowed = |shape: &[i16; 9]| {
        let r = (dot(read(&shape[6..]), read(&shape[6..]))
            / dot(read(&shape[3..]), read(&shape[3..])).max(1.))
        .sqrt();
        if slim { r.clamp(0.115, 0.21) } else { r.clamp(0.215, 0.46) }
    };
    // a canvas's width over its length, or the mean of the plain blades'
    let aspect = if shaped {
        leaf_shapes::SHAPES[g].aspect
    } else {
        let all = crown.variants.iter().flatten();
        all.clone().map(narrowed).sum::<f32>() / all.count().max(1) as f32
    };
    // one polygon's leaf: a blade of the mean shape as it is emitted (its fold
    // and camber count), times what a canvas keeps of it
    let mut probe = EzMesh::default();
    blade(
        &mut probe,
        [0.; 3],
        [length, 0., 0.],
        [0., 0., length * aspect],
        [0.; 3],
        if shaped { &[255; 9] } else { &crown.outline },
        0.,
        shaped.then(|| {
            let (cell, _, _, fold) = leaf_shapes::canvas(group, 0);
            (cell, fold)
        }),
        |v| v,
    );
    let one = surface(&probe.positions, &probe.indices)
        * if shaped { CANVAS_COVER[g] } else { 1. }
        * 1.013; // the size spread below
    let share = if baking { 1. } else { 0.75 };
    let full = net.is_some();
    let most = if full && !baking { FULL_POLYGONS } else { CLOSE_POLYGONS };
    let count = ((share * sp.area / one).ceil() as usize).clamp(1, most);
    // (`--full-crowns`) With the polygons at their most the cards are few too, and the inner
    // shoots stood bare: every shoot then has leaves of its own.
    let outer = if baking || (full && count == most) { twigs.len() } else { (twigs.len() as f32 * OUTER) as usize };
    // the bake alone may enlarge: a distant view shows the area, not the blade
    let length = if baking {
        length * (sp.area / (count as f32 * one)).max(1.).sqrt()
    } else {
        length
    };
    let down = droop(group);
    for (k, &i) in order.iter().take(outer).enumerate() {
        let twig = twigs[i];
        let number = (k + 1) * count / outer - k * count / outer;
        let f = unit(sub(twig.tip, twig.joint));
        let right = side(twig.normal, f);
        let top = cross(f, right);
        let [phase, ..] = variation(twig.seed, 0);
        let color = shoot_color(tree, twig.seed);
        for j in 0..number {
            let [a, b, c, d] = variation(twig.seed, j + 1);
            let u = (j as f32 + 0.18 + a * 0.60) / number as f32;
            let base = mix(twig.joint, twig.tip, u);
            let turn = if matches!(group, 7 | 8) { std::f32::consts::PI } else { 2.3999631 };
            let angle = phase * std::f32::consts::TAU + j as f32 * turn + (a - 0.5) * 0.42;
            let (sn, cs) = angle.sin_cos();
            let rad = add(mul(right, cs), mul(top, sn));
            let sweep = 0.15 + 0.9 * u + (b - 0.5) * 0.57;
            let dir = unit(add(
                add(rad, mul(f, sweep)),
                add(mul(twig.outward, 0.16), [0., 0.30 * c - down, 0.]),
            ));
            let roll = (d - 0.5) * 1.18;
            let lateral = side(add([0., 1., 0.], mul(twig.normal, 0.54)), dir);
            let wing = add(mul(lateral, roll.cos()), mul(cross(dir, lateral), roll.sin()));
            let size = length * (0.8 + 0.4 * b);
            let tint = vary(color, [c, d, a], 0.055, 0.07, 1.5);
            let (canvas, wide) = if shaped {
                let own = (b * 65535.).round() as u8 & 15;
                let (cell, wide, _, fold) = leaf_shapes::canvas(group, own);
                (Some((cell, fold)), wide)
            } else {
                (None, narrowed(&shape_of(&twig, j)?))
            };
            blade(
                mesh,
                base,
                mul(dir, size),
                mul(wing, size * wide),
                tint,
                if shaped { &[255; 9] } else { &crown.outline },
                (c - 0.5) * 0.83,
                canvas,
                fit,
            );
        }
    }
    if !baking {
        let inner = sp.area - count as f32 * one;
        if inner > 0. {
            let (n, len) = cards_for(group, sp.blade, inner, (1, CLOSE_CARDS), CLOSE_CARD_M, CLOSE_CARD_FULL_M);
            // Leaves too small to carry the outer crown polygon by polygon
            // (the count at its cap): its sprays are cards too.
            let rest = if count == most { &order[..] } else { &order[outer..] };
            for k in 0..n {
                // (`--full-crowns`) a golden step: forms.rs keeps one card in so many, and those
                // left are then spread over the shoots
                let at = if full { ((k as f64 * 0.618_033_988_75).fract() * rest.len() as f64) as usize } else { k % rest.len() };
                let i = rest[at];
                let (t, s) = (&twigs[i], &sprigs[i]);
                // along the shoot, stem on the twig
                let u = variation(t.seed, 200 + k)[0];
                let at = mix(t.joint, t.tip, u * 0.6);
                let [a, b, ..] = variation(t.seed, 400 + k);
                let dir = unit(add(
                    add(mul(s.growth, 0.6), mul(s.out, 0.35)),
                    [2. * a - 1., b - 0.5 - down, 2. * variation(t.seed, 600 + k)[0] - 1.],
                ));
                let turn = variation(t.seed, 800 + k)[0] * std::f32::consts::TAU;
                let across = side(s.normal, dir);
                let normal = add(mul(across, turn.cos()), mul(cross(dir, across), turn.sin()));
                card(mesh, group, at, dir, normal, s.out, len, shoot_color(tree, t.seed), true);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "measured_tests.rs"]
mod tests;
