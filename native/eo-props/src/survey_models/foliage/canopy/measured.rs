//! (`--measured-leaves`) One rule for every survey species and every level:
//! a blade is as long as the species' own, and the crown carries the leaf area
//! measured on city trees of its kind. The outer crown is drawn leaf by leaf,
//! the inner share as fewer spray cards. Same shoots, wood rule and colour at
//! each level, so the crown neither thins nor changes colour when they switch.
//!
//! `TABLE` is one row a survey model: [species row, blade length mm (0: unknown),
//! scale x1000, leaf area index x100], from:
//! - blade length: the middle of `leaf.lengthCm` in sf-tree-species-v1.json (its
//!   cited floras); unknown or a compound leaf: the kind's `FALLBACK_CM`;
//! - leaf area index: one-sided leaf area over the crown's ground circle, at the
//!   median trunk diameter of the species' trees in the DataSF list
//!   (sf-tree-sizes), by the leaf area equations of the USDA Urban Tree Database
//!   (McPherson, van Doorn, Peper 2016, RDS-2016-0005 TS6, sha256 85829e05...;
//!   PSW-GTR-253) and the crown equations of sf-tree-allometry.json. A species
//!   without a record takes the one the allometry file would (same species in
//!   the nearest region, its genus, its override, Pinus radiata for a conifer,
//!   the NoCalC broadleaf median). London plane: NoCalC Platanus x acerifolia;
//! - scale: how much the instance enlarges the 6 m x 10 m model, (2 D/6 + H/10)/3.
//!
//! The model is built at 6 m across, so a model leaf is the species' length over
//! the scale, and the model's leaf area is the index times its own ground circle.
//! An index outside `LAI` (a few rare names matched to a poor record) is held to
//! it. Colour is the species' albedo alone, varied by shoot and by leaf; no
//! position in the crown darkens a leaf (crown shade is the lighting's to add).
use super::*;
use crate::survey_models::leaf_shapes;

#[rustfmt::skip]
const TABLE: [[u16; 4]; 306] = [
    [0, 165, 1467, 262], [1, 95, 740, 225], [2, 75, 1086, 166], [3, 55, 919, 148], [4, 135, 905, 192],
    [5, 190, 958, 232], [6, 125, 1003, 269], [7, 60, 763, 240], [8, 115, 1036, 114], [9, 0, 921, 362],
    [10, 55, 734, 234], [11, 0, 1311, 394], [12, 60, 973, 319], [13, 0, 1004, 361], [14, 0, 780, 196],
    [15, 65, 847, 425], [17, 75, 1135, 251], [18, 45, 1586, 250], [19, 0, 803, 209], [20, 0, 2321, 343],
    [21, 125, 1150, 348], [22, 0, 1846, 408], [24, 0, 727, 154], [25, 65, 881, 248], [26, 0, 865, 287],
    [27, 55, 832, 359], [28, 115, 1095, 448], [29, 0, 715, 338], [30, 0, 832, 359], [31, 115, 962, 813],
    [32, 110, 1395, 328], [33, 0, 839, 266], [34, 75, 696, 538], [35, 90, 811, 446], [38, 0, 1935, 445],
    [39, 0, 1012, 234], [40, 90, 660, 192], [42, 75, 580, 274], [44, 0, 921, 362], [45, 0, 889, 207],
    [46, 45, 869, 281], [47, 75, 698, 237], [48, 0, 542, 983], [49, 150, 1743, 199], [50, 0, 1004, 361],
    [51, 0, 742, 322], [52, 0, 715, 963], [53, 0, 669, 289], [54, 0, 2481, 382], [55, 0, 1150, 348],
    [57, 0, 891, 529], [59, 0, 1866, 261], [61, 0, 732, 344], [62, 0, 1004, 314], [63, 0, 698, 237],
    [64, 0, 1372, 468], [65, 0, 936, 494], [67, 0, 768, 932], [68, 0, 1229, 876], [71, 0, 944, 259],
    [72, 0, 1720, 273], [73, 0, 1653, 713], [74, 0, 1192, 389], [75, 0, 832, 359], [76, 0, 1743, 397],
    [77, 0, 763, 240], [78, 0, 962, 314], [79, 0, 1051, 200], [81, 0, 1255, 218], [82, 0, 1004, 205],
    [84, 0, 696, 269], [85, 0, 1068, 377], [86, 0, 1653, 428], [87, 0, 1028, 398], [88, 0, 883, 264],
    [89, 0, 813, 559], [90, 0, 842, 137], [92, 0, 601, 201], [93, 0, 1082, 339], [94, 0, 869, 281],
    [96, 0, 692, 225], [97, 0, 785, 214], [98, 0, 723, 202], [99, 0, 922, 217], [100, 0, 865, 716],
    [101, 0, 921, 362], [102, 0, 580, 274], [103, 0, 783, 310], [104, 0, 1484, 243], [105, 0, 640, 345],
    [106, 0, 640, 345], [108, 0, 1003, 269], [109, 0, 921, 362], [110, 0, 997, 417], [111, 0, 701, 520],
    [112, 0, 979, 194], [113, 0, 922, 270], [114, 0, 1403, 314], [115, 0, 794, 260], [116, 0, 985, 284],
    [117, 0, 897, 42], [118, 0, 715, 338], [119, 0, 880, 290], [120, 0, 660, 993], [121, 0, 875, 223],
    [123, 0, 1173, 206], [124, 0, 814, 237], [125, 0, 635, 222], [128, 0, 2154, 417], [129, 0, 1495, 455],
    [130, 0, 732, 344], [132, 0, 694, 213], [133, 0, 849, 449], [134, 0, 916, 317], [136, 0, 1132, 659],
    [137, 0, 958, 232], [138, 0, 1160, 311], [140, 0, 1003, 184], [141, 0, 921, 362], [142, 0, 1150, 348],
    [143, 0, 2224, 409], [145, 0, 621, 325], [146, 0, 603, 356], [147, 0, 1246, 530], [148, 0, 1179, 430],
    [150, 0, 921, 362], [151, 0, 674, 247], [153, 0, 1458, 333], [154, 0, 1403, 314], [155, 0, 569, 145],
    [156, 0, 1116, 482], [158, 0, 739, 146], [159, 0, 761, 961], [160, 0, 813, 259], [162, 0, 692, 225],
    [163, 0, 1584, 190], [164, 0, 783, 351], [165, 0, 681, 152], [166, 0, 1294, 548], [167, 0, 856, 259],
    [170, 0, 1307, 357], [171, 0, 1004, 361], [172, 0, 883, 264], [173, 0, 1277, 337], [174, 0, 950, 471],
    [176, 0, 1066, 301], [177, 0, 921, 362], [180, 0, 621, 325], [182, 0, 612, 256], [183, 0, 1181, 704],
    [185, 0, 1150, 348], [186, 0, 1215, 342], [187, 0, 977, 151], [188, 0, 921, 362], [192, 0, 832, 359],
    [193, 0, 1048, 448], [195, 0, 692, 225], [196, 0, 1800, 764], [197, 0, 891, 529], [198, 0, 839, 614],
    [199, 0, 1434, 523], [200, 0, 1279, 402], [203, 0, 1081, 353], [204, 0, 1777, 468], [205, 0, 902, 238],
    [207, 0, 1375, 407], [208, 0, 1150, 348], [210, 0, 411, 393], [212, 0, 1523, 508], [213, 0, 1133, 368],
    [214, 0, 917, 465], [215, 0, 732, 344], [216, 0, 1100, 262], [218, 0, 692, 225], [221, 0, 917, 465],
    [223, 0, 1354, 368], [224, 0, 668, 140], [225, 0, 621, 325], [226, 0, 1316, 287], [227, 0, 1081, 353],
    [229, 0, 1133, 184], [230, 0, 2430, 582], [231, 0, 732, 344], [232, 0, 1246, 339], [233, 0, 1192, 543],
    [235, 0, 1335, 332], [241, 0, 497, 204], [243, 0, 1860, 242], [244, 0, 647, 319], [245, 0, 967, 501],
    [246, 0, 1004, 361], [247, 0, 1172, 654], [248, 0, 849, 449], [250, 0, 693, 310], [251, 0, 1277, 337],
    [252, 0, 1241, 742], [253, 0, 547, 63], [254, 0, 1935, 445], [255, 0, 2327, 358], [256, 0, 732, 344],
    [258, 0, 1209, 237], [260, 0, 1502, 305], [261, 0, 338, 34], [262, 0, 1004, 361], [263, 0, 732, 344],
    [264, 0, 2221, 323], [265, 0, 1450, 331], [266, 0, 732, 344], [267, 0, 621, 325], [268, 0, 866, 357],
    [270, 0, 779, 66], [271, 0, 580, 274], [272, 0, 1236, 358], [273, 0, 719, 79], [274, 0, 2356, 395],
    [275, 0, 453, 171], [276, 0, 1081, 353], [278, 0, 1585, 689], [279, 0, 2221, 356], [280, 0, 921, 362],
    [282, 0, 1309, 474], [284, 0, 1366, 327], [287, 0, 603, 265], [288, 0, 1812, 768], [289, 0, 832, 359],
    [291, 0, 1150, 348], [292, 0, 497, 301], [293, 0, 715, 963], [294, 0, 640, 345], [295, 0, 1636, 286],
    [297, 0, 2291, 402], [299, 0, 1603, 282], [300, 0, 982, 284], [302, 0, 1116, 351], [303, 0, 732, 220],
    [304, 0, 1465, 357], [308, 0, 917, 465], [310, 0, 732, 344], [311, 0, 1928, 480], [312, 0, 963, 362],
    [313, 0, 1155, 268], [315, 0, 1090, 355], [317, 0, 1287, 240], [318, 0, 1179, 430], [320, 0, 497, 301],
    [322, 0, 641, 77], [325, 0, 2600, 372], [327, 0, 679, 334], [328, 0, 668, 325], [329, 0, 2937, 276],
    [330, 0, 542, 983], [331, 0, 795, 435], [332, 0, 1335, 332], [333, 0, 1811, 306], [335, 0, 1309, 474],
    [336, 0, 1714, 377], [340, 0, 1603, 277], [341, 0, 1116, 516], [343, 0, 621, 325], [344, 0, 731, 590],
    [345, 0, 694, 568], [348, 0, 497, 301], [349, 0, 832, 359], [350, 0, 832, 359], [351, 0, 1971, 288],
    [352, 0, 2324, 398], [354, 0, 1732, 304], [357, 0, 476, 184], [360, 0, 621, 325], [361, 0, 1433, 462],
    [362, 0, 510, 185], [366, 0, 1668, 292], [367, 0, 537, 208], [368, 0, 1636, 286], [370, 0, 1004, 361],
    [371, 0, 382, 233], [372, 0, 382, 233], [373, 0, 1237, 357], [374, 0, 2992, 549], [376, 0, 1150, 313],
    [377, 0, 497, 301], [378, 0, 1593, 282], [379, 0, 1260, 329], [380, 0, 526, 90], [383, 0, 832, 200],
    [384, 0, 632, 9], [385, 0, 468, 128], [386, 0, 794, 294], [387, 0, 921, 362], [394, 0, 1081, 353],
    [397, 0, 578, 74], [398, 0, 717, 270], [402, 0, 497, 301], [403, 0, 497, 301], [404, 0, 1150, 123],
    [405, 0, 347, 332], [406, 0, 497, 301], [407, 0, 1119, 539], [411, 0, 737, 524], [412, 0, 1353, 138],
    [413, 0, 1116, 482], [414, 0, 2081, 670], [415, 0, 510, 185], [418, 0, 497, 301], [419, 0, 1277, 337],
    [420, 0, 1287, 245],
];
/// The index held to the range the city records mostly span.
const LAI: (f32, f32) = (1.0, 6.0);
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
const CLOSE_CARDS: usize = 360;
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
/// its single leaves. A large-leaved kind's printed blade is then under its own.
const CLOSE_CARD_M: f32 = 1.2;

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
    let scale = (row[2] as f32 * 0.001).clamp(0.5, 2.5);
    Ok(Species {
        group,
        blade: metres / scale,
        area: area(row),
    })
}

fn area(row: &[u16; 4]) -> f32 {
    let lai = (row[3] as f32 * 0.01).clamp(LAI.0, LAI.1);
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

/// A spray card: a square of the kind's spray tile, its stem at `base`.
/// `bend`: two panels (4 triangles), else one (2).
fn card(mesh: &mut EzMesh, group: u8, base: V, dir: V, normal: V, out: V, side_len: f32, color: V, bend: bool) {
    let cell = tile(group);
    let right = side(normal, dir);
    let mut n = unit(cross(dir, right));
    if dot(n, out) < 0. {
        n = mul(n, -1.);
    }
    let lit = unit(add(mul(out, 0.71), mul(n, 0.29)));
    let first = mesh.positions.len() as u32;
    let rows: &[f32] = if bend { &[0., 0.5, 1.] } else { &[0., 1.] };
    for &v in rows {
        let sag = 0.12 * side_len * (v - v * v);
        let p = add(add(base, mul(dir, side_len * v)), mul(n, sag));
        for way in [-1., 1.] {
            let q = fit(add(p, mul(right, way * side_len * 0.5)));
            let normal = unit(add(lit, mul(right, way * 0.15)));
            vertex(mesh, q, normal, color, 1, cell, 0.5 + 0.5 * way, v);
        }
    }
    for i in 0..rows.len() as u32 - 1 {
        let k = first + 2 * i;
        mesh.indices.extend([k, k + 2, k + 1, k + 1, k + 2, k + 3]);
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

/// The near, middle and far levels: spray cards only, all the crown's area.
pub(in crate::survey_models) fn reduced(
    crown: &Crown,
    tree: &Growth,
    mesh: &mut EzMesh,
    level: usize,
    nodes: &[[i16; 5]],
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
        let (base, dir) = lay(&s, sp.group, s.centre, len);
        let root = attachment(&wood, base, s.parent);
        ensure!(
            root[1] >= 4.379 && root.iter().all(|x| x.is_finite()),
            "missing canopy support for {}",
            tree.key
        );
        twig_to(mesh, root, base, s.normal, bark);
        cards.push((s, base, dir, crate::arbor::instance_hash(crown.row as f64, i as f64)));
    }
    mesh.user.wood_vertex_count = mesh.positions.len() as u32;
    mesh.user.wood_triangles = mesh.triangles() as u32;
    for (s, base, dir, seed) in cards {
        card(mesh, sp.group, base, dir, s.normal, s.out, len, shoot_color(tree, seed), level < 2);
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
) -> Result<()> {
    let sp = species(crown, tree)?;
    let group = sp.group;
    let g = group as usize;
    let shaped = leaf_shapes::enabled();
    let baking = leaf_shapes::baking();
    let supports = branches(nodes);
    let mut twigs = Vec::with_capacity(SHOOTS);
    let mut sprigs = Vec::with_capacity(SHOOTS);
    // the same shoots and wood as the crown without the switch
    for (i, (raw, pos)) in crown.sprigs.iter().zip(&tree.leaves).take(SHOOTS).enumerate() {
        let seed = crate::arbor::instance_hash(crown.row as f64, i as f64);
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
    let outer = if baking { twigs.len() } else { (twigs.len() as f32 * OUTER) as usize };
    let share = if baking { 1. } else { 0.75 };
    let count = ((share * sp.area / one).ceil() as usize).clamp(1, CLOSE_POLYGONS);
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
    if !baking && outer < order.len() {
        let inner = sp.area - count as f32 * one;
        if inner > 0. {
            let (n, len) = cards_for(group, sp.blade, inner, (1, CLOSE_CARDS), CLOSE_CARD_M, CLOSE_CARD_M);
            let rest = &order[outer..];
            for k in 0..n {
                let i = rest[k % rest.len()];
                let (t, s) = (&twigs[i], &sprigs[i]);
                // along the shoot, stem on the twig
                let u = variation(t.seed, 200 + k)[0];
                let at = mix(t.joint, t.tip, u * 0.6);
                let [a, b, ..] = variation(t.seed, 400 + k);
                let dir = unit(add(
                    add(mul(s.growth, 0.6), mul(s.out, 0.35)),
                    [2. * a - 1., b - 0.5 - down, 2. * variation(t.seed, 600 + k)[0] - 1.],
                ));
                card(mesh, group, at, dir, s.normal, s.out, len, shoot_color(tree, t.seed), true);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "measured_tests.rs"]
mod tests;
