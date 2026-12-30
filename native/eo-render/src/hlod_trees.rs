//! stage 4, distant trees. The DataSF street trees (the props slice's
//! survey: position, form, crown and height) and the park trees (the
//! landmarks2 ground cover's own lattice, `GroundCover::park_trees`, over the
//! whole city) as camera-facing cards with an ellipsoid crown
//! (hlod_trees.wgsl), drawn from where the street props' trees stop
//! (`NEAR_M`, faded in by screen-door dither to `FULL_M`) to the far plane.
//! All resident (one instance buffer, ordered by 128 m block): the GPU culls
//! the blocks (frustum, near distance, the occlusion pyramid; hlod_trees_cull.wgsl)
//! and the vertex shader drops the trees nearer than `NEAR_M` or behind the camera.
//!
//! `--tree-crowns` (off by default; eo-props `eztree::tree_crowns_enabled`):
//! the cards take over where the street props' trees end, by the props' own
//! measure (the 3D distance to the tree's bounding sphere, not the ground
//! distance: from the air the props stop long before 270 m of ground, and
//! straight down from 400 m nothing was drawn): each card is whole from the
//! start of the props' fade-out band (`CROWN_NEAR_M`), standing inside the
//! fading prop's crown, and the props library ends its trees at `CROWN_FAR_M`
//! under the switch, so no screen-door fade-in. And each card faces the eye, not
//! only round the vertical: the crown is the ellipsoid's outline as seen from
//! the eye's elevation, a disc of the crown's radius from straight above,
//! the trunk below it only as far as it shows.

use bytemuck::{Pod, Zeroable};
use crate::cove_canopy;

pub const NEAR_M: f32 = 270.0;
pub const FULL_M: f32 = 330.0;
/// `--tree-crowns`: where the street props' trees end and the cards are whole (the
/// props library's tree draw distance under the switch, 3D, to the bounding sphere).
/// Inside the 3D tile load distance (eo-app props.rs `LOAD_M`), so every tree nearer
/// is a loaded prop.
pub const CROWN_FAR_M: f32 = 300.0;
/// `--tree-crowns`: where the cards start, whole: the start of the props' fade-out
/// band before `CROWN_FAR_M` (props_lib2.rs `FADE_BAND`, props_cull.wgsl `PR_FADE_BAND`).
pub const CROWN_NEAR_M: f32 = CROWN_FAR_M * (1.0 - crate::props_lib2::FADE_BAND);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct FarTree {
    /// Trunk base, world metres.
    pub pos: [f32; 3],
    pub height: f32,
    /// Crown half width.
    pub crown: f32,
    /// sRGB crown tint.
    pub tint: u32,
    pub seed: u32,
    /// The card's form and the baked canopy's model, packed: the form in the
    /// `SPECIES_FORM_MASK` bits (0 the round park crown; 1 + `vegetation::Kind::Tree`
    /// species: 1 cypress, 2 pine, 3 blue gum, `--no-far-species`: never),
    /// `SPECIES_BAKED` when the tree draws the baked Black Point canopy
    /// (`FarTreeList::bake_black_point_canopy`), its one-based model in
    /// `cove_canopy::SPECIES` from `SPECIES_MODEL_SHIFT` up (0 none). hlod_trees.wgsl
    /// reads the same layout (`draw_shader_source` passes the constants).
    pub species: u32,
}

/// `FarTree::species`: the card's form's bits, the baked canopy's flag, the
/// first bit of the canopy model (hlod_trees.wgsl `FT_FORM_MASK`, `FT_BAKED`,
/// `FT_MODEL_SHIFT`).
/// Form code for the surveyed park palms. The near model is palm-v2.
pub const FORM_PALM: u32 = 4;
pub const SPECIES_FORM_MASK: u32 = 15;
pub const SPECIES_BAKED: u32 = 16;
const SURVEY_CROWN: u32 = 1 << 28;
const HABITAT_CROWN: u32 = 64;
const FORKED_CROWN: u32 = 128;
const BLOCK_SURVEY: u32 = 1 << 31;

/// Preserve the measured ellipse with the existing 32-byte instance. Only the
/// low ten seed bits are needed by the old silhouette. Yaw spans one full turn
/// because opposite sides of the same tree have different branches.
pub fn set_survey_axes(t: &mut FarTree, crown: &eo_landmarks::park_canopy::PlacedCrown) {
    let [major, minor] = crown.radii();
    let turns = crown.stem.yaw.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
    let yaw = (turns * 4096.0).round() as u32 & 4095;
    let ratio = ((minor / major).clamp(0.0, 1.0) * 1023.0).round() as u32;
    t.crown = major;
    let low=crown.lean.map_or(t.seed & 1023,|k|((k+0.51)*(1023.0/1.02)).round() as u32);
    t.seed = low | (ratio << 10) | (yaw << 20);
    t.tint = (t.tint & 0x00ff_ffff) | (((crown.form.tint * 127.5).round() as u32) << 24);
    t.species |= SURVEY_CROWN;
    if crown.forked { t.species |= FORKED_CROWN; }
}
pub const SPECIES_MODEL_SHIFT: u32 = 8;
/// (`--tree-impostors`) the tree draws as its impostor (tree_impostors.rs), its form's layer
/// from `IMPOSTOR_SHIFT` up (12 bits), its `seed` the yaw, tint jitter and depth over width
/// (`FarTree::impostor`), its height and crown the drawn top and reach (m). The card
/// shader leaves it out once the impostors draw (hlod_trees.wgsl `ti:`).
pub const SPECIES_IMPOSTOR: u32 = 32;
pub const IMPOSTOR_SHIFT: u32 = 16;

impl FarTree {
    /// The crown seen from above as a disc: its radius and the tree's height (m), None where
    /// nothing is drawn (a hidden record). A surveyed crown's measured ellipse by its area.
    pub fn crown_disc(&self) -> Option<(f32, f32)> {
        let ratio = if self.species & SURVEY_CROWN != 0 { ((self.seed >> 10) & 1023) as f32 / 1023.0 } else { 1.0 };
        let radius = self.crown * ratio.sqrt() * crate::tree_impostors::park_pictures::visible(self).unwrap_or(1.0);
        (radius > 0.0 && self.height > 0.0).then_some((radius, self.height))
    }


    /// (`--tree-impostors`) A tree drawn as form `layer`'s impostor at its foot `pos`, turned
    /// `yaw` (the props' sense), its model scaled by `scale`; `dims` the form's top and reach
    /// (m at scale 1, `impostor_bake::form_dims`); `jitter` the leaf pipeline's tint jitter
    /// (-1..1); `tint` the card's (drawn while the impostors are not yet up).
    pub fn impostor(pos: [f32; 3], yaw: f32, scale: [f32; 3], layer: u32, dims: [f32; 2], jitter: f32, tint: u32) -> FarTree {
        let s = scale[0].max(scale[2]).max(1e-3);
        let ratio = (scale[2] / scale[0].max(1e-3)).clamp(0.7072, 1.4142);
        let code = (((ratio.log2() + 0.5) * 255.0).round() as u32).min(255);
        let turns = (yaw / std::f32::consts::TAU).rem_euclid(1.0);
        let yaw16 = ((turns * 65536.0).round() as u32) & 0xffff;
        let j = ((jitter.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u32;
        FarTree { pos, height: scale[1] * dims[0], crown: s * dims[1], tint, seed: yaw16 | (j << 16) | (code << 24), species: SPECIES_IMPOSTOR | ((layer & 0xfff) << IMPOSTOR_SHIFT) }
    }

    /// (`--tree-impostors`) A list tree the near tier does not draw (the walk refused it):
    /// nothing, as card or impostor.
    pub fn hidden(pos: [f32; 3]) -> FarTree {
        FarTree { pos, height: 0.0, crown: 0.0, tint: 0, seed: 0, species: SPECIES_IMPOSTOR }
    }

    /// (`--tree-impostors`) A tree of the round park crown (a ground cover park tree by its park
    /// model, a measured tree: the near tier draws them as street species' models, which leave the
    /// camera at their mid level's end too) as its form's impostor at its card's size, its yaw
    /// from its seed (the near tier's own replaces it: `FarTrees::patch`); None for the other
    /// forms, the baked canopy and a tagged tree.
    pub fn park_impostor(&self, layout: crate::impostor_bake::Layout) -> Option<FarTree> {
        if self.species & (SPECIES_FORM_MASK | SPECIES_BAKED | SPECIES_IMPOSTOR | SURVEY_CROWN) != 0 {
            return None;
        }
        let layer = layout.park(self.species >> SPECIES_MODEL_SHIFT)?;
        Some(FarTree { species: SPECIES_IMPOSTOR | (layer << IMPOSTOR_SHIFT), seed: (self.seed & 0xffff) | (128 << 16) | (128 << 24), ..*self })
    }
}

/// (`--crown-light`, hlod_trees.wgsl `ft_leaf_r`) A crown's leaf reflectance:
/// its luminance held in a measured leaf's range (LOPEX93 broadleaf and
/// conifer, `FT_LEAF_LUM`), its chroma (reflectance over luminance) its tint's
/// pulled `LEAF_PULL` of the way to a mature broadleaf leaf's (linear, about
/// 0.055 / 0.10 / 0.043: `FT_LEAF_CHROMA`).
pub const LEAF_LUM: [f32; 2] = [0.07, 0.11];
pub const LEAF_CHROMA: [f32; 3] = [0.64, 1.17, 0.50];
pub const LEAF_PULL: f32 = 0.6;

fn rgb(r: u8, g: u8, b: u8) -> u32 {
    r as u32 | ((g as u32) << 8) | ((b as u32) << 16) | (255 << 24)
}

fn hash(a: u32) -> u32 {
    let mut x = a.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^ (x >> 15)
}

/// (`--far-palms`) The species of the survey's palms: drawn as palms
/// (hlod_trees.wgsl `ft_palm`, `FT_PALM`) from where the street props' palms
/// fade out. Without the switch they keep species 0, a round crown.
pub const FAR_PALM: u32 = 7;

/// (`--far-palms`) A palm's fronds reach this share of its height (the street
/// props' palm, palm-v2.glb: 4.4 of its 10 model metres, at 4-6 m up): a far
/// palm's card is at least that wide, as the near palm it takes over from,
/// where the survey gives no crown (its 2.2 m default drew half-size crowns).
pub const FAR_PALM_REACH: f32 = 0.44;

/// List tree `i`'s card tint and seed (`street_trees_with`).
pub fn street_tree_tint(i: usize, palm: bool) -> (u32, u32) {
    let h = hash(i as u32 ^ 0x51ed);
    let g = 70 + (h % 30) as u8;
    (if palm { rgb(78, 96, 52) } else { rgb(52 + (h >> 8) as u8 % 16, g + 20, 40 + (h >> 16) as u8 % 14) }, h)
}

/// The street trees of the survey on the ground `ground` gives.
pub fn street_trees(js: &eo_props::JsProps, ground: &dyn Fn(f64, f64) -> f64) -> Vec<FarTree> {
    street_trees_with(js, ground, false)
}

/// `street_trees`, with the palms as `FAR_PALM` when `palms` (`--far-palms`).
pub fn street_trees_with(js: &eo_props::JsProps, ground: &dyn Fn(f64, f64) -> f64, palms: bool) -> Vec<FarTree> {
    let t = &js.trees;
    let n = if t.stride > 0 { t.data.len() / t.stride } else { 0 };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * t.stride;
        let (x, z) = (t.data[o] as f64 / 10.0, t.data[o + 1] as f64 / 10.0);
        let form = t.forms.get(t.data[o + 2] as usize).map(|s| s.as_str()).unwrap_or("tall");
        let crown = if t.stride > 3 && t.data[o + 3] > 0 { t.data[o + 3] as f32 / 10.0 } else { 0.0 };
        let height = if t.stride > 4 && t.data[o + 4] > 0 { t.data[o + 4] as f32 / 10.0 } else { 0.0 };
        let (dh, dc) = match form {
            "palm" => (11.0, 2.2),
            "columnar" => (9.0, 1.4),
            "small" => (5.0, 1.8),
            _ => (8.5, 2.8),
        };
        let height = if height > 1.0 { height } else { dh };
        let crown = if crown > 0.5 { (crown * 0.5).min(height * 0.6) } else { dc };
        let crown = if palms && form == "palm" { crown.max(FAR_PALM_REACH * height) } else { crown };
        let (tint, h) = street_tree_tint(i, form == "palm");
        let species = ((match form { "pollard" => 4, "mature" => 5, "round" => 6, _ => 0 }) << SPECIES_MODEL_SHIFT) | if palms && form == "palm" { FAR_PALM } else { 0 };
        out.push(FarTree { pos: [x as f32, ground(x, z) as f32, z as f32], height, crown, tint, seed: h, species });
    }
    out
}

pub fn park_tree(t: eo_landmarks::ground_cover::ParkTree) -> FarTree {
    let (h, cr, tint) = match t.species {
        "park-pine" => (17.0, 3.6, rgb(44, 66, 44)),
        "park-oak" => (11.0, 5.0, rgb(62, 82, 46)),
        _ => (13.0, 4.2, rgb(70, 92, 50)),
    };
    let k = t.scale.clamp(0.4, 2.0) as f32;
    let seed = hash((t.x * 10.0) as i64 as u32 ^ ((t.z * 10.0) as i64 as u32).rotate_left(16));
    FarTree { pos: [t.x as f32, t.y as f32, t.z as f32], height: h * k, crown: cr * k, tint, seed, species: park_model(t.species) << SPECIES_MODEL_SHIFT }
}

/// Match the near mesh's crown and mature size on a Golden Gate Park card.
pub fn apply_grove_form(t: &mut FarTree, form: eo_landmarks::park::GroveForm) {
    use eo_landmarks::vegetation::{FAR_TREE_ALBEDO, FAR_TREE_SIZE};
    let i = form.species as usize;
    t.height = FAR_TREE_SIZE[i].0 * form.height;
    t.crown = FAR_TREE_SIZE[i].1 * form.width;
    let c = FAR_TREE_ALBEDO[i].map(|l| (255.0 * eo_data::roof_colours::linear_to_srgb(l * form.tint)).round() as u8);
    t.tint = rgb(c[0],c[1],c[2]);
    t.species = u32::from(form.species) + 1;
}

/// A park tree's model in `cove_canopy::SPECIES` (one-based).
fn park_model(species: &str) -> u32 {
    match species {
        "park-oak" => 1,
        "park-pine" => 3,
        _ => 2,
    }
}

/// The far tier's far-species context (`--no-far-species`): the Presidio's green.
fn presidio_green(cover: &eo_landmarks::ground_cover::GroundCover, g3: &eo_landmarks::vegetation::Gg3) -> Option<usize> {
    g3.far_species
        .then(|| {
            let (lat, lon) = eo_landmarks::vegetation::PRESIDIO_POINT;
            let (px, pz) = eo_landmarks::vegetation::game_xz(lat, lon);
            cover.largest_park_holding(px, pz)
        })
        .flatten()
}

/// One park tree of the ground cover as a far card: None on the beach sand
/// (`--no-cliff-rock-cover`); a coastal tree of the mapped woods or the
/// Presidio in its species' form (`--no-far-species`); else the round park
/// crown (`park_tree`). Each keeps its baked canopy model.
fn far_park_tree(cover: &eo_landmarks::ground_cover::GroundCover, t: eo_landmarks::ground_cover::ParkTree, g3: &eo_landmarks::vegetation::Gg3, presidio: Option<usize>, y_at: &dyn Fn(f64, f64) -> f64) -> Option<FarTree> {
    // the shore distance: the citywide shore field once the app installs it,
    // else the nearest drawn sea within the reach that matters here.
    let shore = || eo_landmarks::vegetation::shore_distance(t.x, t.z).unwrap_or_else(|| shore_estimate(t.x, t.z, y_at));
    // round 3 (`--no-cliff-rock-cover`): not on the beach sand the ground tone
    // draws past a mapped beach's ring (the near tier's own test).
    if g3.cliff_rock_cover && cover.near_mapped_beach(t.x, t.z) && cover.on_beach_sand(t.x, t.z, shore(), t.y) {
        return None;
    }
    if g3.far_species && (cover.tree_class_at(t.x, t.z) == 1 || presidio.is_some_and(|i| cover.in_green(i, t.x, t.z))) {
        let seed = hash((t.x * 10.0) as i64 as u32 ^ ((t.z * 10.0) as i64 as u32).rotate_left(16));
        let shore = shore();
        let draw = eo_landmarks::vegetation::hash((t.x * 8.0) as i64, (t.z * 8.0) as i64, 91);
        let (sp, h, cr, c) = eo_landmarks::vegetation::far_form(t.x, t.z, shore, draw);
        let species = (sp as u32 + 1) | (park_model(t.species) << SPECIES_MODEL_SHIFT);
        let (pos, tint) = ([t.x as f32, t.y as f32, t.z as f32], rgb(c[0], c[1], c[2]));
        // (`--park-tree-pictures`) the near tier's own model at its size and turn
        let (_, s, hf) = eo_landmarks::vegetation::coastal_tree(t.x, t.z, shore, draw);
        let own = eo_landmarks::vegetation::hash((t.x * 8.0) as i64, (t.z * 8.0) as i64, 92) as f32;
        if let Some(picture) = crate::tree_impostors::park_pictures::far_tree(sp, pos, t.yaw as f32, [s, s * hf, s], own, tint) {
            return Some(picture);
        }
        return Some(FarTree { pos, height: h, crown: cr, tint, seed, species });
    }
    Some(park_tree(t))
}

const COVE_TREE_CAPACITY: u32 = 4096;

fn black_point_bounds() -> ([f64; 2], [f64; 2]) {
    (eo_data::groundscale::plan([-905.0, -3349.0]), eo_data::groundscale::plan([-607.0, -3100.0]))
}

/// Fill the mapped Black Point woods at the same sampling density as the near
/// trees. A single 512 m gathering area otherwise shares its 150-tree limit
/// between the entire hillside and the neighbouring park. Keep existing stems.
pub fn fill_black_point(
    trees: &mut Vec<FarTree>,
    cover: &eo_landmarks::ground_cover::GroundCover,
    ground: &dyn Fn(f64, f64) -> f64,
    blocked: &dyn Fn(f64, f64) -> bool,
) {
    let ([x0, z0], [x1, z1]) = black_point_bounds();
    let g3 = eo_landmarks::vegetation::gg3();
    let presidio = presidio_green(cover, &g3);
    let key = |x: f32, z: f32| (x.to_bits(), z.to_bits());
    let mut existing = std::collections::HashSet::new();
    for t in trees.iter().filter(|t| (x0..x1).contains(&(t.pos[0] as f64)) && (z0..z1).contains(&(t.pos[2] as f64))) {
        existing.insert(key(t.pos[0], t.pos[2]));
    }
    let mut z = z0;
    while z < z1 {
        let mut x = x0;
        while x < x1 {
            for t in cover.park_trees(x, z, (x + 64.0).min(x1), (z + 64.0).min(z1), ground, blocked) {
                if cover.tree_class_at(t.x, t.z) == 1 && existing.insert(key(t.x as f32, t.z as f32)) {
                    trees.extend(far_park_tree(cover, t, &g3, presidio, ground));
                }
            }
            x += 64.0;
        }
        z += 64.0;
    }
}

/// The ground cover's block before `--no-far-tree-density`: 512 m, where its
/// cap of 150 trees a call (ground_cover.rs `MAX_NEAR`) held every stand to
/// about 5.7 trees a game hectare (about 3.7 a real one).
pub const PARK_BLOCK_OLD_M: f64 = 512.0;
/// The block the distant park trees are sampled in: the street tile
/// (`eo_street::STREET_TILE_M`, 128 m), the block the near tier (eo-app
/// props.rs) samples the same ground cover in, so both tiers sample the same
/// world-anchored lattice in the same blocks. The 14 m lattice puts at most
/// about 84 points in it, below the ground cover's cap (the test
/// `the_street_tile_block_is_below_the_ground_covers_cap` reads the cap from
/// ground_cover.rs's behaviour), so a stand keeps its class rule's density.
///
/// For scale, in real metres (the plan is drawn at 1.25, so a 14 m game
/// lattice is 11.2 m real, one point per 125 real m2): at most about 80
/// trees a real hectare, class 1 woods (chance 0.86) about 69. The Presidio
/// Trust's forestry fact sheet (June 2023) gives the historic forest as
/// about 75,000 trees on 306 acres (about 600 a hectare) and thins
/// reforested stands to about 50 trees an acre (about 124 a hectare) when
/// mature, so the lattice stays below either.
pub const PARK_BLOCK_M: f64 = eo_street::STREET_TILE_M;

/// The park trees of the ground cover over [x0, x1) x [z0, z1), in
/// `PARK_BLOCK_M` blocks (`PARK_BLOCK_OLD_M` with `--no-far-tree-density`).
pub fn park_trees(cover: &eo_landmarks::ground_cover::GroundCover, x0: f64, z0: f64, x1: f64, z1: f64, y_at: &(dyn Fn(f64, f64) -> f64 + Sync), blocked: &(dyn Fn(f64, f64) -> bool + Sync)) -> Vec<FarTree> {
    park_trees_in(cover, x0, z0, x1, z1, y_at, blocked, if crate::far_city::FarCity::current().tree_density { PARK_BLOCK_M } else { PARK_BLOCK_OLD_M })
}

/// `park_trees` with block side `b`.
#[allow(clippy::too_many_arguments)]
/// How far the drawn sea is from (x, z) (m): the nearest of 16 rays, in
/// 6 m steps out to `SHORE_REACH_M`, that meets ground under the sea plus
/// 0.3 m (the far tier's `blocked` water test); 1 km when none does. The
/// far tier reads it before the app installs the shore field
/// (`eo_landmarks::vegetation::install_shore_distance`): the bluff cypress
/// mix and the beach-sand test need only the first 240 m.
pub const SHORE_REACH_M: f64 = 252.0;
pub fn shore_estimate(x: f64, z: f64, y_at: &dyn Fn(f64, f64) -> f64) -> f64 {
    let sea = eo_water::SEA_LEVEL_Y + 0.3;
    let mut best = 1e3f64;
    for k in 0..16 {
        let (sn, cs) = (k as f64 * std::f64::consts::TAU / 16.0).sin_cos();
        let mut d = 6.0;
        while d <= SHORE_REACH_M.min(best) {
            if y_at(x + cs * d, z + sn * d) < sea {
                best = best.min(d);
                break;
            }
            d += 6.0;
        }
    }
    best
}

pub fn park_trees_in(cover: &eo_landmarks::ground_cover::GroundCover, x0: f64, z0: f64, x1: f64, z1: f64, y_at: &(dyn Fn(f64, f64) -> f64 + Sync), blocked: &(dyn Fn(f64, f64) -> bool + Sync), b: f64) -> Vec<FarTree> {
    #[allow(non_snake_case)]
    let B = b;
    let mut blocks = vec![];
    let mut z = (z0 / B).floor() * B;
    while z < z1 {
        let mut x = (x0 / B).floor() * B;
        while x < x1 {
            blocks.push((x, z));
            x += B;
        }
        z += B;
    }
    // round 3 (`--no-far-species`): the coastal trees of the mapped woods and the
    // Presidio as the near tier draws them (its species, sizes and leaf colour; the
    // card's form by species, hlod_trees.wgsl), instead of round park trees.
    let g3 = eo_landmarks::vegetation::gg3();
    let presidio = presidio_green(cover, &g3);
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 8);
    let chunk = blocks.len().div_ceil(threads).max(1);
    let parts: Vec<Vec<FarTree>> = std::thread::scope(|s| {
        let hs: Vec<_> = blocks
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    let mut out = vec![];
                    for &(x, z) in c {
                        for t in cover.park_trees(x, z, x + B, z + B, y_at, blocked) {
                            out.extend(far_park_tree(cover, t, &g3, presidio, y_at));
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.into_iter().flatten().collect()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    range: [f32; 4],
}

/// Side of a tree block, metres: the unit the GPU culls (frustum, near
/// distance, the occlusion pyramid) before any tree's vertices run.
pub const BLOCK_M: f32 = 128.0;
/// Blocks the table holds (the city has about 3,000 with trees).
pub const MAX_BLOCKS: u32 = 16_384;

/// One block of trees: a contiguous run of the list and its box.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct TreeBlock {
    pub min: [f32; 3],
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// The tree list ordered by block, and its blocks (`into_blocks`).
#[derive(Clone, Debug, Default)]
pub struct FarTreeList {
    pub trees: Vec<FarTree>,
    pub blocks: Vec<TreeBlock>,
    /// (`--tree-impostors`) each tree's index in the street tree list (`u32::MAX`: not a list
    /// tree), by which `FarTrees::patch` finds it; empty without (`into_blocks`).
    pub street_ids: Vec<u32>,
    canopy: std::collections::VecDeque<cove_canopy::Level>,
}

impl FarTreeList {
    pub fn bake_park_crowns(&mut self, root: &std::path::Path, js: &eo_props::JsProps, habitat: bool) {
        let bake = if habitat { cove_canopy::bake_habitat } else { cove_canopy::bake_park };
        match bake(root, &js.consts["vegetationAtlas"]) {
            Ok(levels) => {
                self.canopy.extend(levels);
                let mut count = 0;
                for tree in &mut self.trees {
                    if tree.species & SURVEY_CROWN != 0 {
                        tree.species |= SPECIES_BAKED;
                        if habitat { tree.species |= HABITAT_CROWN; }
                        count += 1;
                    }
                }
                eprintln!("park canopy: {count} measured crowns use side, oblique and overhead mesh views");
            }
            Err(err) => {
                for tree in &mut self.trees {
                    if tree.species & SURVEY_CROWN != 0 {
                        let ratio = ((tree.seed >> 10) & 1023) as f32 / 1023.0;
                        tree.crown *= ratio.sqrt();
                        tree.species &= !(SURVEY_CROWN | FORKED_CROWN | HABITAT_CROWN);
                    }
                }
                eprintln!("park crown views unavailable ({err:#}); using distant silhouettes");
            }
        }
    }

    pub fn bake_black_point_canopy(&mut self, root: &std::path::Path, js: &eo_props::JsProps) {
        let ([x0, z0], [x1, z1]) = black_point_bounds();
        match cove_canopy::bake(root, &js.consts["vegetationAtlas"]) {
            Ok(levels) => {
                for t in &mut self.trees {
                    if t.species & SURVEY_CROWN == 0 && t.species >> SPECIES_MODEL_SHIFT != 0 && (t.species & SPECIES_FORM_MASK) != FAR_PALM && (x0..x1).contains(&(t.pos[0] as f64)) && (z0..z1).contains(&(t.pos[2] as f64)) {
                        t.species |= SPECIES_BAKED;
                    }
                }
                self.canopy = levels;
            }
            Err(e) => eprintln!("Black Point canopy unavailable ({e:#}); using the distant tree silhouettes"),
        }
    }
}

/// Orders the trees by `BLOCK_M` block and makes the block table (on the
/// gathering thread, not the render thread). A block's box holds every card
/// of its trees: the crown's half width round the trunk, from its base to its top.
pub fn into_blocks(trees: Vec<FarTree>) -> FarTreeList {
    into_blocks_with(trees, vec![], 0.0)
}

/// `into_blocks`, each tree's street list index in `ids` (empty: none kept) kept beside it, and
/// (`--tree-impostors`) each box grown by `pad` metres round and a fifth of its height up, for the
/// trees `FarTrees::patch` moves or resizes to the near tier's own place and size.
pub fn into_blocks_with(trees: Vec<FarTree>, ids: Vec<u32>, pad: f32) -> FarTreeList {
    let key = |t: &FarTree| ((t.pos[2] / BLOCK_M).floor() as i32, (t.pos[0] / BLOCK_M).floor() as i32);
    let keep = !ids.is_empty();
    let mut pairs: Vec<(FarTree, u32)> = trees.into_iter().enumerate().map(|(i, t)| (t, ids.get(i).copied().unwrap_or(u32::MAX))).collect();
    pairs.truncate(CAPACITY as usize);
    pairs.sort_by_key(|p| key(&p.0));
    let (mut trees, mut ids): (Vec<FarTree>, Vec<u32>) = pairs.into_iter().unzip();
    if !keep {
        ids.clear();
    }
    let mut blocks: Vec<TreeBlock> = vec![];
    let mut last = None;
    for (i, t) in trees.iter().enumerate() {
        let k = key(t);
        let (lo, hi) = ([t.pos[0] - t.crown - pad, t.pos[1] - pad, t.pos[2] - t.crown - pad], [t.pos[0] + t.crown + pad, t.pos[1] + t.height * if pad > 0.0 { 1.2 } else { 1.0 } + pad, t.pos[2] + t.crown + pad]);
        match blocks.last_mut() {
            Some(b) if last == Some(k) => {
                for a in 0..3 {
                    b.min[a] = b.min[a].min(lo[a]);
                    b.max[a] = b.max[a].max(hi[a]);
                }
                b.count += 1;
            }
            _ => {
                blocks.push(TreeBlock { min: lo, first: i as u32, max: hi, count: 1 });
                last = Some(k);
            }
        }
    }
    blocks.truncate(MAX_BLOCKS as usize);
    if let Some(b) = blocks.last() {
        trees.truncate((b.first + b.count) as usize);
        ids.truncate(trees.len());
    }
    FarTreeList { trees, blocks, street_ids: ids, canopy: Default::default() }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    planes: [[f32; 4]; 6],
    view_proj: [[f32; 4]; 4],
    /// The camera; w the near distance (`NEAR_M`, `CROWN_NEAR_M` under `--tree-crowns`).
    cam: [f32; 4],
    /// x the blocks, y 1 under `--tree-crowns` (the near distance in 3D, not on the ground).
    counts: [u32; 4],
    /// the bounded list's guards (bounds.rs): the widened frustum, and x the ring's reach, y 1 to count them.
    wide: [[f32; 4]; 6],
    guard: [f32; 4],
}

pub const WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_trees.wgsl"));
pub const CULL_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_trees_cull.wgsl"));
/// The cull without multi-draw-indirect-count (appended to `CULL_WGSL`).
pub const LIST_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_trees_list.wgsl"));

/// The far trees' draw shader: the far layer's city shader (lighting:
/// `look::city_shader_source_far`), the baked canopy's and `FarTree::species`'s
/// constants, hlod_trees.wgsl, and the path's part. A tree's index is the
/// instance's own, or (`fallback`) the cull's list. The card's discards sit
/// before the lighting on the compact path (as they always did), and after it
/// (`late_discard`) on the paths without the count (the fallback's list, the
/// Black Point grove alone), the paths of the adapters (Metal) where a discard
/// ends the invocation and leaves the light's screen derivatives undefined (ft_shade).
pub fn draw_shader_source(fallback: bool, late_discard: bool) -> String {
    draw_shader_source_with(fallback, late_discard, false)
}

/// `draw_shader_source`, and (`--tree-impostors`, `impostors`) a tree tagged `SPECIES_IMPOSTOR`
/// left out once the impostors draw (the `ti:` block, its flag `ft_ti` at binding 4). Off: the
/// text as before, byte for byte.
pub fn draw_shader_source_with(fallback: bool, late_discard: bool, impostors: bool) -> String {
    volume_source(fallback, late_discard, impostors, crate::props_lib2::tree_volume::enabled())
}

fn volume_source(fallback: bool, late_discard: bool, impostors: bool, volume: bool) -> String {
    let ti = if impostors { format!("const FT_IMPOSTOR: u32 = {SPECIES_IMPOSTOR}u;\n@group(2) @binding(4) var<uniform> ft_ti: vec4<f32>;\n") } else { String::new() };
    let index = if fallback {
        "@group(2) @binding(3) var<storage, read> ft_list: array<u32>;\nfn ft_index(ii: u32) -> u32 { return ft_list[ii]; }\n"
    } else {
        "fn ft_index(ii: u32) -> u32 { return ii; }\n"
    };
    let wgsl = crate::props::marker_select(&WGSL, "ti", impostors);
    let wgsl = crate::props::marker_select(&wgsl, "volume", volume);
    let size_count = eo_landmarks::vegetation::FAR_TREE_SIZE.len();
    let sizes = eo_landmarks::vegetation::FAR_TREE_SIZE.map(|(h, r)| format!("vec2<f32>({h:.3}, {r:.3})")).join(", ");
    crate::look::sf_select(&format!(
        "{}\nconst FT_TREE_SIZE = array<vec2<f32>, {size_count}>({sizes});\nconst FT_VIEWS: u32 = {}u;\nconst FT_NORMALS: i32 = {};\nconst FT_FORM_MASK: u32 = {SPECIES_FORM_MASK}u;\nconst FT_PARK_PALM: u32 = {FORM_PALM}u;\nconst FT_BAKED: u32 = {SPECIES_BAKED}u;\nconst FT_MODEL_SHIFT: u32 = {SPECIES_MODEL_SHIFT}u;\nconst FT_SURVEY: u32 = {SURVEY_CROWN}u;\nconst FT_HABITAT: u32 = {HABITAT_CROWN}u;\nconst FT_FORKED: u32 = {FORKED_CROWN}u;\nconst FT_PARK_FIRST: u32 = {first}u;\nconst FT_PARK_NORMALS: i32 = {normal};\nconst FT_LEAF_LUM: vec2<f32> = vec2<f32>({:?}, {:?});\nconst FT_LEAF_CHROMA: vec3<f32> = vec3<f32>({:?}, {:?}, {:?});\nconst FT_LEAF_PULL: f32 = {:?};\n{ti}{wgsl}\n{index}const FT_LATE_DISCARD: bool = {late_discard};\n",
        crate::look::city_shader_source_far(),
        cove_canopy::VIEWS,
        cove_canopy::LAYERS,
        LEAF_LUM[0],
        LEAF_LUM[1],
        LEAF_CHROMA[0],
        LEAF_CHROMA[1],
        LEAF_CHROMA[2],
        LEAF_PULL,
        first = cove_canopy::PARK_FIRST,
        normal = cove_canopy::PARK_LAYERS
    ))
}

/// Instances the buffer holds (the city has about 155,000).
pub const CAPACITY: u32 = 262_144;
/// Bytes of the tree list written a frame while it streams in.
pub const WRITE_BYTES_PER_FRAME: usize = 512 << 10;

pub struct FarTrees {
    local_only: bool,
    cove_detail: bool,
    capacity: u32,
    /// `--tree-crowns`: the cards from the props' 3D hand-over, facing the eye.
    crowns: bool,
    canopy: wgpu::Texture,
    pending_canopy: std::sync::Mutex<std::collections::VecDeque<cove_canopy::Level>>,
    pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    buf: wgpu::Buffer,
    block_buf: wgpu::Buffer,
    cull_params: wgpu::Buffer,
    cmd_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    /// The list in the count emulation (no MULTI_DRAW_INDIRECT_COUNT), registered at attach.
    counted: std::sync::OnceLock<crate::counted::CountedLists>,
    cull_plain: wgpu::ComputePipeline,
    cull_hzb: wgpu::ComputePipeline,
    /// (the resident lab) the culls' and the draw's builder, kept.
    lab: crate::lab::Builder<LabFarTrees>,
    cull_bg: wgpu::BindGroup,
    /// Without multi-draw-indirect-count: the plain and HZB culls that list
    /// the kept trees, and the one draw (6 vertices, the kept trees) they fill (`draw`).
    list: Option<(wgpu::ComputePipeline, wgpu::ComputePipeline, wgpu::Buffer)>,
    /// Trees and blocks drawn (set once the whole list is on the GPU).
    count: std::sync::atomic::AtomicU32,
    blocks: std::sync::atomic::AtomicU32,
    /// The list (trees, then blocks) still to write, and how far it is written.
    pending: std::sync::Mutex<Option<(Vec<u8>, usize, u32, u32)>>,
    pub bytes: u64,
    /// Frames updated (the fade dither's phase).
    frame: std::sync::atomic::AtomicU32,
    /// The phase held (`set_phase_frozen`): every update draws the same screen door.
    phase_frozen: std::sync::atomic::AtomicBool,
    /// (`--tree-impostors`) the impostors' pipeline (None without the switch or BC7), the card
    /// shader's flag that they draw (`ft_ti`), the fallback's list (their group binds it), each
    /// street list tree's slot in the buffer (`FarTreeList::street_ids`), and the patches
    /// (`patch`) waiting for the list to be written.
    impostors: Option<crate::tree_impostors::TreeImpostors>,
    ti_flag: Option<wgpu::Buffer>,
    list_buf: Option<wgpu::Buffer>,
    slots: std::sync::Mutex<Vec<u32>>,
    /// (`--tree-impostors`) the other tagged trees' slots by their place (`PatchKey::At`).
    at_slots: std::sync::Mutex<std::collections::HashMap<[u32; 2], u32>>,
    /// (`--tree-impostors`) the list as on the GPU, for `patch`'s runs.
    mirror: std::sync::Mutex<Vec<FarTree>>,
    patches: std::sync::Mutex<Vec<(PatchKey, FarTree)>>,
    /// (`--tree-impostors`) the far sun map's casters changed (the impostors came up, or the
    /// estimates moved the trees): far_shadow.rs draws its rings again (`take_shadow_stale`).
    shadow_stale: std::sync::atomic::AtomicBool,
}

/// (the resident lab) The far trees' pipelines: the cull (plain, HZB), the list culls (no
/// multi-draw count), the draw, and (`--tree-impostors`) the impostors'.
pub(crate) struct LabFarTrees {
    cull: [wgpu::ComputePipeline; 2],
    list: Option<(wgpu::ComputePipeline, wgpu::ComputePipeline)>,
    draw: wgpu::RenderPipeline,
    impostors: Option<crate::tree_impostors::LabImpostors>,
}

impl FarTrees {
    /// (the resident lab) The pipelines built again from the shader sources in force.
    pub(crate) fn lab_pipes_build(&self) -> Option<LabFarTrees> {
        let mut p = self.lab.as_ref()?();
        p.impostors = self.impostors.as_ref().and_then(|t| t.lab_pipes_build());
        Some(p)
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: LabFarTrees) -> LabFarTrees {
        use std::mem::replace as r;
        let [plain, hzb] = p.cull;
        let list = match (p.list, self.list.as_mut()) {
            (Some((a, b)), Some(l)) => Some((r(&mut l.0, a), r(&mut l.1, b))),
            (n, _) => n,
        };
        LabFarTrees {
            cull: [r(&mut self.cull_plain, plain), r(&mut self.cull_hzb, hzb)],
            list,
            draw: r(&mut self.pipeline, p.draw),
            impostors: match (p.impostors, self.impostors.as_mut()) {
                (Some(n), Some(t)) => Some(t.lab_pipes_swap(n)),
                (n, _) => n,
            },
        }
    }
}

/// (`--tree-impostors`) Which far tree a patch replaces: a street list tree by its index in the
/// list, or another tagged tree (a park or measured tree) by its foot's x and z (f32 bits: the
/// near tier and the far list place it from the same numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PatchKey {
    Street(u32),
    At([u32; 2]),
}

impl PatchKey {
    pub fn at(x: f32, z: f32) -> Self {
        PatchKey::At([x.to_bits(), z.to_bits()])
    }
}

pub struct FarTreesInit<'a> {
    pub local_only: bool,
    pub cove_detail: bool,
    pub park_crowns: u32,
    pub canopy: bool,
    pub device: &'a wgpu::Device,
    pub draw_bgl: &'a wgpu::BindGroupLayout,
    pub main_bgl: &'a wgpu::BindGroupLayout,
    /// The occlusion pyramid's layout (`occlusion.late_bgl`).
    pub late_bgl: &'a wgpu::BindGroupLayout,
    pub sample_count: u32,
    pub debug_ids: bool,
    /// No multi-draw-indirect-count: one draw over a list the cull writes.
    pub fallback: bool,
    /// Place card alpha discards after lighting (for the non-compact fallback / cove-only paths).
    pub late_discard: bool,
    /// (`--tree-impostors`, `tree_impostors::enabled`) the tagged trees as impostors.
    pub impostors: bool,
}

impl FarTrees {
    /// The pipelines and empty buffers of `CAPACITY` trees and `MAX_BLOCKS`
    /// blocks; the list comes later (`supply`, `pump`).
    pub fn new(i: &FarTreesInit) -> Self {
        let d = i.device;
        use wgpu::BufferUsages as U;
        let buffer = |label: &str, size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        // the Black Point grove alone, as one instanced draw, where the fallback's
        // list (which draws every tree without the count) is not built
        let local_only = i.local_only && !i.fallback;
        let capacity = if local_only { (u32::from(i.cove_detail) * COVE_TREE_CAPACITY + i.park_crowns).max(1) } else { CAPACITY };
        let size = capacity as u64 * std::mem::size_of::<FarTree>() as u64;
        let buf = buffer("hlod-far-trees", size, U::STORAGE | U::COPY_DST);
        let params = buffer("hlod-far-tree-params", 16, U::UNIFORM | U::COPY_DST);
        let block_bytes = MAX_BLOCKS as u64 * std::mem::size_of::<TreeBlock>() as u64;
        let block_buf = buffer("hlod-far-tree-blocks", block_bytes, U::STORAGE | U::COPY_DST);
        let cull_params = buffer("hlod-far-tree-cull-params", std::mem::size_of::<CullParams>() as u64, U::UNIFORM | U::COPY_DST);
        let cmd_buf = buffer("hlod-far-tree-draws", MAX_BLOCKS as u64 * 16, U::STORAGE | U::INDIRECT | U::COPY_DST); // COPY_DST: the count emulation and the bounded draws zero it
        // [0] commands, [1] trees, [2] blocks in the frustum, [3] occluded, [4] [5] the bounded list's guards.
        let count_buf = buffer("hlod-far-tree-counts", 32, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let layers = if i.park_crowns > 0 { cove_canopy::PARK_FIRST + 2 * cove_canopy::PARK_LAYERS } else if i.canopy { 2 * cove_canopy::LAYERS } else { 1 };
        let side = if layers > 1 { cove_canopy::SIDE } else { 1 };
        let canopy = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("Distant tree views"), size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: layers },
            mip_level_count: if layers > 1 { cove_canopy::LEVELS } else { 1 }, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
        });
        let canopy_view = canopy.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        // the fallback's list of kept trees (one index each) and its one draw
        let list_buf = i.fallback.then(|| buffer("hlod-far-tree-list", CAPACITY as u64 * 4, U::STORAGE));
        let list_buf_keep = list_buf.clone();
        let draw_buf = i.fallback.then(|| {
            use wgpu::util::DeviceExt;
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hlod-far-tree-draw"), contents: bytemuck::cast_slice(&[6u32, 0, 0, 0]), usage: U::STORAGE | U::INDIRECT | U::COPY_DST })
        });
        let ro = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let mut draw_entries = vec![
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: vf, ty: ro, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            // the baked Black Point canopy (a 1 x 1 stand-in without `canopy`)
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false,
            }, count: None },
        ];
        if i.fallback {
            // the fallback's list of kept trees (`draw_shader_source`'s `ft_list`)
            draw_entries.push(wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX, ty: ro, count: None });
        }
        // (`--tree-impostors`) the impostors' pipeline (the whole list, not the grove alone), and the
        // card shader's flag that they draw
        let impostors = (i.impostors && !local_only)
            .then(|| {
                crate::tree_impostors::TreeImpostors::new(&crate::tree_impostors::TreeImpostorsInit {
                    device: d,
                    draw_bgl: i.draw_bgl,
                    main_bgl: i.main_bgl,
                    sample_count: i.sample_count,
                    debug_ids: i.debug_ids,
                    fallback: i.fallback,
                    late_discard: i.late_discard,
                })
            })
            .flatten();
        let ti_flag = impostors.as_ref().map(|_| buffer("hlod-far-tree-impostor-flag", 16, U::UNIFORM | U::COPY_DST));
        if ti_flag.is_some() {
            draw_entries.push(wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None });
        }
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hlod-far-trees-bgl"), entries: &draw_entries });
        let mut bg_entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&canopy_view) },
        ];
        if let Some(l) = &list_buf {
            bg_entries.push(wgpu::BindGroupEntry { binding: 3, resource: l.as_entire_binding() });
        }
        if let Some(f) = &ti_flag {
            bg_entries.push(wgpu::BindGroupEntry { binding: 4, resource: f.as_entire_binding() });
        }
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hlod-far-trees-bg"), layout: &bgl, entries: &bg_entries });
        // Cull: group 0 its own, group 1 the pyramid (the hzb variant), as the far cells' (hlod.rs).
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let st = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let mut cull_entries = vec![entry(0, wgpu::BufferBindingType::Uniform), entry(1, st(true)), entry(2, st(false)), entry(3, st(false))];
        if i.fallback {
            cull_entries.extend([entry(4, st(false)), entry(5, st(false))]);
        }
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hlod-far-tree-cull-bgl"), entries: &cull_entries });
        let mut cull_bind = vec![
            wgpu::BindGroupEntry { binding: 0, resource: cull_params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: block_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: cmd_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: count_buf.as_entire_binding() },
        ];
        if let (Some(l), Some(dr)) = (&list_buf, &draw_buf) {
            cull_bind.extend([wgpu::BindGroupEntry { binding: 4, resource: l.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: dr.as_entire_binding() }]);
        }
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hlod-far-tree-cull-bg"), layout: &cull_bgl, entries: &cull_bind });
        // (the resident lab keeps this builder to build the culls and the draw again)
        let has_list = draw_buf.is_some();
        let (lab_pipes, lab) = {
            let (d, cull_bgl, late_bgl, draw_bgl, main_bgl, bgl) = (d.clone(), cull_bgl.clone(), i.late_bgl.clone(), i.draw_bgl.clone(), i.main_bgl.clone(), bgl.clone());
            let (fallback, late_discard, sample_count, debug_ids, ti) = (i.fallback, i.late_discard, i.sample_count, i.debug_ids, ti_flag.is_some());
            crate::lab::built(move || {
        let d = &d;
        let plain_tail = "fn tc_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool { return false; }\n";
        let hzb_tail = format!(
            "struct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn tc_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return hzb_occluded(mn, mx, tc.view_proj, hzb_info.screen.xy); }}\n",
            crate::occlusion::OCCLUSION_WGSL
        );
        let plain_src = format!("{CULL_WGSL}\n{plain_tail}");
        let hzb_src = format!("{CULL_WGSL}\n{hzb_tail}");
        let cmod = |label: &str, src: String| crate::pipeline_threads::module(&d, Some(label), &src);
        let (pm, hm) = (cmod("hlod_trees_cull.wgsl", plain_src), cmod("hlod_trees_cull.wgsl (hzb)", hzb_src));
        let lay_p = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-far-tree-cull-layout"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let lay_h = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-far-tree-cull-hzb-layout"), bind_group_layouts: &[Some(&cull_bgl), Some(&late_bgl)], immediate_size: 0 });
        let compute = |m: &wgpu::ShaderModule, l: &wgpu::PipelineLayout, label: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(l), module: m, entry_point: Some("tree_cull"), compilation_options: Default::default(), cache: None })
        };
        let cull_plain = compute(&pm, &lay_p, "hlod_tree_cull");
        let cull_hzb = compute(&hm, &lay_h, "hlod_tree_cull (hzb)");
        let list = has_list.then(|| {
            let lm = cmod("hlod_trees_list.wgsl", format!("{CULL_WGSL}\n{LIST_WGSL}\n{plain_tail}"));
            let lhm = cmod("hlod_trees_list.wgsl (hzb)", format!("{CULL_WGSL}\n{LIST_WGSL}\n{hzb_tail}"));
            let p = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("hlod_tree_cull (list)"), layout: Some(&lay_p), module: &lm, entry_point: Some("tree_cull_list"), compilation_options: Default::default(), cache: None });
            let ph = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("hlod_tree_cull (list hzb)"), layout: Some(&lay_h), module: &lhm, entry_point: Some("tree_cull_list"), compilation_options: Default::default(), cache: None });
            (p, ph)
        });
        let module = crate::pipeline_threads::module(&d, Some("hlod_trees.wgsl"), &draw_shader_source_with(fallback, late_discard || local_only, ti));
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-far-trees-layout"), bind_group_layouts: &[Some(&draw_bgl), Some(&main_bgl), Some(&bgl)], immediate_size: 0 });
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hlod-far-trees"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("far_tree_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if debug_ids { "far_tree_fs_ids" } else { "far_tree_fs" }),
                compilation_options: Default::default(),
                targets: if debug_ids { &targets_ids } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        });
        LabFarTrees { cull: [cull_plain, cull_hzb], list, draw: pipeline, impostors: None }
            })
        };
        let LabFarTrees { cull: [cull_plain, cull_hzb], list, draw: pipeline, .. } = lab_pipes;
        let list = draw_buf.zip(list).map(|(dr, (p, ph))| (p, ph, dr));
        let bytes = size + block_bytes + MAX_BLOCKS as u64 * 16 + 16 + 32 + std::mem::size_of::<CullParams>() as u64 + if i.fallback { CAPACITY as u64 * 4 + 16 } else { 0 };
        Self {
            pipeline,
            lab,
            bg,
            params,
            buf,
            block_buf,
            cull_params,
            cmd_buf,
            count_buf,
            counted: std::sync::OnceLock::new(),
            cull_plain,
            cull_hzb,
            cull_bg,
            local_only,
            cove_detail: i.cove_detail,
            capacity,
            crowns: eo_props::eztree::tree_crowns_enabled(),
            canopy,
            pending_canopy: Default::default(),
            list,
            count: std::sync::atomic::AtomicU32::new(0),
            blocks: std::sync::atomic::AtomicU32::new(0),
            pending: std::sync::Mutex::new(None),
            bytes: bytes + if layers > 1 { cove_canopy::BYTES / (2 * cove_canopy::LAYERS as u64) * layers as u64 } else { 4 } + impostors.as_ref().map_or(0, |t| t.bytes + 16),
            frame: std::sync::atomic::AtomicU32::new(0),
            phase_frozen: std::sync::atomic::AtomicBool::new(false),
            impostors,
            ti_flag,
            list_buf: list_buf_keep,
            slots: Default::default(),
            at_slots: Default::default(),
            mirror: Default::default(),
            patches: Default::default(),
            shadow_stale: Default::default(),
        }
    }

    /// (`--tree-impostors`, far_shadow.rs) The tagged trees as the far sun map's casters.
    pub fn encode_far_shadow(&self, device: &wgpu::Device, pass: &mut wgpu::RenderPass<'_>, views: &wgpu::Buffer, view_size: u64, offset: u32, albedo: bool) {
        if let Some(t) = &self.impostors {
            t.encode_far_shadow(device, pass, views, view_size, offset, &self.buf, self.count(), albedo);
        }
    }

    /// (`--tree-impostors`) The impostors' pipeline, when drawn.
    pub fn impostors(&self) -> Option<&crate::tree_impostors::TreeImpostors> {
        self.impostors.as_ref()
    }

    /// (`--tree-impostors`) The baked set (`impostor_bake::load_or_bake`), each form's props
    /// sphere in `fades`; written by `pump`. Returns the bytes allocated.
    pub fn supply_impostors(&self, device: &wgpu::Device, set: crate::impostor_bake::ImpostorSet, fades: &[[f32; 4]]) -> u64 {
        match &self.impostors {
            Some(t) => t.supply(device, &self.buf, self.list_buf.as_ref(), set, fades),
            None => 0,
        }
    }

    /// (`--tree-impostors`) Trees as the near tier draws them (`FarTree::impostor`, or
    /// `FarTree::hidden` for a list tree the walk refused), written in place of the list's own
    /// (now, or once the list is written).
    pub fn patch(&self, queue: &wgpu::Queue, trees: &[(PatchKey, FarTree)]) {
        if self.impostors.is_none() || trees.is_empty() {
            return;
        }
        if !self.idle() || self.count() == 0 {
            self.patches.lock().unwrap().extend_from_slice(trees);
            return;
        }
        self.write_patches(queue, trees);
    }

    /// (`--tree-impostors`) Whether the far map's tree casters changed since the last call.
    pub fn take_shadow_stale(&self) -> bool {
        self.shadow_stale.swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    fn write_patches(&self, queue: &wgpu::Queue, trees: &[(PatchKey, FarTree)]) {
        if trees.is_empty() {
            return;
        }
        if trees.len() > 1000 {
            self.shadow_stale.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let (slots, at) = (self.slots.lock().unwrap(), self.at_slots.lock().unwrap());
        let mut mirror = self.mirror.lock().unwrap();
        let n = (self.count() as usize).min(mirror.len());
        let mut dirty = vec![];
        for (key, t) in trees {
            let k = match key {
                PatchKey::Street(id) => slots.get(*id as usize).copied(),
                PatchKey::At(p) => at.get(p).copied(),
            };
            if let Some(k) = k.filter(|&k| (k as usize) < n) {
                mirror[k as usize] = *t;
                dirty.push(k);
            }
        }
        // the patched slots in runs (a run spans a gap of up to RUN_GAP untouched slots, written
        // again as they are): a tile's trees stand in a few blocks, so a handful of writes, not one a tree
        const RUN_GAP: u32 = 64;
        dirty.sort_unstable();
        dirty.dedup();
        let size = std::mem::size_of::<FarTree>() as u64;
        let mut i = 0;
        while i < dirty.len() {
            let (first, mut last) = (dirty[i], dirty[i]);
            while i + 1 < dirty.len() && dirty[i + 1] - last <= RUN_GAP {
                i += 1;
                last = dirty[i];
            }
            queue.write_buffer(&self.buf, first as u64 * size, bytemuck::cast_slice(&mirror[first as usize..=last as usize]));
            i += 1;
        }
    }

    /// The screen door's phase from frame 0 (the lab's matched pictures).
    pub fn restart_phase(&self) {
        self.frame.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Hold the fade dither's phase (no step a frame) while `on`, so frames
    /// rendered in turn draw the same screen door (`--bench --occlusion-check`
    /// compares such frames pixel by pixel). Off by default: the phase steps.
    pub fn set_phase_frozen(&self, on: bool) {
        self.phase_frozen.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// The tree list (gathered and ordered off the render thread, `into_blocks`); written by `pump`.
    pub fn supply(&self, mut list: FarTreeList) {
        *self.pending_canopy.lock().unwrap() = std::mem::take(&mut list.canopy);
        if self.local_only {
            let ([x0, z0], [x1, z1]) = black_point_bounds();
            list.trees.retain(|t| t.species & SURVEY_CROWN != 0 || (self.cove_detail && (x0..x1).contains(&(t.pos[0] as f64)) && (z0..z1).contains(&(t.pos[2] as f64))));
            list.blocks.clear();
        }
        let n = list.trees.len().min(self.capacity as usize);
        let nb = list.blocks.iter().take_while(|b| (b.first + b.count) as usize <= n).count().min(MAX_BLOCKS as usize);
        if self.impostors.is_some() {
            // (`--tree-impostors`) each street list tree's slot, and each other tagged tree's by its place, for `patch`
            let (mut slots, mut at) = (self.slots.lock().unwrap(), self.at_slots.lock().unwrap());
            slots.clear();
            at.clear();
            for (k, t) in list.trees.iter().enumerate().take(n) {
                match list.street_ids.get(k).copied().unwrap_or(u32::MAX) {
                    u32::MAX if t.species & SPECIES_IMPOSTOR != 0 => {
                        at.insert([t.pos[0].to_bits(), t.pos[2].to_bits()], k as u32);
                    }
                    u32::MAX => {}
                    id => {
                        if slots.len() <= id as usize {
                            slots.resize(id as usize + 1, u32::MAX);
                        }
                        slots[id as usize] = k as u32;
                    }
                }
            }
        }
        if self.impostors.is_some() {
            // (`--tree-impostors`) the list as written, which `patch` edits and writes back in runs
            *self.mirror.lock().unwrap() = list.trees[..n].to_vec();
        }
        // In an uploaded block the high bit marks a 3-D distance test. CPU
        // slices and bounds continue to address the ordinary instance list.
        for block in &mut list.blocks[..nb] {
            let first = block.first as usize;
            if list.trees[first..first + block.count as usize].iter().any(|t| t.species & SURVEY_CROWN != 0) {
                block.first |= BLOCK_SURVEY;
            }
        }
        let mut data = bytemuck::cast_slice(&list.trees[..n]).to_vec();
        data.extend_from_slice(bytemuck::cast_slice(&list.blocks[..nb]));
        *self.pending.lock().unwrap() = Some((data, 0, n as u32, nb as u32));
    }

    /// One frame of the list's upload (at most `WRITE_BYTES_PER_FRAME`): the
    /// trees, then the blocks; the trees draw once all of it is written.
    /// Returns the bytes written.
    pub fn pump(&self, queue: &wgpu::Queue) -> u64 {
        let mut uploads = self.pending_canopy.lock().unwrap();
        let mut written = 0;
        while uploads.front().is_some_and(|l| written + l.bytes.len() <= WRITE_BYTES_PER_FRAME) {
            let level = uploads.pop_front().unwrap();
            let side = cove_canopy::SIDE >> level.mip;
            queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &self.canopy, mip_level: level.mip,
                origin: wgpu::Origin3d { x: 0, y: 0, z: level.layer }, aspect: wgpu::TextureAspect::All },
                &level.bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * 4), rows_per_image: Some(side) },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: (level.bytes.len() as u32) / (4 * side * side) });
            written += level.bytes.len();
        }
        drop(uploads);
        if written != 0 { return written as u64; }
        let mut p = self.pending.lock().unwrap();
        let Some((data, at, n, nb)) = p.as_mut() else {
            drop(p);
            return self.pump_impostors(queue);
        };
        let tree_bytes = *n as usize * std::mem::size_of::<FarTree>();
        // Never across the trees / blocks boundary in one write.
        let end = if *at < tree_bytes { tree_bytes } else { data.len() };
        let take = (end - *at).min(WRITE_BYTES_PER_FRAME);
        if take > 0 {
            if *at < tree_bytes {
                queue.write_buffer(&self.buf, *at as u64, &data[*at..*at + take]);
            } else {
                queue.write_buffer(&self.block_buf, (*at - tree_bytes) as u64, &data[*at..*at + take]);
            }
            *at += take;
        }
        if *at >= data.len() {
            self.count.store(*n, std::sync::atomic::Ordering::Relaxed);
            self.blocks.store(*nb, std::sync::atomic::Ordering::Relaxed);
            *p = None;
        }
        take as u64
    }

    /// (`--tree-impostors`, every frame: the list's own pump stops once it is written) Once the
    /// list is on the GPU, the patches that waited for it, then a frame of the impostors' layers.
    /// Returns the bytes written.
    pub fn pump_impostors(&self, queue: &wgpu::Queue) -> u64 {
        let Some(t) = &self.impostors else { return 0 };
        if !self.idle() || self.count() == 0 {
            return 0;
        }
        let waiting = std::mem::take(&mut *self.patches.lock().unwrap());
        self.write_patches(queue, &waiting);
        let mut b = (waiting.len() * std::mem::size_of::<FarTree>()) as u64;
        if !t.ready() {
            b += t.pump(queue);
            if t.ready() {
                self.shadow_stale.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        b
    }

    /// No list pending (the trees are drawn, or none were supplied yet).
    pub fn idle(&self) -> bool {
        self.pending.lock().unwrap().is_none()
    }

    pub fn count(&self) -> u32 {
        self.count.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn block_count(&self) -> u32 {
        self.blocks.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The frame's camera (the city pass's jittered clip matrix and its planes).
    pub fn update(&self, queue: &wgpu::Queue, on: bool, view_proj: glam::Mat4, planes: [[f32; 4]; 6], eye: glam::Vec3) {
        // w: 0 the round-2 light and a fixed dither; with the far tree light
        // (`--no-far-tree-light`) 1 + this frame's dither phase (a golden-ratio
        // step a frame, so the temporal resolve averages the fade band's screen door).
        let w = if eo_landmarks::vegetation::gg3().far_tree_light {
            let f = if self.phase_frozen.load(std::sync::atomic::Ordering::Relaxed) {
                self.frame.load(std::sync::atomic::Ordering::Relaxed)
            } else {
                self.frame.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            };
            1.0 + (f as f32 * 0.618_034).fract()
        } else {
            0.0
        };
        // `--tree-crowns`: the cards from the props' 3D hand-over, facing the eye (z 2: on, with the crowns).
        let (near, full) = if self.crowns { (CROWN_NEAR_M, CROWN_FAR_M) } else { (NEAR_M, FULL_M) };
        let z = if !on { 0.0 } else if self.crowns { 2.0 } else { 1.0 };
        let p = Params { range: [near, full, z, w] };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        // (`--tree-impostors`) the impostors from the street trees' hand-over (the blocks from there
        // in 3D, a block box's nearest point), the cards told to leave the tagged trees
        // (a block wholly nearer than that in 3D holds no tree past it by the props' measure, and the
        // cards' own ground distance is never more than the 3D one)
        let (mut cull_near, mut cull_3d) = (near, self.crowns);
        if let (Some(t), Some(f)) = (&self.impostors, &self.ti_flag) {
            t.update(queue, on, [near, full]);
            let drawn = on && t.ready();
            queue.write_buffer(f, 0, bytemuck::cast_slice(&[drawn as u32 as f32, 0.0, 0.0, 0.0]));
            if drawn {
                cull_near = cull_near.min(crate::tree_impostors::nearest_band());
                cull_3d = true;
            }
        }
        let c = CullParams {
            planes,
            view_proj: view_proj.to_cols_array_2d(),
            cam: [eye.x, eye.y, eye.z, cull_near],
            counts: [self.block_count(), cull_3d as u32, u32::from(crate::pbr_pipeline::screen_cull()), 0],
            wide: [[0.0; 4]; 6],
            guard: [0.0; 4],
        };
        queue.write_buffer(&self.cull_params, 0, bytemuck::bytes_of(&c));
    }

    /// The bounded list's guards for this frame (after `update`): the widened
    /// frustum's planes and the ring's reach (bounds.rs).
    pub fn set_guard(&self, queue: &wgpu::Queue, wide: [[f32; 4]; 6], reach: f32) {
        let at = std::mem::offset_of!(CullParams, wide) as u64;
        let mut words = [0f32; 28];
        for (k, p) in wide.iter().enumerate() {
            words[k * 4..k * 4 + 4].copy_from_slice(p);
        }
        words[24] = reach;
        words[25] = 1.0;
        words[26] = crate::bounds::NEAR_M;
        queue.write_buffer(&self.cull_params, at, bytemuck::cast_slice(&words));
    }

    /// The cull's counters (see `count_buf`).
    pub fn counter_buffer(&self) -> &wgpu::Buffer {
        &self.count_buf
    }

    /// Whether this renderer draws all visible trees in one indirect draw via the cull list.
    pub fn uses_list(&self) -> bool {
        self.list.is_some()
    }

    /// `bound`: the bounded list's commands, emptied before the cull appends (bounds.rs).
    pub fn clear(&self, enc: &mut wgpu::CommandEncoder, bound: Option<u32>) {
        enc.clear_buffer(&self.count_buf, 0, None);
        if let Some((_, _, dr)) = &self.list {
            enc.clear_buffer(dr, 4, Some(4)); // the kept trees; the vertex count stays 6
        }
        if let Some(b) = bound.filter(|_| self.list.is_none() && !self.local_only) {
            crate::clear_list(enc, &self.cmd_buf, 0, b, 16);
        }
    }

    /// Put the block list (count word 0, non-indexed) in the count emulation.
    pub fn register_counts(&self, counts: &std::sync::Arc<crate::counted::Counts>) {
        let list = crate::counted::List { word: 0, draws: self.cmd_buf.clone(), offset: 0, stride: 16, max: MAX_BLOCKS, floor: None };
        let _ = self.counted.set(counts.register("far-trees", &self.count_buf, vec![list]));
    }

    /// Mark whether the far-trees count-emulation entry is active this frame.
    pub fn set_counted_active(&self, active: bool) {
        if let Some(c) = self.counted.get() {
            c.set_active(active);
        }
    }

    /// Frustum, near-distance and (after the pyramid) occlusion test of every block.
    pub fn encode_cull(&self, pass: &mut wgpu::ComputePass<'_>, hzb: Option<&wgpu::BindGroup>) {
        let n = self.block_count();
        if n == 0 {
            return;
        }
        match (hzb, &self.list) {
            (Some(h), Some((_, p_hzb, _))) => {
                pass.set_pipeline(p_hzb);
                pass.set_bind_group(0, &self.cull_bg, &[]);
                pass.set_bind_group(1, h, &[]);
            }
            (None, Some((p_plain, _, _))) => {
                pass.set_pipeline(p_plain);
                pass.set_bind_group(0, &self.cull_bg, &[]);
            }
            (Some(h), None) => {
                pass.set_pipeline(&self.cull_hzb);
                pass.set_bind_group(0, &self.cull_bg, &[]);
                pass.set_bind_group(1, h, &[]);
            }
            (None, None) => {
                pass.set_pipeline(&self.cull_plain);
                pass.set_bind_group(0, &self.cull_bg, &[]);
            }
        }
        pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
    }

    /// In the city pass with the opaque city (groups 0 and 1 bound): the blocks the cull kept
    /// (`bound`: the bounded draws' commands, bounds.rs; None: the count emulation's or the indirect count).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, bound: Option<u32>) {
        if self.local_only {
            let count = self.count();
            if count > 0 {
                // The grove fits in a single ordinary instanced draw on adapters
                // without counted draws. The vertex shader handles the near fade.
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(2, &self.bg, &[]);
                pass.draw(0..6, 0..count);
            }
            return;
        }
        let n = self.block_count();
        if n == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, &self.bg, &[]);
        self.issue(pass, bound, n);
        // (`--tree-impostors`) the tagged trees of the same blocks as impostors
        if let Some(t) = &self.impostors {
            t.draw(pass, |p| self.issue(p, bound, n));
        }
    }

    /// The draws of the blocks the cull kept, with the pipeline and group set.
    fn issue(&self, pass: &mut wgpu::RenderPass<'_>, bound: Option<u32>, n: u32) {
        if let Some((_, _, dr)) = &self.list {
            pass.draw_indirect(dr, 0); // the kept trees as one draw
            return;
        }
        match bound {
            None => crate::counted::draw(pass, self.counted.get(), 0, &self.cmd_buf, 0, &self.count_buf, 0, n),
            Some(b) if b.min(n) > 0 => pass.multi_draw_indirect(&self.cmd_buf, 0, b.min(n)),
            Some(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both paths' draw shaders parse and validate (naga, on the CPU).
    #[test]
    fn the_draw_shader_validates_on_both_paths() {
        use wgpu::naga;
        for (fallback, late) in [(false, false), (true, false), (true, true), (false, true)] {
            let src = draw_shader_source(fallback, late);
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("fallback {fallback}, late {late}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("fallback {fallback}, late {late}: {}", e.emit_to_string(&src)));
        }
    }

    /// (`--tree-impostors` off) the card shader is the file's text with the `ti:` block left out
    /// and nothing added; on, the tagged trees are left to the impostors once they draw.
    #[test]
    fn tree_impostors_off_leaves_the_card_shader_as_it_was() {
        let strip = |src: &str| {
            let mut keep = true;
            let mut out = String::new();
            for l in src.lines() {
                match l.trim() {
                    "// ti:on+" => keep = false,
                    "// ti:end" => keep = true,
                    _ if keep => {
                        out.push_str(l);
                        out.push('\n');
                    }
                    _ => {}
                }
            }
            out
        };
        assert_eq!(crate::props::marker_select(&WGSL, "ti", false), strip(&WGSL));
        // (the features scoped to this thread: other tests set the process's own as they run; and
        // the far trees' own part compared, past the city shader, whose landmark constants they set too)
        let scoped = |f: &dyn Fn() -> String| crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, f);
        let own = |s: String| s[s.find("const FT_VIEWS").unwrap()..].to_string();
        for (fallback, late) in [(false, false), (true, false), (true, true)] {
            let off = scoped(&|| draw_shader_source_with(fallback, late, false));
            assert_eq!(own(off.clone()), own(scoped(&|| draw_shader_source(fallback, late))));
            assert!(!off.contains("FT_IMPOSTOR") && !off.contains("ft_ti") && !off.contains("ti:"));
            let on = scoped(&|| draw_shader_source_with(fallback, late, true));
            assert!(on.contains("if ((t.species & FT_IMPOSTOR) != 0u && ft_ti.x > 0.5)") && on.contains("var<uniform> ft_ti"));
            let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap();
        }
    }

    /// A tagged tree carries its form, yaw, size and jitter as the impostor shader reads them
    /// (tree_impostors.wgsl `ti_yaw`, `ti_scale`), and its card box holds it.
    #[test]
    fn an_impostor_record_round_trips() {
        let dims = [8.0, 3.0];
        for (yaw, scale, jitter) in [(0.3f32, [1.1f32, 0.9, 1.15], 0.5f32), (-2.0, [0.8, 1.2, 0.75], -1.0), (7.0, [1.0, 1.0, 1.0], 0.0)] {
            let t = FarTree::impostor([10.0, 2.0, -5.0], yaw, scale, 37, dims, jitter, 0xff00ff00);
            assert_eq!(t.species, SPECIES_IMPOSTOR | (37 << IMPOSTOR_SHIFT));
            assert_eq!(t.species & (SPECIES_FORM_MASK | SPECIES_BAKED), 0, "never a card form or the baked canopy");
            let a = (t.seed & 0xffff) as f32 / 65536.0 * std::f32::consts::TAU;
            assert!((a - yaw.rem_euclid(std::f32::consts::TAU)).abs() < 1e-3, "{a} vs {yaw}");
            let j = ((t.seed >> 16) & 255) as f32 / 127.5 - 1.0;
            assert!((j - jitter).abs() < 0.01);
            let ratio = (((t.seed >> 24) & 255) as f32 / 255.0 - 0.5).exp2();
            let s = t.crown / dims[1];
            let (sx, sz) = if ratio >= 1.0 { (s / ratio, s) } else { (s, s * ratio) };
            assert!((sx - scale[0]).abs() < 0.01 && (sz - scale[2]).abs() < 0.01 && (t.height / dims[0] - scale[1]).abs() < 1e-5, "{sx} {sz} vs {scale:?}");
            assert_eq!(t.tint, 0xff00ff00, "the card's tint kept");
        }
        let h = FarTree::hidden([0.0; 3]);
        assert!(h.height == 0.0 && h.crown == 0.0 && h.species & SPECIES_IMPOSTOR != 0);
    }

    #[test]
    fn the_street_ids_follow_their_trees_through_the_blocks() {
        let mut trees = vec![];
        for i in 0..300u32 {
            let (x, z) = ((i * 53 % 900) as f32 - 450.0, (i * 71 % 600) as f32 - 300.0);
            trees.push(FarTree { pos: [x, 0.0, z], height: 8.0, crown: 2.0, tint: 0, seed: i, species: 0 });
        }
        let ids: Vec<u32> = (0..300).map(|i| if i % 3 == 0 { u32::MAX } else { 1000 + i }).collect();
        let list = into_blocks_with(trees.clone(), ids.clone(), 4.0);
        assert_eq!(list.street_ids.len(), list.trees.len());
        for (t, &id) in list.trees.iter().zip(&list.street_ids) {
            assert_eq!(id, ids[t.seed as usize], "a tree keeps its own index");
        }
        for b in &list.blocks {
            for t in &list.trees[b.first as usize..(b.first + b.count) as usize] {
                assert!(t.pos[0] - t.crown - 4.0 >= b.min[0] - 1e-3 && t.pos[1] + t.height * 1.2 + 4.0 <= b.max[1] + 1e-3, "the box is grown by the pad");
            }
        }
        assert!(into_blocks(trees).street_ids.is_empty());
    }

    /// One all-wood green over the test area (class 1, the densest rule).
    fn all_wood() -> eo_landmarks::ground_cover::GroundCover {
        let wood = eo_landmarks::plaza::Area {
            id: "test-wood".into(),
            kind: "wood".into(),
            ground: "vegetated".into(),
            surface: String::new(),
            polygon: vec![[-2000.0, -2000.0], [2000.0, -2000.0], [2000.0, 2000.0], [-2000.0, 2000.0]],
            holes: vec![],
        };
        eo_landmarks::ground_cover::GroundCover::new(&[wood], &[], &[])
    }

    #[test]
    fn the_street_tile_block_is_below_the_ground_covers_cap() {
        assert_eq!(PARK_BLOCK_M, eo_street::STREET_TILE_M, "the near and far tiers sample in the same blocks");
        let cover = all_wood();
        let (flat, open) = (|_: f64, _: f64| 0.0, |_: f64, _: f64| false);
        let n = |x: f64, z: f64, b: f64| cover.park_trees(x, z, x + b, z + b, &flat, &open).len();
        // a block keeps every tree when it holds as many as its four quarters
        // together, so ground_cover's cap does not bind in it
        for (x, z) in [(0.0, 0.0), (128.0, -256.0), (-640.0, 384.0)] {
            let h = PARK_BLOCK_M / 2.0;
            let quarters = n(x, z, h) + n(x + h, z, h) + n(x, z + h, h) + n(x + h, z + h, h);
            assert_eq!(n(x, z, PARK_BLOCK_M), quarters, "the cap binds in a {PARK_BLOCK_M} m block at ({x}, {z})");
            assert!(quarters > 40, "{quarters}: the wood is not dense");
        }
        // the old block was capped: it holds fewer than its sixteen street tiles
        let tiles: usize = (0..4).flat_map(|i| (0..4).map(move |j| (i, j))).map(|(i, j)| n(i as f64 * 128.0, j as f64 * 128.0, 128.0)).sum();
        let old = n(0.0, 0.0, PARK_BLOCK_OLD_M);
        assert!(old * 4 < tiles, "old block {old}, its street tiles {tiles}");
        assert!(old as f64 / (PARK_BLOCK_OLD_M * PARK_BLOCK_OLD_M / 1e4) < 6.0, "the old block held {old}: more than about 5.7 a game hectare");
    }

    #[test]
    fn blocks_hold_every_tree_in_one_contiguous_run() {
        let mut trees = vec![];
        for i in 0..500u32 {
            let (x, z) = ((i * 37 % 1000) as f32 - 500.0, (i * 91 % 700) as f32 - 350.0);
            trees.push(FarTree { pos: [x, (i % 7) as f32, z], height: 6.0 + (i % 5) as f32, crown: 2.0, tint: 0, seed: i, species: 0 });
        }
        let list = into_blocks(trees.clone());
        assert_eq!(list.trees.len(), trees.len());
        let mut covered = 0;
        let mut keys = std::collections::HashSet::new();
        for b in &list.blocks {
            assert_eq!(b.first, covered, "blocks are contiguous runs in order");
            covered += b.count;
            let run = &list.trees[b.first as usize..(b.first + b.count) as usize];
            let k = ((run[0].pos[2] / BLOCK_M).floor() as i32, (run[0].pos[0] / BLOCK_M).floor() as i32);
            assert!(keys.insert(k), "one run per block");
            for t in run {
                assert_eq!(((t.pos[2] / BLOCK_M).floor() as i32, (t.pos[0] / BLOCK_M).floor() as i32), k);
                assert!(t.pos[0] - t.crown >= b.min[0] && t.pos[0] + t.crown <= b.max[0]);
                assert!(t.pos[2] - t.crown >= b.min[2] && t.pos[2] + t.crown <= b.max[2]);
                assert!(t.pos[1] >= b.min[1] && t.pos[1] + t.height <= b.max[1], "the card's height is inside the box");
            }
        }
        assert_eq!(covered as usize, list.trees.len());
        let mut a: Vec<u32> = trees.iter().map(|t| t.seed).collect();
        let mut b: Vec<u32> = list.trees.iter().map(|t| t.seed).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "the same trees");
    }
}
