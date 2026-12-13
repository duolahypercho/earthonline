//! Coyote brush's near level as leaves on twigs (`--shrub-leaves`,
//! `eo_landmarks::vegetation::PlantDetail::shrub_leaves`): the city pass's
//! `Kind::Shrub(0)`, model `V_SHRUB`. Off, its near level is the ez-tree
//! build's photo cards, which minify 2-16x at walking distance and alias into a
//! pixelated twig photo; on, it is woody stems and shoots on the atlas bark
//! carrying opaque leaves the size the published flora gives, over an inner
//! mass where the build's inner leaves stood (its inner 80 %, so the near level
//! covers its side as the cards do: see [`INNER_QUANTILE`]). The coarse and
//! distant levels (the cards) and the level distances are unchanged.
//!
//! California sagebrush (`V_SHRUB + 1`) keeps its cards under the switch. Its
//! leaves' lobes are 0.5-1 mm wide ([`SAGE_LOBE_WIDTH_M`]): at the game camera
//! (`camera::GAME_FOV_Y_DEG`) and 1080p that is 0.28-0.55 px at 2 m and
//! 0.03-0.07 px at the near level's far edge (16 m), so as geometry they would
//! alias as the cards do, and a strip wide enough to hold a pixel there
//! (14.5 mm) would be a blade the flora does not describe.
//!
//! What the form takes from the ez build is measured on that build at cook
//! time or read from the species' generator options (eo-props eztree
//! generator.rs), so the near level stands where the cards did and hands over to
//! them at 16 m without a jump:
//! * measured on the build: where its leaves are (the inner mass's reach by
//!   elevation, the shoots' ends at the build's own outer leaf vertices), its
//!   card size (and so its metres per generator unit), its trunk radius, its
//!   crown tone box, height and leaf normals' rounding;
//! * the generator's rules on the species' options: stem count, angle and
//!   length, the deciduous continuation shoot, every radius and taper, the
//!   sides of each member, the leaves' angle, start, spacing and turn about
//!   their shoot, and the shoots' straightness (the options' force is 0, so a
//!   branch bends only by its random gnarliness);
//! * the colour rules: the species' bark and leaf tints, `remap_bark`'s root
//!   darkening, `remap_leaves`' crown tone, under materials whose base is the
//!   atlas cell's mean measured at cook time (props_lib2.rs `atlas_cell_means`),
//!   so a leaf's albedo is the card texels' mean where it stands;
//! * the wind weights of `tree_mesh`: the stems the wood's, the shoots and leaves
//!   the leaves' (a leaf takes its twig's weight where it grows).
//!
//! Values neither published nor measured are marked INFERRED where they are set.
//!
//! The leaves are `P_LEAF` without a texture or a cutout (no alpha test): the
//! cards' leaf light and the instance tint apply as they do to the cards. The
//! leaf wiggle (props_types.wgsl `pr_leaf_wiggle`) reads the UVs as a card's
//! (stem at v = 1): each leaf's UVs span its size over the build's card side,
//! from its base at (0.5, 1), so it flutters about its base as a card's twig
//! does. The inner mass is a solid: its material has the leaves' base and no
//! `P_LEAF` (no thin-leaf light through it, no wiggle).

use super::*;
use eo_landmarks::vegetation::PlantDetail;
use eo_props::eztree::EzMesh;
use serde_json::Value;

/// The coastal shrubs (`COASTAL_SHRUBS` order) whose near level is leaves on twigs under
/// the switch: coyote brush; the sage keeps its cards (see the module doc).
pub const DRAWN: [bool; 2] = [true, false];

/// The near leaves' and inner mass's roughness: the ez leaf cards' material's (props_lib.rs `m_leaf`).
pub const SHRUB_LEAF_ROUGHNESS: f32 = 0.7;

/// Coyote brush (Baccharis pilularis; the build stands 1.6 m, the erect form,
/// subsp. consanguinea): leaves "sessile or short-petiolate; blades (1- or
/// 3-nerved) oblanceolate to obovate, the smaller 5-40 x 2-15 mm (thick),
/// bases cuneate, margins entire or coarsely dentate (teeth 3-9 distal to
/// middles)"; subsp. consanguinea "typically erect, with its larger leaves
/// 15-40 mm" (Flora of North America vol. 20, Sundberg & Bogler, as SEINet
/// quotes it: https://swbiodiversity.org/seinet/taxa/index.php?taxon=Baccharis%20pilularis).
/// Blade length (m): the larger leaves' range.
pub const COYOTE_LEAF_LEN_M: [f32; 2] = [0.015, 0.040];
/// Blade width (m): the flora's width range ("5-40 x 2-15 mm", same source).
pub const COYOTE_LEAF_WIDTH_M: [f32; 2] = [0.002, 0.015];
/// Blade width over length. INFERRED: the flora gives no width for the larger
/// leaves alone; the ratios of its range ends (2/5 and 15/40) keep a blade
/// obovate, and the width is held inside [`COYOTE_LEAF_WIDTH_M`].
pub const COYOTE_LEAF_WIDTH_PER_LEN: [f32; 2] = [0.375, 0.4];

/// California sagebrush (Artemisia californica): leaves cauline, "blades
/// filiform or spatulate to obovate, 3-5(-9) x 0.5-2 cm, sometimes pinnately
/// lobed (lobes filiform, 0.5-1 mm wide)" (Flora of North America vol. 19,
/// Shultz, as SEINet quotes it:
/// https://swbiodiversity.org/seinet/taxa/index.php?taxon=43566). The lobes'
/// width (m): why the sage keeps its cards.
pub const SAGE_LOBE_WIDTH_M: [f32; 2] = [0.0005, 0.001];

/// Elevation sectors of the inner mass's reach, about the leaf vertices' mean (-90..90 degrees).
const SECTORS: usize = 18;

/// The inner mass reaches, in each sector, the distance from the leaf vertices' mean
/// that this share of the build's leaf vertices there lie within; the leaves fill the
/// band beyond it. INFERRED: set so the near level covers the cards' side outline
/// within 15 % seen along z and along x (the test `coyote_near_level_covers_the_cards_side`:
/// -2 % and -6 % here; 0.5 gave -33 %, 0.7 -15 %, 0.85 +5 %). The leaves the budget
/// holds, about 1.2 m2 at the flora's sizes, cannot fill the outline alone (the cards
/// do it with 0.23 m quads at the aspen cell's 16 % opacity); inside the band a shrub is
/// a shaded tangle seen between the leaves, drawn solid.
const INNER_QUANTILE: f32 = 0.8;

/// The inner mass's lumps: two-octave fbm of this amplitude (share of its reach) and
/// frequency (cycles over a unit direction). INFERRED: they break a sphere's even
/// outline; no published or measured value.
const MASS_LUMP: [f32; 2] = [0.2, 2.3];

/// A shoot starts this share of the mass's reach out from the centre, inside the mass.
/// INFERRED: so its open base never shows.
const SINK: f32 = 0.85;

/// Shoots from the mass to the build's outer leaf vertices. INFERRED: the budget's
/// split between twigs and leaves (200 to 450 shoots cover the side within 1 % of
/// each other; 300 carry 25 leaves each).
const SHOOTS: u32 = 300;

/// The near level's triangles: under the bank willow's 9,500 near budget (vegetation_models.rs
/// `bank_willow_and_fern_are_true_3d_near_and_lod_decimated`). The leaves take what the mass,
/// stems and shoots leave.
const NEAR_TRIANGLES: u32 = 9_400;

/// The icosphere subdivision of the inner mass (320 triangles).
const MASS_SUBDIV: u32 = 2;

/// What the near form reads from a species' generator options (generator.rs `grow_branch`,
/// `generate_child_branches`, `generate_leaves`, `mesh_branch`) and the build's trunk radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Branching {
    pub deciduous: bool,
    pub levels: u32,
    /// Stems from the ground: the trunk's children (`children[0]`).
    pub stems: u32,
    /// A stem's angle from the trunk's axis (`angle[1]`, rad).
    pub stem_angle: f32,
    /// A stem's length (generator units): `length[1]`, times `1 - start[1]` when evergreen.
    pub stem_len_u: f32,
    /// The deciduous continuation, a leaf shoot on from each stem's tip (generator units):
    /// `length[2]` when the stems' children are the leaf level, else 0.
    pub cont_len_u: f32,
    /// A stem's radius at its base and tip, and a leaf shoot's at its base (m).
    pub stem_r: f32,
    pub stem_tip_r: f32,
    pub shoot_r: f32,
    /// The sides of a stem and of a leaf shoot: `segments[l]` times the tier's segment factor, at least 3.
    pub stem_sides: u32,
    pub shoot_sides: u32,
    /// The leaves' angle from their shoot (rad), first leaf (share of a shoot) and card size (units).
    pub leaf_angle: f32,
    pub leaf_start: f32,
    pub leaf_size_u: f32,
    /// Whether a leaf is a double billboard (two cards a quarter turn apart about it).
    pub leaf_double: bool,
}

impl Branching {
    /// From the options `o` (`EzData::options_value`), the build's trunk radius `trunk_r` (m)
    /// and its tier's segment factor and billboard. A child's radius is `radius[l]` times its parent's where
    /// the generator puts its first child (`start[l]` along it): the parent there is
    /// `1 - taper[l - 1] * start[l]` of its base when deciduous, `1 - start[l]` when
    /// evergreen (which tapers every branch to nothing). The leaf shoot is level `levels`
    /// (leaves grow on `branch.level == levels`), so its radius folds levels 2..=levels.
    /// None when a key the rules read is missing, a radius comes out 0, or the build has
    /// fewer than two levels.
    pub(super) fn of(o: &Value, trunk_r: f32, segment_factor: f32, billboard: Option<&str>) -> Option<Self> {
        let b = &o["branch"];
        let levels = b["levels"].as_f64()? as u32;
        let deciduous = match o["type"].as_str()? {
            "deciduous" => true,
            "evergreen" => false,
            _ => return None,
        };
        if levels < 2 || trunk_r <= 0.0 {
            return None;
        }
        let lv = |key: &str, l: u32| b[key][l.to_string()].as_f64().map(|v| v as f32);
        let taper = |l: u32| if deciduous { lv("taper", l) } else { Some(1.0) };
        let child = |parent: f32, l: u32| -> Option<f32> { Some(parent * lv("radius", l)? * (1.0 - taper(l - 1)? * lv("start", l)?)) };
        let stem_r = child(trunk_r, 1)?;
        let mut shoot_r = stem_r;
        for l in 2..=levels {
            shoot_r = child(shoot_r, l)?;
        }
        if !(stem_r > 0.0 && shoot_r > 0.0) {
            return None;
        }
        let sides = |l: u32| -> Option<u32> { Some((lv("segments", l)? * segment_factor).round().max(3.0) as u32) };
        let leaves = &o["leaves"];
        Some(Branching {
            deciduous,
            levels,
            stems: b["children"]["0"].as_f64()?.round().max(1.0) as u32,
            stem_angle: lv("angle", 1)?.to_radians(),
            stem_len_u: lv("length", 1)? * if deciduous { 1.0 } else { 1.0 - lv("start", 1)? },
            cont_len_u: if deciduous && levels == 2 { lv("length", 2)? } else { 0.0 },
            stem_r,
            stem_tip_r: stem_r * (1.0 - taper(1)?),
            shoot_r,
            stem_sides: sides(1)?,
            shoot_sides: sides(levels)?,
            leaf_angle: (leaves["angle"].as_f64()? as f32).to_radians(),
            leaf_start: leaves["start"].as_f64()? as f32,
            leaf_size_u: leaves["size"].as_f64()? as f32,
            leaf_double: billboard.or(leaves["billboard"].as_str()) == Some("double"),
        })
    }
}

/// What the near form takes from the species' ez-tree near build (see the module doc).
pub(super) struct NearFrame {
    br: Branching,
    /// `tree_mesh`'s height for the wind weight: the build's top, at least 1 m.
    sway_h: f32,
    /// The leaf vertices' mean: the inner mass's origin.
    centre: [f32; 3],
    /// Per elevation sector: the inner mass's reach from `centre` ([`INNER_QUANTILE`]).
    inner: [f32; SECTORS],
    /// The leaf vertices' box (centre, half size): `remap_leaves`' crown tone.
    box_c: [f32; 3],
    box_h: [f32; 3],
    /// The build's leaf vertices outside the inner mass (where the shoots end).
    outer_at: Vec<[f32; 3]>,
    /// The build's leaf card side (median, m): the near leaves' UV scale.
    card: f32,
    /// The build's generator units per metre: the options' leaf size over its card side
    /// (the tier's and the crown's leaf scales out).
    units_per_m: f32,
    /// The build's trunk radius at the ground (m).
    trunk_r: f32,
    leaf_tint: [f32; 3],
    bark_tint: [f32; 3],
    /// The atlas bark cell (builder UVs, rows top first: u0, v top, u1, v bottom).
    bark_uv: [f32; 4],
    seed: u32,
}

fn pct(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * q).round() as usize]
}

impl NearFrame {
    /// The frame of coastal shrub `k` (`COASTAL_SHRUBS` order) from its near build; None if
    /// the build has no leaves or the species' data or a generator option is missing.
    pub(super) fn of(k: usize, near: &EzMesh) -> Option<Self> {
        let id = eo_props::eztree::COASTAL_SHRUBS.get(k)?;
        let data = eo_props::eztree::EzData::get().ok()?;
        let sp = data.species(id).ok()?;
        let tier = sp.tiers.get("near")?;
        let o = data.options_value(id, 0.0).ok()?;
        let br = Branching::of(&o, near.user.trunk_radius_m as f32, tier.segment_factor.unwrap_or(1.0) as f32, tier.billboard.as_deref())?;
        let leaf_at: Vec<[f32; 3]> = (0..near.positions.len()).filter(|&v| near.part.get(v).copied().unwrap_or(0) == 1).map(|v| near.positions[v]).collect();
        if leaf_at.is_empty() {
            return None;
        }
        let n = leaf_at.len() as f32;
        let centre = [0, 1, 2].map(|a| leaf_at.iter().map(|p| p[a]).sum::<f32>() / n);
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &leaf_at {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let mut by: Vec<Vec<f32>> = vec![Vec::new(); SECTORS];
        for p in &leaf_at {
            let (h, dy) = ((p[0] - centre[0]).hypot(p[2] - centre[2]), p[1] - centre[1]);
            by[sector(dy.atan2(h))].push(h.hypot(dy));
        }
        let mut inner = [0.0f32; SECTORS];
        for (s, d) in by.iter_mut().enumerate() {
            inner[s] = pct(d, INNER_QUANTILE);
        }
        // an empty sector takes its nearest filled neighbour's.
        let filled: Vec<usize> = (0..SECTORS).filter(|&s| !by[s].is_empty()).collect();
        for s in 0..SECTORS {
            if by[s].is_empty() {
                let t = *filled.iter().min_by_key(|&&t| (t as i32 - s as i32).abs())?;
                inner[s] = inner[t];
            }
        }
        let mut sides: Vec<f32> = near
            .indices
            .chunks_exact(3)
            .filter(|t| near.part.get(t[0] as usize).copied().unwrap_or(0) == 1)
            .map(|t| {
                let p = [0, 1, 2].map(|j| near.positions[t[j] as usize]);
                let e = |a: [f32; 3], b: [f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                e(p[0], p[1]).max(e(p[1], p[2])).max(e(p[2], p[0])) / std::f32::consts::SQRT_2
            })
            .collect();
        let card = pct(&mut sides, 0.5);
        if card <= 0.0 {
            return None;
        }
        // (the generator's card side is the options' size times the tier's and the crown's leaf scales.)
        let leaf_scale = tier.leaf_scale.unwrap_or(1.0) as f32 * near.user.crown_leaf_scale as f32;
        let b = data.bark;
        let f = |v: f64| v as f32;
        let mut frame = NearFrame {
            br,
            sway_h: near.positions.iter().map(|p| p[1]).fold(1.0f32, f32::max),
            centre,
            inner,
            box_c: [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a])),
            box_h: [0, 1, 2].map(|a| (0.5 * (hi[a] - lo[a])).max(1e-3)),
            outer_at: Vec::new(),
            card,
            units_per_m: br.leaf_size_u * leaf_scale / card,
            trunk_r: near.user.trunk_radius_m as f32,
            leaf_tint: sp.leaf_tint.map(f),
            bark_tint: sp.bark_tint.map(f),
            bark_uv: [f(b.u0), 1.0 - f(b.v1), f(b.u1), 1.0 - f(b.v0)],
            seed: 9133 + 71 * k as u32,
        };
        frame.outer_at = leaf_at.into_iter().filter(|p| frame.outside_mass(*p)).collect();
        (!frame.outer_at.is_empty()).then_some(frame)
    }

    /// The inner mass's reach at elevation `e` (rad), between sectors.
    fn inner_at(&self, e: f32) -> f32 {
        let x = ((e + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI * SECTORS as f32 - 0.5).clamp(0.0, (SECTORS - 1) as f32);
        let (i, t) = (x.floor() as usize, x.fract());
        let j = (i + 1).min(SECTORS - 1);
        self.inner[i] + (self.inner[j] - self.inner[i]) * t
    }

    /// The lumped inner mass's reach from `centre` along the unit direction `d`.
    fn mass_r(&self, d: [f32; 3]) -> f32 {
        let e = d[1].clamp(-1.0, 1.0).asin();
        self.inner_at(e) * (1.0 + MASS_LUMP[0] * fbm(d.map(|c| c * MASS_LUMP[1]), self.seed, 2))
    }

    /// Whether `p` stands outside the lumped inner mass.
    fn outside_mass(&self, p: [f32; 3]) -> bool {
        let rel = sub3(p, self.centre);
        let l = dot3(rel, rel).sqrt();
        l > 1e-4 && l > self.mass_r(scale3(rel, 1.0 / l))
    }

    /// The build's metres per generator unit.
    fn m_per_unit(&self) -> f32 {
        1.0 / self.units_per_m
    }

    /// `remap_leaves`' crown tone at `p` (eo-props geometry.rs): darker inside the crown and below.
    fn tone(&self, p: [f32; 3]) -> f32 {
        let d = [0, 1, 2].map(|a| (p[a] - self.box_c[a]) / self.box_h[a]);
        let outer = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().min(1.0);
        (0.45 + 0.5 * outer + 0.14 * d[1]).clamp(0.3, 1.12)
    }

    /// `tree_mesh`'s leaf wind weight at height `y`.
    fn sway(&self, y: f32) -> f32 {
        let f = (y / self.sway_h).clamp(0.0, 1.0);
        0.15 + 0.85 * f.powf(1.5)
    }

    /// `tree_mesh`'s wood wind weight at height `y`.
    fn wood_sway(&self, y: f32) -> f32 {
        let f = (y / self.sway_h).clamp(0.0, 1.0);
        0.6 * f * f
    }

    /// `remap_bark`'s bark colour at height `y` (the root darker).
    fn bark(&self, y: f32) -> [u8; 3] {
        let root = 0.82 + 0.18 * (y.max(0.0) / 1.2).min(1.0);
        lin3_to_srgb(self.bark_tint.map(|c| c * root))
    }
}

fn sector(e: f32) -> usize {
    (((e + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI) * SECTORS as f32).clamp(0.0, (SECTORS - 1) as f32) as usize
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    a.map(|v| v * s)
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The generator's `shuffled_indices`: 0..n in an order drawn from `u` (0..1 per step).
fn shuffled(n: u32, u: impl Fn(u32) -> f32) -> Vec<u32> {
    let mut a: Vec<u32> = (0..n).collect();
    for k in (1..n).rev() {
        let r = ((u(k) * (k + 1) as f32) as u32).min(k);
        a.swap(k as usize, r as usize);
    }
    a
}

/// The near materials of a drawn coastal shrub: its leaves (`P_LEAF`) and its inner mass
/// (no `P_LEAF`), both on the atlas cell's mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NearMats {
    pub leaf: u32,
    pub mass: u32,
}

impl NearMats {
    /// Push the near materials of each drawn shrub ([`DRAWN`]) whose atlas cell has a mean
    /// (`cell_means`, read once): the cards' leaf response (`P_LEAF`, roughness 0.7, params.w 0,
    /// the photo-colour path) without a texture or a cutout for the leaves, and the same without
    /// `P_LEAF` for the inner mass; each base the cell's mean, so a leaf is the colour of the card
    /// texels it replaces. None for a shrub drawn as cards.
    pub(super) fn push(materials: &mut Vec<PropMaterial>, cell_means: super::CellMeans) -> [Option<NearMats>; 2] {
        let mut out = [None; 2];
        let Some(means) = cell_means() else { return out };
        let Ok(data) = eo_props::eztree::EzData::get() else { return out };
        for (k, id) in eo_props::eztree::COASTAL_SHRUBS.iter().enumerate() {
            if !DRAWN[k] {
                continue;
            }
            let Some(c) = data.species(id).ok().and_then(|sp| means.get(&sp.leaf)).copied() else { continue };
            let leaf = push_mat(materials, [255; 3], SHRUB_LEAF_ROUGHNESS, 0.0, P_LEAF, 0);
            let mass = push_mat(materials, [255; 3], SHRUB_LEAF_ROUGHNESS, 0.0, 0, 0);
            for m in [leaf, mass] {
                materials[m as usize].base = [c[0], c[1], c[2], 1.0];
            }
            out[k] = Some(NearMats { leaf, mass });
        }
        out
    }
}

/// The near level (`ids[0]`) of coastal shrub `k` (`COASTAL_SHRUBS` order) from its ez near
/// build. With the switch on, a drawn species ([`DRAWN`]) and its materials, the leaves on
/// twigs; else the build's cards as `tree_mesh` draws them.
#[allow(clippy::too_many_arguments)]
pub(super) fn coastal_shrub_near(b: &mut Builder, k: usize, near: &EzMesh, m_bark: u32, m_leaf: u32, mats: Option<NearMats>, detail: PlantDetail) {
    if let (true, Some(m)) = (detail.shrub_leaves && DRAWN.get(k).copied().unwrap_or(false), mats) {
        if let Some(f) = NearFrame::of(k, near) {
            near_form(b, &f, m_bark, m);
            return;
        }
    }
    super::super::tree_mesh(b, near, m_bark, m_leaf);
}

/// A woody member `a` -> `c` (radii `ra`, `rc`; `sides` faces, the base open) on the atlas
/// bark, its colour `remap_bark`'s at each end's height; a cone to the point `c` when `rc` is
/// 0 (the generator ends a leaf-bearing branch, and an evergreen one, at a point). The caller
/// sets the wind weights.
#[allow(clippy::too_many_arguments)]
fn bark_member(b: &mut Builder, f: &NearFrame, m: u32, a: [f32; 3], c: [f32; 3], ra: f32, rc: f32, sides: u32) {
    let dir = norm3(sub3(c, a));
    let any = if dir[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let t0 = norm3(cross3(dir, any));
    let t1 = cross3(dir, t0);
    let uv = f.bark_uv;
    let first = b.v.len() as u32;
    let at = |s: f32| {
        let ang = s / sides as f32 * std::f32::consts::TAU;
        let (sa, ca) = ang.sin_cos();
        ([0, 1, 2].map(|i| t0[i] * ca + t1[i] * sa), uv[0] + (uv[2] - uv[0]) * s / sides as f32)
    };
    let ring = |b: &mut Builder, p: [f32; 3], r: f32, v: f32| {
        let col = f.bark(p[1]);
        for s in 0..=sides {
            let (n, u) = at((s % sides) as f32);
            let u = if s == sides { uv[2] } else { u };
            b.vert(add3(p, scale3(n, r)), n, [u, v], col, m);
        }
    };
    ring(b, a, ra, uv[3]);
    if rc > 0.0 {
        ring(b, c, rc, uv[1]);
        let n = sides + 1;
        for s in 0..sides {
            b.tri(false, first + s, first + s + 1, first + n + s + 1);
            b.tri(false, first + s, first + n + s + 1, first + n + s);
        }
    } else {
        // the apex: one vertex a side, its normal and UV the side's middle.
        let col = f.bark(c[1]);
        for s in 0..sides {
            let (n, u) = at(s as f32 + 0.5);
            b.vert(c, n, [u, uv[1]], col, m);
        }
        for s in 0..sides {
            b.tri(false, first + s, first + s + 1, first + sides + 1 + s);
        }
    }
}

/// A leaf-bearing shoot: a cone from `a` (radius `r`, `sides` faces) to its tip `c`, its wind
/// weight `sw_a` at `a` and the leaf rule's at `c`, its leaves from `from` (a share of its
/// length) to its tip.
#[derive(Clone, Copy, Debug)]
struct Shoot {
    a: [f32; 3],
    c: [f32; 3],
    r: f32,
    sides: u32,
    sw_a: f32,
    from: f32,
}

/// The near form's members: the stems (root, tip) and every leaf-bearing shoot.
fn plan(f: &NearFrame) -> (Vec<([f32; 3], [f32; 3])>, Vec<Shoot>) {
    use std::f32::consts::TAU;
    let br = &f.br;
    let r = |i: u32, j: u32| hash3(i as i32, j as i32, 5, f.seed);
    // --- the stems: from the trunk's foot at the generator's angle from its axis, around it at
    // its radial slots (`2 pi (offset + (slot + jitter) / count)`), the generator's length.
    let mut stems = Vec::new();
    let mut shoots = Vec::new();
    let offset = r(0, 1);
    let slots = shuffled(br.stems, |i| r(i, 2));
    let (sa, ca) = br.stem_angle.sin_cos();
    for s in 0..br.stems {
        let yaw = TAU * (offset + (slots[s as usize] as f32 + r(s, 3) - 0.5) / br.stems as f32);
        let (sz, cx) = yaw.sin_cos();
        let dir = [sa * cx, ca, sa * sz];
        let root = [cx * f.trunk_r, 0.0, sz * f.trunk_r];
        let tip = add3(root, scale3(dir, br.stem_len_u * f.m_per_unit()));
        stems.push((root, tip));
        // the deciduous continuation from the stem's last section, at its tip radius: a branch of
        // the next level (its sides that level's), its wind weight the stem tip's at its base.
        if br.cont_len_u > 0.0 {
            shoots.push(Shoot { a: tip, c: add3(tip, scale3(dir, br.cont_len_u * f.m_per_unit())), r: br.stem_tip_r, sides: br.shoot_sides, sw_a: f.wood_sway(tip[1]), from: br.leaf_start });
        }
    }
    // --- the shoots: from inside the inner mass straight out to one of the build's leaf
    // vertices outside it, the leaves from where the shoot leaves the mass.
    let n_at = f.outer_at.len() as u32;
    for s in 0..SHOOTS {
        let at = f.outer_at[((r(s, 10) * n_at as f32) as u32).min(n_at - 1) as usize];
        let rel = sub3(at, f.centre);
        let l = dot3(rel, rel).sqrt();
        let d = scale3(rel, 1.0 / l);
        let mass = f.mass_r(d);
        let a = add3(f.centre, scale3(d, SINK * mass));
        let mut c = at;
        c[1] = c[1].max(0.0);
        let span = dot3(sub3(c, a), sub3(c, a)).sqrt().max(1e-4);
        let exit = ((1.0 - SINK) * mass / span).min(1.0);
        shoots.push(Shoot { a, c, r: br.shoot_r, sides: br.shoot_sides, sw_a: f.sway(a[1]), from: br.leaf_start.max(exit) });
    }
    (stems, shoots)
}

/// The leaves-on-twigs form (see the module doc).
fn near_form(b: &mut Builder, f: &NearFrame, m_bark: u32, m: NearMats) {
    let leaf_col = |p: [f32; 3]| lin3_to_srgb(f.leaf_tint.map(|c| c * f.tone(p)));
    let br = &f.br;

    // --- the inner mass: where the build's inner leaves stood ([`INNER_QUANTILE`]; the crown's
    // shaded inside, seen between the leaves), in the leaves' colour and wind, on its own material.
    let (unit, faces) = icosphere(MASS_SUBDIV);
    let first = b.v.len() as u32;
    for d in &unit {
        let mut p = add3(f.centre, scale3(*d, f.mass_r(*d)));
        p[1] = p[1].max(0.0);
        let id = b.vert(p, *d, [0.5, 1.0], leaf_col(p), m.mass);
        b.v[id as usize].pad = f.sway(p[1]).to_bits();
    }
    for t in &faces {
        b.tri(false, first + t[0], first + t[1], first + t[2]);
    }

    let (stems, shoots) = plan(f);
    // --- the stems, the wood's wind weight at each vertex's height (as `tree_mesh` gives the wood).
    for (root, tip) in &stems {
        let first = b.v.len();
        bark_member(b, f, m_bark, *root, *tip, br.stem_r, br.stem_tip_r, br.stem_sides);
        for v in &mut b.v[first..] {
            v.pad = f.wood_sway(v.pos[1]).to_bits();
        }
    }
    // --- the shoots and their leaves: the leaves take what the budget leaves after the wood.
    let wood = faces.len() as u32 + stems.len() as u32 * 2 * br.stem_sides + shoots.iter().map(|s| s.sides).sum::<u32>();
    let per = (NEAR_TRIANGLES.saturating_sub(wood) / shoots.len().max(1) as u32).max(1);
    for (i, sh) in shoots.iter().enumerate() {
        let first = b.v.len();
        bark_member(b, f, m_bark, sh.a, sh.c, sh.r, 0.0, sh.sides);
        tag_twig_sway(b, first, sh.a, sh.c, sh.sw_a, f.sway(sh.c[1]));
        leaves_on(b, f, m.leaf, sh, per, i as u32, &leaf_col);
    }
}

/// `n` leaves on shoot `sh` (salt `salt`): placed along it as the generator places leaves
/// (`start + (i + u) (1 - start) / n`), turned about it at its radial slots, at the options'
/// angle from it, each one triangle at the flora's size in the plane of the card it replaces.
fn leaves_on(b: &mut Builder, f: &NearFrame, m_leaf: u32, sh: &Shoot, n: u32, salt: u32, leaf_col: &dyn Fn([f32; 3]) -> [u8; 3]) {
    use std::f32::consts::TAU;
    let r = |i: u32, j: u32| hash3(i as i32, j as i32, 7, f.seed);
    let tang = norm3(sub3(sh.c, sh.a));
    let any = if tang[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let ub = norm3(cross3(tang, any));
    let vb = cross3(tang, ub);
    let offset = r(salt, 1);
    let slots = shuffled(n, |i| r(salt, 100 + i));
    let sw_c = f.sway(sh.c[1]);
    let (sin_a, cos_a) = f.br.leaf_angle.sin_cos();
    let [lo_len, hi_len] = COYOTE_LEAF_LEN_M;
    for j in 0..n {
        let key = salt.wrapping_mul(1031).wrapping_add(j);
        let t = sh.from + (1.0 - sh.from) * (j as f32 + r(key, 2)) / n as f32;
        let p = add3(sh.a, scale3(sub3(sh.c, sh.a), t));
        let rad = sh.r * (1.0 - t);
        let sw = sh.sw_a + (sw_c - sh.sw_a) * t;
        let psi = TAU * (offset + (slots[j as usize] as f32 + r(key, 3) - 0.5) / n as f32);
        let radial = add3(scale3(ub, psi.cos()), scale3(vb, psi.sin()));
        let axis = norm3(add3(scale3(tang, cos_a), scale3(radial, sin_a)));
        // the blade in the generator's card's plane (`mesh_leaf`): its width across the shoot and
        // the leaf, or on a double billboard's every other leaf turned a quarter about the leaf
        // (its second card); its face toward the outside of the crown.
        let across = norm3(cross3(tang, radial));
        let wdir = if f.br.leaf_double && j % 2 == 1 { norm3(cross3(axis, across)) } else { across };
        let mut face = norm3(cross3(wdir, axis));
        if dot3(face, sub3(p, f.centre)) < 0.0 {
            face = scale3(face, -1.0);
        }
        let len = lo_len + (hi_len - lo_len) * r(key, 5);
        let w = (len * (COYOTE_LEAF_WIDTH_PER_LEN[0] + (COYOTE_LEAF_WIDTH_PER_LEN[1] - COYOTE_LEAF_WIDTH_PER_LEN[0]) * r(key, 6))).clamp(COYOTE_LEAF_WIDTH_M[0], COYOTE_LEAF_WIDTH_M[1]);
        let base = add3(p, scale3(axis, rad));
        let tip = add3(base, scale3(axis, len));
        let col = leaf_col(base);
        // one triangle a leaf, its cuneate base to its broad apex (the apex teeth not drawn: two
        // to four more triangles a leaf would halve the leaves the budget holds).
        let corners = [
            (base, [0.5, 1.0]),
            (add3(tip, scale3(wdir, -0.5 * w)), [0.5 - 0.5 * w / f.card, 1.0 - len / f.card]),
            (add3(tip, scale3(wdir, 0.5 * w)), [0.5 + 0.5 * w / f.card, 1.0 - len / f.card]),
        ];
        let first = b.v.len() as u32;
        for (q, uv) in corners {
            // the build's rounded leaf normals: the face's plus the offset from the leaf's base in generator units.
            let nrm = norm3(add3(face, scale3(sub3(q, base), f.units_per_m)));
            let id = b.vert(q, nrm, uv, col, m_leaf);
            b.v[id as usize].pad = sw.to_bits();
        }
        b.tri(false, first, first + 1, first + 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_props::eztree::{COASTAL_SHRUBS, EzLibrary, build_ez_tree};
    use std::collections::HashMap;

    /// The near level's triangle budget (a near instance's cost): the bank willow's
    /// (vegetation_models.rs `bank_willow_and_fern_are_true_3d_near_and_lod_decimated`).
    const NEAR_TRIANGLES_MAX: usize = 9_500;

    /// The near level's side cover within this share of the cards' it hands over to at 16 m.
    const COVER_TOLERANCE: f32 = 0.15;

    /// The atlas cell means as the cook measures them (the library's alpha test).
    fn cell_means() -> Option<HashMap<String, [f32; 3]>> {
        static MEANS: std::sync::OnceLock<Option<HashMap<String, [f32; 3]>>> = std::sync::OnceLock::new();
        MEANS
            .get_or_init(|| {
                let js = eo_props::JsProps::load().ok()?;
                let alpha = js.consts["vegetationAtlas"]["alphaTest"].as_f64().unwrap_or(0.42) as f32;
                crate::props_lib2::atlas_cell_means(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."), &js, alpha)
            })
            .clone()
    }

    /// The coastal shrubs' ez-tree builds (every tier), as the library holds them.
    fn shrub_library() -> EzLibrary {
        let mut builds = std::collections::BTreeMap::new();
        for id in COASTAL_SHRUBS {
            for tier in ["near", "coarse", "distant"] {
                let m = build_ez_tree(id, tier, 0).expect("the shrub builds");
                builds.insert((id.to_string(), tier.to_string(), 0u32), std::sync::Arc::new(m));
            }
        }
        EzLibrary { builds, street: Default::default(), millis: 0.0, from_cache: false, cache_path: None }
    }

    /// One cooked level: its vertices (from its base vertex to the next mesh's), and its opaque and cutout indices.
    struct Level {
        v: Vec<PropVertex>,
        opaque: Vec<u32>,
        cut: Vec<u32>,
    }

    impl Level {
        fn of(b: &Builder) -> Self {
            Level { v: b.v.clone(), opaque: b.opaque.clone(), cut: b.cut.clone() }
        }
    }

    /// Byte for byte.
    impl PartialEq for Level {
        fn eq(&self, o: &Self) -> bool {
            bytes(&self.v) == bytes(&o.v) && self.opaque == o.opaque && self.cut == o.cut
        }
    }

    struct Cook {
        entries: Vec<GpuPropModel>,
        levels: Vec<Vec<Level>>,
        materials: Vec<PropMaterial>,
    }

    /// The vegetation cook (`cook_with`, the library's atlas bark material 0 and leaf
    /// material 1) over the shrub-only library (or none): the coastal shrubs' model
    /// entries, their levels, and the materials.
    fn cook_shrubs(detail: PlantDetail, lib: Option<&EzLibrary>) -> Cook {
        let (mut meshes, mut v, mut i, mut materials, mut layers, mut sources, mut missing) = (vec![], vec![], vec![], vec![PropMaterial::default(); 2], vec![], vec![], vec![]);
        let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; crate::props_lib2::RENDER_MODEL_COUNT];
        let mut out = Out { b: Builder::default(), meshes: &mut meshes, v: &mut v, i: &mut i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
        super::super::cook_with(&mut out, lib, 0, 1, &serde_json::Value::Null, detail, &cell_means);
        let mut entries = vec![];
        let mut levels = vec![];
        for model in V_SHRUB..V_SHRUB + 2 {
            let m = models[model as usize];
            entries.push(m);
            // (none without the ez library)
            let lv: Vec<Level> = m.meshes[..3]
                .iter()
                .filter(|&&id| id != NONE)
                .map(|&id| {
                    let g = meshes[id as usize];
                    let end = meshes.get(id as usize + 1).map(|n| n.base_vertex as usize).unwrap_or(v.len());
                    let opaque = i[g.first as usize..(g.first + g.count) as usize].to_vec();
                    let cut = i[g.cut_first as usize..(g.cut_first + g.cut_count) as usize].to_vec();
                    Level { v: v[g.base_vertex as usize..end].to_vec(), opaque, cut }
                })
                .collect();
            levels.push(lv);
        }
        Cook { entries, levels, materials }
    }

    fn bytes(v: &[PropVertex]) -> &[u8] {
        bytemuck::cast_slice(v)
    }

    fn mat_bytes(m: &[PropMaterial]) -> Vec<u8> {
        m.iter().flat_map(|m| bytemuck::bytes_of(m).to_vec()).collect()
    }

    /// The switch on (and every other near-plant part off).
    const ON: PlantDetail = PlantDetail { shrub_leaves: true, ..PlantDetail::NONE };

    #[test]
    fn shrub_leaves_off_cooks_the_shrubs_as_tree_mesh_does() {
        let lib = shrub_library();
        for off in [PlantDetail::NONE, PlantDetail { shrub_leaves: false, ..PlantDetail::ALL }] {
            let c = cook_shrubs(off, Some(&lib));
            // every level of both shrubs: `tree_mesh` of the matching ez tier, byte for byte.
            for (k, id) in COASTAL_SHRUBS.iter().enumerate() {
                for (l, tier) in ["near", "coarse", "distant"].iter().enumerate() {
                    let mut b = Builder::default();
                    super::super::super::tree_mesh(&mut b, lib.get(id, tier, 0).expect("cooked"), 0, 1);
                    assert!(c.levels[k][l] == Level::of(&b), "{id} {tier}: not tree_mesh's");
                }
            }
            // the whole materials vector as a cook that never reaches the shrubs (no ez library).
            let none = cook_shrubs(off, None);
            assert_eq!(mat_bytes(&c.materials), mat_bytes(&none.materials), "{off:?}: a material pushed or changed");
        }
        // the builder written the old way, off or without materials or for the sage.
        for (k, id) in COASTAL_SHRUBS.iter().enumerate() {
            let near = build_ez_tree(id, "near", 0).unwrap();
            let mats = Some(NearMats { leaf: 5, mass: 6 });
            for (detail, m) in [(PlantDetail::NONE, mats), (PlantDetail::ALL, None), (PlantDetail::ALL, if k == 1 { mats } else { None })] {
                let (mut a, mut b) = (Builder::default(), Builder::default());
                coastal_shrub_near(&mut a, k, &near, 3, 4, m, detail);
                super::super::super::tree_mesh(&mut b, &near, 3, 4);
                assert!(Level::of(&a) == Level::of(&b), "{id} {detail:?} {m:?}");
            }
        }
        // (with the switch on but no ez library, nothing pushed either.)
        assert_eq!(mat_bytes(&cook_shrubs(ON, None).materials), mat_bytes(&cook_shrubs(PlantDetail::NONE, None).materials));
    }

    #[test]
    fn shrub_leaves_on_change_only_coyote_brushs_near_level() {
        let lib = shrub_library();
        let off = cook_shrubs(PlantDetail::NONE, Some(&lib));
        let on = cook_shrubs(ON, Some(&lib));
        let means = cell_means().expect("the atlas cell means");
        let aspen = means[&eo_props::eztree::EzData::get().unwrap().species(COASTAL_SHRUBS[0]).unwrap().leaf];
        // two materials more: coyote brush's leaves and mass, the rest as before.
        assert_eq!(on.materials.len(), off.materials.len() + 2);
        let added: Vec<usize> = (0..on.materials.len()).filter(|&m| on.materials[m].base[..3] == aspen[..] && on.materials[m].params[0] == SHRUB_LEAF_ROUGHNESS).collect();
        assert_eq!(added.len(), 2, "{added:?}");
        let rest: Vec<PropMaterial> = (0..on.materials.len()).filter(|m| !added.contains(m)).map(|m| on.materials[m]).collect();
        assert_eq!(mat_bytes(&rest), mat_bytes(&off.materials));
        for k in 0..2 {
            let tris = |c: &Cook| c.levels[k].iter().map(|l| (l.opaque.len() + l.cut.len()) / 3).collect::<Vec<_>>();
            eprintln!("{}: triangles per level, off {:?}, on {:?}", COASTAL_SHRUBS[k], tris(&off), tris(&on));
            // the level distances, thinning and casting as before; the coarse and distant levels the same cards.
            assert_eq!((on.entries[k].lod, on.entries[k].cast), (off.entries[k].lod, off.entries[k].cast));
            for l in 1..3 {
                assert!(on.levels[k][l] == off.levels[k][l], "shrub {k} level {l}");
            }
        }
        // the sage: its cards at every level.
        assert!(on.levels[1][0] == off.levels[1][0], "the sage keeps its near cards");
        // coyote brush's near level: no cutout, within the budget, on the bark, its leaves and its mass.
        let near = &on.levels[0][0];
        assert!(near.cut.is_empty(), "cut triangles at the near level");
        assert!(near.opaque.len() / 3 < NEAR_TRIANGLES_MAX, "{} triangles", near.opaque.len() / 3);
        let mats: std::collections::BTreeSet<u32> = near.v.iter().map(|v| v.material).collect();
        assert_eq!(mats.len(), 3, "{mats:?}");
        assert!(mats.contains(&0), "the atlas bark");
        let leaf = *mats.iter().find(|&&m| m != 0 && on.materials[m as usize].flags == P_LEAF).expect("a leaf material");
        let mass = *mats.iter().find(|&&m| m != 0 && m != leaf).unwrap();
        for (m, flags) in [(leaf, P_LEAF), (mass, 0)] {
            let mt = on.materials[m as usize];
            assert_eq!(mt.flags, flags, "material {m}: no texture, no cutout; P_LEAF on the leaves only");
            assert_eq!((mt.params[0], mt.params[3]), (SHRUB_LEAF_ROUGHNESS, 0.0));
            assert_eq!(mt.base[..3], aspen[..], "the aspen cell's mean");
        }
        // (the bounding sphere moves with the near level's outline: within a tenth.)
        let (a, b) = (on.entries[0].radius, off.entries[0].radius);
        assert!((a - b).abs() < 0.1 * b, "radius {a} against {b}");
    }

    #[test]
    fn shrub_frames_follow_the_generator() {
        let data = eo_props::eztree::EzData::get().unwrap();
        for (k, id) in COASTAL_SHRUBS.iter().enumerate() {
            let near = build_ez_tree(id, "near", 0).unwrap();
            let f = NearFrame::of(k, &near).expect("a frame");
            let br = f.br;
            let o = data.options_value(id, 0.0).unwrap();
            let lv = |key: &str, l: u32| o["branch"][key][l.to_string()].as_f64().unwrap() as f32;
            let trunk = near.user.trunk_radius_m as f32;
            eprintln!("{id}: {br:?}; {} m per unit, {} outer leaf vertices", f.m_per_unit(), f.outer_at.len());
            assert!(br.stem_r > 0.0 && br.shoot_r > 0.0, "{id}: {br:?}");
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-6 * b.abs().max(1e-3);
            if k == 0 {
                // coyote brush: deciduous, two levels (the leaves on the stems' children).
                assert!(br.deciduous && br.levels == 2);
                assert!(close(br.stem_r, trunk * lv("radius", 1) * (1.0 - lv("taper", 0) * lv("start", 1))));
                assert!(close(br.shoot_r, br.stem_r * lv("radius", 2) * (1.0 - lv("taper", 1) * lv("start", 2))));
                assert!(close(br.stem_tip_r, br.stem_r * (1.0 - lv("taper", 1))));
                assert_eq!(br.cont_len_u, lv("length", 2));
            } else {
                // the sage: evergreen (every branch tapered to nothing), three levels.
                assert!(!br.deciduous && br.levels == 3);
                assert!(close(br.stem_r, trunk * lv("radius", 1) * (1.0 - lv("start", 1))));
                let l2 = br.stem_r * lv("radius", 2) * (1.0 - lv("start", 2));
                assert!(close(br.shoot_r, l2 * lv("radius", 3) * (1.0 - lv("start", 3))));
                assert_eq!((br.stem_tip_r, br.cont_len_u), (0.0, 0.0));
                assert!(close(br.stem_len_u, lv("length", 1) * (1.0 - lv("start", 1))));
            }
            // a key the rules read missing: no frame (the cards drawn), never a zero radius.
            for (key, l) in [("radius", br.levels), ("start", br.levels), ("radius", 1), ("segments", 1)] {
                let mut bad = o.clone();
                bad["branch"][key].as_object_mut().unwrap().remove(&l.to_string());
                assert_eq!(Branching::of(&bad, trunk, 0.6, None), None, "{id} without {key}[{l}]");
            }
            // a radius that comes out 0 (a zero option): no frame either.
            let mut zero = o.clone();
            zero["branch"]["radius"][br.levels.to_string()] = serde_json::json!(0.0);
            assert_eq!(Branching::of(&zero, trunk, 0.6, None), None, "{id} with radius[{}] 0", br.levels);
        }
    }

    /// Coyote brush's near form (bark material 0, leaves 1, mass 2) and its near build.
    fn coyote() -> (Builder, EzMesh) {
        let near = build_ez_tree(COASTAL_SHRUBS[0], "near", 0).unwrap();
        let mut b = Builder::default();
        coastal_shrub_near(&mut b, 0, &near, 0, 9, Some(NearMats { leaf: 1, mass: 2 }), PlantDetail::ALL);
        (b, near)
    }

    fn tris_of(b: &Builder) -> Vec<([[f32; 3]; 3], u32)> {
        b.opaque.chunks_exact(3).map(|t| ([0, 1, 2].map(|j| b.v[t[j] as usize].pos), b.v[t[0] as usize].material)).collect()
    }

    fn area(t: &[[f32; 3]; 3]) -> f32 {
        let c = cross3(sub3(t[1], t[0]), sub3(t[2], t[0]));
        0.5 * dot3(c, c).sqrt()
    }

    #[test]
    fn coyote_near_level_is_3d_within_budget_and_the_cards_outline() {
        let t = std::time::Instant::now();
        let (b, near) = coyote();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        assert!(b.cut.is_empty(), "no alpha-tested triangles near");
        let tris = tris_of(&b);
        let count = |m: u32| tris.iter().filter(|t| t.1 == m).count();
        assert!(tris.len() < NEAR_TRIANGLES_MAX, "{} triangles", tris.len());
        assert!(b.v.iter().all(|v| v.pos.iter().all(|c| c.is_finite()) && v.pos[1] > -0.1));
        // no zero-area triangle, the bark's above all (a shoot of radius 0 draws nothing).
        for (t, m) in &tris {
            assert!(area(t) > 1e-9, "material {m}: a triangle of area {} at {:?}", area(t), t[0]);
        }
        // the outline: the cards' height and reach at scale 1, within 8 %.
        let top = |p: &mut dyn Iterator<Item = [f32; 3]>| p.fold((0.0f32, 0.0f32), |(h, r), q| (h.max(q[1]), r.max(q[0].hypot(q[2]))));
        let (h0, r0) = top(&mut near.positions.iter().copied());
        let (h1, r1) = top(&mut b.v.iter().map(|v| v.pos));
        eprintln!(
            "coyote brush: near level {} triangles ({} leaf, {} mass, {} wood), built in {ms:.1} ms; height {h1:.3} m against the cards' {h0:.3}, reach {r1:.3} m against {r0:.3}; the cards' near level {} triangles",
            tris.len(),
            count(1),
            count(2),
            count(0),
            near.triangles()
        );
        assert!((h1 - h0).abs() < 0.08 * h0 && (r1 - r0).abs() < 0.08 * r0, "height {h1} / {h0}, reach {r1} / {r0}");
        // every vertex's wind weight in `tree_mesh`'s range (0 at the root .. 1 at the top).
        assert!(b.v.iter().all(|v| (0.0..=1.0).contains(&f32::from_bits(v.pad))));
    }

    #[test]
    fn coyote_wood_sways_as_tree_mesh_and_shoots_start_in_the_mass() {
        let near = build_ez_tree(COASTAL_SHRUBS[0], "near", 0).unwrap();
        let f = NearFrame::of(0, &near).unwrap();
        let (stems, shoots) = plan(&f);
        assert_eq!(stems.len() as u32, f.br.stems);
        // the stems: `tree_mesh`'s wood weight (0.6 f^2) at every vertex.
        let mut b = Builder::default();
        for (root, tip) in &stems {
            let first = b.v.len();
            bark_member(&mut b, &f, 0, *root, *tip, f.br.stem_r, f.br.stem_tip_r, f.br.stem_sides);
            for v in &mut b.v[first..] {
                v.pad = f.wood_sway(v.pos[1]).to_bits();
            }
        }
        let mut form = Builder::default();
        near_form(&mut form, &f, 0, NearMats { leaf: 1, mass: 2 });
        let mass_v = icosphere(MASS_SUBDIV).0.len();
        // (the form draws the stems right after the mass, as above.)
        assert_eq!(bytes(&form.v[mass_v..mass_v + b.v.len()]), bytes(&b.v), "the stems");
        for v in &b.v {
            let fh = (v.pos[1] / f.sway_h).clamp(0.0, 1.0);
            assert_eq!(f32::from_bits(v.pad), 0.6 * fh * fh);
        }
        // the shoots from the mass: their base inside the lumped mass, their tip outside it, the
        // leaf rule at both ends; the continuations from the stems' tips: the wood's weight there.
        let from_mass = &shoots[stems.len()..];
        assert_eq!(from_mass.len() as u32, SHOOTS);
        for s in from_mass {
            assert!(!f.outside_mass(s.a) && f.outside_mass(s.c) || s.c[1] == 0.0, "{s:?}");
            assert_eq!(s.sw_a, f.sway(s.a[1]));
            assert!(s.r == f.br.shoot_r && s.r > 0.0);
        }
        for (s, (_, tip)) in shoots.iter().zip(&stems) {
            assert_eq!((s.a, s.r, s.sw_a), (*tip, f.br.stem_tip_r, f.wood_sway(tip[1])));
        }
    }

    #[test]
    fn coyote_near_leaves_are_the_floras_size() {
        let (b, _) = coyote();
        let leaves: Vec<[[f32; 3]; 3]> = tris_of(&b).into_iter().filter(|t| t.1 == 1).map(|t| t.0).collect();
        assert!(leaves.len() > 6000, "{} leaves", leaves.len());
        let e = |a: [f32; 3], c: [f32; 3]| dot3(sub3(a, c), sub3(a, c)).sqrt();
        let [lo, hi] = COYOTE_LEAF_LEN_M;
        let [w_lo, w_hi] = COYOTE_LEAF_WIDTH_M;
        let mut total = 0.0;
        for t in &leaves {
            // a cuneate blade: its base t[0], its apex t[1]..t[2].
            let (apex, side) = (e(t[1], t[2]), e(t[0], t[1]).max(e(t[0], t[2])));
            assert!(apex > w_lo * 0.99 && apex < w_hi * 1.01, "apex {apex}");
            assert!(side > lo * 0.99 && side < (hi * hi + 0.25 * w_hi * w_hi).sqrt() * 1.01, "side {side}");
            total += area(t);
        }
        eprintln!("coyote brush: {} leaves, {total:.3} m2 of leaf", leaves.len());
    }

    #[test]
    fn shrub_cell_means_are_the_recorded_shrub_albedo() {
        // the cook's cell means (at its alpha test) times the cards' mean leaf vertex colour is the
        // recorded mean leaf albedo (eo-landmarks `SHRUB_LEAF_ALBEDO`, measured over alpha 0.5), 3 %.
        let means = cell_means().expect("the atlas cell means");
        let data = eo_props::eztree::EzData::get().unwrap();
        for (k, id) in COASTAL_SHRUBS.iter().enumerate() {
            let near = build_ez_tree(id, "near", 0).unwrap();
            let leaf: Vec<[f32; 3]> = (0..near.colors.len()).filter(|&v| near.part[v] == 1).map(|v| near.colors[v]).collect();
            let mean = [0, 1, 2].map(|c| leaf.iter().map(|x| x[c]).sum::<f32>() / leaf.len() as f32);
            let cell = means[&data.species(id).unwrap().leaf];
            for c in 0..3 {
                let rec = eo_landmarks::vegetation::SHRUB_LEAF_ALBEDO[k][c];
                assert!((cell[c] * mean[c] - rec).abs() < 0.03 * rec, "{id} {c}: {} x {} against {rec}", cell[c], mean[c]);
            }
        }
    }

    /// Side-view coverage (looking along z, or along x when `along_x`; 1 cm cells): the cells any
    /// triangle touches and the summed cover, each triangle covering its cells at its opacity.
    fn side_cover(tris: &mut dyn Iterator<Item = ([[f32; 3]; 3], f32)>, along_x: bool) -> (usize, f32) {
        let (nx, ny, cell) = (320usize, 200usize, 0.01f32);
        let mut t = vec![1.0f32; nx * ny];
        let edge = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let h = if along_x { 2 } else { 0 };
        for (p, alpha) in tris {
            let q = p.map(|v| [(v[h] + 1.6) / cell, v[1] / cell + 10.0]);
            let lo = |a: usize| q.iter().map(|v| v[a]).fold(f32::MAX, f32::min).floor().max(0.0) as usize;
            let hi = |a: usize, n: usize| q.iter().map(|v| v[a]).fold(f32::MIN, f32::max).ceil().clamp(0.0, n as f32 - 1.0) as usize;
            let area = edge(q[0], q[1], q[2]);
            if area.abs() < 1e-9 {
                continue;
            }
            for y in lo(1)..=hi(1, ny) {
                for x in lo(0)..=hi(0, nx) {
                    let c = [x as f32 + 0.5, y as f32 + 0.5];
                    if edge(q[1], q[2], c) / area >= 0.0 && edge(q[2], q[0], c) / area >= 0.0 && edge(q[0], q[1], c) / area >= 0.0 {
                        t[y * nx + x] *= 1.0 - alpha;
                    }
                }
            }
        }
        let hit: Vec<f32> = t.iter().filter(|&&v| v < 1.0).map(|v| 1.0 - v).collect();
        (hit.len(), hit.iter().sum())
    }

    /// The near level covers its side outline as the cards it hands over to at 16 m do (a card
    /// triangle covering its cells at its atlas cell's opaque fraction), within [`COVER_TOLERANCE`],
    /// seen along z and along x. (The sage's near level is its cards: `shrub_leaves_on_change_only_coyote_brushs_near_level`.)
    #[test]
    fn coyote_near_level_covers_the_cards_side() {
        let d = eo_props::eztree::EzData::get().unwrap();
        let (b, near) = coyote();
        let opaque = d.leaf_opaque_fraction[&d.species(COASTAL_SHRUBS[0]).unwrap().leaf] as f32;
        let tri = |v: &[[f32; 3]], t: &[u32]| [v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]];
        for along_x in [false, true] {
            let (n_cards, cards) = side_cover(&mut near.indices.chunks_exact(3).map(|t| (tri(&near.positions, t), if near.part[t[0] as usize] == 1 { opaque } else { 1.0 })), along_x);
            let (n_near, all) = side_cover(&mut tris_of(&b).into_iter().map(|t| (t.0, 1.0)), along_x);
            let (_, mass) = side_cover(&mut tris_of(&b).into_iter().filter(|t| t.1 == 2).map(|t| (t.0, 1.0)), along_x);
            eprintln!(
                "coyote brush along {}: side outline {:.2} m2 under the cards, cover {:.2} m2 ({:.0} %); {:.2} m2 under the near level, cover {:.2} m2 ({:+.0} % on the cards'), the mass alone {:.2} m2",
                if along_x { "x" } else { "z" },
                n_cards as f32 * 1e-4,
                cards * 1e-4,
                100.0 * cards / n_cards.max(1) as f32,
                n_near as f32 * 1e-4,
                all * 1e-4,
                100.0 * (all / cards - 1.0),
                mass * 1e-4
            );
            assert!((all - cards).abs() <= COVER_TOLERANCE * cards, "along x {along_x}: cover {:.3} m2 against the cards' {:.3}", all * 1e-4, cards * 1e-4);
        }
    }

    /// Why the sage keeps its cards: its lobes are well under a pixel across the near level.
    #[test]
    fn sage_lobes_are_under_a_pixel_at_the_near_level() {
        let lib = shrub_library();
        let lod = cook_shrubs(ON, Some(&lib)).entries[1].lod;
        // metres a 1080p pixel spans at distance d under the game camera.
        let px = |d: f32| 2.0 * d * (crate::camera::GAME_FOV_Y_DEG.to_radians() / 2.0).tan() / 1080.0;
        let (near_px, far_px) = (SAGE_LOBE_WIDTH_M[1] / px(2.0), SAGE_LOBE_WIDTH_M[1] / px(lod[0]));
        eprintln!("sage lobes: at most {near_px:.2} px at 2 m, {far_px:.3} px at {} m; a 1 px strip there is {:.1} mm", lod[0], px(lod[0]) * 1e3);
        assert!(near_px < 0.6 && far_px < 0.1);
    }
}
