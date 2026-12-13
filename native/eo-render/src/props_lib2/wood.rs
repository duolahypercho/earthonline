//! One procedural-wood path for the plants the props library cooks (`--plant-bark`, opt-in;
//! G4 of the vegetation plan, `vegetation-fix-evidence/global-plan.md` section 2, lane L4).
//!
//! A woody part goes through [`limb`]: one welded surface along a chain of points (a ring at
//! every point and none capped between them, so a knee is one joint, not two pipes meeting),
//! its UVs in metres of the vegetation atlas's scanned bark ([`BARK_PERIOD_M`] along,
//! [`BARK_TILE_U_M`] round), a radius floor ([`WHOLE_TILE_MIN_R_M`]) under which the bark is
//! laid at its true size instead of squeezed round the limb, the wind weight written at every
//! ring, and the tint of the plant's bark class ([`BarkClass`]): the class's colour as
//! measured on photographs, at the scanned bark's drawn level.
//!
//! With `--plant-bark` it draws the bank willow's limbs, wands and boughs
//! (vegetation_models.rs), the verge's exposed roots and fallen logs (verge_life.rs, which
//! before took the Monterey cypress's INFERRED tint for both) and the Polo Field tea-tree
//! hedge's stems (tea_tree.rs). Without it the verge keeps `--verge-bark`'s mapping
//! ([`Bark::verge`]: the cypress tint, a whole tile round every limb), drawn by the same
//! [`limb`] (byte for byte as before), and the willow and the tea tree their capped pipes.
//! Not on this path yet: the woodland ivy's runners and the leaf litter's twigs
//! (verge_life.rs: no bark class is measured for them), coyote brush's near wood
//! (shrub_leaves.rs, held with `--shrub-leaves`), the arbor trees (the vegetation plan's V3),
//! the ez-tree atlas trunks.
use super::{Builder, Out};
use glam::Vec3;
use std::f32::consts::TAU;

/// The bark tile's period along a limb, m: the vegetation atlas's provenance
/// (`public/assets/vegetation/ez-vegetation-v1.provenance.json`, `transform`:
/// "bark 512x1024 resized to 512x512 tiles; the material restores aspect with a
/// 0.45 m vertical period"; the scan is ambientCG Bark001, CC0 1.0).
///
/// The arbor trees map the same cell at another scale (eo-props arbor/mesh.rs: the whole cell
/// once round a branch, and `BARK_PERIOD_M` 1.2 m up it, or with `--arbor2` as far up as round
/// it). A root or log under an arbor tree so shows a finer grain than the trunk beside it
/// (INFERRED from the two mappings: 1.2 / 0.45 = 2.7x along; round a 0.3 m trunk a tile spans
/// 0.47 m, 2.1x this one's 0.225 m). This keeps the provenance's period; the arbor mapping
/// moves in the vegetation plan's V3.
pub(crate) const BARK_PERIOD_M: f32 = 0.45;
/// The tile's width round a limb, m: its 512 px are half the scan's 1024 px height.
pub(crate) const BARK_TILE_U_M: f32 = BARK_PERIOD_M * 512.0 / 1024.0;
/// The radius floor of the metre mapping, m: the limb whose girth is half a tile. From it up
/// a limb takes whole tiles round (the bark meets itself at the seam, squeezed or stretched
/// at most 2x); under it the bark is laid at its true size, a part of a tile round (a seam
/// under 0.11 m of girth). `--verge-bark`'s mapping put a whole tile round every limb: a
/// 2 mm twig's bark squeezed 18x.
pub(crate) const WHOLE_TILE_MIN_R_M: f32 = 0.5 * BARK_TILE_U_M / TAU;

/// The scanned bark cell's mean linear colour: the vegetation atlas
/// (`public/assets/vegetation/ez-vegetation-atlas-v1.png`, sha256 f3b16277..., cell x 0,
/// y 1536, 2048 x 512 px, every tile the same), measured by
/// `vegetation-fix-evidence/lanes/w2-g4-plant-wood/tools/bark_cell_mean.py`
/// (`bark-cell-mean.json`). A class's tint over it gives the class's colour.
pub(crate) const SCAN_MEAN_LIN: [f32; 3] = [0.228_624_76, 0.220_627_57, 0.202_958_89];

/// The Monterey cypress's bark tint (eo-props eztree/coastal.rs `coastal-cypress`, an INFERRED
/// tint as that module records): what `--verge-bark` multiplies the scan by, read there from
/// `EzData`. Here only for the drawn level [`level`] keeps.
const CYPRESS_TINT: [f32; 3] = [0.62, 0.52, 0.44];

/// Rec. 709 luminance of a linear colour.
fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The drawn bark's mean luminance (linear albedo, about 0.119): the verge's bark as
/// `--verge-bark` draws it (the cypress tint over the scan), kept for every class. The
/// photographs below are within-frame ratios with no reference target in the frame, so they
/// give a colour's hue and not its level (INFERRED, as the cypress tint it keeps).
pub(crate) fn level() -> f32 {
    luminance(std::array::from_fn(|k| SCAN_MEAN_LIN[k] * CYPRESS_TINT[k]))
}

/// A plant's bark class: the colour of its wood, measured on photographs of the plant (mean
/// linear r/g and b/g of bark regions, sRGB decoded; region boxes, crops and numbers in
/// `engine-loop/rounds/w2r1/veg-wood/measure/` (`region-colours.json`,
/// `region-colours-w2r1b.json`) and `vegetation-fix-evidence/lanes/w2-g4-plant-wood/
/// region-colours.json`, by that lane's `tools/measure_regions.py`). Regions are bark in sun
/// or soft daylight; bark in deep shade is left out (its blue is the sky's light, which the
/// renderer adds). Within-frame ratios: tagged INFERRED until a photograph with a reference
/// target exists (the vegetation plan's photo-colour decision).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarkClass {
    /// Arroyo willow (*Salix lasiolepis*): an old limb's grey bark.
    WillowLimb,
    /// Arroyo willow: a current-year shoot (the wand a willow's leaves hang on), olive-yellow.
    WillowShoot,
    /// An exposed tree root on an eroded lake bank, and a Monterey cypress's root flare (the
    /// verge's flare is a "eucalyptus / Monterey cypress", verge_life.rs).
    Root,
    /// A fallen, weathered Monterey cypress (*Cupressus macrocarpa*) limb, and the cypress
    /// trunks on Stow Lake's banks: the fallen woodland log's bark ("eucalyptus / Monterey
    /// cypress", verge_life.rs).
    CypressLog,
    /// Australian tea tree (*Leptospermum laevigatum*): the Polo Field hedge's stems.
    TeaTree,
}

impl BarkClass {
    pub(crate) const ALL: [BarkClass; 5] = [BarkClass::WillowLimb, BarkClass::WillowShoot, BarkClass::Root, BarkClass::CypressLog, BarkClass::TeaTree];

    /// The class's measured (r/g, b/g) and where it was measured.
    pub(crate) fn ratios(self) -> ([f32; 2], &'static str) {
        // (each the mean of the regions named; per-region values in the files above)
        match self {
            BarkClass::WillowLimb => (
                [(1.075 + 1.090) / 2.0, (0.827 + 0.867) / 2.0],
                "regions salix20-limb-sun, salix20-limb-part: iNaturalist 75564287 photo 123641780 (Peter Brastow, CC BY, 2021-04-28, San Francisco Bay shore, midday sun)",
            ),
            BarkClass::WillowShoot => (
                [(1.667 + 1.493) / 2.0, (0.233 + 0.336) / 2.0],
                "regions salix21-wand-a, salix21-wand-b: iNaturalist 75564287 photo 123641794 (Peter Brastow, CC BY, 2021-04-28, midday sun)",
            ),
            BarkClass::Root => (
                [
                    (1.232_750_6 + 1.225_225_8 + 1.142_315_4 + 1.075_599_2) / 4.0,
                    (0.844_275_4 + 0.827_903_4 + 0.949_378_5 + 0.976_507_5) / 4.0,
                ],
                "regions roots1-roots-a, -b: Wikimedia Commons \"Roots and Soil Erosion.jpg\" (Wing-Chi Poon, CC BY-SA 2.5, measured only; roots on an eroded bank at water); cyp15673938-flare-left, -right: iNaturalist 15673938 photo 23395181 (Alison Northup, CC BY, 2018-08-15, a Monterey cypress's root flare at 37.7561, -122.4727, soft daylight)",
            ),
            BarkClass::CypressLog => (
                [(1.075_817_5 + 1.091_756_1 + 1.076_927_1) / 3.0, (0.877_570_2 + 1.051_152_9 + 1.078_427_9) / 3.0],
                "regions cyp15673938-fallen-limb: iNaturalist 15673938 photo 23395181 (a fallen, weathered Monterey cypress limb on the ground, San Francisco, CC BY); stow1-cypress-trunk-a, -b: Wikimedia Commons \"Stow Lake in the Golden Gate Park (TK1).JPG\" (CC BY-SA 3.0, measured only, overcast)",
            ),
            BarkClass::TeaTree => (
                [(1.029_370_0 + 1.093_229_0) / 2.0, (0.973_635_6 + 1.014_587_8) / 2.0],
                "regions lepto2-branch-lit, lepto2-trunk-lit: Wikimedia Commons \"Leptospermum laevigatum (7081144943).jpg\" (Akos Kokai, CC BY 2.0, 2012-04-15 18:38, Golden Gate Park near the Polo Field at 37.768066, -122.489728; the lit branch and trunk, the shaded trunks left out)",
            ),
        }
    }

    /// The tint (linear) that gives the scan's mean this class's ratios at [`level`].
    pub(crate) fn tint(self) -> [f32; 3] {
        let ([rg, bg], _) = self.ratios();
        let g = level() / luminance([rg, 1.0, bg]);
        let drawn = [rg * g, g, bg * g];
        std::array::from_fn(|k| drawn[k] / SCAN_MEAN_LIN[k])
    }
}

/// The vegetation atlas's scanned bark as a plant's wood takes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bark {
    /// The library's textured bark (props_lib.rs `m_bark`: P_TEX | P_BIG, big layer 0).
    pub m: u32,
    /// The bark cell in the builder's UVs (rows top first): u0, v0, u1, v1.
    pub cell: [f32; 4],
    /// The tiles side by side across the cell (props-js `vegetationAtlas.bark.tiles`; they
    /// are the same tile, which wraps).
    pub tiles: f32,
    /// The bark's tint (linear), multiplying the scan.
    pub tint: [f32; 3],
    /// The metre mapping's radius floor ([`WHOLE_TILE_MIN_R_M`]); off, a whole tile round
    /// every limb (`--verge-bark`'s mapping).
    pub metres: bool,
}

impl Bark {
    /// The atlas's bark cell `bark` (props-js `vegetationAtlas.bark`: u0, v0, u1, v1 with v
    /// up, and its tiles; the cell the street tree maps, props_lib.rs, and part of the
    /// library's key, `PropLibrary::key_with`) in the builder's UVs, and its tiles.
    fn cell(bark: &serde_json::Value) -> Option<([f32; 4], f32)> {
        let f = |k: &str| bark[k].as_f64().map(|x| x as f32);
        Some(([f("u0")?, 1.0 - f("v1")?, f("u1")?, 1.0 - f("v0")?], f("tiles")?.round().max(1.0)))
    }

    /// `--verge-bark`'s bark: material `m`, the atlas's cell `bark` and the Monterey cypress's
    /// bark tint ([0.62, 0.52, 0.44], read from `EzData`; coastal.rs is in the key with the
    /// verge), a whole tile round every limb. The log and the root flare are a "eucalyptus /
    /// Monterey cypress"; the cypress's tint is taken, the blue gum's ([0.95, 0.90, 0.80])
    /// being its pale peeled trunk. None when either is missing.
    pub(crate) fn verge(m: u32, bark: &serde_json::Value) -> Option<Self> {
        let (cell, tiles) = Self::cell(bark)?;
        let tint = eo_props::eztree::EzData::get().ok()?.species("coastal-cypress").ok()?.bark_tint.map(|c| c as f32);
        Some(Self { m, cell, tiles, tint, metres: false })
    }

    /// (`--plant-bark`) The bark of class `class`: material `m`, the atlas's cell `bark`, the
    /// class's tint, the metre mapping. None when the cell is missing.
    pub(crate) fn of_class(m: u32, bark: &serde_json::Value, class: BarkClass) -> Option<Self> {
        let (cell, tiles) = Self::cell(bark)?;
        Some(Self { m, cell, tiles, tint: class.tint(), metres: true })
    }

    /// (`--plant-bark`) This bark's material and cell in class `class`: the class's tint and
    /// the metre mapping.
    pub(crate) fn of(self, class: BarkClass) -> Self {
        Self { tint: class.tint(), metres: true, ..self }
    }

    /// The bark's colour at `y` m up: the tint, darker at the foot as every tree's bark is
    /// (eo-props arbor/mesh.rs `bark_colour` and eztree/geometry.rs `remap_bark`: 0.82 at
    /// the ground, 1 from 1.2 m).
    pub(crate) fn colour(&self, y: f32) -> [u8; 3] {
        let foot = 0.82 + 0.18 * (y.max(0.0) / 1.2).min(1.0);
        self.tint.map(|c| crate::props_lib2::to_srgb8(c * foot))
    }

    /// The UV `u` tiles round and `v` (0..1) of a period along, inside the cell.
    pub(crate) fn uv(&self, u: f32, v: f32) -> [f32; 2] {
        let c = self.cell;
        [c[0] + (c[2] - c[0]) * (u / self.tiles).clamp(0.0, 1.0), c[1] + (c[3] - c[1]) * v.clamp(0.0, 1.0)]
    }

    /// The tiles round a limb of radius `r`: whole tiles (at least one, at most the cell's),
    /// so the bark meets itself at the seam; with the metre mapping, under the radius floor
    /// the girth's own share of a tile.
    pub(crate) fn tiles_round(&self, r: f32) -> f32 {
        let girth = TAU * r / BARK_TILE_U_M;
        if self.metres && r < WHOLE_TILE_MIN_R_M { girth.max(0.0) } else { girth.round().clamp(1.0, self.tiles) }
    }

    /// Vertices `from..` into the cell (their UVs `u` tiles round, `v` periods along, from
    /// `f(vertex)`) and the bark's colour.
    pub(crate) fn paint(&self, b: &mut Builder, from: usize, f: impl Fn(usize, [f32; 3]) -> [f32; 2]) {
        for (j, v) in b.v[from..].iter_mut().enumerate() {
            let [u, t] = f(j, v.pos);
            v.uv = self.uv(u, t).map(|c| (c.clamp(0.0, 1.0) * 65535.0).round() as u16);
            let c = self.colour(v.pos[1]);
            v.color = [c[0], c[1], c[2], 255];
            v.material = self.m;
        }
    }
}

/// (`--plant-bark`) The bark of `class` for a model the library cooks: None without the
/// switch (this process's `eo_landmarks::vegetation::plant_detail()`), the model keeping its
/// own wood. See [`plant_bark_with`].
pub(crate) fn plant_bark(out: &mut Out, m_bark: u32, bark_cell: &serde_json::Value, class: BarkClass) -> Option<Bark> {
    plant_bark_with(out, m_bark, bark_cell, class, eo_landmarks::vegetation::plant_detail().plant_bark)
}

/// The bark of `class` when `on`: the library's atlas bark material `m_bark` while it is
/// textured (without the atlas a tint over no scan is pale) and the atlas's bark cell
/// `bark_cell` (props-js `vegetationAtlas.bark`). When on and either is missing, None and a
/// line in the library's missing list (the model keeps its own wood).
pub(crate) fn plant_bark_with(out: &mut Out, m_bark: u32, bark_cell: &serde_json::Value, class: BarkClass, on: bool) -> Option<Bark> {
    if !on {
        return None;
    }
    let textured = out.materials.get(m_bark as usize).is_some_and(|m| m.flags & crate::props_lib::P_TEX != 0);
    let bark = Bark::of_class(m_bark, bark_cell, class).filter(|_| textured);
    if bark.is_none() {
        out.missing.push(format!("--plant-bark: {class:?} keeps its own wood (the atlas bark is untextured or its cell is missing)"));
    }
    bark
}

/// The broken heartwood of a limb's end: the fallen log's own end-cap colours (centre, rim).
pub(crate) const HEARTWOOD: ([u8; 3], [u8; 3]) = ([142, 118, 86], [104, 84, 62]);

/// How a limb ends.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LimbEnd {
    /// In the soil or inside its parent: open.
    Open,
    /// A twig's or a rootlet's tip: closed to a point a radius on.
    Point,
    /// Broken off: a flat heartwood face on the flat material given.
    Broken(u32),
}

/// A unit vector square to the unit `t` (and +X for a zero `t`: never NaN).
fn perpendicular(t: Vec3) -> Vec3 {
    let p = if t.y.abs() < 0.9 { t.cross(Vec3::Y) } else { t.cross(Vec3::X) };
    unit_or(p, Vec3::X)
}

/// `v` made unit, or `or` where `v` is zero (or not finite).
fn unit_or(v: Vec3, or: Vec3) -> Vec3 {
    let u = v.normalize_or_zero();
    if u == Vec3::ZERO { or } else { u }
}

/// A limb through `pts` (radius `radii` at each, tapering between them) in `bark`, as eo-props
/// arbor/mesh.rs `tube` draws a branch: rings on parallel-transported frames, a seam column,
/// [`Bark::tiles_round`] round (by the mean radius) and one period every [`BARK_PERIOD_M`]
/// along, a pair of rings where the period wraps (no triangles between them), no caps between
/// its points: one welded surface, open at its start (in the soil or inside its parent). A
/// point's ring is square to the chord through its neighbours; a ring where a period wraps
/// between two points leans between theirs (their tangents blended by how far along it is), so
/// one close to a knee leans with the knee's ring and the band between them cannot fold.
/// Coincident points draw a flat ring, never NaN. `sway`: the wind weight at each point
/// (props_types.wgsl `pr_world`'s per-vertex sway), written at every ring between them, the
/// tip's and a broken face's the last ring's; None leaves the builder's (no sway).
pub(crate) fn limb(b: &mut Builder, bark: &Bark, pts: &[Vec3], radii: &[f32], sides: u32, end: LimbEnd, sway: Option<&[f32]>) {
    struct Ring {
        p: Vec3,
        r: f32,
        w: f32,
        t: Vec3,
        n: Vec3,
        v: f32,
    }
    let last = pts.len() - 1;
    let w_at = |i: usize| sway.map_or(0.0, |s| s[i]);
    // (where the chord is zero, the point's own segments', else up)
    let tangent = |i: usize| {
        let (a, c) = (pts[i.saturating_sub(1)], pts[(i + 1).min(last)]);
        unit_or(c - a, unit_or(pts[i] - a, unit_or(c - pts[i], Vec3::Y)))
    };
    let mut n = perpendicular(tangent(0));
    let transport = |n: Vec3, t: Vec3| {
        let p = n - t * n.dot(t);
        if p.length() > 1e-4 { p.normalize() } else { perpendicular(t) }
    };
    // (periods within 1e-3 of a whole one count as on it: no sliver bands)
    const EPS: f32 = 1e-3;
    let mut rings: Vec<Ring> = Vec::new();
    let mut s = 0.0f32;
    for i in 0..=last {
        let t = tangent(i);
        if i > 0 {
            let d = pts[i] - pts[i - 1];
            let seg = d.length().max(1e-6);
            let t_from = tangent(i - 1);
            let mut k = (s / BARK_PERIOD_M + EPS).floor() + 1.0;
            while k < (s + seg) / BARK_PERIOD_M - EPS {
                let f = (k * BARK_PERIOD_M - s) / seg;
                let (p, r) = (pts[i - 1].lerp(pts[i], f), radii[i - 1] + (radii[i] - radii[i - 1]) * f);
                let w = w_at(i - 1) + (w_at(i) - w_at(i - 1)) * f;
                // the two points' tangents blended (the segment's if they cancel)
                let tf = unit_or(t_from.lerp(t, f), unit_or(d, t));
                n = transport(n, tf);
                rings.push(Ring { p, r, w, t: tf, n, v: 1.0 });
                rings.push(Ring { p, r, w, t: tf, n, v: 0.0 });
                k += 1.0;
            }
            s += seg;
        }
        n = transport(n, t);
        let q = s / BARK_PERIOD_M;
        let v = q - q.floor();
        let (r, w) = (radii[i], w_at(i));
        if i > 0 && (q - q.round()).abs() < EPS {
            // a point on a whole period: the period ends and (unless it is the last) starts here
            rings.push(Ring { p: pts[i], r, w, t, n, v: 1.0 });
            if i < last {
                rings.push(Ring { p: pts[i], r, w, t, n, v: 0.0 });
            }
        } else {
            rings.push(Ring { p: pts[i], r, w, t, n, v });
        }
    }
    let tiles = bark.tiles_round(radii.iter().sum::<f32>() / radii.len() as f32);
    let base = b.v.len() as u32;
    let per = sides + 1;
    let first = b.v.len();
    for ring in &rings {
        let bn = ring.t.cross(ring.n);
        for k in 0..=sides {
            let a = TAU * (k % sides) as f32 / sides as f32;
            let dir = ring.n * a.cos() + bn * a.sin();
            let p = ring.p + dir * ring.r;
            b.vert(p.to_array(), dir.to_array(), bark.uv(tiles * k as f32 / sides as f32, ring.v), bark.colour(p.y), bark.m);
        }
    }
    if sway.is_some() {
        for (j, v) in b.v[first..].iter_mut().enumerate() {
            v.pad = rings[j / per as usize].w.to_bits();
        }
    }
    for j in 0..rings.len() as u32 - 1 {
        if rings[j as usize].v == 1.0 && rings[j as usize + 1].v == 0.0 {
            continue;
        }
        for k in 0..sides {
            let a = base + j * per + k;
            b.tri(false, a, a + 1, a + per + 1);
            b.tri(false, a, a + per + 1, a + per);
        }
    }
    let end_ring = rings.last().expect("a limb's rings");
    let ring0 = base + (rings.len() as u32 - 1) * per;
    let end_from = b.v.len();
    match end {
        LimbEnd::Open => {}
        LimbEnd::Point => {
            let apex = end_ring.p + end_ring.t * end_ring.r;
            let v = end_ring.v + end_ring.r / BARK_PERIOD_M;
            let tip = b.vert(apex.to_array(), end_ring.t.to_array(), bark.uv(0.5 * tiles, v), bark.colour(apex.y), bark.m);
            for k in 0..sides {
                b.tri(false, ring0 + k, ring0 + k + 1, tip);
            }
        }
        LimbEnd::Broken(m) => {
            let bn = end_ring.t.cross(end_ring.n);
            let flat = |b: &mut Builder, p: Vec3, c: [u8; 3]| b.vert(p.to_array(), end_ring.t.normalize_or_zero().to_array(), [0.0; 2], c, m);
            let ctr = flat(b, end_ring.p, HEARTWOOD.0);
            let rim = b.v.len() as u32;
            for k in 0..sides {
                let a = TAU * k as f32 / sides as f32;
                flat(b, end_ring.p + (end_ring.n * a.cos() + bn * a.sin()) * end_ring.r, HEARTWOOD.1);
            }
            for k in 0..sides {
                b.tri(false, ctr, rim + k, rim + (k + 1) % sides);
            }
        }
    }
    if sway.is_some() {
        for v in &mut b.v[end_from..] {
            v.pad = end_ring.w.to_bits();
        }
    }
}

/// The point a share `f` (0..1) of the way along the chain `pts` by length.
pub(crate) fn along(pts: &[Vec3], f: f32) -> Vec3 {
    let total: f32 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    let mut left = f.clamp(0.0, 1.0) * total;
    for w in pts.windows(2) {
        let seg = (w[1] - w[0]).length();
        if left <= seg && seg > 0.0 {
            return w[0].lerp(w[1], left / seg);
        }
        left -= seg;
    }
    *pts.last().expect("a chain's points")
}

/// The least share (0..1) of the way along the chain `pts` by length at which it stands at
/// least `y` high (1 if it never does).
pub(crate) fn share_at_height(pts: &[Vec3], y: f32) -> f32 {
    let total: f32 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    if total <= 0.0 || pts[0].y >= y {
        return 0.0;
    }
    let mut s = 0.0;
    for w in pts.windows(2) {
        let seg = (w[1] - w[0]).length();
        if w[1].y >= y {
            let f = if w[1].y > w[0].y { (y - w[0].y) / (w[1].y - w[0].y) } else { 1.0 };
            return ((s + f.clamp(0.0, 1.0) * seg) / total).clamp(0.0, 1.0);
        }
        s += seg;
    }
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn bark_cell() -> serde_json::Value {
        // props-js `vegetationAtlas.bark` (public/data/props-js-consts or the atlas's own
        // record): the cell the street tree maps; its values here only shape the UVs.
        serde_json::json!({"u0": 0.0, "v0": 0.0, "u1": 1.0, "v1": 0.25, "tiles": 4})
    }

    /// Every class's drawn mean (the scan's mean times its tint) has its measured ratios and
    /// the kept level; no tint channel above 1 (its sRGB vertex colour would clip).
    #[test]
    fn bark_classes_draw_their_measured_colour_at_the_kept_level() {
        let lvl = level();
        assert!((lvl - 0.1186).abs() < 5e-4, "level {lvl}");
        for c in BarkClass::ALL {
            let t = c.tint();
            let drawn: [f32; 3] = std::array::from_fn(|k| SCAN_MEAN_LIN[k] * t[k]);
            let ([rg, bg], src) = c.ratios();
            assert!(!src.is_empty());
            assert!((drawn[0] / drawn[1] - rg).abs() < 1e-4 && (drawn[2] / drawn[1] - bg).abs() < 1e-4, "{c:?}: {drawn:?}");
            assert!((luminance(drawn) - lvl).abs() < 1e-5, "{c:?}");
            assert!(t.iter().all(|v| (0.0..=1.0).contains(v)), "{c:?}: {t:?}");
        }
        // the old limb grey, the shoot olive-yellow, the root warmer than the log
        let ratio = |c: BarkClass| c.ratios().0;
        assert!(ratio(BarkClass::WillowShoot)[1] < 0.4 && ratio(BarkClass::WillowLimb)[1] > 0.8);
        assert!(ratio(BarkClass::Root)[0] > ratio(BarkClass::CypressLog)[0]);
    }

    /// The metre mapping never squeezes the bark more than 2x round a limb (`--verge-bark`'s
    /// whole tile squeezed a 2 mm twig's 18x); under the floor a twig takes its girth's share.
    #[test]
    fn the_radius_floor_keeps_bark_at_true_size_round_thin_limbs() {
        let cell = bark_cell();
        let metres = Bark::of_class(0, &cell, BarkClass::WillowShoot).expect("a cell");
        let whole = Bark { metres: false, ..metres };
        let squeeze = |b: &Bark, r: f32| b.tiles_round(r) * BARK_TILE_U_M / (TAU * r);
        assert!((squeeze(&whole, 0.002) - 17.9).abs() < 0.1, "{}", squeeze(&whole, 0.002));
        let mut worst = 0.0f32;
        for i in 1..=2000 {
            let r = i as f32 * 0.0001;
            // (past 4 tiles round, r > 0.143 m, the cell's tiles stretch: not a squeeze)
            worst = worst.max(squeeze(&metres, r));
        }
        assert!(worst <= 2.0 + 1e-4, "worst squeeze {worst}");
        assert!((squeeze(&metres, 0.002) - 1.0).abs() < 1e-5);
        assert!((WHOLE_TILE_MIN_R_M - 0.0179).abs() < 1e-4);
    }

    /// A limb through a sharp knee is one welded surface: its only open edges are the ring it
    /// starts at (inside its parent or the soil) when it ends in a point; every ring between
    /// carries the wind weight its points interpolate.
    #[test]
    fn a_limb_is_one_welded_surface_with_its_wind_weights() {
        let bark = Bark::of_class(7, &bark_cell(), BarkClass::WillowLimb).expect("a cell");
        let pts = [Vec3::new(0.0, -0.18, 0.0), Vec3::new(0.3, 0.6, 0.1), Vec3::new(0.9, 1.4, 0.2)];
        let sway = [0.0, 0.05, 0.12];
        for sides in [3u32, 6] {
            let mut b = Builder::default();
            limb(&mut b, &bark, &pts, &[0.013, 0.007, 0.007], sides, LimbEnd::Point, Some(&sway));
            assert!(b.v.iter().all(|v| v.material == 7 && v.pos.iter().all(|c| c.is_finite())));
            // open edges, by position (period pairs and the seam column share positions)
            let key = |i: u32| b.v[i as usize].pos.map(|c| (c * 1e5).round() as i64);
            let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
            for t in b.opaque.chunks(3) {
                for (a, c) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    let (ka, kc) = (key(a), key(c));
                    if ka == kc {
                        continue;
                    }
                    *edges.entry(if ka < kc { (ka, kc) } else { (kc, ka) }).or_default() += 1;
                }
            }
            let open: Vec<_> = edges.iter().filter(|(_, n)| **n == 1).map(|(e, _)| *e).collect();
            assert_eq!(open.len(), sides as usize, "{sides} sides: open edges {open:?}");
            // ...all on the start ring
            let start = pts[0];
            for (a, c) in open {
                for p in [a, c] {
                    let p = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 1e5;
                    assert!(((p - start).length() - 0.013).abs() < 1e-3, "{p:?}");
                }
            }
            // wind weights: 0 at the start, the knee's at the knee, the tip's past it
            let w = |v: &crate::props_lib::PropVertex| f32::from_bits(v.pad);
            for v in &b.v {
                let p = Vec3::from(v.pos);
                if (p - pts[0]).length() < 0.014 {
                    assert!(w(v) < 0.01, "{p:?} {}", w(v));
                }
                if (p - pts[2]).length() < 0.015 {
                    assert!((w(v) - 0.12).abs() < 0.01, "{p:?} {}", w(v));
                }
                assert!((0.0..=0.12 + 1e-6).contains(&w(v)));
            }
        }
    }

    /// `--verge-bark`'s mapping (no metres, no sway) leaves the vertices' wind weight as the
    /// builder writes it.
    #[test]
    fn the_verge_mapping_writes_no_sway() {
        let bark = Bark { m: 1, cell: [0.0, 0.75, 1.0, 1.0], tiles: 4.0, tint: CYPRESS_TINT, metres: false };
        let mut b = Builder::default();
        limb(&mut b, &bark, &[Vec3::ZERO, Vec3::Y], &[0.03, 0.02], 5, LimbEnd::Broken(2), None);
        assert!(b.v.iter().all(|v| v.pad == 0));
    }

    /// The plants' bark is drawn only with the switch on and the atlas bark textured with a
    /// cell; on without either, None and one line in the library's missing list.
    #[test]
    fn plant_bark_needs_the_switch_and_the_textured_atlas() {
        use crate::props_lib::{P_BIG, P_TEX};
        for (on, flags, cell, want) in [
            (false, P_TEX | P_BIG, bark_cell(), false),
            (true, P_TEX | P_BIG, bark_cell(), true),
            (true, 0, bark_cell(), false),
            (true, P_TEX | P_BIG, serde_json::Value::Null, false),
        ] {
            let (mut meshes, mut v, mut i, mut materials, mut layers, mut sources, mut missing) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let mut models = vec![];
            let m = crate::props_lib2::push_mat(&mut materials, [255; 3], 0.9, 0.0, flags, 0);
            let mut out = Out { b: Builder::default(), meshes: &mut meshes, v: &mut v, i: &mut i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
            let bark = plant_bark_with(&mut out, m, &cell, BarkClass::TeaTree, on);
            assert_eq!(bark.is_some(), want, "on {on} flags {flags}");
            if let Some(bark) = bark {
                assert!(bark.metres && bark.m == m && bark.tint == BarkClass::TeaTree.tint());
            }
            assert_eq!(missing.len(), usize::from(on && !want), "on {on} flags {flags}: {missing:?}");
        }
    }

    #[test]
    fn along_and_share_at_height_walk_the_chain_by_length() {
        let pts = [Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 1.0, 0.0)];
        assert_eq!(along(&pts, 0.0), pts[0]);
        assert_eq!(along(&pts, 1.0), pts[2]);
        assert!((along(&pts, 0.25) - Vec3::new(0.0, 0.5, 0.0)).length() < 1e-6);
        assert!((along(&pts, 0.75) - Vec3::new(0.5, 1.0, 0.0)).length() < 1e-6);
        assert!((share_at_height(&pts, 0.2) - 0.1).abs() < 1e-6);
        assert_eq!(share_at_height(&pts, -1.0), 0.0);
        assert_eq!(share_at_height(&pts, 2.0), 1.0);
    }
}
