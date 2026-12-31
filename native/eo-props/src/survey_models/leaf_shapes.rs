//! (`--leaf-shapes`) What a close blade polygon draws. The camera-only crown
//! (foliage/canopy.rs) places some 3,500 six-triangle polygons a tree, each
//! 0.2 to 0.36 m long. Drawn as they are they read as flat hexagons. With the
//! switch a polygon is a canvas: the renderer cuts leaves of the species'
//! own outline out of it (eo-render props_leaf_shapes.wgsl), a short shoot
//! of several for the small-leaved kinds, one palmate leaf for the planes
//! and maples.
//!
//! The polygon carries its kind and a number of its own in its texture
//! coordinates: tile 15 of the survey atlas is taken as a 16 by 16 grid (a
//! row a kind, a column a number), and a polygon maps the whole of one cell
//! (`cell`). No vertex attribute, instance, draw or texture is added.
//!
//! Dimensions are over the polygon's length, whose mean is 0.27 m (0.32 m
//! for the slender kinds 9 to 14, canopy.rs `size`). Leaf lengths, shapes,
//! margins and arrangement follow the floras' descriptions of the kind's
//! commonest San Francisco street species:
//!
//! | Kind | Species read | Leaf |
//! | --- | --- | --- |
//! | elliptic | Metrosideros excelsa, Tristaniopsis laurina, Pittosporum undulatum | elliptic, entire, leathery, 5-14 cm, 2-3 times as long as wide |
//! | broad | Ficus microcarpa, Magnolia grandiflora | elliptic to obovate, entire, glossy, 5-20 cm |
//! | deciduous | Prunus cerasifera, Pyrus calleryana, Ulmus parvifolia | ovate, toothed, 3-8 cm, on a slender petiole |
//! | lobed | Platanus x hispanica | palmate, 3-5 lobes about as long as wide, coarse teeth, 12-25 cm, long petiole |
//! | maple | Liquidambar styraciflua, Acer rubrum | palmate, 5 pointed lobes, fine teeth, 7-19 cm |
//! | oak | Quercus agrifolia | oval, convex, spine-toothed, 2-6 cm |
//! | fan | Ginkgo biloba | fan, 5-10 cm across, forking veins, long petiole |
//! | compound | Fraxinus uhdei and the other once-pinnate kinds | 5-9 lance leaflets of 5-10 cm, toothed |
//! | divided | Jacaranda mimosifolia, Schinus molle | many oblong leaflets of 1-4 cm along a rachis |
//! | narrow | Olea europaea | opposite, lance, entire, 4-10 cm by 1-3 cm |
//! | weeping | Maytenus boaria, Salix babylonica | alternate, lance, finely toothed, 2.5-5 cm (the mayten), close-set |
//! | gum | Eucalyptus globulus, Corymbia ficifolia | sickle to lance, entire, 10-25 cm, pendent |
//! | pine | Pinus radiata | needles of 8-15 cm in threes, crowded along the shoot (a needle every 7 mm a side) |
//! | needle | Sequoia sempervirens | flat needles of 1.5-2.5 cm, crowded in two ranks (one every 6 mm a side) |
//! | cypress | Hesperocyparis macrocarpa | dense sprays of cord-like branchlets of scale leaves (one every 15 mm a side) |
//!
//! (Jepson eFlora; Flora of North America; Flora of China; Cal Poly
//! SelecTree. The values are read from those descriptions, not measured
//! from specimens: INFERRED within each range.)

use super::AtlasRect;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any geometry or library jobs.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

// (`--measured-leaves`) the species' blade length and measured leaf area at
// every level (foliage/canopy/measured.rs).
static MEASURED: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any geometry or library jobs.
pub fn set_measured(on: bool) {
    MEASURED.store(on, Ordering::Relaxed);
}

/// Needs the natural leaves (`--natural-leaves`): there is no sprig frame without them.
pub fn measured() -> bool {
    MEASURED.load(Ordering::Relaxed) && super::natural_leaves()
}

/// The measured table covers the street inventory. Inspection specimens have
/// their own authored sprigs and never occupy a street slot.
pub(super) fn measured_for(row: usize) -> bool {
    measured() && super::index(row).is_some()
}

// (`--full-crowns`) shoots that hang on each other, limbs as thick as what they carry, and
// crowns no thinner than city trees' (foliage/canopy/ramify.rs, measured.rs).
static FULL: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any geometry or library jobs.
pub fn set_full(on: bool) {
    FULL.store(on, Ordering::Relaxed);
}

/// Needs the measured leaves (`--measured-leaves`): they hold the leaf area it raises.
pub fn full() -> bool {
    FULL.load(Ordering::Relaxed) && measured()
}

/// This thread cooks the impostors' plain polygons (`close_meshes_plain`).
pub(super) fn baking() -> bool {
    PLAIN.get()
}

thread_local! {
    static PLAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Needs the close geometry (`--leaf-geometry`): there is no polygon to cut without it.
pub fn enabled() -> bool {
    !PLAIN.get() && ON.load(Ordering::Relaxed) && super::leaf_geometry()
}

/// Runs `f` on this thread as with the switch off (`close_meshes_plain`).
pub(super) fn plain<T>(f: impl FnOnce() -> T) -> T {
    let was = PLAIN.replace(true);
    let out = f();
    PLAIN.set(was);
    out
}

/// The cells across tile 15, each way: a row a kind, a column a `seed`.
pub const GRID: u32 = 16;
/// A polygon's own numbers a kind: `seed` runs 0..SEEDS.
pub const SEEDS: u32 = GRID;
/// The polygon keeps this much of its cell clear at each edge.
pub const INSET: f32 = 0.04;
pub const KINDS: usize = 15;

/// What one kind's polygon draws. Lengths are over the polygon's length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafShape {
    pub name: &'static str,
    /// The polygon's length over the generator's (1: as generated).
    pub scale: f32,
    /// The polygon's half-width over its length.
    pub aspect: f32,
    /// Leaves a side along the shoot. 0: one palmate leaf (`lobes`).
    pub count: f32,
    /// A leaf's length (a palmate leaf: its middle lobe's).
    pub length: f32,
    /// A leaf's (or lobe's) length over its width.
    pub slender: f32,
    /// Degrees between a leaf and the shoot.
    pub angle: f32,
    /// The blade is widest where t^widest = 0.5, t from its base to its tip
    /// (under 1 ovate, 1 elliptic, over 1 obovate).
    pub widest: f32,
    /// Under 1 round ended, 1 pointed, over 1 drawn out.
    pub taper: f32,
    /// Teeth a side, and their depth over the half-width.
    pub teeth: f32,
    pub tooth: f32,
    /// The petiole's share of the leaf's length (a palmate leaf: of the polygon's).
    pub petiole: f32,
    /// Opposite pairs; else alternate.
    pub opposite: bool,
    /// The shoot's stem: 0 a green rachis or petiole, 1 a brown twig.
    pub woody: f32,
    /// The blade's rise from its midrib over the run (negative: domed).
    pub fold: f32,
    /// The upper cuticle's roughness.
    pub gloss: f32,
    /// Secondary veins a side; 0 the midrib alone; negative that many forking striae.
    pub veins: f32,
    /// A palmate leaf's side lobes: the inner one's degrees and length, the outer one's.
    pub lobes: [f32; 4],
    /// Polygons at a bud (`at_node`). A plain blade is all leaf; a canvas
    /// keeps only its leaves, 21 to 53 % of it by kind (tmp/leaf-shapes
    /// sheet.py `--stats`), so a kind sets more leaves at each node to keep
    /// the crown's mass: some 0.55 of the plain crown's leaf area for the
    /// broad leaves, 0.45 for the needles (their crowns read as airy).
    pub fill: f32,
}

const fn shoot(name: &'static str) -> LeafShape {
    LeafShape {
        name,
        scale: 1.,
        aspect: 0.3,
        count: 4.,
        length: 0.33,
        slender: 2.4,
        angle: 52.,
        widest: 0.95,
        taper: 0.75,
        teeth: 0.,
        tooth: 0.,
        petiole: 0.1,
        opposite: false,
        woody: 1.,
        fold: 0.25,
        gloss: 0.42,
        veins: 9.,
        lobes: [0.; 4],
        fill: 1.3,
    }
}

/// In `foliage::family`'s order (the survey atlas's tile order).
pub const SHAPES: [LeafShape; KINDS] = [
    shoot("elliptic"),
    LeafShape { aspect: 0.34, count: 3., length: 0.42, slender: 2.1, angle: 50., widest: 1.05, taper: 0.7, fold: 0.18, gloss: 0.32, veins: 11., fill: 1.15, ..shoot("broad") },
    LeafShape { aspect: 0.27, count: 5., length: 0.27, slender: 1.75, angle: 55., widest: 0.72, taper: 0.85, teeth: 16., tooth: 0.1, petiole: 0.14, fold: 0.3, gloss: 0.5, veins: 8., fill: 1.2, ..shoot("deciduous") },
    // (a palmate leaf's petiole is long enough to keep its basal lobes' backs on the polygon)
    LeafShape { scale: 0.85, aspect: 0.5, count: 0., length: 0.78, slender: 1.5, widest: 0.5, taper: 0.85, teeth: 3., tooth: 0.2, petiole: 0.2, woody: 0., fold: 0.12, gloss: 0.5, veins: 6., lobes: [45., 0.6, 72., 0.4], fill: 1.6, ..shoot("lobed") },
    LeafShape { scale: 0.8, aspect: 0.5, count: 0., length: 0.78, slender: 2.3, widest: 0.62, taper: 1., teeth: 9., tooth: 0.12, petiole: 0.2, woody: 0., fold: 0.14, gloss: 0.5, veins: 7., lobes: [50., 0.62, 74., 0.36], fill: 2., ..shoot("maple") },
    LeafShape { aspect: 0.2, count: 7., length: 0.17, slender: 1.55, angle: 55., widest: 0.9, taper: 0.6, teeth: 5., tooth: 0.16, fold: -0.3, gloss: 0.38, veins: 5., fill: 1.3, ..shoot("oak") },
    LeafShape { aspect: 0.4, count: 3., length: 0.36, slender: 1.25, angle: 50., widest: 2.4, taper: 0.55, petiole: 0.38, fold: 0.1, gloss: 0.55, veins: -9., fill: 1.7, ..shoot("fan") },
    LeafShape { aspect: 0.33, count: 4., length: 0.34, slender: 3., angle: 55., widest: 0.8, taper: 0.9, teeth: 12., tooth: 0.07, petiole: 0.04, opposite: true, woody: 0., gloss: 0.48, fill: 1.6, ..shoot("compound") },
    LeafShape { aspect: 0.16, count: 13., length: 0.15, slender: 3.6, angle: 68., widest: 1., taper: 0.6, petiole: 0., opposite: true, woody: 0., fold: 0.15, gloss: 0.52, veins: 0., fill: 1.5, ..shoot("divided") },
    LeafShape { aspect: 0.2, count: 5., length: 0.24, slender: 4.8, angle: 40., widest: 1., taper: 0.75, petiole: 0.06, opposite: true, fold: 0.3, gloss: 0.5, veins: 0., fill: 2., ..shoot("narrow") },
    LeafShape { aspect: 0.14, count: 16., length: 0.14, slender: 5.5, angle: 30., widest: 0.85, taper: 0.9, teeth: 14., tooth: 0.05, petiole: 0.05, fold: 0.2, gloss: 0.46, veins: 0., fill: 2.2, ..shoot("weeping") },
    LeafShape { aspect: 0.2, count: 2., length: 0.56, slender: 5.5, angle: 20., widest: 0.7, taper: 0.95, fold: 0.15, gloss: 0.45, veins: 0., fill: 1.5, ..shoot("gum") },
    LeafShape { aspect: 0.21, count: 40., length: 0.42, slender: 45., angle: 26., widest: 1., taper: 0.35, petiole: 0., fold: 0., gloss: 0.5, veins: 0., fill: 2., ..shoot("pine") },
    LeafShape { aspect: 0.11, count: 44., length: 0.085, slender: 9., angle: 62., widest: 1., taper: 0.4, petiole: 0., opposite: true, woody: 0.5, fold: 0.1, gloss: 0.48, veins: 0., fill: 2.2, ..shoot("needle") },
    LeafShape { aspect: 0.2, count: 18., length: 0.24, slender: 9., angle: 38., widest: 1., taper: 0.3, teeth: 10., tooth: 0.3, petiole: 0., woody: 0.3, fold: 0., gloss: 0.6, veins: 0., fill: 1.8, ..shoot("cypress") },
];

/// The cell of tile 15 that carries `kind` and `seed`: mesh coordinates,
/// origin lower left (the renderer flips v, so its rows count from the top).
pub(super) fn cell(kind: u8, seed: u8) -> AtlasRect {
    debug_assert!((kind as usize) < KINDS);
    let step = 0.25 / GRID as f64;
    let u0 = 0.75 + (seed as u32 % SEEDS) as f64 * step;
    let v1 = 0.25 - kind as f64 * step;
    AtlasRect { u0, v0: v1 - step, u1: u0 + step, v1 }
}

/// The kind's polygon: its cell for `seed`, its half-width over its length,
/// its length over the generator's, and how much of the generator's fold it
/// keeps (a single palmate leaf lies nearly flat; a shoot's leaves stand off
/// their stem).
pub(super) fn canvas(kind: u8, seed: u8) -> (AtlasRect, f32, f32, f32) {
    let s = &SHAPES[kind as usize];
    (cell(kind, seed), s.aspect, s.scale, if s.count == 0. { 0.4 } else { 1. })
}

/// Polygons at one bud of `kind`: the kind's `fill`, its fraction taken by
/// `r` (the bud's own number, 0..1), so a crown carries `fill` a bud on average.
pub(super) fn at_node(kind: u8, r: f32) -> usize {
    let f = SHAPES[kind as usize].fill;
    f as usize + usize::from(r < f.fract())
}

/// A polygon's point in its cell: `u` along it (0..1), `w` across (-1..1).
pub(super) fn place(u: f32, w: f32) -> [f32; 2] {
    [INSET + (1. - 2. * INSET) * u, 0.5 + (0.5 - INSET) * w]
}

#[cfg(test)]
mod tests {
    use super::*;

    // The polygon: (0, 0), (0.25, +-1), (0.625, +-1), (1, 0) in (u, w).
    fn bound(x: f32) -> f32 {
        (4. * x).min(1.).min((1. - x) / 0.375).max(0.)
    }

    #[test]
    fn leaf_shapes_every_kind_has_a_cell_of_its_own() {
        let mut seen = std::collections::HashSet::new();
        for kind in 0..KINDS as u8 {
            for seed in 0..SEEDS as u8 {
                let c = cell(kind, seed);
                assert!(c.u0 >= 0.75 && c.u1 <= 1. && c.v0 >= 0. && c.v1 <= 0.25, "{kind} {seed} leaves tile 15");
                assert!(seen.insert(((c.u0 * 1024.) as u32, (c.v0 * 1024.) as u32)));
                // what the shader reads back (props_leaf_shapes.wgsl `pr_lsh_cut`)
                let [x, y] = place(0.3, -0.4);
                let uv = [c.u0 + x as f64 * (c.u1 - c.u0), 1. - (c.v0 + y as f64 * (c.v1 - c.v0))];
                let t = [uv[0] * 4. % 1. * GRID as f64, uv[1] * 4. % 1. * GRID as f64];
                assert_eq!((t[1].floor() as u32, t[0].floor() as u32), (kind as u32, seed as u32));
                let u = (t[0].fract() as f32 - INSET) / (1. - 2. * INSET);
                let w = (0.5 - t[1].fract() as f32) / (0.5 - INSET);
                assert!((u - 0.3).abs() < 1e-4 && (w + 0.4).abs() < 1e-4, "{u} {w}");
            }
        }
    }

    #[test]
    fn leaf_shapes_close_polygons_are_their_kinds_canvases() -> anyhow::Result<()> {
        use crate::survey_models as trees;
        // The switches are the process's: set them in a private test process,
        // so the other tests keep the original polygons.
        const CHILD: &str = "EO_TEST_LEAF_SHAPES";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe()?)
                .env(CHILD, "1")
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .status()?;
            anyhow::ensure!(status.success(), "leaf shape canvases failed");
            return Ok(());
        }
        trees::configure(true, true);
        trees::set_natural_leaves(true);
        trees::set_leaf_geometry(true);
        assert!(!enabled());
        let plain = trees::source_hash();
        let before = trees::close_meshes()?.step_by(4).collect::<anyhow::Result<Vec<_>>>()?;
        set(true);
        assert!(enabled());
        assert_ne!(plain, trees::source_hash());
        let cell = |uv: [f32; 2]| (((uv[0] - 0.75) * 64.).floor() as i32, ((0.25 - uv[1]) * 64.).floor() as i32);
        let mut kinds = std::collections::HashSet::new();
        for (tree, (row0, old)) in trees::close_meshes()?.step_by(4).zip(&before) {
            let (row, m) = tree?;
            let wood = m.user.wood_vertex_count as usize;
            // the same twigs; the kind's `fill` polygons a bud on average
            assert_eq!((row, wood), (*row0, old.user.wood_vertex_count as usize));
            assert_eq!(m.positions[..wood], old.positions[..wood]);
            let (now, was) = ((m.positions.len() - wood) / 7, (old.positions.len() - wood) / 7);
            assert!(now >= was && now as f32 <= 2.4 * was as f32, "{row}: {now} polygons for {was}");
            let mut own = None;
            for poly in m.uvs[wood..].chunks_exact(7) {
                // one cell a polygon; the whole hexagon: base, flanks, tip, centre
                let (seed, kind) = cell(poly[6]);
                assert!((0..SEEDS as i32).contains(&seed) && (0..KINDS as i32).contains(&kind), "{row}");
                assert!(poly.iter().all(|&uv| cell(uv) == (seed, kind)), "{row}: a polygon crosses its cell");
                assert_eq!(*own.get_or_insert(kind), kind, "{row}: one kind a tree");
                let c = self::cell(kind as u8, seed as u8);
                let at = |uv: [f32; 2]| [(uv[0] as f64 - c.u0) / (c.u1 - c.u0), (uv[1] as f64 - c.v0) / (c.v1 - c.v0)];
                for (k, want) in [(0., 0.), (0.25, -1.), (0.625, -1.), (1., 0.), (0.625, 1.), (0.25, 1.), (0.5, 0.)].into_iter().enumerate() {
                    let [x, y] = place(want.0, want.1);
                    let got = at(poly[k]);
                    assert!((got[0] - x as f64).abs() < 2e-3 && (got[1] - y as f64).abs() < 2e-3, "{row} vertex {k}: {got:?}");
                }
            }
            // attached where the plain blades are: a polygon's first vertex is a
            // plain bud, and every plain bud keeps its polygon
            let buds = |p: &[[f32; 3]]| p.chunks_exact(7).map(|v| v[0].map(f32::to_bits)).collect::<std::collections::HashSet<_>>();
            assert_eq!(buds(&m.positions[wood..]), buds(&old.positions[wood..]), "{row}: a polygon left the buds");
            kinds.insert(own.unwrap());
        }
        assert!(kinds.len() >= 8, "{kinds:?}");
        set(false);
        assert_eq!(plain, trees::source_hash());
        Ok(())
    }

    #[test]
    fn leaf_shapes_leaf_tips_stay_on_the_polygon() {
        for (kind, s) in SHAPES.iter().enumerate() {
            assert!(s.aspect > 0.05 && s.aspect <= 0.5 && s.scale > 0.4 && s.scale <= 1., "{}", s.name);
            assert!(s.slender >= 1. && s.widest > 0.3 && s.taper > 0.2 && s.tooth < 0.5 && (0.3..=0.7).contains(&s.gloss), "{}", s.name);
            assert!((1. ..=2.4).contains(&s.fill), "{}", s.name);
            assert_eq!((at_node(kind as u8, 0.), at_node(kind as u8, 0.999)), (s.fill.ceil() as usize, s.fill as usize), "{}", s.name);
            if s.count == 0. {
                // a palmate leaf: every lobe's tip inside, from the petiole's end
                assert!(s.petiole + s.length <= 0.99, "{}", s.name);
                for l in s.lobes.chunks_exact(2) {
                    let (sin, cos) = l[0].to_radians().sin_cos();
                    let (x, y) = (s.petiole + l[1] * cos, l[1] * sin);
                    assert!(y <= s.aspect * bound(x) + 1e-3, "{} lobe at {} degrees leaves the polygon", s.name, l[0]);
                }
            } else {
                // a shoot: a full leaf's reach fits the polygon's width. The shader looks
                // for a fragment's leaf at three nodes whatever the count (a leaf's sway
                // shrinks with the gap); 48 a side is a needle every 6 mm a side.
                let (sin, _) = s.angle.to_radians().sin_cos();
                assert!(s.length * sin <= s.aspect * 0.97, "{} leaf is wider than its polygon", s.name);
                assert!(s.count >= 2. && s.count <= 48. && s.petiole < 0.5, "{}", s.name);
            }
            assert!(kind < GRID as usize);
        }
    }
}
