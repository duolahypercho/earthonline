//! `--tree-forms` (off by default): each species in its own proportions, and
//! several shapes for the common ones (scripts/vegetation/build-survey-forms.py).
//! A shape's height, crown width and trunk diameter are its species' in the
//! city's tree list (but where its growth habit says otherwise,
//! data/survey-forms-v1.habits.json). Every shape is one more survey model:
//! shape 0 stands in its species' slot, the rest follow all the species. A
//! placed tree takes the shape nearest its own size.

use super::foliage::canopy::measured::{cover, longest_card, scale};
use super::*;

const DATA: &[u8] = include_bytes!("../../data/survey-forms-v1.json.gz");
pub(super) const NOTICE: &str = include_str!("../../data/survey-forms-v1.json.NOTICE.txt");
pub(super) const FORKS: &[u8] = include_bytes!("../../data/survey-forms-v1.forks.json");
static ON: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any geometry or library jobs.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The shapes are cooked for the natural foliage only.
pub fn active() -> bool {
    ON.load(Ordering::Relaxed) && natural_leaves() && survey_required()
}

/// A "row" at or past this names a survey slot (`SHAPE_REF + slot`), so the
/// near model and the impostor resolve one shape through `index`.
pub const SHAPE_REF: usize = 1 << 20;

/// The most a placed shape's width and height scales may differ, so a leaf
/// card is never stretched further.
pub const STRETCH: f32 = 1.25;

#[derive(Deserialize)]
struct Source {
    sha256: String,
    growth: String,
    rows: Vec<usize>,
}

#[derive(Deserialize)]
pub(super) struct Record {
    pub shape: u32,
    /// Height, crown width and lowest leaf (cm), trunk diameter (mm).
    pub size: [u32; 4],
    pub tree: Growth,
    pub crown: foliage::Crown,
}

impl Record {
    /// The shape with its stem set to the listed diameter.
    fn fitted(self) -> Result<(Growth, foliage::Crown, Base)> {
        let base = Base { row: self.tree.row, size: self.size };
        let mut tree = self.tree;
        let bark = EzData::get()?.bark;
        let near = leaf_shapes::plain(|| tree.mesh(0, bark, bark, Some(&self.crown)))?;
        Reshape::of(&near, base)?.fit_trunk(&mut tree, self.shape);
        Ok((tree, self.crown, base))
    }
}

fn load() -> Result<Vec<Record>> {
    let meta = manifest()?;
    let source: Source = serde_json::from_str(NOTICE)?;
    ensure!(
        digest(DATA) == source.sha256 && source.growth == meta.sha256 && source.rows == meta.rows,
        "tree form data does not match the survey models; run build-survey-forms.py"
    );
    let records: Vec<Record> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA))?;
    let base = meta.rows.len();
    ensure!(
        records.len() >= base
            && records[..base].iter().zip(&meta.rows).all(|(r, &row)| r.shape == 0 && r.tree.row == row)
            && records[base..].windows(2).all(|p| (p[0].tree.row, p[0].shape) < (p[1].tree.row, p[1].shape))
            && records.iter().all(|r| meta.rows.binary_search(&r.tree.row).is_ok()),
        "unordered tree forms"
    );
    Ok(records)
}

/// `--botanical-box` builds the Brisbane box from its own references, and packs
/// each blade's offset in a range a reshaped crown would leave: it keeps its one
/// model.
fn kept_row(botanical: bool) -> Result<Option<usize>> {
    botanical.then(brisbane_box_row).transpose()
}

#[derive(Clone, Copy)]
struct Slot {
    row: usize,
    size: [u32; 4],
}

/// What placement needs of each slot, in slot order.
fn slots(botanical: bool) -> Result<&'static [Slot]> {
    static SLOTS: [OnceLock<Result<Vec<Slot>, String>>; 2] = [const { OnceLock::new() }; 2];
    SLOTS[botanical as usize]
        .get_or_init(|| {
            let read = || -> Result<Vec<Slot>> {
                let kept = kept_row(botanical)?;
                Ok(load()?
                    .iter()
                    .filter(|r| r.shape == 0 || Some(r.tree.row) != kept)
                    .map(|r| Slot { row: r.tree.row, size: r.size })
                    .collect())
            };
            read().map_err(|e| e.to_string())
        })
        .as_deref()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

pub(super) fn count() -> Result<usize> {
    Ok(slots(botanical_box())?.len())
}

pub(super) fn slots_of(row: usize) -> Vec<usize> {
    let slots = slots(botanical_box()).unwrap_or_default();
    slots.iter().enumerate().filter(|(_, s)| s.row == row).map(|(k, _)| k).collect()
}

/// What `Reshape` needs of one shape.
#[derive(Clone, Copy, Debug)]
pub(super) struct Base {
    row: usize,
    /// As `Record::size`.
    size: [u32; 4],
}

fn shapes_with_pack(bytes: Option<&[u8]>) -> Result<Vec<Record>> {
    let mut shapes = load()?;
    if let Some(bytes) = bytes {
        super::collection::replace_primary_shapes(&mut shapes, bytes)?;
    }
    Ok(shapes)
}

/// The records in slot order, and each one's sizes (`None`: the slot keeps the
/// model it has with the switch off). Each stem is set to its listed diameter.
pub(super) fn records(botanical: bool) -> Result<(Vec<Growth>, Vec<foliage::Crown>, Vec<Option<Base>>)> {
    let kept = kept_row(botanical)?;
    let shapes = shapes_with_pack(super::collection::active_bytes())?;
    let mut original = None;
    if let Some(row) = kept {
        let meta = manifest()?;
        let slot = meta.rows.binary_search(&row).map_err(|_| anyhow::anyhow!("no Brisbane box slot"))?;
        let mut trees: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(super::DATA))?;
        let mut crowns = foliage::load(meta)?;
        original = Some((trees.swap_remove(slot), crowns.swap_remove(slot)));
    }
    let (mut trees, mut crowns, mut bases) = (Vec::new(), Vec::new(), Vec::new());
    for r in shapes {
        if Some(r.tree.row) == kept {
            if r.shape == 0 {
                let (tree, crown) = original.take().ok_or_else(|| anyhow::anyhow!("Brisbane box repeated"))?;
                trees.push(tree);
                crowns.push(crown);
                bases.push(None);
            }
            continue;
        }
        let (tree, crown, base) = r.fitted()?;
        bases.push(Some(base));
        trees.push(tree);
        crowns.push(crown);
    }
    Ok((trees, crowns, bases))
}

/// One shape as placement sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Pass to `index` (and the impostors' layer lookup) in place of the row.
    pub row_ref: usize,
    pub height_m: f32,
    pub width_m: f32,
}

/// Shapes this close to the best fit count as equal: the 5 % the walk itself
/// spreads a listed height by (furniture/mod.rs `scales_at`).
const NEAR: f32 = 1.05;

/// Of a species' shapes, the one nearest `own` [height, crown width] (m) by the
/// ratios of both; `place` chooses only among near-equals.
fn pick(slots: &[Slot], row: usize, place: u64, own: [f32; 2]) -> Option<Shape> {
    let off = |s: &Slot| {
        let size = [s.size[0] as f32 * 0.01, s.size[1] as f32 * 0.01];
        (own[0] / size[0]).ln().hypot((own[1] / size[1]).ln())
    };
    let of_row = || slots.iter().enumerate().filter(move |(_, s)| s.row == row);
    let best = of_row().map(|(_, s)| off(s)).min_by(f32::total_cmp)?;
    let near = || of_row().filter(move |(_, s)| off(s) <= best + NEAR.ln());
    let n = near().count();
    let (slot, s) = near().nth((place % n.max(1) as u64) as usize)?;
    Some(Shape {
        row_ref: SHAPE_REF + slot,
        height_m: s.size[0] as f32 * 0.01,
        width_m: s.size[1] as f32 * 0.01,
    })
}

/// The shape a tree `own` [height, crown width] (m) takes at `place` (a hash of
/// where it stands). `None` with the switch off, and for a row that keeps its
/// own model.
pub fn shape(row: usize, place: u64, own: [f32; 2]) -> Option<Shape> {
    if !active() || kept_row(botanical_box()).ok()? == Some(row) {
        return None;
    }
    pick(slots(botanical_box()).ok()?, row, place, own)
}

/// The [height, crown width] (m) of the tree a slot's shape was grown for; every shape is
/// stored in the same 6 x 10 envelope. `None` as for `shape`.
pub fn own_size(slot: usize) -> Option<[f32; 2]> {
    let s = active().then(|| slots(botanical_box()).ok()?.get(slot)).flatten()?;
    (kept_row(botanical_box()).ok()? != Some(s.row)).then(|| [s.size[0] as f32 * 0.01, s.size[1] as f32 * 0.01])
}

impl Shape {
    /// Instance size [width, height, depth] for a tree placed `height` tall with
    /// a crown `width` across, its depth held to `limit` (the facade). The model
    /// is stored in the 6 x 10 envelope; the width is kept unless it would pull
    /// the shape's own proportion further than `STRETCH`.
    pub fn placed(&self, height: f32, width: f32, limit: f32) -> [f32; 3] {
        let aspect = self.width_m / self.height_m;
        let width = width.clamp(height * aspect / STRETCH, height * aspect * STRETCH);
        let depth = width.min(limit);
        // Narrow along the street with the depth, and shorten if need be.
        let across = width.min(depth * STRETCH);
        [across, height.min(across * STRETCH / aspect), depth]
    }
}

/// The map from the foliage cook's frame into the 6 x 10 envelope, taken from
/// the near model so every distance of a shape gets the same one.
#[derive(Clone, Copy)]
pub(super) struct Reshape {
    /// The lowest leaf in the envelope (m).
    base: f32,
    across: f32,
    up: f32,
    size: [u32; 4],
    /// (`--measured-leaves`) Its cards and blades were sized before this map.
    measured: Option<Measured>,
}

/// What keeps a measured blade's length and a crown's leaf area through the map.
#[derive(Clone, Copy)]
struct Measured {
    /// A card's own scale into the envelope, across and up: placed at the
    /// shape's size it is then as large as in the measured model at its
    /// species' scale.
    keep: [f32; 2],
    /// Cards and blades wanted for each one built: the shape's crown circle
    /// over the circle `measured.rs` sized the leaf area for.
    share: f32,
}

/// The foliage cook's lowest leaf height (foliage.rs `fit`).
const COOK_FLOOR: f32 = 4.3;
/// Each level's triangle cap: far, middle, near (survey_models.rs), close.
const CAPS: [usize; 4] = [80, 420, 2500, 38000];
const GOLDEN: f32 = 2.399_963;

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// One card or blade: its vertices, its triangles and where its stem meets the twig.
struct Element {
    vertices: Vec<usize>,
    triangles: Vec<usize>,
    anchor: V,
    /// A single leaf blade (atlas tile 15), not a card with a printed spray.
    blade: bool,
}

/// The square metres `e` covers with leaf, its corners scaled by `by` (across, up).
fn leaf_area(mesh: &EzMesh, e: &Element, group: usize, by: [f32; 2]) -> f32 {
    let at = |t: usize, k: usize| {
        let p = mesh.positions[mesh.indices[t * 3 + k] as usize];
        [p[0] * by[0], p[1] * by[1], p[2] * by[0]]
    };
    let one = |&t: &usize| {
        let n = cross(sub(at(t, 1), at(t, 0)), sub(at(t, 2), at(t, 0)));
        0.5 * dot(n, n).sqrt()
    };
    e.triangles.iter().map(one).sum::<f32>() * cover(group, e.blade)
}

/// The kind of leaf a crown carries, read from its cards' atlas tile (a mesh
/// of single blades alone needs none: every one covers the same share).
fn kind_of(mesh: &EzMesh, elements: &[Element]) -> usize {
    elements.iter().find(|e| !e.blade).map_or(0, |e| {
        let n = e.vertices.len() as f32;
        let [u, v] = e.vertices.iter().fold([0f32; 2], |s, &i| [s[0] + mesh.uvs[i][0] / n, s[1] + mesh.uvs[i][1] / n]);
        (3 - ((v * 4.) as usize).min(3)) * 4 + ((u * 4.) as usize).min(3)
    })
}

/// How many cards and single blades a crown gets for each one built, and how
/// much larger each stands, as [cards, blades], within `room` triangles.
///
/// A blade is as long as its species' whatever happens. A crown that needs more
/// than fits grows its cards, to `longest` at most; then single blades give way
/// to cards of the same leaf area, which take fewer triangles; only then does
/// it hold less leaf. A small shape's cards that pass `longest` are made smaller
/// and more. A mesh of blades alone (the far picture's source) can only grow them.
fn share_out(mesh: &EzMesh, m: Measured, elements: &[Element], room: usize, longest: f32) -> ([f32; 2], [f32; 2]) {
    let group = kind_of(mesh, elements);
    // number, triangles and leaf area of the cards, then of the blades
    let (mut n, mut tris, mut area) = ([0usize; 2], [0usize; 2], [0f32; 2]);
    for e in elements {
        let k = e.blade as usize;
        n[k] += 1;
        tris[k] += e.triangles.len();
        area[k] += leaf_area(mesh, e, group, m.keep);
    }
    let room = room as f32;
    let [cards, blades] = tris.map(|t| t as f32);
    let fewest = |k: usize| if n[k] == 0 { 0. } else { 1. / n[k] as f32 };
    let mut number = [m.share.max(fewest(0)), m.share.max(fewest(1))];
    let mut grown = [1f32; 2];
    if n[0] == 0 {
        number[1] = number[1].min(room / blades).max(fewest(1));
        grown[1] = (m.share / number[1]).sqrt().max(1.);
    } else {
        let side = (area[0] / (n[0] as f32 * cover(group, false))).sqrt();
        let most = longest / side;
        let spare = room - m.share * blades;
        let wanted = if spare > 0. { (m.share * cards / spare).sqrt() } else { f32::MAX };
        grown[0] = wanted.max(1.).min(most);
        let size = grown[0] * grown[0];
        number[0] = m.share / size;
        if number[0] * cards + number[1] * blades > room {
            // triangles for a square metre of leaf, as cards and as blades
            let as_cards = cards / (area[0] * size);
            let total = m.share * (area[0] + area[1]);
            let saved = blades - area[1] * as_cards;
            number[1] = if saved > 0. { ((room - total * as_cards) / saved).clamp(0., m.share) } else { m.share };
            number[0] = ((total - number[1] * area[1]) / (area[0] * size)).min((room - number[1] * blades) / cards).max(0.);
        }
    }
    // the whole numbers each list gives may pass the cap by an element or two
    let drawn = |x: [f32; 2]| (0..2).map(|k| if n[k] == 0 { 0 } else { (n[k] as f32 * x[k]) as usize * tris[k].div_ceil(n[k]) }).sum::<usize>();
    while drawn(number) as f32 > room && number[0].max(number[1]) > 0. {
        let k = if number[0] > 0. { 0 } else { 1 };
        number[k] = (number[k] - 1. / n[k] as f32).max(0.);
    }
    (number, grown)
}

/// The leaf cards and blades of a mesh, in the order they were built.
fn elements(mesh: &EzMesh) -> Vec<Element> {
    fn root(of: &mut [usize], mut i: usize) -> usize {
        while of[i] != i {
            of[i] = of[of[i]];
            i = of[i];
        }
        i
    }
    let mut of: Vec<usize> = (0..mesh.positions.len()).collect();
    let leaf = |t: &[u32]| mesh.part[t[0] as usize] != 0;
    for t in mesh.indices.chunks_exact(3).filter(|t| leaf(t)) {
        for &i in &t[1..] {
            let (a, b) = (root(&mut of, t[0] as usize), root(&mut of, i as usize));
            of[a.max(b)] = a.min(b);
        }
    }
    let mut at = std::collections::BTreeMap::<usize, Element>::new();
    for v in (0..mesh.positions.len()).filter(|&v| mesh.part[v] != 0) {
        let r = root(&mut of, v);
        at.entry(r).or_insert_with(|| Element { vertices: vec![], triangles: vec![], anchor: [0.; 3], blade: false }).vertices.push(v);
    }
    for (k, t) in mesh.indices.chunks_exact(3).enumerate().filter(|(_, t)| leaf(t)) {
        if let Some(e) = at.get_mut(&root(&mut of, t[0] as usize)) {
            e.triangles.push(k);
        }
    }
    at.into_values()
        .map(|mut e| {
            let first = e.vertices[0];
            let uv = mesh.uvs[first];
            // A blade (atlas tile 15) and a folded card start at their own stem;
            // a flat card's stem is the middle of its first row.
            e.blade = uv[0] >= 0.75 && uv[1] <= 0.25;
            let folded = matches!(e.vertices[..], [a, b, c, _, _, _]
                if (2. * mesh.uvs[a][0] - mesh.uvs[b][0] - mesh.uvs[c][0]).abs() < 1e-4);
            e.anchor = if e.blade || folded || e.vertices.len() < 2 {
                mesh.positions[first]
            } else {
                mul(add(mesh.positions[first], mesh.positions[e.vertices[1]]), 0.5)
            };
            e
        })
        .collect()
}

/// The stems a level plane at `y` mm cuts, taken together as one round section, and the thickest
/// of them: radii in mm.
fn stems_at(nodes: &[[i16; 5]], y: f32) -> (f32, f32) {
    let (mut squares, mut most) = (0f32, 0f32);
    for n in nodes.iter().skip(1) {
        let p = &nodes[n[0] as usize];
        let (a, b) = (p[2] as f32, n[2] as f32);
        if (a - y) * (b - y) < 0. {
            let r = p[4] as f32 + (n[4] as f32 - p[4] as f32) * (y - a) / (b - a);
            squares += r * r;
            most = most.max(r);
        }
    }
    (squares.sqrt(), most)
}

/// The share of its height at which a shape was asked to fork
/// (scripts/vegetation/build-survey-forks.py); None for one that keeps a single leader.
fn fork_share(row: usize, shape: u32) -> Option<f32> {
    #[derive(Deserialize)]
    struct Forks {
        forms: String,
        fork: Vec<(usize, u32, u16)>,
    }
    static FORK: OnceLock<std::collections::HashMap<(usize, u32), u16>> = OnceLock::new();
    let all = FORK.get_or_init(|| {
        let read: Forks = serde_json::from_slice(FORKS).expect("survey-forms-v1.forks.json");
        assert_eq!(read.forms, digest(DATA), "the forks belong to other tree forms; run build-survey-forks.py");
        read.fork.into_iter().map(|(row, shape, share)| ((row, shape), share)).collect()
    });
    all.get(&(row, shape)).map(|&share| f32::from(share) * 0.001)
}

/// Where a stem first parts: that joint and those that leave it.
fn first_fork(nodes: &[[i16; 5]]) -> (usize, Vec<usize>) {
    let kids = |k: usize| -> Vec<usize> { (1..nodes.len()).filter(|&i| nodes[i][0] as usize == k).collect() };
    let (mut k, mut next) = (0, kids(0));
    while let [one] = next[..] {
        (k, next) = (one, kids(one));
    }
    (k, next)
}

/// (`--full-crowns`) The first fork at `to` (mm), the height its habit asks for
/// (survey-forms-v1.forks.json). The grower lets the lowest heavy limb leave up to a fifth lower
/// (arbor/shape.rs `drop`): street photographs put a plane's fork at 0.25 of its height, the four
/// planes stood at 0.16 to 0.23, on long bare limbs. Only wood between `breast` (mm) and the
/// lowest leaf moves, and only upward; a stem that parts under breast height stays as it is.
fn lift_fork(tree: &mut Growth, breast: f32, to: f32) {
    let floor = COOK_FLOOR * 1000.;
    let fork = tree.wood[0][first_fork(&tree.wood[0]).0][2] as f32;
    if fork <= breast || to <= fork || to >= floor {
        return;
    }
    for n in tree.wood.iter_mut().flatten() {
        let y = n[2] as f32;
        if y > breast && y < floor {
            let up = if y <= fork { breast + (y - breast) * (to - breast) / (fork - breast) } else { floor - (floor - y) * (floor - to) / (floor - fork) };
            n[2] = up.round() as i16;
        }
    }
}

/// (`--full-crowns`) The wood under the crown as thick as what it carries, by the pipe model that
/// ramify.rs gives the wood above it: a limb with a third of the shoots has a third of the stem's
/// section at `breast` (mm). The generator's taper left the limbs some 10 to 30 % thinner. The
/// stem under the fork keeps its taper, or it would end in a step. Never thinned, never thicker
/// than the bearer; a joint has one radius at every level.
fn carry(tree: &mut Growth, breast: f32) {
    let floor = (COOK_FLOOR * 1000.) as i16;
    let nodes = &tree.wood[0];
    let mm = |v: &[i16]| -> V { [v[0] as f32, v[1] as f32, v[2] as f32] };
    let mut shoots = vec![0u32; nodes.len()];
    for leaf in &tree.leaves {
        let p = mm(leaf);
        let off = |n: &[i16; 5]| {
            let a = mm(&nodes[n[0] as usize][1..4]);
            let ab = sub(mm(&n[1..4]), a);
            let d = sub(p, add(a, mul(ab, (dot(sub(p, a), ab) / dot(ab, ab).max(1e-6)).clamp(0., 1.))));
            dot(d, d)
        };
        let above = nodes.iter().enumerate().skip(1).filter(|(_, n)| n[2] >= floor);
        if let Some((k, _)) = above.map(|(k, n)| (k, off(n))).min_by(|a, b| a.1.total_cmp(&b.1)) {
            shoots[k] += 1;
        }
    }
    for k in (1..nodes.len()).rev() {
        shoots[nodes[k][0] as usize] += shoots[k];
    }
    let (whole, _) = stems_at(nodes, breast);
    let all = shoots[0].max(1) as f32;
    let mut radius: Vec<i16> = nodes.iter().map(|n| n[4]).collect();
    for (k, n) in nodes.iter().enumerate().skip(1).filter(|&(k, n)| n[2] < floor && shoots[k] < shoots[0]) {
        let asked = whole * (shoots[k] as f32 / all).sqrt();
        radius[k] = (asked.round() as i16).min(radius[n[0] as usize]).max(n[4]);
    }
    // two joints may share a place: the thicker counts
    let mut set = std::collections::HashMap::<[i16; 3], i16>::new();
    for (n, &r) in nodes.iter().zip(&radius) {
        let at = set.entry([n[1], n[2], n[3]]).or_insert(r);
        *at = r.max(*at);
    }
    for n in tree.wood.iter_mut().flatten() {
        if let Some(&r) = set.get(&[n[1], n[2], n[3]]) {
            n[4] = r;
        }
    }
}

impl Reshape {
    pub(super) fn of(near: &EzMesh, base: Base) -> Result<Self> {
        let leaves = near.positions.iter().zip(&near.part).filter(|(_, part)| **part != 0);
        let (top, reach) = leaves.fold((COOK_FLOOR, 0f32), |(t, r), (p, _)| (t.max(p[1]), r.max(p[0].hypot(p[2]))));
        let [height, width, lowest, _] = base.size.map(|x| x as f32 * 0.01);
        ensure!(top > COOK_FLOOR + 1. && reach > 0.2 && (0.0..0.9).contains(&(lowest / height)), "degenerate tree form");
        let lift = lowest / height * HEIGHT;
        let mut out = Self { base: lift, across: WIDTH * 0.5 / reach, up: (HEIGHT - lift) / (top - COOK_FLOOR), size: base.size, measured: None };
        if !leaf_shapes::measured() {
            return Ok(out);
        }
        let s = scale(base.row).ok_or_else(|| anyhow::anyhow!("no measured scale for row {}", base.row))?;
        let keep = [s * WIDTH / width, s * HEIGHT / height];
        out.measured = Some(Measured { keep, share: (width / (WIDTH * s)).powi(2) });
        // The cards keep their own size, so the crown's edge is set by where
        // their stems go: the largest map that leaves every corner inside.
        let (mut across, mut up) = (f32::MAX, f32::MAX);
        let limit = WIDTH * 0.5;
        for e in elements(near) {
            let [ax, ay, az] = e.anchor;
            let a2 = ax * ax + az * az;
            for &v in &e.vertices {
                let d = sub(near.positions[v], e.anchor);
                let (x, y, z) = (d[0] * keep[0], d[1] * keep[1], d[2] * keep[0]);
                let inside = limit * limit - x * x - z * z;
                if a2 > 1e-4 && inside > 0. {
                    let along = ax * x + az * z;
                    across = across.min((-along + (along * along + a2 * inside).sqrt()) / a2);
                }
                if ay > COOK_FLOOR + 0.5 {
                    up = up.min(((HEIGHT - lift - y) / (ay - COOK_FLOOR)).max(0.));
                }
            }
        }
        ensure!(across > 0. && across < f32::MAX && up > 0. && up < f32::MAX, "no measured crown");
        (out.across, out.up) = (across, up);
        Ok(out)
    }

    /// The stems at breast height, taken together as one round section, get the
    /// listed diameter: what the city's list and the allometry mean by it (a
    /// many-stemmed tree's diameter is the root of the summed squares).
    fn fit_trunk(&self, tree: &mut Growth, shape: u32) {
        let row = tree.row;
        let [height, width, lowest, dbh] = self.size.map(|x| x as f32);
        let (height, width, lowest, dbh) = (height * 0.01, width * 0.01, lowest * 0.01, dbh * 0.001);
        // breast height in the cook frame, and the radius there of one stem of
        // the listed diameter
        let breast = 1.37 * COOK_FLOOR / lowest.max(0.1 * height) * 1000.;
        let want = dbh * 0.5 / (self.across * width / WIDTH) * 1000.;
        if leaf_shapes::full() {
            if let Some(share) = fork_share(row, shape) {
                lift_fork(tree, breast, share * height / lowest * COOK_FLOOR * 1000.);
            }
            carry(tree, breast);
        }
        let (whole, at) = stems_at(&tree.wood[0], breast);
        if whole <= 0. {
            return;
        }
        let f = want / whole;
        for n in tree.wood.iter_mut().flatten() {
            let r = n[4] as f32;
            // thinning scales every joint; thickening leaves the twigs theirs
            let new = if f < 1. { r * f } else { r * f.powf((r / at).min(1.)) };
            n[4] = new.round().clamp(1., i16::MAX as f32) as i16;
        }
    }

    fn map(&self, p: V) -> V {
        let y = if p[1] >= COOK_FLOOR {
            (self.base + (p[1] - COOK_FLOOR) * self.up).min(HEIGHT)
        } else {
            p[1] * self.base / COOK_FLOOR
        };
        let r = p[0].hypot(p[2]) * self.across;
        let across = self.across * (WIDTH * 0.5 / r.max(WIDTH * 0.5));
        [p[0] * across, y, p[2] * across]
    }

    /// The trunk below the lowest leaf takes its own vertical scale; the crown
    /// takes one, so no leaf is bent.
    pub(super) fn apply(&self, mesh: &mut EzMesh) {
        let stem = self.base / COOK_FLOOR;
        let leaves = self.measured.map(|m| (m, elements(mesh)));
        for (i, (p, n)) in mesh.positions.iter_mut().zip(&mut mesh.normals).enumerate() {
            if leaves.is_some() && mesh.part[i] != 0 {
                continue;
            }
            let up = if p[1] >= COOK_FLOOR { self.up } else { stem };
            *p = self.map(*p);
            *n = unit([n[0] / self.across, n[1] / up, n[2] / self.across]);
        }
        if let Some((m, elements)) = leaves {
            self.place(mesh, m, &elements);
        }
    }

    /// Each measured card or blade keeps its own size about its mapped stem;
    /// their number follows the crown's circle, within the level's cap (`share_out`).
    fn place(&self, mesh: &mut EzMesh, m: Measured, elements: &[Element]) {
        if elements.is_empty() {
            return;
        }
        let leaf_vertices: usize = elements.iter().map(|e| e.vertices.len()).sum();
        let wood = mesh.positions.len() - leaf_vertices;
        let wood_indices = mesh.user.wood_triangles as usize * 3;
        let cap = CAPS.into_iter().find(|&c| c >= mesh.triangles()).unwrap_or(CAPS[3]);
        let room = cap.saturating_sub(mesh.user.wood_triangles as usize);
        let (number, grown) = share_out(mesh, m, elements, room, longest_card(cap));
        let copies = |share: f32, i: usize| ((i + 1) as f32 * share) as usize - (i as f32 * share) as usize;
        let mut built = [0usize; 2];
        let mut out = EzMesh { user: mesh.user, ..EzMesh::default() };
        out.positions = mesh.positions[..wood].to_vec();
        out.normals = mesh.normals[..wood].to_vec();
        out.uvs = mesh.uvs[..wood].to_vec();
        out.colors = mesh.colors[..wood].to_vec();
        out.part = mesh.part[..wood].to_vec();
        out.indices = mesh.indices[..wood_indices].to_vec();
        let limit = WIDTH * 0.5;
        for e in elements {
            let anchor = self.map(e.anchor);
            let kind = e.blade as usize;
            let keep = m.keep.map(|k| k * grown[kind]);
            built[kind] += 1;
            for copy in 0..copies(number[kind], built[kind] - 1) {
                let (sin, cos) = (GOLDEN * copy as f32).sin_cos();
                let turn = |[x, y, z]: V| [x * cos - z * sin, y, x * sin + z * cos];
                let mut at: Vec<V> = e
                    .vertices
                    .iter()
                    .map(|&v| {
                        let d = sub(mesh.positions[v], e.anchor);
                        add(anchor, turn([d[0] * keep[0], d[1] * keep[1], d[2] * keep[0]]))
                    })
                    .collect();
                // slide the whole card back inside the envelope
                let far = at.iter().copied().max_by(|a, b| a[0].hypot(a[2]).total_cmp(&b[0].hypot(b[2]))).unwrap_or(anchor);
                let r = far[0].hypot(far[2]);
                if r > limit {
                    let back = mul([far[0], 0., far[2]], -(r - limit) / r);
                    at.iter_mut().for_each(|p| *p = add(*p, back));
                }
                let (low, high) = at.iter().fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p[1]), h.max(p[1])));
                let lift = (self.base - low).max(0.) - (high - HEIGHT).max(0.);
                let first = out.positions.len() as u32;
                for (&v, mut p) in e.vertices.iter().zip(at) {
                    let r = p[0].hypot(p[2]);
                    if r > limit {
                        (p[0], p[2]) = (p[0] * limit / r, p[2] * limit / r);
                    }
                    p[1] = (p[1] + lift).clamp(self.base, HEIGHT);
                    let n = mesh.normals[v];
                    out.positions.push(p);
                    out.normals.push(unit(turn([n[0] / keep[0], n[1] / keep[1], n[2] / keep[0]])));
                    out.uvs.push(mesh.uvs[v]);
                    out.colors.push(mesh.colors[v]);
                    out.part.push(mesh.part[v]);
                }
                for &t in &e.triangles {
                    let of = |v: u32| first + e.vertices.binary_search(&(v as usize)).unwrap_or(0) as u32;
                    out.indices.extend(mesh.indices[t * 3..t * 3 + 3].iter().map(|&v| of(v)));
                }
            }
        }
        *mesh = out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn the_street_pack_fits_only_two_primary_shapes_and_keeps_all_survey_slots() -> Result<()> {
        let Some(bytes) = super::super::collection::installed_street_data()? else {
            eprintln!("optional street tree pack not installed");
            return Ok(());
        };
        let original = shapes_with_pack(None)?;
        let shapes = shapes_with_pack(Some(&bytes))?;
        assert!(shapes_with_pack(Some(&bytes[..bytes.len()/2])).is_err());
        let ez = EzData::get()?;
        assert_eq!(shapes.len(), original.len());
        let mut changed = Vec::new();
        for (before, after) in original.iter().zip(shapes) {
            assert_eq!((before.shape, before.size, before.tree.row, &before.tree.key),
                (after.shape, after.size, after.tree.row, &after.tree.key));
            if before.tree.wood == after.tree.wood {
                assert_eq!(before.tree.leaves, after.tree.leaves);
                continue;
            }
            assert_eq!(after.shape, 0);
            changed.push(after.tree.key.clone());
            let (tree, crown, base) = after.fitted()?;
            let near = leaf_shapes::plain(|| tree.mesh(0, ez.bark, ez.bark, Some(&crown)))?;
            let fit = Reshape::of(&near, base)?;
            for (level, close, limit) in [(0, true, 60000), (0, false, 2500), (1, false, 420), (2, false, 80)] {
                let mut mesh = tree.mesh_with_detail(level, ez.bark, ez.bark, Some(&crown), close)?;
                fit.apply(&mut mesh);
                assert!(mesh.triangles() <= limit && mesh.user.leaf_triangles > 0 && mesh.user.wood_triangles > 0);
                for (pos, part) in mesh.positions.iter().zip(&mesh.part) {
                    assert!(pos[0].hypot(pos[2]) <= WIDTH * 0.5 + 0.001 && pos[1] <= HEIGHT + 0.001,
                        "{} level {level} close {close} outside envelope at {pos:?}", tree.key);
                    assert!(*part == 0 || pos[1] >= fit.base - 0.001);
                }
                assert!(mesh.normals.iter().all(|n| (n.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 0.01));
            }
        }
        changed.sort();
        assert_eq!(changed, ["Corymbia citriodora", "Cupressus macrocarpa"]);
        Ok(())
    }

    /// The ten species of the contact sheet.
    const WANTED: [&str; 10] = [
        "Platanus x hispanica", "Tristaniopsis laurina", "Metrosideros excelsa", "Ficus microcarpa",
        "Lophostemon confertus", "Magnolia grandiflora", "Pittosporum undulatum", "Prunus cerasifera",
        "Ginkgo biloba", "Cupressus macrocarpa",
    ];

    struct Built {
        row: usize,
        shape: u32,
        size: [u32; 4],
        lods: [EzMesh; 3],
        reshape: Reshape,
        top: f32,
        reach: f32,
    }

    // Cooks straight from the data: no process-wide switch is touched.
    fn build(mut keep: impl FnMut(&Growth) -> bool) -> Vec<Built> {
        let ez = EzData::get().unwrap();
        let (trees, crowns, bases) = records(false).unwrap();
        load()
            .unwrap()
            .into_iter()
            .zip(trees.into_iter().zip(crowns).zip(bases))
            .filter(|(_, ((tree, _), _))| keep(tree))
            .map(|(r, ((tree, crown), base))| {
                let mesh = |level| tree.mesh(level, ez.bark, ez.bark, Some(&crown)).unwrap();
                let mut lods = [mesh(0), mesh(1), mesh(2)];
                let leaves = lods[0].positions.iter().zip(&lods[0].part).filter(|(_, p)| **p != 0);
                let (top, reach) = leaves.fold((0f32, 0f32), |(t, w), (p, _)| (t.max(p[1]), w.max(p[0].hypot(p[2]))));
                let reshape = Reshape::of(&lods[0], base.unwrap()).unwrap();
                lods.iter_mut().for_each(|m| reshape.apply(m));
                Built { row: tree.row, shape: r.shape, size: r.size, lods, reshape, top, reach }
            })
            .collect()
    }

    #[test]
    fn tree_forms_keep_every_species_proportions_and_clearance() {
        let built = build(|_| true);
        let rows = &manifest().unwrap().rows;
        assert!(built.len() > rows.len(), "no species has a second shape");
        let mut shapes = BTreeMap::<usize, u32>::new();
        let (mut stretch, mut trunk, mut aspects) = (Vec::new(), Vec::new(), Vec::new());
        let mut bytes = [0usize; 3];
        for b in &built {
            *shapes.entry(b.row).or_default() += 1;
            let [height, width, base, dbh] = b.size.map(|x| x as f32);
            let (height, width, base, dbh) = (height * 0.01, width * 0.01, base * 0.01, dbh * 0.001);
            aspects.push(width / height);
            // 8 ft over the walk, or half a tree too small for it.
            assert!(base >= (8. * 0.3048f32).min(0.5 * height) - 0.011, "low crown {} {base} {height}", b.row);
            assert!(base <= 14. * 0.3048 + 0.011);
            for (level, mesh) in b.lods.iter().enumerate() {
                assert!(mesh.triangles() <= [2500, 420, 80][level], "{} {level} {}", b.row, mesh.triangles());
                bytes[level] += mesh.positions.len() * 32 + mesh.indices.len() * 4;
                for (p, part) in mesh.positions.iter().zip(&mesh.part) {
                    assert!(p[0].hypot(p[2]) <= WIDTH * 0.5 + 0.001 && p[1] <= HEIGHT + 0.001);
                    if *part != 0 {
                        assert!(p[1] >= b.reshape.base - 0.001, "leaf under the crown of {}", b.row);
                    }
                }
                assert!(mesh.normals.iter().all(|n| (n.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 0.01));
            }
            // World scales of the near crown once placed at its own size.
            let across = width / (2. * b.reach);
            let up = (height - base) / (b.top - COOK_FLOOR);
            stretch.push(up / across);
            // The trunk at breast height against the list's diameter: the
            // wood's cross-section there, about its own middle.
            let near = &b.lods[0];
            let breast = 1.37 * HEIGHT / height;
            let wood = near.user.wood_vertex_count as usize;
            let mut cut = Vec::<[V; 2]>::new();
            for tri in near.indices.chunks_exact(3).filter(|t| (t[0] as usize) < wood) {
                let mut ends = Vec::<V>::new();
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    let (a, c) = (near.positions[tri[i] as usize], near.positions[tri[j] as usize]);
                    if (a[1] - breast) * (c[1] - breast) < 0. {
                        let t = (breast - a[1]) / (c[1] - a[1]);
                        ends.push(std::array::from_fn(|k| a[k] + (c[k] - a[k]) * t));
                    }
                }
                if let [a, c] = ends[..] {
                    cut.push([a, c]);
                }
            }
            if !cut.is_empty() {
                // Placed at its own size the envelope's width is `width`.
                trunk.push((stems(&cut) * width / WIDTH / (dbh * 0.5), b.row, b.shape));
            }
        }
        assert!(shapes.values().any(|&n| n == 4) && shapes.values().all(|&n| (1..=4).contains(&n)));
        let pct = |v: &mut Vec<f32>, q: f32| {
            v.sort_by(f32::total_cmp);
            v[((v.len() - 1) as f32 * q) as usize]
        };
        trunk.sort_by(|a, b| a.0.total_cmp(&b.0));
        let outliers: Vec<_> = trunk.iter().take(6).chain(trunk.iter().rev().take(6)).map(|&(r, row, shape)| (rows_key(row), shape, (r * 100.).round() / 100.)).collect();
        let mut trunk: Vec<f32> = trunk.iter().map(|t| t.0).collect();
        let report = format!(
            "{} forms of {} species; bytes per level {bytes:?}; width/height {:.2}..{:.2}; crown stretch p05 {:.2} p50 {:.2} p95 {:.2}; trunk/DBH p05 {:.2} p50 {:.2} p95 {:.2}; furthest {outliers:?}",
            built.len(), shapes.len(),
            pct(&mut aspects, 0.), pct(&mut aspects, 1.),
            pct(&mut stretch, 0.05), pct(&mut stretch, 0.5), pct(&mut stretch, 0.95),
            pct(&mut trunk, 0.05), pct(&mut trunk, 0.5), pct(&mut trunk, 0.95),
        );
        eprintln!("{report}");
        if let Ok(dir) = std::env::var("EO_FORMS_DUMP") {
            std::fs::write(format!("{dir}/../report.txt"), &report).unwrap();
        }
        // The single old envelope gave every species one proportion.
        assert!(pct(&mut aspects, 0.95) / pct(&mut aspects, 0.05) > 1.5);
        assert!(pct(&mut stretch, 0.05) > 1. / STRETCH && pct(&mut stretch, 0.95) < STRETCH, "{report}");
        // the stem against the listed diameter, no further off than a card may stretch
        assert!(pct(&mut trunk, 0.05) > 1. / STRETCH && pct(&mut trunk, 0.95) < STRETCH, "{report}");
    }

    fn rows_key(row: usize) -> &'static str {
        &SpeciesTable::get().unwrap().rows[row].key
    }

    /// The radius of one round section holding all the stems a cut crosses: the
    /// segments are joined into loops, and each loop's mean radius squared.
    fn stems(cut: &[[V; 2]]) -> f32 {
        fn root(of: &mut [usize], mut i: usize) -> usize {
            while of[i] != i {
                of[i] = of[of[i]];
                i = of[i];
            }
            i
        }
        let mut ids = BTreeMap::<[i32; 2], usize>::new();
        let (mut points, mut of) = (Vec::<V>::new(), Vec::<usize>::new());
        for seg in cut {
            let [a, b] = seg.map(|p| {
                *ids.entry([(p[0] * 2000.).round() as i32, (p[2] * 2000.).round() as i32]).or_insert_with(|| {
                    points.push(p);
                    of.push(of.len());
                    of.len() - 1
                })
            });
            let (a, b) = (root(&mut of, a), root(&mut of, b));
            of[a.max(b)] = a.min(b);
        }
        let mut loops = BTreeMap::<usize, Vec<V>>::new();
        for i in 0..points.len() {
            loops.entry(root(&mut of, i)).or_default().push(points[i]);
        }
        loops
            .values()
            .map(|l| {
                let mid = mul(l.iter().fold([0.; 3], |s, p| add(s, *p)), 1. / l.len() as f32);
                let r = l.iter().map(|p| (p[0] - mid[0]).hypot(p[2] - mid[2])).sum::<f32>() / l.len() as f32;
                r * r
            })
            .sum::<f32>()
            .sqrt()
    }

    #[test]
    fn tree_forms_pick_one_shape_by_place_and_keep_the_facade() {
        let all = slots(false).unwrap();
        let rows = &manifest().unwrap().rows;
        assert_eq!(all[..rows.len()].iter().map(|s| s.row).collect::<Vec<_>>(), *rows);
        let row = all[rows.len()].row; // a species with more than one shape
        // a tree of a shape's own size takes it, wherever it stands
        let size = |s: &Slot| [s.size[0] as f32 * 0.01, s.size[1] as f32 * 0.01];
        for (k, s) in all.iter().enumerate().filter(|(_, s)| s.row == row) {
            for place in 0..16u64 {
                let got = pick(all, row, place, size(s)).unwrap();
                let other = size(&all[got.row_ref - SHAPE_REF]);
                let own = size(s);
                assert!(got.row_ref == SHAPE_REF + k || (other[0] / own[0]).ln().hypot((other[1] / own[1]).ln()) <= NEAR.ln());
            }
        }
        // near-equals alone are shared out by place
        let twin = [Slot { row: 1, size: [800, 400, 250, 100] }, Slot { row: 1, size: [810, 400, 250, 100] }, Slot { row: 1, size: [1600, 900, 250, 300] }];
        let picked = (0..16u64).map(|h| pick(&twin, 1, h, [8., 4.]).unwrap().row_ref - SHAPE_REF).collect::<Vec<_>>();
        assert!(picked.contains(&0) && picked.contains(&1) && !picked.contains(&2));
        assert_eq!(pick(&twin, 1, 3, [15., 8.]).unwrap().row_ref, SHAPE_REF + 2);
        let s = pick(all, row, 3, size(&all[rows.len()])).unwrap();
        let own = 8. * s.width_m / s.height_m;
        // the placed width and height are kept, the depth held to the facade
        assert_eq!(s.placed(8., own * 1.1, own * 2.), [own * 1.1, 8., own * 1.1]);
        let [w, h, d] = s.placed(8., own * 3., own * 9.);
        assert!((w - own * STRETCH).abs() < 1e-4 && h == 8. && d == w, "a shape is not pulled past STRETCH");
        // a wide shape uncapped, then against a wall
        let [w, h, d] = s.placed(8., own, own * 0.5);
        assert!(d == own * 0.5 && w <= d * STRETCH + 1e-5 && h < 8. && w / h <= s.width_m / s.height_m * STRETCH + 1e-4);
    }

    #[test]
    fn tree_forms_off_leaves_slots_and_rows_alone() {
        assert!(!active());
        let rows = &manifest().unwrap().rows;
        assert_eq!(model_count().unwrap(), rows.len());
        assert_eq!(index(rows[0]), Some(0));
        assert_eq!(index(SHAPE_REF), None);
        assert_eq!(shape(rows[0], 1, [8., 4.]), None);
        assert_eq!(crate::survey_models::slots_of(rows[0]), [0]);
    }

    /// Sets the process's switches, so it runs in a private test process.
    #[test]
    fn species_switches_each_have_a_library_of_their_own() {
        const CHILD: &str = "EO_TEST_SPECIES_SWITCHES";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        use crate::survey_models::{configure, leaf_area, leaf_shapes, set_leaf_geometry, set_natural_leaves, slots_of, source_hash, stem};
        configure(true, true);
        set_natural_leaves(true);
        set_leaf_geometry(true);
        leaf_shapes::set(true);
        let apply = |k: usize| {
            set(k & 1 != 0);
            leaf_shapes::set_measured(k & 2 != 0);
            stem::set_species_bark(k & 4 != 0);
            leaf_shapes::set_full(k & 8 != 0);
        };
        // (`--full-crowns` alone, without the measured leaves, changes nothing)
        apply(8);
        let alone = source_hash();
        let kinds = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 14, 15];
        let keys: Vec<_> = kinds.map(|k| { apply(k); source_hash() }).into();
        assert_eq!(alone, keys[0]);
        for a in 0..keys.len() {
            assert!((0..a).all(|b| keys[a] != keys[b]), "a warm library of one setting would be drawn for another");
        }
        // a species' slots: one with its own size, then its further shapes
        let plane = SpeciesTable::get().unwrap().rows.iter().position(|r| r.key == "Platanus x hispanica").unwrap();
        apply(1);
        let slots = slots_of(plane);
        assert_eq!((slots.len(), slots[0]), (4, index(plane).unwrap()));
        assert!(slots[1..].iter().all(|&s| s >= manifest().unwrap().rows.len()));
        // the crown light holds the measured leaf area: the plane's index in measured_table.rs
        // (2.58, 92 measured trees) over the model's 6 m circle
        apply(2);
        let m2 = leaf_area(plane).unwrap();
        assert!((m2 - 2.58 * 9.0 * std::f32::consts::PI).abs() < 1e-3, "{m2}");
        apply(0);
        assert_eq!((leaf_area(plane), slots_of(plane)), (None, vec![index(plane).unwrap()]));
        assert_eq!(source_hash(), keys[0]);
    }

    /// For work on the shapes: `EO_FORMS_TRIAL=<file>`, a json.gz as
    /// build-survey-forms.py writes it (any records of it), and `EO_FORMS_OUT=<dir>`.
    /// Writes each record's close, near and middle mesh as the game builds them with
    /// `--tree-forms` and `--measured-leaves`, `<row>-<shape>.bin`, in
    /// measured_tests.rs's layout, and its sizes beside it. Without the two it does nothing.
    /// `EO_FORMS_FULL=250,300`: with `--full-crowns` too, once for each least leaf area index
    /// (x100; 0: without the switch), into a folder of `EO_FORMS_OUT` named after it. The file
    /// may be several, as a path list; `EO_FORMS_ONLY`: these species alone.
    #[test]
    fn a_trial_file_of_shapes_is_cooked_for_preview() -> Result<()> {
        let (Some(file), Some(out)) = (std::env::var_os("EO_FORMS_TRIAL"), std::env::var_os("EO_FORMS_OUT")) else {
            println!("SKIP: no EO_FORMS_TRIAL and EO_FORMS_OUT");
            return Ok(());
        };
        // it sets the process's switches
        const CHILD: &str = "EO_TEST_FORMS_TRIAL";
        if std::env::var_os(CHILD).is_none() {
            let me = std::thread::current();
            let status = std::process::Command::new(std::env::current_exe()?).env(CHILD, "1").args(["--exact", me.name().unwrap_or_default(), "--nocapture"]).status()?;
            anyhow::ensure!(status.success());
            return Ok(());
        }
        use crate::survey_models::{configure, set_leaf_geometry, set_natural_leaves};
        configure(true, true);
        set_natural_leaves(true);
        set_leaf_geometry(true);
        leaf_shapes::set(true);
        leaf_shapes::set_measured(true);
        set(true);
        let root = std::path::PathBuf::from(out);
        let bark = EzData::get()?.bark;
        let only: Vec<String> = std::env::var("EO_FORMS_ONLY").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default();
        let full = std::env::var("EO_FORMS_FULL").ok();
        for (k, file) in std::env::split_paths(&file).enumerate() {
            for least in full.as_deref().unwrap_or("0").split(',') {
                let index: u32 = least.parse()?;
                leaf_shapes::set_full(index > 0);
                super::foliage::canopy::measured::TRIAL_LAI.store(index, Ordering::Relaxed);
                let out = if full.is_some() { root.join(format!("{k}-{least}")) } else { root.clone() };
                std::fs::create_dir_all(&out)?;
                let started = std::time::Instant::now();
                let records: Vec<Record> = serde_json::from_reader(flate2::read::GzDecoder::new(std::fs::File::open(&file)?))?;
                for r in records {
                    if !only.is_empty() && !only.contains(&r.tree.key) {
                        continue;
                    }
                    let shape = r.shape;
                    let (tree, crown, base) = r.fitted()?;
                    let near = leaf_shapes::plain(|| tree.mesh(0, bark, bark, Some(&crown)))?;
                    let reshape = Reshape::of(&near, base)?;
                    let (mut bytes, mut triangles) = (Vec::new(), Vec::new());
                    for level in [3, 0, 1] {
                        let mut m = tree.mesh_with_detail(level % 3, bark, bark, Some(&crown), level == 3)?;
                        reshape.apply(&mut m);
                        triangles.push(m.triangles());
                        for n in [m.positions.len() as u32, m.indices.len() as u32, m.user.wood_triangles] {
                            bytes.extend(n.to_le_bytes());
                        }
                        for ((p, c), uv) in m.positions.iter().zip(&m.colors).zip(&m.uvs) {
                            bytes.extend(p.iter().chain(c).chain(uv).flat_map(|v| v.to_le_bytes()));
                        }
                        bytes.extend(m.indices.iter().flat_map(|i| i.to_le_bytes()));
                    }
                    let name = format!("{}-{shape}", base.row);
                    std::fs::write(out.join(format!("{name}.bin")), bytes)?;
                    let about = serde_json::json!({"key": tree.key, "size": base.size, "triangles": triangles});
                    std::fs::write(out.join(format!("{name}.json")), about.to_string())?;
                }
                println!("{file:?} at least index {least}: {:?}", started.elapsed());
            }
        }
        leaf_shapes::set_full(false);
        super::foliage::canopy::measured::TRIAL_LAI.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// The measured-leaves checks over the tree-forms shapes: placed at its own
    /// size each keeps its blades' length and its crown circle's leaf area.
    /// Sets the process's switches, so it runs in a private test process.
    #[test]
    fn tree_forms_keep_the_measured_blade_and_area() {
        const CHILD: &str = "EO_TEST_FORMS_MEASURED";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        use crate::survey_models::{configure, set_leaf_geometry, set_natural_leaves};
        configure(true, true);
        set_natural_leaves(true);
        set_leaf_geometry(true);
        leaf_shapes::set(true);
        leaf_shapes::set_measured(true);
        set(true);
        let ez = EzData::get().unwrap();
        // without and with `--full-crowns`
        for full in [false, true] {
            leaf_shapes::set_full(full);
            let started = std::time::Instant::now();
            let mut triangles = [0usize; 4];
            let mut bytes = 0usize;
            let (trees, crowns, bases) = records(false).unwrap();
            assert!(manifest().unwrap().rows.iter().all(|&r| scale(r).is_some()), "rows of the measured table");
            // one-sided leaf area (the polygons' leaf share) and mean blade length, cards and blades apart
            let measure = |m: &EzMesh, sx: f32, sy: f32| {
                let (mut area, mut blade) = ([0f32; 2], (0f32, 0usize));
                let all = elements(m);
                let group = kind_of(m, &all);
                for e in all {
                    let is_blade = e.blade;
                    let at = |v: usize| {
                        let p = m.positions[v];
                        [p[0] * sx, p[1] * sy, p[2] * sx]
                    };
                    area[is_blade as usize] += leaf_area(m, &e, group, [sx, sy]);
                    if is_blade && e.vertices.len() == 7 {
                        let axis = sub(at(e.vertices[3]), at(e.vertices[0]));
                        blade = (blade.0 + dot(axis, axis).sqrt(), blade.1 + 1);
                    }
                }
                (area, blade.0 / blade.1.max(1) as f32)
            };
            let mut wrong = Vec::new();
            let mut held = [(f32::MAX, 0f32); 4];
            let mut long = (f32::MAX, 0f32);
            let mut peak = [0usize; 4];
            let mut dumped = 0;
            for ((tree, crown), base) in trees.iter().zip(&crowns).zip(bases) {
                let base = base.unwrap();
                let [height, width, ..] = base.size.map(|x| x as f32 * 0.01);
                let near = leaf_shapes::plain(|| tree.mesh(0, ez.bark, ez.bark, Some(crown))).unwrap();
                let reshape = Reshape::of(&near, base).unwrap();
                let s = scale(base.row).unwrap();
                let share = reshape.measured.unwrap().share;
                for level in 0..4 {
                    let mut m = tree.mesh_with_detail(level % 3, ez.bark, ez.bark, Some(crown), level == 3).unwrap();
                    let (cooked, cooked_blade) = measure(&m, s, s);
                    reshape.apply(&mut m);
                    peak[level] = peak[level].max(m.triangles());
                    triangles[level] += m.triangles();
                    bytes += m.positions.len() * 32 + m.indices.len() * 4;
                    assert!(m.triangles() <= [2500, 420, 80, 38000][level], "{} level {level}: {}", tree.key, m.triangles());
                    assert!(m.indices.iter().all(|&i| (i as usize) < m.positions.len()));
                    for (p, part) in m.positions.iter().zip(&m.part) {
                        assert!(p[0].hypot(p[2]) <= WIDTH * 0.5 + 0.001 && p[1] <= HEIGHT + 0.001, "{}", tree.key);
                        assert!(*part == 0 || p[1] >= reshape.base - 0.001, "leaf under the crown of {}", tree.key);
                    }
                    let (placed, blade) = measure(&m, width / WIDTH, height / HEIGHT);
                    let got = (placed[0] + placed[1]) / ((cooked[0] + cooked[1]) * share);
                    held[level] = (held[level].0.min(got), held[level].1.max(got));
                    let low = [0.75, 0.6, 0.3, 0.75][level];
                    if !(low..1.3).contains(&got) {
                        wrong.push(format!("{} level {level} holds {got} of its area", tree.key));
                    }
                    if level == 3 && cooked_blade > 0. {
                        let ratio = blade / cooked_blade;
                        long = (long.0.min(ratio), long.1.max(ratio));
                        if !(0.8..1.15).contains(&ratio) {
                            wrong.push(format!("{}: close blade {ratio} of the species'", tree.key));
                        }
                    }
                    if level == 0 && let Ok(dir) = std::env::var("EO_FORMS_DUMP") && WANTED.contains(&tree.key.as_str()) {
                        let meta = serde_json::json!({"key": tree.key, "size": base.size});
                        let json = serde_json::json!({"meta": meta, "p": m.positions, "c": m.colors, "part": m.part, "uv": m.uvs, "i": m.indices});
                        std::fs::write(format!("{dir}/measured-{}-{dumped}.json", base.row), json.to_string()).unwrap();
                        dumped += 1;
                    }
                }
            }
            println!("tree-forms, full crowns {full}: {:?}, triangles near mid far close {triangles:?}, {} MB", started.elapsed(), bytes >> 20);
            println!("tree-forms with measured leaves: area held near mid far close {held:.2?}, close blade {long:.2?}, peak triangles {peak:?}");
            assert!(wrong.is_empty(), "{} wrong: {:#?}", wrong.len(), &wrong[..wrong.len().min(20)]);
        }
    }

    /// GPU bytes (32 a vertex, 4 an index) and triangles of all four levels,
    /// for the switch off and on. A report, when EO_FORMS_DUMP asks for it.
    #[test]
    fn tree_forms_memory_report() {
        let Ok(dir) = std::env::var("EO_FORMS_DUMP") else { return };
        let ez = EzData::get().unwrap();
        let sum = |trees: &[Growth], crowns: &[foliage::Crown]| {
            let (mut bytes, mut triangles) = ([0usize; 4], [0usize; 4]);
            for (tree, crown) in trees.iter().zip(crowns) {
                for level in 0..4 {
                    let mesh = tree.mesh_with_detail(level % 3, ez.bark, ez.bark, Some(crown), level == 3).unwrap();
                    bytes[level] += mesh.positions.len() * 32 + mesh.indices.len() * 4;
                    triangles[level] += mesh.triangles();
                }
            }
            format!("{} models; near/mid/far/close bytes {bytes:?} triangles {triangles:?}", trees.len())
        };
        let trees: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(super::super::DATA)).unwrap();
        let off = sum(&trees, &foliage::load(manifest().unwrap()).unwrap());
        let (trees, crowns, _) = records(false).unwrap();
        std::fs::write(format!("{dir}/../memory.txt"), format!("off: {off}\non: {}\n", sum(&trees, &crowns))).unwrap();
    }

    /// The records as written, for what the meshes do not show.
    #[derive(Deserialize)]
    struct Written {
        shape: u32,
        size: [u32; 4],
        tree: Growth,
        crown: Sprigs,
    }

    #[derive(Deserialize)]
    struct Sprigs {
        sprigs: Vec<[i16; 12]>,
    }

    /// Every shoot of every record starts on its near wood, and no joint of any
    /// level is thicker than the one it grows from, as cooked and as loaded.
    #[test]
    fn tree_forms_leaves_stand_on_wood_that_never_thickens() {
        let written: Vec<Written> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA)).unwrap();
        let (loaded, ..) = records(false).unwrap();
        for tree in written.iter().map(|w| &w.tree).chain(&loaded) {
            for nodes in &tree.wood {
                for (i, n) in nodes.iter().enumerate().skip(1) {
                    let parent = n[0] as usize;
                    assert!(parent < i && n[4] <= nodes[parent][4], "{}: joint {i} thickens outward", tree.key);
                }
            }
        }
        let mm = |v: &[i16]| -> V { std::array::from_fn(|k| f32::from(v[k])) };
        for w in &written {
            let nodes = &w.tree.wood[0];
            assert_eq!(w.crown.sprigs.len(), w.tree.leaves.len());
            for s in &w.crown.sprigs {
                let p = mm(&s[..3]);
                let off = nodes
                    .iter()
                    .skip(1)
                    .map(|n| {
                        let a = mm(&nodes[n[0] as usize][1..4]);
                        let ab = sub(mm(&n[1..4]), a);
                        let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-6)).clamp(0., 1.);
                        let d = sub(p, add(a, mul(ab, t)));
                        dot(d, d).sqrt()
                    })
                    .fold(f32::MAX, f32::min);
                assert!(off <= 3., "{}: a shoot {off} mm off its wood", w.tree.key);
            }
        }
    }

    /// `--full-crowns`: where a stem first parts under the crown, its limbs together hold most of
    /// its section (the pipe model), the stem below keeps the generator's taper, and the wood
    /// has one radius at every level and never thickens outward.
    #[test]
    fn full_crowns_limbs_under_the_crown_carry_their_share() {
        let written: Vec<Written> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA)).unwrap();
        let (mut before, mut after, mut planes) = (Vec::new(), Vec::new(), Vec::new());
        for w in written {
            let mut tree = w.tree;
            let old = tree.wood[0].clone();
            let [height, _, lowest, _] = w.size.map(|x| x as f32);
            let to = fork_share(tree.row, w.shape).map(|share| share * height / lowest * 4300.);
            if let Some(to) = to {
                lift_fork(&mut tree, 1370., to);
            }
            carry(&mut tree, 1370.);
            let (k, limbs) = first_fork(&old);
            for (a, b) in old.iter().zip(&tree.wood[0]) {
                assert!(a[..2] == b[..2] && a[3] == b[3] && b[2] >= a[2] && b[4] >= a[4], "{}: {a:?} became {b:?}", tree.key);
                assert!(a[2] < 4300 || a == b, "{}: wood of the crown changed", tree.key);
                assert!(a[2] > 1370 || old[k][2] < 1370 || a == b, "{}: the foot changed", tree.key);
                let bearer = (old[a[0].max(0) as usize][2], tree.wood[0][a[0].max(0) as usize][2]);
                assert!((a[2] > bearer.0) == (b[2] > bearer.1) || (b[2] - bearer.1).abs() <= 1, "{}: wood turned over", tree.key);
            }
            if tree.key == "Platanus x hispanica" {
                planes.push((old[k][2], tree.wood[0][k][2]));
            }
            if let Some(to) = to.filter(|_| old[k][2] > 1370 && old[k][2] < 4300) {
                let got = f32::from(tree.wood[0][k][2]);
                assert!((got - to).abs() < 1.5 || to < f32::from(old[k][2]) || to >= 4300., "{}: asked to fork at {to} mm, forks at {got}", tree.key);
            }
            for nodes in &tree.wood {
                for n in nodes.iter().skip(1) {
                    assert!(n[4] <= nodes[n[0] as usize][4], "{}: thickens outward", tree.key);
                    let same = tree.wood[0].iter().find(|m| m[1..4] == n[1..4]).unwrap();
                    assert!((same[4] - n[4]).abs() <= 1, "{}: two radii at one joint", tree.key);
                }
            }
            if limbs.iter().all(|&i| old[i][2] < 4300) {
                let held = |nodes: &[[i16; 5]]| limbs.iter().map(|&i| (nodes[i][4] as f32 / nodes[k][4] as f32).powi(2)).sum::<f32>();
                before.push(held(&old));
                after.push(held(&tree.wood[0]));
            }
        }
        for v in [&mut before, &mut after] {
            v.sort_by(f32::total_cmp);
        }
        let at = |v: &[f32], q: f32| v[((v.len() - 1) as f32 * q) as usize];
        println!("planes' first fork, mm in the cook's frame, before and now: {planes:?}");
        assert!(planes.len() == 4 && planes.iter().all(|&(a, b)| b > a && b < 4300));
        println!("section the limbs hold of the stem at its first fork, p05 p50 p95: {:.2?} before, {:.2?} now, {} shapes", [0.05, 0.5, 0.95].map(|q| at(&before, q)), [0.05, 0.5, 0.95].map(|q| at(&after, q)), after.len());
        assert!(after.len() > 250 && at(&after, 0.05) > 0.8, "{}", at(&after, 0.05));
    }

    /// Writes near meshes for a preview when EO_FORMS_DUMP names a folder.
    #[test]
    fn tree_forms_dump_for_preview() {
        let Ok(dir) = std::env::var("EO_FORMS_DUMP") else { return };
        let table = SpeciesTable::get().unwrap();
        let write = |name: String, meta: serde_json::Value, m: &EzMesh| {
            let json = serde_json::json!({"meta": meta, "p": m.positions, "c": m.colors, "part": m.part, "uv": m.uvs, "i": m.indices});
            std::fs::write(format!("{dir}/{name}.json"), json.to_string()).unwrap();
        };
        for b in build(|t| WANTED.contains(&t.key.as_str())) {
            let key = &table.rows[b.row].key;
            write(format!("new-{}-{}", b.row, b.shape), serde_json::json!({"key": key, "size": b.size, "shape": b.shape}), &b.lods[0]);
        }
        let ez = EzData::get().unwrap();
        let trees: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(super::super::DATA)).unwrap();
        let crowns = foliage::load(manifest().unwrap()).unwrap();
        for (tree, crown) in trees.iter().zip(&crowns).filter(|(t, _)| WANTED.contains(&t.key.as_str())) {
            let near = tree.mesh(0, ez.bark, ez.bark, Some(crown)).unwrap();
            write(format!("old-{}", tree.row), serde_json::json!({"key": tree.key}), &near);
        }
    }
}
