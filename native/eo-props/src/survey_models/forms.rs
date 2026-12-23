//! `--tree-forms` (off by default): each species in its own proportions, and
//! several shapes for the common ones (scripts/vegetation/build-survey-forms.py).
//! A shape's height, crown width, lowest leaf and trunk diameter are its
//! species' in the city's tree list. Every shape is one more survey model:
//! shape 0 stands in its species' slot, the rest follow all the species.

use super::*;

const DATA: &[u8] = include_bytes!("../../data/survey-forms-v1.json.gz");
pub(super) const NOTICE: &str = include_str!("../../data/survey-forms-v1.json.NOTICE.txt");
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

/// The records in slot order, and each one's lowest leaf as a fraction of its
/// height (`None`: the slot keeps the model it has with the switch off).
pub(super) fn records(botanical: bool) -> Result<(Vec<Growth>, Vec<foliage::Crown>, Vec<Option<f32>>)> {
    let kept = kept_row(botanical)?;
    let mut original = None;
    if let Some(row) = kept {
        let meta = manifest()?;
        let slot = meta.rows.binary_search(&row).map_err(|_| anyhow::anyhow!("no Brisbane box slot"))?;
        let mut trees: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(super::DATA))?;
        let mut crowns = foliage::load(meta)?;
        original = Some((trees.swap_remove(slot), crowns.swap_remove(slot)));
    }
    let (mut trees, mut crowns, mut bases) = (Vec::new(), Vec::new(), Vec::new());
    for r in load()? {
        if Some(r.tree.row) == kept {
            if r.shape == 0 {
                let (tree, crown) = original.take().ok_or_else(|| anyhow::anyhow!("Brisbane box repeated"))?;
                trees.push(tree);
                crowns.push(crown);
                bases.push(None);
            }
            continue;
        }
        bases.push(Some(r.size[2] as f32 / r.size[0] as f32));
        trees.push(r.tree);
        crowns.push(r.crown);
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

fn pick(slots: &[Slot], row: usize, place: u64) -> Option<Shape> {
    let of_row = || slots.iter().enumerate().filter(move |(_, s)| s.row == row);
    let n = of_row().count();
    if n == 0 {
        return None;
    }
    let (slot, s) = of_row().nth((place % n as u64) as usize)?;
    Some(Shape {
        row_ref: SHAPE_REF + slot,
        height_m: s.size[0] as f32 * 0.01,
        width_m: s.size[1] as f32 * 0.01,
    })
}

/// The shape the tree at `place` (a hash of where it stands) takes. `None` with
/// the switch off, and for a row that keeps its own model.
pub fn shape(row: usize, place: u64) -> Option<Shape> {
    if !active() || kept_row(botanical_box()).ok()? == Some(row) {
        return None;
    }
    pick(slots(botanical_box()).ok()?, row, place)
}

impl Shape {
    /// Instance size [width, height, depth] for a tree placed `height` tall,
    /// its depth held to `limit` (the facade). The model is stored in the 6 x 10
    /// envelope, so width over height is the shape's own.
    pub fn placed(&self, height: f32, limit: Option<f32>) -> [f32; 3] {
        let aspect = self.width_m / self.height_m;
        let width = height * aspect;
        match limit {
            Some(depth) if depth < width => {
                // Narrow along the street with it, and shorten if need be.
                let across = width.min(depth * STRETCH);
                [across, height.min(depth * STRETCH / aspect), depth]
            }
            _ => [width, height, width],
        }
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
}

/// The foliage cook's lowest leaf height (foliage.rs `fit`).
const COOK_FLOOR: f32 = 4.3;

impl Reshape {
    pub(super) fn of(near: &EzMesh, base: f32) -> Result<Self> {
        let leaves = near.positions.iter().zip(&near.part).filter(|(_, part)| **part != 0);
        let (top, reach) = leaves.fold((COOK_FLOOR, 0f32), |(t, r), (p, _)| (t.max(p[1]), r.max(p[0].hypot(p[2]))));
        ensure!(top > COOK_FLOOR + 1. && reach > 0.2 && (0.0..0.9).contains(&base), "degenerate tree form");
        let base = base * HEIGHT;
        Ok(Self { base, across: WIDTH * 0.5 / reach, up: (HEIGHT - base) / (top - COOK_FLOOR) })
    }

    /// The trunk below the lowest leaf takes its own vertical scale; the crown
    /// takes one, so no leaf is bent.
    pub(super) fn apply(&self, mesh: &mut EzMesh) {
        let stem = self.base / COOK_FLOOR;
        for (p, n) in mesh.positions.iter_mut().zip(&mut mesh.normals) {
            let up = if p[1] >= COOK_FLOOR { self.up } else { stem };
            p[1] = if p[1] >= COOK_FLOOR {
                (self.base + (p[1] - COOK_FLOOR) * self.up).min(HEIGHT)
            } else {
                p[1] * stem
            };
            let r = p[0].hypot(p[2]) * self.across;
            let across = self.across * (WIDTH * 0.5 / r.max(WIDTH * 0.5));
            p[0] *= across;
            p[2] *= across;
            *n = unit([n[0] / self.across, n[1] / up, n[2] / self.across]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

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
    fn build(mut keep: impl FnMut(&Record) -> bool) -> Vec<Built> {
        let ez = EzData::get().unwrap();
        load()
            .unwrap()
            .into_iter()
            .filter(|r| keep(r))
            .map(|r| {
                let mesh = |level| r.tree.mesh(level, ez.bark, ez.bark, Some(&r.crown)).unwrap();
                let mut lods = [mesh(0), mesh(1), mesh(2)];
                let leaves = lods[0].positions.iter().zip(&lods[0].part).filter(|(_, p)| **p != 0);
                let (top, reach) = leaves.fold((0f32, 0f32), |(t, w), (p, _)| (t.max(p[1]), w.max(p[0].hypot(p[2]))));
                let reshape = Reshape::of(&lods[0], r.size[2] as f32 / r.size[0] as f32).unwrap();
                lods.iter_mut().for_each(|m| reshape.apply(m));
                Built { row: r.tree.row, shape: r.shape, size: r.size, lods, reshape, top, reach }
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
            let mut cut = Vec::<V>::new();
            for tri in near.indices.chunks_exact(3).filter(|t| (t[0] as usize) < wood) {
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    let (a, c) = (near.positions[tri[i] as usize], near.positions[tri[j] as usize]);
                    if (a[1] - breast) * (c[1] - breast) < 0. {
                        let t = (breast - a[1]) / (c[1] - a[1]);
                        cut.push(std::array::from_fn(|k| a[k] + (c[k] - a[k]) * t));
                    }
                }
            }
            if !cut.is_empty() {
                let mid = mul(cut.iter().fold([0.; 3], |s, p| add(s, *p)), 1. / cut.len() as f32);
                let mean = cut.iter().map(|p| (p[0] - mid[0]).hypot(p[2] - mid[2])).sum::<f32>() / cut.len() as f32;
                // Placed at its own size the envelope's width is `width`.
                trunk.push(mean * width / WIDTH / (dbh * 0.5));
            }
        }
        assert!(shapes.values().any(|&n| n == 4) && shapes.values().all(|&n| (1..=4).contains(&n)));
        let pct = |v: &mut Vec<f32>, q: f32| {
            v.sort_by(f32::total_cmp);
            v[((v.len() - 1) as f32 * q) as usize]
        };
        let report = format!(
            "{} forms of {} species; bytes per level {bytes:?}; width/height {:.2}..{:.2}; crown stretch p05 {:.2} p50 {:.2} p95 {:.2}; trunk/DBH p05 {:.2} p50 {:.2} p95 {:.2}",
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
    }

    #[test]
    fn tree_forms_pick_one_shape_by_place_and_keep_the_facade() {
        let all = slots(false).unwrap();
        let rows = &manifest().unwrap().rows;
        assert_eq!(all[..rows.len()].iter().map(|s| s.row).collect::<Vec<_>>(), *rows);
        let row = all[rows.len()].row; // a species with more than one shape
        let picked = (0..16u64).map(|h| pick(all, row, h).unwrap()).collect::<Vec<_>>();
        assert!(picked.iter().any(|s| *s != picked[0]));
        assert_eq!(pick(all, row, 3), pick(all, row, 3));
        assert!(picked.iter().all(|s| all[s.row_ref - SHAPE_REF].row == row));
        let s = picked[0];
        let [w, h, d] = s.placed(8., None);
        assert!((w / h - s.width_m / s.height_m).abs() < 1e-5 && w == d && h == 8.);
        let [w2, h2, d2] = s.placed(8., Some(w * 0.5));
        assert!(d2 == w * 0.5 && w2 <= d2 * STRETCH + 1e-5 && h2 < h);
    }

    #[test]
    fn tree_forms_off_leaves_slots_and_rows_alone() {
        assert!(!active());
        let rows = &manifest().unwrap().rows;
        assert_eq!(model_count().unwrap(), rows.len());
        assert_eq!(index(rows[0]), Some(0));
        assert_eq!(index(SHAPE_REF), None);
        assert_eq!(shape(rows[0], 1), None);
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
        };
        let keys: Vec<_> = (0..8).map(|k| { apply(k); source_hash() }).collect();
        for a in 0..8 {
            assert!((0..a).all(|b| keys[a] != keys[b]), "a warm library of one setting would be drawn for another");
        }
        // a species' slots: one with its own size, then its further shapes
        let plane = SpeciesTable::get().unwrap().rows.iter().position(|r| r.key == "Platanus x hispanica").unwrap();
        apply(1);
        let slots = slots_of(plane);
        assert_eq!((slots.len(), slots[0]), (4, index(plane).unwrap()));
        assert!(slots[1..].iter().all(|&s| s >= manifest().unwrap().rows.len()));
        // the crown light holds the measured leaf area: index 2.62 over the model's 6 m circle
        apply(2);
        let m2 = leaf_area(plane).unwrap();
        assert!((m2 - 2.62 * 9.0 * std::f32::consts::PI).abs() < 1e-3, "{m2}");
        apply(0);
        assert_eq!((leaf_area(plane), slots_of(plane)), (None, vec![index(plane).unwrap()]));
        assert_eq!(source_hash(), keys[0]);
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

    /// Writes near meshes for a preview when EO_FORMS_DUMP names a folder.
    #[test]
    fn tree_forms_dump_for_preview() {
        let Ok(dir) = std::env::var("EO_FORMS_DUMP") else { return };
        let table = SpeciesTable::get().unwrap();
        let wanted = [
            "Platanus x hispanica", "Tristaniopsis laurina", "Metrosideros excelsa", "Ficus microcarpa",
            "Lophostemon confertus", "Magnolia grandiflora", "Pittosporum undulatum", "Prunus cerasifera",
            "Ginkgo biloba", "Cupressus macrocarpa",
        ];
        let write = |name: String, meta: serde_json::Value, m: &EzMesh| {
            let json = serde_json::json!({"meta": meta, "p": m.positions, "c": m.colors, "part": m.part, "uv": m.uvs, "i": m.indices});
            std::fs::write(format!("{dir}/{name}.json"), json.to_string()).unwrap();
        };
        for b in build(|r| wanted.contains(&r.tree.key.as_str())) {
            let key = &table.rows[b.row].key;
            write(format!("new-{}-{}", b.row, b.shape), serde_json::json!({"key": key, "size": b.size, "shape": b.shape}), &b.lods[0]);
        }
        let ez = EzData::get().unwrap();
        let trees: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(super::super::DATA)).unwrap();
        let crowns = foliage::load(manifest().unwrap()).unwrap();
        for (tree, crown) in trees.iter().zip(&crowns).filter(|(t, _)| wanted.contains(&t.key.as_str())) {
            let near = tree.mesh(0, ez.bark, ez.bark, Some(crown)).unwrap();
            write(format!("old-{}", tree.row), serde_json::json!({"key": tree.key}), &near);
        }
    }
}
