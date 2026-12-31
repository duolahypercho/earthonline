//! Optional compact growth records. Only two named rows may override the
//! street table. The rest are available exclusively to an inspection scene.
use super::*;
use anyhow::Context;
use serde::de::DeserializeOwned;

const SOURCE: &str = include_str!("../../data/tree-collection.NOTICE.txt");
const SET: eo_data::external::Set = eo_data::external::Set {
    dir: "tree-nursery",
    env: "EO_TREE_NURSERY_ROOT",
};
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STREET: OnceLock<Vec<u8>> = OnceLock::new();

fn read(name: &str) -> Result<Vec<u8>> {
    let source: serde_json::Value = serde_json::from_str(SOURCE)?;
    let path = SET
        .root()
        .context("tree pack directory unavailable")?
        .join(format!("{name}.json.gz"));
    let data = std::fs::read(&path)
        .with_context(|| format!("{} missing, run build-tree-collection.py", path.display()))?;
    ensure!(
        source[name]["bytes"] == data.len() && source[name]["sha256"] == digest(&data),
        "tree pack integrity failure at {}",
        path.display()
    );
    Ok(data)
}

fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<Vec<T>> {
    Ok(serde_json::from_reader(flate2::read::GzDecoder::new(
        bytes,
    ))?)
}

#[derive(Deserialize)]
struct Street {
    tree: Growth,
    sprigs: Vec<[i16; 12]>,
}

fn streets(bytes: &[u8]) -> Result<Vec<Street>> {
    let rows: Vec<Street> = decode(bytes)?;
    let table = SpeciesTable::get()?;
    ensure!(rows.len() == 2, "incomplete street tree pack");
    for (r, key) in rows
        .iter()
        .zip(["Cupressus macrocarpa", "Corymbia citriodora"])
    {
        ensure!(
            r.tree.key == key
                && table.rows.get(r.tree.row).is_some_and(|s| s.key == key)
                && index(r.tree.row).is_some()
                && !r.sprigs.is_empty()
                && r.tree.leaves.len() == r.sprigs.len(),
            "invalid street source for {key}"
        );
    }
    Ok(rows)
}

/// The street pack is separate from the nursery's catalogue and texture files.
pub fn street_pack_installed() -> Result<bool> {
    let Some(root) = SET.root() else { return Ok(false) };
    Ok(root.join("street.json.gz").try_exists()?)
}

/// Configure before the prop library and impostors are requested.
pub fn set_street_pack(on: bool) -> Result<()> {
    if on && STREET.get().is_none() {
        let bytes = read("street")?;
        streets(&bytes)?;
        let _ = STREET.set(bytes);
        eprintln!("street tree pack: verified Monterey cypress and lemon-scented gum");
    }
    ACTIVE.store(on, Ordering::Relaxed);
    Ok(())
}

pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed) && natural_leaves() && enabled()
}

pub(super) fn source_hash(h: &mut Sha256) {
    if active() {
        h.update(include_bytes!("collection.rs"));
        h.update(STREET.get().unwrap());
    }
}

pub(super) fn active_bytes() -> Option<&'static [u8]> {
    active().then(|| STREET.get().unwrap().as_slice())
}

// The primary shape of every surveyed species occupies its original slot.
// Keep the measured size, the extra shapes and all placement IDs.
pub(super) fn replace_primary_shapes(records: &mut [forms::Record], bytes: &[u8]) -> Result<()> {
    for Street { tree, sprigs } in streets(bytes)? {
        let slot = index(tree.row).context("missing tree slot")?;
        let form = records.get_mut(slot).context("missing species shape")?;
        ensure!(form.shape == 0 && form.tree.row == tree.row && form.tree.key == tree.key,
            "tree pack shape mismatch");
        form.crown.replace_sprigs(tree.row, sprigs)?;
        form.tree = tree;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn installed_street_data() -> Result<Option<Vec<u8>>> {
    street_pack_installed()?.then(|| read("street")).transpose()
}

// Substitute the skeleton and shoot frames together at all distances.
// Species colours, blade templates, wind, size limits and slot IDs stay native.
pub(super) fn replace(trees: &mut [Growth], crowns: &mut [foliage::Crown]) -> Result<()> {
    if active() {
        for Street { tree, sprigs } in streets(STREET.get().unwrap())? {
            let i = index(tree.row).context("missing tree slot")?;
            ensure!(trees[i].key == tree.key, "tree pack row mismatch");
            crowns[i].replace_sprigs(tree.row, sprigs)?;
            trees[i] = tree;
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Extra {
    tree: Growth,
    crown: Option<foliage::Crown>,
    fronds: Vec<[i16; 6]>,
}

/// Dense collection indices follow the generator. The survey's empty site
/// stays absent and inspection-only rows can never resolve through index().
pub fn specimens() -> Result<Vec<(usize, String, EzMesh)>> {
    let bytes = read("collection")?;
    let rows: Vec<Extra> = decode(&bytes)?;
    let ez = EzData::get()?;
    let mut seen = std::collections::BTreeSet::new();
    ensure!(rows.len() == 121, "incomplete tree collection");
    rows.into_iter()
        .map(|item| {
            let g = item.tree;
            ensure!(
                index(g.row).is_none() && g.key != "Site record" && seen.insert(g.row),
                "unexpected collection tree {}",
                g.key
            );
            let mut mesh = g.mesh(0, ez.bark, ez.bark, item.crown.as_ref())?;
            if item.crown.is_none() {
                ensure!(!item.fronds.is_empty(), "missing fronds for {}", g.key);
                // Keep the generator's wood. The crown uses its actual frond axes.
                let count = mesh.user.wood_vertex_count as usize;
                mesh.positions.truncate(count);
                mesh.normals.truncate(count);
                mesh.colors.truncate(count);
                mesh.uvs.truncate(count);
                mesh.part.truncate(count);
                mesh.indices.truncate(3 * mesh.user.wood_triangles as usize);
                for axis in &item.fronds {
                    frond(&mut mesh, axis, g.rgb);
                }
                mesh.user.leaf_triangles = mesh.triangles() as u32 - mesh.user.wood_triangles;
            }
            Ok((g.row, g.key, mesh))
        })
        .collect()
}

// A bent, tapered surface follows each exported frond, with separate
// leaflets on the longer rachises. Reuse the native opaque leaf cell.
fn frond(mesh: &mut EzMesh, axis: &[i16; 6], rgb: [u8; 3]) {
    let a = std::array::from_fn(|i| axis[i] as f32 * 0.001);
    let d = std::array::from_fn(|i| axis[i + 3] as f32 * 0.001 - a[i]);
    let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if length < 0.001 {
        return;
    }
    let side = if d[0].hypot(d[2]) > 0.001 {
        unit([d[2], 0., -d[0]])
    } else {
        [1., 0., 0.]
    };
    let n = unit(cross(d, side));
    let tint = rgb.map(|x| ((x as f32 / 255. + 0.055) / 1.055).powf(2.4));
    let cell = foliage::tile(15);
    let centre = |t: f32| add(add(a, mul(d, t)), [0., 0.32 * length * t * (1. - t), 0.]);
    let mut strip = |p: V, q: V, w: V, tip: f32| {
        let k = mesh.positions.len() as u32;
        for (x, b) in [(0., p), (1., q)] {
            for y in [0., 1.] {
                let delta = (2. * y - 1.) * (1. + (tip - 1.) * x);
                vertex(
                    mesh,
                    add(b, mul(w, delta)),
                    n,
                    mul(tint, 0.75 + 0.32 * x),
                    1,
                    cell,
                    y,
                    x,
                );
            }
        }
        mesh.indices.extend([k, k + 2, k + 1, k + 1, k + 2, k + 3]);
    };
    let split = length > 1.2;
    let w = mul(side, length * if split { 0.012 } else { 0.055 });
    for j in 0..4 {
        strip(
            centre(j as f32 / 4.),
            centre((j + 1) as f32 / 4.),
            w,
            if j == 3 { 0.09 } else { 1. },
        );
    }
    if split {
        for j in 1..=14 {
            let t = 0.12 + j as f32 * 0.055;
            let span = length * (0.14 + 0.055 * (t * std::f32::consts::PI).sin()) * (1. - t * t);
            for sign in [-1., 1.] {
                let end = add(
                    add(centre(t + 0.1), mul(side, sign * span)),
                    [0., -0.36 * span, 0.],
                );
                strip(centre(t), end, mul(d, 0.029), 0.08);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collection_excludes_all_street_rows_and_empty_sites() -> Result<()> {
        if !SET
            .root()
            .is_some_and(|p| p.join("collection.json.gz").exists())
        {
            eprintln!("optional tree collection not installed");
            return Ok(());
        }
        let display = specimens()?;
        let table = SpeciesTable::get()?;
        let mut ids = manifest()?
            .rows
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        for (row, key, mesh) in display {
            ensure!(ids.insert(row), "duplicate {key}");
            if let Some(profile) = table.rows.get(row) {
                assert_eq!(profile.key, key);
            }
            assert!(
                mesh.user.wood_triangles > 0 && mesh.user.leaf_triangles > 0,
                "{key}"
            );
            assert!(
                mesh.positions.iter().flatten().all(|x| x.is_finite()),
                "{key}"
            );
            assert!(
                mesh.normals
                    .iter()
                    .all(|n| (n.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 0.002),
                "{key}"
            );
            assert!(
                mesh.indices
                    .iter()
                    .all(|&x| (x as usize) < mesh.positions.len()),
                "{key}"
            );
            assert!(mesh.uvs.iter().flatten().all(|x| x.is_finite()), "{key}");
        }
        assert_eq!(ids.len(), 427);
        assert!(
            table
                .rows
                .iter()
                .enumerate()
                .all(|(i, r)| ids.contains(&i) == (r.key != "Site record"))
        );
        Ok(())
    }

    #[test]
    fn inspection_crowns_keep_their_own_leaves_with_measured_street_trees() -> Result<()> {
        // The engine configures these process-wide switches once, before any trees load.
        const CHILD: &str = "EO_TEST_INSPECTION_CROWNS";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe()?)
                .env(CHILD, "1")
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .status()?;
            ensure!(status.success(), "inspection tree load failed");
            return Ok(());
        }
        configure(true, true);
        forms::set(true);
        set_natural_leaves(true);
        set_leaf_geometry(true);
        leaf_shapes::set(true);
        leaf_shapes::set_measured(true);
        leaf_shapes::set_full(true);
        assert!(leaf_area(manifest()?.rows[0]).is_some());
        collection_excludes_all_street_rows_and_empty_sites()
    }

    #[test]
    fn street_pack_keeps_only_two_verified_species_and_all_distances() -> Result<()> {
        if !SET
            .root()
            .is_some_and(|p| p.join("street.json.gz").exists())
        {
            eprintln!("optional tree pack not installed");
            return Ok(());
        }
        let mut bytes = read("street")?;
        let rows = streets(&bytes)?;
        bytes[0] ^= 1;
        assert!(streets(&bytes).is_err());
        let meta = manifest()?;
        let mut foliage = foliage::load(meta)?;
        let original: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA))?;
        let ez = EzData::get()?;
        for Street { tree, sprigs } in rows {
            let slot = index(tree.row).unwrap();
            let crown = &mut foliage[slot];
            crown.replace_sprigs(tree.row, sprigs)?;
            assert_eq!(tree.key, original[slot].key);
            assert_ne!(tree.wood, original[slot].wood);
            for (level, close, budget) in [
                (0, true, 60000),
                (0, false, 2500),
                (1, false, 420),
                (2, false, 80),
            ] {
                let mesh = tree.mesh_with_detail(level, ez.bark, ez.bark, Some(crown), close)?;
                ensure!(
                    mesh.triangles() <= budget
                        && mesh.user.leaf_triangles > 0
                        && mesh.user.wood_triangles > 0,
                    "{} level {level} has {} triangles",
                    tree.key,
                    mesh.triangles()
                );
                for p in &mesh.positions {
                    ensure!(
                        p[0].hypot(p[2]) <= 3.01 && p[1] <= 10.01 && p[1] >= -0.5,
                        "{} outside placement envelope {p:?}",
                        tree.key
                    );
                }
            }
        }
        Ok(())
    }
}
