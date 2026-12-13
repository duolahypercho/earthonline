//! `cells`: (vegetation plan V0, structural tools) the lidar's canopy per 100 m cell into
//! `<cache>/hills/veg-cells-lidar-v1.json` (`eo_data::veg_cells`, the `lidar` layer; read by
//! `eo_data::veg_cells::lidar`).
//!
//! Inputs and method are the trees cook's (`cook/trees.rs`): each area's point cloud in
//! `EO_LIDAR_DIR`, else `<repo>/external/lidar` (every file checked against PROVENANCE.json),
//! read onto its 1 m grid over the area's rings grown by `BOX_MARGIN_M`; vegetation, the 3 x 3
//! smoothed canopy height and the crowns found by its rule (`find_trees`). Per 100 m cell:
//!
//! * observed: the 1 m cells with a return (noise left out); the cell's share of them;
//! * cover: the vegetation cells among the observed;
//! * heights: the canopy height (m over the filled lidar ground) over the vegetation cells,
//!   p50, p95 and the largest;
//! * stems: the crowns whose centroid is in the cell (segmented crowns merge neighbours: a
//!   lower bound, VEGETATION-PLAN.md section 8.3, V5);
//! * inside: the share of the observed cells inside the area's rings (its mapped greens).
//!
//! Where two areas' boxes overlap, a 1 m cell counts once (the first area, by name, that read it).
//!
//! `--area name` (repeatable) cooks only those folders; `--out <file>` writes there instead.

use super::trees::{self as tc, CELL};
use anyhow::{Context, Result, bail};
use eo_data::roof_colours::PlanFrame;
use eo_data::veg_cells::{self, AreaMerge, Layer};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

pub fn run(args: &[String]) -> Result<()> {
    let t0 = Instant::now();
    let mut only: Vec<String> = vec![];
    let mut out = eo_hills::cache_dir().join("hills").join(veg_cells::LIDAR_FILE);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--area" => only.push(it.next().context("--area needs a name")?.clone()),
            "--out" => out = PathBuf::from(it.next().context("--out needs a file")?),
            _ => bail!("usage: cook cells [--area name ...] [--out <file>]   (EO_LIDAR_DIR: the lidar folders, default <repo>/external/lidar; EO_NATIVE_CACHE: where the cells go)"),
        }
    }
    let root = tc::lidar_root()?;
    let mut names: Vec<String> = std::fs::read_dir(&root)
        .with_context(|| format!("reading {} (fetch the areas with native/tools/fetch-lidar.py)", root.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("PROVENANCE.json").is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    if !only.is_empty() {
        if let Some(m) = only.iter().find(|a| !names.contains(a)) {
            bail!("no area {m} in {} (has {names:?})", root.display());
        }
        names.retain(|n| only.contains(n));
    }
    if names.is_empty() {
        bail!("no lidar areas in {}", root.display());
    }
    let paths = eo_data::DataPaths::discover()?;
    let city = eo_data::City::load_at(&paths, 1.0).context("the city at 1:1")?;
    let frame = PlanFrame::from_meta(&city.meta);
    // each 1 m cell counted once, by the first area (by name) that read it
    let mut acc = AreaMerge::new(CELL);
    let mut inputs = BTreeMap::new();
    for (ai, name) in names.iter().enumerate() {
        let ta = Instant::now();
        let dir = root.join(name);
        let (prov, files, bytes, prov_sha, files_sha) = tc::verified_files(&dir)?;
        let rings = tc::area_rings(&prov, &frame, name)?;
        let grid = tc::area_grid(&rings);
        let mut classes = BTreeMap::new();
        let (mut cells, points) = tc::read_points(&files, &grid, &frame, &mut classes)?;
        tc::fill_ground(&grid, &mut cells.ground);
        let near_fp = tc::near_footprints(&grid, &city);
        let found = tc::find_trees(&grid, &cells, &near_fp);
        let inside = tc::inside_rings(&grid, &rings);
        let (mut observed, mut veg) = (0u64, 0u64);
        for k in 0..grid.w * grid.h {
            if cells.hits[k] == 0 {
                continue;
            }
            let (x, z) = grid.centre(k);
            if acc.sample_in(ai as u16, x, z, found.veg[k].then_some(found.chm[k]), inside[k]) {
                observed += 1;
                veg += found.veg[k] as u64;
            }
        }
        let mut stems = 0u32;
        for &(x, z, _, _) in &found.trees {
            stems += acc.stem(ai as u16, x, z, None) as u32;
        }
        inputs.insert(format!("external/lidar/{name}/PROVENANCE.json"), prov_sha);
        inputs.insert(format!("external/lidar/{name}/ept-data (SHA-256 of the files' digests in path order)"), files_sha);
        eprintln!(
            "{name}: {} files, {:.1} MB, {points} points; {observed} observed 1 m cells, {:.1} % vegetation; {stems} crowns ({:.1} s)",
            files.len(),
            bytes as f64 / 1e6,
            100.0 * veg as f64 / observed.max(1) as f64,
            ta.elapsed().as_secs_f64()
        );
    }
    for name in ["sf-city.json.gz", "sf-footprints.json.gz"] {
        if let Ok(b) = std::fs::read(paths.sf(name)) {
            inputs.insert(format!("public/data/sf/{name}"), super::sha256_hex(&b));
        }
    }
    let mut layer = Layer::pending("lidar", "", "", "");
    layer.status = veg_cells::Status::Ready;
    layer.source = "USGS 3D Elevation Program, CA_SanFrancisco_B23 (work unit CA_SanFrancisco_1_B23), Entwine Point Tiles on the AWS Open Data bucket usgs-lidar-public, as fetched by native/tools/fetch-lidar.py into external/lidar".into();
    layer.licence = "Public domain (U.S. Government work); attribution: U.S. Geological Survey, 3D Elevation Program".into();
    // the vegetation rule's values read from the trees cook, so the text says what the cook did
    layer.method = format!(
        "eo-hills cook cells (the trees cook's {CELL} m grid and vegetation rule: a cell at least {} m up, not on or within {} m of a footprint, at least {} % of its returns not the last of their pulse, {} such cells in its 3 x 3, itself included); areas: {}; observed: {CELL} m cells with a return, each counted once (the first area by name); cover: vegetation cells over observed; heights: the 3 x 3 smoothed canopy height over the vegetation cells; stems: segmented crowns by centroid, in the area that owns their cell (a lower bound); inside: observed cells inside the area's mapped greens",
        tc::MIN_RAISED_M,
        tc::FOOTPRINT_CLEAR_M,
        tc::VEG_SHARE * 100.0,
        tc::VEG_COMPANY,
        names.join(", ")
    );
    layer.height_basis = "area".into();
    layer.inputs = inputs;
    layer.cells = acc.finish("area", true).into_iter().map(|(k, stats)| veg_cells::CellRow { i: k.i, j: k.j, stats }).collect();
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, layer.to_json()?).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &out).with_context(|| format!("renaming to {}", out.display()))?;
    eprintln!("wrote {} ({} cells; {:.1} s)", out.display(), layer.cells.len(), t0.elapsed().as_secs_f64());
    Ok(())
}
