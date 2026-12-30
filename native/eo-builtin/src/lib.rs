//! The copies of the crates' data tables built into the binaries (eo-app,
//! eo-server), handed to [`eo_data::tables`] at the start of `main`.
//!
//! The crates that read these tables read them at run time
//! (`eo_data::tables::text`) and no longer compile them in, so an edit to
//! one rebuilds this crate and relinks the binaries instead of every crate
//! between the table and the binary. A binary uses these copies when it runs
//! outside the folder it was built in, or with `--no-live-data`; inside it,
//! it reads the files and says when one differs from its copy here.
//!
//! Every path `eo_data::tables::text` or `parsed` is called with in the workspace is
//! listed here (the test below reads the sources to check it).

/// (path under `native/`, the file as it was when this crate was built).
pub const TABLES: &[(&str, &str)] = &[
    ("eo-agents/data/car-calipers.json", include_str!("../../eo-agents/data/car-calipers.json")),
    ("eo-agents/data/car-finishes.json", include_str!("../../eo-agents/data/car-finishes.json")),
    ("eo-agents/data/vehicle-detect.json", include_str!("../../eo-agents/data/vehicle-detect.json")),
    ("eo-agents/data/car-lamps.json", include_str!("../../eo-agents/data/car-lamps.json")),
    ("eo-agents/data/car-wheels.json", include_str!("../../eo-agents/data/car-wheels.json")),
    ("eo-agents/data/fleet-v5.json", include_str!("../../eo-agents/data/fleet-v5.json")),
    ("eo-assets/data/materials.json", include_str!("../../eo-assets/data/materials.json")),
    ("eo-assets/data/settings.json", include_str!("../../eo-assets/data/settings.json")),
    ("eo-landmarks/data/ferry-building.json", include_str!("../../eo-landmarks/data/ferry-building.json")),
    ("eo-landmarks/data/golden-gate-lamps.json", include_str!("../../eo-landmarks/data/golden-gate-lamps.json")),
    ("eo-landmarks/data/golden-gate-pylons.json", include_str!("../../eo-landmarks/data/golden-gate-pylons.json")),
    ("eo-landmarks/data/landmarks-js.json", include_str!("../../eo-landmarks/data/landmarks-js.json")),
    ("eo-landmarks/data/sf-rail-platforms.json", include_str!("../../eo-landmarks/data/sf-rail-platforms.json")),
    ("eo-landmarks/data/sf-rail-tunnels.json", include_str!("../../eo-landmarks/data/sf-rail-tunnels.json")),
    ("eo-landmarks/data/sf-subway-dimensions.json", include_str!("../../eo-landmarks/data/sf-subway-dimensions.json")),
    ("eo-landmarks/data/sf-trains.json", include_str!("../../eo-landmarks/data/sf-trains.json")),
    ("eo-landmarks/data/sf-terminal.json", include_str!("../../eo-landmarks/data/sf-terminal.json")),
    ("eo-landmarks/data/sf-subway.json", include_str!("../../eo-landmarks/data/sf-subway.json")),
    ("eo-landmarks/data/skyline-buildings.json", include_str!("../../eo-landmarks/data/skyline-buildings.json")),
    ("eo-player/data/breakaway.json", include_str!("../../eo-player/data/breakaway.json")),
    ("eo-player/data/vehicles.json", include_str!("../../eo-player/data/vehicles.json")),
];

/// Hand the copies to `eo_data::tables` (first thing in `main`, before any table is read).
pub fn install() {
    eo_data::tables::install_builtin(TABLES);
}

#[cfg(test)]
mod tests {
    use super::TABLES;
    use std::path::{Path, PathBuf};

    fn native() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
    }

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != "target" && n != "vendor" && n != "cache") {
                    rust_files(&p, out);
                }
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }

    /// Every table read through `eo_data::tables::text("...")` or `parsed("...", ..)` in the workspace's sources
    /// (not this crate's, nor the reader's own tests in eo-data `tables.rs`).
    fn read_paths() -> Vec<(String, PathBuf)> {
        let mut files = vec![];
        rust_files(&native(), &mut files);
        let skip = [native().join("eo-builtin/src/lib.rs"), native().join("eo-data/src/tables.rs")];
        let mut found = vec![];
        for f in files.into_iter().filter(|f| !skip.contains(f)) {
            let Ok(src) = std::fs::read_to_string(&f) else { continue };
            for call in ["tables::text(\"", "tables::parsed(\""] {
                for piece in src.split(call).skip(1) {
                    if let Some(end) = piece.find('"') {
                        found.push((piece[..end].to_string(), f.clone()));
                    }
                }
            }
        }
        found
    }

    #[test]
    fn every_table_read_at_run_time_has_a_built_in_copy() {
        let read = read_paths();
        assert!(read.len() >= TABLES.len(), "the source scan found {} reads", read.len());
        for (path, file) in &read {
            assert!(TABLES.iter().any(|(p, _)| p == path), "{} reads {path} through eo_data::tables but eo-builtin has no copy of it", file.display());
        }
        for (p, _) in TABLES {
            assert!(read.iter().any(|(r, _)| r == p), "eo-builtin carries {p} but nothing reads it through eo_data::tables");
        }
    }

    #[test]
    fn every_built_in_copy_is_the_checkout_file_and_parses() {
        for (p, text) in TABLES {
            let disk = std::fs::read_to_string(native().join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
            assert_eq!(disk.as_str(), *text, "{p}: the built-in copy is not the file (cargo rebuilds this crate when the file changes)");
            serde_json::from_str::<serde_json::Value>(text).unwrap_or_else(|e| panic!("{p} does not parse: {e}"));
        }
    }
}
