// SPDX-License-Identifier: Apache-2.0
//! Resolve edits through the two registered point sets in the same solve.
//! The numbered labels include both "1" and "01". They are strings. The
//! export order, a vertex index and a label are three different things.
use crate::pack::{read, sha};
use anyhow::{Context, Result, ensure};
use eo_agents::dna::identity::FaceSpace;
use glam::Vec3;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub const SHA256: &str = "2198ef185d36fdfa73d5ee86f4479703a8be4bbd22a39200327ba4f3f79e3fd1";

#[derive(Deserialize)]
struct Point {
    mesh: String,
    #[serde(rename = "vID")]
    vertex: usize,
    #[serde(rename = "type")]
    kind: String,
}

fn controls(bytes: &[u8]) -> Result<BTreeMap<String, Point>> {
    ensure!(sha(bytes) == SHA256, "unregistered sculpt landmarks");
    let table: BTreeMap<String, Point> = serde_json::from_slice(bytes)?;
    ensure!(
        table.len() == 100
            && table.values().all(|p| {
                p.vertex < 24049 && p.mesh == "head_lod0_mesh" && p.kind == "landmark"
            }),
        "invalid head point catalog"
    );
    Ok(table)
}

fn resolve(
    requests: &BTreeMap<String, [f32; 3]>,
    surface: impl Fn(&str) -> Option<usize>,
    table: &BTreeMap<String, Point>,
) -> Result<Vec<(usize, Vec3)>> {
    let mut targets = Vec::new();
    let mut seen = BTreeSet::new();
    for (name, offset) in requests {
        let index = surface(name)
            .or_else(|| table.get(name).map(|p| p.vertex))
            .with_context(|| format!("unknown head point {name}"))?;
        ensure!(seen.insert(index), "duplicate landmark at {name}");
        targets.push((index, Vec3::from_array(*offset)));
    }
    Ok(targets)
}

pub fn edits(
    space: &FaceSpace<'_>,
    root: &Path,
    requests: &BTreeMap<String, [f32; 3]>,
) -> Result<(Vec<(usize, Vec3)>, Option<&'static str>)> {
    let extended = requests
        .keys()
        .any(|k| k.starts_with("landmark_") || k.starts_with("gizmo_"));
    let table = if extended {
        controls(&read(&root.join("landmarks_config.json"), 1 << 20)?)?
    } else {
        BTreeMap::new()
    };
    let targets = resolve(requests, |name| space.landmark(name), &table)?;
    Ok((targets, extended.then_some(SHA256)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(vertex: usize) -> Point {
        Point {
            mesh: "head_lod0_mesh".into(),
            vertex,
            kind: "landmark".into(),
        }
    }

    #[test]
    fn labels_preserve_leading_zeroes_and_forbid_shared_vertices() {
        let catalog = BTreeMap::from([
            ("landmark_01".into(), point(20)),
            ("landmark_1".into(), point(5)),
        ]);
        let mut edits = BTreeMap::from([
            ("landmark_01".into(), [1., 0., 0.]),
            ("landmark_1".into(), [0., 0., 1.]),
        ]);
        let surface = |k: &str| (k == "pt_alias").then_some(20);
        assert_eq!(
            resolve(&edits, surface, &catalog).unwrap(),
            [(20, Vec3::X), (5, Vec3::Z)]
        );
        edits.insert("pt_alias".into(), [0.; 3]);
        assert!(resolve(&edits, surface, &catalog).is_err());
        assert!(resolve(&edits, surface, &BTreeMap::new()).is_err());
    }

    #[test]
    fn sculpt_controls_are_source_bound() {
        assert!(controls(b"{}").is_err());
        let Some(root) = std::env::var_os("EO_METAHUMAN_FACE_TEMPLATE") else {
            return;
        };
        let path = Path::new(&root).join("landmarks_config.json");
        let data = read(&path, 1 << 20).unwrap();
        let catalog = controls(&data).unwrap();
        assert_eq!(
            catalog.keys().filter(|k| k.starts_with("gizmo_")).count(),
            21
        );
        assert_eq!(
            catalog
                .keys()
                .filter(|k| k.starts_with("landmark_"))
                .count(),
            79
        );
        for key in ["gizmo_chin", "gizmo_jaw_L", "gizmo_jaw_R", "gizmo_nose"] {
            assert!(catalog.contains_key(key));
        }
    }
}
