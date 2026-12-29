//! (`--walk-in-vehicles`) The door leaves of the vehicles that carry walk shapes
//! (`data/vehicle-walk.json`), cooked to turn: each leaf's vertices are tagged as a moving part
//! (`agents_common.wgsl`, part 32 and up) and owns 46 poses in the bone palette, from shut to
//! open. The first doorway turns with the instance's `clip_phase`, the next three with the
//! bytes of its `clip`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use serde::Deserialize;

/// The record, as the library's cache key reads it.
pub(crate) const RECORD: &str = include_str!("../data/vehicle-walk.json");

/// The poses of a part in the palette (`agents_common.wgsl`).
const FRAMES: usize = 46;

#[derive(Deserialize)]
struct Leaf {
    node: String,
    pivot: [f32; 3],
    hinge_axis: [f32; 3],
    open_sign: f32,
    open_limit_rad: f32,
}

#[derive(Deserialize)]
struct Opening {
    leaves: Vec<Leaf>,
}

#[derive(Deserialize)]
struct Body {
    openings: Vec<Opening>,
}

fn bodies() -> &'static BTreeMap<String, Body> {
    static BODIES: OnceLock<BTreeMap<String, Body>> = OnceLock::new();
    BODIES.get_or_init(|| {
        #[derive(Deserialize)]
        struct File {
            vehicles: BTreeMap<String, Body>,
        }
        serde_json::from_str::<File>(RECORD).expect("vehicle-walk.json").vehicles
    })
}

/// A body's leaves in rig order, each with its doorway's place.
fn leaves(body: &Body) -> impl Iterator<Item = (usize, &Leaf)> {
    body.openings.iter().enumerate().flat_map(|(o, opening)| opening.leaves.iter().map(move |l| (o, l)))
}

/// The part of rig `rig` in doorway `opening`: its low bits name the channel that moves it.
fn part(rig: usize, opening: usize) -> u32 {
    (32 + 4 * rig + [3, 0, 1, 2][opening.min(3)]) as u32
}

/// Each glTF node's part tag, for a file that has every door leaf of a record (empty: none).
pub(crate) fn node_parts(glb: &[u8]) -> Vec<u32> {
    let Ok(doc) = gltf::Gltf::from_slice_without_validation(glb) else { return vec![] };
    for body in bodies().values() {
        let mut tags = vec![0; doc.nodes().len()];
        let all = leaves(body).enumerate().all(|(rig, (o, leaf))| {
            doc.nodes().find(|n| n.name() == Some(leaf.node.as_str())).map(|n| tags[n.index()] = part(rig, o)).is_some()
        });
        if all && leaves(body).next().is_some() {
            return tags;
        }
    }
    vec![]
}

/// The palette rows of body `id`'s leaves (empty: no record), three a pose.
pub(crate) fn rows(id: &str) -> Vec<[f32; 4]> {
    let mut rows = Vec::new();
    let Some(body) = bodies().get(id) else { return rows };
    for (_, leaf) in leaves(body) {
        let pivot = Vec3::from_array(leaf.pivot);
        let axis = Vec3::from_array(leaf.hinge_axis).normalize_or_zero();
        for frame in 0..FRAMES {
            let angle = leaf.open_sign * leaf.open_limit_rad * frame as f32 / (FRAMES - 1) as f32;
            let turn = Mat4::from_translation(pivot) * Mat4::from_axis_angle(axis, angle) * Mat4::from_translation(-pivot);
            rows.extend_from_slice(&turn.transpose().to_cols_array_2d()[..3]);
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn city_bus_leaves_turn_shut_to_open_about_their_pivots() {
        let rows = rows("cityBus");
        assert_eq!(rows.len(), 4 * FRAMES * 3);
        let at = |leaf: usize, frame: usize, p: Vec3| {
            let i = 3 * (leaf * FRAMES + frame);
            Vec3::from_array([0, 1, 2].map(|k| glam::Vec4::from_array(rows[i + k]).dot(p.extend(1.0))))
        };
        // Door_F1 slides and glides (scripts/assets/city-bus/build/doors.py: 85 deg about +y). In the
        // model its two edges are at x -1.25, z 5.73 (jamb) and z 5.30 (free): open, the jamb edge has
        // come inside the bus and the free edge is still in the wall, both at the jamb end.
        let jamb = Vec3::new(-1.25, 1.0, 5.73);
        let free = Vec3::new(-1.25, 1.0, 5.30);
        assert!(at(0, 0, jamb).distance(jamb) < 1e-4);
        let (j, f) = (at(0, FRAMES - 1, jamb), at(0, FRAMES - 1, free));
        assert!(j.distance(Vec3::new(-0.844, 1.0, 5.673)) < 2e-3, "{j}");
        assert!(f.distance(Vec3::new(-1.273, 1.0, 5.635)) < 2e-3, "{f}");
    }
}
