//! (`--leaves-for-every-tree`, off by default; `--no-leaves-for-every-tree`; read at launch, the
//! store is filled once) No tree without leaves in the traced scene.
//!
//! The store of leaf cards was filled tree by tree, each with its near, far and close mesh. A
//! surveyed tree's close mesh is about 20 000 triangles, near a hundred times its near one, so some
//! forty trees filled the store and most of the rest had no leaves at all: a window mirrored them as
//! their stand-in, a handful of green balls, and the traced leaf shadow left them to the shadow map.
//! The shadow map itself never casts that mesh (props_cull.wgsl `close_shadow`: it is the camera's).
//!
//! On:
//! - what the traced scene asks for most goes in first ([`order`]): every tree's near mesh, the far
//!   meshes a ray can meet, then the close ones;
//! - in reach of a close mesh that only the camera draws, a tree is traced as the mesh the camera
//!   draws just past that reach ([`close_mesh`]);
//! - a mesh that found no room is answered by the tree's next best one ([`settle`]), never by the
//!   stand-in.
//!
//! Nothing is chosen or uploaded while the game runs, so a frame does no more work than before.
use super::{RtLeafPick, Twin};
use crate::props_lib::{GpuPropModel, NONE};

pub const SWITCHES: [&str; 2] = ["--leaves-for-every-tree", "--no-leaves-for-every-tree"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether a command line asks for it (the last of the pair wins).
pub fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The mesh a model is traced as within its close mesh's reach.
pub(super) fn close_mesh(m: &GpuPropModel, every: bool) -> u32 {
    if m.meshes[3] == NONE || m.lod[2] <= 0.0 {
        NONE
    } else if every && m.cast[3] != 0 {
        super::mesh_at(m, 0)
    } else {
        m.meshes[3]
    }
}

/// The meshes to store, the first first. A far mesh that starts past the traced props' radius
/// comes last: only a tree shadow without its own detail (`--no-tree-shadow-detail`) asks for it.
pub(super) fn order(asked: &[(RtLeafPick, Twin)], every: bool) -> Vec<(u32, Twin)> {
    if !every {
        return asked.iter().flat_map(|(p, k)| [p.near, p.far, p.close].map(|m| (m, *k))).collect();
    }
    let met = |p: &RtLeafPick| p.level1_m <= crate::rt_scene::RT_PROP_RADIUS_M;
    let near = asked.iter().map(|(p, k)| (p.near, *k));
    let far = |seen: bool| asked.iter().filter(move |(p, _)| met(p) == seen).map(|(p, k)| (p.far, *k));
    let close = asked.iter().map(|(p, k)| (p.close, *k));
    near.chain(far(true)).chain(close).chain(far(false)).collect()
}

/// Point a pick only at meshes that are in the store (`has`), while it has one there.
pub(crate) fn settle(p: &mut RtLeafPick, has: impl Fn(u32) -> bool) {
    let Some(best) = [p.near, p.far, p.close].into_iter().find(|&m| has(m)) else { return };
    for m in [&mut p.near, &mut p.far, &mut p.close] {
        if *m != NONE && !has(*m) {
            *m = best;
        }
    }
}

#[cfg(test)]
mod tests;
