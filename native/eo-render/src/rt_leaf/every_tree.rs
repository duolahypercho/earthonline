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
//! A leaf the camera draws from its close mesh lies among the leaves of the mesh past it, not on
//! its own traced copy. The shadow ray counts no traced leaf nearer to its start than
//! `RT_LEAF_SELF_M` (rt_scene.wgsl, 0.15 m, there for the breeze), which keeps them apart; the
//! tests measure what is left beyond it on the game's own trees.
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

/// What the store had no room for: each tree whose pick asks for a mesh that is not in it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LeftOut {
    /// Trees whose near, far and close mesh is missing.
    pub trees: [usize; 3],
    /// Trees with none of the three: rays meet their green stand-in.
    pub bare: Vec<u32>,
}

/// Before [`settle`].
pub(crate) fn left_out<'a>(picks: impl Iterator<Item = &'a RtLeafPick>, has: impl Fn(u32) -> bool) -> LeftOut {
    let mut out = LeftOut::default();
    for p in picks {
        let asked = [p.near, p.far, p.close];
        for (n, m) in out.trees.iter_mut().zip(asked) {
            *n += usize::from(m != NONE && !has(m));
        }
        if !asked.into_iter().any(&has) {
            out.bare.push(p.model_id);
        }
    }
    out.bare.sort_unstable();
    out
}

impl std::fmt::Display for LeftOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [near, far, close] = self.trees;
        write!(f, "leaves for every tree: no room for the near mesh of {near} trees, the far mesh of {far}, the close mesh of {close}; each is traced as its next best mesh (near, then far, then close)")?;
        match self.bare.len() {
            0 => write!(f, "; no tree is left with its stand-in"),
            n => write!(f, "; WARNING: {n} TREES HAVE NO LEAVES AND ARE MIRRORED AS GREEN BALLS, models {:?}", &self.bare[..n.min(12)]),
        }
    }
}

#[cfg(test)]
mod tests;
