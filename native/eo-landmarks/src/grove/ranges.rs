//! Resolve original planting ordinals to exact near draw ranges. Only a
//! verified split can transfer ownership. Floor and far stay in the group.
use super::{Site, TEA_TREE, Tree, UNDERSTORY, coastal_model, crown4, icosphere, trunk4};
use crate::{Frozen, Landmark, MeshArrays, Role};
use std::ops::Range;

#[derive(Clone, Debug)]
pub struct LowSource {
    pub site: &'static str,
    pub ordinal: usize,
    pub tree: Tree,
    /// Index spans relative to the original named draws, before scene batching.
    pub crowns: Range<usize>,
    pub trunks: Range<usize>,
}

struct Cursor<'a> {
    draw: &'a Frozen,
    vertex: usize,
    index: usize,
}

impl Cursor<'_> {
    fn take(&mut self, m: MeshArrays) -> Option<Range<usize>> {
        let source = m.freeze();
        let v = 3 * self.vertex;
        let end = v + source.positions.len();
        let span = self.index..self.index + source.indices.len();
        if self.draw.positions.get(v..end)? != source.positions
            || self.draw.normals.get(v..end)? != source.normals
            || self.draw.colors.get(v..end)? != source.colors
            || !self
                .draw
                .indices
                .get(span.clone())?
                .iter()
                .copied()
                .eq(source.indices.iter().map(|i| i + self.vertex as u32))
        {
            return None;
        }
        self.vertex = end / 3;
        self.index = span.end;
        Some(span)
    }

    fn done(&self) -> bool {
        self.index == self.draw.indices.len() && self.vertex * 3 == self.draw.positions.len()
    }
}

/// Pass the complete original plant4 vector, including the coastal models.
/// A mismatched batch keeps all original owners and is never partly claimed.
pub fn low_sources(site: &Site, trees: &[Tree], landmark: &Landmark) -> Option<Vec<LowSource>> {
    if landmark.id != site.id || landmark.version != "grove-v2" {
        return None;
    }
    let near = |name: &str| {
        let mut matches = landmark.draws.iter().filter(|d| d.key == name);
        let d = matches.next()?;
        (matches.next().is_none() && d.role == Role::Near).then_some(Cursor {
            draw: &d.mesh,
            vertex: 0,
            index: 0,
        })
    };
    let mut crowns = near("crowns")?;
    let mut trunks = near("trunks")?;
    let sphere = icosphere(1);
    let mut sources = vec![];
    for (ordinal, tree) in trees.iter().enumerate() {
        if coastal_model(tree).is_some() {
            continue;
        }
        if (tree.species.name != TEA_TREE.name && tree.species.name != UNDERSTORY.name)
            || tree.species.lumps != 3
        {
            return None;
        }
        let mut leaves = MeshArrays::new("crowns");
        let mut wood = MeshArrays::new("trunks");
        crown4(&mut leaves, tree, &sphere, tree.species.lumps);
        trunk4(&mut wood, tree);
        sources.push(LowSource {
            site: site.id,
            ordinal,
            tree: *tree,
            crowns: crowns.take(leaves)?,
            trunks: trunks.take(wood)?,
        });
    }
    (crowns.done() && trunks.done()).then_some(sources)
}
