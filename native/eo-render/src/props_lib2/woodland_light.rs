//! (`--leaf-light`) The crown's light for the trees grown from the ez-tree tables: the hill,
//! park and woodland trees, the parks' forked ones and the yards' (vegetation_models.rs), and
//! their far pictures (tree_impostors/park_pictures.rs). The survey trees' own rule
//! (eo-props crown_light.rs, leaf_light.rs), from what these trees have: leaf cards cut from
//! the vegetation atlas, so a card's leaf area is its cell's opaque share of it.
//!
//! Their cooked leaf colours hold a painted shade (dark inside, lighter and warmer at the top
//! and the rim). The leaves' place now gives that, by the light really there, so here every leaf
//! takes the build's mean colour: the one the species' leaf tint was measured on
//! (`eo_landmarks::vegetation::TREE_LEAF_TINT`), which makes the drawn leaf its reflectance target.
use crate::props_lib::PropVertex;
use eo_props::crown_light::{self, CrownLight, Table};
use eo_props::eztree::{EzData, EzMesh};

pub(crate) struct WoodlandLight {
    light: CrownLight,
    leaf: [f32; 3],
}

impl WoodlandLight {
    /// Species `id`'s, from its closest level `near`; `stock` the cooked build its tint was
    /// measured on (`near` itself where nothing reshaped it). None without the switch.
    pub(crate) fn of(id: &str, near: &EzMesh, stock: &EzMesh) -> Option<Self> {
        crown_light::enabled().then(|| Self::new(id, near, stock)).flatten()
    }

    fn new(id: &str, near: &EzMesh, stock: &EzMesh) -> Option<Self> {
        let d = EzData::get().ok()?;
        let cover = *d.leaf_opaque_fraction.get(&d.species(id).ok()?.leaf)? as f32;
        Some(Self { light: CrownLight::new(near, cover)?, leaf: leaf_mean(stock)? })
    }

    /// `m` with its leaves in the build's one colour.
    pub(crate) fn even(&self, m: &EzMesh) -> EzMesh {
        let mut m = m.clone();
        for (c, part) in m.colors.iter_mut().zip(&m.part) {
            if *part != 0 {
                *c = self.leaf;
            }
        }
        m
    }

    /// Each vertex's place in the crown (`out` holds `m`'s vertices in its order).
    pub(crate) fn pack(&self, out: &mut [PropVertex], m: &EzMesh) {
        super::leaf_light::pack(out, m, &self.light);
    }

    pub(crate) fn table(&self) -> Table {
        self.light.table()
    }
}

/// The mean of the leaves' vertex colours.
fn leaf_mean(m: &EzMesh) -> Option<[f32; 3]> {
    let (mut s, mut n) = ([0f64; 3], 0f64);
    for (c, _) in m.colors.iter().zip(&m.part).filter(|(_, p)| **p != 0) {
        for k in 0..3 {
            s[k] += f64::from(c[k]);
        }
        n += 1.0;
    }
    (n > 0.0).then(|| s.map(|v| (v / n) as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_props::eztree::{COASTAL_TREES, GARDEN_TREES, build_ez_tree};

    #[test]
    fn a_tree_is_darker_inside_than_at_its_top_and_its_leaves_keep_their_colour() {
        for id in COASTAL_TREES.iter().chain(GARDEN_TREES.iter()) {
            let near = build_ez_tree(id, "near", 0).unwrap();
            let l = WoodlandLight::new(id, &near, &near).unwrap_or_else(|| panic!("{id}: no light"));
            let leaves: Vec<_> = near.positions.iter().zip(&near.part).filter(|(_, p)| **p != 0).map(|(p, _)| *p).collect();
            let top = leaves.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
            let low = leaves.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let sky = |a: f32, b: f32| {
                let v: Vec<f32> = leaves.iter().filter(|p| (a..=b).contains(&((p[1] - low) / (top - low)))).map(|p| l.light.seen(*p)[0]).collect();
                v.iter().sum::<f32>() / v.len().max(1) as f32
            };
            let (under, over) = (sky(0.0, 0.35), sky(0.8, 1.0));
            eprintln!("{id}: {:.0} m2 of leaf, sky seen {under:.2} low, {over:.2} at the top", l.light.leaf_m2);
            assert!(over > 0.45 && under < 0.8 * over, "{id}: low {under}, top {over}");
            let even = l.even(&near);
            let (a, b) = (leaf_mean(&near).unwrap(), leaf_mean(&even).unwrap());
            assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-3), "{id}: {a:?} {b:?}");
            assert!(even.part.iter().zip(even.colors.iter().zip(&near.colors)).all(|(p, (e, n))| *p != 0 || e == n), "{id}: the bark is left alone");
        }
    }

    #[test]
    fn without_the_switch_there_is_none() {
        let near = build_ez_tree(COASTAL_TREES[0], "distant", 0).unwrap();
        assert_eq!(WoodlandLight::of(COASTAL_TREES[0], &near, &near).is_some(), crown_light::enabled());
    }
}
