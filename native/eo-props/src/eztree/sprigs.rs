//! Shape the existing leaf quads after sizing and clearance have selected the
//! triangles to keep. A double sprig forks at its petiole instead of crossing
//! through the middle. Single cards keep a slight twist towards the tip.

use super::generator::{Rng, V3};
use super::geometry::Box3;

pub(super) struct Sprigs {
    pub seed: u32,
    pub stride: u32,
    pub double: bool,
    pub stem: f64,
}

/// Horizontal centre of the stalk at the bottom of each leaf cell in the
/// shipped ez-vegetation atlas, measured in the cell's local UV coordinates.
pub(super) fn stem_u(cell: &str) -> f64 {
    match cell {
        "oak" | "aspen" => 0.48,
        "ash" => 0.465,
        "pine" => 0.45,
        _ => 0.5,
    }
}

fn point(p: &[f32], i: usize) -> V3 {
    V3::new(p[3 * i] as f64, p[3 * i + 1] as f64, p[3 * i + 2] as f64)
}

impl Sprigs {
    pub fn fold(&self, pos: &mut [f32], normals: &mut [f32], visible: &[u32]) {
        if visible.is_empty() {
            return;
        }
        let mut bounds = Box3::empty();
        for &i in visible {
            for k in 0..3 {
                let q = pos[3 * i as usize + k] as f64;
                bounds.min[k] = bounds.min[k].min(q);
                bounds.max[k] = bounds.max[k].max(q);
            }
        }
        let group = if self.double { 24 } else { 12 };
        for (j, (p, n)) in pos.chunks_exact_mut(group).zip(normals.chunks_exact_mut(group)).enumerate() {
            // The ordinal refers to the original skeleton, even when a tier
            // skips shoots. Leave the tree generator's random stream alone.
            let ordinal = (j as u32).wrapping_mul(self.stride);
            let mut rng = Rng::new((self.seed ^ ordinal.wrapping_mul(0x9e3779b9)) as f64);
            let root = point(p, 1).add(point(p, 2)).mul(0.5);
            let axis = point(p, 0).add(point(p, 3)).mul(0.5).sub(root);
            let x = point(p, 2).sub(point(p, 1));
            let z = if self.double { point(p, 6).sub(point(p, 5)) } else { V3::cross(axis, x).normalize().mul(x.length()) };
            // The branch supplies the frame. Roll within it, then open two
            // different tips about one basal edge, with a little gravity sag.
            let (s, c) = rng.random(0.65, -0.65).sin_cos();
            let side = x.mul(c).add(z.mul(s));
            let bend = z.mul(c).sub(x.mul(s));
            let sag = V3::new(0.0, -axis.length() * rng.random(0.085, 0.015), 0.0);
            let base = side.mul(rng.random(0.94, 0.84));
            for (face, (v, normal)) in p.chunks_exact_mut(12).zip(n.chunks_exact_mut(12)).enumerate() {
                let angle = if self.double { rng.random(0.56, 0.30) * if face == 0 { 1.0 } else { -1.0 } } else { rng.random(0.16, -0.16) };
                let (sin, cos) = angle.sin_cos();
                let reach = axis.mul(cos).add(bend.mul(sin)).mul(rng.random(1.11, 0.99));
                let tip = root.add(reach).add(sag).add(side.mul(rng.random(0.11, -0.11)));
                let twist = rng.random(0.19, 0.08) * if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                let rim = side.mul(rng.random(1.18, 1.07)).add(bend.mul(twist));
                let corners = [tip.sub(rim.mul(0.5)), root.sub(base.mul(self.stem)), root.add(base.mul(1.0 - self.stem)), tip.add(rim.mul(0.5))];
                for (dst, a) in v.chunks_exact_mut(3).zip(corners) {
                    for (k, value) in [a.x, a.y, a.z].into_iter().enumerate() {
                        dst[k] = value.clamp(bounds.min[k], bounds.max[k]) as f32;
                    }
                }
                // The two triangles share the diagonal. Smooth only across
                // that fold, leaving distinct normals on opposite shoots.
                let diag = point(v, 2).sub(point(v, 0));
                let first = V3::cross(point(v, 1).sub(point(v, 0)), diag);
                let second = V3::cross(diag, point(v, 3).sub(point(v, 0)));
                let middle = first.add(second);
                for (dst, a) in normal.chunks_exact_mut(3).zip([middle, first, middle, second]) {
                    let b = if a.length() > 1e-10 { a.normalize() } else { V3::cross(side, axis).normalize() };
                    dst.copy_from_slice(&[b.x as f32, b.y as f32, b.z as f32]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{geometry::build_with_leaves, street_tree_species};
    use super::*;

    #[test]
    fn natural_leaves_share_a_stem_and_separate_at_the_tips() {
        let sprigs = Sprigs { seed: 91, stride: 1, double: true, stem: stem_u("ash") };
        let mut pos = [-0.5, 1., 0., -0.5, 0., 0., 0.5, 0., 0., 0.5, 1., 0., 0., 1., 0.5, 0., 0., 0.5, 0., 0., -0.5, 0., 1., -0.5];
        let mut normals = [0.; 24];
        sprigs.fold(&mut pos, &mut normals, &[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
        assert_eq!(point(&pos, 1), point(&pos, 5));
        assert_eq!(point(&pos, 2), point(&pos, 6));
        let stalk = point(&pos, 1).mul(1.0 - sprigs.stem).add(point(&pos, 2).mul(sprigs.stem));
        assert!(stalk.length() < 1e-6);
        let tip = |i| point(&pos, i).add(point(&pos, i + 3)).mul(0.5);
        assert!(tip(0).sub(tip(4)).length() > 0.4);
        assert!(tip(0).y > 0.6 && tip(4).y > 0.6);
        for i in 0..8 {
            assert!((point(&normals, i).length() - 1.).abs() < 1e-5);
        }
    }

    #[test]
    fn natural_leaves_preserve_street_tiers_clearance_and_triangle_counts() {
        for id in street_tree_species().unwrap() {
            for tier in ["near", "coarse", "distant"] {
                let old = build_with_leaves(id, tier, 0, false).unwrap();
                let new = build_with_leaves(id, tier, 0, true).unwrap();
                let cut = old.user.wood_vertex_count as usize;
                assert_eq!(old.indices, new.indices, "{id} {tier}");
                assert_eq!(old.part, new.part, "{id} {tier}");
                assert_eq!(old.uvs, new.uvs, "{id} {tier}");
                assert_eq!(&old.positions[..cut], &new.positions[..cut], "{id} {tier}");
                assert_eq!(old.user.trunk_radius_m, new.user.trunk_radius_m);
                assert_eq!(old.user.leaf_triangles, new.user.leaf_triangles);
                if old.user.leaf_triangles > 0 {
                    assert_ne!(old.positions[cut..], new.positions[cut..], "{id} {tier}");
                    assert!(new.positions[cut..].iter().all(|p| p[1] as f64 >= old.user.clearance_m), "{id} {tier}");
                    assert!(new.normals[cut..].iter().flatten().all(|x| x.is_finite()));
                    assert!(new.user.crown_cover.is_finite() && new.user.crown_cover > 0.0, "{id} {tier}");
                }
            }
        }
    }
}
