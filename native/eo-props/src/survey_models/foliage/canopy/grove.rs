//! Optional low forms. A grove supplies the trunk, extent, tint and seed.
//! The species catalogue supplies local sprigs, never street-space anchors.
use super::*;
use eo_landmarks::{
    MeshArrays,
    grove::{self, Tree},
};

mod fit;
#[cfg(test)]
mod handoff;
#[cfg(test)]
mod tests;
mod understory;
pub use fit::{Attachment, GroveCook, GroveFit, GroveKind};

const KEY: &str = "Leptospermum laevigatum";

// Constructed only from the checked species and foliage manifests.
struct TeaSprigs(Crown);

fn tea_sprigs() -> Result<TeaSprigs> {
    let meta = manifest()?;
    let row = SpeciesTable::get()?
        .rows
        .iter()
        .position(|s| s.key == KEY)
        .ok_or_else(|| anyhow::anyhow!("missing coastal tea tree"))?;
    let slot = meta
        .rows
        .binary_search(&row)
        .map_err(|_| anyhow::anyhow!("missing tea growth"))?;
    let mut crowns = super::super::load(meta)?;
    ensure!(slot < crowns.len(), "missing tea sprig slot");
    let crown = crowns.swap_remove(slot);
    ensure!(
        crown.row == row
            && !crown.sprigs.is_empty()
            && crown.sprigs.iter().all(|s| crown
                .variants
                .get(s[9] as usize)
                .is_some_and(|shapes| !shapes.is_empty())),
        "invalid tea sprigs"
    );
    Ok(TeaSprigs(crown))
}

fn local(t: &Tree, p: &[f64]) -> V {
    std::array::from_fn(|i| (p[i] - t.at[i]) as f32)
}

fn rgb(p: &[f64]) -> V {
    std::array::from_fn(|i| p[i] as f32)
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: V,
    hi: V,
}

impl Bounds {
    fn from(points: &[V]) -> Self {
        let mut b = Self {
            lo: points[0],
            hi: points[0],
        };
        for p in points {
            for i in 0..3 {
                b.lo[i] = b.lo[i].min(p[i]);
                b.hi[i] = b.hi[i].max(p[i]);
            }
        }
        b
    }

    fn contains(self, p: V) -> bool {
        (0..3).all(|i| p[i] >= self.lo[i] && p[i] <= self.hi[i])
    }
}

struct Shoot {
    stem: Twig,
    anchor: usize,
    terminal: usize,
    tint: V,
    lobe: Bounds,
}

impl Shoot {
    fn leaves(&self, mesh: &mut EzMesh, crown: &Crown) -> Result<()> {
        let first = mesh.positions.len();
        crown.grow_blades(
            mesh,
            KEY,
            [self.stem],
            false,
            |_, _, _| self.tint,
            std::convert::identity,
        )?;
        // Preserve each folded blade and the stem attachment. Shrink all
        // offsets together if any point would exceed this lobe's bounds.
        for blade in mesh.positions[first..].chunks_exact_mut(BLADE_VERTS) {
            let base = blade[0];
            let mut scale = 1f32;
            for p in blade.iter() {
                for j in 0..3 {
                    let delta = p[j] - base[j];
                    if p[j] > self.lobe.hi[j] {
                        scale = scale.min((self.lobe.hi[j] - base[j]) / delta);
                    } else if p[j] < self.lobe.lo[j] {
                        scale = scale.min((self.lobe.lo[j] - base[j]) / delta);
                    }
                }
            }
            ensure!(scale > 0.1, "unsupported blade");
            if scale < 1. {
                for p in blade.iter_mut() {
                    *p = mix(base, *p, scale * 0.9999);
                }
            }
            ensure!(blade.iter().all(|&p| self.lobe.contains(p)), "escaped lobe");
        }
        Ok(())
    }
}

// The trunk feeds three limbs, each supporting one branch per coarse
// icosahedron direction. Use the shared twig topology with thicker rings
// for the woody scaffold. Child roots sit inside the parent stem.
fn limb(mesh: &mut EzMesh, bark: AtlasRect, from: V, to: V, radii: V) -> V {
    let first = mesh.positions.len();
    let joint = mix(from, to, 0.5);
    let stem = Twig {
        root: from,
        joint,
        tip: to,
        outward: unit(sub(to, from)),
        normal: [0., 1., 0.],
        variant: 0,
        seed: 0,
    };
    stem.stem(mesh, bark);
    for (k, centre) in [from, joint, to].into_iter().enumerate() {
        for i in first + 3 * k..first + 3 * k + 3 {
            mesh.positions[i] = add(centre, mul(mesh.normals[i], radii[k]));
        }
    }
    mix(joint, to, 0.8)
}

#[cfg(test)]
fn low_tea(t: &Tree, tea: &TeaSprigs) -> Result<EzMesh> {
    let (mut mesh, shoots) = scaffold(t, Some(tea), false)?;
    for shoot in &shoots {
        shoot.leaves(&mut mesh, &tea.0)?;
    }
    mesh.user.leaf_triangles = mesh.triangles() as u32 - mesh.user.wood_triangles;
    Ok(mesh)
}

fn scaffold(
    t: &Tree,
    recipe: Option<&TeaSprigs>,
    ovate_blades: bool,
) -> Result<(EzMesh, Vec<Shoot>)> {
    let tea = if recipe.is_some() {
        grove::TEA_TREE
    } else {
        grove::UNDERSTORY
    };
    let s = t.species;
    ensure!(
        s.name == tea.name
            && s.form == tea.form && s.crown_foot==tea.crown_foot && s.flat==tea.flat
            && s.lumps == tea.lumps
            && s.crown_foot4 == tea.crown_foot4
            && s.foliage == tea.foliage
            && s.bark == tea.bark
            && s.height_m == tea.height_m
            && s.width_share == tea.width_share
            && t.at.iter().all(|v| (*v as f32).is_finite())
            // plant4 can shorten a tea tree to the summit limit before
            // substituting understory. Width still uses its original share.
            && t.height.is_finite() && t.radius.is_finite() && t.height>0. && t.radius>0.
            && (recipe.is_none() || ((s.height_m[0]*0.6..=s.height_m[1]*1.15).contains(&t.height)
            && (s.width_share[0]*0.85..=s.width_share[1]*1.15).contains(&(2.*t.radius/t.height)))),
        "unsupported grove source"
    );
    let mut trunk = MeshArrays::new("trunk");
    grove::trunk4(&mut trunk, t);
    let sphere = grove::icosphere(1);
    let mut near = MeshArrays::new("crown");
    grove::crown4(&mut near, t, &sphere, s.lumps);
    let bark = if recipe.is_some() {
        EzData::get()?.bark
    } else {
        understory::plain()
    };
    let mut mesh = EzMesh::default();
    mesh.user.seed = t.seed;
    mesh.user.height_m = t.height;
    mesh.user.half_crown_m = t.radius;
    mesh.user.trunk_radius_m = (t.height / 80.).clamp(0.08, 0.6);
    for (i, p) in trunk.positions.chunks_exact(3).enumerate() {
        let [u, v] = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]][i % 4];
        vertex(
            &mut mesh,
            local(t, p),
            rgb(&trunk.normals[3 * i..]),
            rgb(&trunk.colors[3 * i..]),
            0,
            bark,
            u,
            v,
        );
    }
    mesh.indices.extend_from_slice(&trunk.indices);
    let trunk_end = mesh.positions.len();
    let top = Bounds::from(&mesh.positions).hi[1];
    let root = [0., top * 0.8, 0.];
    let points: Vec<_> = near
        .positions
        .chunks_exact(3)
        .map(|p| local(t, p))
        .collect();
    let branch_directions = grove::icosphere(0).0;
    let mut shoots = vec![];
    for (k, vertices) in points.chunks_exact(sphere.0.len()).enumerate() {
        let centre = mul(
            vertices.iter().copied().fold([0.; 3], add),
            1. / vertices.len() as f32,
        );
        let lobe = Bounds::from(vertices);
        let r = mesh.user.trunk_radius_m as f32;
        let hub = limb(
            &mut mesh,
            bark,
            root,
            centre,
            [0.44 * r, 0.32 * r, 0.24 * r],
        );
        let branches: Vec<_> = branch_directions
            .iter()
            .copied()
            .map(|direction| {
                let dir = direction.map(|v| v as f32);
                let tip = add(
                    centre,
                    std::array::from_fn(|i| dir[i] * (lobe.hi[i] - lobe.lo[i]) * 0.19),
                );
                let end = limb(&mut mesh, bark, hub, tip, [0.22 * r, 0.18 * r, 0.14 * r]);
                (dir, end)
            })
            .collect();
        // Each displaced vertex and triangle centre supports one terminal shoot.
        let samples = vertices
            .iter()
            .enumerate()
            .map(|(i, p)| (*p, i))
            .chain(sphere.1.iter().map(|&[a, b, c]| {
                let v = |i: u32| vertices[i as usize];
                (mul(add(add(v(a), v(b)), v(c)), 1. / 3.), a as usize)
            }));
        for (p, i) in samples {
            let seed = (u64::from(t.seed) << 32) | shoots.len() as u64;
            let roll = variation(seed, 0);
            let (normal, variant) = if let Some(TeaSprigs(crown)) = recipe {
                let sprig = &crown.sprigs
                    [(roll[0] * crown.sprigs.len() as f32) as usize % crown.sprigs.len()];
                (unit(read(&sprig[6..])), sprig[9] as usize)
            } else {
                (unit([roll[0] - 0.5, roll[2] - 0.5, roll[3] - 0.5]), 0)
            };
            let tip = mix(centre, p, 0.96);
            let alignment = |(dir, _): &(V, V)| dot(*dir, sub(tip, centre));
            let support = branches
                .iter()
                .max_by(|a, b| alignment(a).total_cmp(&alignment(b)))
                .unwrap()
                .1;
            let stem = Twig {
                root: support,
                joint: mix(centre, tip, 0.45 + 0.16 * roll[1]),
                tip,
                outward: unit(sub(tip, centre)),
                normal,
                variant,
                seed,
            };
            let anchor = if recipe.is_some() {
                let anchor = mesh.positions.len() + 3;
                stem.stem(&mut mesh, bark);
                anchor
            } else {
                understory::stem_rings(&mut mesh, stem, bark, ovate_blades)
            };
            let tint = rgb(&near.colors[3 * (k * vertices.len() + i)..]);
            shoots.push(Shoot {
                stem,
                tint,
                lobe,
                anchor,
                terminal: mesh.indices.len() - 18,
            });
        }
    }
    let bark_tint = mesh.colors[0];
    mesh.colors[trunk_end..].fill(bark_tint);
    mesh.user.wood_vertex_count = mesh.positions.len() as u32;
    mesh.user.wood_triangles = mesh.triangles() as u32;
    Ok((mesh, shoots))
}
