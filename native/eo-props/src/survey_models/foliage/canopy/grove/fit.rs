use super::*;

/// Low-form meshes have one opaque wood prefix and explicit blade joints.
/// The species sprig atlas and untextured understory are distinct routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroveKind {
    Tea,
    Understory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attachment {
    pub root: u32,
    pub support: u32,
}

pub struct GroveFit {
    pub kind: GroveKind,
    /// Only true for six-vertex understory. Its unflipped UV.y is the
    /// longitudinal wind weight from the attachment (0) to the tip (1).
    pub ovate_blades: bool,
    pub mesh: EzMesh,
    pub joints: Vec<Attachment>,
}

/// Owning worker cache. A missing tea recipe cannot prevent cooking
/// unrelated native understory and never changes the requested species.
#[derive(Default)]
pub struct GroveCook {
    tea: Option<TeaSprigs>,
    ovate_blades: bool,
}

impl GroveCook {
    /// Select once per worker. Tea always uses the original species sprigs.
    pub fn with_ovate_blades(enabled: bool) -> Self {
        Self {
            ovate_blades: enabled,
            ..Self::default()
        }
    }

    pub fn cook(&mut self, t: &Tree) -> Result<GroveFit> {
        let (kind, recipe) = if t.species.name == grove::TEA_TREE.name {
            if self.tea.is_none() {
                self.tea = Some(tea_sprigs()?);
            }
            (GroveKind::Tea, self.tea.as_ref())
        } else {
            ensure!(
                t.species.name == grove::UNDERSTORY.name,
                "unsupported grove plant"
            );
            (GroveKind::Understory, None)
        };
        let ovate_blades = self.ovate_blades && kind == GroveKind::Understory;
        let (mut mesh, shoots) = scaffold(t, recipe, ovate_blades)?;
        let mut joints = Vec::new();
        if let Some(TeaSprigs(crown)) = recipe {
            let mut strips = Vec::with_capacity(shoots.len());
            for shoot in &shoots {
                strips.push(split_edge(&mut mesh, shoot, crown)?);
            }
            mesh.user.wood_vertex_count = mesh.positions.len() as u32;
            mesh.user.wood_triangles = mesh.triangles() as u32;
            for (shoot, strip) in shoots.iter().zip(strips) {
                let first = mesh.positions.len();
                shoot.leaves(&mut mesh, crown)?;
                ensure!(
                    mesh.positions.len() - first == strip.len() * BLADE_VERTS,
                    "inconsistent tea bud count"
                );
                for (j, support) in strip.enumerate() {
                    let root = first + j * BLADE_VERTS;
                    let base = mesh.positions[support];
                    let blade = &mut mesh.positions[root..root + BLADE_VERTS];
                    let old = blade[0];
                    for p in &mut *blade {
                        *p = sub(*p, old);
                    }
                    attach(blade, base, shoot.lobe)?;
                    joints.push(Attachment {
                        root: root as u32,
                        support: support as u32,
                    });
                }
            }
        } else {
            for shoot in &shoots {
                if ovate_blades {
                    understory::ovate(shoot, &mut mesh, &mut joints)?;
                } else {
                    understory::leaves(shoot, &mut mesh, &mut joints)?;
                }
            }
        }
        mesh.user.leaf_triangles = mesh.triangles() as u32 - mesh.user.wood_triangles;
        ensure!(
            !joints.is_empty() && mesh.positions.iter().flatten().all(|x| x.is_finite()),
            "empty or invalid grove fit"
        );
        Ok(GroveFit {
            kind,
            ovate_blades,
            mesh,
            joints,
        })
    }
}

/// Wind is evaluated at each vertex. Give every petiole a real wood
/// vertex at its growth station, splitting both faces along the same
/// longitudinal edge. The tube stays closed without a second stem.
fn split_edge(mesh: &mut EzMesh, shoot: &Shoot, crown: &Crown) -> Result<std::ops::Range<usize>> {
    let a = shoot.anchor;
    let b = a + 3;
    let start = mesh.positions.len();
    let slim = matches!(family(KEY, &crown.kind), 9..=14);
    let buds = (if slim { 7 } else { 5 }) + (variation(shoot.stem.seed, 0)[3] * 2.98) as usize;
    let [p, q] = [mesh.positions[a], mesh.positions[b]];
    let mut prev = a as u32;
    let mut first = 0;
    for j in 0..buds {
        let u = (j as f32 + 0.18 + variation(shoot.stem.seed, j + 1)[0] * 0.60) / buds as f32;
        let ix = mesh.positions.len() as u32;
        let uv = std::array::from_fn::<_, 2, _>(|k| {
            mesh.uvs[a][k] + u * (mesh.uvs[b][k] - mesh.uvs[a][k])
        });
        let (normal, color) = (mesh.normals[a], mesh.colors[a]);
        vertex(
            mesh,
            mix(p, q, u),
            normal,
            color,
            0,
            understory::plain(),
            uv[0],
            uv[1],
        );
        if j == 0 {
            first = ix;
        } else {
            edge(mesh, prev, ix, a as u32);
        }
        prev = ix;
    }
    // Both triangles incident to the original edge keep their winding.
    let i = shoot.terminal;
    let a = a as u32;
    let b = b as u32;
    ensure!(
        mesh.indices[i..i + 3] == [a, a + 1, b] && mesh.indices[i + 15..i + 18] == [a, b, b + 2],
        "unexpected terminal topology"
    );
    mesh.indices[i + 2] = first;
    mesh.indices[i + 16] = first;
    edge(mesh, prev, b, a);
    Ok(start..mesh.positions.len())
}

fn edge(mesh: &mut EzMesh, x: u32, y: u32, a: u32) {
    mesh.indices.extend([x, a + 1, y, x, y, a + 5]);
}

/// Shrink offsets about a fixed joint, retaining the source lobe envelope.
pub(super) fn attach(points: &mut [V], base: V, lobe: Bounds) -> Result<()> {
    ensure!(lobe.contains(base), "grove support outside source lobe");
    let mut scale = 1f32;
    for p in points.iter() {
        for j in 0..3 {
            if base[j] + p[j] > lobe.hi[j] {
                scale = scale.min((lobe.hi[j] - base[j]) / p[j]);
            }
            if base[j] + p[j] < lobe.lo[j] {
                scale = scale.min((lobe.lo[j] - base[j]) / p[j]);
            }
        }
    }
    ensure!(scale > 0.05, "collapsed blade");
    for p in points.iter_mut() {
        *p = add(base, mul(*p, if scale < 1. { scale * 0.9999 } else { 1. }));
        ensure!(lobe.contains(*p), "blade escaped source lobe");
    }
    points[0] = base;
    Ok(())
}
