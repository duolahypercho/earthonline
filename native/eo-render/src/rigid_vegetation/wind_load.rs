//! One-time measurements on the verified Earth tree. Coordinates stay in
//! tree-local metres. The runtime wind implementation consumes only the
//! resolved joint records, never the source meshes.

use super::{
    assembly::wind::{Branch, Resolved},
    motion::Joint,
    source::VerifiedFig,
};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Vec3};
use serde_json::Value;

const WOOD_KG_M3: f64 = 700.;
const LEAF_KG_M2: f64 = 0.6;
const AREA_FACTOR: f64 = 0.471;
const MIN_LENGTH_M: f64 = 0.01;
const MIN_RADIUS_M: f64 = 0.005;

#[derive(Clone, Copy, Debug)]
pub struct JointLoad {
    pub parent: Option<usize>,
    /// Attachment on the parent in bind space. Shoots can grow partway along a limb.
    pub parent_pivot_m: Vec3,
    pub tip_m: Vec3,
    pub axis: Vec3,
    /// Area-weighted centre of pressure of the entire subtree in bind space.
    pub cop_m: Vec3,
    pub length_m: f32,
    pub own_mass_kg: f32,
    pub own_com_m: Vec3,
    pub own_cop_m: Vec3,
    pub branch: Branch,
    /// Grounded links and empty helpers transmit load but never move.
    pub resolved: Option<Resolved>,
}

#[derive(Debug)]
pub struct WindLoads {
    pub rig_digest: [u8; 32],
    pub joints: Vec<JointLoad>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    Helper,
    Trunk,
    Limb,
    Shoot,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    base: DVec3,
    tip: DVec3,
    bend: Option<DVec3>,
    group: Group,
    parent: Option<usize>,
    angle: f32,
}

impl Link {
    fn length(self) -> f64 {
        self.tip.distance(self.base)
    }
    fn mid(self) -> DVec3 {
        (self.tip + self.base) * 0.5
    }
}

// The compact hierarchy stores the start pivot of each segment. Subtracting
// consecutive pivots gives the wrong length at forks and on terminal shoots.
fn links(joints: &[Joint], metadata: &[u8]) -> Result<Vec<Link>> {
    ensure!(
        !joints.is_empty() && metadata.len() <= 4 * 1024 * 1024,
        "invalid fig rig measurements"
    );
    let data: Value = serde_json::from_slice(metadata)?;
    let rows = data["joints"].as_array().context("missing rig joints")?;
    ensure!(joints.len() == rows.len(), "rig joint count mismatch");
    let mut links = Vec::<Link>::with_capacity(rows.len());
    for (i, (row, joint)) in rows.iter().zip(joints).enumerate() {
        let point = |name: &str| -> Result<DVec3> {
            let p = DVec3::from(serde_json::from_value::<[f64; 3]>(row[name].clone())?);
            ensure!(p.is_finite(), "invalid {name} at joint {i}");
            Ok(p)
        };
        let base = DVec3::from(joint.pivot.map(f64::from));
        ensure!(
            row["id"].as_u64() == Some(i as u64)
                && row["parent"].as_i64() == Some(joint.parent.map_or(-1, |j| j as i64))
                && point("pivot_m")?.distance(base) < 2e-6
                && joint.angle_limit_rad.is_finite()
                && joint.angle_limit_rad >= 0.
                && row["angle_limit_rad"].as_f64().map(|x| x as f32) == Some(joint.angle_limit_rad),
            "rig mismatch at joint {i}"
        );
        let mut link = Link {
            base,
            tip: base,
            bend: None,
            group: Group::Helper,
            parent: joint.parent,
            angle: joint.angle_limit_rad,
        };
        if let Some(parent) = joint.parent {
            let p = links.get(parent).context("non-topological fig skeleton")?;
            link.tip = point("tip_m")?;
            ensure!(
                link.length() > 0. && link.length().is_finite(),
                "empty fig segment"
            );
            let t = if row.get("joint_m").is_some() {
                link.bend = Some(point("joint_m")?);
                link.group = Group::Shoot;
                row["root_segment_fraction"]
                    .as_f64()
                    .context("missing shoot attachment")?
            } else {
                link.group = Group::Limb;
                1.
            };
            ensure!(
                (0.0..=1.0).contains(&t) && base.distance(p.base.lerp(p.tip, t)) < 2e-6,
                "unattached fig joint {i}"
            );
        } else {
            ensure!(i == 0 && link.angle == 0., "invalid root link");
        }
        links.push(link);
    }
    Ok(links)
}

#[derive(Default, Debug, Clone, Copy)]
struct Moment {
    amount: f64,
    first: DVec3,
}

impl Moment {
    fn add(&mut self, n: f64, p: DVec3) {
        self.amount += n;
        self.first += p * n;
    }
    fn center(self, fallback: DVec3) -> DVec3 {
        if self.amount != 0. {
            self.first / self.amount
        } else {
            fallback
        }
    }
    fn combine(&mut self, b: Self) {
        self.amount += b.amount;
        self.first += b.first;
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Surface {
    area: Moment,
    leaf: Moment,
    wood: Moment,
}

impl Surface {
    fn face(&mut self, [a, b, c]: [DVec3; 3], leaf: bool) {
        let area = (b - a).cross(c - a).length() * 0.5;
        let center = (a + b + c) / 3.;
        self.area.add(area, center);
        if leaf {
            self.leaf.add(area, center);
        }
    }

    // A tree stem is an open strip. For volume only, close each triangle to
    // the centres of its two rings. The ruled edge can be nonplanar, so take
    // the mean of the two diagonal choices. Shared radial faces cancel when
    // neighbouring wedges are summed. No cut caps contribute drag.
    fn wood_face(&mut self, tri: [DVec3; 3], centers: [DVec3; 3]) -> Result<()> {
        let k = (0..3)
            .find(|&i| centers[i] == centers[(i + 1) % 3])
            .context("unresolved wood ring")?;
        let [a, b, c] = [0, 1, 2].map(|s| tri[(k + s) % 3]);
        let p = centers[k];
        let q = centers[(k + 2) % 3];
        ensure!(p != q, "zero span wood rings");
        self.face(tri, false);
        for [o, u, v, w] in [[p, a, b, c], [q, c, a, b], [q, p, b, a]] {
            let volume = (u - o).dot((v - o).cross(w - o)) / 12.;
            self.wood.add(volume, (o + u + v + w) * 0.25);
        }
        Ok(())
    }
}

fn majority([a, b, c]: [usize; 3]) -> Result<usize> {
    if a == b || a == c {
        Ok(a)
    } else if b == c {
        Ok(b)
    } else {
        anyhow::bail!("three unrelated corners on a rigid face")
    }
}

fn measure_wood(fig: &VerifiedFig, links: &mut [Link], out: &mut [Surface]) -> Result<()> {
    let model = fig.wood.model();
    let point = |i: usize| DVec3::from(model.positions[i].map(f64::from));
    ensure!(
        model.positions.len() == fig.wood_joints.len() && model.parts.len() == 5,
        "invalid wood streams"
    );
    let mut first_vertex = 0;
    for (role, part) in model.parts.iter().enumerate() {
        ensure!(
            part.material as usize == role && part.index_count % 3 == 0,
            "unexpected wood geometry"
        );
        let start = part.first_index as usize;
        let end = start
            .checked_add(part.index_count as usize)
            .context("invalid wood range")?;
        let indices = model
            .indices
            .get(start..end)
            .context("missing wood faces")?;
        let last = *indices.iter().max().context("empty wood span")? as usize;
        ensure!(
            last < model.positions.len() && first_vertex <= last,
            "missing wood vertices"
        );
        let width = match role {
            2 | 3 => 9,
            4 => 5,
            _ => 1,
        };
        ensure!(
            (last + 1 - first_vertex) % width == 0,
            "incomplete support rings"
        );
        for face in indices.chunks_exact(3) {
            let ids = [face[0], face[1], face[2]].map(|v| v as usize);
            ensure!(
                ids.iter().all(|&v| v >= first_vertex),
                "overlapping wood ranges"
            );
            let joints = ids.map(|i| usize::from(fig.wood_joints[i]));
            ensure!(
                joints.iter().all(|&i| i < links.len()),
                "unknown wood joint"
            );
            let owner = majority(joints)?;
            let centers = if role <= 1 {
                let end = *joints.iter().max().unwrap();
                let start = *joints.iter().min().unwrap();
                ensure!(
                    links[end].parent == Some(start) && links[end].bend.is_none(),
                    "invalid bough span"
                );
                if role == 0 {
                    links[end].group = Group::Trunk;
                }
                joints.map(|j| links[j].tip)
            } else {
                ensure!(joints == [owner; 3], "support crosses shoot owners");
                let root = first_vertex + (ids[0] - first_vertex) / width * width;
                ensure!(
                    ids.iter().all(|&j| (root..root + width).contains(&j)),
                    "support crosses rings"
                );
                let l = links[owner];
                let bend = l.bend.context("missing twig bend")?;
                // The verified shoot has three 3-point rings. The smaller
                // rachis and petiole use a fourth UV seam vertex and one apex.
                ids.map(|j| {
                    if role == 2 {
                        [l.base, bend, l.tip][(j - root) / 3]
                    } else if j == root + width - 1 {
                        point(j)
                    } else {
                        let a = root + ((j - root) / 4) * 4;
                        (point(a) + point(a + 1) + point(a + 2)) / 3.
                    }
                })
            };
            out[owner].wood_face(ids.map(point), centers)?;
        }
        first_vertex = last + 1;
    }
    ensure!(
        first_vertex == model.positions.len(),
        "orphaned wood geometry"
    );
    Ok(())
}

// Use the measured nonuniform scale for each occurrence of a compact blade.
// A double-sided lamina is one physical surface.
fn measure_blades(fig: &VerifiedFig, out: &mut [Surface]) -> Result<()> {
    let mesh = fig.leaves.model();
    for instance in &fig.instances {
        let dst = out
            .get_mut(instance.joint as usize)
            .context("unknown leaf joint")?;
        let linear =
            DMat3::from_cols_array_2d(&instance.local.map(|r| [r[0], r[1], r[2]])).transpose();
        let offset = DVec3::from(instance.local.map(|r| r[3]));
        let base = instance.prototype as usize * 17;
        let positions = mesh
            .positions
            .get(base..base + 17)
            .context("missing blade points")?;
        let points: [DVec3; 17] =
            std::array::from_fn(|i| linear * DVec3::from(positions[i].map(f64::from)) + offset);
        let first = instance.prototype as usize * 60;
        let indices = mesh
            .indices
            .get(first..first + 60)
            .context("missing blade surface")?;
        for face in indices.chunks_exact(3) {
            let ids = [face[0], face[1], face[2]].map(|i| i as usize);
            ensure!(
                ids.iter().all(|v| (base..base + 17).contains(v)),
                "blade index outside prototype"
            );
            dst.face(ids.map(|v| points[v - base]), true);
        }
    }
    Ok(())
}

#[derive(Default, Clone, Copy, Debug)]
struct Body {
    mass: Moment,
    area: Moment,
    leaf_m2: f64,
    inertia: f64,
}

impl Body {
    fn own(link: Link, s: Surface) -> Result<Self> {
        let mut mass = Moment::default();
        let mid = link.mid();
        let length = link.length().max(MIN_LENGTH_M);
        mass.add(s.wood.amount.abs() * WOOD_KG_M3, s.wood.center(mid));
        mass.add(s.leaf.amount * LEAF_KG_M2, s.leaf.center(mid));
        if s.area.amount > 0. && link.group != Group::Helper {
            let floor = std::f64::consts::PI * MIN_RADIUS_M.powi(2) * length * WOOD_KG_M3;
            if mass.amount < floor {
                mass.add(floor - mass.amount, mid);
            }
        }
        // Effective transverse inertia of one slender segment about its COM.
        // A joint is treated as a rod even if its terminal shoot is bent.
        let inertia = mass.amount * length * length / 12.;
        ensure!(
            mass.amount.is_finite()
                && mass.first.is_finite()
                && s.area.amount.is_finite()
                && s.area.first.is_finite()
                && s.leaf.amount <= s.area.amount
                && inertia.is_finite(),
            "invalid fig loading"
        );
        Ok(Self {
            mass,
            area: s.area,
            leaf_m2: s.leaf.amount,
            inertia,
        })
    }

    fn include(&mut self, child: Self) {
        let a = self.mass;
        let b = child.mass;
        if a.amount > 0. && b.amount > 0. {
            let distance2 = a
                .center(DVec3::ZERO)
                .distance_squared(b.center(DVec3::ZERO));
            self.inertia += distance2 * a.amount * b.amount / (a.amount + b.amount);
        }
        self.inertia += child.inertia;
        self.mass.combine(child.mass);
        self.area.combine(child.area);
        self.leaf_m2 += child.leaf_m2;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Path {
    prefix: f64,
    reach: f64,
    before: usize,
    after: usize,
}

fn resolve(links: &[Link], surface: &[Surface]) -> Result<Vec<JointLoad>> {
    ensure!(
        links.len() == surface.len() && !links.is_empty(),
        "missing joint surfaces"
    );
    let own = links
        .iter()
        .zip(surface)
        .map(|(&l, &s)| Body::own(l, s))
        .collect::<Result<Vec<_>>>()?;
    let mut paths = vec![Path::default(); links.len()];
    let mut total = own.clone();
    let mut height = 0f64;
    for (i, link) in links.iter().enumerate() {
        let mut chain = Path {
            prefix: link.length(),
            ..Path::default()
        };
        height = height.max(link.tip.y);
        if let Some(p) = link.parent {
            ensure!(p < i, "non-topological joint");
            if links[p].group == link.group {
                chain.prefix += paths[p].prefix;
                chain.before = paths[p].before + 1;
            }
        }
        paths[i] = chain;
    }
    for (i, link) in links.iter().enumerate().rev() {
        if let Some(p) = link.parent {
            let child = total[i];
            total[p].include(child);
            if links[p].group == link.group {
                paths[p].reach = paths[p].reach.max(link.length() + paths[i].reach);
                paths[p].after = paths[p].after.max(1 + paths[i].after);
            }
        }
    }
    links
        .iter()
        .enumerate()
        .map(|(i, link)| {
            let t = total[i];
            let path = paths[i];
            let trunk = link.group == Group::Trunk;
            let taper = if trunk {
                (link.tip.y / height.max(MIN_LENGTH_M)).clamp(0., 1.)
            } else {
                path.before as f64 / (path.before + path.after).max(1) as f64
            };
            let branch = Branch {
                trunk,
                taper: taper as f32,
                length_m: link.length() as f32,
                longest_m: (path.prefix + path.reach) as f32,
                area_m2: (own[i].area.amount * AREA_FACTOR) as f32,
                subtree_area_m2: (t.area.amount * AREA_FACTOR) as f32,
                subtree_mass_kg: t.mass.amount as f32,
                subtree_inertia_kg_m2: t.inertia as f32,
                subtree_com_from_parent_m: (t.mass.center(link.base) - link.base).as_vec3(),
                modal_hz: None,
                subtree_leaf_fraction: if t.area.amount > 0. {
                    (t.leaf_m2 / t.area.amount).clamp(0., 1.) as f32
                } else {
                    0.
                },
            };
            let active =
                link.angle > 0. && branch.length_m > 0. && t.mass.amount > 0. && t.area.amount > 0.;
            let load = JointLoad {
                parent: link.parent,
                parent_pivot_m: link.base.as_vec3(),
                tip_m: link.tip.as_vec3(),
                axis: (link.tip - link.base).normalize_or_zero().as_vec3(),
                cop_m: t.area.center(link.tip).as_vec3(),
                length_m: branch.length_m,
                own_mass_kg: own[i].mass.amount as f32,
                own_com_m: own[i].mass.center(link.mid()).as_vec3(),
                own_cop_m: own[i].area.center(link.mid()).as_vec3(),
                branch,
                resolved: active.then(|| branch.resolve()).transpose()?,
            };
            ensure!(
                [
                    load.parent_pivot_m,
                    load.tip_m,
                    load.axis,
                    load.cop_m,
                    load.own_com_m,
                    load.own_cop_m,
                    branch.subtree_com_from_parent_m
                ]
                .into_iter()
                .all(|p| p.is_finite())
                    && [
                        branch.taper,
                        branch.longest_m,
                        load.length_m,
                        load.own_mass_kg,
                        branch.area_m2,
                        branch.subtree_mass_kg,
                        branch.subtree_area_m2,
                        branch.subtree_inertia_kg_m2,
                        branch.subtree_leaf_fraction
                    ]
                    .into_iter()
                    .all(|x| x.is_finite() && x >= 0.),
                "invalid measured load {i}"
            );
            Ok(load)
        })
        .collect()
}

impl WindLoads {
    pub fn from_fig(fig: &VerifiedFig) -> Result<Self> {
        ensure!(fig.rig_digest != [0; 32], "missing wind source identity");
        let mut links = links(&fig.joints, &fig.rig_metadata)?;
        let mut surface = vec![Surface::default(); links.len()];
        measure_wood(fig, &mut links, &mut surface)?;
        measure_blades(fig, &mut surface)?;
        Ok(Self {
            rig_digest: fig.rig_digest,
            joints: resolve(&links, &surface)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn prism(offset: DVec3) -> Result<[Surface; 2]> {
        let mut out = [Surface::default(); 2];
        let p = offset;
        let q = offset + 3. * DVec3::Y;
        let base = [[-1., 0., -1.], [-1., 0., 1.], [1., 0., 1.], [1., 0., -1.]].map(DVec3::from);
        for k in 0..4 {
            let a = base[k];
            let b = base[(k + 1) % 4];
            out[majority([0, 0, 1])?].wood_face([p + a, p + b, q + a], [p, p, q])?;
            out[majority([0, 1, 1])?].wood_face([p + b, q + b, q + a], [p, q, q])?;
        }
        Ok(out)
    }
    #[test]
    fn open_stem_preserves_mass_and_load_across_a_mixed_joint() -> Result<()> {
        for offset in [DVec3::ZERO, DVec3::new(2., 7., -12.)] {
            let [a, b] = prism(offset)?;
            let mut v = a.wood;
            v.combine(b.wood);
            assert!((v.amount.abs() - 12.).abs() < 1e-9);
            assert!(v.center(offset).distance(offset + 1.5 * DVec3::Y) < 1e-9);
            for s in [a, b] {
                assert!((s.wood.amount.abs() - 6.).abs() < 1e-9);
                assert!((s.area.amount - 12.).abs() < 1e-9);
            }
        }
        assert!(majority([0, 1, 2]).is_err());
        Ok(())
    }

    #[test]
    fn forks_propagate_load_across_groups_and_stop_local_taper_at_the_fork_tip() -> Result<()> {
        let span = |parent, group, base, tip| Link {
            base,
            tip,
            bend: None,
            parent,
            angle: 0.,
            group,
        };
        let x = DVec3::X;
        let links = [
            span(None, Group::Helper, DVec3::ZERO, DVec3::ZERO),
            span(Some(0), Group::Limb, DVec3::ZERO, x),
            span(Some(1), Group::Limb, x, x * 3.),
            span(Some(1), Group::Limb, x, x + DVec3::Y),
            span(Some(2), Group::Shoot, x * 3., x * 6.),
        ];
        let mut s = [Surface::default(); 5];
        s[2].face([x, 3. * x, x + DVec3::Y], true);
        s[4].face([3. * x, 5. * x, 3. * x + 2. * DVec3::Y], true);
        let result = resolve(&links, &s)?;
        assert!(result[0].resolved.is_none());
        assert_eq!(result[1].branch.longest_m, 3.);
        assert_eq!(result[3].branch.longest_m, 2.);
        assert_eq!(result[4].branch.longest_m, 3.);
        assert_eq!(result[1].branch.taper, 0.);
        assert_eq!(result[2].branch.taper, 1.);
        assert_eq!(result[4].branch.taper, 0.);
        let t = result[0].branch;
        assert!((t.subtree_area_m2 - 3. * AREA_FACTOR as f32).abs() < 1e-6);
        assert!((t.subtree_mass_kg - 1.8).abs() < 1e-6);
        let a = s[2].leaf.center(x);
        let b = s[4].leaf.center(x);
        assert!(result[0].cop_m.distance(((a + 2. * b) / 3.).as_vec3()) < 1e-6);
        let inertia = (0.6 * 4. + 1.2 * 9.) / 12. + 0.4 * a.distance_squared(b);
        assert!((f64::from(t.subtree_inertia_kg_m2) - inertia).abs() < 1e-6);
        assert_eq!(t.subtree_leaf_fraction, 1.);
        Ok(())
    }

    #[test]
    #[ignore = "requires the verified optional vegetation set"]
    fn verified_fig_resolves_every_free_joint_without_moving_the_trunk() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing fig control")?;
        let loads = WindLoads::from_fig(&fig)?;
        assert_eq!(loads.rig_digest, fig.rig_digest);
        assert_eq!(loads.joints.len(), 637);
        let mut own = 0.;
        let mut area = 0.;
        let mut active = 0;
        let mut interior = 0;
        for (i, j) in loads.joints.iter().enumerate() {
            assert_eq!(j.parent_pivot_m, Vec3::from(fig.joints[i].pivot));
            assert_eq!(j.resolved.is_some(), fig.joints[i].angle_limit_rad > 0.);
            assert_eq!(j.branch.trunk, (1..=4).contains(&i));
            if let Some(p) = j.parent {
                assert!(j.axis.is_normalized());
                assert!((j.parent_pivot_m + j.axis * j.length_m).distance(j.tip_m) < 2e-6);
                interior += usize::from(j.parent_pivot_m.distance(loads.joints[p].tip_m) > 0.0001);
            }
            active += usize::from(j.resolved.is_some());
            area += f64::from(j.branch.area_m2);
            own += f64::from(j.own_mass_kg);
        }
        let root = loads.joints[0];
        assert_eq!((active, interior), (632, 237));
        assert!((f64::from(root.branch.subtree_area_m2) - area).abs() < 1e-4);
        assert!((f64::from(root.branch.subtree_mass_kg) - own).abs() < 1e-4);
        eprintln!("fig loading {active} mobile, {interior} intermediate attachments, {root:?}");
        Ok(())
    }
}
