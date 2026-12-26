//! Build the survey crown from its original shoots. The stem of every spray
//! starts on surviving wood. The two halves follow a bending, twisting shoot.
//! The closest mesh also has individual leaves with a raised midrib.
//! No layer adds an instance, draw, texture or vertex attribute.

use super::*;

mod box_lods;
pub(super) mod canopy;

const DATA: &[u8] = include_bytes!("../../data/survey-foliage-v1.json.gz");
pub(super) const NOTICE: &str = include_str!("../../data/survey-foliage-v1.json.NOTICE.txt");

#[derive(Deserialize)]
struct Source {
    sha256: String,
    growth: String,
}

#[derive(Deserialize)]
pub(super) struct Crown {
    row: usize,
    kind: String,
    outline: [u8; 9],
    // Each blade's base, tip vector and half-width in the shoot's frame.
    variants: Vec<Vec<[i16; 9]>>,
    // Anchor in mm, signed forward and normal, variant, near and mid support.
    sprigs: Vec<[i16; 12]>,
}

pub(super) fn load(meta: &Manifest) -> Result<Vec<Crown>> {
    let source: Source = serde_json::from_str(NOTICE)?;
    ensure!(
        digest(DATA) == source.sha256 && source.growth == meta.sha256,
        "leaf data and growth records do not match"
    );
    let rows: Vec<Crown> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA))?;
    ensure!(
        rows.iter().map(|c| c.row).eq(meta.rows.iter().copied()),
        "foliage row order changed"
    );
    Ok(rows)
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V, b: V) -> V {
    add(a, mul(b, -1.))
}
fn mix(a: V, b: V, t: f32) -> V {
    add(a, mul(sub(b, a), t))
}
fn read(data: &[i16]) -> V {
    [data[0] as f32, data[1] as f32, data[2] as f32]
}

// Respect the measured height and the facade-pruned half spread. In the
// outer shell, compress the last few centimetres rather than slicing a flat edge.
fn fit(mut p: V) -> V {
    let r = p[0].hypot(p[2]);
    let limit = WIDTH * 0.5;
    if r > limit - 0.24 {
        let edge = limit - 0.24;
        let scale = (edge + 0.24 * (r - edge) / (0.24 + r - edge)) / r;
        p[0] *= scale;
        p[2] *= scale;
    }
    p[1] = p[1].clamp(4.3, HEIGHT);
    p
}

struct Segment {
    a: V,
    delta: V,
    inv_length2: f32,
    end: usize,
}

fn branches(nodes: &[[i16; 5]]) -> Vec<Segment> {
    let point = |n: &[i16; 5]| mul(read(&n[1..]), 0.001);
    nodes
        .iter()
        .enumerate()
        .skip(1)
        .map(|(end, n)| {
            let a = point(&nodes[n[0] as usize]);
            let delta = sub(point(n), a);
            Segment {
                a,
                delta,
                inv_length2: dot(delta, delta).max(1e-8).recip(),
                end,
            }
        })
        .collect()
}

// The generator can retain thousands of twig joints. Prefer the original
// parent when still present, otherwise root on the closest retained segment.
fn attachment(wood: &[Segment], target: V, parent: usize) -> V {
    let mut best = f32::INFINITY;
    let mut root = [f32::NAN; 3];
    for s in wood {
        // Clip the interval on the wood, keeping the centre attached.
        // Leave room to spread to either side above the 4.30 m clear zone.
        let low = 4.38;
        if s.a[1].max(s.a[1] + s.delta[1]) < low {
            continue;
        }
        let mut t = (dot(sub(target, s.a), s.delta) * s.inv_length2).clamp(0., 1.);
        if s.a[1] + s.delta[1] * t < low {
            t = ((low - s.a[1]) / s.delta[1]).clamp(0., 1.);
        }
        let p = add(s.a, mul(s.delta, t));
        let d = sub(p, target);
        let cost = dot(d, d) * if s.end == parent { 0.45 } else { 1. };
        if cost < best {
            best = cost;
            root = p;
        }
    }
    root
}

fn side(normal: V, forward: V) -> V {
    let v = cross(normal, forward);
    if dot(v, v) > 0.001 {
        unit(v)
    } else if forward[1].abs() < 0.9 {
        unit(cross([0., 1., 0.], forward))
    } else {
        unit(cross([0., 0., 1.], forward))
    }
}

// Tile order follows survey-sprays-v1.provenance.json, rows top first.
// Keep the geometry's lower-left origin and a six-texel guard for filtering.
pub(super) fn tile(index: u8) -> AtlasRect {
    let x = (index % 4) as f64 * 0.25;
    let y = (3 - index / 4) as f64 * 0.25;
    let margin = 6.0 / 2048.0;
    AtlasRect {
        u0: x + margin,
        v0: y + margin,
        u1: x + 0.25 - margin,
        v1: y + 0.25 - margin,
    }
}

fn family(key: &str, kind: &str) -> u8 {
    match key.split_ascii_whitespace().next().unwrap_or_default() {
        "Ficus" | "Magnolia" | "Arbutus" | "Eriobotrya" | "Persea" => 1,
        "Prunus" | "Pyrus" | "Ulmus" | "Zelkova" | "Betula" | "Populus" => 2,
        "Platanus" => 3,
        "Acer" | "Liquidambar" => 4,
        "Quercus" => 5,
        "Ginkgo" => 6,
        "Fraxinus" => 7,
        "Jacaranda" | "Albizia" | "Gleditsia" | "Schinus" => 8,
        "Acacia" if kind == "compound" => 8,
        "Olea" => 9,
        "Salix" | "Maytenus" | "Melaleuca" => 10,
        _ => match kind {
            "lobed" => 3,
            "oak" => 5,
            "fan" => 6,
            "compound" => 7,
            "narrow" => 9,
            "gum" => 11,
            "pine" => 12,
            "needle" => 13,
            "cypress" => 14,
            _ => 0,
        },
    }
}

// Relative tints against the shared bark scan. Mature basal wood and fine
// young growth keep distinct values across branch simplification.
pub(super) fn wood(key: &str, radius: f32, height: f32) -> V {
    let mature = match key.split_ascii_whitespace().next().unwrap_or_default() {
        "Eucalyptus" | "Corymbia" | "Betula" | "Platanus" => [0.98, 0.97, 0.92],
        "Sequoia" | "Sequoiadendron" | "Arbutus" | "Calocedrus" => [0.86, 0.59, 0.48],
        "Quercus" | "Pinus" | "Cupressus" => [0.61, 0.55, 0.48],
        "Prunus" | "Malus" => [0.71, 0.54, 0.50],
        "Ficus" | "Fraxinus" | "Olea" => [0.83, 0.86, 0.86],
        _ => [0.76, 0.72, 0.67],
    };
    let age = ((radius - 0.009) * 9.).clamp(0., 1.);
    mul(
        mix([0.82, 0.78, 0.63], mature, age),
        0.86 + 0.14 * (height / 1.4).clamp(0., 1.),
    )
}

struct Shoot {
    shoot_length: f32,
    root: V,
    bend: V,
    tip: V,
    right: V,
    normal: V,
    out: V,
    tint: V,
    width: f32,
    twist: f32,
}

impl Shoot {
    fn spray(&self, mesh: &mut EzMesh, cell: AtlasRect) {
        let first = mesh.positions.len() as u32;
        for (i, p) in [self.root, self.bend, self.tip].into_iter().enumerate() {
            let v = i as f32 * 0.5;
            let t = self.twist * (v - 0.5);
            let right = unit(add(self.right, mul(self.normal, t)));
            let arm = mul(right, self.width * [0.56, 1., 0.87][i]);
            let blade_n = unit(sub(self.normal, mul(self.right, t)));
            for dir in [-1., 1.] {
                let q = if i == 0 {
                    // Both ends move inward together, keeping the opaque
                    // centre of the stem on its attachment at the canopy edge.
                    let limit = WIDTH * 0.5;
                    let a = arm[0] * arm[0] + arm[2] * arm[2];
                    let b = (p[0] * arm[0] + p[2] * arm[2]).abs();
                    let c = (limit * limit - p[0] * p[0] - p[2] * p[2]).max(0.);
                    let radial = c / ((b * b + a * c).sqrt() + b).max(1e-8);
                    let vertical = (HEIGHT - p[1]).min(p[1] - 4.3).max(0.) / arm[1].abs().max(1e-8);
                    add(p, mul(arm, dir * radial.min(vertical).min(1.)))
                } else {
                    fit(add(p, mul(arm, dir)))
                };
                let n = unit(add(mix(self.out, blade_n, 0.29), mul(right, dir * 0.15)));
                vertex(
                    mesh,
                    q,
                    n,
                    mul(self.tint, 0.73 + 0.32 * v),
                    1,
                    cell,
                    0.5 + 0.5 * dir,
                    v,
                );
            }
        }
        for k in [first, first + 2] {
            mesh.indices.extend([k, k + 2, k + 1, k + 1, k + 2, k + 3]);
        }
    }

    fn blade(
        &self,
        mesh: &mut EzMesh,
        cell: AtlasRect,
        shape: &[i16; 9],
        outline: &[u8; 9],
        canvas: Option<f32>,
    ) {
        let forward = unit(sub(self.tip, self.bend));
        let frame = |p: V| {
            add(
                add(mul(self.right, p[0]), mul(self.normal, p[1])),
                mul(forward, p[2]),
            )
        };
        // The stem runs through the middle of the tile. Attach to its exact
        // rendered edge after the crown fit, not a line through unwarped centres.
        let edge = mesh.positions.len() - 4;
        let base = mix(mesh.positions[edge], mesh.positions[edge + 1], 0.5);
        let axis = frame(read(&shape[3..]));
        let half = frame(read(&shape[6..]));
        let length = dot(axis, axis).sqrt().max(1.);
        let long = mul(
            unit(axis),
            (length * self.shoot_length * 0.001).clamp(0.055, 0.19),
        );
        // (`--leaf-shapes`) `canvas`: `cell` is the kind's own, and this its
        // polygon's half-width over its length. The whole hexagon is drawn.
        let wide = mul(
            unit(half),
            canvas.unwrap_or((dot(half, half).sqrt() / length).clamp(0.016, 0.48))
                * dot(long, long).sqrt(),
        );
        let mut n = unit(cross(long, wide));
        if dot(n, self.out) < 0. {
            n = mul(n, -1.);
        }
        let ridged = unit(mix(n, self.out, 0.36));
        let first = mesh.positions.len() as u32;
        let relief = dot(wide, wide).sqrt() * 0.23;
        for (x, sign) in [
            (0usize, 0.),
            (2, -1.),
            (5, -1.),
            (8, 0.),
            (5, 1.),
            (2, 1.),
            (4, 0.),
        ] {
            let u = x as f32 / 8.;
            let w = sign * if canvas.is_some() { 1. } else { outline[x] as f32 / 255. };
            let mut p = add(add(base, mul(long, u)), mul(wide, w));
            p = add(p, mul(n, if x == 4 { relief } else { -relief * u * u }));
            let normal = unit(add(ridged, mul(unit(wide), sign * 0.22)));
            let [s, t] = if canvas.is_some() {
                leaf_shapes::place(u, w)
            } else {
                [u, 0.5 + 0.48 * w]
            };
            vertex(
                mesh,
                if x == 0 { base } else { fit(p) },
                normal,
                mul(self.tint, 0.92 + u * 0.19),
                1,
                cell,
                s,
                t,
            );
        }
        for j in 0..6 {
            mesh.indices
                .extend([first + 6, first + j, first + (j + 1) % 6]);
        }
    }
}

impl Crown {
    pub(super) fn replace_sprigs(&mut self, row: usize, sprigs: Vec<[i16; 12]>) -> Result<()> {
        ensure!(self.row == row && sprigs.iter().all(|s| (s[9] as usize) < self.variants.len()),
                "incompatible foliage frames for row {row}");
        self.sprigs = sprigs;
        Ok(())
    }

    pub(super) fn transmission(&self, key: &str) -> u8 {
        match family(key, &self.kind) {
            12..=14 => 1,
            1 | 5 | 9 | 11 => 2,
            2..=4 | 6 | 8 => 4,
            _ => 3,
        }
    }

    pub(super) fn grow(
        &self,
        tree: &Growth,
        mesh: &mut EzMesh,
        level: usize,
        nodes: &[[i16; 5]],
        net: Option<&canopy::ramify::Net>,
    ) -> Result<()> {
        if crate::survey_models::botanical_box() && tree.key == canopy::box_tree::KEY {
            return box_lods::grow(self, tree, mesh, level, nodes);
        }
        if canopy::measured::applies(tree.row) {
            return canopy::measured::reduced(self, tree, mesh, level, nodes, net);
        }
        let group = family(&tree.key, &self.kind);
        let cell = tile(group);
        let blade_cell = tile(15);
        // (`--leaf-shapes`) the closest level's blades are canvases too
        let shaped = leaf_shapes::enabled();
        ensure!(
            self.row == tree.row && tree.leaves.len() == self.sprigs.len(),
            "foliage count disagrees for {}",
            tree.key
        );
        let wood = branches(nodes);
        // Compare with the previous geometry for this exact row, even when
        // the generator supplied fewer than the normal 650 shoot samples.
        let budget =
            wood.len() * [12, 8, 6][level] + 2 * tree.leaves.len().min([650, 138, 28][level]);
        let room = budget.saturating_sub(mesh.triangles());
        let sprays = [232, 69, 14][level].min(room / 4);
        let blades = if level == 0 {
            ((room - 4 * sprays) / 6).min(104)
        } else {
            0
        };
        let base = tree
            .rgb
            .map(|x| ((x as f32 / 255. + 0.055) / 1.055).powf(2.4));
        let narrow = matches!(
            self.kind.as_str(),
            "needle" | "pine" | "narrow" | "gum" | "cypress"
        );
        let gain = if narrow { 0.89 } else { 1. };
        for (i, (s, xyz)) in self
            .sprigs
            .iter()
            .zip(&tree.leaves)
            .take(sprays)
            .enumerate()
        {
            let centre = mul(xyz.map(f32::from), 0.001);
            let anchor = mul(read(s), 0.001);
            let growth = unit(read(&s[3..]));
            let normal = unit(read(&s[6..]));
            let variation = crate::arbor::instance_hash(self.row as f64, i as f64);
            let rand = |k: u32| ((variation >> (k * 16)) & 65535) as f32 / 65535.;
            let rel = sub(centre, anchor);
            let scale = (0.82 + rand(0) * 0.26 + dot(rel, rel).sqrt().min(0.35) * 0.30).min(1.18);
            let span = [1.41, 2.36, 3.7][level] * scale;
            let target = add(anchor, mul(growth, -span * 0.36));
            let original = if level < 2 { s[10 + level] as usize } else { 0 };
            let root = attachment(&wood, target, original);
            ensure!(
                root[1] >= 4.379 && root.iter().all(|x| x.is_finite()),
                "missing canopy support for {}",
                tree.key
            );
            let radial = unit(sub(centre, [0., 6.7, 0.]));
            let out = unit([radial[0], radial[1] * 0.78 + 0.38, radial[2]]);
            let tip = fit(add(centre, mul(growth, span * 0.47)));
            let forward = unit(sub(tip, root));
            let right = side(normal, forward);
            let mut n = unit(cross(forward, right));
            if dot(n, out) < 0. {
                n = mul(n, -1.);
            }
            let bend = fit(add(
                mix(root, tip, 0.54),
                mul(sub(forward, growth), span * 0.16),
            ));
            let sun = ((centre[1] - 4.) * 0.072
                + centre[0].hypot(centre[2]) * 0.10
                + 0.40
                + rand(1) * 0.20)
                .clamp(0.51, 1.13);
            // Older inner, shaded shoots lose green before the exposed flush.
            // The sample id and position survive changes of detail.
            let age = ((0.90 - sun) * 1.35 + rand(3) * 0.32).clamp(0., 0.8);
            let pigment: V = [1. + 0.19 * age, 1. - 0.09 * age, 1. - 0.18 * age];
            let shoot = Shoot {
                shoot_length: dot(rel, rel).sqrt() * 2.,
                root,
                bend,
                tip,
                right,
                normal: n,
                out,
                tint: std::array::from_fn(|j| base[j] * pigment[j] * sun),
                width: span * gain * 0.48,
                twist: (rand(2) - 0.5) * 0.74,
            };
            shoot.spray(mesh, cell);
            if i < blades {
                let variant = self
                    .variants
                    .get(s[9] as usize)
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing blade for {} variant {}", tree.key, s[9])
                    })?;
                let shape = &variant[i % variant.len()];
                if shaped {
                    let (own, aspect, ..) = leaf_shapes::canvas(group, (variation & 15) as u8);
                    shoot.blade(mesh, own, shape, &self.outline, Some(aspect));
                } else {
                    shoot.blade(mesh, blade_cell, shape, &self.outline, None);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_leaves_all_survey_rows_keep_counts_and_fit() {
        let old = super::super::cook(false).unwrap();
        let new = super::super::cook(true).unwrap();
        assert_eq!(old.len(), new.len());
        assert!(old.iter().all(|m| m.transmission_class == 0));
        for class in 1..=4 {
            assert!(new.iter().any(|m| m.transmission_class == class));
        }
        assert_ne!(
            wood("Quercus agrifolia", 0.2, 1.),
            wood("Eucalyptus globulus", 0.2, 1.)
        );
        let mut totals = [0; 3];
        let mut peaks = [0; 3];
        let mut min_blades = usize::MAX;
        let mut max_blades = 0;
        for (before, after) in old.iter().zip(&new) {
            assert_eq!(before.row, after.row);
            for (level, (flat, shaped)) in before.lods.iter().zip(&after.lods).enumerate() {
                let name = (after.row, level);
                assert!(shaped.triangles() <= flat.triangles(), "{name:?}");
                assert!(shaped.positions.len() <= flat.positions.len(), "{name:?}");
                assert!(
                    shaped
                        .indices
                        .iter()
                        .all(|&k| (k as usize) < shaped.positions.len())
                );
                totals[level] += shaped.triangles();
                peaks[level] = peaks[level].max(shaped.triangles());
                let sprays = [232, 69, 14][level];
                let blades = (shaped.user.leaf_triangles as usize - 4 * sprays) / 6;
                if level == 0 {
                    assert!(blades > 0, "missing close leaves {name:?}");
                    min_blades = min_blades.min(blades);
                    max_blades = max_blades.max(blades);
                } else {
                    assert_eq!(blades, 0);
                }
                let leaves = shaped.user.wood_vertex_count as usize;
                assert_eq!(shaped.positions.len() - leaves, sprays * 6 + blades * 7);
                let mut bent = 0;
                for j in 0..sprays {
                    let k = leaves + 6 * j + 7 * j.min(blades);
                    let strip = &shaped.positions[k..k + 6];
                    if j < blades {
                        let attachment = mix(strip[2], strip[3], 0.5);
                        assert_eq!(
                            attachment,
                            shaped.positions[k + 6],
                            "detached blade {name:?}"
                        );
                    }
                    // The bend is off the chord between the two ends of the shoot.
                    let p = mix(strip[0], strip[1], 0.5);
                    assert!(p[1] >= 4.379, "low spray root {name:?}");
                    let q = mix(strip[2], strip[3], 0.5);
                    let r = mix(strip[4], strip[5], 0.5);
                    let offset = cross(sub(q, p), sub(r, p));
                    if dot(offset, offset) > 1e-7 {
                        bent += 1;
                    }
                }
                assert!(bent * 2 >= sprays, "flat sprays at {name:?}");
                for (i, &[x, y, z]) in shaped.positions.iter().enumerate() {
                    assert!(
                        x.hypot(z) <= WIDTH * 0.5 + 0.001 && y <= HEIGHT + 0.001,
                        "{name:?}"
                    );
                    if i >= leaves {
                        assert!(y >= 4.299);
                        assert!(shaped.uvs[i].iter().all(|t| (0.0..=1.0).contains(t)));
                        let n = shaped.normals[i];
                        assert!((dot(n, n) - 1.).abs() < 0.002);
                    }
                }
            }
        }
        eprintln!(
            "{} species, peak triangles {peaks:?}, totals {totals:?}, individual blades {min_blades}..{max_blades}",
            new.len()
        );
    }
}
