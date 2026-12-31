// SPDX-License-Identifier: Apache-2.0
//! Rebuild the measurement contacts on each deformed surface. Walking the
//! one-ring avoids selecting the opposite limb or a nearby folded surface.
use super::{Mesh, RAW};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeMap;

#[derive(Deserialize, PartialEq)]
pub(super) enum Kind {
    Axis,
    IndexedLine,
    Circumference,
    SampledLine,
    Semantic,
}

#[derive(Deserialize)]
pub(super) struct Contour {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: Kind,
    #[serde(default, rename = "vertex", deserialize_with = "vertices")]
    pub vertices: Vec<usize>,
    #[serde(default)]
    pub weights: Vec<f64>,
    #[serde(default)]
    normal: [f32; 3],
    #[serde(rename = "minInputValue")]
    pub min: Option<f64>,
    #[serde(rename = "maxInputValue")]
    pub max: Option<f64>,
}

fn vertices<'a, D: Deserializer<'a>>(d: D) -> Result<Vec<usize>, D::Error> {
    Ok(Vec::<i32>::deserialize(d)?
        .into_iter()
        .map(|v| v as usize)
        .collect())
}

pub(super) fn validate(contours: &mut [Contour], mesh: &Mesh) -> Result<()> {
    ensure!(
        contours.len() == 30 && contours[0].name == "Height",
        "invalid contour table"
    );
    let bottom = mesh
        .positions
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.y.total_cmp(&b.1.y))
        .context("empty body surface")?
        .0;
    for c in contours {
        if c.name == "Bust" {
            c.name = "Chest".into();
        }
        if c.kind == Kind::Semantic {
            ensure!(c.weights.len() == RAW, "invalid semantic score");
        } else {
            // Shoulder Height has an unspecified lower endpoint in the DNA.
            if c.kind == Kind::Axis && c.vertices.first() == Some(&usize::MAX) {
                c.vertices[0] = bottom;
            }
            ensure!(
                c.vertices.len() >= 2 && c.vertices.iter().all(|&v| v < mesh.positions.len()),
                "invalid contour {}",
                c.name
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Contact {
    pub ids: [usize; 3],
    pub weights: [f64; 3],
}

impl Contact {
    fn vertex(i: usize) -> Self {
        Self {
            ids: [i; 3],
            weights: [1., 0., 0.],
        }
    }

    pub fn position(self, p: &[Vec3]) -> DVec3 {
        let [i, j, k] = self.ids;
        let [a, b, c] = self.weights;
        p[i].as_dvec3() * a + p[j].as_dvec3() * b + p[k].as_dvec3() * c
    }
}

fn quality(a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32) {
    let e = b - a;
    let f = c - b;
    let n = e.cross(f);
    let (x, y, z) = (e.length(), f.length(), (a - c).length());
    let ratio = x * y * z / n.length() / x.min(y).min(z);
    (n, ratio)
}

fn diagonal(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> (bool, f32) {
    let (u, x) = quality(a, b, c);
    let (v, y) = quality(a, c, d);
    (u.dot(v) < 0., x.max(y))
}

const NONE: usize = usize::MAX;
fn next(e: usize) -> usize {
    if e % 3 == 2 { e - 2 } else { e + 1 }
}
fn previous(e: usize) -> usize {
    if e % 3 == 0 { e + 2 } else { e - 1 }
}

pub(super) struct Topology {
    vertices: Vec<usize>,
    first: Vec<usize>,
    opposite: Vec<usize>,
}

impl Topology {
    pub fn new(mesh: &Mesh) -> Result<Self> {
        let mut vertices = Vec::with_capacity(mesh.polygons.len() * 6);
        for poly in &mesh.polygons {
            let [a, b, c, d] = poly.map(|i| mesh.corners[i as usize].position as usize);
            ensure!(c != d, "expected body quads");
            let [pa, pb, pc, pd] = [a, b, c, d].map(|i| mesh.positions[i]);
            // Prefer a non-folding diagonal, then the smaller worst aspect ratio.
            if diagonal(pa, pb, pc, pd) > diagonal(pb, pc, pd, pa) {
                vertices.extend([b, c, d, b, d, a]);
            } else {
                vertices.extend([a, b, c, a, c, d]);
            }
        }
        let mut first = vec![NONE; mesh.positions.len()];
        let mut last = first.clone();
        let mut chain = vec![NONE; vertices.len()];
        let mut opposite = chain.clone();
        for e in 0..vertices.len() {
            let a = vertices[e];
            let b = vertices[next(e)];
            if first[a] == NONE {
                first[a] = e;
            }
            let mut rev = last[b];
            while rev != NONE {
                if vertices[next(rev)] == a {
                    opposite[rev] = e;
                    opposite[e] = rev;
                    break;
                }
                rev = chain[rev];
            }
            chain[e] = last[a];
            last[a] = e;
        }
        ensure!(first.iter().all(|&e| e != NONE), "isolated body vertex");
        Ok(Self {
            vertices,
            first,
            opposite,
        })
    }

    pub fn normals(&self, p: &[Vec3]) -> Vec<Vec3> {
        let mut normals = vec![Vec3::ZERO; p.len()];
        for face in self.vertices.chunks_exact(3) {
            let (a, b, c) = (face[0], face[1], face[2]);
            let n = (p[b] - p[a]).cross(p[c] - p[a]);
            normals[a] += n;
            normals[b] += n;
            normals[c] += n;
        }
        for n in &mut normals {
            *n = n.normalize_or_zero();
        }
        normals
    }

    fn nearest(&self, p: &[Vec3], start: usize, origin: Vec3, direction: Vec3) -> Contact {
        let dir = direction.normalize_or_zero();
        let tolerance = origin.abs().max_element().max(1.) * f32::EPSILON;
        let distance = |v: Vec3| {
            let displacement = v - origin;
            (v - (origin + dir * displacement.dot(dir))).length_squared()
        };
        let mut contact = Contact::vertex(start);
        let mut best = distance(p[start]);
        let mut edge = self.first[start];
        let mut at_vertex = true;
        for _ in 0..1000 {
            let mut out = None;
            let mut segment = |e: usize| {
                let a = self.vertices[e];
                let b = self.vertices[next(e)];
                let delta = p[b] - p[a];
                let normal = dir.cross(delta.cross(dir));
                let denom = delta.dot(normal);
                if denom <= 1e-16 {
                    return;
                }
                let u = ((origin - p[a]).dot(normal) / denom).clamp(0., 1.);
                let hit = if u == 0. {
                    p[a]
                } else if u == 1. {
                    p[b]
                } else {
                    p[a] + u * delta
                };
                let d = distance(hit);
                if d >= best || (u > 0. && u < 1. && best.sqrt() - d.sqrt() <= tolerance) {
                    return;
                }
                best = d;
                out = Some(if u == 0. {
                    (Contact::vertex(a), e, true)
                } else if u == 1. {
                    (Contact::vertex(b), next(e), true)
                } else {
                    (
                        Contact {
                            ids: [a, b, b],
                            weights: [f64::from(1. - u), f64::from(u), 0.],
                        },
                        e,
                        false,
                    )
                });
            };
            if at_vertex {
                let mut e = edge;
                for _ in 0..64 {
                    segment(e);
                    let opposite = self.opposite[e];
                    if opposite == NONE {
                        break;
                    }
                    e = next(opposite);
                    if e == edge {
                        break;
                    }
                }
            } else {
                for e in [edge, self.opposite[edge]] {
                    if e != NONE {
                        segment(next(e));
                        segment(previous(e));
                    }
                }
            }
            if let Some((hit, e, vertex)) = out {
                contact = hit;
                edge = e;
                at_vertex = vertex;
                continue;
            }
            if !at_vertex {
                for e in [edge, self.opposite[edge]] {
                    if e == NONE {
                        continue;
                    }
                    let ids = [e, next(e), previous(e)].map(|i| self.vertices[i]);
                    let [a, b, c] = ids.map(|i| p[i]);
                    let ab = b - a;
                    let ac = c - a;
                    let n = ab.cross(ac);
                    let den = n.dot(dir);
                    if den <= 1e-16 {
                        continue;
                    }
                    let offset = (origin + dir * ((a - origin).dot(n) / den)) - a;
                    let u = offset.cross(ac).dot(n) / n.length_squared();
                    let v = ab.cross(offset).dot(n) / n.length_squared();
                    let w = 1. - u - v;
                    if u >= 0. && v >= 0. && w >= 0. {
                        let d = distance(a * w + b * u + c * v);
                        if d < best {
                            best = d;
                            contact = Contact {
                                ids,
                                weights: [w, u, v].map(f64::from),
                            };
                        }
                    }
                }
            }
            break;
        }
        contact
    }

    pub fn sample(&self, c: &Contour, p: &[Vec3], n: &[Vec3]) -> Vec<Contact> {
        let v = &c.vertices;
        let plane = Vec3::from_array(c.normal);
        match c.kind {
            Kind::Semantic => Vec::new(),
            Kind::Axis | Kind::IndexedLine => v.iter().copied().map(Contact::vertex).collect(),
            Kind::Circumference => {
                let origin = p[v[0]];
                let mut contacts: Vec<_> = v
                    .iter()
                    .map(|&id| {
                        let o = p[id] - plane * (p[id] - origin).dot(plane);
                        let dir = plane * n[id].dot(plane) - n[id];
                        self.nearest(p, id, o, dir)
                    })
                    .collect();
                contacts.push(contacts[0]);
                contacts
            }
            Kind::SampledLine => {
                let direction = if plane == Vec3::ZERO {
                    n[v[0]] + n[v[v.len() - 1]]
                } else {
                    plane
                };
                let count = 16 / (v.len() - 1);
                let mut contacts = Vec::with_capacity(16);
                let mut start = v[0];
                for pair in v.windows(2) {
                    let a = p[pair[0]];
                    let d = p[pair[1]] - a;
                    for k in 0..count {
                        let o = a + d * (k as f32 / (count - 1) as f32);
                        let hit = self.nearest(p, start, o, direction);
                        start = hit.ids[0];
                        for j in 1..3 {
                            if hit.weights[j] > 0.9999 {
                                let q = p[hit.ids[j]].as_dvec3();
                                if (hit.position(p) - q).abs().max_element()
                                    <= q.abs().max_element().max(1.) * f64::from(f32::EPSILON)
                                {
                                    start = hit.ids[j];
                                }
                            }
                        }
                        contacts.push(hit);
                    }
                }
                contacts
            }
        }
    }

    pub fn measure(
        &self,
        contours: &[Contour],
        positions: &[Vec3],
        raw: &[f64],
    ) -> Result<BTreeMap<String, f64>> {
        let normals = self.normals(positions);
        let mut values = BTreeMap::new();
        for c in contours {
            let contacts = self.sample(c, positions, &normals);
            let value = match c.kind {
                Kind::Semantic => c.weights.iter().zip(raw).map(|(w, x)| w * x).sum(),
                Kind::Axis => contacts[1].position(positions).y - contacts[0].position(positions).y,
                _ => contacts
                    .windows(2)
                    .map(|pair| {
                        pair[0]
                            .position(positions)
                            .distance(pair[1].position(positions))
                    })
                    .sum(),
            };
            ensure!(value.is_finite(), "non-finite measurement {}", c.name);
            values.insert(c.name.clone(), value);
        }
        Ok(values)
    }
}
