//! Continuous skin loops for the near face. The eye openings and the oral
//! fissure are free edges. The outer margins share vertices with the cheek.
use super::{Face, Mesh, Paint, TAU};
use glam::Vec2;

#[derive(Default)]
pub(super) struct Rim {
    // Pairs of matching corners along the upper and lower lid strips.
    sides: Vec<[u32; 2]>,
    inner: Vec<u32>,
    outer: Vec<u32>,
}

impl Rim {
    pub(super) fn joined(&self) -> bool {
        !self.outer.is_empty()
    }

    pub(super) fn corner(&self, row: u32, right: bool) -> u32 {
        self.sides[row as usize][right as usize]
    }

    pub(super) fn observe(&mut self, top: bool, row: &[u32], outside: bool) {
        if top {
            self.sides.push([row[0], row[row.len() - 1]]);
        }
        if outside {
            // Include the shared corners once. Ring::new orders the two
            // arcs around the opening, independently of the grid winding.
            self.inner
                .extend_from_slice(if top { row } else { &row[1..row.len() - 1] });
        }
    }
}

// Remove complete cells on the original periodic grid before inserting
// features. The signed meridian is zero on the bridge of the nose. Each
// cut spans a narrow strip outside the widest orbit or lip shape. Retain
// the perimeter as the anchor loop, including the original jaw weights.
pub(super) fn cut(m: &mut Mesh, base: usize, sides: u32, extra: u32) -> [Rim; 3] {
    let mut rims: [Rim; 3] = Default::default();
    let mut keep = vec![true; m.points.len() - base];
    let mut cut = vec![false; keep.len()];
    let mut next = Vec::with_capacity(keep.len());
    let mut count = base as u32;
    for (i, active) in keep.iter_mut().enumerate() {
        let col = i as i32 % sides as i32;
        let col = if col > sides as i32 / 2 {
            col - sides as i32
        } else {
            col
        };
        let j = (i as u32 / sides) as i32 - extra as i32;
        // At 104 rows, 47..82 covers 92..147 mm above the chin and
        // 13..32 covers 31..68 mm. Keep the nasal bridge and chin intact.
        for (rim, (left, right, bottom, top)) in
            rims.iter_mut()
                .zip([(6, 36, 47, 82), (-36, -6, 47, 82), (-28, 28, 13, 32)])
        {
            if (left..=right).contains(&col) && (bottom..=top).contains(&j) {
                cut[i] = true;
                if col == left || col == right || j == bottom || j == top {
                    rim.outer.push(count);
                } else {
                    *active = false;
                }
            }
        }
        next.push(count);
        count += u32::from(*active);
    }
    let mut i = 0;
    let mut out = 0;
    while i < m.indices.len() {
        let tri = [m.indices[i], m.indices[i + 1], m.indices[i + 2]];
        i += 3;
        if tri[0] as usize >= base {
            let [a, b, c] = tri.map(|idx| idx as usize - base);
            if cut[a] && cut[b] && cut[c] {
                continue;
            }
            debug_assert!(keep[a] && keep[b] && keep[c]);
            m.indices[out..out + 3].copy_from_slice(&[next[a], next[b], next[c]]);
        }
        out += 3;
    }
    m.indices.truncate(out);
    let mut i = 0;
    m.points.retain(|_| {
        let active = i < base || keep[i - base];
        i += 1;
        active
    });
    rims
}

struct Sample {
    id: u32,
    xy: Vec2,
    angle: f32,
}

struct Ring(Vec<Sample>);

impl Ring {
    fn new(m: &Mesh, ids: &[u32], local: impl Fn(u32, &Mesh) -> Vec2) -> Self {
        let mut samples: Vec<_> = ids
            .iter()
            .map(|&id| {
                let xy = local(id, m);
                Sample {
                    id,
                    xy,
                    angle: xy.y.atan2(xy.x),
                }
            })
            .collect();
        samples.sort_by(|a, b| a.angle.total_cmp(&b.angle));
        Self(samples)
    }

    // Position on the polygon at the specified polar angle. Intersect
    // the actual edge, even at the steep corners of the cupid's bow.
    fn at(&self, angle: f32) -> Vec2 {
        let i = self.0.partition_point(|p| p.angle < angle);
        let (a, b) = self.edge(i);
        let direction = Vec2::from_angle(angle);
        let edge = b.xy - a.xy;
        direction * (a.xy.perp_dot(edge) / direction.perp_dot(edge))
    }

    fn edge(&self, i: usize) -> (&Sample, &Sample) {
        let n = self.0.len();
        (&self.0[(n + i - 1) % n], &self.0[i % n])
    }

    fn midpoint(&self, i: usize) -> f32 {
        if i == self.0.len() {
            return f32::INFINITY;
        }
        let (a, b) = self.edge(i);
        0.5 * (a.angle + b.angle - if i == 0 { TAU } else { 0. })
    }

    // Advance one boundary at a time. This permits the cheek to use its
    // own sampling rate without T-junctions at the denser moving rim.
    // The outside vertex comes first to select the skin material.
    fn connect(&self, outer: &Self, m: &mut Mesh) {
        let (mut i, mut j) = (0, 0);
        while i < self.0.len() || j < outer.0.len() {
            let (a, b) = self.edge(i);
            let (c, d) = outer.edge(j);
            if self.midpoint(i) < outer.midpoint(j) {
                m.indices.extend([c.id, b.id, a.id]);
                i += 1;
            } else {
                m.indices.extend([c.id, d.id, a.id]);
                j += 1;
            }
        }
    }
}

impl Rim {
    pub(super) fn attach(self, m: &mut Mesh, f: &Face, side: f32) {
        if !self.joined() {
            return;
        }
        // A scaled polar frame distributes samples along the lip instead
        // of bunching them at the centre. All points return to the same
        // cheek, philtrum and orbital depth field as the original skull.
        let (center, scale) = if side == 0. {
            (Vec2::new(0., 49.), Vec2::new(27., 11.))
        } else {
            (Vec2::new(f.eye * side, 120.), Vec2::new(21., 20.))
        };
        let local = |i: u32, m: &Mesh| {
            let q = (m.points[i as usize].p - f.chin) * 1000.;
            (Vec2::new(q.x / f.width, q.y) - center) / scale
        };
        let inner = Ring::new(m, &self.inner, local);
        let outer = Ring::new(m, &self.outer, local);
        let mut last = None;
        m.joint(5);
        for row in 1..=5 {
            let mut band = Vec::with_capacity(144);
            for i in 0..144 {
                let angle = (i as f32 / 144. - 0.5) * TAU;
                let t = row as f32 / 6.;
                let xy = inner.at(angle).lerp(outer.at(angle), t);
                let p = center + scale * xy;
                let pos = f.front(p.x, p.y, 0.);
                m.part(
                    if p.x.abs() * f.width < 26.
                        && (65.0..144.0).contains(&p.y)
                        && pos.z > f.chin.z + 0.070
                    {
                        "nose"
                    } else {
                        "head"
                    },
                );
                band.push(Sample {
                    id: m.points.len() as u32,
                    xy,
                    angle,
                });
                m.point(pos, Paint::Skin(1.));
            }
            let next = Ring(band);
            last.as_ref().unwrap_or(&inner).connect(&next, m);
            last = Some(next);
        }
        last.unwrap().connect(&outer, m);
    }
}

#[cfg(test)]
mod tests {
    use crate::humans::{BodyStyle, Mesh, Paint};
    use glam::{Quat, Vec3};
    use std::collections::HashSet;

    #[test]
    fn joined_skin_has_only_two_lid_margins_a_mouth_and_the_neck_open() {
        for index in 0..24 {
            let s = BodyStyle::CloseupTraining.shape(index, 0);
            let m = Mesh::build(&s);
            let skin = |i: u32| {
                let p = &m.points[i as usize];
                matches!(p.part.as_str(), "lip.T" | "lip.B")
                    || (matches!(p.paint, Paint::Skin(_))
                        && (matches!(p.part.as_str(), "head" | "nose" | "neck")
                            || p.part.starts_with("eyelid.")))
            };
            let mut edges = HashSet::new();
            for tri in m.indices.chunks_exact(3) {
                let ids = [tri[0], tri[1], tri[2]];
                if !ids.into_iter().all(skin) {
                    continue;
                }
                for i in 0..3 {
                    assert!(
                        edges.insert((ids[i], ids[(i + 1) % 3])),
                        "repeated half-edge {ids:?}"
                    );
                }
                // Front-facing strips should remain ordered at full speech.
                let points = ids.map(|i| &m.points[i as usize]);
                let front = points.iter().all(|v| {
                    v.p.z > 0.075 && v.p.x.abs() < 0.060 && (1.564..1.685).contains(&v.p.y)
                });
                if front {
                    let posed = |talk: bool| {
                        points.map(|v| {
                            let mut p = v.p;
                            if talk {
                                let smooth = |t: f32| {
                                    let t = t.clamp(0., 1.);
                                    t * t * (3. - 2. * t)
                                };
                                if v.part == "lip.B" {
                                    p.y -= 0.0035
                                        * (1. - smooth(p.x.abs() / 0.026))
                                        * smooth((p.y - 1.574) / 0.010);
                                }
                                if v.w.1 == 6 {
                                    let pivot = Vec3::new(0., 1.615, 0.013);
                                    p = p.lerp(
                                        pivot + Quat::from_rotation_x(0.032) * (p - pivot),
                                        v.w.2,
                                    );
                                }
                            }
                            p
                        })
                    };
                    for talk in [false, true] {
                        let [a, b, c] = posed(talk);
                        assert!(
                            (b - a).cross(c - a).z > 0.,
                            "inverted strip on {index}, talking {talk}: {ids:?} at {a:?}, {b:?}, {c:?}"
                        );
                    }
                }
            }
            let mut borders = [0; 4];
            let mut free = HashSet::new();
            for &(a, b) in &edges {
                if !edges.contains(&(b, a)) {
                    assert!(free.insert(a), "branched opening on {index}");
                    let part = m.points[a as usize].part.as_str();
                    let i = match part {
                        "neck" => 0,
                        "lip.T" | "lip.B" => 1,
                        "eyelid.T.L" | "eyelid.B.L" => 2,
                        "eyelid.T.R" | "eyelid.B.R" => 3,
                        _ => panic!("unexpected skin boundary: {part}"),
                    };
                    borders[i] += 1;
                }
            }
            assert_eq!(borders, [156, 2 * 54, 2 * 52, 2 * 52]);
        }
    }
}
