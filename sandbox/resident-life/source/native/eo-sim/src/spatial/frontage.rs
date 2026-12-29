//! From a catalog point, find the public faces of an occupied parcel.
//! No door, furniture or permitted interior node is consulted when proposing
//! the search. A new map's ring and surveyed sidewalk supply all headings.
use super::{Point, Survey};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub node: u32,
    /// Approximate façade to inspect at this vantage point.
    pub wall: Point,
    pub(super) edge: usize,
    pub(super) outward: [f64; 2],
    pub(super) probe_id: u64,
}
#[derive(Clone, Copy)]
struct Edge {
    a: [f64; 2],
    dir: [f64; 2],
    out: [f64; 2],
    start: f64,
    len: f64,
}
impl Edge {
    fn along(self, t: f64) -> [f64; 2] {
        [self.a[0] + self.dir[0] * t, self.a[1] + self.dir[1] * t]
    }
}

impl Survey {
    pub fn public_faces(&self, entrance: u64) -> &[Face] {
        self.public_faces
            .get(&entrance)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Exterior-only hypotheses, anchored on the published address point.
    /// A façade without usable pavement contributes no waypoint.
    pub fn index_frontage(
        &mut self,
        entrance: u64,
        ring: &[[f64; 2]],
        address: [f64; 2],
    ) -> Result<u32> {
        ensure!(
            self.entrances.contains_key(&entrance) && !self.public_faces.contains_key(&entrance),
            "unknown or repeated entrance"
        );
        ensure!(
            (3..=4096).contains(&ring.len())
                && ring.iter().flatten().chain(&address).all(|x| x.is_finite()),
            "malformed address polygon"
        );
        let pairs = ring
            .iter()
            .copied()
            .zip(ring.iter().copied().cycle().skip(1));
        let area = pairs
            .clone()
            .map(|(p, q)| p[0] * q[1] - q[0] * p[1])
            .sum::<f64>();
        ensure!(area.abs() > 1e-5 && area.is_finite(), "invalid parcel");
        let mut total = 0.;
        let mut edges = vec![];
        let mut nearest = f64::INFINITY;
        let mut anchor = 0.;
        for (a, b) in pairs {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            if len < 1e-6 {
                continue;
            }
            let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
            let out = [area.signum() * dir[1], -area.signum() * dir[0]];
            let edge = Edge {
                a,
                dir,
                out,
                start: total,
                len,
            };
            let t = ((address[0] - a[0]) * dir[0] + (address[1] - a[1]) * dir[1]).clamp(0., len);
            let q = edge.along(t);
            let miss = (address[0] - q[0]).hypot(address[1] - q[1]);
            if miss < nearest {
                nearest = miss;
                anchor = total + t;
            }
            edges.push(edge);
            total += len;
        }
        ensure!(
            nearest < 12. && total.is_finite() && total < 10000.,
            "address does not identify this block"
        );
        // Sample each segment densely enough for passing perception. A
        // previously visited point does not become the next search goal.
        let mut positions = vec![anchor];
        for e in &edges {
            let n = (e.len / 6.).ceil().max(1.) as u32;
            for i in 0..n {
                positions.push(e.start + e.len * (0.5 + i as f64) / n as f64);
            }
        }
        // A façade ray must never exempt an actual solid as its own surface.
        // This identifier is presentation-only and stays out of cue memory.
        let occupied: std::collections::BTreeSet<_> = self
            .sight
            .iter()
            .map(|s| s.id)
            .chain(self.cues.iter().map(|c| c.id))
            .collect();
        let probe_id = (0..=u64::MAX)
            .rev()
            .find(|id| !occupied.contains(id))
            .context("no free façade probe")?;
        let mut rows = Vec::new();
        for d in positions {
            let Some((edge, e)) = edges
                .iter()
                .copied()
                .enumerate()
                .find(|(_, e)| d >= e.start && d <= e.start + e.len + 1e-6)
            else {
                continue;
            };
            let at = e.along(d - e.start);
            let goal = [at[0] + 1.6 * e.out[0], at[1] + 1.6 * e.out[1]];
            let mut best = None;
            for i in 0..self.mesh.len() as u32 {
                if self.mesh.zone(i) != 0 {
                    continue;
                }
                let p = self.mesh.point(i);
                let off = (p[0] - at[0]) * e.out[0] + (p[2] - at[1]) * e.out[1];
                if !(0.55..=4.3).contains(&off) {
                    continue;
                }
                let cost = (p[0] - goal[0]).hypot(p[2] - goal[1]);
                if cost > 2.6 || best.is_some_and(|(j, old)| (cost, i) >= (old, j)) {
                    continue;
                }
                if self.solids.clear(p, p, self.radius, self.standing) {
                    best = Some((i, cost));
                }
            }
            if let Some((node, _)) = best {
                let wall = [at[0], self.mesh.point(node)[1] + 1.40, at[1]];
                rows.push((
                    d,
                    Face {
                        node,
                        wall,
                        edge,
                        outward: e.out,
                        probe_id,
                    },
                ));
            }
        }
        let delta = |a: f64, b: f64| (a - b + total * 0.5).rem_euclid(total) - total * 0.5;
        rows.sort_by(|a, b| {
            delta(a.0, anchor)
                .abs()
                .total_cmp(&delta(b.0, anchor).abs())
                .then(a.1.node.cmp(&b.1.node))
        });
        let &(first, head) = rows
            .first()
            .context("parcel has no supported public face")?;
        let mut points = vec![head];
        let mut front = first;
        let mut forward = 0.;
        while !rows.is_empty() && points.len() < 32 {
            let last = self.mesh.point(points.last().unwrap().node);
            rows.retain(|(_, c)| {
                points
                    .iter()
                    .all(|t| super::diff(self.mesh.point(t.node), self.mesh.point(c.node)) > 2.6)
            });
            let score = |d: f64| {
                let signed = delta(d, front);
                signed.abs() + if forward * signed < 0. { 4. } else { 0. }
            };
            let Some((k, _)) = rows.iter().enumerate().min_by(|(_, a), (_, b)| {
                score(a.0)
                    .total_cmp(&score(b.0))
                    .then(a.1.node.cmp(&b.1.node))
            }) else {
                break;
            };
            let (d, next) = rows.remove(k);
            if super::diff(last, self.mesh.point(next.node)) < 1e-6 {
                continue;
            }
            forward = delta(d, front);
            front = d;
            points.push(next);
        }
        self.public_faces.insert(entrance, points);
        Ok(head.node)
    }
}
