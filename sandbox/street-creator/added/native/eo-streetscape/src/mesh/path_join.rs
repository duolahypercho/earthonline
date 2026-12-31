//! Shared seams where a detached path enters a pedestrian or bicycle junction.
use crate::geom2d::{P2, project_point_to_segment};
use crate::junction::JunctionLayout;

#[derive(Clone, Copy)]
struct Lip {
    a: P2,
    b: P2,
    ya: f64,
    yb: f64,
}

impl Lip {
    fn distance(self, q: P2) -> f64 {
        project_point_to_segment(q, self.a, self.b).2
    }
    fn height(self, q: P2) -> Option<f64> {
        let (_, f, d) = project_point_to_segment(q, self.a, self.b);
        (d <= 0.001).then_some(self.ya + f * (self.yb - self.ya))
    }
}

#[derive(Default)]
struct Joint {
    feet: Vec<Lip>,
    bikes: Vec<Lip>,
}

impl Joint {
    fn elevation(&self, p: P2, original: f64, run: f64, walk: impl FnOnce() -> f64) -> f64 {
        if self.feet.is_empty() {
            return original;
        }
        if let Some(height) = self.feet.iter().find_map(|v| v.height(p)) {
            return height;
        }
        if self.bikes.is_empty() {
            return original;
        }
        let d_walk = self
            .feet
            .iter()
            .map(|v| v.distance(p))
            .fold(f64::INFINITY, f64::min);
        let d_bike = self
            .bikes
            .iter()
            .map(|v| v.distance(p))
            .fold(f64::INFINITY, f64::min);
        // An existing bike section stays at its own grade, including crown.
        // Fade to the walking grade without an interior kerb.
        let u = (d_bike / run.min(d_walk + d_bike).max(0.001)).clamp(0., 1.);
        original + (walk() - original) * (u * u * (3. - 2. * u))
    }
}

pub(super) struct PathJoins {
    junctions: Vec<Joint>,
    approaches: Vec<Vec<Lip>>,
    run: f64,
}

impl PathJoins {
    pub(super) fn build(
        layout: &JunctionLayout,
        n: usize,
        mode: impl Fn(usize) -> Option<bool>,
        walk: impl Fn(P2) -> f64,
        rise: f64,
        slope: f64,
    ) -> Self {
        let mut approaches = vec![Vec::new(); n];
        let junctions = layout
            .junctions
            .iter()
            .map(|j| {
                let mut out = Joint::default();
                if j.level_id != 0 || j.leg_mouths.iter().any(|m| mode(m.corridor_idx).is_none()) {
                    return out;
                }
                for m in &j.leg_mouths {
                    let a = m.left_pt;
                    let b = m.right_pt;
                    let lip = Lip {
                        a,
                        b,
                        ya: walk(a),
                        yb: walk(b),
                    };
                    if mode(m.corridor_idx) == Some(true) {
                        approaches[m.corridor_idx].push(lip);
                        out.feet.push(lip);
                    } else {
                        out.bikes.push(lip);
                    }
                }
                out
            })
            .collect();
        // The derivative of cubic smoothstep peaks at 1.5.
        Self {
            junctions,
            approaches,
            run: 1.5 * rise / slope,
        }
    }
    pub(super) fn junction(
        &self,
        i: usize,
        p: P2,
        original: f64,
        walk: impl FnOnce() -> f64,
    ) -> f64 {
        self.junctions[i].elevation(p, original, self.run, walk)
    }
    pub(super) fn approach(&self, i: usize, p: P2, original: f64) -> f64 {
        self.approaches[i]
            .iter()
            .find_map(|lip| lip.height(p))
            .unwrap_or(original)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uphill_trail_and_cycleway_share_a_continuous_junction() {
        let rise = 0.102;
        let run = 1.5 * rise / 0.075;
        let a = Lip {
            a: [0., -1.],
            b: [0., 1.],
            ya: rise - 0.04,
            yb: rise + 0.04,
        };
        let b = Lip {
            a: [6., -1.],
            b: [6., 1.],
            ya: 0.,
            yb: 0.,
        };
        let j = Joint {
            feet: vec![a],
            bikes: vec![b],
        };
        for lateral in [-1., -0.31, 0., 0.72, 1.] {
            let base = 0.04 * lateral;
            let z = |x| j.elevation([x, lateral], base, run, || base + rise);
            assert!((z(0.) - base - rise).abs() < 1e-10);
            assert!((z(6.) - base).abs() < 1e-10);
            for i in 0..600 {
                let x = i as f64 * 0.01;
                assert!((z(x + 0.01) - z(x)).abs() <= 0.075 * 0.01);
            }
        }
    }
}
