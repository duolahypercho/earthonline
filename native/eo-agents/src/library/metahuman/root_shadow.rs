// Project the dense part of each brow and lash into the existing facial
// visibility channel. Transmittance is attached to the skin, so it follows
// expressions and remains when a lighter mesh drops individual fibres.
use super::Mesh;
use glam::{IVec3, Vec3};
use std::collections::HashMap;

struct Samples {
    cells: HashMap<IVec3, Vec<Vec3>>,
    lo: Vec3,
    hi: Vec3,
    radius: f32,
}

impl Samples {
    fn new(radius: f32) -> Self {
        Self {
            cells: HashMap::new(),
            lo: Vec3::splat(f32::INFINITY),
            hi: Vec3::splat(f32::NEG_INFINITY),
            radius,
        }
    }

    fn key(&self, p: Vec3) -> IVec3 {
        (p / self.radius).floor().as_ivec3()
    }

    fn push(&mut self, p: Vec3) {
        self.lo = self.lo.min(p - Vec3::splat(self.radius));
        self.hi = self.hi.max(p + Vec3::splat(self.radius));
        self.cells.entry(self.key(p)).or_default().push(p);
    }

    fn optical_depth(&self, p: Vec3) -> f32 {
        if !p.cmpge(self.lo).all() || !p.cmple(self.hi).all() {
            return 0.;
        }
        let cell = self.key(p);
        let r2 = self.radius * self.radius;
        let mut density = 0.;
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if let Some(knots) = self.cells.get(&(cell + IVec3::new(x, y, z))) {
                        for q in knots {
                            density += (1. - q.distance_squared(p) / r2).max(0.).powi(2);
                        }
                    }
                }
            }
        }
        // Each fibre has two sides. Halve the contribution per sample.
        0.021 * density
    }
}

pub(super) fn bake(mesh: &mut Mesh) {
    let mut brows = Samples::new(0.003);
    let mut lashes = Samples::new(0.0016);
    for (v, e) in mesh.tier.vertices.iter().zip(&mesh.extra) {
        match e.attrs {
            [0x42, 0..=204, _, 0x87] => brows.push(Vec3::from(v.pos)),
            [0x43, 0..=204, _, 0x87] => lashes.push(Vec3::from(v.pos)),
            _ => {}
        }
    }
    for (v, e) in mesh.tier.vertices.iter().zip(&mut mesh.extra) {
        if let [154 | 157 | 158, _, ref mut ambient, 0x11] = e.attrs {
            let p = Vec3::from(v.pos);
            let depth = brows.optical_depth(p) + lashes.optical_depth(p);
            if depth > 0. {
                *ambient = (*ambient as f32 * (-depth).exp()).round() as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_root_shadow_is_local_continuous_and_tracks_density() {
        let mut knots = Samples::new(0.003);
        let p = Vec3::new(0., 1.72, 0.052);
        assert_eq!(knots.optical_depth(p), 0.);
        knots.push(p);
        let centre = knots.optical_depth(p);
        assert!(centre > 0.);
        let d = Vec3::X * 0.001;
        assert!((knots.optical_depth(p + d) - knots.optical_depth(p - d)).abs() < 1e-7);
        assert!(knots.optical_depth(p + d) < centre);
        assert_eq!(knots.optical_depth(p + d * 4.), 0.);
        knots.push(p);
        assert!((knots.optical_depth(p) - 2. * centre).abs() < 1e-7);
    }
}
