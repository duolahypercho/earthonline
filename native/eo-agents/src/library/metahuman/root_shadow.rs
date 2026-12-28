// Project the dense part of each brow and lash into the existing facial
// visibility channel. Transmittance is attached to the skin, so it follows
// expressions and remains when a lighter mesh drops individual fibres.
use super::{AgentVertex, HeroVertexExtra, Mesh};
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

// Each measured ribbon row stores two sides with the same root, knot
// and strand tags. Scale the cross-section about its embedded centre.
// Ignore other charts and isolated samples from older cooks.
fn size_brows(vertices: &mut [AgentVertex], extra: &[HeroVertexExtra], diameter: f32) {
    let mut i = 0;
    while i + 1 < vertices.len() {
        let key = extra[i].attrs;
        if !matches!(key, [0x42, _, _, 0x87]) || key != extra[i + 1].attrs {
            i += 1;
            continue;
        }
        let a = Vec3::from(vertices[i].pos);
        let b = Vec3::from(vertices[i + 1].pos);
        if a.distance_squared(b) <= 0.002_f32.powi(2) {
            let inset = (b - a) * (0.5 * (1. - diameter));
            vertices[i].pos = (a + inset).to_array();
            vertices[i + 1].pos = (b - inset).to_array();
        }
        i += 2;
    }
}

pub(super) fn bake(mesh: &mut Mesh, brow_width: f32) {
    if brow_width < 1. {
        size_brows(&mut mesh.tier.vertices, &mesh.extra, brow_width);
    }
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
            let depth = brow_width * brows.optical_depth(p) + lashes.optical_depth(p);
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
    fn portrait_brow_diameter_preserves_anchors_lashes_and_skin() {
        let mut v = [AgentVertex::default(); 7];
        let mut e = [HeroVertexExtra::default(); 7];
        for (i, chart) in [0x42, 0x43, 0x42].into_iter().enumerate() {
            let j = i * 2 + 1;
            v[j].pos = [-0.00028, 1.67, 0.077];
            v[j + 1].pos = [0.00028, 1.67, 0.077];
            e[j].attrs = [chart, 0, 42, 0x87];
            e[j + 1].attrs = e[j].attrs;
        }
        // The trailing pair comes from two unrelated roots.
        e[6].attrs[2] = 43;
        let original = v;
        size_brows(&mut v, &e, 0.75);
        assert!((v[2].pos[0] - v[1].pos[0] - 0.00042).abs() < 1e-8);
        assert_eq!(v[1].pos[0], -v[2].pos[0]);
        assert_eq!(v[1].pos[1..], original[1].pos[1..]);
        assert_eq!(v[0], original[0]);
        assert_eq!(v[3..], original[3..]);
    }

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
