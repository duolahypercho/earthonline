// SPDX-License-Identifier: Apache-2.0
//! Rest dimensions for an opt-in resident recipe. Displace only the soft
//! envelope outside the eyeballs, lip seal, crown and neck seam. The source
//! teeth, blend shapes, animations and the featured actor stay unchanged.
use super::{FaceKey, Hero, Mesh, actions::FaceFrame, envelope};
use crate::human_dna::splitmix64;
use glam::Vec3;

#[derive(Clone, Copy)]
struct Proportions {
    jaw: f32,
    chin: f32,
    tip: f32,
    cheek: f32,
    bridge: f32,
    projection: f32,
}

impl Proportions {
    fn new(seed: u64, key: &FaceKey) -> Self {
        // Choose dimensions from the stable source identity. Never use the
        // visible array index, material layer, pose slot or network join order.
        let mut state = splitmix64(seed ^ splitmix64(key.identity) ^ key.seed.rotate_left(24));
        let mut signed = || {
            state = splitmix64(state);
            (state >> 40) as f32 * (2. / 16_777_215.) - 1.
        };
        // Millimetres in a 68 mm interocular frame. Limit each edit to
        // within the observed spread of the rest dimensions of this cast.
        Self {
            jaw: 5.5 * signed(),
            chin: 3. * signed(),
            tip: 4.5 * signed(),
            cheek: 1.8 * signed(),
            bridge: 1.2 * signed(),
            projection: 2.6 * signed(),
        }
    }

    fn offset(self, p: Vec3) -> Vec3 {
        use envelope::ease;
        let x = p.x.abs();
        let h = -p.y;
        if !(10.0..151.).contains(&h) || p.z <= -63. {
            return Vec3::ZERO;
        }
        let window = |s: f32, start: f32, peak: f32, end: f32| {
            ease((s - start) / (peak - start)) * ease((end - s) / (end - peak))
        };
        let jaw = window(h, 32., 86., 144.) * ease((x - 29.) / 27.) * ease((p.z + 63.) / 37.);
        let chin = window(h, 88., 122., 151.) * ease((p.z + 9.) / 27.) * ease((51. - x) / 29.);
        let arch = window(h, 12., 32., 66.) * window(x, 23., 47., 80.) * ease((p.z + 33.) / 42.);
        let nose = window(h, 10., 40., 61.) * ease((24. - x) / 15.) * ease((p.z - 16.) / 20.);
        let side = p.x.signum();
        Vec3::new(
            self.jaw * side * jaw + self.bridge * (p.x / 13.) * nose,
            -self.chin * chin,
            self.tip * nose + self.cheek * arch + self.projection * chin,
        )
    }
}

pub(super) fn fit(mesh: &mut Mesh, hero: &Hero, key: &FaceKey, seed: u64) {
    let Some(frame) = FaceFrame::new(hero, Vec3::ZERO) else {
        return;
    };
    let shape = Proportions::new(seed, key);
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if e.attrs[3] != 0x11 {
            continue;
        }
        let p = frame.mm(v.pos);
        let delta = shape.offset(p);
        if delta == Vec3::ZERO {
            continue;
        }
        v.pos = (Vec3::from(v.pos) + delta * (0.001 * frame.scale)).to_array();
        lo = lo.min(Vec3::from(v.pos));
        hi = hi.max(Vec3::from(v.pos));
        let gradient = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| axis + 0.5 * (shape.offset(p + axis) - shape.offset(p - axis)));
        envelope::transport(v, e, gradient);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_recipe_keeps_lids_and_lip_contact_and_preserves_orientation() {
        let key = FaceKey {
            generator: "g".into(),
            seed: 42,
            identity: 3,
        };
        for seed in [0, 1, 17, 42, 77, u64::MAX] {
            let shape = Proportions::new(seed, &key);
            let again = Proportions::new(seed, &key);
            for x in [-48., -34., -20., 20., 34., 48.] {
                for y in [-9., -1., 8.] {
                    assert_eq!(shape.offset(Vec3::new(x, y, 13.)), Vec3::ZERO);
                }
            }
            for x in [-28., -8., 0., 13., 28.] {
                for y in [-81., -76., -70.] {
                    assert_eq!(shape.offset(Vec3::new(x, y, 30.)), Vec3::ZERO);
                }
            }
            let mut changed = 0;
            for a in 0..17 {
                for b in 0..29 {
                    for c in 0..14 {
                        let p = Vec3::new(a as f32 * 5., -5. * b as f32, c as f32 * 9. - 57.);
                        let delta = shape.offset(p);
                        assert_eq!(delta, again.offset(p));
                        if delta == Vec3::ZERO {
                            continue;
                        }
                        changed += 1;
                        let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z]
                            .map(|d| d + 0.5 * (shape.offset(p + d) - shape.offset(p - d)));
                        assert!(x.cross(y).dot(z) > 0.5);
                        assert!(delta.length() < 6.);
                    }
                }
            }
            assert!(changed > 0);
        }
    }
}
