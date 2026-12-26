// SPDX-License-Identifier: Apache-2.0
//! Rest dimensions for an opt-in resident recipe. Displace only the soft
//! envelope outside the eyeballs, lip seal, crown and neck seam. The source
//! teeth, blend shapes, animations and the featured actor stay unchanged.
use super::{FaceKey, Hero, Mesh, actions::FaceFrame, envelope};
use crate::human_dna::splitmix64;
use glam::Vec3;

#[derive(Clone, Copy, Default)]
struct Proportions {
    jaw: f32,
    chin: f32,
    tip: f32,
    cheek: f32,
    bridge: f32,
    projection: f32,
    alae: f32,
    chin_width: f32,
    cheek_width: f32,
    rotation: f32,
    asymmetry: f32,
    philtrum: f32,
    angle: f32,
    brow_depth: f32,
    brow_lift: f32,
    orbit: f32,
    hollow: f32,
    malar: f32,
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
        Self {
            jaw: 5.5 * signed(),
            chin: 2.8 * signed(),
            tip: 1.8 * signed(),
            cheek: 2.8 * signed(),
            bridge: 1.2 * signed(),
            projection: 2.2 * signed(),
            alae: 2.2 * signed(),
            chin_width: 2.9 * signed(),
            cheek_width: 3.6 * signed(),
            rotation: 1.7 * signed(),
            asymmetry: 0.7 * signed(),
            philtrum: 0.7 * signed(),
            angle: 2.2 * signed(),
            brow_depth: 2.4 * signed(),
            brow_lift: 2.8 * signed(),
            orbit: 2.1 * signed(),
            hollow: 3.0 * signed(),
            malar: 2.4 * signed(),
        }
    }

    // Reinforce the fitted head's own dimensions. Independent noise alone
    // can shorten the longest nose or round off the most angular jaw.
    // All landmarks are measured in the 68 mm interocular frame.
    fn fitted(mut self, mesh: &Mesh, frame: FaceFrame) -> Self {
        let mut tip = 0_f32;
        let mut chin = 0_f32;
        let mut projection = 0_f32;
        let mut chin_width = 0_f32;
        let mut cheek_width = 0_f32;
        for (v, e) in mesh.tier.vertices.iter().zip(&mesh.extra) {
            if e.attrs[3] != 0x11 {
                continue;
            }
            let p = frame.mm(v.pos);
            let x = p.x.abs();
            let h = -p.y;
            if x < 12. && (22.0..50.).contains(&h) {
                tip = tip.max(p.z);
            }
            if x < 12. && p.z > 5. {
                chin = chin.max(h);
            }
            if x < 10. && (99.0..117.).contains(&h) {
                projection = projection.max(p.z);
            }
            if p.z > 5. && (116.0..123.).contains(&h) {
                chin_width = chin_width.max(x);
            }
            if p.z > -46. && (25.0..42.).contains(&h) {
                cheek_width = cheek_width.max(x);
            }
        }
        // Limit the contribution of each sample, including on an outlier.
        self.tip = (self.tip + 0.34 * (tip - 51.)).clamp(-3.9, 3.9);
        self.chin = (self.chin + 0.5 * (chin - 129.)).clamp(-3.8, 3.8);
        self.projection = (self.projection + 0.5 * (projection - 27.)).clamp(-3.4, 3.4);
        self.chin_width = (self.chin_width + 0.7 * (chin_width - 30.)).clamp(-3.6, 3.6);
        self.cheek_width = (self.cheek_width + 0.8 * (cheek_width - 78.)).clamp(-3.6, 3.6);
        self
    }

    fn offset(self, p: Vec3) -> Vec3 {
        use envelope::ease;
        let x = p.x.abs();
        let h = -p.y;
        if h < -10. {
            // Move the brow and skin together. Leave the forehead centre
            // clear for the scalp fit, and the lid and lash roots untouched.
            let ridge = ease((-h - 10.) / 8.)
                * ease((46. + h) / 20.)
                * ease((x - 22.) / 10.)
                * ease((65. - x) / 13.)
                * ease((p.z + 6.) / 12.);
            let arch = ease((x - 16.) / 21.);
            return Vec3::new(0., self.brow_lift * (arch - 0.25), self.brow_depth) * ridge;
        }
        if !(10.0..148.).contains(&h) || p.z <= -63. {
            return Vec3::ZERO;
        }
        let window = |s: f32, start: f32, peak: f32, end: f32| {
            ease((s - start) / (peak - start)) * ease((end - s) / (end - peak))
        };
        let side = p.x.signum();
        let jaw = window(h, 32., 86., 144.) * ease((x - 30.) / 24.) * ease((p.z + 63.) / 37.);
        let corner = window(h, 63., 95., 131.) * window(x, 34., 58., 79.) * ease((p.z + 53.) / 28.);
        let chin = window(h, 89., 118., 147.) * ease((p.z + 19.) / 30.) * ease((54. - x) / 26.);
        let arch = window(h, 17., 34., 75.) * window(x, 30., 48., 78.) * ease((p.z + 28.) / 37.);
        let cheek = window(h, 17., 36., 82.) * ease((x - 35.) / 28.) * ease((p.z + 58.) / 21.);
        let orbit = ease((h - 10.) / 8.)
            * ease((39. - h) / 21.)
            * ease((x - 18.) / 12.)
            * ease((61. - x) / 16.)
            * ease((p.z + 5.) / 13.);
        let hollow = window(h, 26., 55., 86.) * window(x, 30., 47., 70.) * ease((p.z + 27.) / 28.);
        let bridge = window(h, 10., 29., 50.) * ease((19. - x) / 11.) * ease((p.z - 16.) / 18.);
        let tip = window(h, 13., 39., 60.) * ease((24. - x) / 16.) * ease((p.z - 19.) / 16.);
        let wing = window(h, 20., 43., 60.) * window(x, 3., 17., 28.) * ease((p.z - 17.) / 10.);
        let ridge = window(h, 54., 60., 66.) * window(x, 1., 6., 11.) * ease((p.z - 21.) / 10.);
        // A prominent cheekbone projects forward and sits higher. The
        // hollow below it can vary independently with soft tissue volume.
        let malar = self.malar * arch;
        Vec3::new(
            side * (self.jaw * jaw
                + self.angle * corner
                + self.cheek_width * cheek
                + self.alae * wing)
                + self.chin_width * (p.x / 26.) * chin
                + self.bridge * (p.x / 10.) * bridge
                + self.asymmetry * tip,
            -self.chin * chin + self.rotation * tip - self.angle * corner + 0.5 * malar,
            self.tip * tip + self.cheek * arch + self.projection * chin + self.philtrum * ridge
                + self.orbit * orbit + self.hollow * hollow + malar,
        )
        .clamp_length_max(5.8)
    }
}

pub(super) fn fit(mesh: &mut Mesh, hero: &Hero, key: &FaceKey, seed: u64) {
    let Some(frame) = FaceFrame::new(hero, Vec3::ZERO) else {
        return;
    };
    let shape = Proportions::new(seed, key).fitted(mesh, frame);
    displace(mesh, frame, |p| shape.offset(p));
}

/// An optional fitted rest shape. Keep the source face landmarks and all
/// contact surfaces. Measured neck vertices and mouth stay outside the field.
pub(super) fn soften(mesh: &mut Mesh, hero: &Hero, head_offset: Vec3, amount: f32) {
    let Some(frame) = FaceFrame::new(hero, head_offset) else {
        return;
    };
    displace(mesh, frame, |p| soft_offset(p) * amount);
}

fn soft_offset(p: Vec3) -> Vec3 {
    use envelope::ease;
    let shape = Proportions {
        jaw: -4.1,
        chin: -2.4,
        cheek: 2.3,
        projection: -1.4,
        chin_width: -1.6,
        ..Default::default()
    };
    let h = -p.y;
    let neck = ease((131. - h) / 14.);
    let mouth = ease((p.x.abs() - 34.) / 18.).max(ease((h - 94.) / 17.));
    shape.offset(p) * (neck * mouth)
}

fn displace(mesh: &mut Mesh, frame: FaceFrame, offset: impl Fn(Vec3) -> Vec3) {
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        // Before head-page remapping the brow is 2 and the lash is 3.
        if e.attrs[3] != 0x11 && !matches!(e.attrs, [2, _, _, 0x87]) {
            continue;
        }
        let p = frame.mm(v.pos);
        let delta = offset(p);
        if delta == Vec3::ZERO {
            continue;
        }
        v.pos = (Vec3::from(v.pos) + delta * (0.001 * frame.scale)).to_array();
        lo = lo.min(Vec3::from(v.pos));
        hi = hi.max(Vec3::from(v.pos));
        let gradient = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| axis + 0.5 * (offset(p + axis) - offset(p - axis)));
        envelope::transport(v, e, gradient);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_soft_shape_preserves_contacts_and_changes_the_cheek_and_jaw() {
        for p in [
            Vec3::new(34., -9., 14.),
            Vec3::new(34., 17., 20.),
            Vec3::new(17., -40., 35.),
            Vec3::new(28., -78., 23.),
            Vec3::new(12., -92., 24.),
            Vec3::new(35., -132., -44.),
        ] {
            assert_eq!(soft_offset(p), Vec3::ZERO);
        }
        let cheek = soft_offset(Vec3::new(48., -34., 12.));
        let jaw = soft_offset(Vec3::new(-63., -86., -24.));
        let chin = soft_offset(Vec3::new(10., -118., 23.));
        assert!(cheek.z > 2. && jaw.x > 3. && chin.y > 2.);
        assert!(chin.x < 0. && chin.z < 0.);
    }

    fn hero() -> Hero {
        Hero {
            male: false,
            head_center: [0.; 4],
            eyes: [[0.034, 0., 0., 0.0146], [-0.034, 0., 0., 0.0146]],
            iris: 0,
            hair_rgb: [0.; 3],
            melanin: 0,
            res: 1024,
            body_res: 0,
        }
    }

    #[test]
    fn measured_profiles_preserve_and_enlarge_source_differences() {
        use crate::{AgentVertex, HeroVertexExtra, people::CookedTier};

        let hero = hero();
        let key = FaceKey {
            generator: "g".into(),
            seed: 42,
            identity: 3,
        };
        let measure = |sign: f32| {
            let samples = [
                Vec3::new(0., -39., 51. + sign * 4.),
                Vec3::new(0., -129. - sign * 2., 11.),
                Vec3::new(0., -108., 27. + sign * 2.),
                Vec3::new(30. + sign, -118., 12.),
                Vec3::new(79. + sign, -36., -39.),
                Vec3::new(4., -76., 33.),
                Vec3::new(34., -4., 14.),
                Vec3::new(60., -157., -54.),
            ];
            let mut mesh = Mesh {
                tier: CookedTier {
                    vertices: samples
                        .map(|p| AgentVertex {
                            pos: (p * 0.001).to_array(),
                            normal: [0, 0, 127, 0],
                            ..Default::default()
                        })
                        .to_vec(),
                    ..Default::default()
                },
                extra: vec![
                    HeroVertexExtra {
                        attrs: [150, 0, 0, 0x11],
                        tangent: [127, 0, 0, 127],
                        ..Default::default()
                    };
                    samples.len()
                ],
                morphs: Default::default(),
            };
            let rest = mesh.tier.vertices.clone();
            fit(&mut mesh, &hero, &key, 42);
            assert_eq!(mesh.tier.vertices[5..], rest[5..]);
            let displacement =
                |i: usize| Vec3::from(mesh.tier.vertices[i].pos) - Vec3::from(rest[i].pos);
            [
                displacement(0).z,
                -displacement(1).y,
                displacement(2).z,
                displacement(3).x,
                displacement(4).x,
            ]
        };
        let narrow = measure(-1.);
        let broad = measure(1.);
        for (a, b) in narrow.into_iter().zip(broad) {
            assert!(b > a);
        }
    }

    #[test]
    fn brow_roots_follow_skin_but_lashes_and_globes_stay_fixed() {
        use crate::{AgentVertex, HeroVertexExtra};

        let frame = FaceFrame::new(&hero(), Vec3::ZERO).unwrap();
        let vertex = AgentVertex {
            pos: [0.034, 0.021, 0.020],
            normal: [0, 0, 127, 0],
            ..Default::default()
        };
        let mut mesh = Mesh {
            tier: crate::people::CookedTier {
                vertices: vec![vertex; 4],
                ..Default::default()
            },
            extra: [[150, 0, 0, 0x11], [2, 0, 0, 0x87], [3, 0, 0, 0x87], [0, 0, 0, 4]]
                .map(|attrs| HeroVertexExtra {
                    attrs,
                    tangent: [127, 0, 0, 127],
                    ..Default::default()
                })
                .to_vec(),
            morphs: Default::default(),
        };
        let shape = Proportions {
            brow_lift: 2.,
            brow_depth: 1.,
            ..Default::default()
        };
        displace(&mut mesh, frame, |p| shape.offset(p));
        let vertices = &mesh.tier.vertices;
        assert_ne!(vertices[0].pos, vertex.pos);
        assert_eq!(vertices[0], vertices[1]);
        assert_eq!(vertices[2..], [vertex; 2]);
    }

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
