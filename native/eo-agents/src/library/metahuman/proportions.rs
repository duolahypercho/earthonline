// SPDX-License-Identifier: Apache-2.0
//! Rest dimensions for opt-in resident recipes. The lips share one field
//! across the seal, with the source jaw travel and teeth held fixed.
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
    brow_arch: f32,
    brow_tail: f32,
    brow_width: f32,
    orbit: f32,
    hollow: f32,
    malar: f32,
    mouth_width: f32,
    lip_volume: f32,
    corner_height: f32,
    bow: f32,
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
            mouth_width: 0.060 * signed(),
            lip_volume: 0.12 * signed(),
            corner_height: 1.4 * signed(),
            bow: 0.65 * signed(),
            brow_arch: 2.65 * signed(),
            brow_tail: 1.5 * signed(),
            brow_width: 0.72 + 0.20 * signed(),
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
                * ease((x - 7.) / 11.)
                * ease((70. - x) / 14.)
                * ease((p.z + 8.) / 12.);
            let arch = ease((x - 18.) / 22.) * ease((56. - x) / 16.);
            let tail = ease((x - 38.) / 14.);
            let lift = self.brow_lift * 0.48 + self.brow_arch * arch + self.brow_tail * tail;
            return (Vec3::new(0., lift, self.brow_depth * 0.75) * ridge).clamp_length_max(3.7);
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

/// A common displacement for both sides of the closed mouth. The jaw
/// identifies the two lips even where their rest positions coincide.
#[derive(Clone, Copy, Default)]
struct Mouth {
    center: f32,
    width: f32,
    volume: f32,
    height: f32,
    bow: f32,
}

impl Mouth {
    fn measure(mesh: &Mesh, frame: FaceFrame, shape: Proportions) -> Self {
        use crate::morphs::{AK_JAW_OPEN, unpack_morph_delta};
        // Locate the central seal between the lowest upper-lip vertex and
        // the highest lower-lip vertex in the eye-relative millimetre frame.
        let mut upper = f32::INFINITY;
        let mut lower = f32::NEG_INFINITY;
        for (v, e) in mesh.tier.vertices.iter().zip(&mesh.extra) {
            if e.attrs[3] != 0x11 {
                continue;
            }
            let p = frame.mm(v.pos);
            if p.x.abs() > 1. || p.z < 18. || !(-90.0..-65.).contains(&p.y) {
                continue;
            }
            let Some(h) = mesh.morphs.headers.get(e.morph_vertex as usize) else {
                continue;
            };
            let start = h.delta_offset as usize;
            for &d in &mesh.morphs.deltas[start..start + h.delta_count as usize] {
                if d.shape_and_dx as u16 as usize != AK_JAW_OPEN {
                    continue;
                }
                let jaw = -unpack_morph_delta(d).1.y * (1000. / frame.scale);
                if jaw < 5. {
                    upper = upper.min(p.y);
                } else if jaw > 24. {
                    lower = lower.max(p.y);
                }
            }
        }
        if !upper.is_finite() || !lower.is_finite() || (upper - lower).abs() > 2. {
            return Self::default();
        }
        let width = (shape.mouth_width + 0.011 * shape.jaw).clamp(-0.085, 0.085);
        Self {
            center: (upper + lower) * 0.5,
            width,
            volume: shape.lip_volume,
            height: shape.corner_height,
            bow: shape.bow,
        }
    }

    fn offset(self, p: Vec3) -> Vec3 {
        use envelope::ease;
        let x = p.x.abs();
        let y = p.y - self.center;
        if x >= 53. || !(-28.0..22.).contains(&y) || p.z <= 16. {
            return Vec3::ZERO;
        }
        let lateral = ease((53. - x) / 23.);
        let vertical = ease((22. - y) / 14.) * ease((y + 28.) / 17.);
        let depth = ease((p.z - 16.) / 12.);
        let envelope = lateral * vertical * depth;
        // Keep the central contact patch rigid. Widening starts towards
        // the corners and fullness changes beyond the seal on both lips.
        let corner = ease((x - 14.) / 16.);
        let lip = ease((30. - x) / 15.);
        let volume = self.volume * lip * ease((y.abs() - 2.5) / 6.);
        let bow = ease((x - 1.) / 5.) * ease((15. - x) / 8.) * ease((y - 3.) / 6.);
        Vec3::new(
            self.width * p.x * corner,
            self.height * corner + volume * y + self.bow * bow,
            volume * 6. * ease((p.z - 23.) / 10.),
        ) * envelope
    }
}

pub(super) fn fit(mesh: &mut Mesh, hero: &Hero, key: &FaceKey, seed: u64) -> f32 {
    let Some(frame) = FaceFrame::new(hero, Vec3::ZERO) else {
        return 1.;
    };
    let shape = Proportions::new(seed, key).fitted(mesh, frame);
    let mouth = Mouth::measure(mesh, frame, shape);
    displace(mesh, frame, |p| shape.offset(p), mouth);
    shape.brow_width
}

/// An optional fitted rest shape. Keep the source face landmarks and all
/// contact surfaces. Measured neck vertices and mouth stay outside the field.
pub(super) fn soften(mesh: &mut Mesh, hero: &Hero, head_offset: Vec3, amount: f32) {
    let Some(frame) = FaceFrame::new(hero, head_offset) else {
        return;
    };
    displace(mesh, frame, |p| soft_offset(p) * amount, Mouth::default());
}

/// Measure the fitted skin after the identity recipe. The dimensions are
/// relative to the eye centres in the same 68 mm interocular frame as the rig.
#[derive(Clone, Copy)]
struct Profile {
    frame: f32,
    fat: f32,
    muscle: f32,
    jaw: f32,
    chin: f32,
    tip: f32,
}

impl Profile {
    fn measure(mesh: &Mesh, eyes: FaceFrame, build: crate::humans::Build) -> Self {
        let mut jaw = 0_f32;
        let mut chin = 0_f32;
        let mut tip = 0_f32;
        for (v, e) in mesh.tier.vertices.iter().zip(&mesh.extra) {
            if e.attrs[3] != 0x11 {
                continue;
            }
            let p = eyes.mm(v.pos);
            let x = p.x.abs();
            let h = -p.y;
            if (94.0..100.).contains(&h) && p.z > -48. {
                jaw = jaw.max(x);
            }
            if x < 12. && p.z > 5. {
                chin = chin.max(h);
            }
            if x < 10. && (20.0..54.).contains(&h) {
                tip = tip.max(p.z);
            }
        }
        // The eight source heads span 58 to 66 mm in jaw half-width, 126 to 132 mm
        // from the eyes to the chin and 46 to 60 mm at the nose. Preserve
        // variation within each frame, including the broadest faces.
        let frame = build.frame;
        let change = |sample: f32, mid: f32, span: f32| {
            if sample > 0. {
                (sample - mid).clamp(-span, span)
            } else {
                0.
            }
        };
        Self {
            frame,
            fat: build.fat - 0.3,
            muscle: build.muscle - 0.32,
            jaw: frame * 6.3 + frame.abs() * 0.38 * change(jaw, 60., 9.),
            chin: frame * 5.2 + frame.abs() * 0.36 * change(chin, 128., 8.),
            tip: frame * (1.8 + 0.14 * change(tip, 51., 10.)),
        }
    }

    fn offset(self, p: Vec3) -> Vec3 {
        use envelope::ease;
        let x = p.x.abs();
        let side = p.x.signum();
        let h = -p.y;
        let z = p.z;
        if !(-48.0..148.).contains(&h) || z < -71. || x > 85. {
            return Vec3::ZERO;
        }
        let bell = |v: f32, left: f32, middle: f32, right: f32| {
            ease((v - left) / (middle - left)) * ease((right - v) / (right - middle))
        };
        let lid = ease((x - 11.) / 7.) * ease((59. - x) / 9.) * ease((14. - h.abs()) / 5.);
        let front = ease((z + 9.) / 18.);
        let arch = bell(x, 10., 39., 66.);
        let ridge = bell(h, -46., -22., -8.) * front;
        let brow = Vec3::new(
            side * 0.8 * ridge * arch,
            (1.8 + 2.7 * arch) * ridge * ease((x - 3.) / 16.),
            -3.4 * ridge * ease((66. - x) / 27.),
        );

        // Move the gonial angle and lower cheek together. Let the jaw
        // taper into the chin across the entire mandibular curve.
        let jaw = ease((h - 34.) / 46.)
            * ease((145. - h) / 38.)
            * ease((x - 29.) / 29.)
            * ease((z + 71.) / 42.);
        let angle = bell(h, 51., 96., 136.) * bell(x, 31., 55., 80.) * ease((z + 47.) / 38.);
        let chin = ease((h - 89.) / 30.)
            * ease((148. - h) / 18.)
            * ease((z + 20.) / 30.)
            * ease((55. - x) / 26.);
        let taper = bell(h, 85., 114., 145.) * bell(x, 0., 29., 59.) * ease((z + 18.) / 27.);
        let lower = Vec3::new(
            -side * (self.jaw * jaw + self.frame * 3.1 * taper),
            self.chin * chin + self.frame * 2.1 * angle,
            -self.frame * 2.3 * chin,
        );

        let cheek = bell(h, 11., 38., 86.) * bell(x, 21., 47., 74.) * ease((z + 16.) / 31.);
        let pad = bell(h, 9., 26., 52.) * bell(x, 10., 32., 57.) * ease((z - 1.) / 14.);
        let mass = bell(h, 18., 63., 113.) * ease((x - 28.) / 25.) * ease((z + 39.) / 30.);
        let tissue = Vec3::new(
            side * (1.7 * cheek + 1.2 * pad),
            2.1 * cheek + 0.7 * pad,
            2.7 * cheek + 1.65 * pad,
        );
        let flesh = Vec3::new(
            side * (3.8 * mass + 2.5 * jaw),
            0.3 * cheek,
            3.4 * mass + 2.4 * cheek + pad,
        );
        let muscle = Vec3::new(side * (1.4 * jaw + 2.3 * angle), -angle, -cheek);

        let tip = bell(h, 11., 42., 62.) * ease((26. - x) / 17.) * ease((z - 16.) / 19.);
        let wing = bell(h, 19., 43., 63.) * bell(x, 2., 17., 30.) * ease((z - 15.) / 11.);
        let bridge = bell(h, -5., 25., 48.) * bell(x, 0., 9., 18.) * ease((z - 13.) / 10.);
        let nasal = Vec3::new(
            -side * (1.6 * wing + 0.9 * bridge) * self.frame,
            2.05 * tip * self.frame,
            -0.95 * bridge * self.frame - self.tip * tip,
        );

        let seam = p.y + 76.5 + 3. * ease((x - 8.) / 22.);
        let seal = ease((seam.abs() - 4.5) / 12.).max(ease((x - 29.) / 20.));
        let delta =
            lower + nasal + (brow + tissue) * self.frame + flesh * self.fat + muscle * self.muscle;
        delta * seal * (1. - lid) * ease((85. - x) / 9.) * ease((148. - h) / 13.)
    }
}

pub(super) fn fit_profile(mesh: &mut Mesh, hero: &Hero, offset: Vec3, build: crate::humans::Build) {
    let Some(frame) = FaceFrame::new(hero, offset) else {
        return;
    };
    let profile = Profile::measure(mesh, frame, build);
    let lips = Mouth::measure(
        mesh,
        frame,
        Proportions {
            lip_volume: 0.14 * build.frame,
            bow: 0.60 * build.frame,
            ..Default::default()
        },
    );
    displace(mesh, frame, |p| profile.offset(p), lips);
}

#[cfg(test)]
mod profile_tests {
    use super::*;

    fn sample(frame: f32, fat: f32, muscle: f32) -> Profile {
        Profile {
            frame,
            fat,
            muscle,
            jaw: 6.3 * frame,
            chin: 5.2 * frame,
            tip: 1.8 * frame,
        }
    }

    #[test]
    fn adult_profile_keeps_lids_anchored_and_lips_together() {
        for k in [-1., 0., 1.] {
            for fat in [-0.3, 0.7] {
                for muscle in [-0.32, 0.68] {
                    let at = |x, y, z| sample(k, fat, muscle).offset(Vec3::new(x, y, z));
                    for x in 19..=49 {
                        for y in -9..=7 {
                            assert_eq!(at(x as f32, y as f32, 15.), Vec3::ZERO);
                            assert_eq!(at(-(x as f32), y as f32, 15.), Vec3::ZERO);
                        }
                    }
                    for j in -27..=27 {
                        let x = j as f32;
                        let seam = -76.5 - 3. * envelope::ease((x.abs() - 8.) / 22.);
                        for h in [-3.4, 0., 3.4] {
                            let lip = at(x, seam + h, 27.);
                            assert!(lip.y.abs() < 0.0001 && lip.z.abs() < 0.0001, "{x} {lip:?}");
                        }
                    }
                }
            }
        }
        let at = |k, f, m| sample(k, f, m).offset(Vec3::new(52., -83., 3.));
        assert!((at(-1., 0., 0.) - at(1., 0., 0.)).x > 7.);
        assert!(at(0., 0.7, 0.).x > at(0., 0., 0.68).x);
    }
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

fn displace(mesh: &mut Mesh, frame: FaceFrame, offset: impl Fn(Vec3) -> Vec3, mouth: Mouth) {
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        // Before head-page remapping the brow is 2 and the lash is 3.
        if e.attrs[3] != 0x11 && !matches!(e.attrs, [2, _, _, 0x87]) {
            continue;
        }
        let p = frame.mm(v.pos);
        let lips = mouth.offset(p);
        let delta = offset(p) + lips;
        if delta == Vec3::ZERO {
            continue;
        }
        v.pos = (Vec3::from(v.pos) + delta * (0.001 * frame.scale)).to_array();
        lo = lo.min(Vec3::from(v.pos));
        hi = hi.max(Vec3::from(v.pos));
        let field = |q| offset(q) + mouth.offset(q);
        let gradient = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| axis + 0.5 * (field(p + axis) - field(p - axis)));
        if lips != Vec3::ZERO
            && let Some(h) = mesh.morphs.headers.get(e.morph_vertex as usize)
        {
            let start = h.delta_offset as usize;
            let row = &mut mesh.morphs.deltas[start..start + h.delta_count as usize];
            transport_normals(row, envelope::normal(v), gradient);
        }
        envelope::transport(v, e, gradient);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

// Keep the authored jaw and expression travel in the same frame as the
// teeth. Only the shading vector changes with the fitted skin. Pair
// correctives are residuals, so transport them linearly as well.
fn transport_normals(row: &mut [crate::HeroMorphDelta], normal: Vec3, [dx, dy, dz]: [Vec3; 3]) {
    use crate::morphs::{pack_morph_delta, unpack_morph_delta};
    let cofactor = glam::Mat3::from_cols(dy.cross(dz), dz.cross(dx), dx.cross(dy));
    let scale = (cofactor * normal).length();
    if scale <= 1e-6 {
        return;
    }
    for d in row {
        let (key, dp, dn) = unpack_morph_delta(*d);
        let bent = pack_morph_delta(key, dp, cofactor * dn / scale);
        d.dnx_dny = bent.dnx_dny;
        d.dnz_pad = (d.dnz_pad & 0xffff_0000) | bent.dnz_pad;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_mouth_moves_both_lips_together_and_preserves_jaw_travel() {
        use crate::morphs::{AK_JAW_OPEN, finalize_morphs, pack_morph_delta};
        use crate::{AgentVertex, HeroVertexExtra, people::CookedTier};

        let points = [
            Vec3::new(0., -77., 30.),
            Vec3::new(0., -77., 30.),
            Vec3::new(27., -78., 21.),
            Vec3::new(27., -78., 21.),
            Vec3::new(0., -76., 21.),
        ];
        let rows = [0.001, 0.03, 0.005, 0.022, 0.03].map(|travel| {
            vec![pack_morph_delta(
                AK_JAW_OPEN as u16,
                Vec3::new(0., -travel, -0.002),
                Vec3::new(0.1, 0.2, 0.3),
            )]
        });
        let mut morphs = finalize_morphs(rows.to_vec());
        morphs.deltas[2].dnz_pad |= 0x3c00_0000;
        let mut mesh = Mesh {
            tier: CookedTier {
                vertices: points
                    .map(|p| AgentVertex {
                        pos: (p * 0.001).to_array(),
                        normal: [0, 0, 127, 0],
                        ..Default::default()
                    })
                    .to_vec(),
                ..Default::default()
            },
            extra: morphs
                .vertex_header
                .iter()
                .enumerate()
                .map(|(i, &morph_vertex)| HeroVertexExtra {
                    attrs: [0, 0, 0, if i == 4 { 0x58 } else { 0x11 }],
                    tangent: [127, 0, 0, 127],
                    morph_vertex,
                    ..Default::default()
                })
                .collect(),
            morphs,
        };
        let rest = mesh.tier.vertices.clone();
        let deltas = mesh.morphs.deltas.clone();
        let key = FaceKey {
            generator: "g".into(),
            seed: 42,
            identity: 3,
        };
        let frame = FaceFrame::new(&hero(), Vec3::ZERO).unwrap();
        let shape = Proportions::new(42, &key);
        let mouth = Mouth::measure(&mesh, frame, shape);
        assert_eq!(mouth.offset(Vec3::new(11., -76., 29.)), Vec3::ZERO);
        let lower = mesh.extra[1].morph_vertex;
        mesh.extra[1].morph_vertex = u32::MAX;
        let missing = Mouth::measure(&mesh, frame, shape);
        assert_eq!(missing.offset(points[2]), Vec3::ZERO);
        mesh.extra[1].morph_vertex = lower;
        fit(&mut mesh, &hero(), &key, 42);
        let v = &mesh.tier.vertices;
        assert_eq!(v[0], rest[0]);
        assert_eq!(v[0].pos, v[1].pos);
        assert_eq!(v[2].pos, v[3].pos);
        assert_ne!(v[2].pos, rest[2].pos);
        assert_eq!(v[4], rest[4]);
        for (before, after) in deltas.iter().zip(&mesh.morphs.deltas) {
            assert_eq!(before.shape_and_dx, after.shape_and_dx);
            assert_eq!(before.dy_dz, after.dy_dz);
            assert_eq!(before.dnz_pad >> 16, after.dnz_pad >> 16);
        }
        assert_eq!(deltas[4], mesh.morphs.deltas[4]);
        assert_ne!(deltas[2], mesh.morphs.deltas[2]);
    }

    #[test]
    fn fitted_mouth_preserves_orientation_at_recipe_limits() {
        for sign in [-1., 1.] {
            for volume in [-0.12, 0.12] {
                let mouth = Mouth {
                    center: -77.,
                    width: sign * 0.085,
                    height: -sign * 1.4,
                    volume,
                    bow: sign * 0.65,
                };
                for x in (0..=54).step_by(2) {
                    for y in -29..=23 {
                        for z in [5., 10., 15., 20., 25., 30., 40.] {
                            let p = Vec3::new(x as f32, mouth.center + y as f32, z);
                            let [a, b, c] = [Vec3::X, Vec3::Y, Vec3::Z]
                                .map(|d| d + 0.5 * (mouth.offset(p + d) - mouth.offset(p - d)));
                            assert!(a.cross(b).dot(c) > 0.5);
                        }
                    }
                }
            }
        }
    }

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
        displace(&mut mesh, frame, |p| shape.offset(p), Mouth::default());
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
