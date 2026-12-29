//! Model and illumination share the measured station and the underside of each
//! housing. USGS 3DEP source and extraction method accompany the inventory.
//! PNNL-21894 (2012), fig. 1.0 and appendices D/E, identify the amber lens.
use super::{ALL, Ctx, Frame, MeshArrays, NO_BOTTOM, Plan, Rgb, num, srgb_hex};
use std::sync::OnceLock;

// PNNL-21894 §5 p. 5.5 gives the metal casting outside dimensions.
// The District detail in appendix C gives the depth and flange of the
// formed acrylic. Appendix D gives the exposed optical aperture.
const INCH: f64 = 0.0254;
const CAST_ALONG: f64 = 26. * INCH;
const CAST_ACROSS: f64 = 39. * INCH;
const CAST_DEPTH: f64 = 12. * INCH;
const LENS_DEPTH: f64 = 5.75 * INCH;
const LENS_FLANGE: f64 = 24.625 * INCH;
const LENS_ALONG: f64 = 24. * INCH;
const LENS_ACROSS: f64 = 22.5 * INCH;
const BEVEL: f64 = 0.25 * INCH;
// Proportions of the two returns in PNNL-21894 figure 1.0. The 39-inch
// enclosure in the same photograph provides the scale. The upper return
// is the highest part picked by the airborne survey.
const CROWN_TO_CASE: f64 = CAST_ACROSS * (32. / 187.);
const ARM_DEPTH: f64 = CAST_ACROSS * (19. / 187.);

/// Mean upward and downward flux of the two existing amber enclosures under
/// absolute photometry (PNNL-21894, tables D.5 and E.5, lumens).
const FLUX_DOWN: f64 = (18852.14 + 16659.07) / 2.;
const FLUX_UP: f64 = (508.71 + 1148.04) / 2.;

fn emitting_areas() -> (f64, f64, f64) {
    let bottom = LENS_ALONG * LENS_ACROSS;
    let side = 2. * (LENS_ALONG + LENS_ACROSS) * (LENS_DEPTH - BEVEL)
        + (LENS_ALONG + LENS_FLANGE) * BEVEL.hypot((LENS_FLANGE - LENS_ACROSS) / 2.)
        + (LENS_ACROSS + LENS_FLANGE) * BEVEL.hypot((LENS_FLANGE - LENS_ALONG) / 2.);
    // Project each diffuse emitting face into the lower and upper
    // hemispheres. The shallow bevel faces partly toward the lane below.
    let bevel_projection = LENS_FLANGE * LENS_FLANGE - bottom;
    (
        bottom,
        (side + bevel_projection) / 2.,
        (side - bevel_projection) / 2.,
    )
}

/// Emitting luminance in cd/m² on the visible bottom and side of the lens.
/// The measured hemispheric fluxes constrain both values (PNNL-21894: ~11,000
/// cd/m² bottom face and ~1,000 cd/m² bevel/side walls), also feeding the
/// landmark surface shader's subtle night HDR bloom.
pub fn amber_lens_luminance() -> [f64; 2] {
    let (bottom, side_down, side_up) = emitting_areas();
    let side = FLUX_UP / (std::f64::consts::PI * side_up);
    [
        (FLUX_DOWN / std::f64::consts::PI - side_down * side) / bottom,
        side,
    ]
}

/// Average forward plus backward flux for each downward zone of the two
/// tested amber shoeboxes. PNNL-21894, D.6 and E.6, September 2012.
/// The published zone totals are rounded to the nearest lumen.
const DOWN_ZONES: [(f64, f64); 4] = [
    (30., (1471. + 1414. + 1389. + 1514.) / 2.),
    (60., (5310. + 4436. + 3775. + 5319.) / 2.),
    (80., (3882. + 2185. + 1683. + 2329.) / 2.),
    (90., (77. + 78. + 299. + 351.) / 2.),
];

/// Lower cosine boundary, mean candela, and the two boundary intensities.
/// A cubic cumulative-flux curve gives continuous candela and integrates
/// back to the measured lumens in each solid-angle interval.
pub fn amber_downward_zones() -> [[f64; 4]; 4] {
    let mut upper = 1.;
    let means = DOWN_ZONES.map(|(angle, flux)| {
        let lower = angle.to_radians().cos();
        let cd = flux / (std::f64::consts::TAU * (upper - lower));
        upper = lower;
        cd
    });
    let boundary = |a, b| 2. * a * b / (a + b);
    std::array::from_fn(|i| {
        let mean = means[i];
        let start = boundary(means[i.saturating_sub(1)], mean);
        let end = boundary(mean, means[(i + 1).min(3)]);
        [DOWN_ZONES[i].0.to_radians().cos(), mean, start, end]
    })
}

/// Along and across the bottom, straight side height, flange and bevel rise.
pub fn amber_aperture() -> [f64; 5] {
    [LENS_ALONG, LENS_ACROSS, LENS_DEPTH - BEVEL, LENS_FLANGE, BEVEL]
}

pub fn zonal_lens() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| emitting_lenses()
        && std::env::args().any(|a| a == "--golden-gate-lens-angles")
        && !std::env::args().any(|a| a == "--no-golden-gate-lens-angles"))
}

pub(super) fn measured_housings() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::args().any(|a| a == "--golden-gate-lamp-housings")
            && !std::env::args().any(|a| a == "--no-golden-gate-lamp-housings")
    })
}

pub fn emitting_lenses() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::surveyed_surfaces()
            && measured_housings()
            && std::env::args().any(|a| a == "--golden-gate-lens-light")
            && !std::env::args().any(|a| a == "--no-golden-gate-lens-light")
    })
}

pub(super) fn formed_arms() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args().any(|a| a == "--golden-gate-lamp-arms")
            && !std::env::args().any(|a| a == "--no-golden-gate-lamp-arms")
    })
}

pub(super) fn distant_standards_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::suspension::distant_bridge_decks()
            && super::surveyed_surfaces()
            && std::env::args().any(|a| a == "--golden-gate-distant-lamps")
            && !std::env::args().any(|a| a == "--no-golden-gate-distant-lamps")
    })
}

pub(crate) struct Lamp {
    pub station: f64,
    pole: f64,
    pub head: f64,
    pub crown: f64,
    pub tall: bool,
    measured_housing: bool,
    formed_arms: bool,
}

impl Lamp {
    fn case_top(&self) -> f64 {
        self.crown - if self.formed_arms { CROWN_TO_CASE } else { 0. }
    }

    /// Put the light at the emitting face under the surveyed crown.
    pub fn lens_height(&self) -> f64 {
        self.case_top()
            - if self.measured_housing {
                CAST_DEPTH + LENS_DEPTH
            } else if self.tall {
                0.20
            } else {
                0.30
            }
    }

    /// Sweep a rectangular steel band along the two bends. The ends turn
    /// back onto the casting. Shared cross-sections and tangent normals
    /// keep the curved faces continuous even seen against the sky.
    fn mounting(&self, frame: &Frame, deck: f64, curb: f64, mesh: &mut MeshArrays, colour: Rgb) {
        let side = (self.head - self.pole).signum();
        let case_back = (self.head - self.pole).abs() - CAST_ACROSS + LENS_FLANGE / 2.;
        let brace = case_back - CAST_ACROSS * (12. / 187.);
        let upper = self.crown - ARM_DEPTH / 2.;
        let lower = self.case_top() - CAST_DEPTH - ARM_DEPTH * 0.85;
        let foot = lower - brace;
        mesh.beam(
            frame.P(self.station, self.pole, deck + curb + 0.4),
            frame.P(self.station, self.pole, deck + foot),
            0.23,
            0.23,
            colour,
        );
        let band = ARM_DEPTH / 2.;
        let [ax, az] = frame.axis;
        let [cx, cz] = frame.across.map(|v| v * side);
        for (height, end_x, return_sign) in [
            (upper, case_back + CAST_ACROSS * (63. / 187.), -1.),
            (lower, case_back + CAST_ACROSS * (39. / 187.), 1.),
        ] {
            let mut previous: Option<[[u32; 2]; 4]> = None;
            let mut section = |x: f64, y: f64, dx: f64, dy: f64| {
                let len = dx.hypot(dy);
                let (nx, ny) = (-dy / len, dx / len);
                let along = [ax, 0., az];
                let bend = [nx * cx, ny, nx * cz];
                let mut faces = [[0u32; 2]; 4];
                let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)];
                for face in 0..4 {
                    let normal = match face {
                        0 => bend.map(|n| -n),
                        1 => along,
                        2 => bend,
                        _ => along.map(|n| -n),
                    };
                    for (v, corner) in [face, (face + 1) % 4].into_iter().enumerate() {
                        let (u, v_bend) = corners[corner];
                        let p = frame.P(
                            self.station + band * u,
                            self.pole + side * (x + band * v_bend * nx),
                            deck + y + band * v_bend * ny,
                        );
                        faces[face][v] = mesh.vertex(p, normal, colour);
                    }
                }
                if let Some(last) = previous {
                    for (a, b) in last.into_iter().zip(faces) {
                        if side > 0. {
                            mesh.tri_idx(a[0], a[1], b[1]);
                            mesh.tri_idx(a[0], b[1], b[0]);
                        } else {
                            mesh.tri_idx(a[0], b[1], a[1]);
                            mesh.tri_idx(a[0], b[0], b[1]);
                        }
                    }
                }
                previous = Some(faces);
            };
            // Two concentric-looking sweeps merge into the upright at the
            // same footing. Each radius follows its own horizontal return.
            for k in 0..=10 {
                let t = std::f64::consts::FRAC_PI_2 * k as f64 / 10.;
                let (sn, cs) = t.sin_cos();
                section(
                    brace * (1. - cs),
                    foot + (height - foot) * sn,
                    brace * sn,
                    (height - foot) * cs,
                );
            }
            let contact = if return_sign < 0. {
                self.case_top()
            } else {
                self.case_top() - CAST_DEPTH
            };
            let radius = (height - contact).abs();
            for k in 0..=5 {
                let t = std::f64::consts::FRAC_PI_2 * k as f64 / 5.;
                let (sn, cs) = t.sin_cos();
                section(
                    end_x - radius + radius * sn,
                    height + return_sign * radius * (1. - cs),
                    cs,
                    return_sign * sn,
                );
            }
        }
        let [x, z] = frame.point(self.station, self.pole + side * brace);
        mesh.box_(
            x,
            z,
            deck + lower,
            deck + upper,
            band,
            band,
            frame.yaw,
            colour,
            NO_BOTTOM,
        );
    }

    fn mesh(&self, frame: &Frame, deck: f64, curb: f64, steel: &mut MeshArrays, colour: Rgb) {
        let at = |s, y| frame.P(self.station, s, deck + y);
        let [x, foot, z] = at(self.pole, curb);
        let reach = self.head - self.pole;
        // Shared casting profile fitted to the isolated main-span standards.
        // The taller south approach has a longer swept arm and a shallow lens.
        let arm = |portion, below| at(self.pole + reach * portion, self.crown - below);
        steel.box_(
            x,
            z,
            foot,
            foot + 0.40,
            0.22,
            0.22,
            frame.yaw,
            colour,
            NO_BOTTOM,
        );
        let toward = reach.signum();
        if self.formed_arms {
            self.mounting(frame, deck, curb, steel, colour);
        } else {
            steel.beam(at(self.pole, curb + 0.4), arm(0., 1.05), 0.23, 0.23, colour);
            let bend = [
                arm(0., 1.05),
                arm(0.06, 0.82),
                arm(0.19, 0.59),
                arm(0.39, 0.38),
                arm(0.64, 0.22),
                arm(1., 0.16),
            ];
            for pair in bend.windows(2) {
                steel.beam(pair[0], pair[1], 0.19, 0.19, colour);
            }
            // Figure 1.0 shows a second, upper curved finger and a backplate.
            // The laboratory measured the luminous opening at 24 by 22.5 inches.
            if !self.tall {
                let high = [
                    arm(0., 1.05),
                    arm(0.07, 0.64),
                    arm(0.23, 0.32),
                    arm(0.42, 0.13),
                    arm(0.61, 0.08),
                    arm(0.72, 0.08),
                ];
                for pair in high.windows(2) {
                    steel.beam(pair[0], pair[1], 0.13, 0.13, colour);
                }
                steel.beam(arm(0.62, 0.08), arm(0.62, 0.32), 0.13, 0.13, colour);
            }
        }
        if self.measured_housing {
            // The service compartment lies behind the optical opening,
            // toward the pole (PNNL figure 1.0). The forward flange and
            // casting edges meet at the street-facing nose.
            let back = toward * (CAST_ACROSS - LENS_FLANGE) * 0.5;
            let [hx, hz] = frame.point(self.station, self.head - back);
            let rim_y = self.case_top() - CAST_DEPTH;
            steel.box_(
                hx,
                hz,
                deck + rim_y,
                deck + self.case_top(),
                CAST_ALONG / 2.,
                CAST_ACROSS / 2.,
                frame.yaw,
                colour,
                ALL,
            );
            let ring = |along, across, y| {
                [(-1., -1.), (-1., 1.), (1., 1.), (1., -1.)].map(|(c, s)| {
                    frame.P(
                        self.station + c * along / 2.,
                        self.head + s * across / 2.,
                        deck + y,
                    )
                })
            };
            let lower = ring(LENS_ALONG, LENS_ACROSS, self.lens_height());
            let shoulder = ring(LENS_ALONG, LENS_ACROSS, rim_y - BEVEL);
            let flange = ring(LENS_FLANGE, LENS_FLANGE, rim_y);
            let amber = srgb_hex(0xc2a146);
            let first_lens_vertex = steel.vertex_count();
            steel.hexahedron(lower, shoulder, amber, super::NO_TOP);
            steel.hexahedron(
                shoulder,
                flange,
                amber,
                crate::geometry::Faces {
                    top: false,
                    bottom: false,
                },
            );
            steel
                .lens_quads
                .extend((first_lens_vertex..steel.vertex_count()).step_by(4));
            return;
        }
        let cabinet_offset = if self.tall { 0. } else { 0.18 * toward };
        let [hx, cabinet, hz] = at(self.head - cabinet_offset, 0.);
        let (along, across) = if self.tall {
            (0.26, 0.42)
        } else {
            (0.33, 0.50)
        };
        let lens = self.lens_height();
        let rim = lens + if self.tall { 0.05 } else { 0.12 };
        steel.box_(
            hx,
            hz,
            cabinet + rim,
            cabinet + self.crown,
            along,
            across,
            frame.yaw,
            colour,
            ALL,
        );
        // Taper the side walls of the enclosure to the luminous underside.
        let (lens_along, lens_across) = if self.tall {
            (along * 0.94, across * 0.94)
        } else {
            (24. * 0.0254 / 2., 22.5 * 0.0254 / 2.)
        };
        let lens_ring = |size: f64, y| {
            [(-1., -1.), (-1., 1.), (1., 1.), (1., -1.)].map(|(c, s)| {
                frame.P(
                    self.station + c * lens_along * size,
                    self.head + s * lens_across * size,
                    deck + y,
                )
            })
        };
        let glass = if self.tall {
            srgb_hex(0xb9b7a6)
        } else {
            srgb_hex(0xc2a146)
        };
        let first_lens_vertex = steel.vertex_count();
        steel.hexahedron(lens_ring(0.98, lens), lens_ring(1., rim), glass, ALL);
        steel
            .lens_quads
            .extend((first_lens_vertex..steel.vertex_count()).step_by(4));
    }

    // The far mesh keeps the surveyed pole and crown. A single arm carries
    // the silhouette of the two finger bends and the lens and case share a box.
    fn silhouette(&self, frame: &Frame, deck: f64, curb: f64, far: &mut MeshArrays, colour: Rgb) {
        let point = |s, y| frame.P(self.station, s, deck + y);
        let reach = self.head - self.pole;
        let top = self.case_top();
        let elbow = point(self.pole, top - 1.05);
        let shoulder = point(self.pole + reach * 0.4, self.crown - 0.10);
        far.beam(point(self.pole, curb), elbow, 0.23, 0.23, colour);
        far.beam(elbow, shoulder, 0.19, 0.19, colour);
        far.beam(shoulder, point(self.head, top - 0.10), 0.19, 0.19, colour);
        let (half_along, half_across, back) = if self.measured_housing {
            (CAST_ALONG / 2., CAST_ACROSS / 2., (CAST_ACROSS - LENS_FLANGE) / 2.)
        } else if self.tall {
            (0.26, 0.42, 0.)
        } else {
            (0.33, 0.50, 0.18)
        };
        let [x, _, z] = point(self.head - reach.signum() * back, top);
        far.box_(x, z, deck + self.lens_height(), deck + top, half_along, half_across, frame.yaw, colour, ALL);
    }
}

pub(crate) fn fixtures(p: &Plan, width: f64) -> impl Iterator<Item = Lamp> + use<> {
    static RECORDS: OnceLock<Vec<(f64, i8, f64, u8)>> = OnceLock::new();
    let records = RECORDS.get_or_init(|| {
        serde_json::from_str(eo_data::tables::text("eo-landmarks/data/golden-gate-lamps.json").expect("Golden Gate lamp survey"))
            .expect("Golden Gate lamp survey")
    });
    let scale = eo_data::groundscale::scale();
    let (south, north) = (p.c_south, p.c_north);
    records.iter().filter_map(move |&(c, side, crown, kind)| {
        let station = c * scale;
        if station < south || station > north {
            return None;
        }
        // Half the measured shaft-to-shaft width in the straight main span.
        // Centre it on the game's two carriageways through the approach curves.
        let pole = f64::from(side) * width * (12.84 / 27.432);
        let reach = if kind == 1 { 2.52 } else { 1.55 };
        Some(Lamp {
            station,
            pole,
            head: pole - f64::from(side) * reach,
            crown,
            tall: kind == 1,
            measured_housing: kind == 0 && measured_housings(),
            formed_arms: kind == 0 && measured_housings() && formed_arms(),
        })
    })
}

impl Ctx<'_> {
    pub(super) fn measured_standards(&self, steel: &mut MeshArrays, far: &mut MeshArrays) {
        // The survey measures each crown above the median deck return at
        // that station. Only the base follows the crossfall at its own pole.
        let level = Frame { crossfall: None, ..*self.frame };
        let distant = distant_standards_enabled();
        for lamp in fixtures(self.plan, num(self.d, "widthM")) {
            let deck = self.plan.deck_top(lamp.station);
            let curb = num(self.d, "curbM") + self.plan.crossfall(lamp.station, lamp.pole);
            lamp.mesh(&level, deck, curb, steel, self.k.orange);
            // Near and far steel are mutually exclusive. The sky gather has
            // one light per surveyed fixture and is independent of this mesh.
            if distant {
                lamp.silhouette(&level, deck, curb, far, self.k.orange);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn amber_zones_reproduce_the_two_measured_lenses() {
        let mut upper = 1.;
        let mut prior = None;
        for ([lower, mean, start, end], (_, flux)) in amber_downward_zones().into_iter().zip(DOWN_ZONES) {
            let intensity = |t: f64| 6. * t * (1. - t) * mean
                + (1. - 4. * t + 3. * t * t) * start + t * (3. * t - 2.) * end;
            if let Some(last) = prior { assert_eq!(last, start); }
            let integral = (intensity(0.) + 4. * intensity(0.5) + intensity(1.)) / 6.;
            assert!((std::f64::consts::TAU * (upper - lower) * integral - flux).abs() < 1e-8);
            assert!((0..=100).all(|i| intensity(f64::from(i) / 100.) >= 0.));
            upper = lower;
            prior = Some(end);
        }
    }
    #[test]
    fn amber_lens_faces_conserve_the_measured_hemispheric_flux() {
        let [base, side] = amber_lens_luminance();
        let (a, b, c) = emitting_areas();
        assert!(base > side && side > 0.);
        assert!(((base * a + side * b) * std::f64::consts::PI - FLUX_DOWN).abs() < 1e-7);
        assert!((side * c * std::f64::consts::PI - FLUX_UP).abs() < 1e-7);
    }

    #[test]
    fn main_span_casting_and_emitter_share_the_district_section() {
        let lamp = Lamp {
            station: 0.,
            pole: 3.,
            head: 1.,
            crown: 8.,
            tall: false,
            measured_housing: true,
            formed_arms: false,
        };
        let mut mesh = MeshArrays::new("District light");
        let frame = Frame::new([0., 0.], [1., 0.]);
        lamp.mesh(&frame, 0., 0., &mut mesh, [0.5; 3]);
        let face = |y: f64| {
            mesh.positions
                .chunks_exact(3)
                .filter(|v| (v[1] - y).abs() < 1e-8)
                .fold(
                    [
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                    ],
                    |b, v| {
                        [
                            b[0].min(v[0]),
                            b[1].max(v[0]),
                            b[2].min(v[2]),
                            b[3].max(v[2]),
                        ]
                    },
                )
        };
        let top = face(lamp.crown);
        let bottom = face(lamp.lens_height());
        assert!(
            (top[1] - top[0] - CAST_ALONG).abs() < 1e-8
                && (top[3] - top[2] - CAST_ACROSS).abs() < 1e-8
        );
        assert!(
            (bottom[1] - bottom[0] - LENS_ALONG).abs() < 1e-8
                && (bottom[3] - bottom[2] - LENS_ACROSS).abs() < 1e-8
        );
        assert!((bottom[2] + bottom[3] - 2. * lamp.head).abs() < 1e-8);
        assert!((lamp.crown - lamp.lens_height() - (12. + 5.75) * INCH).abs() < 1e-8);
        for sign in [-1., 1.] {
            let formed = Lamp {
                pole: sign * 3.,
                head: sign * 1.,
                formed_arms: true,
                ..lamp
            };
            let mut bent = MeshArrays::new("formed lamp mounting");
            formed.mesh(&frame, 0., 0., &mut bent, [0.5; 3]);
            assert!((bent.max_y - formed.crown).abs() < 1e-8);
            assert!(
                (formed.case_top() - formed.lens_height() - CAST_DEPTH - LENS_DEPTH).abs() < 1e-8
            );
            assert!(bent.lens_quads.iter().any(|&first| {
                let y = &bent.positions[first as usize * 3..][..12];
                y.chunks_exact(3)
                    .all(|p| (p[1] - formed.lens_height()).abs() < 1e-8)
            }));
        }
    }

    #[test]
    fn measured_luminaires_fit_the_mapped_deck_and_share_the_drawn_lens() {
        let js = crate::LandmarksJs::get();
        let gate = super::super::data(js);
        let site = super::super::Site::new(&gate);
        let p = super::super::plan(js, &site, &|_, _| 0.);
        let width = num(&gate.dimensions, "widthM");
        let lamps: Vec<_> = fixtures(&p, width).collect();
        assert_eq!(lamps.len(), 122);
        assert_eq!(lamps.iter().filter(|l| l.tall).count(), 9);
        for l in lamps {
            assert!(l.pole.abs() < width / 2. && l.head.abs() < l.pole.abs());
            let mut mesh = MeshArrays::new("surveyed fixture");
            l.mesh(
                &Frame::new([0., 0.], [1., 0.]),
                0.,
                0.2,
                &mut mesh,
                [0.5; 3],
            );
            let face: Vec<_> = mesh
                .positions
                .chunks_exact(3)
                .filter(|v| (v[1] - l.lens_height()).abs() < 1e-8)
                .collect();
            assert!(face.iter().any(|v| v[0] < l.station && v[2] < l.head));
            assert!(face.iter().any(|v| v[0] > l.station && v[2] > l.head));
        }
    }
}
