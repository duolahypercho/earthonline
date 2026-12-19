use super::*;
use crate::frame::{FrameOptions, footprint_frame};
use eo_data::osm_buildings::Ring;

/// Each plane gives a rise above the common wall datum. Clip each ear to
/// the region where that plane wins, so a ridge can cross a concavity or a
/// courtyard without adding a bridge of roof over it.
#[derive(Clone, Copy)]
struct Plane {
    x: f64,
    z: f64,
    c: f64,
}
impl Plane {
    fn at(self, p: P2) -> f64 {
        self.x * p.x + self.z * p.z + self.c
    }
}

pub(super) struct Roof {
    pub form: RoofForm,
    pub source: &'static str,
    pub rise: f64,
    planes: Vec<Plane>,
}

impl Roof {
    pub fn resolve(site: &Site, frame: &Frame, height: f64) -> Option<Self> {
        let f = &site.feature;
        let (form, rise, axis, offset, source) = if let Some(m) = site.survey {
            let rise = if m.form.is_pitched() {
                (m.ridge_h as f64 - m.eave_h as f64).max(0.)
            } else {
                0.
            };
            (
                m.form,
                rise,
                m.axis_rad as f64,
                m.ridge_offset_m as f64
                    * if site.sf {
                        eo_data::groundscale::scale()
                    } else {
                        1.
                    },
                "lidar",
            )
        } else {
            let (form, source) = match f.tag("roof:shape") {
                "gabled" | "gable" => (RoofForm::Gable, "osm-shape"),
                "hipped" | "hip" => (RoofForm::Hip, "osm-shape"),
                "skillion" | "shed" => (RoofForm::Shed, "osm-shape"),
                "flat" => (RoofForm::Flat, "osm-shape"),
                _ => (RoofForm::Flat, "inferred-flat"),
            };
            let long = frame
                .edges
                .iter()
                .max_by(|a, b| a.length.total_cmp(&b.length))?;
            let mut axis = long.u.z.atan2(long.u.x);
            if f.tag("roof:orientation") == "across" {
                axis += std::f64::consts::FRAC_PI_2;
            }
            if let Ok(degrees) = f.tag("roof:direction").parse::<f64>() {
                axis = degrees.to_radians()
                    - if form == RoofForm::Shed {
                        std::f64::consts::FRAC_PI_2
                    } else {
                        0.
                    };
            }
            let rise = if form.is_pitched() {
                f.metres("roof:height")
                    .unwrap_or((height * 0.2).min(2.5).min((height - 2.2).max(0.)))
            } else {
                0.
            };
            (form, rise, axis, 0., source)
        };
        if !(0.0..=height - 2.2).contains(&rise) || !axis.is_finite() {
            return None;
        }
        let mut planes = vec![];
        if rise > 0. {
            let (s, c) = axis.sin_cos();
            let direction = if form == RoofForm::Shed {
                [c, s]
            } else {
                [-s, c]
            };
            let extent = |[x, z]: [f64; 2]| {
                frame
                    .polygon
                    .iter()
                    .map(|p| x * p.x + z * p.z)
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
                        (lo.min(t), hi.max(t))
                    })
            };
            let (lo, hi) = extent(direction);
            if hi - lo < 1e-5 {
                return None;
            }
            let [x, z] = direction;
            let mut slope = |[dx, dz]: [f64; 2], start: f64, end: f64| {
                let k = rise / (end - start);
                planes.push(Plane {
                    x: dx * k,
                    z: dz * k,
                    c: -start * k,
                });
            };
            if form == RoofForm::Shed {
                slope(direction, hi, lo);
            } else {
                let center = frame.centroid.x * x + frame.centroid.z * z + offset;
                let ridge = if site.survey.is_some() {
                    center
                } else {
                    (lo + hi) * 0.5
                };
                if ridge <= lo + 1e-5 || ridge >= hi - 1e-5 {
                    return None;
                }
                slope(direction, lo, ridge);
                slope(direction, hi, ridge);
                if form == RoofForm::Hip {
                    let (a, b) = extent([c, s]);
                    let run = ((hi - lo) * 0.5).min((b - a) * 0.5);
                    slope([c, s], a, a + run);
                    slope([c, s], b, b - run);
                }
            }
        } else {
            planes.push(Plane {
                x: 0.,
                z: 0.,
                c: 0.,
            });
        }
        Some(Self {
            form,
            rise,
            planes,
            source,
        })
    }

    pub fn apply(&self, plan: &mut Plan, frame: &Frame, holes: &[Ring]) -> Option<()> {
        if self.rise == 0. && holes.is_empty() {
            return Some(());
        }
        let eave = plan.base_y + plan.envelope.wall_top;
        let thickness = plan.envelope.wall_thickness;
        let mut points = frame.polygon.clone();
        let mut starts = vec![];
        let mut edges = frame.edges.clone();
        for ring in holes {
            let hole: Vec<_> = ring.iter().map(|&[x, z]| P2::new(x, z)).collect();
            let inner = footprint_frame(&hole, 0, &FrameOptions::default())?;
            starts.push(points.len() as u32);
            points.extend(inner.polygon);
            for mut edge in inner.edges {
                let b = &mut edge.basis;
                b.origin = [edge.end.x, edge.end.z];
                b.u = b.u.map(|x| -x);
                b.n = b.n.map(|x| -x);
                plan.add_box(
                    b,
                    PartArgs::new(
                        "courtyard-wall",
                        "wall",
                        0.,
                        edge.length,
                        plan.base_y,
                        eave,
                        -thickness,
                        0.,
                    ),
                )?;
                edges.push(edge);
            }
        }
        let mut indices = vec![];
        earcut::Earcut::<f64>::new().earcut(
            points.iter().map(|p| [p.x, p.z]),
            &starts,
            &mut indices,
        );
        if indices.is_empty() {
            return None;
        }
        plan.parts.retain(|p| p.kind != "roof-slab");
        for triangle in indices.chunks_exact(3) {
            for (i, &plane) in self.planes.iter().enumerate() {
                let mut face: Vec<_> = triangle.iter().map(|&k| points[k as usize]).collect();
                for (j, other) in self.planes.iter().enumerate() {
                    if j == i || face.is_empty() {
                        continue;
                    }
                    let old = std::mem::take(&mut face);
                    let mut a = *old.last()?;
                    let delta = |p| other.at(p) - plane.at(p);
                    for b in old {
                        let (da, db) = (delta(a), delta(b));
                        if (da < 0.) != (db < 0.) {
                            let t = da / (da - db);
                            face.push(P2::new(a.x + t * (b.x - a.x), a.z + t * (b.z - a.z)));
                        }
                        if db >= 0. {
                            face.push(b);
                        }
                        a = b;
                    }
                }
                if face.len() < 3 || crate::frame::polygon_signed_area(&face).abs() < 1e-8 {
                    continue;
                }
                plan.add_prism(PartArgs {
                    kind: "roof-slab".into(),
                    slot: "roof".into(),
                    points: face,
                    y0: eave - 0.2,
                    y1: eave,
                    side_faces: Some(false),
                    meta: Some(json!({"roofPlane":[plane.x,plane.z,plane.c]})),
                    ..Default::default()
                })?;
            }
        }
        // Fill only exterior and courtyard ends. Internal triangulation seams
        // have no walls. Use the same intersections as the cap above.
        for e in edges {
            let b = e.basis;
            let p = |s| {
                let (x, z) = b.at(s, 0.);
                P2::new(x, z)
            };
            for (i, plane) in self.planes.iter().enumerate() {
                let (mut lo, mut hi) = (0.0_f64, e.length);
                for (j, other) in self.planes.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let delta = |s| other.at(p(s)) - plane.at(p(s));
                    let (a, d) = (delta(0.), delta(e.length));
                    if a < 0. && d < 0. {
                        hi = 0.;
                        break;
                    }
                    if a < 0. {
                        lo = lo.max(e.length * a / (a - d));
                    }
                    if d < 0. {
                        hi = hi.min(e.length * a / (a - d));
                    }
                }
                if hi - lo < 1e-5 {
                    continue;
                }
                let (a, d) = (plane.at(p(lo)), plane.at(p(hi)));
                let mut profile = vec![[lo, eave], [hi, eave]];
                if d > 1e-5 {
                    profile.push([hi, eave + d]);
                }
                if a > 1e-5 {
                    profile.push([lo, eave + a]);
                }
                if profile.len() > 2 {
                    plan.add_plate(
                        &b,
                        PartArgs {
                            kind: "roof-end".into(),
                            slot: "wall".into(),
                            profile,
                            w0: -thickness,
                            w1: 0.,
                            ..Default::default()
                        },
                    );
                }
            }
        }
        Some(())
    }
}
