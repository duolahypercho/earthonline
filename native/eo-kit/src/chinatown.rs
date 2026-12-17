//! The two bazaars facing each other across California Street at Grant.
//! Corner assignments follow the Chinese Historical Society of America,
//! https://chsa.org/wp-content/uploads/2022/08/CHSA-ChinatownWalkingTourMap.pdf
//! (stops 10 and 11). Footprints are the two corner records in sf-city.
//! Visual references only, no pixels used:
//! https://commons.wikimedia.org/wiki/File:Sing_Fat_Company.jpg
//! https://commons.wikimedia.org/wiki/File:Sing_Chong_Building.jpg
//! The number of roofs, open stages, corner returns and the bell versus
//! pointed cap follow the photographs. Dimensions and paint colours are
//! inferred from their proportions against the upper storeys.

use crate::elevation::{PartArgs, Plan};
use crate::frame::{Basis, Frame, P2};
use crate::js::json;

const SING_FAT: &str = "sf-building-260208816";
const SING_CHONG: &str = "sf-building-260519113";

/// Whether `id` is one of the two pavilion records this module builds its own roof on.
pub(crate) fn is_pavilion_record(id: &str) -> bool {
    id == SING_FAT || id == SING_CHONG
}

/// Keep the roof free of procedural equipment where a pavilion occupies it.
pub(crate) fn add(plan: &mut Plan, frame: &Frame) -> bool {
    let south = match plan.id.as_str() {
        SING_FAT => true,
        SING_CHONG => false,
        _ => return false,
    };
    // +x is east, +z south. Orient the pavilion by the California wall,
    // even if the street chooser selected Grant or the ring was reversed.
    let toward = if south { -1.0 } else { 1.0 };
    let Some(wall) = frame.edges.iter().filter(|e| e.n.z * toward > 0.9).max_by(|a, b| a.length.total_cmp(&b.length)) else {
        return false;
    };
    let radius = if south { 3.22 } else { 2.95 };
    let inset = radius - 0.14;
    let east = if wall.start.x > wall.end.x { inset } else { wall.length - inset };
    let (x, z) = wall.basis.at(east, -inset);
    if !frame.contains_point(x, z) {
        return false;
    }
    let basis = Basis { origin: [x, z], ..wall.basis };
    // All finishes go through the shared 4K kit bindings. The buff masonry,
    // tile grout and metal patina use the existing scans.
    for (slot, material) in [
        ("wall", "brick-buff"),
        ("parapet", "brick-buff"),
        ("pagoda-tile", if south { "glazed-tile@8c9779" } else { "glazed-tile@b6dfd9" }),
        ("pagoda-frame", "painted-steel-mid@699c83"),
        ("pagoda-lip", "painted-steel-light@e65043"),
        ("pagoda-gilt", "painted-white@f3c262"),
    ] {
        plan.materials.insert(slot.into(), material.into());
    }
    // Replace the apartment planner's generic projecting balconies and
    // cornice. Retain all of its openings, shops and party walls.
    plan.parts
        .retain(|p| !matches!(p.meta["part"].as_str(), Some("chinatown-balcony" | "chinatown-eave" | "crowning-cornice" | "frieze" | "modillion")));
    let roof = plan.base_y + plan.envelope.roof_top;
    for e in &frame.edges {
        if e.party || e.length < 1.0 || !(e.n.x > 0.9 || e.n.z * toward > 0.9) {
            continue;
        }
        let d = e.allowance.min(0.78);
        let y = roof - 0.51;
        plan.add_profile(
            &e.basis,
            PartArgs::profile("cornice", "pagoda-tile", 0.0, e.length, vec![[0.0, y], [d, y], [d, y + 0.09], [0.0, y + 0.42]]).edge(e.index),
        );
        plan.add_box(&e.basis, PartArgs::new("cornice", "pagoda-lip", 0.0, e.length, y - 0.10, y, 0.0, d).edge(e.index));
        let brackets = (e.length / 1.2).round() as usize;
        for i in 0..brackets {
            let s = (i as f64 + 0.5) * e.length / brackets as f64;
            plan.add_box(
                &e.basis,
                PartArgs::new("cornice-bracket", "pagoda-frame", s - 0.08, s + 0.08, y - 0.30, y - 0.10, 0.0, d * 0.84).edge(e.index),
            );
        }
    }

    let mut tower = Pavilion { plan, basis };
    tower.block("pagoda-base", "parapet", radius * 0.74, roof - 1.0, roof);
    let mut y = roof;
    if south {
        // Sing Fat has four progressively narrower decks with green rails,
        // surmounted by a bell-shaped gilded finial.
        for (r, h) in [(radius, 1.76), (2.58, 1.53), (2.05, 1.30), (1.54, 0.63)] {
            tower.eave(r, r * 0.57, y, 0.40);
            tower.stage(r * 0.54, y + 0.40, y + 0.40 + h, true);
            y += 0.40 + h;
        }
        for (r0, r1, rise) in [(0.95, 0.66, 0.42), (0.66, 0.52, 0.79), (0.52, 0.32, 0.38), (0.32, 0.08, 0.14)] {
            tower.pitch("pagoda-gilt", 8, y, r0, r1, rise);
            y += rise;
        }
        tower.pitch("pagoda-lip", 8, y, 0.10, 0.06, 0.28);
        tower.pitch("pagoda-gilt", 8, y + 0.28, 0.19, 0.025, 0.42);
        y += 0.70;
    } else {
        // Sing Chong's two open bays and steeper, tile-clad upper roof.
        tower.eave(radius, 1.80, y, 0.42);
        tower.stage(1.50, y + 0.42, y + 2.05, false);
        tower.eave(2.65, 1.15, y + 2.05, 0.62);
        tower.block("pagoda-band", "pagoda-gilt", 1.10, y + 2.67, y + 3.22);
        tower.stage(0.94, y + 3.22, y + 4.62, false);
        tower.eave(1.84, 0.22, y + 4.62, 1.88);
        tower.block("pagoda-cap", "pagoda-frame", 0.26, y + 6.50, y + 6.65);
        y += 6.65;
    }
    plan.envelope.roof_plant_allowance = plan.envelope.roof_plant_allowance.max(y - roof + 0.01);
    true
}

struct Pavilion<'a> {
    plan: &'a mut Plan,
    basis: Basis,
}

impl Pavilion<'_> {
    fn block(&mut self, kind: &str, slot: &str, r: f64, y0: f64, y1: f64) {
        self.plan.add_box(&self.basis, PartArgs::new(kind, slot, -r, r, y0, y1, -r, r).meta(json!({"roof": true})));
    }

    fn pitch(&mut self, slot: &str, sides: usize, y: f64, r0: f64, r1: f64, rise: f64) {
        let angle = std::f64::consts::PI / sides as f64;
        let points = (0..sides)
            .map(|i| {
                let (s, c) = ((2 * i + 1) as f64 * angle).sin_cos();
                let (x, z) = self.basis.at(c * r0 / angle.cos(), s * r0 / angle.cos());
                P2::new(x, z)
            })
            .collect();
        let ny = (r0 - r1) / rise.hypot(r0 - r1);
        self.plan.add_prism(PartArgs {
            kind: "pagoda-pitch".into(),
            slot: slot.into(),
            points,
            y0: y,
            y1: y + rise,
            meta: Some(json!({"roof": true, "shade": "smooth", "taper": r1 / r0, "ny0": ny})),
            ..Default::default()
        });
    }

    fn eave(&mut self, r: f64, ridge: f64, y: f64, rise: f64) {
        self.block("pagoda-eave", "pagoda-lip", r, y, y + 0.10);
        let mid = (r + ridge) * 0.5;
        let bend = (rise - 0.10) * 0.28;
        self.pitch("pagoda-tile", 4, y + 0.10, r, mid, bend);
        self.pitch("pagoda-tile", 4, y + 0.10 + bend, mid, ridge, rise - 0.10 - bend);
        // Upturned hip tips, swept across the diagonal at each corner.
        for (i, j) in [(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)] {
            let (x, z) = self.basis.at(i * r, j * r);
            let nx = (x - self.basis.origin[0]) / (r * std::f64::consts::SQRT_2);
            let nz = (z - self.basis.origin[1]) / (r * std::f64::consts::SQRT_2);
            let corner = Basis { origin: [x, z], u: [nz, -nx], n: [nx, nz] };
            self.plan.add_profile(
                &corner,
                PartArgs::profile(
                    "pagoda-hip",
                    "pagoda-lip",
                    -0.08,
                    0.08,
                    vec![[-0.35, y + 0.1], [0.0, y], [0.23, y + 0.15], [0.32, y + 0.49], [0.23, y + 0.50], [0.12, y + 0.28]],
                )
                .meta(json!({"roof": true})),
            );
        }
    }

    fn stage(&mut self, r: f64, y0: f64, y1: f64, rails: bool) {
        let mut side = self.basis;
        for _ in 0..4 {
            self.plan.add_box(&side, PartArgs::new("pagoda-post", "pagoda-frame", -r, 0.16 - r, y0, y1, r - 0.16, r).meta(json!({"roof": true})));
            if rails {
                for h in [0.12, 0.49] {
                    self.plan.add_box(
                        &side,
                        PartArgs::new("pagoda-rail", "pagoda-frame", 0.16 - r, r - 0.16, y0 + h, y0 + h + 0.08, r - 0.12, r)
                            .meta(json!({"roof": true})),
                    );
                }
            }
            side.u = side.n;
            side.n = [-side.u[1], side.u[0]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameOptions, footprint_frame};
    use crate::mesh::{Clamp, Sink, emit_part};

    #[test]
    fn chinatown_corner_roofs_keep_their_distinct_silhouettes() {
        let points = [P2::new(0., 0.), P2::new(23., 0.), P2::new(23., 18.), P2::new(0., 18.)];
        let frame = footprint_frame(&points, 1, &FrameOptions::default()).unwrap();
        let mut other = Plan::empty();
        other.id = "sf-building-260519114".into();
        assert!(!add(&mut other, &frame));
        assert!(other.parts.is_empty() && other.materials.is_empty());

        for (id, tiers) in [(SING_FAT, 4), (SING_CHONG, 3)] {
            let mut plan = Plan::empty();
            plan.id = id.into();
            plan.base_y = 8.0;
            plan.envelope.roof_top = 14.0;
            assert!(add(&mut plan, &frame));
            let decks: Vec<_> = plan.parts.iter().filter(|p| p.kind == "pagoda-eave").collect();
            assert_eq!(decks.len(), tiers);
            let [x, z] = decks[0].basis.origin;
            assert!(x > 19. && if id == SING_FAT { z < 4. } else { z > 14. });
            let mut clamp = Clamp::new(&plan, &frame);
            let mut mesh = Sink::default();
            for part in &plan.parts {
                assert!(plan.material(&part.slot).is_some());
                emit_part(&mut mesh, part, &mut clamp);
            }
            assert_eq!(clamp.clamped, 0);
            let top = mesh.positions.iter().map(|v| v[1]).fold(0.0_f64, f64::max);
            assert!((top - 22.0 - plan.envelope.roof_plant_allowance + 0.01).abs() < 1e-6);
        }
    }
}

#[test]
fn chinatown_landmarks_survive_the_city_planner_and_mesh_cook() {
    use crate::pipeline::{build_rung_with, plan_building};
    let (_, city) = crate::city::KitCity::load(&crate::repo_root().unwrap()).unwrap();
    for (key, feature) in [
        ("260208816", "pagoda-eave"),
        ("260519113", "pagoda-eave"),
        ("260520154", "clock"),
        ("260520165", "grant-face"),
        ("260519116", "grant-face"),
        ("256080534", "grant-face"),
        ("256080536", "moon-window"),
        ("66642980", "pavilion-roof"),
    ] {
        let (i, rec) = city.records.iter().enumerate().find(|(_, r)| r.key == key).unwrap();
        assert!(!city.excluded.contains(&i), "{key} is replaced by a building model");
        let building = plan_building(rec, &city.world, i as u32, 21.7).unwrap();
        assert!(building.plan.parts.iter().any(|p| p.kind == feature), "{feature} missing on {key}");
        for rung in [0, 2] {
            let mesh = build_rung_with(&building, rung, 2);
            assert!(mesh.triangles() > 0);
            for (material, _, group) in mesh.groups {
                assert!(group.positions.iter().flatten().all(|v| v.is_finite()), "{key} {material}");
            }
        }
    }
}
