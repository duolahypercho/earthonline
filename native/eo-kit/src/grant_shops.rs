//! Grant Avenue shop fittings. The kit keeps trade words for lettering, as
//! in clutter::SIGN_PHRASES. No photography or footage is embedded.
//!
//! Building IDs and unit stations come from sf-city, sf-footprints and their
//! building-metadata tiles. The case profiles, heights, paint and wear are
//! estimates. The theatre occupies the centre of its frontage.
//! 631 and 1019–1029: Walker Adventures SF, May 2026 at 05:55 and 14:03
//! https://www.youtube.com/watch?v=PMBxAYyQLdU
//! 720: red awning with gold lettering
//! https://www.spotlightchinatown.com/eastern-bakery
//! 901: cocktail glass and red lettering, SF Legacy Business Registry (2022)
//! https://www.sf.gov/sites/default/files/2022-04/Item%202a.%20LBR-2021-22-18%20Buddha%20Lounge_0.pdf

use crate::elevation::{PartArgs, Plan};
use crate::frame::{Edge, Frame};

#[derive(Clone, Copy, PartialEq)]
enum Shop {
    Cafe,
    Bakery,
    Bar,
    Theatre,
}

pub(crate) fn add(plan: &mut Plan, frame: &Frame) {
    // Station from the north end of the west side, south end on the east
    // side. Fractions follow the scaled wall if the ground scale changes.
    let (shop, station, width) = match plan.id.as_str() {
        "sf-building-260519115" => (Shop::Cafe, 18.3 / 21.9, 7.3 / 21.9),
        "sf-building-ds9260" => (Shop::Bakery, 15.4 / 19.7, 7.0 / 19.7),
        "sf-building-260920352" => (Shop::Bar, 17.8 / 20.4, 5.1 / 20.4),
        "sf-building-256732474" => (Shop::Theatre, 0.5, 0.54),
        _ => return,
    };
    let faces_east = shop != Shop::Bakery;
    let Some(edge) =
        frame.edges.iter().filter(|e| !e.party && if faces_east { e.n.x > 0.9 } else { e.n.x < -0.9 }).max_by(|a, b| a.length.total_cmp(&b.length))
    else {
        return;
    };
    let Some(ground) = plan.storeys.first() else { return };
    let at = edge.length * (1.0 - station);
    let half = edge.length * width * 0.47;
    let (s0, s1) = (at - half, at + half);
    let top = plan.base_y + ground.y1;
    let cap = plan.base_y + plan.envelope.roof_top - 0.12;
    if s0 < 0.0 || s1 > edge.length || half < 1.0 || cap - top < 1.6 {
        return;
    }
    for (slot, material) in [
        ("grant-red", "painted-steel-light@ce3027"),
        ("grant-gold", "painted-steel-light@ffc95e"),
        ("grant-enamel", "painted-steel-light@ffe7b6"),
        ("grant-green", "painted-steel-light@438777"),
        ("grant-iron", "painted-steel"),
        ("grant-bolt", "painted-steel-light"),
        // The fine matte grain of the shared white paint breaks up the
        // steel's specular highlight on the exposed oxide and crack floors.
        ("grant-rust", "painted-white@99421e"),
        ("grant-grime", "painted-white@392623"),
        ("grant-awning", "painted-white@ce3027"),
    ] {
        plan.materials.insert(slot.into(), material.into());
    }

    // Retain neighbouring tenants. Replace the one generated board at this
    // station, including its procedural face, corresponding lamps and blade.
    let band = plan.parts.iter().find(|p| p.edge == Some(edge.index) && p.kind == "signband" && p.s0 <= at && at <= p.s1);
    let (a, b, y0, y1) = band.map_or((s0, s1, top - 0.52, top), |p| (p.s0, p.s1, p.y0, p.y1));
    let mut removed = vec![];
    plan.parts.retain(|p| {
        if p.edge != Some(edge.index) {
            return true;
        }
        let centre = (p.s0 + p.s1) * 0.5;
        let replace = match p.kind.as_str() {
            // The theatre blade runs up the wall between windows. A default
            // apartment balcony here would pass through both sign faces.
            "balcony" => shop == Shop::Theatre && p.meta["part"] == "chinatown-balcony",
            "signband" => p.s0 == a && p.s1 == b,
            "blade-sign" | "blade-bracket" => (a - 0.06..=b + 0.06).contains(&centre),
            "sign-lamp" => (a..=b).contains(&centre),
            "awning" | "canopy" | "canopy-rod" => shop == Shop::Bakery && (a..=b).contains(&centre),
            _ => false,
        };
        if replace {
            removed.push(p.id.clone());
        }
        !replace
    });
    plan.signs.retain(|s| !s["partId"].as_str().is_some_and(|id| removed.iter().any(|old| old == id)));

    let mut front = Face { plan, edge, blade: None };
    let (field, trim, text) = match shop {
        Shop::Cafe => ("grant-gold", "grant-red", "CAFE"),
        Shop::Bakery => ("grant-awning", "grant-gold", "BAKERY"),
        Shop::Bar => ("grant-green", "grant-gold", "BAR"),
        Shop::Theatre => ("grant-red", "grant-green", "THEATRE"),
    };
    let face = if shop == Shop::Bakery {
        front.plan.add_profile(
            &edge.basis,
            PartArgs::profile("awning", field, a, b, vec![[0.0, y1 + 0.3], [1.18, y1], [1.14, y1 - 0.05], [0.0, y1 + 0.24]]).edge(edge.index),
        );
        1.18
    } else {
        0.16
    };
    front.panel(field, [a, b], [y0, y1], [face - 0.17, face]);
    let lip = 0.045;
    for y in [y0, y1 - lip] {
        front.panel(trim, [a, b], [y, y + lip], [face, face + 0.025]);
    }
    // Space the sheet letters inside the rolled lips of the actual tenancy.
    let ink = if shop == Shop::Theatre { "grant-enamel" } else { trim };
    let size = ((y1 - y0 - 2.0 * lip) * 0.80).min((b - a) / (text.len() as f64 + 0.5));
    for (i, letter) in text.bytes().enumerate() {
        let offset = i as f64 - (text.len() - 1) as f64 * 0.5;
        front.letter(letter, (a + b) * 0.5 + offset * size, (y0 + y1) * 0.5, size, face, ink);
    }
    if shop == Shop::Bakery {
        return;
    }

    let foot = y1 + 0.24;
    let (height, reach) = match shop {
        Shop::Cafe => (3.2, 1.40),
        Shop::Theatre => (5.7, 1.55),
        Shop::Bar => (1.36, 1.64),
        Shop::Bakery => unreachable!(),
    };
    let head = cap.min(foot + height);
    let centre = (0.38 + reach) * 0.5;
    for y in [foot + 0.18, head - 0.18] {
        front.plan.add_box(
            &edge.basis,
            PartArgs::new("blade-bracket", "grant-iron", at - 0.035, at + 0.035, y - 0.04, y + 0.04, -0.02, 0.38).edge(edge.index),
        );
    }
    let rim = if shop == Shop::Theatre { "grant-green" } else { "grant-red" };
    front.panel(rim, [at - 0.1, at + 0.1], [foot, head], [0.38, reach]);
    for side in [-1.0, 1.0] {
        // Looking down the avenue, the reader's right reverses between sides.
        front.blade = Some((at, centre, side));
        let r = centre - 0.45;
        let paint = match shop {
            Shop::Bar => "grant-iron",
            Shop::Theatre => "grant-red",
            _ => "grant-enamel",
        };
        front.panel(paint, [-r, r], [foot + 0.075, head - 0.075], [0.1, 0.117]);
        if shop == Shop::Bar {
            for (i, letter) in text.bytes().enumerate() {
                front.letter(letter, (i as f64 - 1.0) * 0.33, foot + 0.4, 0.34, 0.117, "grant-red");
            }
            let y = foot + 0.71;
            front.plate(
                "grant-gold",
                vec![
                    [-0.32, y + 0.45],
                    [0.32, y + 0.45],
                    [0.025, y + 0.15],
                    [0.025, y + 0.04],
                    [0.17, y + 0.04],
                    [0.17, y],
                    [-0.17, y],
                    [-0.17, y + 0.04],
                    [-0.025, y + 0.04],
                    [-0.025, y + 0.15],
                ],
                0.117,
            );
        } else {
            let pitch = (head - foot - 0.26) / text.len() as f64;
            let lettering = if shop == Shop::Theatre { "grant-enamel" } else { "grant-red" };
            for (i, letter) in text.bytes().enumerate() {
                front.letter(letter, 0.0, head - 0.13 - pitch * (i as f64 + 0.5), pitch * 0.84, 0.117, lettering);
            }
        }
        front.wear(r, foot, head, shop);
    }
}

struct Face<'a> {
    plan: &'a mut Plan,
    edge: &'a Edge,
    // Station, projection and direction of the side facing the viewer.
    blade: Option<(f64, f64, f64)>,
}

impl Face<'_> {
    fn panel(&mut self, slot: &str, [a, b]: [f64; 2], [lo, hi]: [f64; 2], [back, front]: [f64; 2]) {
        // Keep edge-local bounds so the clutter planner sees the real obstacle.
        let (s0, s1, w0, w1) = match self.blade {
            Some((at, centre, side)) => (at + side * back, at + side * front, centre - side * a, centre - side * b),
            None => (a, b, back, front),
        };
        self.plan.add_box(&self.edge.basis, PartArgs::new("blade-sign", slot, s0, s1, lo, hi, w0, w1).edge(self.edge.index));
    }

    fn plate(&mut self, slot: &str, points: Vec<[f64; 2]>, depth: f64) {
        if self.blade.is_some() {
            self.blade_plate("blade-sign", slot, points, depth, 0.009);
            return;
        }
        self.plan.add_plate(
            &self.edge.basis,
            PartArgs {
                kind: "blade-sign".into(),
                slot: slot.into(),
                profile: points,
                edge: Some(self.edge.index),
                w0: depth,
                w1: depth + 0.009,
                cast_shadow: Some(false),
                ..Default::default()
            },
        );
    }

    // The raised letters and the near-only wear share the projection
    // allowance of the blade. add_profile sorts the two depth bounds.
    fn blade_plate(&mut self, kind: &str, slot: &str, points: Vec<[f64; 2]>, depth: f64, thickness: f64) {
        let Some((at, centre, side)) = self.blade else { return };
        let profile = points.into_iter().map(|[x, y]| [centre - side * x, y]).collect();
        let s = at + side * depth;
        let shape = PartArgs::profile(kind, slot, s, s + side * thickness, profile).edge(self.edge.index).shadow(false);
        if let Some(i) = self.plan.add_profile(&self.edge.basis, shape) {
            self.plan.parts[i].fitting = true;
        }
    }

    fn wear(&mut self, r: f64, foot: f64, head: f64, shop: Shop) {
        let Some((_, _, side)) = self.blade else { return };
        let mut rng = crate::rng::Rng::new(&format!("{}|enamel|{side}", self.plan.id));
        // Recessed washers and hex bolt heads just inboard of the rolled lip.
        for x in [-r + 0.045, r - 0.045] {
            for y in [foot + 0.13, head - 0.13] {
                let angle = rng.next();
                for (slot, radius, count, depth, thickness) in [("grant-rust", 0.025, 8, 0.117, 0.003), ("grant-bolt", 0.017, 6, 0.120, 0.010)] {
                    let ring = (0..count)
                        .map(|i| {
                            let (s, c) = (angle + i as f64 * std::f64::consts::TAU / count as f64).sin_cos();
                            [x + radius * c, y + radius * s]
                        })
                        .collect();
                    self.blade_plate("shop-detail", slot, ring, depth, thickness);
                }
            }
        }
        // Missing enamel exposes the primer and oxidised steel. Keep the
        // flakes and branching cracks within the unlettered margins.
        let chips = if shop == Shop::Theatre { 9 } else { 3 };
        for k in 0..chips {
            let x = if k % 2 == 0 { -r } else { r };
            let y = foot + 0.23 + (head - foot - 0.46) * (k as f64 + 0.25 + rng.next() * 0.5) / chips as f64;
            let d = -x.signum() * (0.024 + rng.next() * 0.032);
            let h = 0.046 + rng.next() * 0.070;
            let patch = |u: f64, v: f64| [x + d * u, y + h * v];
            self.blade_plate(
                "shop-detail",
                "grant-rust",
                vec![
                    patch(0., -0.4),
                    patch(0.6, -0.28),
                    patch(0.42, -0.16),
                    patch(1., 0.),
                    patch(0.64, 0.08),
                    patch(0.8, 0.23),
                    patch(0.24, 0.5),
                    patch(0., 0.4),
                ],
                0.117,
                0.002,
            );
            if k % 3 == 0 {
                // A narrow fork tapering to two points, starting at a chip.
                let crack = |u: f64, v: f64| [x + d - x.signum() * u, y + v];
                self.blade_plate(
                    "shop-detail",
                    "grant-grime",
                    vec![
                        crack(-0.005, -0.004),
                        crack(0.022, 0.018),
                        crack(0.035, 0.011),
                        crack(0.053, 0.036),
                        crack(0.034, 0.015),
                        crack(0.024, 0.022),
                        crack(0.019, 0.045),
                        crack(0.028, 0.068),
                        crack(0.015, 0.046),
                        crack(0.019, 0.021),
                        crack(-0.005, 0.002),
                    ],
                    0.117,
                    0.001,
                );
            }
        }
    }

    fn letter(&mut self, ch: u8, x: f64, y: f64, h: f64, depth: f64, slot: &str) {
        // Raised sheet letters on a six by eight grid. Open counters are
        // made in separate pieces so each plate has a single simple outline.
        #[rustfmt::skip]
        let outlines: &[&[(u8,u8)]] = match ch {
            b'A' => &[&[(0,0),(2,8),(4,8),(6,0),(4,0),(4,3),(3,6),(2,3),(2,0)], &[(2,2),(4,2),(4,3),(2,3)]],
            b'B' => &[&[(0,0),(2,0),(2,8),(0,8)], &[(2,0),(5,0),(6,1),(6,3),(5,4),(6,5),(6,7),(5,8),(2,8),(2,7),(4,7),(4,5),(2,5),(2,3),(4,3),(4,1),(2,1)]],
            b'C' => &[&[(6,6),(4,6),(4,7),(2,7),(2,1),(4,1),(4,2),(6,2),(6,1),(5,0),(1,0),(0,1),(0,7),(1,8),(5,8),(6,7)]],
            b'E' => &[&[(0,0),(6,0),(6,1),(2,1),(2,3),(5,3),(5,5),(2,5),(2,7),(6,7),(6,8),(0,8)]],
            b'F' => &[&[(0,0),(2,0),(2,3),(5,3),(5,5),(2,5),(2,7),(6,7),(6,8),(0,8)]],
            b'H' => &[&[(0,0),(2,0),(2,3),(4,3),(4,0),(6,0),(6,8),(4,8),(4,5),(2,5),(2,8),(0,8)]],
            b'K' => &[&[(0,0),(2,0),(2,3),(4,0),(6,0),(3,4),(6,8),(4,8),(2,5),(2,8),(0,8)]],
            b'R' => &[&[(0,0),(2,0),(2,8),(0,8)], &[(2,3),(4,0),(6,0),(4,3),(6,4),(6,7),(5,8),(2,8),(2,7),(4,7),(4,5),(2,5)]],
            b'T' => &[&[(0,7),(2,7),(2,0),(4,0),(4,7),(6,7),(6,8),(0,8)]],
            b'Y' => &[&[(0,8),(2,8),(3,5),(4,8),(6,8),(4,3),(4,0),(2,0),(2,3)]],
            _ => unreachable!(),
        };
        for outline in outlines {
            self.plate(slot, outline.iter().map(|&(u, v)| [x + (u as f64 - 3.0) * h / 8.0, y + (v as f64 - 4.0) * h / 8.0]).collect(), depth);
        }
    }
}

#[test]
fn chinatown_shop_fittings_face_grant_and_clear_the_mesh_clamp() {
    use crate::city::KitCity;
    use crate::mesh::{Clamp, Sink, emit_part};
    use crate::pipeline::{base_material_name, plan_building};

    let (_, city) = KitCity::load(&crate::repo_root().unwrap()).expect("load Grant Avenue");
    for (key, edge) in [("260519115", 1), ("ds9260", 6), ("260920352", 4), ("256732474", 0)] {
        let (i, record) = city.records.iter().enumerate().find(|(_, r)| r.key == key).unwrap();
        assert!(!city.excluded.contains(&i));
        let built = plan_building(record, &city.world, i as u32, 7.5).unwrap();
        let mut mesh = Sink::default();
        let mut clamp = Clamp::new(&built.plan, &built.frame);
        let mut brackets = 0;
        let mut faces = [false; 2];
        let material = |slot: &str| base_material_name(built.plan.material(slot).unwrap());
        for slot in ["grant-red", "grant-gold", "grant-enamel"] {
            assert_eq!(material(slot), "painted-steel-light");
        }
        for slot in ["grant-rust", "grant-grime"] {
            assert_eq!(material(slot), "painted-white");
        }
        // A and R have two pieces each, as does B. The other letters are single plates.
        let expected_plates = match key {
            "260519115" => 5, // CAFE
            "ds9260" => 9,    // BAKERY
            "260920352" => 6, // BAR
            "256732474" => 9, // THEATRE
            _ => unreachable!(),
        };
        let mut plates = 0;
        let fascia = built.plan.parts.iter().find(|p| p.kind == "blade-sign" && p.slot.starts_with("grant-") && p.is_box()).unwrap();
        let station = built.plan.parts.iter().find(|p| p.kind == "blade-bracket" && p.slot == "grant-iron").map(|p| (p.s0 + p.s1) * 0.5);
        for part in built.plan.parts.iter().filter(|p| p.slot.starts_with("grant-")) {
            assert_eq!(part.edge, Some(edge), "wrong frontage for {key}");
            assert!(built.plan.material(&part.slot).is_some());
            assert!(part.s0 < part.s1 && part.w0 < part.w1, "reversed sign bounds on {key}");
            if part.kind == "blade-bracket" {
                brackets += 1;
            }
            if matches!(part.shape, crate::elevation::Shape::Plate(_)) {
                assert_eq!(part.w0, fascia.w1);
                assert!(part.s0 > fascia.s0 && part.s1 < fascia.s1, "letters overhang {key}");
                assert!(part.y0 > fascia.y0 + 0.045 && part.y1 < fascia.y1 - 0.045, "letters intersect trim on {key}");
                assert_eq!(material(&part.slot), "painted-steel-light");
                plates += 1;
            }
            let lettering = if key == "256732474" { "grant-enamel" } else { "grant-red" };
            if part.kind == "blade-sign" && matches!(part.shape, crate::elevation::Shape::Profile(_)) && part.slot == lettering {
                faces[(part.s0 > station.unwrap()) as usize] = true;
            }
            emit_part(&mut mesh, part, &mut clamp);
        }
        assert!(mesh.triangles() > 0, "missing shop on {key}");
        assert_eq!(clamp.clamped, 0, "clipped sign on {key}");
        assert_eq!(plates, expected_plates, "incomplete fascia on {key}");
        assert!(mesh.positions.iter().flatten().all(|v| v.is_finite()));
        let blade = key != "ds9260";
        let bolts = built.plan.parts.iter().filter(|p| p.slot == "grant-bolt").count();
        assert_eq!(bolts, if blade { 8 } else { 0 });
        assert_eq!(brackets, if blade { 2 } else { 0 }, "{key}");
        assert_eq!(faces, [blade; 2], "both directions on {key}");
        if key == "256732474" {
            let s = station.unwrap();
            assert!(!built.plan.parts.iter().any(|p| p.edge == Some(edge) && p.kind == "balcony" && p.s0 <= s && p.s1 >= s));
        }
        let fittings = |parts: &[crate::elevation::Part]| {
            parts.iter().filter(|p| p.slot.starts_with("grant-") && p.kind != "shop-detail").map(|p| p.id.clone()).collect::<Vec<_>>()
        };
        for rung in [1, 2] {
            let parts = crate::pipeline::rung_parts(&built, rung);
            assert_eq!(fittings(&parts), fittings(&built.plan.parts), "missing sign at rung {rung} on {key}");
            assert!(!parts.iter().any(|p| p.slot.starts_with("grant-") && p.kind == "shop-detail"));
        }
    }
}

#[test]
fn chinatown_blade_letter_reads_left_to_right_from_both_approaches() {
    use crate::elevation::Shape;
    use crate::frame::{FrameOptions, P2, footprint_frame};
    let points = [P2::new(0., 0.), P2::new(10., 0.), P2::new(10., 10.), P2::new(0., 10.)];
    let frame = footprint_frame(&points, 1, &FrameOptions::default()).unwrap();
    let edge = &frame.edges[1];
    for side in [-1., 1.] {
        let mut plan = Plan::empty();
        let mut face = Face { plan: &mut plan, edge, blade: Some((5.0, 1.0, side)) };
        face.panel("grant-enamel", [-0.4, 0.4], [4., 6.], [0.10, 0.117]);
        face.letter(b'F', 0., 5., 0.6, 0.117, "grant-red");
        let (board, letter) = (&plan.parts[0], &plan.parts[1]);
        assert!(board.s0 < board.s1 && board.w0 < board.w1);
        assert!(letter.s0 < letter.s1 && letter.w0 < letter.w1);
        assert_eq!(if side < 0. { board.s0 } else { board.s1 }, if side < 0. { letter.s1 } else { letter.s0 });
        let Shape::Profile(points) = &letter.shape else { panic!("missing letter") };
        // Right is up cross the outward face normal. Project the bottom
        // of the F into the viewer's horizontal axis: only its left stem.
        let right = [side * edge.u.z, -side * edge.u.x];
        let bottom = points.iter().filter(|p| p[1] == letter.y0).map(|p| (p[0] - 1.) * (right[0] * edge.n.x + right[1] * edge.n.z));
        assert!(bottom.reduce(f64::max).unwrap() < 0.);
    }
}
