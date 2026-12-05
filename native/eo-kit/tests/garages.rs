//! (`--garage-structures`) The city's multi-storey garages planned as
//! open-deck parking structures: the Fifth and Mission and Sutter Stockton
//! garages get the archetype, their decks at the surveyed floor-to-floor (the
//! record's levels where it has them), open bays on every deck edge with no
//! glass and no painted windows, full-height portals at their mapped
//! entrances, a slab at every deck over the ground and a column grid. With the
//! rule off they plan as before.

use eo_kit::city::KitCity;
use eo_kit::pipeline::plan_building;

/// The garage rule is a process-wide switch: the tests take turns with it.
static RULE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn the_registry_garages_plan_as_open_deck_structures() {
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    let plan = |key: &str| {
        let i = kc.records.iter().position(|r| r.key == key).unwrap_or_else(|| panic!("{key} is not in the city"));
        plan_building(&kc.records[i], &kc.world, i as u32, 0.0).expect("plans")
    };
    eo_kit::garages::pin(false);
    let before: Vec<_> = ["156123224", "332238072"].iter().map(|k| plan(k).classified.archetype).collect();
    assert!(before.iter().all(|a| *a != eo_kit::classify::PARKING_STRUCTURE), "off: {before:?}");
    eo_kit::garages::pin(true);
    let reg = eo_kit::garages::registry().expect("the garage registry loads");
    for (key, name, levels) in [("156123224", "5th and Mission Garage", None), ("332238072", "Sutter Stockton Garage", Some(10))] {
        let p = plan(key);
        let c = &p.classified;
        assert_eq!(c.archetype, eo_kit::classify::PARKING_STRUCTURE, "{name}");
        if let Some(l) = levels {
            assert_eq!(c.storeys as i64, l, "{name}: the record's levels");
        }
        assert!((c.height - c.storeys * reg.floor_to_floor).abs() < 1e-6, "{name}: decks at the surveyed floor-to-floor");
        let parts = &p.plan.parts;
        let kinds = |k: &str| parts.iter().filter(|x| x.kind == k).count();
        assert!(!parts.iter().any(|x| eo_kit::pipeline::is_opening_part(x)), "{name}: glass, doors or windows in a garage");
        let open = p.plan.edges.iter().flat_map(|e| &e.openings).filter(|o| o.type_ == "open").count();
        let portals = p.plan.edges.iter().flat_map(|e| &e.openings).filter(|o| o.type_ == "portal").count();
        eprintln!("{name}: {} decks of {:.2} m, {open} open bays, {portals} portals, {} deck slabs, {} columns", c.storeys, c.height / c.storeys, kinds("deck-slab"), kinds("column"));
        assert!(open > 0, "{name}: open bays");
        assert!(portals > 0, "{name}: portals at its mapped entrances");
        assert!(kinds("deck-slab") as f64 >= c.storeys, "{name}: a slab at every deck, the ground's included");
        assert!(kinds("column") > 0, "{name}: columns inside");
        // the ramps: one between each pair of decks, at the approved grade, none of the columns in their strip
        let ramp = &p.plan.extra["archetype"]["ramp"];
        if name == "5th and Mission Garage" {
            assert!(!ramp.is_null(), "{name}: a ramp strip fits");
        }
        if !ramp.is_null() {
            assert_eq!(kinds("ramp") as f64, c.storeys - 1.0, "{name}: a ramp between each pair of decks");
            let grade = eo_data::standards::deviation("garage-ramp-grade").unwrap();
            for r in parts.iter().filter(|x| x.kind == "ramp") {
                let rise_run = (r.y1 - r.y0 - 0.3) / (r.s1 - r.s0);
                assert!((rise_run - grade).abs() < 1e-6, "{name}: ramp grade {rise_run}");
            }
            let (s, w) = (ramp["s"].as_array().unwrap(), ramp["w"].as_array().unwrap());
            let e = p.frame.edges.iter().find(|e| e.index as u64 == ramp["edge"].as_u64().unwrap()).unwrap();
            for col in parts.iter().filter(|x| x.kind == "column") {
                let (dx, dz) = (col.basis.origin[0] - e.basis.origin[0], col.basis.origin[1] - e.basis.origin[1]);
                let (cs, cw) = (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1]);
                let inside = cs > s[0].as_f64().unwrap() && cs < s[1].as_f64().unwrap() && cw > w[0].as_f64().unwrap() && cw < w[1].as_f64().unwrap();
                assert!(!inside, "{name}: a column in the ramp strip");
            }
            eprintln!("{name}: {} ramps of {:.1} m on edge {}", kinds("ramp"), s[1].as_f64().unwrap() - s[0].as_f64().unwrap(), ramp["edge"]);
        }
        assert!(p.plan.extra.get("fenestratedEdges").and_then(|v| v.as_array()).is_none_or(|a| a.is_empty()), "{name}: painted windows");
    }
    eo_kit::garages::pin(false);
}

/// The aprons: at a portal whose street stands 0.15 m over the ground deck, a wedge on the slab;
/// at one whose street stands 0.5 m under it, a sloped slab with the ground slab cut back by
/// the apron's footprint and a driveway out over 1.2 m of unpaved frontage. Both run inward at
/// the approved grade, no column stands on either, and the zones kept clear of parked cars hold
/// the ramp strip and both aprons. A street 0.6 m over the deck leaves the portal too little
/// headroom (the CBC's clearance under the next deck's slab): no apron, and the portal says so.
#[test]
fn ground_portals_get_aprons_down_or_up_to_the_street() {
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    use eo_kit::archetypes::parking_structure::{add_aprons, keep_clear, portals as plan_portals, PortalLevel};
    use eo_kit::elevation::Shape;
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    eo_kit::garages::pin(true);
    let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
    let mut p = plan_building(&kc.records[i], &kc.world, i as u32, 10.0).expect("plans");
    let portals: Vec<(usize, f64, f64)> = plan_portals(&p.plan).iter().map(|q| (q.edge, q.s0, q.s1)).collect();
    assert!(portals.len() >= 2, "portals {portals:?}");
    let area = |p: &eo_kit::pipeline::Planned| {
        p.plan.parts.iter().filter(|x| x.kind == "deck-slab" && x.meta.get("storey").and_then(|s| s.as_u64()) == Some(0)).map(|x| match &x.shape {
            Shape::Prism(pts) => (0..pts.len()).map(|k| pts[k].x * pts[(k + 1) % pts.len()].z - pts[(k + 1) % pts.len()].x * pts[k].z).sum::<f64>().abs() / 2.0,
            _ => 0.0,
        }).sum::<f64>()
    };
    let before = area(&p);
    let grade = eo_data::standards::deviation("garage-ramp-grade").unwrap();
    let (up, down) = (portals[0], portals[1]);
    // too little headroom: no apron
    let mut q = plan_building(&kc.records[i], &kc.world, i as u32, 10.0).expect("plans");
    let high = [PortalLevel { edge: up.0, s0: up.1, s1: up.2, outside_y: 10.6, reach: 0.0, deck: 0 }];
    assert_eq!(add_aprons(&mut q.plan, &q.frame, &high, None), 0);
    assert_eq!(q.plan.extra["archetype"]["portalLevels"][0]["meets"], "low-head");
    let levels = [PortalLevel { edge: up.0, s0: up.1, s1: up.2, outside_y: 10.15, reach: 0.0, deck: 0 }, PortalLevel { edge: down.0, s0: down.1, s1: down.2, outside_y: 9.5, reach: 1.2, deck: 0 }];
    assert_eq!(add_aprons(&mut p.plan, &p.frame, &levels, None), 2);
    let meets: Vec<_> = p.plan.extra["archetype"]["portalLevels"].as_array().unwrap().iter().map(|l| l["meets"].as_str().unwrap().to_string()).collect();
    assert_eq!(meets, ["apron", "apron"]);
    let aprons: Vec<_> = p.plan.parts.iter().filter(|x| x.kind == "apron").collect();
    assert_eq!(aprons.len(), 2);
    for (a, (lv, step)) in aprons.iter().zip([(levels[0], 0.15), (levels[1], 0.5)]) {
        let Shape::Profile(pr) = &a.shape else { panic!("an apron is a profile") };
        let depth = -pr.iter().map(|q| q[0]).fold(f64::MAX, f64::min);
        assert!((step / depth - grade).abs() < 1e-9, "apron grade {} over {depth:.2} m", step / depth);
        assert!((a.s0 - lv.s0).abs() < 1e-9 && (a.s1 - lv.s1).abs() < 1e-9, "the apron spans the portal");
        assert!(pr.iter().any(|q| q[0] == 0.0 && (q[1] - lv.outside_y).abs() < 1e-9), "the apron meets the street at the facade");
        assert!(pr.iter().any(|q| (q[0] + depth).abs() < 1e-9 && (q[1] - 10.0).abs() < 1e-9), "the apron meets the deck inside");
        let out = pr.iter().map(|q| q[0]).fold(f64::MIN, f64::max);
        assert!((out - lv.reach).abs() < 1e-9, "the driveway reaches {out:.2} m out, the paving {:.2}", lv.reach);
        assert!(a.meta_flag("belowFloor"), "the apron is kept whole under the deck by the mesh's clamp");
    }
    // the drawn apron keeps its depth and its driveway (the mesh's clamp leaves them)
    let mesh = eo_kit::pipeline::build_rung_with(&p, 0, 0);
    let deck = p.plan.material("deck").unwrap().to_string();
    let lowest = mesh.groups.iter().filter(|g| eo_kit::pipeline::base_material_name(&g.0) == deck).flat_map(|g| g.2.positions.iter().map(|q| q[1])).fold(f64::MAX, |a, y| a.min(y as f64));
    assert!(lowest < 9.5 - 0.29, "the deck material's lowest point {lowest:.2}: the down apron was clamped");
    let cut = before - area(&p);
    let want = (down.2 - down.1) * 0.5 / grade;
    eprintln!("ground slab {before:.1} m2, cut {cut:.2} m2 for an apron of {want:.2} m2");
    assert!((cut - want).abs() < 0.05 * want, "the slab is cut back by the down apron's footprint");
    for c in p.plan.parts.iter().filter(|x| x.kind == "column") {
        for (lv, depth) in [(levels[0], 0.15 / grade), (levels[1], 0.5 / grade)] {
            let e = p.frame.edges.iter().find(|e| e.index == lv.edge).unwrap();
            let (dx, dz) = (c.basis.origin[0] - e.basis.origin[0], c.basis.origin[1] - e.basis.origin[1]);
            let (s, w) = (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1]);
            assert!(!(s > lv.s0 && s < lv.s1 && w > -depth), "a column on an apron");
        }
    }
    let zones = keep_clear(&p.plan, &p.frame);
    // (and with `--garage-cores` a zone each for the cores, after these)
    let cores = p.plan.extra.get("archetype").and_then(|a| a.get("cores")).and_then(|c| c.as_array()).cloned().unwrap_or_default();
    let canopies = cores.iter().filter(|c| c.get("canopy").and_then(|v| v.as_bool()).unwrap_or(false)).count();
    assert_eq!(zones.len(), 3 + cores.len() + canopies, "the ramp strip and two aprons");
    assert!(zones[0].decks.contains(&0) && zones[0].decks.contains(&(p.plan.storeys.len() - 1)), "the ramp strip on every storey");
    assert!(zones[1..3].iter().all(|z| z.decks == (0..=0)), "aprons on the ground");
    eo_kit::garages::pin(false);
}

/// A hill garage's site (`garages::with_site`): the first portal opens on deck 1 instead of the
/// ground, an apron there meets a street 0.4 m under deck 1 and keeps the storey under it clear
/// of cars; on its edge, bays whose ground stands 1.6 m over the ground deck open over it (a
/// retaining wall to the ground outside), bays whose ground stands 2.2 m over it, too little
/// under the next deck's edge, are walled shut on the ground storey; deck 1's openings are as
/// before. The plan without a site is the plain one.
#[test]
fn a_hill_site_opens_a_portal_on_an_upper_deck_and_walls_buried_bays() {
    use eo_kit::archetypes::parking_structure::{add_aprons, keep_clear, portals, PortalLevel};
    use eo_kit::garages::{with_site, Site};
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    eo_kit::garages::pin(true);
    let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
    let rec = &kc.records[i];
    let plain = plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
    let first = portals(&plain.plan)[0];
    assert_eq!(first.storey, 0, "a mapped entrance opens on the ground without a site");
    let bays: Vec<usize> = plain.plan.edges.iter().find(|e| e.index == first.edge).unwrap().bays.iter().map(|b| b.index).filter(|&b| b != first.bay).collect();
    let mut site = Site::default();
    site.portal_decks.insert((first.edge, first.bay), (1, Some(1.2)));
    let (raised, shut): (Vec<usize>, Vec<usize>) = bays.iter().partition(|&&b| b % 2 == 0);
    for &b in &raised {
        site.bay_grade.insert((first.edge, b), 1.6);
    }
    for &b in &shut {
        site.bay_grade.insert((first.edge, b), 2.2);
    }
    let mut hill = with_site(&rec.key, site, || plan_building(rec, &kc.world, i as u32, 10.0)).expect("plans");
    assert!(eo_kit::garages::site(&rec.key).is_none(), "the site is gone after its plan");
    let moved = portals(&hill.plan).into_iter().find(|p| p.edge == first.edge && p.bay == first.bay).expect("the portal");
    assert_eq!(moved.storey, 1, "the portal opens on deck 1");
    // its throat: the storey under it opens from the street (1.2 m over the ground) up to deck 1,
    // and is no portal of its own
    assert!(!portals(&hill.plan).iter().any(|p| p.edge == first.edge && p.bay == first.bay && p.storey == 0), "a throat listed as a portal");
    let ops = &hill.plan.edges.iter().find(|e| e.index == first.edge).unwrap().openings;
    let t = ops.iter().find(|o| o.bay == first.bay && o.storey == 0 && o.type_ == "portal").expect("the throat under the portal");
    let up = ops.iter().find(|o| o.bay == first.bay && o.storey == 1 && o.type_ == "portal").unwrap();
    assert!((t.y0 - (plain.plan.edges.iter().find(|e| e.index == first.edge).unwrap().openings.iter().find(|o| o.bay == first.bay && o.storey == 0).unwrap().y0 + 1.2)).abs() < 1e-6, "the throat's sill at the street");
    assert!((t.y1 - up.y0).abs() < 1e-6, "no band between the throat and the portal over it: {:.2} {:.2}", t.y1, up.y0);
    let edge = hill.plan.edges.iter().find(|e| e.index == first.edge).unwrap();
    let deck1 = hill.plan.storeys[1].y0;
    let open_at = |b: usize, k: usize| edge.openings.iter().find(|o| o.type_ == "open" && o.bay == b && o.storey == k);
    let plain_edge = plain.plan.edges.iter().find(|e| e.index == first.edge).unwrap();
    let mut checked = 0;
    for &b in &raised {
        let Some(plain_o) = plain_edge.openings.iter().find(|o| o.type_ == "open" && o.bay == b && o.storey == 0) else { continue };
        let o = open_at(b, 0).expect("a raised bay keeps its opening");
        assert!((o.y0 - plain_o.y0 - (1.6 - 1.07)).abs() < 1e-6, "a buried bay's sill raised from the guard to the ground outside: {:.2} from {:.2}", o.y0, plain_o.y0);
        assert!((o.y1 - plain_o.y1).abs() < 1e-9, "its head as before");
        checked += 1;
    }
    for &b in &shut {
        assert!(open_at(b, 0).is_none(), "bay {b}: shut under ground standing 2.2 m up");
    }
    for &b in &bays {
        let plain_1 = plain_edge.openings.iter().find(|o| o.type_ == "open" && o.bay == b && o.storey == 1).map(|o| (o.y0, o.y1));
        assert_eq!(open_at(b, 1).map(|o| (o.y0, o.y1)), plain_1, "deck 1's openings as before");
    }
    assert!(checked > 0, "no raised bay checked");
    let plain_open = plain.plan.edges.iter().find(|e| e.index == first.edge).unwrap().openings.len();
    eprintln!("edge {}: {} openings plain, {} on the hill", first.edge, plain_open, edge.openings.len());
    // an apron on deck 1 down to a street 0.4 m under it, the storey under it kept clear
    let street = 10.0 + deck1 - 0.4;
    let lv = PortalLevel { edge: first.edge, s0: moved.s0, s1: moved.s1, outside_y: street, reach: 0.0, deck: 1 };
    assert_eq!(add_aprons(&mut hill.plan, &hill.frame, &[lv], None), 1);
    let ap = &hill.plan.extra["archetype"]["aprons"][0];
    assert_eq!(ap["deck"], 1);
    assert!((ap["deckY"].as_f64().unwrap() - (10.0 + deck1)).abs() < 1e-9);
    let zones = keep_clear(&hill.plan, &hill.frame);
    assert!(zones.iter().any(|z| z.decks == (0..=1)), "the storey under a deck's down apron kept clear: {:?}", zones.iter().map(|z| z.decks.clone()).collect::<Vec<_>>());
    eo_kit::garages::pin(false);
}

/// (`--garage-lights`) The luminaires of the 833 Mission St garage: on every storey's soffit,
/// none in the ramp strip, and the ground deck lit at the CBC's least egress light (1 fc,
/// `garage-egress-illumination`) at every point of its interior (a lattice clear of the walls
/// and the ramp strip by a fixture pitch), the luminaires taken as Lambertian downlights.
/// Without the switch, none.
#[test]
fn the_luminaires_light_every_deck_to_the_egress_minimum() {
    use eo_kit::archetypes::parking_structure::{keep_clear, luminaires};
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    eo_kit::garages::pin(true);
    let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
    eo_kit::garages::pin_lights(false);
    let dark = plan_building(&kc.records[i], &kc.world, i as u32, 10.0).expect("plans");
    assert!(luminaires(&dark.plan).is_empty(), "no luminaire without the switch");
    eo_kit::garages::pin_lights(true);
    let p = plan_building(&kc.records[i], &kc.world, i as u32, 10.0).expect("plans");
    let lum = luminaires(&p.plan);
    let lux = eo_kit::garages::registry().unwrap().egress_lux;
    let storeys = p.plan.storeys.len();
    let zones = keep_clear(&p.plan, &p.frame);
    let ramp = &zones[0];
    let r = &p.plan.extra["archetype"]["ramp"];
    let e = p.frame.edges.iter().find(|e| e.index as u64 == r["edge"].as_u64().unwrap()).unwrap();
    let (a0, a1, w_in, w_out) = (r["s"][0].as_f64().unwrap(), r["s"][1].as_f64().unwrap(), r["w"][0].as_f64().unwrap(), r["w"][1].as_f64().unwrap());
    let grade = eo_data::standards::deviation("garage-ramp-grade").unwrap();
    let on_strip = |l: &eo_kit::archetypes::parking_structure::Luminaire| {
        let (dx, dz) = (l.pos[0] - e.basis.origin[0], l.pos[2] - e.basis.origin[1]);
        let (s, w) = (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1]);
        (s > a0 && s < a1 && w > w_in && w < w_out).then_some(s)
    };
    for k in 0..storeys {
        let n = lum.iter().filter(|l| l.storey == k).count();
        assert!(n > 0, "storey {k}: no luminaire");
        let (floor, soffit) = (10.0 + p.plan.storeys[k].y0, 10.0 + p.plan.storeys[k].y1 - 0.3);
        for l in lum.iter().filter(|l| l.storey == k) {
            // over a deck: just under the deck above; over the ramp strip: under the next ramp, its
            // mount over the ramp it lights (none over the top two storeys' strip)
            let under = match on_strip(l) {
                Some(s) => {
                    assert!(k + 2 < storeys, "storey {k}: a luminaire over the strip with no ramp above");
                    floor + grade * (s - a0)
                }
                None => {
                    assert!(l.pos[1] < soffit && l.pos[1] > soffit - 0.2, "storey {k}: a luminaire off the soffit");
                    floor
                }
            };
            assert!((l.pos[1] - under - l.mount).abs() < 1e-6, "storey {k}: mounted {:.2} over what it lights, not {:.2}", l.pos[1] - under, l.mount);
        }
    }
    // the ground deck's light at a lattice of its interior
    let poly: Vec<[f64; 2]> = p.frame.polygon.iter().map(|q| [q.x, q.z]).collect();
    let pitch = p.plan.extra["archetype"]["lights"]["pitch"][1].as_f64().unwrap();
    let ground: Vec<_> = lum.iter().filter(|l| l.storey == 0).collect();
    let floor = 10.0 + p.plan.storeys[0].y0;
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in &poly {
        lo = [lo[0].min(q[0]), lo[1].min(q[1])];
        hi = [hi[0].max(q[0]), hi[1].max(q[1])];
    }
    let wall = |x: f64, z: f64| (0..poly.len()).map(|i| seg(poly[i], poly[(i + 1) % poly.len()], x, z)).fold(f64::MAX, f64::min);
    let near_ramp = |x: f64, z: f64| {
        let c = ramp.quad.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0] / 4.0, a[1] + q[1] / 4.0]);
        let grown: Vec<[f64; 2]> = ramp.quad.iter().map(|q| { let (dx, dz) = (q[0] - c[0], q[1] - c[1]); let l = dx.hypot(dz); [q[0] + dx / l * pitch, q[1] + dz / l * pitch] }).collect();
        eo_street_free_inside(&grown, x, z)
    };
    let (mut emin, mut emax, mut samples) = (f64::MAX, 0.0f64, 0);
    let mut x = lo[0];
    while x < hi[0] {
        let mut z = lo[1];
        while z < hi[1] {
            if eo_street_free_inside(&poly, x, z) && wall(x, z) > pitch && !near_ramp(x, z) {
                let e: f64 = ground.iter().map(|l| {
                    let h = l.pos[1] - floor;
                    let d2 = h * h + (l.pos[0] - x).powi(2) + (l.pos[2] - z).powi(2);
                    l.candela * h * h / (d2 * d2)
                }).sum();
                emin = emin.min(e);
                emax = emax.max(e);
                samples += 1;
            }
            z += 1.0;
        }
        x += 1.0;
    }
    eprintln!("{} luminaires on {storeys} storeys ({} on the ground, {:.0} cd each); the ground deck at {samples} points: {emin:.1} to {emax:.1} lux (min {lux:.2}), max:min {:.1}", lum.len(), ground.len(), ground[0].candela, emax / emin);
    assert!(samples > 100);
    assert!(emin >= lux, "the darkest point {emin:.2} lux, under the egress minimum {lux:.2}");
    eo_kit::garages::pin_lights(false);
    eo_kit::garages::pin(false);
}

/// (`--garage-lights`) Every garage's deck fills: each luminaire over one piece of its own
/// storey, every piece inside the footprint, the pieces of a storey its whole deck (but the
/// half guard round it), and a storey's light (its luminaires' flux over its deck) the mean of
/// what they light it with one by one, at least the egress minimum.
#[test]
fn the_deck_fills_hold_their_luminaires_inside_the_footprint_at_their_mean_light() {
    use eo_kit::archetypes::parking_structure::{deck_fills, luminaires};
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    eo_kit::garages::pin(true);
    eo_kit::garages::pin_lights(false);
    let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
    let dark = plan_building(&kc.records[i], &kc.world, i as u32, 10.0).expect("plans");
    assert!(deck_fills(&dark.plan).is_empty(), "no fill without the switch");
    eo_kit::garages::pin_lights(true);
    let reg = eo_kit::garages::registry().unwrap();
    let lux = reg.egress_lux;
    let (mut garages, mut pieces, mut lamps, mut most, mut least, mut worst) = (0, 0, 0, 0, f64::MAX, 0.0f64);
    for (b, rec) in kc.records.iter().enumerate() {
        if !reg.garages.contains_key(&rec.key) || rec.polygon.len() < 3 {
            continue;
        }
        let Some(p) = plan_building(rec, &kc.world, b as u32, 10.0) else { continue };
        if p.classified.archetype != eo_kit::classify::PARKING_STRUCTURE {
            continue;
        }
        let (lum, fills) = (luminaires(&p.plan), deck_fills(&p.plan));
        if lum.is_empty() {
            continue;
        }
        garages += 1;
        pieces += fills.len();
        lamps += lum.len();
        let poly: Vec<[f64; 2]> = p.frame.polygon.iter().map(|q| [q.x, q.z]).collect();
        let area: f64 = { let n = poly.len(); (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum::<f64>().abs() / 2.0 };
        let perimeter: f64 = (0..poly.len()).map(|i| { let (a, b) = (poly[i], poly[(i + 1) % poly.len()]); (b[0] - a[0]).hypot(b[1] - a[1]) }).sum();
        let mut loose = 0;
        for l in &lum {
            let holders = fills.iter().filter(|f| f.storey == l.storey && f.holds(l.pos[0], l.pos[2])).count();
            assert!(holders <= 1, "{}: a luminaire of storey {} over {holders} pieces", rec.key, l.storey);
            loose += (holders == 0) as usize;
        }
        // (a corner cut off with its luminaire: a bent footprint's pieces kept few)
        assert!(loose * 20 <= lum.len(), "{}: {loose} of {} luminaires over no piece", rec.key, lum.len());
        worst = worst.max(loose as f64 / lum.len() as f64);
        let storeys: std::collections::BTreeSet<usize> = fills.iter().map(|f| f.storey).collect();
        for k in storeys {
            let mine: Vec<_> = fills.iter().filter(|f| f.storey == k).collect();
            most = most.max(mine.len());
            let covered: f64 = mine.iter().map(|f| f.area()).sum();
            // the deck less the half guard round it (to its first order: the perimeter's strip)
            let want = area - perimeter * 0.1;
            assert!(covered < want * 1.02 && covered > want * 0.9, "{}: storey {k}'s pieces cover {covered:.0} m2 of {want:.0}", rec.key);
            least = least.min(covered / want);
            let n = lum.iter().filter(|l| l.storey == k).count();
            assert!(mine.iter().all(|f| f.lamps == n && (f.lux - mine[0].lux).abs() < 1e-9), "{}: storey {k}: one light over its deck", rec.key);
            assert!(mine[0].lux >= lux, "{}: storey {k} filled at {:.1} lux, under the egress minimum {lux:.2}", rec.key, mine[0].lux);
        }
        for f in &fills {
            for [x, z] in f.corners() {
                let w = (0..poly.len()).map(|i| seg(poly[i], poly[(i + 1) % poly.len()], x, z)).fold(f64::MAX, f64::min);
                assert!(eo_street_free_inside(&poly, x, z) && w > 0.05, "{}: a piece of storey {} reaches {w:.3} m from the footprint's wall: {f:?} corners {:?} poly {poly:?}", rec.key, f.storey, f.corners());
            }
            assert!(f.y[1] > f.y[0] + 2.0, "{}: a piece's deck and soffit", rec.key);
        }
        if rec.key == "156123224" {
            // the ground deck's light against its luminaires one by one, over a lattice of its pieces
            let ground: Vec<_> = lum.iter().filter(|l| l.storey == 0).collect();
            let fill = fills.iter().find(|f| f.storey == 0).unwrap();
            let floor = fill.y[0];
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for q in &poly {
                lo = [lo[0].min(q[0]), lo[1].min(q[1])];
                hi = [hi[0].max(q[0]), hi[1].max(q[1])];
            }
            let (mut sum, mut samples) = (0.0, 0);
            let mut x = lo[0];
            while x < hi[0] {
                let mut z = lo[1];
                while z < hi[1] {
                    if fills.iter().any(|f| f.storey == 0 && f.holds(x, z)) {
                        sum += ground.iter().map(|l| {
                            let h = l.pos[1] - floor;
                            let d2 = h * h + (l.pos[0] - x).powi(2) + (l.pos[2] - z).powi(2);
                            l.candela * h * h / (d2 * d2)
                        }).sum::<f64>();
                        samples += 1;
                    }
                    z += 0.5;
                }
                x += 0.5;
            }
            let mean = sum / samples as f64;
            eprintln!("833 Mission St ground deck: {} luminaires, filled at {:.1} lux; one by one {mean:.1} lux mean at {samples} points", ground.len(), fill.lux);
            assert!((fill.lux / mean - 1.0).abs() < 0.1, "the fill {:.1} lux against the luminaires' mean {mean:.1}", fill.lux);
        }
    }
    eprintln!("{garages} garages: {lamps} luminaires over {pieces} deck pieces (at most {most} a storey), covering at least {:.1} % of a deck, leaving at most {:.1} % of a garage's luminaires over none", least * 100.0, worst * 100.0);
    assert!(garages > 20 && pieces >= garages);
    eo_kit::garages::pin_lights(false);
    eo_kit::garages::pin(false);
}

/// (`--garage-recorded-levels`) Where a garage's height is only the area's guess its decks come
/// from what is recorded: 833 Mission St its surveyed 6 storeys under the roof deck (7 parking
/// levels: its builder's five and two added, its stair tower's windows; the guess made it 9), a
/// supermarket's rooftop car park its 1 recorded storey (the guess: 9), a garage with a measured
/// height and one with recorded levels as before, a record of 19 storeys (a tower over its garage)
/// the guess still; off, every guess as before.
#[test]
fn a_guessed_garage_takes_its_recorded_storeys() {
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    eo_kit::garages::pin(true);
    let storeys = |key: &str| {
        let i = kc.records.iter().position(|r| r.key == key).unwrap_or_else(|| panic!("{key} is not in the city"));
        plan_building(&kc.records[i], &kc.world, i as u32, 0.0).expect("plans").classified.storeys as i64
    };
    let keys = ["156123224", "219058329", "24335195", "332238072", "288500670"];
    eo_kit::garages::pin_recorded_levels(false);
    let before: Vec<i64> = keys.iter().map(|k| storeys(k)).collect();
    eo_kit::garages::pin_recorded_levels(true);
    assert!(eo_kit::garages::cache_tag().contains("-levels-v"), "the kit tiles keyed on them");
    let after: Vec<i64> = keys.iter().map(|k| storeys(k)).collect();
    eprintln!("decks before {before:?}, after {after:?} ({keys:?})");
    assert_eq!((before[0], after[0]), (9, 6), "833 Mission St: the guess, then its survey");
    assert_eq!((before[1], after[1]), (9, 1), "the supermarket's rooftop car park: its recorded storey");
    assert_eq!(after[2], before[2], "a measured height keeps its decks");
    assert_eq!((before[3], after[3]), (10, 10), "recorded levels keep theirs");
    assert_eq!(after[4], before[4], "19 recorded storeys are a tower: the guess stays");
    // across the registry: no guessed garage left at the 9 the area gave every big footprint
    let reg = eo_kit::garages::registry().unwrap();
    let mut nine = 0;
    for (i, r) in kc.records.iter().enumerate() {
        if reg.garages.contains_key(&r.key) && r.height_guessed && r.recorded_storeys.is_some_and(|n| n <= eo_kit::garages::MAX_RECORDED_STOREYS) {
            let p = plan_building(r, &kc.world, i as u32, 0.0).expect("plans");
            nine += (p.classified.storeys as i64 == 9 && r.recorded_storeys != Some(9.0)) as usize;
        }
    }
    assert_eq!(nine, 0, "a guessed garage still 9 decks against its record");
    // back to the default (on) for the tests after this one in the process
    eo_kit::garages::pin_recorded_levels(true);
    eo_kit::garages::pin(false);
}

/// (`--garage-cores`) 833 Mission St gets its stair and lift cores in its longest wall: one near
/// each end, none more than `CORE_SPACING_M` apart, its three lift cores (its six elevators) the
/// ones nearest the middle; each inside the footprint with its doors' apron, clear of the ramp
/// strip and the portals, rising from the ground deck to a headhouse over the roof; on every deck
/// (the roof's too) a face with its doors; no column of the grid or luminaire in a core; a zone
/// kept clear for each; off, none.
#[test]
fn the_garage_gets_its_stair_and_lift_cores() {
    use eo_kit::archetypes::parking_structure::{keep_clear, Core, CORE_SPACING_M, DOOR_APRON_M};
    let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    eo_kit::garages::pin(true);
    eo_kit::garages::pin_lights(true);
    let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
    let plan = || plan_building(&kc.records[i], &kc.world, i as u32, 0.0).expect("plans");
    eo_kit::garages::pin_cores(false);
    let off = plan();
    assert!(!off.plan.parts.iter().any(|p| p.kind.starts_with("core")), "off: no core");
    eo_kit::garages::pin_cores(true);
    assert!(eo_kit::garages::cache_tag().contains("-cores-v"), "the kit tiles keyed on them");
    let p = plan();
    let a = p.plan.extra.get("archetype").unwrap();
    let cores: Vec<Core> = a.get("cores").and_then(|v| v.as_array()).unwrap().iter().map(|c| Core {
        edge: c["edge"].as_u64().unwrap() as usize,
        s: [c["s"][0].as_f64().unwrap(), c["s"][1].as_f64().unwrap()],
        w: [c["w"][0].as_f64().unwrap(), c["w"][1].as_f64().unwrap()],
        lift: c["lift"].as_bool().unwrap(),
        canopy: c["canopy"].as_bool().unwrap_or(false),
    }).collect();
    let e = p.frame.edges.iter().max_by(|a, b| a.length.total_cmp(&b.length)).unwrap();
    eprintln!("833 Mission St: {} cores ({} with lifts) along its {:.0} m wall: {:?}", cores.len(), cores.iter().filter(|c| c.lift).count(), e.length, cores.iter().map(|c| ((c.s[0] + c.s[1]) / 2.0).round()).collect::<Vec<_>>());
    assert!(cores.iter().all(|c| c.edge == e.index), "in the longest wall");
    assert_eq!(cores.iter().filter(|c| c.lift).count(), 3, "its three lift cores");
    let mut mids: Vec<f64> = cores.iter().map(|c| (c.s[0] + c.s[1]) / 2.0).collect();
    mids.sort_by(f64::total_cmp);
    assert!(mids.len() >= 4, "{} cores", mids.len());
    assert!(mids.windows(2).all(|w| w[1] - w[0] <= CORE_SPACING_M + 24.0 + 1e-6), "cores too far apart: {mids:?}");
    assert!(mids[0] < 0.2 * e.length && mids[mids.len() - 1] > 0.8 * e.length, "one near each end: {mids:?}");
    let lift_mid: Vec<f64> = cores.iter().filter(|c| c.lift).map(|c| ((c.s[0] + c.s[1]) / 2.0 - e.length / 2.0).abs()).collect();
    let stair_mid: Vec<f64> = cores.iter().filter(|c| !c.lift).map(|c| ((c.s[0] + c.s[1]) / 2.0 - e.length / 2.0).abs()).collect();
    assert!(lift_mid.iter().cloned().fold(0.0, f64::max) <= stair_mid.iter().cloned().fold(f64::MAX, f64::min) + 1e-6, "the lifts nearest the middle");
    let ring: Vec<[f64; 2]> = p.frame.polygon.iter().map(|q| [q.x, q.z]).collect();
    let zones = keep_clear(&p.plan, &p.frame);
    let top = p.plan.storeys.len();
    let roof = p.plan.base_y + p.plan.storeys.last().unwrap().y1;
    for c in &cores {
        for (s, w) in [(c.s[0], c.w[0] - DOOR_APRON_M), (c.s[1], c.w[0] - DOOR_APRON_M), (c.s[0], c.w[1]), (c.s[1], c.w[1])] {
            let (x, z) = e.basis.at(s, w);
            assert!(eo_street_free_inside(&ring, x, z), "a core or its apron outside the footprint");
        }
        let mid = { let (x, z) = e.basis.at((c.s[0] + c.s[1]) / 2.0, (c.w[0] + c.w[1]) / 2.0); [x, z] };
        assert!(zones.iter().any(|zn| zn.decks == (0..=top) && c.holds(&p.frame, mid, 0.0)), "a zone kept clear for it");
    }
    let parts = |k: &'static str| p.plan.parts.iter().filter(move |q| q.kind == k);
    // walls from the ground deck to over the roof; a face with doors on every deck and the roof
    assert!(parts("core-wall").all(|q| q.y0 <= p.plan.base_y + 1e-6 || q.y0 >= roof), "walls from the ground");
    assert!(parts("core-wall").any(|q| q.y1 > roof + 2.5), "a headhouse over the roof");
    for k in 0..=top {
        let doors = parts("core-door").filter(|q| q.meta.get("storey").and_then(|v| v.as_u64()) == Some(k as u64)).count();
        assert_eq!(doors, cores.iter().map(|c| if c.lift { 3 } else { 1 }).sum::<usize>(), "deck {k}: every core's doors");
    }
    // the lift lobbies: on every deck a sign over the lift doors and bollards along the lobby; the
    // roof's curved canopy over the middle lift core alone
    let lifts = cores.iter().filter(|c| c.lift).count();
    for k in 0..=top {
        let at = |kind: &'static str| parts(kind).filter(|q| q.meta.get("storey").and_then(|v| v.as_u64()) == Some(k as u64)).count();
        assert_eq!(at("lobby-sign"), lifts, "deck {k}: a sign a lift lobby");
        assert!(at("bollard") >= 3 * lifts, "deck {k}: {} bollards", at("bollard"));
    }
    assert_eq!(cores.iter().filter(|c| c.canopy).count(), 1, "one curved canopy");
    assert_eq!(parts("canopy").count(), 1);
    assert!(parts("canopy").all(|q| q.y0 > roof + 2.5), "the canopy over the roof deck");
    // nothing of the grid or the lights inside a core
    for q in p.plan.parts.iter().filter(|q| q.kind == "column" || q.kind == "luminaire") {
        assert!(!cores.iter().any(|c| c.holds(&p.frame, q.basis.origin, 0.0)), "a {} in a core", q.kind);
    }
    eo_kit::garages::pin_cores(true);
    eo_kit::garages::pin(false);
}

fn eo_street_free_inside(ring: &[[f64; 2]], x: f64, z: f64) -> bool {
    let mut c = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > z) != (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

fn seg(a: [f64; 2], b: [f64; 2], x: f64, z: f64) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 1e-12 { (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (x - a[0] - t * dx).hypot(z - a[1] - t * dz)
}
