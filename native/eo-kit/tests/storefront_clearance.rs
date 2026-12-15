//! Storefront fascia sign clearance & frontage base plinth regression tests (Card 1 Pin 6).

use eo_kit::city::KitCity;
use eo_kit::clutter;
use eo_kit::pipeline::{build_rung_with, plan_building};

#[test]
fn market_st_256969672_studio_fascia_is_unobstructed_and_grounded() {
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let _settings = crate::facade_settings();
    eo_kit::typology::set_detail(true);
    eo_kit::clutter::set_level(1);

    let idx = kc.records.iter().position(|r| r.id.ends_with("256969672")).expect("256969672");
    let rec = &kc.records[idx];
    let p = plan_building(rec, &kc.world, idx as u32, 2.37).expect("plan 256969672");

    // 1. Shop cornice on Market St edge 2 clears every fascia signband cleanly.
    let bands: Vec<_> = p.plan.parts.iter().filter(|q| q.edge == Some(2) && q.kind == "signband").collect();
    let cornices: Vec<_> = p
        .plan
        .parts
        .iter()
        .filter(|q| q.edge == Some(2) && q.kind == "cornice" && q.meta.get("part").and_then(|v| v.as_str()) == Some("shop-cornice"))
        .collect();
    assert!(!bands.is_empty(), "256969672 edge 2 has storefront signbands");
    assert!(!cornices.is_empty(), "256969672 edge 2 has shop-cornice");
    for b in &bands {
        for c in &cornices {
            assert!(b.y1 < c.y0 + 1e-6, "signband y1={:.3} must sit strictly below shop-cornice y0={:.3}", b.y1, c.y0);
        }
    }

    // 2. Grounded stepped stone/concrete frontage base apron plinths exist along edge 2 storefronts.
    let plinths: Vec<_> = p.plan.parts.iter().filter(|q| q.edge == Some(2) && q.kind == "plinth" && q.slot == "base").collect();
    assert!(plinths.len() >= 10, "expected grounded frontage plinth profiles on edge 2, got {}", plinths.len());
    for pl in &plinths {
        assert!(pl.w1 >= 0.14 && pl.w1 <= 0.16, "frontage apron projection {:.3} m out of expected range", pl.w1);
    }

    // 3. Zero roll-down shutter coil boxes block any fascia sign face on edge 2 (STUDIO tenancies 2 & 4).
    let cp = clutter::plan(&p, 1);
    let sign_faces: Vec<_> = cp.boxes.iter().filter(|(k, e, _, _)| *k == "sign-face" && *e == 2).collect();
    let shutters: Vec<_> = cp.boxes.iter().filter(|(k, e, _, _)| *k == "shutter" && *e == 2).collect();
    assert!(sign_faces.len() >= 6, "expected Market St fascia signs, got {}", sign_faces.len());
    for (_, _, _, sb) in &shutters {
        for (_, _, _, sf) in &sign_faces {
            let s_overlap = sb.s1 > sf.s0 && sb.s0 < sf.s1;
            let y_overlap = sb.y1 > sf.y0 - 0.04 && sb.y0 < sf.y1 + 0.04;
            assert!(!(s_overlap && y_overlap), "shutter {sb:?} occludes fascia sign {sf:?}");
        }
    }

    // 4. Mesh builds with finite vertices, unit normals, and zero clamped vertices on any plinth/sign part.
    let mesh = build_rung_with(&p, 0, 1);
    for pl in &plinths {
        let mut cl = eo_kit::mesh::Clamp::new(&p.plan, &p.frame);
        let mut sk = eo_kit::mesh::Sink::default();
        eo_kit::mesh::emit_part(&mut sk, pl, &mut cl);
        assert_eq!(cl.clamped, 0, "plinth part {:?} pushed vertices into plan clamp", pl.id);
    }
    for (_, _, sk) in &mesh.groups {
        assert!(sk.positions.iter().all(|v| v.iter().all(|c| c.is_finite())));
        assert!(sk.normals.iter().all(|n| n.iter().all(|c| c.is_finite()) && (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-3));
    }
    eprintln!(
        "256969672 edge 2: {} signbands, {} sign-faces, {} shutters, {} base plinths, rung0 {} tris (total clamped {})",
        bands.len(),
        sign_faces.len(),
        shutters.len(),
        plinths.len(),
        mesh.triangles(),
        mesh.clamped_vertices
    );
}

#[test]
fn citywide_shutters_never_occlude_fascia_signs() {
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let _settings = crate::facade_settings();
    eo_kit::typology::set_detail(true);
    let mut checked = 0usize;
    let mut signs = 0usize;
    let mut shutters = 0usize;
    for i in (0..kc.records.len()).step_by(41) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 3.0) else { continue };
        checked += 1;
        let cp = clutter::plan(&p, 1);
        let sfs: Vec<_> = cp.boxes.iter().filter(|(k, _, _, _)| *k == "sign-face").collect();
        let shs: Vec<_> = cp.boxes.iter().filter(|(k, _, _, _)| *k == "shutter").collect();
        signs += sfs.len();
        shutters += shs.len();
        for (_, se, _, sb) in &shs {
            for (_, fe, _, sf) in &sfs {
                if se != fe {
                    continue;
                }
                let s_overlap = sb.s1 > sf.s0 && sb.s0 < sf.s1;
                let y_overlap = sb.y1 > sf.y0 && sb.y0 < sf.y1;
                assert!(!(s_overlap && y_overlap), "#{i} edge {se}: shutter {sb:?} occludes sign-face {sf:?}");
            }
        }
    }
    eprintln!("citywide clearance: {checked} buildings, {signs} sign-faces, {shutters} shutter boxes, 0 occlusions");
    assert!(signs > 50, "expected >50 sign faces, got {signs}");
    assert!(shutters > 0, "expected shutters to remain on unsigned bays");
}
