//! `--kit-relief`: opt-in, keyed, byte-identical off, deterministic on, and it
//! dresses the roofs it should without pushing vertices into the clamp.
//! One test in its own binary: the switch is a process-wide static.

use eo_kit::city::KitCity;
use eo_kit::pipeline::{Planned, build_rung, plan_building, rung_parts};
use eo_kit::relief;

fn bytes(p: &Planned) -> Vec<u8> {
    let mut out = vec![];
    for rung in [0, 1, 2] {
        let m = build_rung(p, rung);
        for (name, tint, sink) in &m.groups {
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&tint.unwrap_or(u32::MAX).to_le_bytes());
            for v in &sink.positions {
                for c in v {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            for n in &sink.normals {
                for c in n {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            for i in &sink.indices {
                out.extend_from_slice(&i.to_le_bytes());
            }
        }
    }
    out
}

#[test]
fn kit_relief_is_opt_in_keyed_identical_off_and_dresses_the_roofs() {
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    // the play look's kit: facade clutter at level 1, typology detail on
    eo_kit::clutter::set_level(1);
    eo_kit::typology::set_detail(true);
    let picks: Vec<usize> = (0..kc.records.len()).step_by(211).filter(|i| !kc.excluded.contains(i)).collect();
    assert!(picks.len() > 500, "{} buildings", picks.len());
    let plan = |i: usize| plan_building(&kc.records[i], &kc.world, i as u32, 12.5);

    // Off (the default): no tag, no relief part.
    relief::set_enabled(false);
    assert!(!eo_kit::rules_cache_tag().contains("kit-relief"));
    let off: Vec<Option<(Vec<u8>, usize)>> = picks
        .iter()
        .map(|&i| {
            let p = plan(i)?;
            assert!(!p.plan.parts.iter().any(|q| q.meta.get("relief").is_some()), "a relief part with the switch off");
            Some((bytes(&p), build_rung(&p, 0).clamped_vertices))
        })
        .collect();

    // On: tagged, deterministic, and the roofs dressed.
    relief::set_enabled(true);
    assert!(eo_kit::rules_cache_tag().contains("kit-relief-v1"));
    let (mut copings, mut curbs, mut fans, mut flashing, mut runs) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut extra_clamped, mut grown, mut tris_off, mut tris_on) = (0i64, 0usize, 0usize, 0usize);
    for (k, &i) in picks.iter().enumerate() {
        let Some(p) = plan(i) else {
            assert!(off[k].is_none(), "the relief must not stop a building planning");
            continue;
        };
        let again = plan(i).unwrap();
        assert_eq!(bytes(&p), bytes(&again), "the relief is deterministic");
        for q in &p.plan.parts {
            let name = q.meta.get("part").and_then(|v| v.as_str()).unwrap_or("");
            copings += usize::from(q.kind == "coping" && q.meta.get("bevel").is_some());
            curbs += usize::from(q.kind == "relief-curb");
            fans += usize::from(q.kind == "relief-fan");
            flashing += usize::from(q.kind == "relief-flashing");
            runs += usize::from(name == "line-run");
        }
        // rung 2 keeps no sub-decimetre relief
        assert!(!rung_parts(&p, 2).iter().any(|q| q.kind == "roof-plant-detail" && q.meta.get("relief").is_some()));
        let m0 = build_rung(&p, 0);
        for g in &m0.groups {
            assert!(g.2.positions.iter().all(|v| v.iter().all(|c| c.is_finite())), "finite positions");
            assert!(g.2.normals.iter().all(|n| n.iter().all(|c| c.is_finite()) && (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-3), "unit normals");
        }
        let (_, c_off) = off[k].as_ref().expect("planned off too");
        extra_clamped += m0.clamped_vertices as i64 - *c_off as i64;
        let b_off = build_rung(&{
            relief::set_enabled(false);
            let q = plan(i).unwrap();
            relief::set_enabled(true);
            q
        }, 0)
        .triangles();
        tris_off += b_off;
        tris_on += m0.triangles();
        grown += usize::from(m0.triangles() > b_off);
    }
    eprintln!(
        "{} buildings: copings {copings}, curbs and rails {curbs}, fans {fans}, flashing {flashing}, line runs {runs}; {grown} grew; rung 0 triangles {tris_off} -> {tris_on} ({:+.1} %); extra clamped vertices {extra_clamped}",
        picks.len(),
        100.0 * (tris_on as f64 / tris_off as f64 - 1.0)
    );
    assert!(copings > 200 && curbs > 50 && fans > 50 && flashing > 200 && runs > 20);
    assert!(tris_on as f64 <= tris_off as f64 * 1.3, "rung 0 grows at most 30 %");
    assert!(extra_clamped <= 0, "the relief pushes no vertex into the plan clamp ({extra_clamped})");

    // Off again: the cook is the one before.
    relief::set_enabled(false);
    for (k, &i) in picks.iter().enumerate() {
        if let (Some(p), Some((b, _))) = (plan(i), &off[k]) {
            assert!(&bytes(&p) == b, "off is byte-identical after the switch was on");
        }
    }
}
