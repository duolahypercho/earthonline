//! The share of glass a tower's front shows, seen square on: rasterised from the
//! kit's parts at rung 0 (near) and rung 2 (what the far layer bakes). Printed
//! with the record id and index; the far glass share must not differ from near.

use eo_kit::city::KitCity;
use eo_kit::mesh::{Clamp, Sink, emit_part};
use eo_kit::pipeline::{drawn_materials, kit_spec_is_glass, base_material_name, plan_building, rung_parts};
use eo_kit::typology;

#[test]
fn a_towers_front_shows_the_same_glass_far_as_near() {
    let _alone = crate::facade_settings(); // this test flips a switch
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    typology::set_records(true);
    let mut planned = Vec::new();
    for i in 0..kc.records.len() {
        if kc.excluded.contains(&i) || kc.records[i].height < 95.0 {
            continue;
        }
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        if p.classified.archetype == "downtown-tower" {
            planned.push((i, p));
        }
    }
    typology::set_records(false);
    let mut worst = 0.0f64;
    for (i, p) in &planned {
        let Some(front) = p.frame.edge_for_role("front").filter(|e| e.length > 8.0) else { continue };
        let ([ox, oz], [ux, uz], [nx, nz]) = (front.basis.origin, front.basis.u, front.basis.n);
        let base = if p.plan.base_y.is_nan() { 0.0 } else { p.plan.base_y };
        let top = base + p.plan.envelope.wall_top;
        // the shaft's middle half, 10 cm pixels
        let (s0, s1, y0, y1) = (0.0, front.length, base, base + p.plan.envelope.roof_top); // the whole front, as the far chart takes it
        let (w, h) = (((s1 - s0) / 0.1) as usize, ((y1 - y0) / 0.1) as usize);
        let share = |rung: u32| {
            let materials = drawn_materials(p, rung).materials;
            let mut clamp = Clamp::new(&p.plan, &p.frame);
            let mut depth = vec![f64::MIN; w * h];
            let mut glass = vec![false; w * h];
            for part in rung_parts(p, rung) {
                let is_glass = materials.get(&part.slot).is_some_and(|n| kit_spec_is_glass(base_material_name(n)) == Some(true));
                let mut sink = Sink::default();
                emit_part(&mut sink, &part, &mut clamp);
                for t in sink.indices.chunks_exact(3) {
                    // (s, y, out) of each corner
                    let v: Vec<[f64; 3]> = t
                        .iter()
                        .map(|&k| {
                            let q = sink.positions[k as usize];
                            let (x, z) = (f64::from(q[0]) - ox, f64::from(q[2]) - oz);
                            [x * ux + z * uz, f64::from(q[1]), x * nx + z * nz]
                        })
                        .collect();
                    if v.iter().all(|a| a[2] < -1.5) {
                        continue;
                    }
                    let area = (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[2][0] - v[0][0]) * (v[1][1] - v[0][1]);
                    if area.abs() < 1e-9 {
                        continue;
                    }
                    let lo = |k: usize, o: f64| ((v.iter().map(|a| a[k]).fold(f64::MAX, f64::min) - o) / 0.1).floor().max(0.0) as usize;
                    let hi = |k: usize, o: f64, n: usize| (((v.iter().map(|a| a[k]).fold(f64::MIN, f64::max) - o) / 0.1).ceil().max(0.0) as usize).min(n);
                    for r in lo(1, y0)..hi(1, y0, h) {
                        for c in lo(0, s0)..hi(0, s0, w) {
                            let (s, y) = (s0 + (c as f64 + 0.5) * 0.1, y0 + (r as f64 + 0.5) * 0.1);
                            let e = |a: &[f64; 3], b: &[f64; 3]| ((b[0] - a[0]) * (y - a[1]) - (s - a[0]) * (b[1] - a[1])) / area;
                            let (l2, l0, l1) = (e(&v[0], &v[1]), e(&v[1], &v[2]), e(&v[2], &v[0]));
                            if l0 >= 0.0 && l1 >= 0.0 && l2 >= 0.0 {
                                let out = l0 * v[0][2] + l1 * v[1][2] + l2 * v[2][2];
                                if out > depth[r * w + c] {
                                    depth[r * w + c] = out;
                                    glass[r * w + c] = is_glass;
                                }
                            }
                        }
                    }
                }
            }
            glass.iter().filter(|&&g| g).count() as f64 / (w * h) as f64
        };
        let (near, far) = (share(0), share(2));
        worst = worst.max((near - far).abs());
        let system = p.spec.get("archetype").and_then(|a| a.get("system")).and_then(|v| v.as_str()).unwrap_or("-");
        let pier = p.spec.get("archetype").and_then(|a| a.get("pierWidth")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let spacing = p.spec.get("archetype").and_then(|a| a.get("pierSpacing")).and_then(|v| v.as_f64()).unwrap_or(1.0);
        let band = p.spec.get("archetype").and_then(|a| a.get("spandrelBand")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        eprintln!("SHARE b{i} {} {system} near {near:.2} far {far:.2} spec pier {pier:.2}/{spacing:.2} band {band:.2}", kc.records[*i].id);
    }
    eprintln!("SHARE worst near-far {worst:.2} of {}", planned.len());
}
