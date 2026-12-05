//! The kit's cook over a sample of the city, as the play look cooks it (facade
//! clutter 1, typology detail on): a SHA-256 of every rung's bytes, triangle and
//! vertex counts per rung, and the cook time. With `--kit-relief` the relief
//! (`relief.rs`) is on; run it without on two builds to show that the cook with
//! the switch off is byte-identical. A census, not a test.
//!
//!   cargo run --release -p eo-kit --example relief_census -- [step] [--kit-relief]

use eo_kit::city::KitCity;
use eo_kit::pipeline::{build_rung, plan_building};
use sha2::{Digest, Sha256};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step: usize = args.iter().find_map(|a| a.parse().ok()).unwrap_or(41);
    let relief = args.iter().any(|a| a == "--kit-relief");
    eo_kit::clutter::set_level(1);
    eo_kit::typology::set_detail(true);
    eo_kit::relief::set_enabled(relief);
    eprintln!("step {step}, relief {relief}, rules tag {:?}", eo_kit::rules_cache_tag());
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let picks: Vec<usize> = (0..kc.records.len()).step_by(step).filter(|i| !kc.excluded.contains(i)).collect();
    let mut h = Sha256::new();
    let (mut tris, mut verts) = ([0usize; 3], [0usize; 3]);
    let mut planned = 0usize;
    let t = std::time::Instant::now();
    for &i in &picks {
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 12.5) else { continue };
        planned += 1;
        for rung in [0u32, 1, 2] {
            let m = build_rung(&p, rung);
            tris[rung as usize] += m.triangles();
            verts[rung as usize] += m.vertices();
            for (name, tint, sink) in &m.groups {
                h.update(name.as_bytes());
                h.update(tint.unwrap_or(u32::MAX).to_le_bytes());
                for v in &sink.positions {
                    for c in v {
                        h.update(c.to_le_bytes());
                    }
                }
                for n in &sink.normals {
                    for c in n {
                        h.update(c.to_le_bytes());
                    }
                }
                for i in &sink.indices {
                    h.update(i.to_le_bytes());
                }
            }
            for g in &m.glow {
                h.update([*g]);
            }
            for l in &m.letters {
                for b in l {
                    h.update(b);
                }
            }
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    if std::env::var("RELIEF_BREAKDOWN").is_ok() {
        // triangles and vertices of each relief part kind / name at rungs 0 and 2
        let mut by: std::collections::BTreeMap<(u32, String), (usize, usize, usize)> = Default::default();
        for &i in &picks {
            let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 12.5) else { continue };
            for rung in [0u32, 2] {
                let parts = eo_kit::pipeline::rung_parts(&p, rung);
                let mut clamp = eo_kit::mesh::Clamp::new(&p.plan, &p.frame);
                for part in &parts {
                    let relief = part.meta.get("relief").is_some();
                    if !relief {
                        continue;
                    }
                    let name = part.meta.get("part").and_then(|v| v.as_str()).unwrap_or(&part.kind).to_string();
                    let mut sink = eo_kit::mesh::Sink::default();
                    eo_kit::mesh::emit_part(&mut sink, part, &mut clamp);
                    let e = by.entry((rung, format!("{} {}", part.kind, name))).or_default();
                    e.0 += 1;
                    e.1 += sink.triangles();
                    e.2 += sink.positions.len();
                }
            }
        }
        let mut rows: Vec<_> = by.into_iter().collect();
        rows.sort_by(|a, b| (a.0.0, b.1.1).cmp(&(b.0.0, a.1.1)));
        for ((rung, k), (n, t, v)) in rows {
            println!("rung {rung} {k:40} parts {n:7} tris {t:8} verts {v:8}");
        }
    }
    let d = h.finalize();
    let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
    println!("buildings {planned} of {} picked", picks.len());
    for r in 0..3 {
        println!("rung {r}: {} triangles ({:.0}/building), {} vertices ({:.0}/building)", tris[r], tris[r] as f64 / planned as f64, verts[r], verts[r] as f64 / planned as f64);
    }
    println!("cook {ms:.0} ms ({:.2} ms a building, plan + 3 rungs, one thread)", ms / planned as f64);
    println!("digest {hex}");
}
