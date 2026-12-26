//! A tower's drawn blinds, on the city's own towers.

use eo_kit::city::KitCity;
use eo_kit::js::JExt;
use eo_kit::pipeline::plan_building;

/// Every blind's plate ends behind a floor's band or at the head of the glass, never in the open
/// below it, and no two of one floor are near enough for the bake to make one window of them.
#[test]
fn a_blind_hangs_from_behind_the_band() {
    let _settings = crate::facade_settings();
    eo_kit::typology::set_detail(true);
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    let (mut blinds, mut towers) = (0, 0);
    for i in (0..kc.records.len()).filter(|i| !kc.excluded.contains(i)) {
        if towers == 40 {
            break;
        }
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 14.5).filter(|p| p.classified.archetype == "downtown-tower") else { continue };
        let of = |kind: &'static str| p.plan.parts.iter().filter(move |q| q.kind == kind);
        let plates: Vec<_> = of("window-blind").filter(|q| q.meta.s("part") == Some("window-blind")).collect();
        towers += usize::from(!plates.is_empty());
        blinds += plates.len();
        for (n, a) in plates.iter().enumerate() {
            let behind = of("floor-band").any(|b| b.edge == a.edge && b.y0 + 0.2 < a.y1 && a.y1 < b.y1);
            let at_head = of("glass").any(|g| g.edge == a.edge && (g.y1 - a.y1).abs() < 0.12);
            assert!(behind || at_head, "record {i}: a blind ends in the open at {:.2} m", a.y1);
            for b in &plates[n + 1..] {
                let apart = (b.s0 - a.s1).max(a.s0 - b.s1);
                assert!(a.edge != b.edge || (a.y1 - b.y1).abs() > 0.5 || apart >= 0.1399, "record {i}: two blinds {apart:.3} m apart");
            }
        }
    }
    println!("{blinds} blinds on {towers} towers");
    assert!(blinds > 200, "{blinds} blinds on {towers} towers");
}
