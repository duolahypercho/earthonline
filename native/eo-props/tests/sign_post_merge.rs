//! One pole per spot (`signs::set_merge_posts`, eo-app `--no-sign-post-merge`): the SFMTA
//! inventory lists one physical pole's signs under several records, and each stood its own
//! post a few centimetres from the others. Merged, no two posts of a tile stand within the merge radius,
//! and every plate the unmerged plan drew is still drawn (on the pole that took it) but for a
//! repeat of a plate the pole already carries. Its own binary: the switch is process-wide.
use eo_props::{Model, Prop};

/// SoMa and downtown tiles, among them the sign capture card's STOP (1953.7, -622.1), which
/// stood three posts within 0.15 m.
const SITES: [[f64; 2]; 4] = [[1953.7, -622.1], [2274.0, -2379.0], [1600.0, -400.0], [509.5, 780.0]];

fn plan(w: &eo_props::PropsWorld, keys: &[(i32, i32)]) -> Vec<Prop> {
    keys.iter().flat_map(|&k| eo_props::signs::plan_tile(w, k)).collect()
}

#[test]
fn one_pole_per_spot_keeps_every_plate() {
    let _switches = crate::furniture_switches();
    let paths = eo_data::DataPaths::discover().unwrap();
    let w = eo_props::load_world(&paths).unwrap();
    let mut keys: Vec<(i32, i32)> = SITES
        .iter()
        .flat_map(|s| {
            let k = eo_street::tile_key(s[0], s[1]);
            (-1..=1).flat_map(move |dz| (-1..=1).map(move |dx| (k.0 + dx, k.1 + dz)))
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    assert!(!eo_props::signs::merge_posts(), "off in the library unless set");
    let off = plan(&w, &keys);
    eo_props::signs::set_merge_posts(true);
    let on = plan(&w, &keys);
    eo_props::signs::set_merge_posts(false);
    let posts = |v: &[Prop]| v.iter().filter(|p| p.model == Model::SignPost).map(|p| [p.pos[0], p.pos[2]]).collect::<Vec<_>>();
    let near = |v: &[[f64; 2]], r: f64| (0..v.len()).map(|i| v[i + 1..].iter().filter(|q| (q[0] - v[i][0]).hypot(q[1] - v[i][1]) <= r).count()).sum::<usize>();
    let (p_off, p_on) = (posts(&off), posts(&on));
    println!("posts {} -> {}, posts within 0.9 m of another {} -> {}", p_off.len(), p_on.len(), near(&p_off, 0.9), near(&p_on, 0.9));
    assert!(near(&p_off, 0.9) > 0, "the sample no longer shows stacked posts");
    // posts are planned per tile of their listed point: two whose listed points lie in
    // neighbouring tiles are not merged (0.7 % of the stacked posts city-wide, pole_gaps).
    assert!(near(&p_on, 0.9) * 20 <= near(&p_off, 0.9), "posts within the merge radius: {} of {}", near(&p_on, 0.9), near(&p_off, 0.9));
    assert!(p_on.len() < p_off.len());
    // every plate is still drawn: the same face, facing the same way (20 deg), within a metre of where it stood.
    let plates = |v: &[Prop]| v.iter().filter(|p| p.model == Model::SignPlate).copied().collect::<Vec<_>>();
    let (q_off, q_on) = (plates(&off), plates(&on));
    let gap = |a: f64, b: f64| {
        let d = (a - b).rem_euclid(std::f64::consts::TAU);
        d.min(std::f64::consts::TAU - d)
    };
    for p in &q_off {
        assert!(
            q_on.iter().any(|q| q.variant == p.variant && gap(q.yaw, p.yaw) <= 20f64.to_radians() && (q.pos[0] - p.pos[0]).hypot(q.pos[2] - p.pos[2]) <= 1.0),
            "plate {} at {:?} lost",
            p.variant,
            p.pos
        );
    }
    // and every plate hangs on a post: its foot on a post's face.
    let r = w.js.consts["signPostRadiusM"].as_f64().unwrap();
    for q in &q_on {
        assert!(p_on.iter().any(|p| ((q.pos[0] - p[0]).hypot(q.pos[2] - p[1]) - r).abs() < 1e-6), "plate {} at {:?} on no post", q.variant, q.pos);
    }
}

#[test]
fn embarcadero_hero3_clean_sign_stacks_and_kill_switch_parity() {
    let _switches = crate::furniture_switches();
    let prev_corridor = eo_landmarks::features::corridor_plaza_arch();
    eo_landmarks::features::set_corridor_plaza_arch(false);

    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let grid = std::sync::Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    let js = std::sync::Arc::new(eo_props::JsProps::load().unwrap());

    let mut o = eo_street::StreetOptions::load().unwrap();
    o.streetscape = true;
    o.procedural_signs = true;
    let lift = o.open_ground_lift;
    let street = std::sync::Arc::new(eo_street::StreetWorld::build(
        o,
        eo_street::StreetCity::load().unwrap(),
        eo_street::Terrain { grid, carpet_lift: lift },
        eo_street::BuildingIndex::new(rings),
    ));
    street.prebuild_streetscape_topology(Some(&city));
    let w = eo_props::PropsWorld::new(street, js, std);

    let keys = [(17, -16), (17, -15)];
    let s = eo_data::groundscale::scale();

    // 1. Baseline parity (`aged_signs = false`, `corridor_plaza_arch = false`): deterministic & matches off twice.
    eo_props::signs::set_merge_posts(true);
    eo_props::signs::set_aged_signs(false);
    let baseline_a: Vec<Prop> = keys.iter().flat_map(|&k| eo_props::signs::plan_tile(&w, k)).collect();

    // 2. Clean sign stacks active (`aged_signs = true`): verify ZERO 5-plate collisions, ZERO vertical overlap,
    //    ZERO duplicate bayside curb poles `< 1.5 m` apart in front of the Ferry Building west pavilion (`hero3`),
    //    and preserve `card7a`'s orthogonal center-median sign pair.
    eo_props::signs::set_aged_signs(true);
    let mut bayside_posts = vec![];
    let mut median_posts = vec![];
    for &k in &keys {
        for pp in eo_props::signs::plan_posts(&w, k, true) {
            let (u, v) = eo_props::embarcadero_props::ferry_uv(pp.seat[0], pp.seat[1]);
            let (us, vs) = (u / s, v / s);
            if !(80.0..=118.0).contains(&us) {
                continue;
            }
            let plates: Vec<&Prop> = pp.props.iter().filter(|p| p.model == Model::SignPlate).collect();
            if (15.0..=25.0).contains(&vs) {
                assert!(
                    plates.len() <= 2,
                    "hero3 bayside post #{} at u={us:.2} carries {} plates (must be <= 2, no 5-plate stack)",
                    pp.index,
                    plates.len()
                );
                assert!(
                    pp.top <= 3.61,
                    "hero3 bayside post #{} at u={us:.2} top={:.2} m exceeds CA MUTCD urban cap",
                    pp.index,
                    pp.top
                );
                // Every pair of plates on the same pole must be strictly vertically separated by >= 0.05 m.
                for i in 0..plates.len() {
                    let y0_a = plates[i].pos[1] - plates[i].scale[1] as f64 * 0.5;
                    let y1_a = plates[i].pos[1] + plates[i].scale[1] as f64 * 0.5;
                    for p_b in &plates[i + 1..] {
                        let y0_b = p_b.pos[1] - p_b.scale[1] as f64 * 0.5;
                        let y1_b = p_b.pos[1] + p_b.scale[1] as f64 * 0.5;
                        let gap = (y0_a - y1_b).max(y0_b - y1_a);
                        assert!(
                            gap >= 0.05,
                            "hero3 post #{} at u={us:.2} plates overlap/touch (gap={gap:.3} m < 0.05 m)",
                            pp.index
                        );
                    }
                }
                bayside_posts.push((us, vs, pp.seat, pp.index, plates.len()));
            } else if (35.0..=42.0).contains(&vs) {
                median_posts.push((us, vs, pp.index, plates.len()));
            }
        }
    }
    bayside_posts.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(
        bayside_posts.len() >= 4,
        "expected authentic Embarcadero bayside curb signs in hero3 span, got {}",
        bayside_posts.len()
    );
    for i in 0..bayside_posts.len() {
        for j in (i + 1)..bayside_posts.len() {
            let d = (bayside_posts[i].2[0] - bayside_posts[j].2[0])
                .hypot(bayside_posts[i].2[1] - bayside_posts[j].2[1])
                / s;
            assert!(
                d >= 1.50,
                "duplicate bayside curb poles #{} (u={:.2}) and #{} (u={:.2}) jammed {d:.2} m apart (< 1.50 m)",
                bayside_posts[i].3,
                bayside_posts[i].0,
                bayside_posts[j].3,
                bayside_posts[j].0
            );
        }
    }
    // `card7a` foreground median keeps both the 2-plate `regulatory`+`bikeGuide` pole and the orthogonal `pedestrian` pole.
    assert!(
        median_posts.iter().any(|p| p.2 == 5480 && p.3 == 2),
        "card7a regulatory+bikeGuide pole (#5480) must remain intact with 2 plates"
    );
    assert!(
        median_posts.iter().any(|p| p.2 == 5487 && p.3 == 1),
        "card7a orthogonal pedestrian diamond pole (#5487) must remain intact"
    );

    // 3. Turning `--no-aged-signs` restores exact bit-identical baseline output!
    eo_props::signs::set_aged_signs(false);
    let baseline_b: Vec<Prop> = keys.iter().flat_map(|&k| eo_props::signs::plan_tile(&w, k)).collect();
    assert_eq!(baseline_a.len(), baseline_b.len(), "--no-aged-signs must restore exact baseline prop count");
    for (a, b) in baseline_a.iter().zip(baseline_b.iter()) {
        assert_eq!(a.model, b.model);
        assert_eq!(a.variant, b.variant);
        assert_eq!(a.pos.map(f64::to_bits), b.pos.map(f64::to_bits));
        assert_eq!(a.yaw.to_bits(), b.yaw.to_bits());
        assert_eq!(a.scale.map(f32::to_bits), b.scale.map(f32::to_bits));
    }

    eo_props::signs::set_merge_posts(false);
    eo_landmarks::features::set_corridor_plaza_arch(prev_corridor);
}
