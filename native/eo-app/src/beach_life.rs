//! Visitor staging in the city's one-to-one plan. These are recreational
//! positions selected on the local shore field, not surveyed permanent fixtures.
use eo_landmarks::{
    dolores_life::{self, BlanketSite},
    set::Structure,
};
use eo_props::boats::{Body, Moored};
use eo_water::field::ShoreField;
use glam::DVec2;

#[derive(Clone, Copy)]
pub struct Picnic {
    pub site: BlanketSite,
    pub centre: DVec2,
    pub sea: DVec2,
}

// Small knots on the upper sand separated by long open stretches. The second
// coordinate is south. Validate again against this run's pressed terrain.
const SITES: &[[f64; 2]] = &[
    // Crissy Field, West Bluff to East Beach
    [-4240., -3093.],
    [-4160., -3046.],
    [-4110., -3025.],
    [-4100., -3016.],
    [-4050., -3002.],
    [-3998., -2982.],
    [-3880., -2946.],
    [-3780., -2957.],
    [-3760., -2955.],
    [-3752., -2950.],
    [-3720., -2952.],
    [-3640., -2969.],
    [-3580., -2982.],
    [-3522., -2993.],
    [-3480., -3002.],
    [-3360., -3035.],
    [-3330., -3043.],
    [-3280., -3056.],
    [-3271., -3052.],
    [-3237., -3062.],
    [-3200., -3075.],
    [-3119., -3105.],
    [-3021., -3103.],
    [-2960., -3099.],
    [-2900., -3098.],
    [-2830., -3111.],
    [-2810., -3115.],
    [-2760., -3132.],
    [-2749., -3130.],
    [-2680., -3148.],
    // Baker Beach
    [-5520., -2126.],
    [-5560., -2012.],
    [-5590., -1924.],
    [-5593., -1912.],
    [-5600., -1844.],
    [-5640., -1734.],
    [-5650., -1714.],
    [-5653., -1702.],
    [-5700., -1616.],
    [-5760., -1519.],
    [-5800., -1456.],
    [-5840., -1397.],
    [-5880., -1338.],
    // Aquatic Park
    [-440., -3140.],
    [-400., -3142.],
    [-380., -3145.],
    [-320., -3176.],
    [-240., -3242.],
];

pub fn picnics(field: &ShoreField, ground: impl Fn(f64, f64) -> Option<f64>) -> Vec<Picnic> {
    let mut out = Vec::new();
    let scale = eo_water::ground_scale();
    for (i, &raw) in SITES.iter().enumerate() {
        let centre = DVec2::from_array(raw) * scale;
        let dist = |q: DVec2| field.signed_at(q.x, q.y);
        let gradient = |d| dist(centre + d) - dist(centre - d);
        let Some(sea) = DVec2::new(gradient(DVec2::X), gradient(DVec2::Y)).try_normalize() else {
            continue;
        };
        let Some(y) = ground(centre.x, centre.y) else {
            continue;
        };
        // Include the bags, guests and the full shade footprint. Exclude
        // discontinuities as well as ground below the high-water strip.
        let supported = (-3..=3).all(|dx| {
            (-3..=3).all(|dz| {
                let q = centre + DVec2::new(dx as f64, dz as f64);
                (-41.0..-20.5).contains(&dist(q))
                    && field.beach_at(q.x, q.y) > 0.85
                    && ground(q.x, q.y)
                        .is_some_and(|h| h > eo_water::SEA_LEVEL_Y + 0.60 && (h - y).abs() < 0.48)
            })
        });
        if !supported
            || out
                .iter()
                .any(|p: &Picnic| p.centre.distance_squared(centre) < 49.0)
        {
            continue;
        }
        let seed = 700 + i as u32;
        let angle = eo_sim::rng::keyed_random(&format!("shore-blanket-{seed}"), "turn") - 0.5;
        let yaw = sea.x.atan2(-sea.y) + angle * 0.68;
        // Test the canopy's outer edge too. Keep the blanket even if the
        // ground under the wider shelter isn't clear.
        let shade = matches!(i, 2 | 10 | 17 | 25 | 36 | 41)
            && [-1., 0., 1.].into_iter().all(|dz| {
                let q = centre + DVec2::from_angle(yaw).rotate(DVec2::new(3.5, dz));
                dist(q) < -20.5
                    && field.beach_at(q.x, q.y) > 0.85
                    && ground(q.x, q.y)
                        .is_some_and(|h| h > eo_water::SEA_LEVEL_Y + 0.60 && (h - y).abs() < 0.48)
            });
        let site = BlanketSite {
            raw,
            yaw,
            hw: 1.08 + 0.10 * (i % 3) as f64,
            hd: 0.88 + 0.08 * (i % 2) as f64,
            style: ((i * 3 + 1) % 7) as u8,
            shade: if shade { 1 + (i % 2) as u8 } else { 0 },
            bikes: 0,
            seed,
        };
        out.push(Picnic { site, centre, sea });
    }
    out
}

pub fn dress(sites: &[Picnic], ground: &dyn Fn(f64, f64) -> f64, structures: &mut Vec<Structure>) {
    // Group nearby blankets only. A view of one cove must not draw the
    // cloth and accessories of a beach on the other side of the headland.
    let mut rest = sites;
    while let Some(first) = rest.first() {
        let n = rest
            .iter()
            .take_while(|v| v.centre.distance_squared(first.centre) < 110.0 * 110.0)
            .count();
        let group: Vec<_> = rest[..n].iter().map(|v| v.site).collect();
        structures.extend(dolores_life::beach_picnics(&group, ground));
        rest = &rest[n..];
    }
}

// Temporary anchorages. Keep the traffic lane under the bridge open,
// and reserve the inner cove for swimmers. In Aquatic Park only sails
// and auxiliary sailboats are appropriate (NPS anchor permit guidance).
const ANCHORS: &[(&str, [f64; 2], f64)] = &[
    ("fishingBoat-a", [-4490., -3620.], 2.97),
    ("sailYacht-a", [-4204., -3245.], -2.81),
    ("fishingBoat-b", [-3895., -3112.], 2.78),
    ("motorYacht-b", [-3745., -3347.], -2.99),
    ("sailYacht-b", [-3465., -3186.], 2.92),
    ("fishingBoat-a", [-3294., -3362.], -2.71),
    ("sailYacht-a", [-3057., -3270.], -2.89),
    ("motorYacht-a", [-2827., -3415.], 3.05),
    ("sailYacht-b", [-2685., -3326.], 2.77),
    ("sailYacht-b", [-422., -3426.], -2.97),
    ("sailYacht-a", [-334., -3388.], 2.82),
    ("sailYacht-b", [-274., -3460.], 3.06),
];

pub fn anchor_boats(
    fleet: &mut Vec<Moored>,
    bodies: &[Body],
    field: &ShoreField,
    ground: impl Fn(f64, f64) -> f64,
) {
    for &(name, raw, heading) in ANCHORS {
        let Some(body) = bodies.iter().position(|b| b.name == name) else {
            continue;
        };
        let hull = &bodies[body];
        let p = DVec2::from_array(raw) * eo_water::ground_scale();
        if fleet
            .iter()
            .any(|m| DVec2::from_array(m.pos).distance(p) < hull.loa + 30.)
        {
            continue;
        }
        let bow = DVec2::from_angle(heading);
        let clear = [-0.5, 0., 0.5].into_iter().all(|a| {
            [-0.5, 0., 0.5].into_iter().all(|b| {
                let q = p + bow * (a * hull.loa) + bow.perp() * (b * hull.beam);
                field.signed_at(q.x, q.y) > 48.
                    && ground(q.x, q.y) + hull.draft + 0.4 < eo_water::SEA_LEVEL_Y
            })
        });
        if clear {
            fleet.push(Moored {
                body,
                pos: p.to_array(),
                heading,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shore_groups_and_boats_use_opposite_sides_of_the_real_coast() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let water = eo_water::load(&paths.repo_root, None).unwrap();
        let field = &water.field;
        let ground = eo_data::ElevationGrid::load(&paths).unwrap();
        let floor = |x, z| ground.ground(x, z);
        let sand = |x, z| field.press_ground(x, z, floor(x, z));
        let sites = picnics(field, |x, z| Some(sand(x, z)));
        let mut structures = Vec::new();
        dress(&sites, &sand, &mut structures);
        let triangles = structures.iter().map(|s| s.mesh.triangles()).sum::<usize>();
        let bodies = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
        let mut boats = Vec::new();
        anchor_boats(&mut boats, &bodies, field, floor);
        eprintln!(
            "{} picnics, {triangles} triangles, {} visiting boats",
            sites.len(),
            boats.len()
        );
        assert!(triangles > 0);
        assert!(sites.iter().any(|p| p.site.shade != 0));
        assert!(sites.iter().any(|p| p.site.raw[0] < -5400.), "Baker");
        assert!(
            sites
                .iter()
                .any(|p| (-4400.0..-2600.).contains(&p.site.raw[0])),
            "Crissy"
        );
        for (i, p) in sites.iter().enumerate() {
            let q = p.centre;
            assert!(field.beach_at(q.x, q.y) > 0.85 && field.signed_at(q.x, q.y) < -20.);
            assert!(field.signed_at(q.x + p.sea.x, q.y + p.sea.y) > field.signed_at(q.x, q.y));
            assert!(sites[..i].iter().all(|v| v.centre.distance(q) >= 7.));
        }
        assert!(picnics(field, |_, _| None).is_empty());
        assert!(picnics(field, |_, _| Some(eo_water::SEA_LEVEL_Y)).is_empty());
        assert!(boats.iter().any(|b| b.pos[0] < -2000.), "Crissy boats");
        assert!(boats.iter().any(|b| b.pos[0] > -800.), "cove sailboats");
        for m in &boats {
            let [x, z] = m.pos;
            assert!(field.signed_at(x, z) > 40.);
            assert!(floor(x, z) + bodies[m.body].draft < eo_water::SEA_LEVEL_Y);
            if x > -800. {
                assert_eq!(bodies[m.body].kind, eo_props::boats::Kind::Sail);
            }
        }
        let count = boats.len();
        anchor_boats(&mut boats, &bodies, field, floor);
        assert_eq!(boats.len(), count);
        let mut shallow = Vec::new();
        anchor_boats(&mut shallow, &bodies, field, |_, _| eo_water::SEA_LEVEL_Y);
        assert!(shallow.is_empty());
    }
}
