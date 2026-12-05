//! The underground stations' plan (data/sf-subway.json) and cited dimensions
//! (data/sf-subway-dimensions.json): what the station build relies on.

use eo_landmarks::subway::{self, Shape, Station};

fn embarcadero() -> &'static Station {
    subway::station("Embarcadero").unwrap()
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = (dx * dx + dz * dz).max(1e-12);
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
    (a[0] + t * dx - p[0]).hypot(a[1] + t * dz - p[1])
}

/// The longest extent of an outline over the compass directions, m.
fn length_of(s: &Shape) -> f64 {
    let p = s.points();
    (0..180)
        .map(|deg| {
            let (c, si) = ((deg as f64).to_radians().cos(), (deg as f64).to_radians().sin());
            let proj: Vec<f64> = p.iter().map(|q| q[0] * c + q[1] * si).collect();
            proj.iter().cloned().fold(f64::MIN, f64::max) - proj.iter().cloned().fold(f64::MAX, f64::min)
        })
        .fold(0.0, f64::max)
}

#[test]
fn embarcadero_has_its_three_levels() {
    let s = embarcadero();
    assert_eq!(s.outline_levels, vec![-3.0, -2.0, -1.0]);
    let concourse = s.level(-1).unwrap();
    assert!(concourse.floors.iter().filter(|f| f.closed).count() >= 10, "concourse floors");
    assert_eq!(s.platforms_on(-2).count(), 2, "the Muni Metro island, mapped once a side");
    assert_eq!(s.platforms_on(-3).count(), 2, "the BART island, mapped once a side");
    assert!(s.faregates.iter().all(|f| f.levels == vec![-1.0]), "fare gates on the concourse");
    let refs: Vec<&str> = s.entrances.iter().map(|e| e.reference.as_str()).filter(|r| !r.is_empty()).collect();
    assert!(refs.len() >= 6, "street entrances {refs:?}");
}

#[test]
fn the_derived_bart_depth_meets_the_published_54_feet() {
    let s = embarcadero();
    let d = subway::dimensions().unwrap();
    let depths = s.level_depths(d.get("escalatorSlopeDeg").unwrap()).unwrap();
    let published = d.get("checkBartPlatformBelowStreet").unwrap();
    assert!((depths[&-3] - published).abs() < 0.5, "BART platform {:.2} m vs published {published:.2} m", depths[&-3]);
    // each level is a clear ceiling plus a slab below the one above, and no more than a storey and a half.
    let clear = d.get("ceilingClearMin").unwrap();
    let mut above = 0.0;
    for l in [-1, -2, -3] {
        let rise = depths[&l] - above;
        assert!(rise > clear + 0.5 && rise < 8.0, "level {l} rise {rise:.2} m");
        above = depths[&l];
    }
}

#[test]
fn platforms_are_as_long_as_a_full_bart_train_and_sit_beside_their_tracks() {
    let s = embarcadero();
    let d = subway::dimensions().unwrap();
    let train = d.get("platformLengthBart").unwrap();
    for level in [-2, -3] {
        let rail = s.railway_of(level);
        for p in s.platforms_on(level) {
            let l = length_of(p);
            assert!((l - train).abs() < 5.0, "platform {} is {l:.1} m", p.osm);
            // the nearest track of the level's railway runs along the platform's edge
            let edge = s
                .tracks
                .iter()
                .filter(|t| t.railway == rail && t.tunnel)
                .map(|t| {
                    let line = t.points();
                    p.points().iter().map(|q| line.windows(2).map(|w| seg_dist(*q, w[0], w[1])).fold(f64::MAX, f64::min)).fold(f64::MAX, f64::min)
                })
                .fold(f64::MAX, f64::min);
            assert!((0.5..2.5).contains(&edge), "platform {} edge {edge:.2} m from its {rail} track", p.osm);
        }
    }
}

#[test]
fn every_lettered_entrance_starts_a_run_down_to_the_concourse() {
    let s = embarcadero();
    for e in s.entrances.iter().filter(|e| !e.reference.is_empty()) {
        let near = s
            .connectors
            .iter()
            .filter(|c| c.joins(-1.0, 0.0))
            .map(|c| c.points().iter().map(|q| (q[0] - e.x).hypot(q[1] - e.z)).fold(f64::MAX, f64::min))
            .fold(f64::MAX, f64::min);
        assert!(near < 2.0, "entrance {} is {near:.1} m from a stair or escalator down", e.reference);
    }
}

#[test]
fn every_cited_value_names_a_listed_source() {
    let d = subway::dimensions().unwrap();
    for (k, c) in &d.values {
        assert!(c.source == "INFERRED" || d.sources.contains_key(&c.source), "{k}: {}", c.source);
    }
    assert!((d.get("bartGauge").unwrap() - 1.6764).abs() < 1e-9);
}
