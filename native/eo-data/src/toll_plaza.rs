//! The eight toll lanes on the Golden Gate south approach. The source ways
//! separate across the plaza, but several cut diagonally across surveyed
//! booth islands. Register their short passage beneath the canopy to the
//! observed openings while preserving the mapped forks on either side.
use crate::bridge_survey::{TOLL_AXIS, TOLL_ORIGIN};
pub use crate::toll_readings::*;

pub fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::bridge_survey::RoadRequests(&std::env::args().collect::<Vec<_>>()).selected("--golden-gate-toll-canopy", "--no-golden-gate-toll-canopy"))
}

pub fn enabled() -> bool {
    requested() && crate::bridge_survey::toll_lanes_enabled()
}

pub fn cushions_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::bridge_survey::RoadRequests(&std::env::args().collect::<Vec<_>>()).toll_cushions())
}

pub fn source_point(s: f64, u: f64) -> [f64; 2] {
    let [x, z] = TOLL_AXIS;
    [
        TOLL_ORIGIN[0] + s * x - u * z,
        TOLL_ORIGIN[1] + s * z + u * x,
    ]
}

pub fn station([x, z]: [f64; 2]) -> [f64; 2] {
    let x = x - TOLL_ORIGIN[0];
    let z = z - TOLL_ORIGIN[1];
    [
        x * TOLL_AXIS[0] + z * TOLL_AXIS[1],
        z * TOLL_AXIS[0] - x * TOLL_AXIS[1],
    ]
}

/// Surveyed top of the shared toll pavement. Clamp a cross-section to its
/// outside track and blend out over one track there and at each open end.
pub fn apron_height(at: [f64; 2]) -> Option<(f64, f64)> {
    let [s, u] = station(at.map(|v| v / crate::groundscale::scale()));
    let end = APRON_GRID.len() - 1;
    if !(APRON_GRID[0][0]..=APRON_GRID[end][0]).contains(&s) {
        return None;
    }
    let i = APRON_GRID.partition_point(|r| r[0] < s).clamp(1, end);
    let (a, b) = (&APRON_GRID[i - 1], &APRON_GRID[i]);
    let t = (s - a[0]) / (b[0] - a[0]);
    let mix = |x: f64, y: f64| x + t * (y - x);
    let (lo, hi) = (mix(a[1], b[1]), mix(a[2], b[2]));
    let tracks = (a.len() - 4) as f64;
    let cross = (u - lo) / (hi - lo) * tracks;
    let edge = (1. + cross.min(tracks - cross)).min(1.);
    if edge <= 0. {
        return None;
    }
    let cross = cross.clamp(0., tracks);
    let j = (cross.floor() as usize).min(tracks as usize - 1);
    let l = mix(a[3 + j], b[3 + j]);
    let r = mix(a[4 + j], b[4 + j]);
    let h = l + (cross - j as f64) * (r - l);
    let longitudinal = if i == 1 {
        t
    } else if i == end {
        1. - t
    } else {
        1.
    };
    Some((crate::bridge_survey::game_y(h), edge * longitudinal))
}

pub fn apron_road(id: &str) -> bool {
    crate::bridge_survey::toll_lane(id)
        || id.strip_prefix("sf-street-").unwrap_or(id) == "867886310"
}

/// Outside to inside in the southbound direction. Way 932341654 is the
/// exit from the office-side lane and shares a node just behind its booth.
pub fn lane(way: &str) -> Option<usize> {
    Some(match way.strip_prefix("sf-street-").unwrap_or(way) {
        "920648689" => 0,
        "920648685" => 1,
        "920648686" => 2,
        "620247384" => 3,
        "920648687" => 4,
        "920648690" => 5,
        "920648691" => 6,
        "920648684" | "932341654" => 7,
        _ => return None,
    })
}

fn profile_elevation(profile: &[[f64; 2]], u: f64) -> f64 {
    let i = profile.partition_point(|r| r[0] < u).clamp(1, profile.len() - 1);
    let (a, b) = (profile[i - 1], profile[i]);
    let t = ((u - a[0]) / (b[0] - a[0])).clamp(0., 1.);
    a[1] + (b[1] - a[1]) * t
}

/// Highest surveyed pavement underneath the flat slab. At the west mouth
/// the service entrance crosses the right edge of the main road on a rise.
pub fn highest_covered_pavement() -> f64 {
    let [east, west] = UNDERPASS_MOUTHS;
    let highest = UNDERPASS_SERVICE.iter()
        .filter(|row| (east[0]..=west[0]).contains(&row[0]))
        .map(|row| row[1])
        .fold(east[1].max(west[1]), f64::max);
    crate::bridge_survey::game_y(highest.max(profile_elevation(UNDERPASS_SERVICE, west[0])))
}

/// Measured floor on the two exposed approaches. The grade underneath the
/// plaza joins the two visible mouths. The apron itself is overhead here.
pub fn underpass_floor(way: &str, at: [f64; 2]) -> Option<(f64, f64)> {
    let way = way.strip_prefix("sf-street-").unwrap_or(way);
    let profile = match way {
        "1525327158" | "1525327147" | "1525327148" => UNDERCROSSING,
        "1525327132" | "1525327149" => UNDERPASS_SERVICE,
        _ => return None,
    };
    let scale = crate::groundscale::scale();
    let u = station(at.map(|v| v / scale))[1];
    let h = crate::bridge_survey::game_y(profile_elevation(profile, u));
    let fade = match way {
        "1525327149" => (profile.last()?[0] - u) / (profile.last()?[0] - profile[1][0]),
        "1525327147" => {
            (UNDERCROSSING.last()?[0] - u) / (UNDERCROSSING.last()?[0] - UNDERPASS_MOUTHS[1][0])
        }
        "1525327148" => (u - UNDERCROSSING[0][0]) / (UNDERPASS_MOUTHS[0][0] - UNDERCROSSING[0][0]),
        _ => 1.,
    };
    // The inverse plan transform subtracts kilometre-scale coordinates.
    // Preserve an exact common weight at the millimetre-surveyed road joins.
    let weight = if fade.abs() < 1e-10 {
        0.
    } else if (1. - fade).abs() < 1e-10 {
        1.
    } else {
        fade.clamp(0., 1.)
    };
    Some((h, weight))
}

pub fn lane_axis(i: usize) -> f64 {
    // Centre the vehicle in the opening between the two curb faces.
    let [u, width, ..] = ISLANDS[i];
    let next = ISLANDS
        .get(i + 1)
        .map_or(OFFICE_EDGE, |b| b[0] - 0.5 * b[1]);
    (u + 0.5 * width + next) * 0.5
}

pub fn register_line(points: &mut Vec<[f64; 2]>, i: usize) {
    let [_, _, _, nose, tail] = ISLANDS[i];
    // Return to the original geometry at the mapped start of the single
    // centre lane and the far end of the canopy approach (station zero).
    // Long source chords cut across the stripes leading into the plaza.
    // Give these lanes the surveyed apron to line up before the island noses.
    // The short middle approach begins at a shared fork and keeps that node.
    let (start, aligned) = (APPROACH_START, nose);
    let limits = [start, aligned, tail, 0.];
    let axis = lane_axis(i);
    let warp = |p: [f64; 2]| {
        let [s, u] = station(p);
        if s <= limits[0] || s >= limits[3] {
            return p;
        }
        let k = ((s - start) / (aligned - start))
            .min((limits[3] - s) / (limits[3] - tail))
            .clamp(0., 1.);
        let eased = k * k * (3. - 2. * k);
        source_point(s, u + (axis - u) * eased)
    };
    let mut out = Vec::with_capacity(points.len());
    for pair in points.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        let sa = station(a)[0];
        let sb = station(b)[0];
        out.push(warp(a));
        // The city export sometimes represents an entire toll lane with a
        // single chord. Insert its actual openings even on those ways.
        let mut splits = Vec::new();
        for s in [
            limits[0],
            (start + aligned) * 0.5,
            aligned,
            nose,
            tail,
            tail * 0.5,
            limits[3],
        ] {
            if s > sa.min(sb) + 1e-8 && s < sa.max(sb) - 1e-8 {
                splits.push((s - sa) / (sb - sa));
            }
        }
        splits.sort_by(f64::total_cmp);
        splits.dedup();
        for t in splits {
            out.push(warp([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]));
        }
    }
    if let Some(&last) = points.last() {
        out.push(warp(last));
    }
    *points = out;
}

pub(crate) fn register_roads(roads: &mut [crate::RawRoad]) {
    if !enabled() {
        return;
    }
    for road in roads {
        if let Some(i) = lane(&road.id.key()) {
            let mut p = road.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
            register_line(&mut p, i);
            road.points = p.into_iter().flatten().collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn administration_building_leaves_the_innermost_booth_lane_open() {
        let [_, _, _, nose, tail] = ISLANDS[ISLANDS.len() - 1];
        for row in OFFICE_WING_2.windows(2) {
            // Check both ends of each wall panel that reaches the booths or the
            // incoming lane. The office-side opening extends to OFFICE_EDGE.
            if row[1][0] >= APPROACH_START && row[0][0] <= tail {
                assert!(
                    row.iter().all(|r| r[1] >= OFFICE_EDGE),
                    "office wall enters the approach to the booth at station {nose}: {row:?}"
                );
            }
        }
    }

    #[test]
    fn each_crash_cushion_protects_its_island_and_leaves_the_lanes_open() {
        assert_eq!(IMPACT_CUSHIONS.len(), ISLANDS.len());
        for (&[front, back, left, right, top], &[u, width, ground, _, tail]) in
            IMPACT_CUSHIONS.iter().zip(ISLANDS)
        {
            assert!(left >= u - width * 0.5 && right <= u + width * 0.5);
            assert!(front < back && back < tail && top > ground);
            assert!(left < u && u < right);
        }
    }

    #[test]
    fn both_road_levels_follow_the_measured_toll_plaza() {
        let scale = crate::groundscale::scale();
        let world = |s, u| source_point(s, u).map(|v| v * scale);
        for row in &APRON_GRID[1..APRON_GRID.len() - 1] {
            for (j, h) in row[3..].iter().enumerate() {
                let across = row[1] + (row[2] - row[1]) * j as f64 / (row.len() - 4) as f64;
                let (y, weight) = apron_height(world(row[0], across)).unwrap();
                assert!((weight - 1.).abs() < 1e-6);
                assert!((y - crate::bridge_survey::game_y(*h)).abs() < 1e-6);
            }
        }
        let branch = world(0., UNDERPASS_SERVICE[0][0]);
        let main = underpass_floor("1525327158", branch).unwrap().0;
        let service = underpass_floor("1525327132", branch).unwrap().0;
        assert!(
            (main - service).abs() < 0.002,
            "the driveway starts on the lower roadway"
        );
        let at_mouth = world(0., UNDERPASS_SERVICE[1][0]);
        assert_eq!(
            underpass_floor("1525327132", at_mouth),
            underpass_floor("1525327149", at_mouth)
        );
        for [across, h] in UNDERPASS_MOUTHS {
            let (y, weight) = underpass_floor("1525327158", world(0., across)).unwrap();
            assert_eq!(weight, 1.);
            assert!((y - crate::bridge_survey::game_y(h)).abs() < 1e-6);
        }
    }

    #[test]
    fn mapped_toll_lanes_pass_between_the_surveyed_islands_in_both_orders() {
        let paths = crate::DataPaths::discover().unwrap();
        let raw: crate::RawCity = crate::parse_json(&paths.sf("sf-city.json.gz")).unwrap();
        let mut found = [false; 8];
        for road in &raw.roads {
            let Some(i) = lane(&road.id.key()) else {
                continue;
            };
            let original: Vec<_> = road.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
            let [_, _, _, nose, tail] = ISLANDS[i];
            for reversed in [false, true] {
                let mut line = original.clone();
                if reversed {
                    line.reverse();
                }
                let ends = [line[0], *line.last().unwrap()];
                register_line(&mut line, i);
                for (p, orig) in [line[0], *line.last().unwrap()].into_iter().zip(ends) {
                    let s = station(orig)[0];
                    if s <= APPROACH_START || s >= 0. {
                        assert_eq!(p, orig);
                    }
                }
                for pair in line.windows(2) {
                    let a = station(pair[0]);
                    let b = station(pair[1]);
                    let low = a[0].min(b[0]).max(nose);
                    let high = a[0].max(b[0]).min(tail);
                    if high - low < 1e-6 {
                        continue;
                    }
                    for s in [low, (low + high) * 0.5, high] {
                        let u = a[1] + (b[1] - a[1]) * (s - a[0]) / (b[0] - a[0]);
                        assert!(
                            (u - lane_axis(i)).abs() < 1e-6,
                            "lane {i}, station {s}, offset {u}"
                        );
                    }
                    found[i] = true;
                }
            }
        }
        assert_eq!(found, [true; 8]);
    }
}
