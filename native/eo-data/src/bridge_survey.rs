//! City bridge road elevations. Source, datum and extraction are recorded in
//! data/bridge-roads.NOTICE.txt. Each profile follows one identified OSM way.
pub use crate::bridge_readings::*;

#[path = "golden_gate_south_landing_readings.rs"]
mod gate_landing;

/// Survey switches use a veto. A negative switch anywhere on the line
/// wins over its positive form, including features brought by another flag.
#[derive(Clone, Copy)]
pub struct RoadRequests<'a>(pub &'a [String]);

impl RoadRequests<'_> {
    pub fn has(self, flag: &str) -> bool {
        self.0.iter().any(|arg| arg == flag)
    }

    /// Keep both flag literals at the caller so the road cache can discover them.
    pub fn selected(self, on: &str, off: &str) -> bool {
        self.has(on) && !self.has(off)
    }

    pub fn gate_surfaces(self) -> bool {
        let surfaces = std::env::var("EO_GOLDEN_GATE_SURFACES").is_ok_and(|v| v == "on");
        (surfaces || self.has("--golden-gate-surfaces"))
            && !self.has("--no-golden-gate-surfaces") && !self.has("--no-golden-gate-finish")
    }

    pub fn gate_landing(self) -> bool {
        self.gate_surfaces() && self.selected("--golden-gate-road-landings", "--no-golden-gate-road-landings")
    }

    pub fn toll_lanes(self) -> bool {
        (self.has("--golden-gate-toll-lanes") || self.selected("--golden-gate-toll-canopy", "--no-golden-gate-toll-canopy"))
            && !self.has("--no-golden-gate-toll-lanes")
    }

    pub fn toll_canopy(self) -> bool {
        self.toll_lanes() && self.selected("--golden-gate-toll-canopy", "--no-golden-gate-toll-canopy")
    }

    pub fn toll_cushions(self) -> bool {
        self.toll_canopy() && self.selected("--golden-gate-toll-cushions", "--no-golden-gate-toll-cushions")
    }
}

pub fn gate_south_landing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::bridge_survey::RoadRequests(&std::env::args().collect::<Vec<_>>()).gate_landing())
}

/// The two mapped carriageways and their lane ways at the measured landing.
pub fn gate_south_landing_way(way: &str) -> bool {
    matches!(way.strip_prefix("sf-street-").unwrap_or(way),
        "537838948" | "26968357" | "26968360" | "920648684" | "920648685" | "920648686" | "920648689" | "920648690")
}

/// The receiving road's observed section, in the surveyed bridge's game datum.
pub fn gate_south_landing(at: [f64; 2]) -> Option<(f64, f64)> {
    let scale = crate::groundscale::scale();
    let [a, b] = gate_landing::AXIS;
    let [x, z] = std::array::from_fn(|i| at[i] / scale - gate_landing::ORIGIN[i]);
    let s = x * a + z * b;
    let rows = gate_landing::SECTIONS;
    if s < rows.first()?[0] || s > 1e-6 {
        return None;
    }
    let u = z * a - x * b;
    let i = rows.partition_point(|r| r[0] <= s).clamp(1, rows.len() - 1);
    let (lo, mut hi) = (rows[i - 1], rows[i]);
    if i + 1 == rows.len() {
        // Share the first existing bridge section across the skew joint.
        [hi[2], hi[3]] = [GATE_SOUTH_ROAD[0][1], GATE_SOUTH_ROAD[0][2]];
    }
    let t = ((s - lo[0]) / (hi[0] - lo[0])).clamp(0.0, 1.0);
    let interpolate = |k: usize| lo[k] + (hi[k] - lo[k]) * t;
    let height = interpolate(2) + (u - interpolate(1)) * interpolate(3);
    let end = ((s - rows[0][0]) / GATE_SOUTH_ROAD[1][0]).clamp(0.0, 1.0);
    Some((game_y(height), end * end * (3.0 - 2.0 * end)))
}

pub fn toll_lanes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::bridge_survey::RoadRequests(&std::env::args().collect::<Vec<_>>()).toll_lanes())
}

/// The single-lane approaches crossing the shared eight-lane plaza in the
/// source road map. Retain their outer pavement where they meet the apron.
pub fn toll_lane(way: &str) -> bool {
    matches!(way.strip_prefix("sf-street-").unwrap_or(way),
        "397086249" | "620247384" | "26968357" | "26765971" |
        "920648684" | "920648685" | "920648686" | "920648687" |
        "920648689" | "920648690" | "920648691" | "932341654")
}

pub fn toll_apron(way: &str) -> bool {
    way.strip_prefix("sf-street-").unwrap_or(way) == "397086249"
}

/// Measured wheel surface over the Golden Gate toll apron. The canopy
/// masks two grid rows. Interpolate them along each traffic lane between
/// the nearest visible road returns. Fade over the outer survey interval.
pub fn toll_surface(at: [f64; 2]) -> Option<(f64, f64)> {
    let [x, z] = [0, 1].map(|i| at[i] / crate::groundscale::scale() - TOLL_ORIGIN[i]);
    let [dx, dz] = TOLL_AXIS;
    let s = (x * dx + z * dz - TOLL_FIRST[0]) / TOLL_STEP;
    let u = (z * dx - x * dz - TOLL_FIRST[1]) / TOLL_STEP;
    let last = TOLL_SURFACE.len() - 1;
    let right = TOLL_SURFACE[0].len() - 1;
    let edge = s.min(last as f64 - s).min(u).min(right as f64 - u);
    if edge <= 0. { return None; }
    let column = |col: usize| {
        let before = (0..=s.floor() as usize).rev().find(|&i| TOLL_SURFACE[i][col] != 0)?;
        let after = (s.ceil() as usize..=last).find(|&i| TOLL_SURFACE[i][col] != 0)?;
        let a = f64::from(TOLL_SURFACE[before][col]);
        let b = f64::from(TOLL_SURFACE[after][col]);
        Some(a + (b - a) * (s - before as f64) / (after - before).max(1) as f64)
    };
    let i = u.floor() as usize;
    let a = column(i)?;
    let b = column(i + 1)?;
    Some((game_y((a + (b - a) * u.fract()) / 100.), edge.min(1.)))
}

/// A surveyed roadway in the same vertical datum and scale as the terrain.
pub fn game_y(navd88_m: f64) -> f64 {
    crate::groundscale::lift(navd88_m + crate::NAVD88_TO_GAME_Y)
}

/// Centre elevation and crossfall from the Golden Gate's south abutment.
pub fn gate_south_road(distance: f64) -> Option<[f64; 2]> {
    let scale = crate::groundscale::scale();
    let s = distance.max(0.) / scale;
    let n = GATE_SOUTH_ROAD.len();
    let end = GATE_SOUTH_ROAD[n - 1][0];
    if s >= end {
        return None;
    }
    let i = GATE_SOUTH_ROAD.partition_point(|p| p[0] <= s).clamp(1, n - 1);
    let (a, b) = (GATE_SOUTH_ROAD[i - 1], GATE_SOUTH_ROAD[i]);
    let t = (s - a[0]) / (b[0] - a[0]);
    let y = game_y(a[1] + t * (b[1] - a[1]));
    let crossfall = (a[2] + t * (b[2] - a[2])) * crate::groundscale::height_scale() / scale;
    Some([y, crossfall])
}

/// Mariposa Street crosses the railway below I-280. The southbound entrance
/// shares its elevation at the fork and then climbs under a separate off-ramp.
/// At the open ends, blend the last measured interval into the adjoining road.
pub fn mariposa_grade(way: &str, at: [f64; 2], terrain: f64) -> Option<f64> {
    let (p, axis) = match way.strip_prefix("sf-street-").unwrap_or(way) {
        "396965550" | "544431982" | "544431983" | "623399444" => (MARIPOSA_STREET, 0),
        "8915249" | "1111444346" | "945101895" => (MARIPOSA_RAMP, 1),
        _ => return None,
    };
    let s = at[axis] / crate::groundscale::scale();
    let last = p.len() - 1;
    let end = (p[last][axis] - s) / (p[last][axis] - p[last - 1][axis]);
    let start = if axis == 0 { (s - p[0][axis]) / (p[1][axis] - p[0][axis]) } else { 1.0 };
    let weight = start.min(end).clamp(0.0, 1.0);
    (weight > 0.0).then(|| terrain + weight * (interpolate(p, s, axis) - terrain))
}

/// The street and service drive at the Saint Charles bridge run on
/// measured paving, including where the terrain grid follows the bank below.
pub fn driveway_grade(way: &str, at: [f64; 2], terrain: f64) -> Option<f64> {
    let (profile, axis) = match way.strip_prefix("sf-street-").unwrap_or(way) {
        "8917011" => (SAINT_CHARLES, 1),
        "459121915" => (SAINT_CHARLES_DRIVE, 0),
        _ => return None,
    };
    let s = at[axis] / crate::groundscale::scale();
    let weight = ((s - profile[0][axis]) / (profile[1][axis] - profile[0][axis])).clamp(0.0, 1.0);
    Some(terrain + weight * (interpolate(profile, s, axis) - terrain))
}

/// Road datum at a registered approach. Blend surveyed pavement into
/// unchanged street at the open edge of a survey. The overlapping plaza
/// lanes share their transition. The underpass follows northing as it curves.
pub fn approach(way: &str, at: [f64; 2], terrain: f64) -> Option<f64> {
    let way = way.strip_prefix("sf-street-").unwrap_or(way);
    let p = match way {
        "50690291" => RINCON_LOWER,
        "739661211" => RINCON_MAIN,
        "179235237" => RINCON_RAMP,
        "60319196" => RINCON_UNDERPASS,
        "1034687991" => ISLAND_UNDERPASS,
        "123741452" => FEEDER_123741452,
        "468201421" => FEEDER_468201421,
        "27772070" => FEEDER_27772070,
        "397094807" => FEEDER_397094807,
        "839972871" => FEEDER_839972871,
        "1212176124" => ISLAND_LANDING,
        "26968357" => PLAZA_26968357,
        "920648684" => PLAZA_920648684,
        "920648685" => PLAZA_920648685,
        "920648686" => PLAZA_920648686,
        "920648689" => PLAZA_920648689,
        _ => return None,
    };
    let scale = crate::groundscale::scale();
    let x = at[0] / scale;
    let blend = |v: f64, a: f64, b: f64| ((v - a) / (b - a)).clamp(0.0, 1.0);
    let weight = match way {
        "60319196" | "1034687991" => {
            let z = at[1] / scale;
            let last = p.len() - 1;
            let w = blend(z, p[0][1], p[1][1]).min(blend(z, p[last][1], p[last - 1][1]));
            return Some(terrain + w * (interpolate(p, z, 1) - terrain));
        }
        "1212176124" | "123741452" | "27772070" | "468201421" | "397094807" => {
            blend(x, p[0][0], p[p.len() - 1][0])
        }
        "26968357" | "920648684" | "920648685" | "920648686" | "920648689" => {
            blend(x, PLAZA_26968357.last()?[0], PLAZA_26968357[0][0])
        }
        _ => 1.0,
    };
    Some(terrain + weight * (interpolate(p, x, 0) - terrain))
}

/// The two parallel east-span ways. All sampled roads increase monotonically
/// in source easting, including through the curve off Yerba Buena Island.
pub fn east_span(way: &str) -> Option<&'static [[f64; 3]]> {
    match way {
        "236348361" => Some(EAST_WESTBOUND),
        "237731428" => Some(EAST_EASTBOUND),
        _ => None,
    }
}

/// Interpolate along an identified way. The street export snaps its ends
/// to neighbouring ways, so the nearest endpoint also owns that short seam.
pub fn height_at(readings: &[[f64; 3]], game_x: f64) -> f64 {
    interpolate(readings, game_x / crate::groundscale::scale(), 0)
}

pub fn height_at_northing(readings: &[[f64; 3]], game_z: f64) -> f64 {
    interpolate(readings, game_z / crate::groundscale::scale(), 1)
}

/// Closed movable leaves at Islais Creek run north–south. The survey samples
/// the deck at both hinges and midspan, including the road on the rail bridge.
pub fn movable_height(way: &str, game_z: f64) -> Option<f64> {
    let profile = match way {
        "667768321" => ISLAIS_667768321,
        "667768323" => ISLAIS_667768323,
        "675892536" => ISLAIS_675892536,
        _ => return None,
    };
    Some(interpolate(profile, game_z / crate::groundscale::scale(), 1))
}

fn interpolate(readings: &[[f64; 3]], x: f64, axis: usize) -> f64 {
    let i = readings
        .partition_point(|p| p[axis] < x)
        .clamp(1, readings.len() - 1);
    let (a, b) = (readings[i - 1], readings[i]);
    let t = ((x - a[axis]) / (b[axis] - a[axis])).clamp(0.0, 1.0);
    game_y(a[2] + (b[2] - a[2]) * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_gate_landing_meets_the_registered_deck_section() {
        let [a, b] = gate_landing::AXIS;
        let [x, z] = gate_landing::ORIGIN;
        let scale = crate::groundscale::scale();
        let at = |s: f64, u: f64| [(x + a * s - b * u) * scale, (z + b * s + a * u) * scale];
        let [_, datum, bank] = GATE_SOUTH_ROAD[0];
        for u in [-8.0, 0.0, 8.0] {
            let (height, weight) = gate_south_landing(at(0.0, u)).unwrap();
            assert!((height - game_y(datum + u * bank)).abs() < 1e-8);
            assert_eq!(weight, 1.0);
            assert!((gate_south_landing(at(-1.0, u)).unwrap().0 - height).abs() < 0.08);
        }
        assert!(gate_south_landing(at(-39.0, 0.0)).is_none());
    }

    #[test]
    fn toll_apron_keeps_its_crossfall_under_the_canopy() {
        let at = |row: f64, col: f64| {
            let s = TOLL_FIRST[0] + row * TOLL_STEP;
            let u = TOLL_FIRST[1] + col * TOLL_STEP;
            let [dx, dz] = TOLL_AXIS;
            let scale = crate::groundscale::scale();
            [(TOLL_ORIGIN[0] + dx*s - dz*u)*scale,
             (TOLL_ORIGIN[1] + dz*s + dx*u)*scale]
        };
        for col in [2,5,8] {
            assert_eq!(TOLL_SURFACE[2][col], 0);
            assert_eq!(TOLL_SURFACE[3][col], 0);
            let (z, blend) = toll_surface(at(2.5, col as f64)).unwrap();
            let mean = (f64::from(TOLL_SURFACE[1][col]) + f64::from(TOLL_SURFACE[4][col])) / 200.;
            assert!((z - game_y(mean)).abs() < 1e-6);
            assert_eq!(blend,1.);
        }
        assert!(toll_surface(at(-0.1,5.)).is_none());
        let (_, edge) = toll_surface(at(0.5,5.)).unwrap();
        assert!((edge - 0.5).abs() < 1e-6);
    }
}
