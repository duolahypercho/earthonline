//! Directed passenger railway alignments. Plan coordinates, portal nodes,
//! platform centres and lengths come from the pinned OSM extract. Vertical
//! alignment between portals and bridge abutments is inferred, except at
//! Embarcadero where the same datum and dimensions drive the station deck.
use anyhow::{Result, anyhow, ensure};
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Deserialize)]
pub struct Stop {
    pub name: String,
    pub index: usize,
    #[serde(default)]
    pub side: String,
    #[serde(default)]
    pub length: Option<f64>,
}

#[derive(Deserialize)]
pub struct Route {
    pub line: String,
    pub direction: u8,
    pub points: Vec<[f64; 2]>,
    pub tunnels: Vec<[usize; 2]>,
    pub bridges: Vec<[usize; 2]>,
    pub stops: Vec<Stop>,
}

#[derive(Deserialize)]
struct Plan {
    version: String,
    routes: Vec<Route>,
}

fn parse(raw: &str) -> Result<Vec<Route>> {
    let plan: Plan = serde_json::from_str(raw)?;
    ensure!(plan.version == "sf-trains-v1", "unknown rail plan version");
    for r in &plan.routes {
        let n = r.points.len();
        ensure!(
            r.direction < 2
                && r.stops.len() >= 2
                && r.stops.iter().all(|s| s.index < n && !s.name.is_empty())
                && r.stops.windows(2).all(|w| w[0].index < w[1].index),
            "invalid stop order for {}",
            r.line
        );
        ensure!(
            r.tunnels
                .iter()
                .chain(&r.bridges)
                .all(|&[a, b]| a < b && b < n),
            "invalid railway span for {}",
            r.line
        );
        ensure!(
            r.points.windows(2).all(|w| w[0] != w[1]),
            "empty track segment on {}",
            r.line
        );
    }
    Ok(plan.routes)
}

pub fn routes() -> Result<&'static [Route]> {
    static PLAN: OnceLock<Result<Vec<Route>, String>> = OnceLock::new();
    let plan = PLAN.get_or_init(|| {
        eo_data::tables::text("eo-landmarks/data/sf-trains.json")
            .and_then(parse)
            .map_err(|e| format!("{e:#}"))
    });
    plan.as_deref().map_err(|e| anyhow!("{e}"))
}

/// Paired track centres from the terminal buffers to the end of each
/// platform. The operational pair is already present in the route data.
#[derive(Deserialize)]
pub struct TerminalIsland {
    pub platform: u64,
    pub ways: [u64; 2],
    pub numbers: [u8; 2],
    pub spans: Vec<[[f64; 2]; 2]>,
    /// One polyline per track, from its platform end to the first switch.
    pub approaches: [Vec<[f64; 2]>; 2],
}

pub fn terminal_islands() -> Result<Vec<TerminalIsland>> {
    let raw = eo_data::tables::text("eo-landmarks/data/sf-terminal.json")?;
    let islands: Vec<TerminalIsland> = serde_json::from_str(raw)?;
    ensure!(islands.len() == 5, "missing Caltrain platform");
    for (island, first) in islands.iter().zip([1, 3, 7, 9, 11]) {
        ensure!(
            island.numbers == [first, first + 1]
                && island.ways[0] != island.ways[1]
                && island.spans.len() >= 2
                && island
                    .spans
                    .iter()
                    .all(|[a, b]| (5.0..9.0).contains(&(a[0] - b[0]).hypot(a[1] - b[1])))
                && island
                    .spans
                    .windows(2)
                    .all(|w| (0..2).all(|s| w[0][s] != w[1][s])),
            "invalid Caltrain platform {}",
            island.platform
        );
        for (side, path) in island.approaches.iter().enumerate() {
            ensure!(
                path.len() >= 2
                    && path[0] == island.spans.last().unwrap()[side]
                    && path.windows(2).all(|p| p[0] != p[1]),
                "invalid approach to track {}",
                island.numbers[side]
            );
        }
    }
    Ok(islands)
}

/// Chainage (scaled metres) and height control points. Track modules are
/// placed by the host only in visible tiles, never built across the map.
pub struct Alignment {
    pub d: Vec<f64>,
    pub xz: Vec<[f64; 2]>,
    pub tunnels: Vec<[f64; 2]>,
    bridges: Vec<[f64; 2]>,
    profile: Vec<[f64; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub struct Datum {
    pub bart: f64,
    pub muni: f64,
    pub origin: [f64; 2],
    pub axis: [f64; 2],
    pub offset: [[f64; 2]; 2],
    pub ends: [[f64; 2]; 2],
}

impl Datum {
    /// Match the centre between pairs of rail heads rather than following
    /// the raw OSM line through the side of a scaled platform.
    pub fn from_deck(b: &crate::subway_deck::StationBuild) -> Self {
        let (eye, at) = b.deck.deck_camera;
        let len = (at[0] - eye[0]).hypot(at[2] - eye[2]);
        let axis = [(at[0] - eye[0]) / len, (at[2] - eye[2]) / len];
        let mut origin = [0.; 2];
        for q in &b.outline {
            for j in 0..2 {
                origin[j] += q[j] / b.outline.len() as f64;
            }
        }
        let mut out = Self {
            bart: 0.,
            muni: 0.,
            origin,
            axis,
            offset: [[0.; 2]; 2],
            ends: [[f64::INFINITY, f64::NEG_INFINITY]; 2],
        };
        for level in [-3, -2] {
            let k = if level == -3 { 0 } else { 1 };
            let mut across = [f64::INFINITY, f64::NEG_INFINITY];
            for pair in b.rails.chunks_exact(2).filter(|r| r[0].0 == level) {
                let y = pair[0].1[0][1];
                if k == 0 {
                    out.bart = y;
                } else {
                    out.muni = y;
                }
                for i in 0..2 {
                    let a = pair[0].1[i];
                    let c = pair[1].1[i];
                    let [u, v] = out.project([(a[0] + c[0]) * 0.5, (a[2] + c[2]) * 0.5]);
                    across[0] = across[0].min(v);
                    across[1] = across[1].max(v);
                    out.ends[k][0] = out.ends[k][0].min(u);
                    out.ends[k][1] = out.ends[k][1].max(u);
                }
            }
            out.offset[k] = across;
        }
        out
    }
    fn project(&self, p: [f64; 2]) -> [f64; 2] {
        let [x, z] = [p[0] - self.origin[0], p[1] - self.origin[1]];
        let [u, v] = self.axis;
        [x * u + z * v, x * v - z * u]
    }
}

impl Alignment {
    pub fn new(r: &Route, datum: &Datum, ground: &dyn Fn(f64, f64) -> f64) -> Self {
        let k = eo_data::groundscale::scale();
        let mut xz: Vec<_> = r.points.iter().map(|&[x, z]| [x * k, z * k]).collect();
        let bart = r.line == "BART";
        let tier = usize::from(!bart);
        let rail = if bart { datum.bart } else { datum.muni };
        let mut emb = None;
        if let Some(stop) = r.stops.iter().find(|s| s.name == "Embarcadero") {
            let [center, side] = datum.project(xz[stop.index]);
            emb = Some((stop.index, center));
            let [a, b] = datum.ends[tier];
            // Hold the surveyed platform straight, blending the lateral
            // adjustment back into the approach tracks over one car.
            let [u, v] = datum.axis;
            for p in &mut xz {
                let [along, cross] = datum.project(*p);
                if cross.abs() > 20. * k {
                    continue;
                }
                let w = (1. - (along - along.clamp(a, b)).abs() / 22.).max(0.);
                let shift = w * (datum.offset[tier][usize::from(side > 0.)] - cross);
                p[0] += v * shift;
                p[1] -= u * shift;
            }
        }
        let mut d = vec![0.];
        for w in xz.windows(2) {
            d.push(d.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        let tunnels: Vec<_> = r.tunnels.iter().map(|&[a, b]| [d[a], d[b]]).collect();
        let mut profile = vec![];
        let height = |i: usize| ground(xz[i][0], xz[i][1]);
        // Follow the grade between the abutments, even around a curve.
        // Intermediate nodes locate the deck in plan. Sampling them would
        // send the rails down to the road or water beneath it.
        let mut bridges = Vec::with_capacity(r.bridges.len());
        for &[a, b] in &r.bridges {
            bridges.push([d[a], d[b]]);
            profile.extend([[d[a], height(a)], [d[b], height(b)]]);
        }
        // Linear grades through the hills, flat at platforms. In short covered
        // cuts and Caltrain's tunnels use only portal levels. The Market Street
        // bores share the vertical separation of the two Embarcadero decks.
        for &[a, b] in &r.tunnels {
            let long = d[b] - d[a] > 500. * k && r.line != "Caltrain";
            let depth = if bart {
                datum.muni - datum.bart + 11. * k
            } else if r.line == "T" {
                21. * k
            } else {
                11. * k
            };
            let edge = |i| {
                if long && (i == 0 || i + 1 == d.len()) {
                    height(i) - depth
                } else {
                    height(i)
                }
            };
            profile.push([d[a], edge(a)]);
            if long {
                for s in &r.stops {
                    if s.index < a || s.index > b {
                        continue;
                    }
                    let at = d[s.index];
                    let span = s.length.unwrap_or(75.) * 0.5 * k;
                    let y = if emb.is_some_and(|(i, _)| i == s.index) {
                        rail
                    } else {
                        height(s.index) - depth
                    };
                    if at - d[a] < span || d[b] - at < span {
                        continue;
                    }
                    let span = if s.name == "Embarcadero" {
                        span.max(120. * k)
                    } else {
                        span
                    };
                    profile.push([(at - span).max(d[a] + 0.01), y]);
                    profile.push([(at + span).min(d[b] - 0.01), y]);
                }
            }
            profile.push([d[b], edge(b)]);
        }
        profile.sort_by(|a, b| a[0].total_cmp(&b[0]));
        Self {
            d,
            xz,
            tunnels,
            bridges,
            profile,
        }
    }

    pub fn underground(&self, d: f64) -> bool {
        self.tunnels.iter().any(|&[a, b]| d >= a && d <= b)
    }

    /// Position in plan for culling without a ground or profile lookup.
    pub fn xz_at(&self, s: f64) -> [f64; 2] {
        let i = self
            .d
            .partition_point(|&d| d < s)
            .clamp(1, self.d.len() - 1);
        let t = (s - self.d[i - 1]) / (self.d[i] - self.d[i - 1]);
        [0, 1].map(|j| self.xz[i - 1][j] + t * (self.xz[i][j] - self.xz[i - 1][j]))
    }

    pub fn point(&self, s: f64, ground: &dyn Fn(f64, f64) -> f64) -> [f64; 3] {
        let [x, z] = self.xz_at(s);
        let y = if self.underground(s) || self.bridges.iter().any(|&[a, b]| a <= s && s <= b) {
            let j = self
                .profile
                .partition_point(|q| q[0] < s)
                .clamp(1, self.profile.len() - 1);
            let [a, h] = self.profile[j - 1];
            let [b, g] = self.profile[j];
            h + (g - h) * ((s - a) / (b - a).max(1e-6)).clamp(0., 1.)
        } else {
            ground(x, z)
        };
        [x, y, z]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn station_deck() -> crate::subway_deck::StationBuild {
        let st = crate::subway::station("Embarcadero").unwrap();
        crate::subway_deck::build_on_terrain(st, crate::subway::dimensions().unwrap(), &|_, _| 0.)
            .unwrap()
    }

    #[test]
    fn rail_bridges_follow_abutment_grades_and_tunnels_meet_the_surface() {
        let datum = Datum::from_deck(&station_deck());
        let ground = |x: f64, z: f64| (x * 0.1).sin() + z * 0.01;
        let mut spans = 0;
        for r in routes().unwrap() {
            let path = Alignment::new(r, &datum, &ground);
            let height = |i: usize| ground(path.xz[i][0], path.xz[i][1]);
            for &[a, b] in &r.bridges {
                spans += 1;
                for t in [0., 0.25, 0.5, 0.75, 1.] {
                    let s = (1. - t) * path.d[a] + t * path.d[b];
                    let [x, y, z] = path.point(s, &|_, _| panic!("sampled ground under a bridge"));
                    assert_eq!(path.xz_at(s), [x, z]);
                    assert!(!path.underground(s));
                    assert!((y - ((1. - t) * height(a) + t * height(b))).abs() < 1e-8);
                }
            }
            for &i in r.tunnels.iter().flatten() {
                // A route cut off inside a bore has no portal at that end.
                if i > 0 && i + 1 < path.d.len() {
                    let y = path.point(path.d[i], &ground)[1];
                    assert!((y - height(i)).abs() < 1e-8, "{} portal {i}", r.line);
                }
            }
        }
        assert!(spans > 0);
    }

    #[test]
    fn rail_routes_are_directed_complete_and_meet_the_drawn_rails() {
        let routes = routes().unwrap();
        let b = station_deck();
        let datum = Datum::from_deck(&b);
        for line in ["BART", "J", "K", "L", "M", "N", "T", "Caltrain"] {
            for direction in [0, 1] {
                let r = routes
                    .iter()
                    .find(|r| r.line == line && r.direction == direction)
                    .unwrap();
                if line == "BART" {
                    assert_eq!(r.stops.len(), 8);
                }
                if line == "Caltrain" {
                    assert_eq!(r.stops.len(), 3);
                }
                let a = Alignment::new(r, &datum, &|_, _| 0.);
                assert!(a.d.windows(2).all(|p| p[0] < p[1]));
                for s in &r.stops {
                    let p = a.point(a.d[s.index], &|_, _| 0.);
                    assert!(p.iter().all(|x| x.is_finite()));
                    if s.name == "Embarcadero" {
                        let level = if line == "BART" { -3 } else { -2 };
                        let gap = b
                            .rails
                            .chunks_exact(2)
                            .filter(|r| r[0].0 == level)
                            .map(|pair| {
                                let mid = |j: usize| {
                                    [0, 1, 2].map(|k| (pair[0].1[j][k] + pair[1].1[j][k]) * 0.5)
                                };
                                let (u, v) = (mid(0), mid(1));
                                let t = (((p[0] - u[0]) * (v[0] - u[0])
                                    + (p[2] - u[2]) * (v[2] - u[2]))
                                    / ((v[0] - u[0]).powi(2) + (v[2] - u[2]).powi(2)))
                                .clamp(0., 1.);
                                ((p[0] - u[0] - t * (v[0] - u[0]))
                                    .hypot(p[2] - u[2] - t * (v[2] - u[2])))
                                .hypot(p[1] - u[1])
                            })
                            .fold(f64::INFINITY, f64::min);
                        assert!(gap < 0.12, "{} {} off rail by {gap}", line, direction);
                    }
                }
            }
        }
    }
}
