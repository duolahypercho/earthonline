//! (`--car-hud`) What a car's centre screen draws: the real streets round the car, turned so the
//! car's nose is up, with the street it is on and the next one ahead. The host writes the rows
//! into the renderer's spare agent slots; eo-render `car_screen.wgsl` draws them.

use crate::route::{Route, Turn, say};
use eo_data::City;
use std::collections::HashMap;

/// The rows' mark, so the shader reads them only when a host has written them.
pub const MAGIC: f32 = 30519.0;
/// Rows before the segments: counts, clock, the next street's letters, this street's, the next
/// turn, the fuel and temperature needles and their pivots.
pub const HEADER_ROWS: usize = 12;
/// At most this many of the rows are the way to the marked place.
const ROUTE: usize = 48;
/// All rows: 56 agent slots of 64 bytes.
pub const ROWS: usize = 224;
const SEGMENTS: usize = ROWS - HEADER_ROWS;
/// Letters of a street's name on the screen.
pub const NAME_LEN: usize = 12;
/// How far from the car streets are gathered, metres (the screen shows 130 to each side).
const REACH_M: f32 = 210.0;
const CELL_M: f32 = 100.0;
/// A blank letter.
const BLANK: f32 = 255.0;

struct Seg {
    a: [f32; 2],
    b: [f32; 2],
    /// `map::road_class`: 2 residential, 3 secondary and tertiary, 4 primary, 5 motorway.
    class: u8,
    name: u32,
}

pub struct NavIndex {
    segs: Vec<Seg>,
    names: Vec<String>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

/// A street's letters as the screen's font numbers them: 0 to 9, A to H, then the plates' font
/// without I, O and Q (33, 34, 35 here); anything else blank.
pub fn glyph(c: char) -> f32 {
    const PLATE: &str = "0123456789ABCDEFGHJKLMNPRSTUVWXYZIOQ";
    PLATE.find(c.to_ascii_uppercase()).map_or(BLANK, |i| i as f32)
}

/// A name as a street sign shortens it, so that it fits: "Moraga Street" is "Moraga St".
pub fn short(name: &str) -> String {
    let words: Vec<&str> = name.split_whitespace().collect();
    let Some((last, first)) = words.split_last().filter(|(_, first)| !first.is_empty()) else { return name.to_string() };
    let last = match *last {
        "Street" => "St",
        "Avenue" => "Ave",
        "Boulevard" => "Blvd",
        "Drive" => "Dr",
        "Road" => "Rd",
        "Court" => "Ct",
        "Place" => "Pl",
        "Lane" => "Ln",
        "Terrace" => "Ter",
        "Highway" => "Hwy",
        "Freeway" => "Fwy",
        "Parkway" => "Pkwy",
        other => other,
    };
    format!("{} {last}", first.join(" "))
}

fn letters(name: &str) -> [f32; NAME_LEN] {
    let mut out = [BLANK; NAME_LEN];
    for (o, c) in out.iter_mut().zip(short(name).chars()) {
        *o = glyph(c);
    }
    out
}

/// Distance from `p` to the segment `a` `b`.
fn distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let e = [b[0] - a[0], b[1] - a[1]];
    let t = (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-6)).clamp(0.0, 1.0);
    (p[0] - a[0] - t * e[0]).hypot(p[1] - a[1] - t * e[1])
}

impl NavIndex {
    pub fn build(city: &City) -> NavIndex {
        Self::from_roads(city.roads.iter().filter(|r| !r.tunnel).map(|r| (r.name.as_str(), crate::map::road_class(&r.highway), r.points.as_slice())))
    }

    /// From (name, class, line) in city metres. Paths and service lanes are left out.
    pub fn from_roads<'a>(roads: impl Iterator<Item = (&'a str, usize, &'a [[f32; 2]])>) -> NavIndex {
        let mut index = NavIndex { segs: vec![], names: vec![String::new()], cells: HashMap::new() };
        let mut known: HashMap<String, u32> = HashMap::new();
        for (name, class, points) in roads {
            if class < 2 {
                continue;
            }
            let name = name.trim();
            let name = if name.starts_with("SF Rd") { "" } else { name };
            let id = if name.is_empty() {
                0
            } else {
                *known.entry(name.to_string()).or_insert_with(|| {
                    index.names.push(name.to_string());
                    index.names.len() as u32 - 1
                })
            };
            for w in points.windows(2) {
                let at = index.segs.len() as u32;
                index.segs.push(Seg { a: w[0], b: w[1], class: class as u8, name: id });
                let (lo, hi) = ([w[0][0].min(w[1][0]), w[0][1].min(w[1][1])], [w[0][0].max(w[1][0]), w[0][1].max(w[1][1])]);
                for x in (lo[0] / CELL_M).floor() as i32..=(hi[0] / CELL_M).floor() as i32 {
                    for z in (lo[1] / CELL_M).floor() as i32..=(hi[1] / CELL_M).floor() as i32 {
                        index.cells.entry((x, z)).or_default().push(at);
                    }
                }
            }
        }
        index
    }

    fn around(&self, p: [f32; 2], reach: f32) -> Vec<u32> {
        let cell = |v: f32| (v / CELL_M).floor() as i32;
        let mut found = vec![];
        for x in cell(p[0] - reach)..=cell(p[0] + reach) {
            for z in cell(p[1] - reach)..=cell(p[1] + reach) {
                found.extend(self.cells.get(&(x, z)).into_iter().flatten().copied());
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// The named street nearest `p` within `max_m`.
    fn named_at(&self, p: [f32; 2], max_m: f32) -> Option<u32> {
        self.around(p, max_m)
            .into_iter()
            .map(|i| &self.segs[i as usize])
            .filter(|s| s.name != 0)
            .map(|s| (distance(p, s.a, s.b), s.name))
            .filter(|(d, _)| *d <= max_m)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, n)| n)
    }

    /// This street's name and the next other one ahead (empty when there is none).
    pub fn streets(&self, at: [f32; 2], heading: f32) -> (&str, &str) {
        let here = self.named_at(at, 25.0).unwrap_or(0);
        let ahead = [heading.sin(), -heading.cos()];
        let next = (3..=50)
            .filter_map(|i| {
                let d = i as f32 * 6.0;
                self.named_at([at[0] + ahead[0] * d, at[1] + ahead[1] * d], 7.0)
            })
            .find(|n| *n != here)
            .unwrap_or(0);
        (&self.names[here as usize], &self.names[next as usize])
    }

    /// The screen's rows for a car at `at` (city metres: x east, z south) heading `heading`
    /// (0 north, positive east) at `hour`, on a screen `aspect` high per wide. Segments are
    /// (right, ahead) metres from the car, the main roads first.
    pub fn rows(&self, at: [f32; 2], heading: f32, hour: f32, aspect: f32, trip: Option<(&Route, bool)>) -> Vec<[f32; 4]> {
        let (sin, cos) = heading.sin_cos();
        let local = |p: [f32; 2]| {
            let d = [p[0] - at[0], p[1] - at[1]];
            [d[0] * cos + d[1] * sin, d[0] * sin - d[1] * cos]
        };
        let mut near: Vec<(bool, f32, u32)> = self
            .around(at, REACH_M)
            .into_iter()
            .filter_map(|i| {
                let s = &self.segs[i as usize];
                let d = distance(at, s.a, s.b);
                (d <= REACH_M).then_some((s.class < 3, d, i))
            })
            .collect();
        near.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        // the way ahead takes its rows first
        let way: Vec<&[[f32; 2]]> = trip.map_or_else(Vec::new, |(r, _)| {
            let from = r.nearest(at).0;
            r.points[from..].windows(2).filter(|s| distance(at, s[0], s[1]) <= REACH_M).take(ROUTE).collect()
        });
        near.truncate(SEGMENTS - way.len());
        let major = near.iter().filter(|n| !n.0).count();
        let mut rows = vec![[0.0; 4]; ROWS];
        rows[0] = [MAGIC, major as f32, near.len() as f32, aspect];
        // the car's own place, so only its screen shows this map
        rows[1] = [hour.rem_euclid(24.0), at[0], at[1], way.len() as f32];
        let (here, mut next) = self.streets(at, heading);
        if let Some((route, mph)) = trip {
            let (turn, m, into) = route.next_turn(at);
            let (value, unit) = say(m, mph);
            let code = match turn {
                Turn::Left => 1.0,
                Turn::Right => 2.0,
                Turn::Back => 3.0,
                Turn::Arrive => 4.0,
            };
            let unit = match unit {
                "ft" => 0.0,
                "mi" => 1.0,
                "m" => 2.0,
                _ => 3.0,
            };
            rows[8] = [code, value, unit, 0.0];
            next = into;
        }
        for (first, name) in [(2, next), (5, here)] {
            for (i, v) in letters(name).iter().enumerate() {
                rows[first + i / 4][i % 4] = *v;
            }
        }
        for (row, (_, _, i)) in rows[HEADER_ROWS..].iter_mut().zip(&near) {
            let s = &self.segs[*i as usize];
            let (a, b) = (local(s.a), local(s.b));
            *row = [a[0], a[1], b[0], b[1]];
        }
        for (row, s) in rows[HEADER_ROWS + near.len()..].iter_mut().zip(&way) {
            let (a, b) = (local(s[0]), local(s[1]));
            *row = [a[0], a[1], b[0], b[1]];
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Market Street running north, a cross street 60 m ahead, a footpath.
    fn town() -> NavIndex {
        let roads: [(&str, usize, &[[f32; 2]]); 3] = [("Oak St", 2, &[[-80.0, -60.0], [80.0, -60.0]]), ("Market St", 4, &[[0.0, 100.0], [0.0, -200.0]]), ("Path", 0, &[[1.0, 0.0], [1.0, -30.0]])];
        NavIndex::from_roads(roads.into_iter())
    }

    #[test]
    fn the_screen_is_turned_with_the_car_and_names_the_streets() {
        let town = town();
        assert_eq!(town.streets([0.0, 0.0], 0.0), ("Market St", "Oak St"));
        let rows = town.rows([0.0, 0.0], 0.0, 25.5, 0.46, None);
        assert_eq!(rows.len(), ROWS);
        assert_eq!(rows[0], [MAGIC, 1.0, 2.0, 0.46], "one main road, one side street, no path");
        assert_eq!(rows[1], [1.5, 0.0, 0.0, 0.0]);
        assert_eq!(rows[HEADER_ROWS], [0.0, -100.0, 0.0, 200.0], "north is ahead");
        assert_eq!(rows[HEADER_ROWS + 1], [-80.0, 60.0, 80.0, 60.0], "east is right");
        assert_eq!(&rows[5][..], &[glyph('M'), glyph('A'), glyph('R'), glyph('K')]);
        let route = Route { points: vec![[0.0, 0.0], [0.0, -60.0], [80.0, -60.0]], joints: vec![1], streets: vec!["Market St".into(), "Oak St".into()], ..Route::default() };
        let trip = town.rows([0.0, 0.0], 0.0, 0.0, 0.46, Some((&route, true)));
        assert_eq!((trip[1][3], trip[8]), (2.0, [2.0, 200.0, 0.0, 0.0]), "right turn in 200 ft");
        assert_eq!(trip[HEADER_ROWS + 2], [0.0, 0.0, 0.0, 60.0], "the way follows the streets' rows");
        // heading east: what was north is now to the left
        let east = town.rows([0.0, 0.0], std::f32::consts::FRAC_PI_2, 0.0, 0.46, None);
        let market = east[HEADER_ROWS];
        assert!(market[0] > 90.0 && market[2] < -190.0 && market[1].abs() < 1e-3, "{market:?}");
    }

    #[test]
    fn a_long_name_is_shortened_as_on_a_sign() {
        assert_eq!(short("Moraga Street"), "Moraga St");
        assert_eq!(short("Sunset Boulevard"), "Sunset Blvd");
        assert_eq!((short("Broadway"), short("Street")), ("Broadway".to_string(), "Street".to_string()));
    }

    #[test]
    fn letters_the_plates_font_has_not_are_numbered_after_it() {
        assert_eq!([glyph('0'), glyph('a'), glyph('J'), glyph('Z'), glyph('I'), glyph('o'), glyph('Q')], [0.0, 10.0, 18.0, 32.0, 33.0, 34.0, 35.0]);
        assert_eq!(glyph(' '), BLANK);
    }

    /// The shader as naga reads it, after what the agents' module gives it.
    #[test]
    fn the_screen_shader_is_valid_wgsl_and_reads_the_rows_this_writes() {
        let screen = include_str!("../../eo-render/src/car_screen.wgsl");
        assert!(screen.contains(&format!("const AG_NAV_MAGIC: f32 = {MAGIC:.1};")));
        assert!(screen.contains(&format!("const AG_NAV_HEADER: u32 = {HEADER_ROWS}u;")));
        assert!(screen.contains(&format!("const AG_NAV_SLOTS: u32 = {}u;", ROWS / 4)));
        let source = format!(
            "struct AgAgent {{ pos: vec3f, model: u32, rot: vec4f, color: u32, flags: u32, anim: f32, steer: f32, speed: f32, scale: f32, clip_phase: f32, clip: u32 }}\n\
             @group(0) @binding(0) var<storage, read> ag_agents: array<AgAgent>;\n\
             const AG_FLAG_TURN_LEFT: u32 = 4u; const AG_FLAG_TURN_RIGHT: u32 = 8u;\n\
             struct Look {{ sun: vec3f }} var<private> look: Look;\n\
             @group(0) @binding(1) var<storage, read> ag_bones: array<vec4f>;\n\
             fn ag_screen_unit() -> f32 {{ return 1.; }}\n\
             fn ag_dial_face(p: vec2f, par: vec4f, f: f32) -> vec2f {{ return vec2f(0.); }}\n\
             fn ag_rotate_axis(v: vec3f, a: vec3f, c: f32, s: f32) -> vec3f {{ return v; }}\n\
             fn ag_screen_char(p: vec2f, c: vec2f, h: vec2f, k: u32, f: f32) -> f32 {{ return 0.; }}\n\
             fn ag_car_font_ink(b: vec2u, q: vec2f, f: vec2f) -> f32 {{ return 0.; }}\n\
             {screen}\n\
             @fragment fn main() -> @location(0) vec4f {{ if (ag_nav_ready(vec2f(0.))) {{ return vec4f(ag_nav_screen(vec2f(0.), 0.01, 1.), 1.); }} return vec4f(ag_screen_light(ag_dial_light(vec2f(0.), vec4f(0.), ag_dial_marks(vec2f(0.), vec4f(0.), 0.01), ag_agents[0], false, 0.01)) + ag_nav_turn(vec3f(0.), 30u, 0u), 1.); }}"
        );
        let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(Default::default(), Default::default()).validate(&module).expect("valid");
    }
}
