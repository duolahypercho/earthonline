//! (`--front-fittings`, off) Which box parts of a planned front a library item stands in for, from
//! the data table `eo-kit/data/fittings.json`: the fit, the replaced parts, and what varies from
//! one building to the next. Pure: eo-render `fittings` draws the items.

use std::sync::atomic::{AtomicBool, Ordering};

use serde::Deserialize;

use crate::elevation::Part;
use crate::frame::Basis;
use crate::js::JExt;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// `--front-fittings` / `--no-front-fittings`.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The parts of a kind, or with a meta `part` name, in either list.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Select {
    pub kinds: Vec<String>,
    pub parts: Vec<String>,
}

impl Select {
    fn takes(&self, p: &Part) -> bool {
        self.kinds.iter().any(|k| *k == p.kind) || p.meta.s("part").is_some_and(|m| self.parts.iter().any(|n| n == m))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum At {
    Bottom,
    Centre,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Plane {
    Wall,
    Front,
    Back,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub at: [f64; 3],
    pub color: [f64; 3],
    pub candela: f64,
    pub open_h: f64,
    pub hours: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub id: String,
    /// Building archetypes it applies to (none: any).
    #[serde(default)]
    pub archetypes: Vec<String>,
    pub anchor: Select,
    #[serde(default)]
    pub fit_width: Option<[f64; 2]>,
    #[serde(default)]
    pub fit_height: Option<[f64; 2]>,
    pub at: At,
    pub w: Plane,
    pub replaces: Select,
    #[serde(default)]
    pub margin_m: f64,
    pub variants: Vec<String>,
    /// `#rrggbb` multiplied onto the item's colour (none: as made).
    #[serde(default)]
    pub paints: Vec<String>,
    #[serde(default)]
    pub tilt_deg: f64,
    #[serde(default)]
    pub drop_m: f64,
    #[serde(default)]
    pub lod: u32,
    #[serde(default)]
    pub light: Option<Light>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Table {
    pub rules: Vec<Rule>,
}

/// The library key of an item's detail level.
pub fn library_key(asset: &str, lod: u32) -> String {
    if lod == 0 { asset.to_string() } else { format!("{asset}_lod{lod}") }
}

/// The table's bytes (None: unreadable).
pub fn table_bytes() -> Option<Vec<u8>> {
    std::fs::read(eo_data::native_dir().join("eo-kit/data/fittings.json")).ok()
}

/// One item on one front.
#[derive(Clone, Copy, Debug)]
pub struct Fitted {
    pub rule: usize,
    pub basis: Basis,
    /// The item's origin on the basis, and its world height.
    pub s: f64,
    pub y: f64,
    pub w: f64,
    pub variant: usize,
    pub paint: usize,
    /// About the wall's normal (radians), and down (m).
    pub tilt: f64,
    pub drop: f64,
}

/// What a building's own id gives one rule there: variant, paint, tilt and drop.
pub fn variety(building: &str, rule: &Rule) -> (usize, usize, f64, f64) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in building.bytes().chain([b'/']).chain(rule.id.bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    // FNV's low bits follow the last bytes too closely
    h = (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    let unit = |shift: u32| ((h >> shift) & 0xffff) as f64 / 65535.0;
    let pick = |shift: u32, n: usize| ((h >> shift) & 0xffff) as usize % n.max(1);
    let tilt = (unit(32) * 2.0 - 1.0) * rule.tilt_deg.to_radians();
    (pick(0, rule.variants.len()), pick(16, rule.paints.len()), tilt, unit(48) * rule.drop_m)
}

/// The anchor rectangle: [s0, s1, y0, y1], and the lead part's w range.
struct Rect {
    edge: Option<usize>,
    basis: Basis,
    r: [f64; 4],
    w: [f64; 2],
    lead: bool,
}

/// The items that fit `parts`, and which parts they replace. A rule whose items are not loaded
/// (`has`), or whose rectangle is out of its range, leaves the boxes.
pub fn fit(table: &Table, has: &dyn Fn(&str) -> bool, archetype: &str, building: &str, parts: &[Part]) -> (Vec<Fitted>, Vec<bool>) {
    let mut out = vec![];
    let mut replaced = vec![false; parts.len()];
    for (k, rule) in table.rules.iter().enumerate() {
        if !(rule.archetypes.is_empty() || rule.archetypes.iter().any(|a| a == archetype)) || rule.variants.is_empty() {
            continue;
        }
        let (variant, paint, tilt, drop) = variety(building, rule);
        if !has(&rule.variants[variant]) {
            continue;
        }
        // the anchor's parts, joined where they touch on one edge
        let mut rects: Vec<Rect> = vec![];
        for p in parts.iter().filter(|p| rule.anchor.takes(p)) {
            let lead = rule.anchor.kinds.first().is_some_and(|k| *k == p.kind) || p.meta.s("part").is_some_and(|m| rule.anchor.parts.first().is_some_and(|f| f == m));
            let mut new = Rect { edge: p.edge, basis: p.basis, r: [p.s0, p.s1, p.y0, p.y1], w: [p.w0, p.w1], lead };
            let touches = |a: &Rect, b: &Rect| a.edge == b.edge && a.r[0] <= b.r[1] + 0.05 && b.r[0] <= a.r[1] + 0.05 && a.r[2] <= b.r[3] + 0.05 && b.r[2] <= a.r[3] + 0.05;
            while let Some(i) = rects.iter().position(|o| touches(o, &new)) {
                let o = rects.swap_remove(i);
                new.r = [new.r[0].min(o.r[0]), new.r[1].max(o.r[1]), new.r[2].min(o.r[2]), new.r[3].max(o.r[3])];
                if o.lead && !new.lead {
                    (new.w, new.lead) = (o.w, true);
                }
            }
            rects.push(new);
        }
        rects.sort_by(|a, b| a.edge.cmp(&b.edge).then(a.r[0].total_cmp(&b.r[0])));
        for rect in rects {
            let [s0, s1, y0, y1] = rect.r;
            let within = |range: Option<[f64; 2]>, v: f64| range.is_none_or(|[lo, hi]| v >= lo - 1e-6 && v <= hi + 1e-6);
            if !(within(rule.fit_width, s1 - s0) && within(rule.fit_height, y1 - y0)) {
                continue;
            }
            let m = rule.margin_m;
            for (p, gone) in parts.iter().zip(&mut replaced) {
                let (s, y) = ((p.s0 + p.s1) / 2.0, (p.y0 + p.y1) / 2.0);
                if p.edge == rect.edge && s >= s0 - m && s <= s1 + m && y >= y0 - m && y <= y1 + m && rule.replaces.takes(p) {
                    *gone = true;
                }
            }
            let w = match rule.w {
                Plane::Wall => 0.0,
                Plane::Front => rect.w[1],
                Plane::Back => rect.w[0],
            };
            let y = if rule.at == At::Bottom { y0 } else { (y0 + y1) / 2.0 };
            out.push(Fitted { rule: k, basis: rect.basis, s: (s0 + s1) / 2.0, y, w, variant, paint, tilt, drop });
        }
    }
    (out, replaced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::{PartArgs, Plan};
    use serde_json::json;

    fn table() -> Table {
        serde_json::from_slice(&table_bytes().expect("the table")).expect("parses")
    }

    fn garage(width: f64) -> Vec<Part> {
        let mut plan = Plan::empty();
        let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let (s0, s1) = (1.0, 1.0 + width);
        for (kind, a, b, y0, part) in [
            ("roller-guide", s0, s0 + 0.08, 3.0, None),
            ("roller-door", s0 + 0.08, s1 - 0.08, 3.02, None),
            ("roller-guide", s1 - 0.08, s1, 3.0, None),
            ("trim", s0 - 0.1, s0, 3.0, Some("garage-casing")),
            ("course", s0 + 0.2, s0 + 0.6, 3.5, Some("door-panel")),
            // the entry door's panel, further along
            ("course", s1 + 0.8, s1 + 1.2, 3.5, Some("door-panel")),
        ] {
            let meta = part.map_or_else(|| json!({}), |p| json!({ "part": p }));
            plan.add_box(&basis, PartArgs::new(kind, "roller", a, b, y0, 5.15, -0.12, -0.08).edge(0).meta(meta));
        }
        plan.parts
    }

    #[test]
    fn a_door_fits_the_plans_opening_and_takes_only_its_boxes() {
        let (items, gone) = fit(&table(), &|_| true, "stucco-row", "sf-building-1", &garage(2.55));
        assert_eq!(items.len(), 1);
        assert!((items[0].s - 2.275).abs() < 1e-9 && (items[0].y - 3.0).abs() < 1e-9 && (items[0].w + 0.08).abs() < 1e-9);
        assert_eq!(gone, [true, true, true, true, true, false]);
    }

    #[test]
    fn an_opening_out_of_range_or_an_item_not_loaded_keeps_the_boxes() {
        for (width, loaded) in [(2.7, true), (2.3, true), (2.55, false)] {
            let (items, gone) = fit(&table(), &|_| loaded, "stucco-row", "sf-building-1", &garage(width));
            assert!(items.is_empty() && gone.iter().all(|g| !g), "{width} {loaded}");
        }
    }

    #[test]
    fn a_buildings_id_alone_varies_its_fittings() {
        let t = table();
        let rule = &t.rules[0];
        assert_eq!(variety("sf-building-7", rule), variety("sf-building-7", rule));
        let all: Vec<_> = (0..40).map(|i| variety(&format!("sf-building-{i}"), rule)).collect();
        let paints: std::collections::BTreeSet<usize> = all.iter().map(|v| v.1).collect();
        assert_eq!(paints.len(), rule.paints.len());
        assert!(all.windows(2).all(|w| w[0].2 != w[1].2));
        assert!(all.iter().all(|v| v.2.abs() <= rule.tilt_deg.to_radians() && v.3 >= 0.0 && v.3 <= rule.drop_m));
    }
}
