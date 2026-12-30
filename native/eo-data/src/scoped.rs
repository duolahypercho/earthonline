//! Live settings with scope: one value for one placed thing, one asset or material, one place,
//! or the world. A setting is a parameter of a record table (`material_record`) that names the
//! scopes it may be set at; its owner reads it with [`Scoped::resolve`]. Nothing here knows about
//! cars, walls, a city or the GPU.
//!
//! A scope is written as text, and holds values by setting name (`<record id>.<parameter>`):
//!
//! * `object/<id>`: one placed thing. An id may hold slashes, `object/<building>/<item>`, never an `@`;
//! * `asset/<id>`, `material/<id>`: every use of it. With `@<place>` after it, its use there only;
//! * a place: `building/<id>`, `block/<lat>,<lon>` (the block that holds the point), `area/<name>`
//!   (drawn: its edits hold the `outline`), `city/<id>`, `climate/<id>`;
//! * `world`.
//!
//! The first of these that sets a value gives it: the object; the asset, then the material, in
//! each place the thing stands in, the smallest place first; the asset; the material; each place,
//! the smallest first; the world; the table. Places of one size go by name. Each setting falls
//! through on its own. A table's value may be null: the thing keeps its own.
//!
//! A place reaches what stands in it (`Here::at` for an outline), so an edit to one changes nothing
//! outside. A drawn area may ease its numbers in from the wider value over `blend_m` inside its
//! edge; names, colours and on or off change at the edge.
//!
//! The edits are data ([`Layer`]): a map or a city can ship its own.

use crate::material_record::{Param, Reach, Value};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA: &str = "eo-scoped-settings/1";

/// Latitude and longitude, degrees.
pub type LatLon = [f64; 2];

/// What is set at one scope. `outline` and `blend_m` are a drawn area's.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Edits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<Vec<LatLon>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_m: Option<f64>,
    #[serde(flatten)]
    pub values: BTreeMap<String, Value>,
}

/// Every scoped edit, by scope.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub schema: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub about: String,
    pub at: BTreeMap<String, Edits>,
}

impl Layer {
    pub fn parse(text: &str) -> Result<Self> {
        let layer: Self = serde_json::from_str(text).context("scoped settings")?;
        ensure!(layer.schema == SCHEMA, "scoped settings: schema {:?}, expected {SCHEMA:?}", layer.schema);
        Ok(layer)
    }

    pub fn text(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(&Self { schema: SCHEMA.into(), ..self.clone() })? + "\n")
    }
}

/// A scope, read from its text. Neither: the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scope<'a> {
    /// An object, an asset or a material.
    pub of: Option<(Reach, &'a str)>,
    pub place: Option<(Reach, &'a str)>,
}

impl<'a> Scope<'a> {
    pub fn parse(text: &'a str) -> Result<Self> {
        let one = |t: &'a str| -> Result<(Reach, &'a str)> {
            let (kind, id) = t.split_once('/').with_context(|| format!("{t:?} is not a scope: object/, asset/, material/, building/, block/, area/, city/, climate/ and an id, or world"))?;
            let kind = match kind {
                "object" => Reach::Object,
                "asset" => Reach::Asset,
                "material" => Reach::Material,
                "building" => Reach::Building,
                "block" => Reach::Block,
                "area" => Reach::Area,
                "city" => Reach::City,
                "climate" => Reach::Climate,
                _ => anyhow::bail!("{kind:?} is no kind of scope"),
            };
            ensure!(!id.trim().is_empty() && id.len() <= 200 && !id.contains('@'), "{t:?}: its id is empty, too long or holds an @");
            if kind == Reach::Block {
                block_point(id)?;
            }
            Ok((kind, id))
        };
        if text == "world" {
            return Ok(Self { of: None, place: None });
        }
        if let Some((of, place)) = text.split_once('@') {
            let (of, place) = (one(of)?, one(place)?);
            ensure!(matches!(of.0, Reach::Asset | Reach::Material) && is_place(place.0), "{text:?}: only an asset or a material is set in a place, as material/<id>@building/<id>");
            return Ok(Self { of: Some(of), place: Some(place) });
        }
        let only = one(text)?;
        Ok(if is_place(only.0) { Self { of: None, place: Some(only) } } else { Self { of: Some(only), place: None } })
    }

    /// Whether a setting that may be set at `scopes` may be set here.
    fn allowed(&self, scopes: &[Reach]) -> bool {
        if self.of.is_none() && self.place.is_none() {
            return scopes.contains(&Reach::World);
        }
        self.of.is_none_or(|(kind, _)| scopes.contains(&kind)) && self.place.is_none_or(|(kind, _)| scopes.contains(&kind) || scopes.contains(&Reach::Place))
    }
}

fn is_place(kind: Reach) -> bool {
    matches!(kind, Reach::Building | Reach::Block | Reach::Area | Reach::City | Reach::Climate)
}

fn on_earth([lat, lon]: LatLon) -> bool {
    lat.abs() <= 90.0 && lon.abs() <= 180.0
}

/// The point a block is named by.
pub fn block_point(id: &str) -> Result<LatLon> {
    let point = id.split_once(',').and_then(|(lat, lon)| Some([lat.trim().parse().ok()?, lon.trim().parse().ok()?]));
    point.filter(|&p| on_earth(p)).with_context(|| format!("block/{id}: a block is named by a point in it, block/<latitude>,<longitude>"))
}

/// Finds the ground outline of a building, block or city, by kind and id. Blocks need one; without
/// it a building is smaller than any other place, and a city larger than any but a climate.
pub type Find = Box<dyn Fn(Reach, &str) -> Option<Vec<LatLon>> + Send>;

/// A place's outline on the ground, metres about its first corner.
#[derive(Clone, Debug, PartialEq)]
struct Shape {
    origin: LatLon,
    ring: Vec<[f64; 2]>,
    lo: [f64; 2],
    hi: [f64; 2],
    area_m2: f64,
}

/// Metres a degree of latitude spans on the mean sphere (IUGG mean radius 6371008.8 m).
const DEGREE_M: f64 = 6_371_008.8 * std::f64::consts::PI / 180.0;

fn local(origin: LatLon, at: LatLon) -> [f64; 2] {
    // the short way round, so an outline may cross the 180th meridian
    let east = (at[1] - origin[1] + 540.0).rem_euclid(360.0) - 180.0;
    [east * DEGREE_M * origin[0].to_radians().cos(), (at[0] - origin[0]) * DEGREE_M]
}

impl Shape {
    fn new(outline: &[LatLon]) -> Result<Self> {
        ensure!((3..=4096).contains(&outline.len()), "an outline has 3 to 4096 corners, [latitude, longitude]");
        ensure!(outline.iter().all(|&p| on_earth(p)), "an outline's corner is not a [latitude, longitude]");
        let origin = outline[0];
        let ring: Vec<_> = outline.iter().map(|&p| local(origin, p)).collect();
        let twice: f64 = edges(&ring).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum();
        let fold = |f: fn(f64, f64) -> f64| [0, 1].map(|k| ring.iter().map(|p| p[k]).reduce(f).unwrap_or(0.0));
        let shape = Self { origin, lo: fold(f64::min), hi: fold(f64::max), area_m2: twice.abs() / 2.0, ring };
        ensure!(shape.area_m2 > 0.0, "an outline encloses no ground");
        Ok(shape)
    }

    /// How far inside the edge a point is, metres; none outside.
    fn inside(&self, at: LatLon) -> Option<f64> {
        let [x, y] = local(self.origin, at);
        if x < self.lo[0] || y < self.lo[1] || x > self.hi[0] || y > self.hi[1] {
            return None;
        }
        let mut inside = false;
        let mut near = f64::INFINITY;
        for (a, b) in edges(&self.ring) {
            if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
                inside = !inside;
            }
            let d = [b[0] - a[0], b[1] - a[1]];
            let len = d[0] * d[0] + d[1] * d[1];
            let t = if len > 0.0 { (((x - a[0]) * d[0] + (y - a[1]) * d[1]) / len).clamp(0.0, 1.0) } else { 0.0 };
            near = near.min((x - a[0] - t * d[0]).hypot(y - a[1] - t * d[1]));
        }
        inside.then_some(near)
    }
}

fn edges(ring: &[[f64; 2]]) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
    (0..ring.len()).map(|i| (ring[i], ring[(i + 1) % ring.len()]))
}

/// A point well inside an outline: halfway across its widest part at the middle of its height.
pub fn point_in(outline: &[LatLon]) -> Result<LatLon> {
    let s = Shape::new(outline)?;
    let y = (s.lo[1] + s.hi[1]) / 2.0;
    let mut x: Vec<f64> = edges(&s.ring).filter(|(a, b)| (a[1] > y) != (b[1] > y)).map(|(a, b)| a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])).collect();
    x.sort_by(f64::total_cmp);
    let (from, to) = x.chunks_exact(2).map(|p| (p[0], p[1])).max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0))).context("an outline encloses no ground")?;
    let east = (from + to) / 2.0 / (DEGREE_M * s.origin[0].to_radians().cos());
    Ok([s.origin[0] + y / DEGREE_M, (s.origin[1] + east + 540.0).rem_euclid(360.0) - 180.0])
}

/// What a thing is and where it stands: what its owner knows of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Here<'a> {
    pub object: Option<&'a str>,
    pub asset: Option<&'a str>,
    pub material: Option<&'a str>,
    pub building: Option<&'a str>,
    pub city: Option<&'a str>,
    pub climate: Option<&'a str>,
    pub at: Option<LatLon>,
}

/// A setting's value for one thing.
#[derive(Clone, Debug, PartialEq)]
pub struct Final {
    pub value: Value,
    /// The scope it came from; none: the table's value, or the thing's own.
    pub from: Option<String>,
    /// Eased with the wider value near a drawn area's edge.
    pub blended: bool,
}

/// A place some edit names.
struct Known {
    /// `<kind>/<id>`.
    text: String,
    kind: Reach,
    /// For the order only.
    size_m2: f64,
    shape: Option<Shape>,
    blend_m: f64,
}

/// The edits, ready to resolve.
#[derive(Default)]
pub struct Scoped {
    layer: Layer,
    /// Every place the layer names, the smallest first.
    places: Vec<Known>,
}

impl Scoped {
    /// `layer`, checked. `param` gives the parameter a setting name stands for.
    pub fn new<'p>(layer: Layer, param: impl Fn(&str) -> Option<&'p Param>, find: Option<&Find>) -> Result<Self> {
        crate::optics::validate(&layer)?;
        let mut places: Vec<Known> = vec![];
        for (text, edits) in &layer.at {
            let scope = Scope::parse(text)?;
            let area = text.strip_prefix("area/");
            ensure!(area.is_some() || (edits.outline.is_none() && edits.blend_m.is_none()), "{text}: only a drawn area (area/<name>) has an outline or blend_m");
            ensure!(area.is_some() || !edits.values.is_empty(), "{text}: nothing is set");
            for (name, value) in &edits.values {
                let p = param(name).with_context(|| format!("no setting {name}"))?;
                ensure!(!p.scopes.is_empty(), "{name} holds everywhere: it is changed on its record, not at a scope");
                ensure!(scope.allowed(&p.scopes), "{name} cannot be set at {text}, only at {}", scopes_text(&p.scopes));
                p.accepts(value).with_context(|| format!("{name} at {text}"))?;
            }
            let Some((kind, id)) = scope.place else { continue };
            let place = area.map_or_else(|| text.split_once('@').map_or(text.as_str(), |(_, p)| p), |_| text.as_str());
            if places.iter().any(|k| k.text == place) {
                continue;
            }
            let (outline, blend_m) = if kind == Reach::Area {
                let drawn = layer.at.get(place).with_context(|| format!("{text}: {place} is not drawn, set at.{place} with its outline"))?;
                let blend = drawn.blend_m.unwrap_or(0.0);
                ensure!((0.0..=10_000.0).contains(&blend), "{place}: blend_m is 0 to 10000 metres");
                (Some(drawn.outline.clone().with_context(|| format!("{place} needs an outline, [[latitude, longitude], ...]"))?), blend)
            } else {
                (find.and_then(|f| f(kind, id)), 0.0)
            };
            let shape = outline.map(|o| Shape::new(&o)).transpose().with_context(|| place.to_owned())?;
            ensure!(kind != Reach::Block || shape.is_some(), "{place}: no block is known there");
            let size_m2 = match (kind, &shape) {
                (Reach::Climate, _) => f64::INFINITY,
                (_, Some(s)) => s.area_m2,
                (Reach::City, None) => f64::MAX,
                _ => 0.0,
            };
            places.push(Known { text: place.to_owned(), kind, size_m2, shape, blend_m });
        }
        places.sort_by(|a, b| a.size_m2.total_cmp(&b.size_m2).then_with(|| a.text.cmp(&b.text)));
        Ok(Self { layer, places })
    }

    pub fn layer(&self) -> &Layer {
        &self.layer
    }

    pub fn is_empty(&self) -> bool {
        self.layer.at.is_empty()
    }

    /// The places `here` is in, the smallest first, each with how much of its value holds there.
    fn places<'s>(&'s self, here: &Here) -> impl DoubleEndedIterator<Item = (&'s str, f64)> {
        let mut out = vec![];
        for p in &self.places {
            let id = p.text.split_once('/').map_or("", |(_, id)| id);
            let share = match p.kind {
                Reach::Building => (here.building == Some(id)).then_some(1.0),
                Reach::City => (here.city == Some(id)).then_some(1.0),
                Reach::Climate => (here.climate == Some(id)).then_some(1.0),
                _ => here.at.zip(p.shape.as_ref()).and_then(|(at, s)| s.inside(at)).map(|d| {
                    let t = if p.blend_m > 0.0 { (d / p.blend_m).min(1.0) } else { 1.0 };
                    t * t * (3.0 - 2.0 * t)
                }),
            };
            if let Some(share) = share.filter(|s| *s > 0.0) {
                out.push((p.text.as_str(), share));
            }
        }
        out.into_iter()
    }

    /// `setting` for the thing at `here`, whose table entry is `param`. `own` is what the thing has
    /// when nothing sets it, for a setting whose table value is null.
    pub fn resolve(&self, setting: &str, param: &Param, here: &Here, own: &Value) -> Final {
        let mut last = Final { value: (if matches!(param.value, Value::Own) { own } else { &param.value }).clone(), from: None, blended: false };
        if self.is_empty() {
            return last;
        }
        // From the widest to the narrowest, each over the last.
        let mut over = |scope: &str, share: f64| {
            let Some(value) = self.layer.at.get(scope).and_then(|e| e.values.get(setting)) else { return };
            let eased = (share < 1.0).then(|| mix(&last.value, value, share)).flatten();
            last = Final { blended: eased.is_some(), value: eased.unwrap_or_else(|| value.clone()), from: Some(scope.to_owned()) };
        };
        let places: Vec<_> = self.places(here).rev().collect();
        over("world", 1.0);
        for (place, share) in &places {
            over(place, *share);
        }
        let kinds = [("material", here.material), ("asset", here.asset)];
        for (kind, id) in kinds {
            if let Some(id) = id {
                over(&format!("{kind}/{id}"), 1.0);
            }
        }
        for (place, share) in &places {
            for (kind, id) in kinds {
                if let Some(id) = id {
                    over(&format!("{kind}/{id}@{place}"), *share);
                }
            }
        }
        if let Some(id) = here.object {
            over(&format!("object/{id}"), 1.0);
        }
        last
    }
}

/// `share` of `b` over `a`, for numbers and lists of the same length.
fn mix(a: &Value, b: &Value, share: f64) -> Option<Value> {
    let m = |a: f64, b: f64| a + (b - a) * share;
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => Some(Value::Number(m(*a, *b))),
        (Value::Vector(a), Value::Vector(b)) if a.len() == b.len() => Some(Value::Vector(a.iter().zip(b).map(|(a, b)| m(*a, *b)).collect())),
        _ => None,
    }
}

/// The scopes a setting may be set at, as text.
pub fn scopes_text(scopes: &[Reach]) -> String {
    scopes.iter().map(|s| format!("{s:?}").to_lowercase()).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_record::RecordSet;

    /// Two cities no map here has: what a scope means depends on none.
    const TABLE: &str = r#"{"schema": "eo-material-records/1", "set": "t", "records": [
        {"id": "wall/weather", "master": "setting", "source": "derived: a test", "params": {
            "wear": {"value": null, "kind": "number", "bounds": [0, 1], "unit": "share", "scopes": ["object", "asset", "material", "place", "world"]},
            "tint": {"value": [1, 1, 1], "bounds": [0, 1], "scopes": ["material", "area", "world"]},
            "lit": {"value": false, "scopes": ["object", "place"]},
            "plants": {"value": "meadow", "kind": "name", "choices": ["meadow", "maquis"], "scopes": ["climate", "area"], "apply": "restart"},
            "gravity": {"value": 9.81, "bounds": [0, 30], "scopes": ["world"]},
            "height_m": 3.0}}]}"#;

    fn table() -> RecordSet {
        RecordSet::parse(TABLE).unwrap()
    }

    fn param<'a>(t: &'a RecordSet, name: &str) -> Option<&'a Param> {
        t.get("wall/weather")?.param(name.strip_prefix("wall/weather.")?).ok()
    }

    /// A square `side` metres wide with its south-west corner at `at`.
    fn square(at: LatLon, side: f64) -> Vec<LatLon> {
        let (n, e) = (side / DEGREE_M, side / DEGREE_M / at[0].to_radians().cos());
        vec![at, [at[0], at[1] + e], [at[0] + n, at[1] + e], [at[0] + n, at[1]]]
    }

    /// `metres` east and north of `at`.
    fn off(at: LatLon, east: f64, north: f64) -> LatLon {
        [at[0] + north / DEGREE_M, at[1] + east / DEGREE_M / at[0].to_radians().cos()]
    }

    const LYON: LatLon = [45.75, 4.85];

    fn find() -> Find {
        Box::new(|kind, id| match (kind, id) {
            (Reach::Block, _) => {
                let [lat, lon] = block_point(id).ok()?;
                ((LYON[0]..LYON[0] + 0.001).contains(&lat) && (LYON[1]..LYON[1] + 0.001).contains(&lon)).then(|| square(LYON, 80.0))
            }
            (Reach::City, "lyon") => Some(square([45.70, 4.77], 9000.0)),
            _ => None,
        })
    }

    fn scoped(at: serde_json::Value) -> Result<Scoped> {
        let t = table();
        let layer = Layer { at: serde_json::from_value(at)?, ..Default::default() };
        Scoped::new(layer, |n| param(&t, n), Some(&find()))
    }

    fn wear(s: &Scoped, here: Here) -> (f64, Option<String>) {
        let t = table();
        let f = s.resolve("wall/weather.wear", param(&t, "wall/weather.wear").unwrap(), &here, &Value::Number(0.111));
        let Value::Number(v) = f.value else { panic!("{f:?}") };
        (v, f.from)
    }

    fn everywhere() -> Here<'static> {
        Here { object: Some("b1/door-7"), asset: Some("door/oak"), material: Some("wood/oak"), building: Some("b1"), city: Some("lyon"), climate: Some("Cfb"), at: Some(off(LYON, 40.0, 40.0)) }
    }

    #[test]
    fn the_narrowest_scope_wins_and_each_one_cleared_falls_to_the_next() {
        let block = format!("block/{},{}", LYON[0] + 0.0001, LYON[1] + 0.0001);
        let order = [
            "object/b1/door-7".to_owned(),
            "asset/door/oak@building/b1".into(),
            "material/wood/oak@building/b1".into(),
            format!("asset/door/oak@{block}"),
            format!("material/wood/oak@{block}"),
            "asset/door/oak@area/quarter".into(),
            "material/wood/oak@area/quarter".into(),
            "asset/door/oak@city/lyon".into(),
            "material/wood/oak@city/lyon".into(),
            "asset/door/oak@climate/Cfb".into(),
            "material/wood/oak@climate/Cfb".into(),
            "asset/door/oak".into(),
            "material/wood/oak".into(),
            "building/b1".into(),
            block.clone(),
            "area/quarter".into(),
            "city/lyon".into(),
            "climate/Cfb".into(),
            "world".into(),
        ];
        let mut at = serde_json::Map::new();
        for (i, scope) in order.iter().enumerate() {
            at.insert(scope.clone(), serde_json::json!({"wall/weather.wear": 0.9 - 0.04 * i as f64}));
        }
        at["area/quarter"]["outline"] = serde_json::json!(square(LYON, 400.0));
        for (i, scope) in order.iter().enumerate() {
            let (v, from) = wear(&scoped(at.clone().into()).unwrap(), everywhere());
            assert_eq!(from.as_deref(), Some(scope.as_str()));
            assert!((v - (0.9 - 0.04 * i as f64)).abs() < 1e-12, "{scope}: {v}");
            at[scope].as_object_mut().unwrap().remove("wall/weather.wear");
            if scope != "area/quarter" {
                at.remove(scope);
            }
        }
        assert_eq!(wear(&scoped(at.into()).unwrap(), everywhere()), (0.111, None), "unset is the thing's own, not zero");
    }

    #[test]
    fn a_scope_reaches_nothing_else() {
        let s = scoped(serde_json::json!({
            "object/b1/door-7": {"wall/weather.wear": 0.9}, "building/b1": {"wall/weather.wear": 0.8}, "city/lyon": {"wall/weather.wear": 0.7},
            "material/wood/oak@building/b2": {"wall/weather.wear": 0.6}, "climate/Csb": {"wall/weather.wear": 0.5},
        }))
        .unwrap();
        let elsewhere = Here { building: Some("b9"), city: Some("porto"), climate: Some("Cfb"), at: Some([41.15, -8.61]), ..Default::default() };
        assert_eq!(wear(&s, elsewhere), (0.111, None));
        assert_eq!(wear(&s, Here { building: Some("b2"), ..elsewhere }), (0.111, None), "another material in that building");
        assert_eq!(wear(&s, Here { building: Some("b2"), material: Some("wood/oak"), ..elsewhere }).0, 0.6);
        assert_eq!(wear(&s, Here { climate: Some("Csb"), ..elsewhere }).0, 0.5);
        assert_eq!(wear(&s, Here { building: Some("b1"), ..elsewhere }).0, 0.8);
        assert_eq!(wear(&s, Here { city: Some("lyon"), ..elsewhere }).0, 0.7);
        assert_eq!(wear(&s, Here::default()), (0.111, None), "a thing its owner says nothing of");
    }

    #[test]
    fn overlapping_places_go_by_ground_area_then_by_name() {
        let s = scoped(serde_json::json!({
            "area/wide": {"outline": square(LYON, 500.0), "wall/weather.wear": 0.2},
            "area/small": {"outline": square(off(LYON, 100.0, 100.0), 50.0), "wall/weather.wear": 0.9},
            "area/twin-b": {"outline": square(off(LYON, 300.0, 300.0), 50.0), "wall/weather.wear": 0.4},
            "area/twin-a": {"outline": square(off(LYON, 300.0, 300.0), 50.0), "wall/weather.wear": 0.3},
        }))
        .unwrap();
        let at = |e, n| wear(&s, Here { at: Some(off(LYON, e, n)), ..Default::default() });
        assert_eq!(at(120.0, 120.0), (0.9, Some("area/small".into())));
        assert_eq!(at(20.0, 20.0), (0.2, Some("area/wide".into())));
        assert_eq!(at(320.0, 320.0), (0.3, Some("area/twin-a".into())));
        assert_eq!(at(-1.0, 20.0), (0.111, None), "a metre outside");
    }

    #[test]
    fn a_drawn_area_eases_numbers_in_inside_its_edge_only() {
        let s = scoped(serde_json::json!({
            "world": {"wall/weather.wear": 0.2},
            "area/a": {"outline": square(LYON, 100.0), "blend_m": 10.0, "wall/weather.wear": 0.8, "wall/weather.tint": [0.5, 0, 1], "wall/weather.lit": true},
        }))
        .unwrap();
        let at = |e| wear(&s, Here { at: Some(off(LYON, e, 50.0)), ..Default::default() }).0;
        assert_eq!(at(-0.01), 0.2);
        assert!((at(5.0) - 0.5).abs() < 1e-6, "{}", at(5.0));
        assert!((at(10.1) - 0.8).abs() < 1e-12 && (at(50.0) - 0.8).abs() < 1e-12);
        let mut last = 0.0;
        for i in 0..=20 {
            let v = at(f64::from(i) * 0.5 + 0.01);
            assert!(v >= last && (0.2..=0.8).contains(&v), "{v}");
            last = v;
        }
        let t = table();
        let here = Here { at: Some(off(LYON, 5.0, 50.0)), ..Default::default() };
        let tint = s.resolve("wall/weather.tint", param(&t, "wall/weather.tint").unwrap(), &here, &Value::Own);
        let Value::Vector(v) = &tint.value else { panic!() };
        assert!(tint.blended && (v[0] - 0.75).abs() < 1e-6 && (v[1] - 0.5).abs() < 1e-6 && v[2] == 1.0, "{v:?}");
        let lit = s.resolve("wall/weather.lit", param(&t, "wall/weather.lit").unwrap(), &here, &Value::Own);
        assert_eq!((lit.value, lit.blended), (Value::Flag(true), false));
    }

    #[test]
    fn an_edit_out_of_its_range_kind_or_scope_is_refused_with_a_reason() {
        for (at, why) in [
            (serde_json::json!({"world": {"wall/weather.wear": 1.5}}), "outside its bounds"),
            (serde_json::json!({"world": {"wall/weather.wear": null}}), "it is a number"),
            (serde_json::json!({"world": {"wall/weather.wear": "worn"}}), "it is a number"),
            (serde_json::json!({"world": {"wall/weather.tint": [1, 1]}}), "3 numbers"),
            (serde_json::json!({"climate/Cfb": {"wall/weather.plants": "jungle"}}), "is not one of"),
            (serde_json::json!({"world": {"wall/weather.shine": 1}}), "no setting"),
            (serde_json::json!({"world": {"wall/weather.height_m": 4}}), "holds everywhere"),
            (serde_json::json!({"building/b1": {"wall/weather.gravity": 1.6}}), "only at world"),
            (serde_json::json!({"building/b1": {"wall/weather.tint": [1, 1, 1]}}), "only at material, area, world"),
            (serde_json::json!({"world": {"wall/weather.lit": true}}), "only at object, place"),
            (serde_json::json!({"material/wood/oak@building/b1": {"wall/weather.tint": [1, 1, 1]}}), "cannot be set"),
            (serde_json::json!({"area/a": {"wall/weather.wear": 0.5}}), "needs an outline"),
            (serde_json::json!({"material/wood/oak@area/a": {"wall/weather.wear": 0.5}}), "is not drawn"),
            (serde_json::json!({"area/a": {"outline": [[45, 4], [45, 5]]}}), "3 to 4096"),
            (serde_json::json!({"area/a": {"outline": [[45, 4], [45, 5], [45, 6]]}}), "encloses no ground"),
            (serde_json::json!({"area/a": {"outline": [[95, 4], [45, 5], [46, 6]]}}), "not a [latitude"),
            (serde_json::json!({"area/a": {"outline": square(LYON, 9.0), "blend_m": -1}}), "blend_m"),
            (serde_json::json!({"building/b1": {"blend_m": 3, "wall/weather.wear": 0.5}}), "only a drawn area"),
            (serde_json::json!({"building/b1": {}}), "nothing is set"),
            (serde_json::json!({"block/north": {"wall/weather.wear": 0.5}}), "a point in it"),
            (serde_json::json!({"block/10,10": {"wall/weather.wear": 0.5}}), "no block is known"),
            (serde_json::json!({"object/a@building/b": {"wall/weather.wear": 0.5}}), "only an asset or a material"),
            (serde_json::json!({"planet/mars": {"wall/weather.wear": 0.5}}), "no kind of scope"),
            (serde_json::json!({"everywhere": {"wall/weather.wear": 0.5}}), "not a scope"),
        ] {
            let e = scoped(at.clone()).err().map(|e| format!("{e:#}")).unwrap_or_default();
            assert!(e.contains(why), "{at}: {e:?}, expected {why:?}");
        }
    }

    #[test]
    fn a_layer_reads_back_as_written() {
        let s = scoped(serde_json::json!({
            "area/a": {"outline": square(LYON, 100.0), "blend_m": 5.0, "wall/weather.wear": 0.25},
            "city/lyon": {"wall/weather.lit": true, "wall/weather.plants": "maquis"},
        }));
        assert!(format!("{:#}", s.err().unwrap()).contains("only at climate, area"));
        let s = scoped(serde_json::json!({
            "area/a": {"outline": square(LYON, 100.0), "blend_m": 5.0, "wall/weather.wear": 0.25, "wall/weather.plants": "maquis"},
            "city/lyon": {"wall/weather.lit": true},
        }))
        .unwrap();
        let text = s.layer().text().unwrap();
        let back = Layer::parse(&text).unwrap();
        assert_eq!(back.at, s.layer().at);
        assert_eq!(back.text().unwrap(), text);
        assert!(Layer::parse(&text.replace(SCHEMA, "eo-scoped-settings/9")).is_err());
        assert!(Layer::parse(r#"{"schema": "eo-scoped-settings/1", "at": {}, "extra": 1}"#).is_err());
    }

    #[test]
    fn an_outline_may_cross_the_180th_meridian() {
        let fiji = [-16.8, 179.995];
        let ring = vec![fiji, [-16.8, -179.995], [-16.79, -179.995], [-16.79, 179.995]];
        let s = scoped(serde_json::json!({"area/taveuni": {"outline": ring.clone(), "wall/weather.wear": 0.7}})).unwrap();
        let at = |p| wear(&s, Here { at: Some(p), ..Default::default() }).0;
        assert_eq!(at([-16.795, 179.999]), 0.7);
        assert_eq!(at([-16.795, -179.999]), 0.7);
        assert_eq!(at([-16.795, 179.99]), 0.111);
        assert_eq!(at([-16.795, 0.0]), 0.111);
        let l_shape = [off(LYON, 0.0, 0.0), off(LYON, 100.0, 0.0), off(LYON, 100.0, 10.0), off(LYON, 10.0, 10.0), off(LYON, 10.0, 100.0), off(LYON, 0.0, 100.0)];
        for ring in [&ring[..], &l_shape] {
            assert!(Shape::new(ring).unwrap().inside(point_in(ring).unwrap()).is_some_and(|d| d > 1.0));
        }
    }
}
