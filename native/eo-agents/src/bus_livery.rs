//! (`--bus-livery`) The city bus's paint schemes (`data/bus-liveries.json`, written by
//! scripts/assets/bus-liveries.py): each a base colour, up to four more, and up to
//! `MAX_ZONES` boxes on the body that take one of them.
//!
//! A bus carries its scheme in its own paint colour: the scheme's number sits in the
//! colour's lowest bits (`encode`), so `GpuAgent` stays as it is and the base stays the
//! instance's colour, whatever it is edited to. Number 0 is no scheme: one solid colour, as
//! before. The zones are a table of rows at the end of the library's materials (`install`),
//! one per model that carries schemes, found by the shader (agents_draw.wgsl `ag_livery`)
//! from the model's `joints`, which no vehicle uses.
//!
//! The zones are measured on the `--sf-city-bus` body; the fleet's older bus has other
//! proportions and carries none.

use crate::catalog::Lod;
use crate::library::Library;
use crate::{AgentMaterial, CLASS_VEHICLE, GpuModel, hex_linear, hex_packed};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// The colours of a scheme, by key; the first is the bus's own paint.
pub const KEYS: [&str; 5] = ["base", "a", "b", "c", "d"];
pub const MAX_ZONES: usize = 8;
/// The most schemes a colour's four spare bits can number.
pub const MAX_SCHEMES: usize = 15;
/// A scheme's rows in the table: a head, then its zones.
pub const ROWS: usize = 1 + MAX_ZONES;
/// A model's rows in the table: every number has a place, a missing one plain.
pub const TABLE: usize = MAX_SCHEMES * ROWS;
/// Half the body's length and its height, m: every zone lies in it, and one that reaches
/// the end goes on past it.
const HALF_LENGTH_M: f32 = 6.3;
const HEIGHT_M: f32 = 3.4;
/// Bits of a packed colour that carry the scheme's number: red's and green's lowest, blue's two.
const BITS: u32 = 0x0003_0101;
/// Where the body that carries the zones lies (`--sf-city-bus`).
pub const BODY_URL: &str = "/assets/vehicles/city-bus/";
/// The workshop car that carries them (`--vehicle-workshop`), by its receipt's id.
pub const WORKSHOP_ID: &str = "city-bus";

/// A box on the body that takes one of the scheme's colours. Bus metres: `y` along it with
/// the nose at -y, `z` up; the along limits move by `slant` a metre up, the height limits by
/// `shear` a metre along and by `bow` times the square of the distance from the middle.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Zone {
    #[serde(rename = "color")]
    key: Key,
    pub y: [f32; 2],
    pub z: [f32; 2],
    #[serde(default)]
    pub slant: f32,
    #[serde(default)]
    pub shear: f32,
    #[serde(default)]
    pub bow: f32,
}

/// A zone's limit; one at the body's end lies far past it, so a slant does not cut the end's corner off.
fn past(limit: f32, end: f32) -> f32 {
    if limit.abs() >= end { limit * 100.0 } else { limit }
}

impl Zone {
    /// Its colour's place in `KEYS`.
    pub fn color(&self) -> usize {
        self.key as usize
    }

    /// Whether the point (`x` across, `y` along, `z` up) lies in it.
    pub fn holds(&self, [x, y, z]: [f32; 3]) -> bool {
        let along = y - (z - self.z[0]) * self.slant;
        let up = z - (y * self.shear + x * x * self.bow);
        along > past(self.y[0], HALF_LENGTH_M) && along < past(self.y[1], HALF_LENGTH_M) && up > self.z[0] && up < past(self.z[1], HEIGHT_M)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
enum Key {
    Base,
    A,
    B,
    C,
    D,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Frames {
    Aluminium,
    #[serde(untagged)]
    Painted(Key),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scheme {
    pub id: String,
    /// The look and its years.
    pub title: String,
    /// Its share of a mixed fleet; 0: only by name.
    pub weight: f64,
    colors: BTreeMap<Key, String>,
    metallic: Vec<Key>,
    frames: Frames,
    pub zones: Vec<Zone>,
}

impl Scheme {
    /// The colour of `KEYS[key]`, `#rrggbb`.
    pub fn color(&self, key: usize) -> Option<&str> {
        self.colors.iter().find(|(k, _)| **k as usize == key).map(|(_, hex)| hex.as_str())
    }

    pub fn metallic(&self, key: usize) -> bool {
        self.metallic.iter().any(|k| *k as usize == key)
    }

    /// The colour the window frames are painted in; None: bare aluminium.
    pub fn frames(&self) -> Option<usize> {
        match self.frames {
            Frames::Aluminium => None,
            Frames::Painted(k) => Some(k as usize),
        }
    }

    /// The colour (its place in `KEYS`) at a point of the body, bus metres: the last zone that holds it.
    pub fn at(&self, p: [f32; 3]) -> usize {
        self.zones.iter().rev().find(|z| z.holds(p)).map_or(0, Zone::color)
    }

    pub fn base(&self) -> u32 {
        hex_packed(self.color(0).unwrap_or_default()) & 0x00ff_ffff
    }

    fn check(&self) -> Result<()> {
        ensure!(!self.id.is_empty() && self.id != MIXED && self.id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'), "an id is lower-case words with dashes");
        ensure!(self.weight.is_finite() && self.weight >= 0.0, "weight {}", self.weight);
        ensure!(self.colors.contains_key(&Key::Base), "no base colour");
        for (k, hex) in &self.colors {
            ensure!(hex.len() == 7 && hex.starts_with('#') && hex[1..].bytes().all(|b| b.is_ascii_hexdigit()), "{k:?} is {hex:?}, not #rrggbb");
        }
        let painted = match self.frames {
            Frames::Painted(k) => Some(k),
            Frames::Aluminium => None,
        };
        for k in self.metallic.iter().copied().chain(painted).chain(self.zones.iter().map(|z| z.key)) {
            ensure!(self.colors.contains_key(&k), "uses the colour {k:?} and does not give it");
        }
        ensure!(self.zones.len() <= MAX_ZONES, "{} zones, at most {MAX_ZONES}", self.zones.len());
        for (i, z) in self.zones.iter().enumerate() {
            ensure!(z.y[0] < z.y[1] && z.y[0] >= -HALF_LENGTH_M && z.y[1] <= HALF_LENGTH_M, "zone {i}: y {:?} not within the bus", z.y);
            ensure!(z.z[0] < z.z[1] && z.z[0] >= 0.0 && z.z[1] <= HEIGHT_M, "zone {i}: z {:?} not within the bus", z.z);
            ensure!([z.slant, z.shear, z.bow].iter().all(|v| v.abs() <= 4.0), "zone {i}: too steep");
        }
        Ok(())
    }

    /// Its rows, in the body frame of the game (+z the nose, +y up); `edited` replaces the
    /// colours a to d (packed sRGB).
    fn rows(&self, edited: &[Option<u32>; 4]) -> [AgentMaterial; ROWS] {
        let mut out = [AgentMaterial::default(); ROWS];
        let color = |key: usize| -> [f32; 3] {
            match key.checked_sub(1).and_then(|k| edited[k]) {
                Some(rgb) => hex_linear(&hex(rgb)),
                None => hex_linear(self.color(key).unwrap_or_default()),
            }
        };
        let flake = |key: usize| if self.metallic(key) { 1.0 } else { 0.0 };
        // base: the frames' colour, and 0 bare aluminium, 1 that colour, 2 the bus's own paint
        if let Some(key) = self.frames() {
            let [r, g, b] = color(key);
            out[0].base = [r, g, b, if key == 0 { 2.0 } else { 1.0 }];
        }
        out[0].params[0] = flake(0);
        for (row, z) in out[1..].iter_mut().zip(&self.zones) {
            // base: from and to along the body, from and to in height
            row.base = [-past(z.y[1], HALF_LENGTH_M), -past(z.y[0], HALF_LENGTH_M), z.z[0], past(z.z[1], HEIGHT_M)];
            // params: the limits' tilts, and 1 for the bus's own paint; emissive: the colour and its flake
            row.params = [-z.shear, -z.slant, z.bow, if z.color() == 0 { 1.0 } else { 0.0 }];
            let [r, g, b] = color(z.color());
            row.emissive = [r, g, b, flake(z.color())];
        }
        out
    }
}

/// `#rrggbb` of a packed colour.
pub fn hex(rgb: u32) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb & 255, (rgb >> 8) & 255, (rgb >> 16) & 255)
}

#[derive(Deserialize)]
struct File {
    schema: u32,
    default: String,
    schemes: Vec<Scheme>,
}

struct Set {
    schemes: Vec<Scheme>,
    default: u8,
}

fn parse(text: &str) -> Result<Set> {
    let f: File = serde_json::from_str(text)?;
    ensure!(f.schema == 1, "schema {}", f.schema);
    ensure!((1..=MAX_SCHEMES).contains(&f.schemes.len()), "{} schemes, at most {MAX_SCHEMES}", f.schemes.len());
    for (i, s) in f.schemes.iter().enumerate() {
        s.check().with_context(|| format!("scheme {:?}", s.id))?;
        ensure!(!f.schemes[..i].iter().any(|o| o.id == s.id), "scheme {:?} twice", s.id);
    }
    ensure!(f.schemes.iter().map(|s| s.weight).sum::<f64>() > 0.0, "no scheme has a weight");
    let default = f.schemes.iter().position(|s| s.id == f.default).with_context(|| format!("default {:?} is no scheme", f.default))?;
    Ok(Set { default: default as u8 + 1, schemes: f.schemes })
}

fn set() -> &'static Set {
    static SET: OnceLock<Set> = OnceLock::new();
    SET.get_or_init(|| parse(include_str!("../data/bus-liveries.json")).unwrap_or_else(|e| panic!("eo-agents/data/bus-liveries.json: {e:#}")))
}

/// The schemes in the file's order; a scheme's number is its place, from 1.
pub fn schemes() -> &'static [Scheme] {
    &set().schemes
}

/// The number of the scheme `id`.
pub fn number(id: &str) -> Option<u8> {
    schemes().iter().position(|s| s.id == id).map(|i| i as u8 + 1)
}

/// The scheme of a number (none: 0, or past the file's).
pub fn scheme(number: u8) -> Option<&'static Scheme> {
    schemes().get(usize::from(number).checked_sub(1)?)
}

/// `color` (packed sRGB, its high byte kept) with the scheme's number in its lowest bits: at
/// most 1/255 off in red and green, 3/255 in blue.
pub fn encode(color: u32, number: u8) -> u32 {
    let n = u32::from(number);
    (color & !BITS) | (n & 1) | ((n & 2) << 7) | ((n & 12) << 14)
}

/// The scheme's number in a packed colour.
pub fn decode(color: u32) -> u8 {
    ((color & 1) | ((color >> 7) & 2) | ((color >> 14) & 12)) as u8
}

/// The scheme whose own bus is painted `color`, to the bit.
fn own(color: u32) -> Option<u8> {
    let n = decode(color);
    scheme(n).filter(|s| encode(s.base(), n) == color & 0x00ff_ffff).map(|_| n)
}

/// `--bus-livery mixed`, and the setting `car/bus.livery`.
pub const MIXED: &str = "mixed";

/// The scheme the buses wear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// Each bus its own, by the schemes' weights.
    Mixed,
    /// This number on every bus.
    One(u8),
}

impl Choice {
    pub fn named(name: &str) -> Result<Self> {
        if name == MIXED {
            return Ok(Self::Mixed);
        }
        let known = || schemes().iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ");
        number(name).map(Self::One).with_context(|| format!("{name:?} is no bus livery: {MIXED}, {}", known()))
    }
}

static CHOSEN: AtomicU8 = AtomicU8::new(0);
const CHOSEN_MIXED: u8 = 255;

/// (`--bus-livery NAME|mixed`; None, `--no-bus-livery`, the start) The buses' schemes.
pub fn set_chosen(choice: Option<Choice>) {
    let v = match choice {
        None => 0,
        Some(Choice::Mixed) => CHOSEN_MIXED,
        Some(Choice::One(n)) => n,
    };
    CHOSEN.store(v, Ordering::Relaxed);
}

pub fn chosen() -> Option<Choice> {
    match CHOSEN.load(Ordering::Relaxed) {
        0 => None,
        CHOSEN_MIXED => Some(Choice::Mixed),
        n => Some(Choice::One(n)),
    }
}

/// The scheme of the bus `entity` in a mixed fleet: a keyed draw on the entity, as its paint
/// was (`catalog::AgentsJs::pick_paint`), so a bus keeps it.
pub fn drawn(seed_int: u32, entity: u32) -> u8 {
    let draw = eo_sim::rng::keyed_random(&format!("{seed_int}:{entity}"), "bus-livery");
    let total: f64 = schemes().iter().map(|s| s.weight).sum();
    let mut t = draw.clamp(0.0, 0.999999) * total;
    for (i, s) in schemes().iter().enumerate().filter(|(_, s)| s.weight > 0.0) {
        t -= s.weight;
        if t <= 0.0 {
            return i as u8 + 1;
        }
    }
    set().default
}

/// The bus `entity`'s paint in a mixed fleet, as `GpuAgent::color`.
pub fn drawn_color(seed_int: u32, entity: u32) -> u32 {
    let n = drawn(seed_int, entity);
    0xff00_0000 | encode(scheme(n).expect("a drawn scheme").base(), n)
}

/// The default scheme's own paint, for a bus as built.
pub fn default_color() -> u32 {
    let n = set().default;
    0xff00_0000 | encode(scheme(n).expect("the default scheme").base(), n)
}

/// `color` in the scheme `choice` says, its base `base` if given. A bus that wears a scheme's
/// own paint (`drawn_color`) keeps that scheme in a mixed fleet. One in any other paint keeps
/// its colour as the base and takes the default scheme's zones, but for the fleet's unpainted
/// near-whites, which take the scheme's base too. One the player `painted` keeps its colour,
/// and its scheme if it has a number.
pub fn dressed(color: u32, painted: bool, choice: Choice, base: Option<u32>) -> u32 {
    if painted && decode(color) != 0 {
        return color;
    }
    let own = own(color);
    let n = match choice {
        Choice::One(n) => n,
        Choice::Mixed => own.unwrap_or(set().default),
    };
    let unpainted = !painted && [color, color >> 8, color >> 16].iter().all(|c| c & 255 >= 0xe6);
    let base = base.filter(|_| !painted);
    let scheme_base = scheme(n).filter(|_| own.is_some() || unpainted).map(Scheme::base);
    (color & 0xff00_0000) | (encode(base.or(scheme_base).unwrap_or(color), n) & 0x00ff_ffff)
}

/// Whether a body's files are the one the zones were measured on.
pub fn fits(lods: &[Lod]) -> bool {
    lods.first().is_some_and(|l| l.url.starts_with(BODY_URL))
}

/// Every scheme's rows, the colours a to d as `edited`: `TABLE` of them.
pub fn table(edited: &[Option<u32>; 4]) -> Vec<AgentMaterial> {
    let mut out: Vec<_> = schemes().iter().flat_map(|s| s.rows(edited)).collect();
    out.resize(TABLE, AgentMaterial::default());
    out
}

/// Give the models that carry schemes their table, after the library is loaded (it is in no
/// cache). How many there are.
pub fn install(lib: &mut Library) -> usize {
    let bus = lib.meta.vehicle_lods.get("cityBus").is_some_and(|l| fits(l)).then(|| lib.model("cityBus")).flatten();
    let own = (lib.meta.workshop_id.as_deref() == Some(WORKSHOP_ID)).then(|| lib.model("localCoupe")).flatten();
    let models: Vec<u32> = bus.into_iter().chain(own).collect();
    for &model in &models {
        let first = lib.materials.len() as u32;
        lib.materials.extend(table(&[None; 4]));
        lib.models[model as usize].joints = first + 1;
    }
    models.len()
}

/// The first row of the model's table in the library's materials, if it carries schemes.
pub fn first_row(m: &GpuModel) -> Option<u32> {
    if m.class == CLASS_VEHICLE { m.joints.checked_sub(1) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_livery_numbers_survive_any_colour() {
        for n in 0..=MAX_SCHEMES as u8 {
            for c in (0..0x0100_0000u32).step_by(997).chain([0, 0x00ff_ffff]) {
                let e = encode(c | 0x7f00_0000, n);
                assert_eq!((decode(e), e >> 24), (n, 0x7f));
                let off = |s: u32, most: u32| ((e >> s) & 255).abs_diff((c >> s) & 255) <= most;
                assert!(off(0, 1) && off(8, 1) && off(16, 3), "{c:06x} {e:08x}");
            }
        }
        for (i, s) in schemes().iter().enumerate() {
            let n = i as u8 + 1;
            assert_eq!((number(&s.id), own(encode(s.base(), n))), (Some(n), Some(n)));
        }
    }

    /// Colours read off the source by hand: band edges, the slanted ends, the nose's bow.
    #[test]
    fn bus_livery_zones_hold_what_the_schemes_say() {
        let (base, a, b, c, d) = (0, 1, 2, 3, 4);
        let side = 1.27;
        let rows: &[(&str, [f32; 3], usize)] = &[
            ("silver-red", [side, 0.0, 0.75], a),
            ("silver-red", [side, 0.0, 0.754], base),
            ("silver-red", [side, 5.48, 2.5], a),
            ("silver-red", [side, 5.50, 2.5], base),
            ("silver-red", [0.0, -6.2, 0.5], base),
            ("silver-red-nose", [0.0, -6.2, 0.5], a),
            ("silver-red-nose", [side, -5.5, 3.0], a),
            ("silver-red-nose", [side, -5.4, 3.0], base),
            // the roof band's front end leans back 1.05 m a metre: -1.75 at 2.42, -1.33 at 2.82
            ("red-white-2026", [side, -1.73, 2.43], c),
            ("red-white-2026", [side, -1.75, 2.43], base),
            ("red-white-2026", [side, -1.40, 2.82], base),
            ("red-white-2026", [side, -1.30, 2.82], c),
            ("red-white-2026", [side, 0.10, 2.43], d),
            ("red-white-2026", [side, 0.30, 2.82], c),
            ("red-white-2026", [side, 0.45, 2.82], d),
            ("red-white-2026", [side, 0.0, 1.8], b),
            ("red-white-2026", [side, 0.0, 1.2], a),
            // the nose's red rises 0.18 x²: 0.95 in the middle, 1.13 a metre out
            ("red-white-2026", [0.0, -6.2, 0.94], a),
            ("red-white-2026", [0.0, -6.2, 0.96], base),
            ("red-white-2026", [1.0, -6.2, 1.12], a),
            ("red-white-2026", [1.0, -6.2, 1.14], base),
            // the tail's grey leans forward 0.25 m a metre: from 5.2 at the ground, 4.75 at 1.8
            ("red-white-2026", [side, 4.80, 1.8], d),
            ("red-white-2026", [side, 4.70, 1.8], b),
            ("sunset", [side, 2.0, 1.0], b),
            ("sunset", [side, 2.0, 0.7], a),
            ("sunset", [side, 2.0, 0.88], base),
            ("maroon-gold", [side, 2.0, 1.5], a),
            ("maroon-gold", [side, 2.0, 3.0], c),
            ("maroon-gold", [side, 2.0, 0.6], b),
            ("maroon-gold", [side, 2.0, 0.9], base),
            ("wings", [side, 3.0, 2.5], a),
            ("wings", [side, 3.0, 2.0], base),
            // a wing tip: -1.9 at 0.92, 1.2 m further forward a metre up
            ("wings", [side, -1.92, 0.93], a),
            ("wings", [side, -1.92, 1.00], base),
            ("wings", [side, -2.02, 1.00], a),
            ("blue-gold", [side, 0.0, 1.3], a),
            ("blue-gold", [side, 0.0, 2.81], b),
            ("blue-gold", [side, 0.0, 0.72], c),
            ("blue-gold", [side, 0.0, 1.0], base),
            ("grey-red", [side, 0.0, 3.0], a),
            ("grey-red", [side, 0.0, 1.17], b),
            ("grey-red", [side, 0.0, 2.0], base),
        ];
        for s in schemes() {
            assert!(rows.iter().any(|r| r.0 == s.id), "{} has no points here", s.id);
        }
        for &(id, p, want) in rows {
            let s = scheme(number(id).unwrap()).unwrap();
            assert_eq!(KEYS[s.at(p)], KEYS[want], "{id} at {p:?}");
        }
    }

    #[test]
    fn bus_livery_mixes_by_weight_and_a_bus_keeps_its_scheme() {
        let n = 20_000u32;
        let mut count = vec![0u32; schemes().len() + 1];
        for id in 0..n {
            count[usize::from(drawn(7, id))] += 1;
            assert_eq!(drawn(7, id), drawn(7, id));
        }
        let total: f64 = schemes().iter().map(|s| s.weight).sum();
        for (s, got) in schemes().iter().zip(&count[1..]) {
            let (want, got) = (s.weight / total, f64::from(*got) / f64::from(n));
            assert!((got - want).abs() < 0.01 && (s.weight > 0.0 || got == 0.0), "{}: {got:.3} of {want:.3}", s.id);
        }
        assert!((0..64).any(|id| drawn(7, id) != drawn(8, id)), "another seed, another mix");
    }

    #[test]
    fn bus_livery_dresses_a_bus() {
        let nose = number("silver-red-nose").unwrap();
        let wings = number("wings").unwrap();
        let mixed = 0xff00_0000 | encode(scheme(nose).unwrap().base(), nose);
        assert_eq!(dressed(mixed, false, Choice::Mixed, None), mixed, "a bus of the mix keeps its scheme");
        let one = dressed(mixed, false, Choice::One(wings), None);
        assert_eq!(one, encode(hex_packed("#40573a"), wings));
        assert_eq!(dressed(mixed, false, Choice::Mixed, Some(0x0012_3456)), 0xff00_0000 | encode(0x0012_3456, nose), "an edited base");
        for white in ["#ffffff", "#f4f4f2", "#e8e9e6"] {
            assert_eq!(dressed(hex_packed(white), false, Choice::Mixed, None), 0xff00_0000 | encode(scheme(1).unwrap().base(), 1), "the older bus's whites");
        }
        let green = hex_packed("#3a7d44");
        assert_eq!(dressed(green, false, Choice::One(wings), None), encode(green, wings), "a bus of another colour keeps it");
        let white = encode(hex_packed("#ffffff"), 0);
        assert_eq!(dressed(white, true, Choice::One(wings), Some(0)), encode(white, wings), "and one the player painted white");
        assert_eq!(dressed(encode(green, nose), true, Choice::One(wings), Some(0)), encode(green, nose), "or gave a scheme");
    }

    #[test]
    fn bus_livery_data_is_checked() {
        let text = include_str!("../data/bus-liveries.json");
        assert!(parse(text).is_ok());
        for (from, to, why) in [
            ("\"id\": \"wings\"", "\"id\": \"sunset\"", "twice"),
            ("#d9602a", "d9602a", "not #rrggbb"),
            ("\"y\": [-5.7, 5.49]", "\"y\": [-7.0, 5.49]", "within the bus"),
            ("\"z\": [2.79, 2.835]", "\"z\": [2.79, 3.5]", "within the bus"),
            ("\"frames\": \"b\"", "\"frames\": \"e\"", ""),
            ("\"color\": \"b\", \"y\": [-6.3, -5.62]", "\"color\": \"d\", \"y\": [-6.3, -5.62]", "does not give it"),
            ("\"default\": \"silver-red\"", "\"default\": \"mixed\"", "is no scheme"),
        ] {
            assert!(text.contains(from), "{from}");
            let e = parse(&text.replacen(from, to, 1)).err().map(|e| format!("{e:#}"));
            assert!(e.as_ref().is_some_and(|e| e.contains(why)), "{to}: {e:?}");
        }
        // no name, logo or number: a title says the look and its years
        for s in schemes() {
            for word in s.title.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| w.bytes().any(|b| b.is_ascii_digit())) {
                assert!(matches!(word.parse(), Ok(1900..=2099)), "{}: {word}", s.id);
            }
        }
    }

    /// The table's rows say what the schemes do, in the game's body frame (+z the nose).
    #[test]
    fn bus_livery_rows_hold_the_edited_colours() {
        assert_eq!(table(&[None; 4]).len(), TABLE);
        let n = usize::from(number("red-white-2026").unwrap());
        let at = |t: &[AgentMaterial], zone: usize| t[(n - 1) * ROWS + zone];
        let plain = table(&[None; 4]);
        let edited = table(&[Some(hex_packed("#205087")), None, None, None]);
        let red = at(&plain, 6);
        assert_eq!(red.base, [-5.2, 5.83, 0.0, 1.24]);
        assert_eq!(red.emissive[..3], hex_linear("#b3141f"));
        assert_eq!(at(&edited, 6).emissive[..3], hex_linear("#205087"));
        assert_eq!(at(&edited, 5), at(&plain, 5), "the other colours stay");
        assert_eq!(at(&plain, 0).base, { let [r, g, b] = hex_linear("#17181a"); [r, g, b, 1.0] }, "black frames");
        assert_eq!(at(&plain, 7).params[2], 0.18);
        assert_eq!(at(&plain, 1).params[1], -1.05);
        assert_eq!(plain[0].params[0], 1.0, "silver has flake");
        assert!(plain[schemes().len() * ROWS..].iter().all(|r| *r == AgentMaterial::default()));
    }
}
