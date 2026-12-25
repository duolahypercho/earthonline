//! (CM6 of Docs/CAR-MATERIALS-PLAN.md) The cars' lamps as records:
//! `eo-agents/data/car-lamps.json`, in the material library's shape (eo-assets
//! `material_record`, contract 6).
//!
//! - `car/lamp/<kind>`: what FMVSS 108 (49 CFR 571.108) asks of each lamp kind the fleet
//!   carries: its test points (degrees left or right, up or down, with the minimum and
//!   maximum candela and the group), group minimums, the colour Table I-a names, a cited
//!   chromaticity, and a design intensity inside the table.
//! - `car/j578/<colour>`: the SAE J578 boxes as S14.4.1.4.2 writes them, as half-planes.
//! - `car/lamp-cover/headlamp-age`: how a polycarbonate headlamp cover yellows and hazes.
//!
//! Plus the colour arithmetic the plan's section 6.2 rests on: which J578 boxes an output
//! gamut can show, and where a hue-line gamut map puts a lamp's colour.
//!
//! Read at run time through `eo_data::tables` (inside the build's folder the checkout's
//! file, else the binary's copy in eo-builtin): [`text`], [`current`]. The `wgsl`-named
//! values set agents_draw.wgsl's `AG_CAR_*` lamp constants (eo-render `car_records`, this
//! set listed in `automotive::records::SHADER_SETS`); the constants are declared only in
//! `--car-lamp-master`'s blocks, so without it the shader is as before.

use crate::{M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_REVERSE, M_TAIL};
use anyhow::{Context, Result, bail, ensure};
use eo_assets::material_record::{Record, RecordSet};
use std::sync::OnceLock;

/// The table, under `native/`.
pub const PATH: &str = "eo-agents/data/car-lamps.json";

/// The table's text as this run reads it (`eo_data::tables`; the binary's copy outside
/// the build's folder). A missing table stops the program, naming it.
pub fn text() -> &'static str {
    eo_data::tables::text("eo-agents/data/car-lamps.json").unwrap_or_else(|e| panic!("car lamps: {e:#}"))
}

/// The checked table this run reads, loaded once. A table that fails its checks stops
/// the program, naming the fault (the binary's own copy always passes: tests check it).
pub fn current() -> &'static Lamps {
    static LAMPS: OnceLock<Lamps> = OnceLock::new();
    LAMPS.get_or_init(|| load(text()).unwrap_or_else(|e| panic!("car lamps ({PATH}): {e:#}")))
}

/// The lamp kinds the fleet carries (or should: see each record's note).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Tail,
    Stop,
    HighMountedStop,
    TurnFront,
    TurnRear,
    SideMarkerFront,
    SideMarkerRear,
    Reverse,
    Plate,
    Parking,
    Drl,
    LowBeam,
    HighBeam,
    /// An emergency vehicle's roof warning lamp (California's Class C, red).
    Warning,
}

impl Kind {
    pub const ALL: [Kind; 14] = [
        Kind::Tail,
        Kind::Stop,
        Kind::HighMountedStop,
        Kind::TurnFront,
        Kind::TurnRear,
        Kind::SideMarkerFront,
        Kind::SideMarkerRear,
        Kind::Reverse,
        Kind::Plate,
        Kind::Parking,
        Kind::Drl,
        Kind::LowBeam,
        Kind::HighBeam,
        Kind::Warning,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Kind::Tail => "car/lamp/tail",
            Kind::Stop => "car/lamp/stop",
            Kind::HighMountedStop => "car/lamp/high-mounted-stop",
            Kind::TurnFront => "car/lamp/turn-front",
            Kind::TurnRear => "car/lamp/turn-rear",
            Kind::SideMarkerFront => "car/lamp/side-marker-front",
            Kind::SideMarkerRear => "car/lamp/side-marker-rear",
            Kind::Reverse => "car/lamp/reverse",
            Kind::Plate => "car/lamp/plate",
            Kind::Parking => "car/lamp/parking",
            Kind::Drl => "car/lamp/drl",
            Kind::LowBeam => "car/lamp/low-beam",
            Kind::HighBeam => "car/lamp/high-beam",
            Kind::Warning => "car/lamp/warning",
        }
    }

    /// The material flag (`M_*`) that lights this kind today, if the fleet has one.
    pub fn channel(self) -> Option<u32> {
        match self {
            Kind::Tail => Some(M_TAIL),
            Kind::Stop => Some(M_BRAKE),
            Kind::TurnFront | Kind::TurnRear => Some(M_INDICATOR),
            Kind::Reverse => Some(M_REVERSE),
            Kind::Drl => Some(M_DRL),
            Kind::LowBeam => Some(M_HEAD),
            _ => None,
        }
    }
}

/// A J578 colour (Table I-a names one per lamp).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colour {
    Red,
    Amber,
    White,
}

impl Colour {
    pub fn id(self) -> &'static str {
        match self {
            Colour::Red => "car/j578/red",
            Colour::Amber => "car/j578/amber",
            Colour::White => "car/j578/white",
        }
    }
    fn from_code(code: f64) -> Result<Self> {
        Ok(match code {
            c if c == 1.0 => Colour::Red,
            c if c == 2.0 => Colour::Amber,
            c if c == 3.0 => Colour::White,
            c => bail!("colour_box {c}: 1 red, 2 amber, 3 white"),
        })
    }
}

/// One photometric test point: degrees right of V (left negative), up from H (down
/// negative), and what the table asks there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TestPoint {
    pub h_deg: f64,
    pub v_deg: f64,
    pub min_cd: Option<f64>,
    pub max_cd: Option<f64>,
    pub group: Option<u32>,
}

/// A lamp kind's record, read.
#[derive(Clone, Debug)]
pub struct Lamp {
    pub kind: Kind,
    pub colour: Colour,
    pub xy: [f64; 2],
    pub points: Vec<TestPoint>,
    pub groups_min_cd: Vec<f64>,
    /// The table's overall maximum, where it states one apart from the points.
    pub max_cd: Option<f64>,
    /// The intensity the game draws on the lamp's axis.
    pub design_cd: Option<f64>,
}

impl Lamp {
    /// The point at (h, v), the first if a range names it twice.
    pub fn at(&self, h_deg: f64, v_deg: f64) -> Option<&TestPoint> {
        self.points.iter().find(|p| p.h_deg == h_deg && p.v_deg == v_deg)
    }

    /// (`--car-lamp-master`, plan 7.1 item 3) The lamp's colour in the scene's working
    /// space, linear Rec. 709, from its `chromaticity_xy`, negative parts kept (a lawful
    /// red or amber lies outside Rec. 709), scaled so its largest component is 1.
    pub fn rec709(&self) -> [f64; 3] {
        let c = REC709.rgb(self.xy, 1.0);
        let most = c.iter().copied().fold(f64::MIN, f64::max);
        c.map(|v| v / most)
    }

    /// The same colour at unit luminance (Y = 1), as the frame's light list carries colour.
    pub fn rec709_unit(&self) -> [f64; 3] {
        REC709.rgb(self.xy, 1.0)
    }

    /// (`--car-lamp-master`) The colour the renderer draws: `rec709_unit` brought into
    /// Rec. 709 once, here (`into_rec709`: onto the gamut's edge at its own Oklab lightness
    /// and hue), at unit luminance again. Every lamp colour entering the shaders is in the
    /// working gamut, so no light sum turns a pixel negative; the record keeps both
    /// (`chromaticity_xy` measured, `chromaticity_xy_rec709` drawn). White is as it is.
    pub fn rec709_drawn(&self) -> [f64; 3] {
        let c = into_rec709(self.rec709_unit());
        let row = REC709.to_xyz()[1];
        let y = row[0] * c[0] + row[1] * c[1] + row[2] * c[2];
        c.map(|v| v / y)
    }
}

/// Linear Rec. 709 to Oklab (Ottosson 2020, his matrices).
pub fn oklab(c: [f64; 3]) -> [f64; 3] {
    let lms = [
        0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2],
        0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2],
        0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2],
    ];
    let [l, m, s] = lms.map(f64::cbrt);
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// Oklab to linear Rec. 709.
pub fn oklab_inv(lab: [f64; 3]) -> [f64; 3] {
    let [ll, a, b] = lab;
    let l = (ll + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let m = (ll - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let s = (ll - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// Oklab hue (degrees) and chroma.
pub fn oklab_hue(c: [f64; 3]) -> (f64, f64) {
    let [_, a, b] = oklab(c);
    (b.atan2(a).to_degrees(), a.hypot(b))
}

/// A linear Rec. 709 colour brought onto the gamut's edge at its own Oklab lightness and
/// hue, the chroma cut to the most the edge holds (a colour inside comes back as it is).
/// Clamping each channel at 0 instead lifts J578 red's luminance 14% and turns J578
/// amber's hue 7 degrees to orange; a straight line to the white point turns the red pink.
pub fn into_rec709(c: [f64; 3]) -> [f64; 3] {
    if c.iter().all(|&v| v >= 0.0) {
        return c;
    }
    let lab = oklab(c);
    if lab[0] <= 0.0 {
        return [0.0; 3];
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let s = 0.5 * (lo + hi);
        if oklab_inv([lab[0], lab[1] * s, lab[2] * s]).iter().all(|&v| v >= 0.0) {
            lo = s;
        } else {
            hi = s;
        }
    }
    oklab_inv([lab[0], lab[1] * lo, lab[2] * lo]).map(|v| v.max(0.0))
}

/// The checked table.
#[derive(Debug)]
pub struct Lamps {
    pub set: RecordSet,
    pub lamps: Vec<Lamp>,
}

impl Lamps {
    pub fn get(&self, kind: Kind) -> &Lamp {
        self.lamps.iter().find(|l| l.kind == kind).expect("load reads every kind")
    }
    /// A number of `kind`'s record (`params`), e.g. `design_cd`, `lens_area_m2`, `design_lx`.
    pub fn number(&self, kind: Kind, name: &str) -> f64 {
        self.set
            .get(kind.id())
            .and_then(|r| r.param(name).ok())
            .and_then(|p| p.number().ok())
            .unwrap_or_else(|| panic!("car lamps: {}.{name} is not a number", kind.id()))
    }
    /// Whether `xy` lies inside the J578 box of `colour`.
    pub fn inside(&self, colour: Colour, xy: [f64; 2]) -> bool {
        J578::read(&self.set, colour).map(|b| b.contains(xy)).unwrap_or(false)
    }
}

fn numbers(r: &Record, name: &str) -> Result<Vec<f64>> {
    r.param(name)?.value.components()
}

fn number(r: &Record, name: &str) -> Result<Option<f64>> {
    r.params.get(name).map(|p| p.number()).transpose().with_context(|| format!("{}.{name}", r.id))
}

/// Parse and check `text`: the record shape's rules, then every lamp kind present with
/// its colour inside its own J578 box and its test points whole.
pub fn load(text: &str) -> Result<Lamps> {
    let set = RecordSet::parse(text)?;
    let mut lamps = vec![];
    for kind in Kind::ALL {
        let r = set.get(kind.id()).with_context(|| format!("{PATH}: no record {}", kind.id()))?;
        let colour = Colour::from_code(r.param("colour_box")?.number()?).with_context(|| r.id.clone())?;
        let xy = numbers(r, "chromaticity_xy")?;
        ensure!(xy.len() == 2, "{}: chromaticity_xy is (x, y)", r.id);
        let mut points = vec![];
        if r.params.contains_key("test_points") {
            let raw = numbers(r, "test_points")?;
            ensure!(!raw.is_empty() && raw.len() % 5 == 0, "{}: test_points come in fives (h, v, min, max, group)", r.id);
            for c in raw.chunks(5) {
                let some = |v: f64| (v != 0.0).then_some(v);
                ensure!(c[2] >= 0.0 && c[3] >= 0.0, "{}: a negative intensity", r.id);
                ensure!(c[3] == 0.0 || c[2] <= c[3], "{}: at ({}, {}) the minimum passes the maximum", r.id, c[0], c[1]);
                points.push(TestPoint { h_deg: c[0], v_deg: c[1], min_cd: some(c[2]), max_cd: some(c[3]), group: some(c[4]).map(|g| g as u32) });
            }
        }
        let groups_min_cd = if r.params.contains_key("groups_min_cd") { numbers(r, "groups_min_cd")? } else { vec![] };
        for p in &points {
            if let Some(g) = p.group {
                ensure!(g >= 1 && (g as usize) <= groups_min_cd.len(), "{}: group {g} has no minimum", r.id);
            }
        }
        let lamp = Lamp { kind, colour, xy: [xy[0], xy[1]], points, groups_min_cd, max_cd: number(r, "max_cd")?, design_cd: number(r, "design_cd")? };
        lamps.push(lamp);
    }
    let out = Lamps { set, lamps };
    for l in &out.lamps {
        let b = J578::read(&out.set, l.colour)?;
        ensure!(b.contains(l.xy), "{}: chromaticity {:?} outside J578 {:?}", l.kind.id(), l.xy, l.colour);
        // the colour drawn: a measured colour outside Rec. 709 carries the drawn one, and it is `rec709_drawn`'s
        let r = out.set.get(l.kind.id()).expect("read above");
        let drawn = REC709.xy(l.rec709_drawn());
        if REC709.contains(l.xy) {
            ensure!(!r.params.contains_key("chromaticity_xy_rec709"), "{}: chromaticity_xy is inside Rec. 709, drawn as it is", r.id);
        } else {
            let rec = numbers(r, "chromaticity_xy_rec709").with_context(|| format!("{}: outside Rec. 709, the record names the colour drawn", r.id))?;
            ensure!(
                rec.len() == 2 && (rec[0] - drawn[0]).abs() < 5e-4 && (rec[1] - drawn[1]).abs() < 5e-4,
                "{}: chromaticity_xy_rec709 {rec:?}, into_rec709 gives {drawn:?}",
                r.id
            );
        }
    }
    Ok(out)
}

/// A J578 box: every `edge` half-plane holds, and one `either` if it has any
/// (`a x + b y <= c`, the record's `[a, b, c]`).
#[derive(Clone, Debug)]
pub struct J578 {
    pub edges: Vec<[f64; 3]>,
    pub either: Vec<[f64; 3]>,
}

impl J578 {
    pub fn read(set: &RecordSet, colour: Colour) -> Result<Self> {
        let r = set.get(colour.id()).with_context(|| format!("no record {}", colour.id()))?;
        let (mut edges, mut either) = (vec![], vec![]);
        for (name, p) in &r.params {
            let v = p.value.components()?;
            ensure!(v.len() == 3, "{}.{name}: a half-plane is [a, b, c]", r.id);
            let hp = [v[0], v[1], v[2]];
            match name.split('_').next() {
                Some("edge") => edges.push(hp),
                Some("either") => either.push(hp),
                _ => bail!("{}.{name}: neither edge_ nor either_", r.id),
            }
        }
        ensure!(!edges.is_empty(), "{}: no edges", r.id);
        Ok(J578 { edges, either })
    }

    pub fn contains(&self, xy: [f64; 2]) -> bool {
        let holds = |hp: &[f64; 3]| hp[0] * xy[0] + hp[1] * xy[1] <= hp[2] + 1e-12;
        self.edges.iter().all(holds) && (self.either.is_empty() || self.either.iter().any(holds))
    }

    /// The area (in xy) of the box's part a triangle holds: what a display with those
    /// primaries can show of it.
    pub fn area_in(&self, tri: &[[f64; 2]; 3]) -> f64 {
        let base = self.edges.iter().fold(tri.to_vec(), |poly, hp| clip(&poly, hp));
        match self.either.len() {
            0 => area(&base),
            // inclusion-exclusion over the alternatives (the white box has two)
            2 => {
                let a = clip(&base, &self.either[0]);
                let b = clip(&base, &self.either[1]);
                area(&a) + area(&b) - area(&clip(&a, &self.either[1]))
            }
            n => panic!("{n} alternative edges: only none or two are written"),
        }
    }
}

/// A polygon cut by `a x + b y <= c` (Sutherland-Hodgman).
fn clip(poly: &[[f64; 2]], hp: &[f64; 3]) -> Vec<[f64; 2]> {
    let f = |p: [f64; 2]| hp[0] * p[0] + hp[1] * p[1] - hp[2];
    let mut out = vec![];
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let (fp, fq) = (f(p), f(q));
        if fp <= 0.0 {
            out.push(p);
        }
        if (fp < 0.0) != (fq < 0.0) && fp != fq {
            let t = fp / (fp - fq);
            out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
    }
    out
}

fn area(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let n = poly.len();
    (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum::<f64>().abs() / 2.0
}

/// An RGB space by its primaries and white, CIE 1931 (x, y).
#[derive(Clone, Copy, Debug)]
pub struct Gamut {
    pub name: &'static str,
    pub primaries: [[f64; 2]; 3],
    pub white: [f64; 2],
}

const D65: [f64; 2] = [0.3127, 0.3290];

/// ITU-R BT.709 (sRGB's primaries): the scene's working space and today's output.
pub const REC709: Gamut = Gamut { name: "Rec. 709 / sRGB", primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]], white: D65 };
/// Display P3 (SMPTE EG 432-1 primaries, D65): wgpu's `SurfaceColorSpace::DisplayP3` on Metal.
pub const DISPLAY_P3: Gamut = Gamut { name: "Display P3", primaries: [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]], white: D65 };
/// ITU-R BT.2020.
pub const REC2020: Gamut = Gamut { name: "Rec. 2020", primaries: [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]], white: D65 };
/// ACES AP1 (ACEScg, SMPTE ST 2065-1 / S-2014-004), white the ACES white.
pub const ACES_AP1: Gamut = Gamut { name: "ACES AP1", primaries: [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]], white: [0.32168, 0.33767] };

fn xyz(xy: [f64; 2], y_lum: f64) -> [f64; 3] {
    [xy[0] / xy[1] * y_lum, y_lum, (1.0 - xy[0] - xy[1]) / xy[1] * y_lum]
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inverse3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let d = det3(m);
    let c = |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    [
        [c(1, 2, 1, 2) / d, -c(0, 2, 1, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 2, 0, 2) / d, c(0, 2, 0, 2) / d, -c(0, 1, 0, 2) / d],
        [c(1, 2, 0, 1) / d, -c(0, 2, 0, 1) / d, c(0, 1, 0, 1) / d],
    ]
}

fn mul(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

impl Gamut {
    /// Linear RGB to XYZ, white at Y = 1 (the usual derivation from primaries and white).
    pub fn to_xyz(&self) -> [[f64; 3]; 3] {
        let p = self.primaries.map(|c| xyz(c, 1.0));
        let m = [[p[0][0], p[1][0], p[2][0]], [p[0][1], p[1][1], p[2][1]], [p[0][2], p[1][2], p[2][2]]];
        let s = mul(&inverse3(&m), xyz(self.white, 1.0));
        [0, 1, 2].map(|r| [0, 1, 2].map(|c| m[r][c] * s[c]))
    }

    /// The linear RGB of chromaticity `xy` at luminance `y_lum`; a colour outside the
    /// gamut has a negative component.
    pub fn rgb(&self, xy: [f64; 2], y_lum: f64) -> [f64; 3] {
        mul(&inverse3(&self.to_xyz()), xyz(xy, y_lum))
    }

    /// The chromaticity of linear RGB `rgb`.
    pub fn xy(&self, rgb: [f64; 3]) -> [f64; 2] {
        let v = mul(&self.to_xyz(), rgb);
        let s = v[0] + v[1] + v[2];
        [v[0] / s, v[1] / s]
    }

    pub fn contains(&self, xy: [f64; 2]) -> bool {
        let t = self.primaries;
        let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (xy[1] - a[1]) - (b[1] - a[1]) * (xy[0] - a[0]);
        let s = [side(t[0], t[1]), side(t[1], t[2]), side(t[2], t[0])];
        s.iter().all(|&v| v >= -1e-12) || s.iter().all(|&v| v <= 1e-12)
    }

    /// `xy` moved along the line to D65 until the gamut holds it (itself if it does): the
    /// hue-line map plan 6.2 names for lamp colours.
    pub fn toward_d65(&self, xy: [f64; 2]) -> [f64; 2] {
        if self.contains(xy) {
            return xy;
        }
        let at = |t: f64| [D65[0] + t * (xy[0] - D65[0]), D65[1] + t * (xy[1] - D65[1])];
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.contains(at(mid)) { lo = mid } else { hi = mid }
        }
        at(lo)
    }
}

/// ASTM E313's yellowness index of light through a cover whose transmittance in linear
/// Rec. 709 is `t`, lit by D65: `YI = 100 (Cx X - Cz Z) / Y`. Cx Xn and Cz Zn are equal by
/// construction (a neutral reads 0): 1.3013 x 94.811 = 1.1498 x 107.304 = 123.4 for
/// D65 at 10 deg (Frenzel et al. 2025's coefficients), so the index is taken relative to
/// the white.
pub fn yellowness_index(t: [f64; 3]) -> f64 {
    const K: f64 = 1.3013 * 94.811;
    let w = mul(&REC709.to_xyz(), [1.0; 3]);
    let v = mul(&REC709.to_xyz(), t);
    K * (v[0] / w[0] - v[2] / w[2]) / (v[1] / w[1])
}

/// A cover's linear Rec. 709 transmittance with luminous transmittance `transmittance`
/// and yellowness index `yi`, the loss put in blue alone (spectral data for yellowed
/// headlamp covers was not found: an estimate, measured in CM6 against photographs).
pub fn aged_cover_tint(transmittance: f64, yi: f64) -> [f64; 3] {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let b = 0.5 * (lo + hi);
        if yellowness_index([1.0, 1.0, b]) > yi { lo = b } else { hi = b }
    }
    let t = [1.0, 1.0, 0.5 * (lo + hi)];
    let lum = mul(&REC709.to_xyz(), t)[1];
    t.map(|c| c * transmittance / lum)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = include_str!("../data/car-lamps.json");

    fn lamps() -> Lamps {
        load(TEXT).unwrap_or_else(|e| panic!("{PATH}: {e:#}"))
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn car_lamps_parse_in_the_material_record_shape() {
        let set = RecordSet::parse(TEXT).unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(set.set, "car-lamps");
        // every value the shader will read names its constant once, none of CM2's
        let names: Vec<&str> = set.shader_constants().map(|(w, _, _)| w).collect();
        assert!(names.len() >= 12, "{names:?}");
        for w in &names {
            assert!(w.starts_with("AG_CAR_"), "{w}");
            for cm2 in ["AG_CAR_LED_RED", "AG_CAR_LED_AMBER", "AG_CAR_PLATE_LAMP", "AG_CAR_LAMP_WHITE", "AG_CAR_LAMP_CORE_WHITE"] {
                assert_ne!(*w, cm2, "car-finishes.json (CM2) sets {cm2}");
            }
        }
        lamps();
    }

    #[test]
    fn car_lamps_every_fleet_lamp_channel_and_the_plate_have_a_record() {
        let l = lamps();
        for flag in [M_TAIL, M_BRAKE, M_INDICATOR, M_HEAD, M_DRL, M_REVERSE] {
            assert!(Kind::ALL.iter().any(|k| k.channel() == Some(flag) && l.set.get(k.id()).is_some()), "flag {flag:#x} has no lamp record");
        }
        assert_eq!(l.lamps.len(), Kind::ALL.len());
        assert!(l.set.get(Kind::Plate.id()).is_some());
    }

    /// Values read back against the CFR's tables (the print edition's pages are in each
    /// record's source).
    #[test]
    fn car_lamps_spot_values_match_the_cfr_tables() {
        let l = lamps();
        let at = |k: Kind, h: f64, v: f64| *l.get(k).at(h, v).unwrap_or_else(|| panic!("{k:?} has no point ({h}, {v})"));
        // Table IX stop: H-V 80, maximum 300; Table VIII tail: H-V 2.0 to 18
        assert_eq!(at(Kind::Stop, 0.0, 0.0).min_cd, Some(80.0));
        assert_eq!(l.get(Kind::Stop).max_cd, Some(300.0));
        assert_eq!((at(Kind::Tail, 0.0, 0.0).min_cd, at(Kind::Tail, 0.0, 0.0).max_cd), (Some(2.0), Some(18.0)));
        assert_eq!(at(Kind::Tail, 0.0, -5.0).max_cd, None, "footnote 4: the tail maximum holds at H and above");
        // Table XV high-mounted stop: H-V 25, 10L-10U 8, maximum 160
        assert_eq!(at(Kind::HighMountedStop, 0.0, 0.0).min_cd, Some(25.0));
        assert_eq!(at(Kind::HighMountedStop, -10.0, 10.0).min_cd, Some(8.0));
        assert_eq!(l.get(Kind::HighMountedStop).max_cd, Some(160.0));
        // Table VI-a front turn base H-V 200; Table VII amber rear turn H-V 130, max 750
        assert_eq!(at(Kind::TurnFront, 0.0, 0.0).min_cd, Some(200.0));
        assert_eq!(at(Kind::TurnRear, 0.0, 0.0).min_cd, Some(130.0));
        assert_eq!(at(Kind::TurnRear, -5.0, 10.0).min_cd, Some(26.0));
        assert_eq!(l.get(Kind::TurnRear).max_cd, Some(750.0));
        // Table X side markers: amber 0.62, red 0.25 at 45L 10U
        assert_eq!(at(Kind::SideMarkerFront, -45.0, 10.0).min_cd, Some(0.62));
        assert_eq!(at(Kind::SideMarkerRear, 45.0, -10.0).min_cd, Some(0.25));
        // Table XII backup, two-lamp system, each lamp: H-V 80, maximum 300 at H
        assert_eq!((at(Kind::Reverse, 0.0, 0.0).min_cd, at(Kind::Reverse, 0.0, 0.0).max_cd), (Some(80.0), Some(300.0)));
        // Table XIV parking: H-V 4.0, maximum 125 at H, 250 at 5D
        assert_eq!((at(Kind::Parking, 0.0, 0.0).min_cd, at(Kind::Parking, 0.0, 0.0).max_cd), (Some(4.0), Some(125.0)));
        assert_eq!(at(Kind::Parking, 0.0, -5.0).max_cd, Some(250.0));
        // S7.10.13 DRL: 500 at H-V, 3000 anywhere
        assert_eq!((at(Kind::Drl, 0.0, 0.0).min_cd, l.get(Kind::Drl).max_cd), (Some(500.0), Some(3000.0)));
        // Table XIX-a LB2M: 0.5D-1.5R 10,000 to 20,000; 1.5D-2R 15,000; 4D-4R at most 12,500
        assert_eq!((at(Kind::LowBeam, 1.5, -0.5).min_cd, at(Kind::LowBeam, 1.5, -0.5).max_cd), (Some(10000.0), Some(20000.0)));
        assert_eq!(at(Kind::LowBeam, 2.0, -1.5).min_cd, Some(15000.0));
        assert_eq!(at(Kind::LowBeam, 4.0, -4.0).max_cd, Some(12500.0));
        // Table XVIII UB2: H-V 40,000 to 75,000; 4D-V at most 12,000
        assert_eq!((at(Kind::HighBeam, 0.0, 0.0).min_cd, at(Kind::HighBeam, 0.0, 0.0).max_cd), (Some(40000.0), Some(75000.0)));
        assert_eq!(at(Kind::HighBeam, 0.0, -4.0).max_cd, Some(12000.0));
        // 13 CCR 817(a) Table I, Class C red: H-V 600, 5D-V 450, 30 to the side 30; yellow
        // 1500 and blue 300 at H-V; 813(a): 60 to 120 flashes a minute, lit 40 to 60 percent
        assert_eq!(at(Kind::Warning, 0.0, 0.0).min_cd, Some(600.0));
        assert_eq!((at(Kind::Warning, 0.0, -5.0).min_cd, at(Kind::Warning, -30.0, 0.0).min_cd), (Some(450.0), Some(30.0)));
        assert_eq!((600.0 * l.number(Kind::Warning, "yellow_share"), 600.0 * l.number(Kind::Warning, "blue_share")), (1500.0, 300.0));
        assert!((60.0..=120.0).contains(&l.number(Kind::Warning, "flashes_per_min")) && (0.4..=0.6).contains(&l.number(Kind::Warning, "lit_share")));
        // S7.7.13 plate: 8 lx at each station, 20:1
        let plate = l.set.get(Kind::Plate.id()).unwrap();
        assert_eq!(plate.param("illuminance_min_lx").unwrap().number().unwrap(), 8.0);
        assert_eq!(plate.param("uniformity_max").unwrap().number().unwrap(), 20.0);
    }

    /// Each group's points add up to its group minimum (Tables IX and VII's first groups
    /// sum 2 to 4 % over theirs): a misread number shows here.
    #[test]
    fn car_lamps_group_minimums_sum_their_points() {
        for lamp in &lamps().lamps {
            for (i, &g) in lamp.groups_min_cd.iter().enumerate() {
                let sum: f64 = lamp.points.iter().filter(|p| p.group == Some(i as u32 + 1)).filter_map(|p| p.min_cd).sum();
                assert!(sum >= g - 1e-9 && sum <= g * 1.05, "{:?} group {}: points sum {sum}, group minimum {g}", lamp.kind, i + 1);
            }
        }
    }

    #[test]
    fn car_lamps_design_intensities_lie_inside_their_tables() {
        for lamp in &lamps().lamps {
            let Some(d) = lamp.design_cd else { continue };
            if let Some(hv) = lamp.at(0.0, 0.0) {
                assert!(hv.min_cd.is_none_or(|m| d >= m), "{:?}: {d} cd under H-V's minimum", lamp.kind);
                assert!(hv.max_cd.is_none_or(|m| d <= m), "{:?}: {d} cd over H-V's maximum", lamp.kind);
            }
            assert!(lamp.max_cd.is_none_or(|m| d <= m), "{:?}: {d} cd over the table's maximum", lamp.kind);
        }
    }

    /// The cited chromaticities sit in their boxes; today's shader colours (CM1's finding)
    /// do not.
    #[test]
    fn car_lamps_colours_lie_inside_their_j578_boxes_and_todays_do_not() {
        let l = lamps();
        for lamp in &l.lamps {
            assert!(l.inside(lamp.colour, lamp.xy), "{:?} {:?}", lamp.kind, lamp.xy);
        }
        // agents_draw.wgsl AG_CAR_LED_RED and AG_CAR_LED_AMBER, linear Rec. 709
        let red = REC709.xy([1.0, 0.012, 0.004]);
        let amber = REC709.xy([1.0, 0.32, 0.0]);
        assert!(close(red[0], 0.629, 0.002) && close(red[1], 0.334, 0.002), "{red:?}");
        assert!(close(amber[0], 0.514, 0.002) && close(amber[1], 0.430, 0.002), "{amber:?}");
        assert!(!l.inside(Colour::Red, red) && !l.inside(Colour::Amber, amber));
        // UMTRI-2004-37 Fig. 4: the halogen lamps' mean, a mercury HID read from the graph
        assert!(l.inside(Colour::White, [0.428, 0.405]) && l.inside(Colour::White, [0.383, 0.384]));
    }

    /// Plan 6.2's premise: no sRGB colour is a lawful red or amber lamp; Display P3 holds
    /// part of each box; white fits every one.
    #[test]
    fn car_lamps_j578_red_and_amber_need_a_wider_gamut_than_srgb() {
        let l = lamps();
        let boxes = [Colour::Red, Colour::Amber, Colour::White].map(|c| J578::read(&l.set, c).unwrap());
        let [red, amber, white] = &boxes;
        assert_eq!(red.area_in(&REC709.primaries), 0.0);
        assert_eq!(amber.area_in(&REC709.primaries), 0.0);
        assert!(red.area_in(&DISPLAY_P3.primaries) > 2e-4, "{}", red.area_in(&DISPLAY_P3.primaries));
        assert!(amber.area_in(&DISPLAY_P3.primaries) > 4e-4, "{}", amber.area_in(&DISPLAY_P3.primaries));
        for g in [REC709, DISPLAY_P3, REC2020] {
            // the box lies wholly inside each (its area there is the same everywhere)
            assert!(close(white.area_in(&g.primaries), white.area_in(&REC2020.primaries), 1e-12), "{}", g.name);
        }
        // the six-vertex polygon (0.31, 0.2825) (0.44, 0.38) (0.50, 0.38) (0.50, 0.44) (0.453125, 0.44) (0.31, 0.3484) by shoelace
        assert!(close(white.area_in(&REC709.primaries), 0.0111825, 1e-6), "{}", white.area_in(&REC709.primaries));
    }

    #[test]
    fn car_lamps_targets_mapped_to_display_p3_stay_lawful_and_to_srgb_do_not() {
        let l = lamps();
        for lamp in l.lamps.iter().filter(|x| x.colour != Colour::White) {
            let p3 = DISPLAY_P3.toward_d65(lamp.xy);
            let srgb = REC709.toward_d65(lamp.xy);
            assert!(l.inside(lamp.colour, p3), "{:?}: {:?} on P3", lamp.kind, p3);
            assert!(!l.inside(lamp.colour, srgb), "{:?}: {:?} on sRGB", lamp.kind, srgb);
        }
        // the AlInGaP red of a 617 nm emitter, also outside P3, lands inside too
        assert!(l.inside(Colour::Red, DISPLAY_P3.toward_d65([0.685, 0.315])));
    }

    /// The post chain can carry lawful lamp colours without negatives if it indexes its LUT
    /// in AP1; in Rec. 709 they need negative green and blue.
    #[test]
    fn car_lamps_lawful_colours_are_positive_in_ap1_and_not_in_rec709() {
        for lamp in lamps().lamps.iter().filter(|x| x.colour != Colour::White) {
            let ap1 = ACES_AP1.rgb(lamp.xy, 1.0);
            let r709 = REC709.rgb(lamp.xy, 1.0);
            assert!(ap1.iter().all(|&c| c >= 0.0), "{:?}: AP1 {ap1:?}", lamp.kind);
            assert!(r709.iter().any(|&c| c < 0.0), "{:?}: Rec. 709 {r709:?}", lamp.kind);
        }
        // the round trip holds
        let back = REC709.xy(REC709.rgb([0.572, 0.427], 1.0));
        assert!(close(back[0], 0.572, 1e-9) && close(back[1], 0.427, 1e-9));
    }

    #[test]
    fn car_lamps_aged_cover_tint_reads_back_its_yellowness() {
        assert!(yellowness_index([1.0; 3]).abs() < 0.2, "a neutral reads {}", yellowness_index([1.0; 3]));
        let set = RecordSet::parse(TEXT).unwrap();
        let age = &set.get("car/lamp-cover/headlamp-age").unwrap().age;
        let t = age["cohort_transmittance"].value.components().unwrap();
        let yi = age["cohort_yellowness"].value.components().unwrap();
        for (t, yi) in t.iter().zip(&yi) {
            let tint = aged_cover_tint(*t, *yi);
            assert!(close(yellowness_index(tint), *yi, 0.05), "YI {yi}: {tint:?}");
            assert!(close(mul(&REC709.to_xyz(), tint)[1], *t, 1e-9));
            assert!(tint[2] < tint[1] && close(tint[0], tint[1], 1e-12));
        }
    }
}
