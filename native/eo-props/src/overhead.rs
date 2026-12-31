//! The street overhead (props2): trolley and streetcar contact wires, the
//! support and junction span poles and span wires that hold them, bracket
//! arms and hangers, signal controller cabinets, the kerbside regulatory sign
//! picket (and the plate stacks strapped to support poles), overhead electric
//! distribution (timber poles with cobra-head luminaires, primary, secondary
//! and communication conductors, down guys, service drops) and the Chinatown
//! lantern strings: a Rust port of `planStreetOverhead`
//! (src/render/passes/street-overhead.js) and the helpers it reads
//! (street-rails.js `streetcarTrackIndex` / `matchStreetcarRuns` /
//! `streetcarLinkRanges`, overhead-distribution.js).
//!
//! Every California value comes from `eo_data::CaStandards` (`caMetric`): the
//! GO 95 span-wire floor of the communication cables and lantern strings, the
//! SF residential luminaire mounting height, the sidewalk throughway zone of
//! `sidewalkBand`. Every JS design value (`STREET_OVERHEAD`,
//! `WIRE_RADIUS_BY_KIND`, `SIGN_VARIANTS`, `POLE_SIGN_VARIANTS`,
//! `STREETCAR_OVERHEAD`, the pole asset's wire seats, the source tables) comes
//! from `data/overhead-js.json.gz`, written by the earlier browser version's exporter
//! with the SHA-256 of each JS source. The algorithm's own inline numbers
//! (nudge lists, steps, hash thresholds) are written here as the JS writes them.
//!
//! The JS plans a 210 m window round the camera, in segments-by-distance
//! order, under instance caps. This plans the whole city per 128 m street tile,
//! deterministically, with no caps: each element is owned by one tile (a pole,
//! cabinet or sign by its position, a wire by the midpoint of its end points; a
//! contact wire is cut into one piece per support span). Where the JS lets an
//! earlier element in its window order block a later one, this uses a fixed
//! order instead: a support pole keeps clear of its own run's supports; a
//! corner pole of the supports of the node's runs; the sign picket of its own
//! run's posts, the supports (and their plate stacks) of its run and of the
//! runs at both its nodes, and those nodes' corner poles and cabinets; a
//! distribution run keeps the lower-quartile pole spacing from the unchecked
//! poles of every lower-numbered distribution run it meets at a node; the
//! streetcar track coverage is taken in plan order.
//!
//! Inputs, as the eo-props port has them: the signal poles, heads and mast
//! arms of `signals` (the JS `props` and `drawnHardware`), the SFMTA sign posts
//! of `signs` and the surveyed trees and palms of `trees` (the JS
//! `drawnProps`). Not ported: the reference-observed block overlays' poles,
//! spans, webs, banners, fences and lots (section 2c; their per-street wire
//! flags are), furniture-drawn cabinets (`drawnCabinets`), the pole-base grime
//! discs, the instance and triangle caps, the camera window.

use crate::PropsWorld;
use crate::{Model, Prop};
use anyhow::{Context, Result};
use eo_street::plan::{Entry, RampWin, segment_kerb_ramps};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::sync::{Arc, Mutex, OnceLock};

pub const OVERHEAD_JS_GZ: &[u8] = include_bytes!("../data/overhead-js.json.gz");

static CHINATOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn chinatown() -> bool {
    CHINATOWN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set before building the overhead index. Off retains the original lantern strings.
pub fn set_chinatown(on: bool) {
    CHINATOWN.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Provenance manifest beside the 4K Cycles-baked 1925 Chinatown Grant Avenue dragon streetlamp GLB.
pub const CHINATOWN_LAMP_PROVENANCE: &str = "public/assets/street-props/chinatown-props-v1.provenance.json";

/// Read `assets.lampGrantDragon` from `chinatown-props-v1.provenance.json` (SHA-256 verified by `eo-render`).
pub fn try_load_chinatown_lamp(repo: &std::path::Path) -> Option<crate::data::StreetProp> {
    let path = repo.join(CHINATOWN_LAMP_PROVENANCE);
    let text = std::fs::read_to_string(&path).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    let a = v["assets"]["lampGrantDragon"].as_object()?;
    Some(crate::data::StreetProp {
        path: a.get("path")?.as_str()?.to_string(),
        sha256: a.get("sha256")?.as_str()?.to_string(),
        bytes: a.get("bytes")?.as_u64()?,
        triangles: a.get("triangles").and_then(Value::as_u64),
        dimensions_m: a.get("dimensionsM").and_then(Value::as_array).map(|d| d.iter().filter_map(Value::as_f64).collect()),
    })
}

/// Cached Chinatown dragon streetlamp provenance entry for the discovered repo root.
pub fn cached_chinatown_lamp() -> Option<&'static crate::data::StreetProp> {
    static ASSET: OnceLock<Option<crate::data::StreetProp>> = OnceLock::new();
    ASSET
        .get_or_init(|| {
            let paths = eo_data::DataPaths::discover().ok()?;
            try_load_chinatown_lamp(&paths.repo_root)
        })
        .as_ref()
}

/// (`--no-one-cabinet` off) One controller cabinet a signalised junction (the city's inventory
/// has one per signal: DataSF Traffic Signals, field CABINET_SI): the walk's furniture draws none
/// (`signalCabinet`) and the nodes of one junction ([`JUNCTION_LINK_M`]) share the first one any
/// of them can stand. Off: each node's cabinet and the walk's, as before.
static ONE_CABINET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_one_cabinet(on: bool) {
    ONE_CABINET.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn one_cabinet() -> bool {
    ONE_CABINET.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--wire-junctions`, opt-in) Trolley contact wires carried straight across a webbed junction
/// and hung from its span wires ([`Overhead::junction_through_wires`]). Off: each approach's run
/// stops short of the junction with its end held by nothing, as before.
static WIRE_JUNCTIONS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_wire_junctions(on: bool) {
    WIRE_JUNCTIONS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn wire_junctions() -> bool {
    WIRE_JUNCTIONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--wire-gauge`, opt-in, PR6) The trolley overhead strung to its published sizes
/// (`data/trolley-overhead-gauge.json`): contact wire, span rope and boom tube at their measured
/// radii, and each mid-block cross span carried down to the contact wires it holds (rising from
/// the fittings toward its poles at the standard's slope) in place of a level rope with hangers
/// dropping from it. Off: the JS radii and spans, as before.
static WIRE_GAUGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_wire_gauge(on: bool) {
    WIRE_GAUGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn wire_gauge() -> bool {
    WIRE_GAUGE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `data/trolley-overhead-gauge.json`, read once.
#[derive(Clone, Copy, Debug)]
pub struct TrolleyGauge {
    /// 4/0 grooved contact wire (Southwire SPEC 48301), m.
    pub contact_r: f64,
    /// 8 mm span rope (Yarra Trams CE-019-ST-0032 4.15.1.1), m.
    pub span_r: f64,
    /// Rise of a cross span per metre from the trolley wire fitting toward its pole (4.15.1.6).
    pub span_rise: f64,
    /// Boom tube, 60.3 mm OD (4.16.4.2), m.
    pub boom_r: f64,
}

impl TrolleyGauge {
    pub fn get() -> &'static TrolleyGauge {
        static G: std::sync::OnceLock<TrolleyGauge> = std::sync::OnceLock::new();
        G.get_or_init(|| {
            let v: Value = serde_json::from_str(include_str!("../data/trolley-overhead-gauge.json")).expect("trolley-overhead-gauge.json");
            let m = |id: &str, k: &str| -> f64 {
                v["entries"].as_array().and_then(|es| es.iter().find(|e| e["id"] == id)).and_then(|e| e["metricValue"][k].as_f64()).unwrap_or_else(|| panic!("trolley-overhead-gauge.json: {id} [{k}]"))
            };
            TrolleyGauge { contact_r: m("trolley-contact-wire", "radiusM"), span_r: m("trolley-span-wire", "radiusM"), span_rise: m("trolley-span-wire", "riseFromFitting"), boom_r: m("trolley-boom-tube", "radiusM") }
        })
    }
}

/// A loose contact-wire end counts as this junction's when it lies this near the node (m): the
/// ribbons' trims at a junction are its kerb returns, well inside this.
pub const THROUGH_END_REACH_M: f64 = 40.0;
/// Two ends are joined when their runs are this near straight across (degrees off a line).
pub const THROUGH_MAX_TURN_DEG: f64 = 25.0;
/// ... and each lies this near the other's line (m): a lane's worth of shift across the junction.
pub const THROUGH_MAX_LATERAL_M: f64 = 1.5;
/// Ends left after the straight joins are joined round a turn of up to this many degrees.
pub const THROUGH_MAX_CURVE_DEG: f64 = 100.0;

/// (`--no-cabinet-model` off; eo-app sets it from the cabinet model) The cabinet as modelled
/// (eo-props `signal_poles::Dims`): width, depth, height, its pad's height and margin (m). Set,
/// a cabinet stands along the kerb in the furnishing zone, its back the edge zone's offset from
/// the kerb face (`sidewalk-edge-zone-sf`), its doors to the walk, the throughway clear behind it
/// (`sidewalk-throughway-zone-sf`); None: the JS box across the walk, as before.
static CABINET_MODEL: Mutex<Option<[f64; 5]>> = Mutex::new(None);

pub fn set_cabinet_model(size: Option<[f64; 5]>) {
    *CABINET_MODEL.lock().unwrap() = size;
}

fn cabinet_model() -> Option<[f64; 5]> {
    *CABINET_MODEL.lock().unwrap()
}

/// Two signalised nodes joined by an entry shorter than this are one junction: a divided street's
/// carriageways crossing the same street (modelling value: the city's widest medians are under
/// it, the next signalised junction along a street beyond it).
pub const JUNCTION_LINK_M: f64 = 30.0;

/// (the cabinet model) Stations past the JS's (m from the approach's trim) a cabinet tries when
/// none of those has room for it along the kerb (modelling values).
const CABINET_MORE_STATIONS_M: [f64; 4] = [14.0, 17.0, 20.0, 24.0];

/// Retry only inside the original search interval. The preferred stations
/// are in placement order, so a short approach can fit a later, closer one.
/// Fill the spaces between them at half the actual pad width.
fn cabinet_walk_stations(preferred: &[f64], available: f64, half_pad: f64) -> Vec<f64> {
    let stations = preferred.iter().chain(&CABINET_MORE_STATIONS_M).copied();
    let first = stations.clone().fold(f64::INFINITY, f64::min);
    let last = available.min(stations.clone().fold(f64::NEG_INFINITY, f64::max));
    if last < first || !half_pad.is_finite() || half_pad <= 0.0 {
        return Vec::new();
    }
    let mut result: Vec<_> = stations.filter(|&s| s <= last).collect();
    let count = ((last - first) / half_pad).ceil() as usize;
    for i in 1..=count {
        let at = (first + i as f64 * half_pad).min(last);
        if !result.contains(&at) {
            result.push(at);
        }
    }
    result
}

#[test]
fn cabinet_retry_respects_short_approaches_and_pad_width() {
    let priority = [4.5, 6.5, 3.2, 8.5, 11.0];
    let width = 0.9144 + 2.0 * 0.06;
    assert!(cabinet_walk_stations(&priority, 3.1, width / 2.0).is_empty());
    assert_eq!(cabinet_walk_stations(&priority, 3.2, width / 2.0), [3.2]);
    let mut short = cabinet_walk_stations(&priority, 4.1, width / 2.0);
    assert_eq!(short[0], 3.2);
    assert_eq!(*short.last().unwrap(), 4.1);
    short.sort_by(f64::total_cmp);
    assert!(short.windows(2).all(|s| s[1] - s[0] <= width / 2.0 + 1e-10));
    let full = cabinet_walk_stations(&priority, 50.0, width / 2.0);
    assert!(full.starts_with(&priority));
    assert!(full.iter().all(|s| (3.2..=CABINET_MORE_STATIONS_M[3]).contains(s)));
}

/// How far inside the edge zone's offset a cabinet's back may come (the kerb line's drawing
/// tolerance: the lateral is laid out from the approach's half width, the kerb face found a
/// centimetre or two off it).
const CABINET_KERB_TOLERANCE_M: f64 = 0.03;
/// (the cabinet model) How far its pad keeps from a drawn prop's radius (modelling value).
const CABINET_PROP_GAP_M: f64 = 0.15;

// ---------------------------------------------------------------- output

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PoleKind {
    /// A mid-block support pole (holds a span wire or a bracket arm).
    Support,
    /// A junction span pole on a corner.
    Span,
    /// An overhead distribution pole (the `utilityPole-v1.glb` asset).
    Distribution,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PoleMaterial {
    Steel,
    Wood,
}

/// The cobra-head luminaire a distribution pole carries (`cobraArm-v1.glb`).
#[derive(Clone, Copy, Debug)]
pub struct PoleArm {
    pub pos: [f64; 3],
    /// three.js yaw; the arm (glTF +X) points out over the street.
    pub yaw: f64,
}

/// The arm's lens: the centre of `cobraArm-v2.glb`'s lit glass from the arm's mount, metres
/// out along the arm and up (eo-render `tests/props.rs` reads it back from the GLB).
pub const COBRA_LENS_M: [f64; 2] = [1.45, 0.203];

#[derive(Clone, Debug)]
pub struct OverheadPole {
    pub kind: PoleKind,
    pub material: PoleMaterial,
    /// Foot of the pole (x, footway y, z).
    pub pos: [f64; 3],
    /// three.js yaw (distribution poles: the crossarm, glTF X, lies along (cos yaw, -sin yaw)).
    pub yaw: f64,
    pub height: f64,
    /// Tapered tube radii (`createOverheadPoleGeometry`); the distribution pole asset's shaft radius both.
    pub radius_base: f64,
    pub radius_top: f64,
    pub arm: Option<PoleArm>,
    /// A street lamp standard stands here and holds this pole's wires (`Overhead::lamp_moves`):
    /// the furniture lamp is drawn in its place, so the plain shaft is not.
    pub lamp_standard: bool,
    /// The JS id (`overhead-pole:<segment>:support:<k>:<side>`, `overhead-pole:<node>:<corner>`, `distribution-pole:...`).
    pub id: String,
}

impl OverheadPole {
    /// The street light on the pole's arm, at its lens (None without an arm). The walk stands
    /// no lamps on a distribution way because its timber poles carry them
    /// (`furniture::Furniture::lamp_spacing`), so these are that street's only lights: the
    /// district lights' own record, with the cobra head's optics from this lens's height.
    pub fn lamp(&self, f: &crate::furniture::Furniture) -> Option<crate::furniture::LampLight> {
        let a = self.arm?;
        let (sin, cos) = a.yaw.sin_cos();
        let [out, up] = COBRA_LENS_M;
        // three.js rotation.y of the arm's +X: (cos, 0, -sin)
        let lens = [a.pos[0] + out * cos, a.pos[1] + up, a.pos[2] - out * sin];
        Some(f.luminaire(lens, self.pos, lens[1] - self.pos[1], Model::LampCobra))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WireKind {
    Contact,
    Span,
    Hanger,
    Bracket,
    Primary,
    Secondary,
    Comm,
    Drop,
    Guy,
    /// A Chinatown lantern string (the JS draws it as a `drop`).
    LanternString,
}

impl WireKind {
    pub fn js_name(self) -> &'static str {
        match self {
            WireKind::Contact => "contact",
            WireKind::Span => "span",
            WireKind::Hanger => "hanger",
            WireKind::Bracket => "bracket",
            WireKind::Primary => "primary",
            WireKind::Secondary => "secondary",
            WireKind::Comm => "comm",
            WireKind::Drop | WireKind::LanternString => "drop",
            WireKind::Guy => "guy",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireSystem {
    None,
    Trolley,
    Streetcar,
}

#[derive(Clone, Debug)]
pub struct Wire {
    pub kind: WireKind,
    pub system: WireSystem,
    /// World points of the sampled catenary (the JS's own samples).
    pub points: Vec<[f32; 3]>,
    /// True radius (`WIRE_RADIUS_BY_KIND`); the ribbon widens to a pixel floor and fades by the same ratio.
    pub radius_m: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Cabinet {
    /// Base centre (x, footway y, z).
    pub pos: [f64; 3],
    /// three.js yaw: local +Z (the door face) looks along the footway.
    pub yaw: f64,
    /// Width (local X), depth (local Z), height.
    pub size: [f64; 3],
    pub node: u32,
}

#[derive(Clone, Debug)]
pub struct PlacedPlate {
    /// Plate centre in world space (on the post's +Z face).
    pub centre: [f64; 3],
    pub w: f64,
    pub h: f64,
    /// Band colour name (`SIGN_COLOURS`), fill colour name, printed face id, rules count.
    pub band: Option<String>,
    pub fill: Option<String>,
    pub face: Option<String>,
    pub rules: u32,
    /// (sign legends, [`set_sign_legends`]) the inventory face the plate carries and the scale
    /// that draws that face's SignPlate model (eo-props `sign_models`: a unit plate frame with
    /// the art fitted in it, its origin on the post's face) at this plate's size: (face index,
    /// [frame width, frame height] m). eo-app draws the model in place of the plate built in
    /// code where the face has one (weathered sheeting, the art's own corner radii, bolts and
    /// bracket, as the surveyed posts' plates).
    pub legend: Option<(u16, [f32; 2])>,
}

/// A kerbside sign assembly (`createSignAssemblyGeometry`): a 55 mm square post
/// (none on a pole-strapped stack) with its plates on the +Z face.
#[derive(Clone, Debug)]
pub struct SignAssembly {
    /// Base centre (x, footway y, z).
    pub pos: [f64; 3],
    pub yaw: f64,
    /// Uniform instance scale.
    pub scale: f64,
    /// Index into `SIGN_VARIANTS` (`OverheadJs::sign_variants`).
    pub variant: u16,
    /// Post height (0 for a pole-strapped stack), unscaled.
    pub post_height: f64,
    /// Strapped to an overhead support pole (no post of its own).
    pub on_pole: bool,
    pub plates: Vec<PlacedPlate>,
}

/// A signalised corner's plate cluster on its host pole (`createCornerSignGeometry`).
#[derive(Clone, Copy, Debug)]
pub struct CornerSign {
    /// The round plate's centre.
    pub pos: [f64; 3],
    pub yaw: f64,
    /// Hung on a signal mast (the JS `host` is a published prop), else on a span pole.
    pub on_signal_pole: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Lantern {
    /// Foot of the lantern asset.
    pub pos: [f64; 3],
    pub yaw: f64,
}

#[derive(Clone, Debug, Default)]
pub struct OverheadTile {
    pub poles: Vec<OverheadPole>,
    pub wires: Vec<Wire>,
    /// Actual contact runs joined across intersections, excluding hangers
    /// and approach wires. As with the geometry, only the owning tile counts.
    pub junction_contacts: usize,
    pub cabinets: Vec<Cabinet>,
    pub signs: Vec<SignAssembly>,
    pub corner_signs: Vec<CornerSign>,
    pub lanterns: Vec<Lantern>,
}

/// A district street light the furniture walk stood near a trolley support
/// pole, stood on that pole's spot instead, so one standard is the lamp and
/// holds the wires (`Overhead::lamp_moves`).
#[derive(Clone, Copy, Debug)]
pub struct LampMove {
    /// Index into the ribbon's `furniture::EntryFurniture::items`.
    pub item: usize,
    /// The ribbon whose support pole it stands on (this ribbon, or a neighbour meeting it at a node or a plain joint).
    pub pole_entry: u32,
    /// Index into that ribbon's support poles.
    pub pole: usize,
    /// The pole's foot: where the lamp now stands.
    pub to: [f64; 3],
}

static LAMP_STANDARDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Street lights share the trolley support poles (eo-app `--no-shared-poles`
/// turns it off; the app sets it only when both the furniture lamps and the
/// overhead poles are drawn). Off in the library unless set: a world without
/// it plans what it always did.
pub fn set_lamp_standards(on: bool) {
    LAMP_STANDARDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn lamp_standards() -> bool {
    LAMP_STANDARDS.load(std::sync::atomic::Ordering::Relaxed)
}

static JOINT_DEDUPE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One pole where two pieces of a street meet at a plain joint (no junction
/// node): the higher-numbered piece stands no support station there when the
/// lower-numbered one holds the wires within half a span, and its
/// distribution poles keep the lower-quartile spacing from that piece's, as
/// at a node (eo-app `--no-joint-dedupe` turns it off). Off in the library
/// unless set.
pub fn set_joint_dedupe(on: bool) {
    JOINT_DEDUPE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn joint_dedupe() -> bool {
    JOINT_DEDUPE.load(std::sync::atomic::Ordering::Relaxed)
}

static SIGN_LEGENDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The kerbside regulation stacks (`signVariants`, on their own posts and strapped to support
/// poles) carry San Francisco's parking regulations ([`STACK_LEGENDS`]): each plate one SFMTA
/// inventory face at that face's own size ([`crate::sign_atlas::face_plate`]), the JS stack's
/// gap kept between plates (6-9 cm: a crooked plate does not cross the next), the top plate's
/// bottom at the CA MUTCD 2A.15 mounting height (`sign-mounting-height-urban` 7 ft, or higher so
/// the lowest stays at 6 ft, as `signs.rs` hangs the surveyed posts' plates), the post as far
/// over its top plate as the JS post. eo-app draws each plate as its face's SignPlate model
/// (weathered, the art's own corners), else eo-render the face from the sign face atlas. Read
/// by [`OverheadJs::load`]: set it before. eo-app
/// `--no-sign-legends` turns it off: the JS plates (a coloured band over two or three grey
/// rules, no words) at the JS sizes and heights, as before.
pub fn set_sign_legends(on: bool) {
    SIGN_LEGENDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn sign_legends() -> bool {
    SIGN_LEGENDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The inventory faces each JS stack carries, top plate first, one per plate: the commercial
/// streets' tow-away lanes, time limits and double-parking bans, the residential area-permit
/// exemption and street sweeping, a lone no-parking plate.
pub const STACK_LEGENDS: [(&str, &[&str]); 6] = [
    ("tow-away", &["towAway"]),
    ("two-stack", &["towAway", "timeParking"]),
    ("three-stack", &["towAway", "timeParking", "streetCleaning"]),
    ("rider", &["noParking"]),
    ("pole-pair", &["permitParking", "streetCleaning"]),
    ("pole-stack", &["timeParking", "streetCleaning", "noDoubleParking"]),
];

const INCH_M: f64 = 0.0254;

/// [`set_sign_legends`]: the stacks of [`STACK_LEGENDS`] given their faces, sizes and heights.
/// `mount` is `sign-mounting-height-urban` (min, secondarySignMin), m.
fn apply_sign_legends(variants: &mut [SignVariant], mount: [f64; 2]) -> Result<()> {
    for v in variants.iter_mut() {
        let Some((_, faces)) = STACK_LEGENDS.iter().find(|(id, _)| *id == v.id) else { continue };
        anyhow::ensure!(faces.len() == v.plates.len(), "sign stack {}: {} plates, {} legends", v.id, v.plates.len(), faces.len());
        let sizes = faces
            .iter()
            .map(|f| crate::sign_atlas::face_plate(f).map(|p| [p.size_in[0] * INCH_M, p.size_in[1] * INCH_M]).ok_or_else(|| anyhow::anyhow!("sign stack {}: face {f} has no size", v.id)))
            .collect::<Result<Vec<_>>>()?;
        let old_top = v.plates.iter().map(|p| p.y + p.h / 2.0).fold(f64::NEG_INFINITY, f64::max);
        // the JS stack's own gap under each plate (its next plate's top to its bottom), kept.
        let gaps: Vec<f64> = v.plates.windows(2).map(|w| ((w[0].y - w[0].h / 2.0) - (w[1].y + w[1].h / 2.0)).max(0.0)).collect();
        let lower: f64 = sizes[1..].iter().map(|s| s[1]).sum::<f64>() + gaps.iter().sum::<f64>();
        let top = mount[0].max(mount[1] + lower) + sizes[0][1];
        let mut cursor = top;
        for (k, ((p, s), f)) in v.plates.iter_mut().zip(&sizes).zip(faces.iter()).enumerate() {
            (p.w, p.h, p.y) = (s[0], s[1], cursor - s[1] / 2.0);
            cursor -= s[1] + gaps.get(k).copied().unwrap_or(0.0);
            p.legend = Some(f.to_string());
        }
        if v.post_height_m > 0.0 {
            v.post_height_m = top + (v.post_height_m - old_top).max(0.0);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- JS data

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SignPlateSpec {
    pub w: f64,
    pub h: f64,
    pub y: f64,
    #[serde(default)]
    pub x: Option<f64>,
    #[serde(default)]
    pub band: Option<String>,
    #[serde(default)]
    pub fill: Option<String>,
    #[serde(default)]
    pub face: Option<String>,
    #[serde(default)]
    pub symbol: Option<String>,
    #[serde(default)]
    pub rules: Option<u32>,
    /// (`--no-sign-legends` off) the SFMTA inventory face the plate carries
    /// ([`STACK_LEGENDS`]), drawn from the sign face atlas; None: the JS band and rules.
    #[serde(default)]
    pub legend: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SignVariant {
    pub id: String,
    pub post_height_m: f64,
    pub plates: Vec<SignPlateSpec>,
    #[serde(default)]
    pub printed: bool,
    #[serde(default)]
    pub fence: Option<String>,
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct Seat {
    pub arm: i32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Deserialize)]
struct Overlay {
    #[serde(rename = "streetIds")]
    street_ids: Vec<String>,
    axis: Value,
    #[serde(rename = "trolleyWire")]
    trolley_wire: bool,
    #[serde(rename = "steelPoles")]
    steel_poles: bool,
    #[serde(rename = "extraContactLanes")]
    extra_contact_lanes: Vec<f64>,
}

/// `data/overhead-js.json.gz`.
pub struct OverheadJs {
    pub sources: BTreeMap<String, String>,
    pub consts: Value,
    pub tables: Value,
    pub sign_variants: Vec<SignVariant>,
    pub seats: Vec<Seat>,
}

impl OverheadJs {
    pub fn load() -> Result<Self> {
        let mut s = String::new();
        flate2::read::GzDecoder::new(OVERHEAD_JS_GZ).read_to_string(&mut s).context("overhead-js.json.gz")?;
        let v: Value = serde_json::from_str(&s).context("overhead-js.json")?;
        let sources: BTreeMap<String, String> = serde_json::from_value(v["sources"].clone())?;
        let mut sign_variants: Vec<SignVariant> = serde_json::from_value(v["consts"]["signVariants"].clone())?;
        // (`--no-sign-legends` off) the stacks carry their faces; unreadable, the JS plates stay.
        if sign_legends() {
            let mut faced = sign_variants.clone();
            let applied = eo_data::DataPaths::discover().and_then(|p| eo_data::CaStandards::load(&p)).and_then(|ca| {
                let mount = [ca.metric_key("sign-mounting-height-urban", "min")?, ca.metric_key("sign-mounting-height-urban", "secondarySignMin")?];
                apply_sign_legends(&mut faced, mount)
            });
            match applied {
                Ok(()) => sign_variants = faced,
                Err(e) => eprintln!("overhead: sign stacks keep the JS plates ({e:#})"),
            }
        }
        // street props v2 (eo-app `--no-street-props-v2`): the v2 pole's seats, shaft and hardware height.
        let mut consts = v["consts"].clone();
        crate::props_v2::apply_overhead(&mut consts)?;
        let seats: Vec<Seat> = serde_json::from_value(consts["utilityPole"]["attach"].clone())?;
        let mut tables = v["tables"].clone();
        // groundscale (the street size, 1.25 by default): the streetcar track samples at
        // their scaled positions (the observed overlays read only their axis direction).
        if eo_data::groundscale::active() {
            for k in ["xs", "zs"] {
                eo_data::groundscale::scale_json_numbers(&mut tables["streetcar"][k]);
            }
        }
        Ok(Self { sources, consts, tables, sign_variants, seats })
    }
    /// `STREET_OVERHEAD[key]`.
    pub fn h(&self, key: &str) -> f64 {
        self.consts["streetOverhead"][key].as_f64().unwrap_or_else(|| panic!("overhead-js: STREET_OVERHEAD.{key}"))
    }
    pub fn h_list(&self, key: &str) -> Vec<f64> {
        self.consts["streetOverhead"][key].as_array().unwrap_or_else(|| panic!("overhead-js: STREET_OVERHEAD.{key}")).iter().filter_map(|v| v.as_f64()).collect()
    }
    pub fn wire_radius(&self, kind: WireKind) -> f32 {
        if wire_gauge() {
            // (`--wire-gauge`) the trolley overhead at its published sizes; a junction's hangers
            // are lengths of the same span rope.
            let g = TrolleyGauge::get();
            match kind {
                WireKind::Contact => return g.contact_r as f32,
                WireKind::Span | WireKind::Hanger => return g.span_r as f32,
                WireKind::Bracket => return g.boom_r as f32,
                _ => {}
            }
        }
        self.consts["wireRadiusByKind"][kind.js_name()].as_f64().unwrap_or(0.014) as f32
    }
    /// The distant distribution pole's crossarm boxes (`createDistantUtilityPoleGeometry`): (minX, maxX, y, z) per arm.
    pub fn crossarms(&self) -> Vec<[f64; 4]> {
        let mut arms: BTreeMap<i32, [f64; 4]> = BTreeMap::new();
        for s in &self.seats {
            let a = arms.entry(s.arm).or_insert([f64::INFINITY, f64::NEG_INFINITY, s.y, s.z]);
            a[0] = a[0].min(s.x);
            a[1] = a[1].max(s.x);
        }
        arms.into_values().collect()
    }
}

/// The California values the overhead reads (`caMetric`).
#[derive(Clone, Debug)]
pub struct OverheadStandards {
    /// GO 95 Rule 37 Table 1 Case 3 Col A: span wires, guys and messengers over urban thoroughfares.
    pub comm_floor_m: f64,
    /// SF Public Works Standard Plan 87,205 residential pole shaft height.
    pub luminaire_height_m: f64,
}

impl OverheadStandards {
    pub fn load(ca: &eo_data::CaStandards) -> Result<Self> {
        Ok(Self {
            comm_floor_m: ca.metric_key("overhead-clearance-urban-thoroughfare", "spanWireGuyMessenger")?,
            luminaire_height_m: ca.metric_key("streetlight-sf-residential-pole", "shaftHeight")?,
        })
    }
}

/// `STREET_OVERHEAD`, named.
struct H {
    min_class_rank: i32,
    contact_height: f64,
    pair_half_gap: f64,
    support_spacing: f64,
    support_sag: f64,
    sample_step: f64,
    min_run: f64,
    hardware_clear: f64,
    hardware_vertical_clear: f64,
    hardware_influence: f64,
    hardware_lateral_budget: f64,
    span_height: f64,
    span_sag_per_metre: f64,
    span_sag_min: f64,
    span_sag_max: f64,
    span_min_width: f64,
    span_max_width: f64,
    mid_span_hanger: f64,
    nudges: Vec<f64>,
    insets: Vec<f64>,
    mid_span_prop_gap: f64,
    bracket_max_reach: f64,
    wood_share: f64,
    wood_r_top: f64,
    wood_r_base: f64,
    pole_sign_share: f64,
    pole_height: f64,
    pole_r_top: f64,
    pole_r_base: f64,
    pole_footway_min: f64,
    pole_kerb_insets: Vec<f64>,
    prop_clearance: f64,
    mast_reuse_radius: f64,
    mast_min_height: f64,
    cabinet: [f64; 3],
    cabinet_kerb_gap: f64,
    cabinet_footway_min: f64,
    cabinet_stations: Vec<f64>,
    cabinet_clearance: f64,
    sign_min_class_rank: i32,
    sign_pitch: [f64; 2],
    sign_inset: [f64; 2],
    sign_post_section: f64,
    sign_footway_min: f64,
    sign_end_margin: f64,
    sign_ramp_clear: f64,
    sign_prop_clearance: f64,
    sign_spacing: f64,
    corner_sign_height: f64,
    comm_cables: usize,
    guy_lead_ratio: f64,
    join_spacings: f64,
    pole_sign_variants: [u16; 2],
    // STREETCAR_OVERHEAD
    sc_sample_step: f64,
    sc_grid_cell: f64,
    sc_match_step: f64,
    sc_match_reach: f64,
    sc_held_share_max: f64,
    sc_match_min_dot: f64,
    sc_match_min_share: f64,
    sc_same_lane: f64,
    sc_trolley_share: f64,
    sc_link_max: f64,
}

impl H {
    fn new(js: &OverheadJs) -> Self {
        let sc = |k: &str| js.consts["streetcarOverhead"][k].as_f64().unwrap_or_else(|| panic!("STREETCAR_OVERHEAD.{k}"));
        let d = |k: &str| js.consts["streetOverhead"]["distribution"][k].as_f64().unwrap_or_else(|| panic!("STREET_OVERHEAD.distribution.{k}"));
        let psv = js.consts["poleSignVariants"].as_array().expect("POLE_SIGN_VARIANTS");
        Self {
            min_class_rank: js.h("minClassRank") as i32,
            contact_height: js.h("contactHeightM"),
            pair_half_gap: js.h("contactPairHalfGapM"),
            support_spacing: js.h("supportSpacingM"),
            support_sag: js.h("supportSagM"),
            sample_step: js.h("sampleStepM"),
            min_run: js.h("minRunM"),
            hardware_clear: js.h("hardwareClearM"),
            hardware_vertical_clear: js.h("hardwareVerticalClearM"),
            hardware_influence: js.h("hardwareInfluenceM"),
            hardware_lateral_budget: js.h("hardwareLateralBudgetM"),
            span_height: js.h("spanHeightM"),
            span_sag_per_metre: js.h("spanSagPerMetre"),
            span_sag_min: js.h("spanSagMinM"),
            span_sag_max: js.h("spanSagMaxM"),
            span_min_width: js.h("spanMinWidthM"),
            span_max_width: js.h("spanMaxWidthM"),
            mid_span_hanger: js.h("midSpanHangerM"),
            nudges: js.h_list("midSpanNudgesM"),
            insets: js.h_list("midSpanInsetsM"),
            mid_span_prop_gap: js.h("midSpanPropGapM"),
            bracket_max_reach: js.h("bracketMaxReachM"),
            wood_share: js.h("woodPoleShare"),
            wood_r_top: js.h("woodPoleRadiusTopM"),
            wood_r_base: js.h("woodPoleRadiusBaseM"),
            pole_sign_share: js.h("poleSignShare"),
            pole_height: js.h("poleHeightM"),
            pole_r_top: js.h("poleRadiusTopM"),
            pole_r_base: js.h("poleRadiusBaseM"),
            pole_footway_min: js.h("poleFootwayMinM"),
            pole_kerb_insets: js.h_list("poleKerbInsetsM"),
            prop_clearance: js.h("propClearanceM"),
            mast_reuse_radius: js.h("mastReuseRadiusM"),
            mast_min_height: js.h("mastMinHeightM"),
            cabinet: [js.h("cabinetWidthM"), js.h("cabinetDepthM"), js.h("cabinetHeightM")],
            cabinet_kerb_gap: js.h("cabinetKerbGapM"),
            cabinet_footway_min: js.h("cabinetFootwayMinM"),
            cabinet_stations: js.h_list("cabinetStationsM"),
            cabinet_clearance: js.h("cabinetClearanceM"),
            sign_min_class_rank: js.h("signMinClassRank") as i32,
            sign_pitch: [js.h("signPitchMinM"), js.h("signPitchMaxM")],
            sign_inset: [js.h("signKerbInsetMinM"), js.h("signKerbInsetMaxM")],
            sign_post_section: js.h("signPostSectionM"),
            sign_footway_min: js.h("signFootwayMinM"),
            sign_end_margin: js.h("signEndMarginM"),
            sign_ramp_clear: js.h("signRampClearM"),
            sign_prop_clearance: js.h("signPropClearanceM"),
            sign_spacing: js.h("signSpacingM"),
            corner_sign_height: js.h("cornerSignHeightM"),
            comm_cables: d("commCables") as usize,
            guy_lead_ratio: d("guyLeadRatio"),
            join_spacings: d("joinSpacings"),
            pole_sign_variants: [psv[0].as_u64().unwrap() as u16, psv[1].as_u64().unwrap() as u16],
            sc_sample_step: sc("sampleStepM"),
            sc_grid_cell: sc("gridCellM"),
            sc_match_step: sc("matchStepM"),
            sc_match_reach: sc("matchReachM"),
            sc_held_share_max: sc("heldShareMax"),
            sc_match_min_dot: sc("matchMinDot"),
            sc_match_min_share: sc("matchMinShare"),
            sc_same_lane: sc("sameLaneM"),
            sc_trolley_share: sc("trolleyShareM"),
            sc_link_max: sc("linkMaxM"),
        }
    }
}

// ---------------------------------------------------------------- helpers

/// `overheadHash01(key)`: FNV-1a, then one xorshift round.
pub fn overhead_hash01(key: &str) -> f64 {
    let mut h: u32 = 0x811c9dc5;
    for c in key.encode_utf16() {
        h ^= c as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545f491);
    h ^= h >> 13;
    (h % 1000003) as f64 / 1000003.0
}

fn hash_range(key: &str, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * overhead_hash01(key)
}

/// `sampleAlong(points, cum, s)`: point and unit tangent (no mitre).
fn sample_along(points: &[[f64; 2]], cum: &[f64], s: f64) -> (f64, f64, f64, f64) {
    let last = cum[cum.len() - 1];
    let t = s.clamp(0.0, last);
    let mut i = 1;
    while i < cum.len() - 1 && cum[i] < t {
        i += 1;
    }
    let (a, b) = (points[i - 1], points[i]);
    let mut span = cum[i] - cum[i - 1];
    if span == 0.0 {
        span = 1e-6;
    }
    let f = (t - cum[i - 1]) / span;
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let mut l = dx.hypot(dz);
    if l == 0.0 {
        l = 1e-6;
    }
    (a[0] + dx * f, a[1] + dz * f, dx / l, dz / l)
}

/// `sagFraction(station, runStart, spanLength)`.
fn sag_fraction(station: f64, run_start: f64, span_length: f64) -> f64 {
    let local = (station - run_start) / span_length;
    let u = (local - local.floor()).clamp(0.0, 1.0);
    4.0 * u * (1.0 - u)
}

/// `projectToSegment`: (s, lateral, distance).
fn project_to_segment(points: &[[f64; 2]], cum: &[f64], x: f64, z: f64) -> (f64, f64, f64) {
    let mut best = (0.0, 0.0, f64::INFINITY);
    for i in 0..points.len().saturating_sub(1) {
        let (a, b) = (points[i], points[i + 1]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let mut l2 = dx * dx + dz * dz;
        if l2 == 0.0 {
            l2 = 1e-9;
        }
        let l = l2.sqrt();
        let t = (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0);
        let (px, pz) = (a[0] + dx * t, a[1] + dz * t);
        let d = (x - px).hypot(z - pz);
        if d >= best.2 {
            continue;
        }
        best = (cum[i] + l * t, (x - px) * -(dz / l) + (z - pz) * (dx / l), d);
    }
    best
}

fn f3(x: f64, y: f64, z: f64) -> [f32; 3] {
    [x as f32, y as f32, z as f32]
}

/// A plain point grid (cell 8 m).
#[derive(Default)]
struct Grid {
    cells: HashMap<(i32, i32), Vec<u32>>,
}

const GRID_M: f64 = 8.0;

impl Grid {
    fn push(&mut self, i: usize, x: f64, z: f64) {
        self.cells.entry(((x / GRID_M).floor() as i32, (z / GRID_M).floor() as i32)).or_default().push(i as u32);
    }
    fn near(&self, x: f64, z: f64, r: f64, mut f: impl FnMut(usize)) {
        for gz in ((z - r) / GRID_M).floor() as i32..=((z + r) / GRID_M).floor() as i32 {
            for gx in ((x - r) / GRID_M).floor() as i32..=((x + r) / GRID_M).floor() as i32 {
                if let Some(v) = self.cells.get(&(gx, gz)) {
                    for &i in v {
                        f(i as usize);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- inputs

/// A published signal pole (`props` of the JS: `{x, z, heightM}`).
#[derive(Clone, Copy)]
struct SignalPoleIn {
    x: f64,
    z: f64,
    h: f64,
}

/// A drawn furniture footprint (`drawnProps`): surveyed trees and palms, SFMTA sign posts.
#[derive(Clone, Copy)]
struct DrawnIn {
    x: f64,
    z: f64,
    /// `STREET_FURNITURE_KINDS[kind].radius`.
    radius: f64,
    /// `drawnFurnitureFootprints` clearance.
    clearance: f64,
    tree: bool,
}

/// Drawn signal hardware (`drawnSignalHardware`).
#[derive(Clone, Copy)]
struct HwIn {
    a: [f64; 2],
    b: [f64; 2],
    y0: f64,
    y1: f64,
    radius: f64,
}

#[derive(Default)]
struct InputTile {
    signal: Vec<SignalPoleIn>,
    drawn: Vec<DrawnIn>,
    hardware: Vec<HwIn>,
}

/// The inputs gathered round one area, gridded.
#[derive(Default)]
struct Inputs {
    signal: Vec<SignalPoleIn>,
    signal_grid: Grid,
    drawn: Vec<DrawnIn>,
    drawn_grid: Grid,
    hardware: Vec<HwIn>,
}

impl Inputs {
    fn any_signal_within(&self, x: f64, z: f64, r: f64) -> bool {
        let mut hit = false;
        self.signal_grid.near(x, z, r, |i| {
            let p = self.signal[i];
            if (p.x - x).hypot(p.z - z) < r {
                hit = true;
            }
        });
        hit
    }
    fn nearest_signal_within(&self, x: f64, z: f64, r: f64) -> Option<(SignalPoleIn, f64)> {
        let mut best: Option<(SignalPoleIn, f64)> = None;
        self.signal_grid.near(x, z, r, |i| {
            let p = self.signal[i];
            let d = (p.x - x).hypot(p.z - z);
            if d <= r && best.is_none_or(|b| d < b.1) {
                best = Some((p, d));
            }
        });
        best
    }
}

// ---------------------------------------------------------------- per-entry and per-node plans

struct TrackRun {
    track: f64,
    lane: f64,
}

struct Supports {
    contact: Vec<Wire>,
    poles: Vec<OverheadPole>,
    wires: Vec<Wire>,
    signs: Vec<SignAssembly>,
}

struct EntryRest {
    picket: Vec<SignAssembly>,
    lantern_wires: Vec<Wire>,
    lanterns: Vec<Lantern>,
}

#[derive(Default)]
struct NodePlan {
    poles: Vec<OverheadPole>,
    spans: Vec<Wire>,
    corner_signs: Vec<CornerSign>,
    cabinet: Option<Cabinet>,
}

#[derive(Clone)]
struct DistPole {
    id: String,
    x: f64,
    z: f64,
    base_y: f64,
    /// Position on the distribution run before stepping clear of a staircase.
    service: [f64; 2],
    yaw: f64,
    rx: f64,
    rz: f64,
}

#[derive(Clone)]
struct Chain {
    entry: u32,
    side: i8,
    compass: char,
    name: String,
    poles: Vec<DistPole>,
}

struct DistEntry {
    chains: Vec<Chain>,
}

struct DistInfo {
    compass: char,
    mapped: bool,
}

/// The city-wide overhead index (built once per street world).
pub struct Overhead {
    pub js: Arc<OverheadJs>,
    pub std: OverheadStandards,
    h: H,
    /// Per entry: `segmentCarriesTrolleyWire` (None: no source id).
    wired: Vec<Option<bool>>,
    /// Per entry: the observed overlay whose street ids name it.
    overlay: Vec<Option<usize>>,
    overlays: Vec<Overlay>,
    /// Per entry: the source piece (the one whose id the run carries).
    src: Vec<usize>,
    /// Per entry: the stable hash key (segment key, else id).
    key: Vec<String>,
    dist: Vec<Option<DistInfo>>,
    lantern_way: Vec<bool>,
    /// Per entry: streetcar tracks matched along it (street-rails `matchStreetcarRuns`, entry order).
    streetcar: Vec<Vec<TrackRun>>,
    /// Streetcar link wires (`streetcarLinkRanges`), by owner tile.
    links: HashMap<(i32, i32), Vec<Wire>>,
    /// Distribution entries by street name.
    dist_by_name: HashMap<String, Vec<u32>>,
    buildings: Vec<DropBuilding>,
    building_grid: HashMap<(i32, i32), Vec<u32>>,
    input_cache: Mutex<HashMap<(i32, i32), Arc<InputTile>>>,
    node_signal_cache: Mutex<HashMap<u32, Arc<Vec<Prop>>>>,
    tree_cache: Mutex<HashMap<u32, Arc<Vec<Prop>>>>,
    support_cache: Mutex<HashMap<u32, Arc<Supports>>>,
    rest_cache: Mutex<HashMap<u32, Arc<EntryRest>>>,
    node_cache: Mutex<HashMap<u32, Arc<NodePlan>>>,
    dist_raw_cache: Mutex<HashMap<u32, Arc<DistEntry>>>,
    dist_cache: Mutex<HashMap<u32, Arc<DistEntry>>>,
    inputs_cache: Mutex<HashMap<u32, Arc<Inputs>>>,
    input_ns: std::sync::atomic::AtomicU64,
    /// Per entry: its distribution poles and the wires it owns.
    dist_wire_cache: Mutex<HashMap<u32, Arc<(Vec<OverheadPole>, Vec<Wire>)>>>,
    /// Per node: its junction (an index into `junctions`; u32::MAX: not signalised), and each
    /// junction's nodes in the order they are offered its cabinet ([`one_cabinet`]).
    junction_of: Vec<u32>,
    junctions: Vec<Vec<u32>>,
    pub build_ms: f64,
}

/// A building a service drop can land on.
pub struct DropBuilding {
    pub ring: Vec<[f64; 2]>,
    pub height: f64,
    pub levels: f64,
}

impl DropBuilding {
    /// Nearest legal point on each facade. When a shifted crossarm cannot
    /// see that point, also try the middle and the two ends clear of corners.
    fn anchors(&self, from: [f64; 2], alternatives: bool) -> impl Iterator<Item = ([f64; 2], f64)> + '_ {
        self.ring.iter().enumerate().flat_map(move |(i, a)| {
            let c = self.ring[(i + 1) % self.ring.len()];
            let (dx, dz) = (c[0] - a[0], c[1] - a[1]);
            let l2 = dx * dx + dz * dz;
            let l2 = if l2 == 0.0 { 1.0 } else { l2 };
            let len = l2.sqrt();
            let margin = if len > 1.8 { (0.35 / len).min(0.18) } else { 0.0 };
            let near = (((from[0] - a[0]) * dx + (from[1] - a[1]) * dz) / l2).clamp(margin, 1.0 - margin);
            [near, 0.5, margin, 1.0 - margin].into_iter().take(if alternatives { 4 } else { 1 }).map(move |t| {
                let (x, z) = (a[0] + dx * t, a[1] + dz * t);
                ([x, z], (from[0] - x).hypot(from[1] - z))
            })
        })
    }

    /// From the loader's buildings: height as resolved, and the JS record's
    /// `stories` (sf-data.js: a measured storey count, which the native data
    /// does not carry, else `max(1, round(height / 3.2))`).
    pub fn from_city(buildings: &[eo_data::Building]) -> Vec<DropBuilding> {
        buildings.iter().map(Self::from_building).collect()
    }
    pub fn from_building(b: &eo_data::Building) -> DropBuilding {
        let h = b.height as f64;
        DropBuilding { ring: b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect(), height: h, levels: (js_round(h / 3.2) as f64).max(1.0) }
    }
}

const BUILDING_CELL_M: f64 = 64.0;
const DROP_INSET_M: f64 = 0.28;

fn cached<K: std::hash::Hash + Eq + Copy, V>(m: &Mutex<HashMap<K, Arc<V>>>, k: K, cap: usize, f: impl FnOnce() -> V) -> Arc<V> {
    if let Some(v) = m.lock().unwrap().get(&k) {
        return v.clone();
    }
    let v = Arc::new(f());
    let mut c = m.lock().unwrap();
    if c.len() > cap {
        c.clear();
    }
    c.entry(k).or_insert(v).clone()
}

/// The signalised junctions: the signalised nodes joined by entries shorter than
/// [`JUNCTION_LINK_M`] (both ends signalised) as one, each junction's nodes ordered by the
/// highest street class they meet, then the most approaches, then index. Returns per node its
/// junction (u32::MAX: not signalised) and the junctions.
pub fn junctions(w: &PropsWorld) -> (Vec<u32>, Vec<Vec<u32>>) {
    let plan = &w.street.plan;
    let n = plan.nodes.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for e in &plan.entries {
        if let (Some((a, _)), Some((b, _))) = (e.approach_start, e.approach_end) {
            if a != b && plan.nodes[a].signalised() && plan.nodes[b].signalised() && e.length < JUNCTION_LINK_M {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut of = vec![u32::MAX; n];
    let mut out: Vec<Vec<u32>> = vec![];
    let mut root_of: HashMap<usize, u32> = HashMap::new();
    for i in 0..n {
        if !plan.nodes[i].signalised() {
            continue;
        }
        let r = find(&mut parent, i);
        let j = *root_of.entry(r).or_insert_with(|| {
            out.push(vec![]);
            out.len() as u32 - 1
        });
        of[i] = j;
        out[j as usize].push(i as u32);
    }
    for j in &mut out {
        j.sort_by(|&a, &b| {
            let (na, nb) = (&plan.nodes[a as usize], &plan.nodes[b as usize]);
            nb.max_class_rank.cmp(&na.max_class_rank).then(nb.approaches.len().cmp(&na.approaches.len())).then(a.cmp(&b))
        });
    }
    (of, out)
}

fn street_way_id(street_id: Option<&str>) -> Option<u64> {
    let s = street_id?.strip_prefix("sf-street-")?;
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

// BE Chinatown describes the building-to-building strings on Grant Avenue from
// Bush to Broadway, including the 2017 installation and the 2023 additions.
// https://bechinatown.weebly.com/be-grant-avenue.html
// The export covers Sacramento to Jackson. Add only the other blocks where
// Walker Adventures SF's May 2026 walk shows overhead rows (00:44, 05:55, 06:19)
// https://www.youtube.com/watch?v=PMBxAYyQLdU . Use the OSM ways in
// street-city.json.gz. One set keeps a single placement pass per entry.
// Stations remain estimates from the existing street-light spacing and span model.
fn lantern_ways(tables: &Value, chinatown: bool) -> HashSet<u64> {
    let mut ways: HashSet<u64> = tables["lanternWays"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
    if chinatown {
        ways.extend([
            1041351160, 1041351161, // Bush to Pine
            91181758,               // California to Sacramento
        ]);
    }
    ways
}

#[test]
fn chinatown_lanterns_add_only_observed_grant_blocks() -> Result<()> {
    let js = OverheadJs::load()?;
    let off = lantern_ways(&js.tables, false);
    let on = lantern_ways(&js.tables, true);
    let city = eo_street::StreetCity::load_with(None)?;
    let grant: Vec<_> = city.segments.iter().filter(|s| s.street_name == "Grant Avenue").collect();
    // Use the actual intersections, including ways split into several segments.
    let crossing_z = |name: &str| {
        city.segments.iter().filter(|s| s.street_name == name)
            .flat_map(|s| &s.points).find(|p| grant.iter().any(|g| g.points.contains(p)))
            .unwrap_or_else(|| panic!("Grant does not meet {name}"))[1]
    };
    let gateway = crossing_z("Pine Street")..crossing_z("Bush Street");
    let cafe = crossing_z("Sacramento Street")..crossing_z("California Street");
    let mut added = HashSet::new();
    for segment in grant {
        let way = street_way_id(segment.street_id.as_deref()).unwrap();
        let z = (segment.points[0][1] + segment.points.last().unwrap()[1]) / 2.0;
        if gateway.contains(&z) || cafe.contains(&z) {
            added.insert(way);
        }
    }
    assert_eq!(added.len(), 3);
    assert!(off.is_disjoint(&added));
    assert_eq!(on, off.union(&added).copied().collect(), "other blocks must be unchanged");
    Ok(())
}

impl Overhead {
    pub fn new(w: &PropsWorld, js: Arc<OverheadJs>, std: OverheadStandards, buildings: Vec<DropBuilding>) -> Self {
        let t0 = std::time::Instant::now();
        let h = H::new(&js);
        let plan = &w.street.plan;
        let segs = &w.street.city.segments;
        let tables = &js.tables;
        let wire_yes: HashSet<u64> = tables["trolleyWireYes"].as_array().unwrap().iter().filter_map(|v| v.as_u64()).collect();
        let mut dist_ways: HashMap<u64, u64> = HashMap::new();
        let dw = tables["distributionWays"].as_array().unwrap();
        for i in (0..dw.len().saturating_sub(1)).step_by(2) {
            dist_ways.insert(dw[i].as_u64().unwrap(), dw[i + 1].as_u64().unwrap());
        }
        let lantern_ways = lantern_ways(tables, chinatown());
        let overlays: Vec<Overlay> = serde_json::from_value(tables["observed"].clone()).unwrap_or_default();
        let n = plan.entries.len();
        let mut src = Vec::with_capacity(n);
        let mut key = Vec::with_capacity(n);
        let mut wired = Vec::with_capacity(n);
        let mut overlay = Vec::with_capacity(n);
        let mut dist = Vec::with_capacity(n);
        let mut lantern_way = Vec::with_capacity(n);
        for e in &plan.entries {
            let si = e.pieces.iter().copied().find(|&p| segs[p].id == e.id).unwrap_or(e.road);
            let s = &segs[si];
            src.push(si);
            key.push(s.key.clone().unwrap_or_else(|| e.id.clone()));
            let sid = s.street_id.as_deref();
            let ov = sid.and_then(|id| overlays.iter().position(|o| o.street_ids.iter().any(|x| x == id)));
            overlay.push(ov);
            let way = street_way_id(sid);
            wired.push(way.map(|id| ov.is_some_and(|o| overlays[o].trolley_wire) || wire_yes.contains(&id)));
            dist.push(way.and_then(|id| dist_ways.get(&id)).map(|&code| DistInfo {
                compass: match code & 7 {
                    1 => 'N',
                    2 => 'S',
                    3 => 'E',
                    4 => 'W',
                    5 => 'B',
                    _ => '?',
                },
                mapped: code & 8 != 0,
            }));
            lantern_way.push(way.is_some_and(|id| lantern_ways.contains(&id)));
            // (a structure's leg into a junction, eo-street joins, is not drawn: no wires on it.)
            if e.structure_leg.is_some() {
                *wired.last_mut().unwrap() = None;
                *dist.last_mut().unwrap() = None;
                *lantern_way.last_mut().unwrap() = false;
            }
        }
        let mut o = Self {
            js: js.clone(),
            std,
            h,
            wired,
            overlay,
            overlays,
            src,
            key,
            dist,
            lantern_way,
            streetcar: vec![],
            links: HashMap::new(),
            dist_by_name: HashMap::new(),
            buildings,
            building_grid: HashMap::new(),
            input_cache: Mutex::new(HashMap::new()),
            node_signal_cache: Mutex::new(HashMap::new()),
            tree_cache: Mutex::new(HashMap::new()),
            support_cache: Mutex::new(HashMap::new()),
            rest_cache: Mutex::new(HashMap::new()),
            node_cache: Mutex::new(HashMap::new()),
            dist_raw_cache: Mutex::new(HashMap::new()),
            dist_cache: Mutex::new(HashMap::new()),
            inputs_cache: Mutex::new(HashMap::new()),
            input_ns: std::sync::atomic::AtomicU64::new(0),
            dist_wire_cache: Mutex::new(HashMap::new()),
            junction_of: vec![],
            junctions: vec![],
            build_ms: 0.0,
        };
        (o.junction_of, o.junctions) = junctions(w);
        let (runs, links) = build_streetcar(&o.h, &o.js, w);
        o.streetcar = runs;
        o.links = links;
        o.build_distribution_gate(w);
        for (bi, b) in o.buildings.iter().enumerate() {
            if let Some(p) = b.ring.first() {
                o.building_grid.entry(((p[0] / BUILDING_CELL_M).floor() as i32, (p[1] / BUILDING_CELL_M).floor() as i32)).or_default().push(bi as u32);
            }
        }
        o.build_ms = t0.elapsed().as_secs_f64() * 1e3;
        o
    }

    fn street_name<'a>(&self, w: &'a PropsWorld, ei: usize) -> &'a str {
        &w.street.city.segments[self.src[ei]].street_name
    }

    /// The street key of an entry's run (`segment.id` in the JS hashes).
    pub fn entry_key(&self, ei: usize) -> &str {
        &self.key[ei]
    }

    // ---- distribution gate (`opensOntoUnderground`) ------------------------
    // (streetcar: `build_streetcar` below)
}

// ---- streetcar (street-rails.js) ------------------------------------------

#[rustfmt::skip]
fn build_streetcar(h: &H, js: &OverheadJs, w: &PropsWorld) -> (Vec<Vec<TrackRun>>, HashMap<(i32, i32), Vec<Wire>>) {
        let sc = &js.tables["streetcar"];
        let arr = |k: &str| -> Vec<f64> { sc[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect() };
        let (xs, zs, txs, tzs, track_of) = (arr("xs"), arr("zs"), arr("txs"), arr("tzs"), arr("trackOf"));
        let ranges: Vec<(f64, usize, usize)> = sc["ranges"].as_array().unwrap().iter().map(|r| (r[0].as_f64().unwrap(), r[1].as_u64().unwrap() as usize, r[2].as_u64().unwrap() as usize)).collect();
        let cell = h.sc_grid_cell;
        let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for i in 0..xs.len() {
            cells.entry(((xs[i] / cell).floor() as i64, (zs[i] / cell).floor() as i64)).or_default().push(i as u32);
        }
        let near = |x: f64, z: f64, r: f64, f: &mut dyn FnMut(usize)| {
            for gz in ((z - r) / cell).floor() as i64..=((z + r) / cell).floor() as i64 {
                for gx in ((x - r) / cell).floor() as i64..=((x + r) / cell).floor() as i64 {
                    if let Some(l) = cells.get(&(gx, gz)) {
                        for &i in l {
                            f(i as usize);
                        }
                    }
                }
            }
        };
        const COARSE_M: f64 = 64.0;
        let coarse: HashSet<(i64, i64)> = (0..xs.len()).map(|i| ((xs[i] / COARSE_M).floor() as i64, (zs[i] / COARSE_M).floor() as i64)).collect();
        let mut covered = vec![0u8; xs.len()];
        let mut runs_of: Vec<Vec<TrackRun>> = Vec::with_capacity(w.street.plan.entries.len());
        for e in &w.street.plan.entries {
            let mut out = vec![];
            let ok = e.points.len() >= 2 && e.cum.len() == e.points.len() && e.structure_leg.is_none();
            let total = if ok { e.cum[e.cum.len() - 1] } else { 0.0 };
            let run_start = total.min(e.trim_start.max(0.0));
            let run_end = run_start.max(total - e.trim_end.max(0.0));
            let run = run_end - run_start;
            if !ok || run < h.min_run {
                runs_of.push(out);
                continue;
            }
            // `matchStreetcarRuns`.
            let half = if e.half > 0.0 { e.half.max(0.8) } else { 3.2 };
            let reach = half + h.sc_match_reach;
            let stations = 2usize.max((run / h.sc_match_step).ceil() as usize + 1);
            // Quick reject: no track sample in a 64 m cell the run passes.
            let mut any = false;
            'probe: for i in 0..e.points.len() - 1 {
                let (a, b) = (e.points[i], e.points[i + 1]);
                let n = 1 + ((b[0] - a[0]).hypot(b[1] - a[1]) / 32.0).ceil() as usize;
                for k in 0..=n {
                    let t = k as f64 / n as f64;
                    let (x, z) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
                    let c = ((x / COARSE_M).floor() as i64, (z / COARSE_M).floor() as i64);
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            if coarse.contains(&(c.0 + dx, c.1 + dz)) {
                                any = true;
                                break 'probe;
                            }
                        }
                    }
                }
            }
            if !any {
                runs_of.push(out);
                continue;
            }
            // track -> (laterals, first, last), in first-hit order.
            let mut hits: Vec<(f64, Vec<f64>, usize, usize)> = vec![];
            for k in 0..stations {
                let (px, pz, tx, tz) = sample_along(&e.points, &e.cum, run_start + run * k as f64 / (stations - 1) as f64);
                let mut best: Vec<(f64, f64, f64, usize)> = vec![]; // (id, along, lateral, i)
                near(px, pz, reach + h.sc_sample_step, &mut |i| {
                    let dot = tx * txs[i] + tz * tzs[i];
                    if dot.abs() < h.sc_match_min_dot {
                        return;
                    }
                    let (ex, ez) = (xs[i] - px, zs[i] - pz);
                    let along = ex * tx + ez * tz;
                    if along.abs() > h.sc_sample_step {
                        return;
                    }
                    let lateral = ex * -tz + ez * tx;
                    if lateral.abs() > reach {
                        return;
                    }
                    let id = track_of[i];
                    match best.iter_mut().find(|b| b.0 == id) {
                        Some(b) => {
                            if along.abs() < b.1.abs() {
                                *b = (id, along, lateral, i);
                            }
                        }
                        None => best.push((id, along, lateral, i)),
                    }
                });
                for b in best {
                    match hits.iter_mut().find(|x| x.0 == b.0) {
                        Some(x) => {
                            x.1.push(b.2);
                            x.2 = x.2.min(b.3);
                            x.3 = x.3.max(b.3);
                        }
                        None => hits.push((b.0, vec![b.2], b.3, b.3)),
                    }
                }
            }
            let mut runs: Vec<(f64, f64, f64, usize, usize)> = vec![]; // (id, lane, share, first, last)
            for (id, lats, first, last) in hits {
                let share = lats.len() as f64 / stations as f64;
                if share < h.sc_match_min_share {
                    continue;
                }
                let held: f64 = (first..=last).map(|i| covered[i] as f64).sum();
                if held > h.sc_held_share_max * (last - first + 1) as f64 {
                    continue;
                }
                let mut sorted = lats.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                runs.push((id, sorted[sorted.len() / 2], share, first, last));
            }
            runs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap().then(a.0.partial_cmp(&b.0).unwrap()));
            let mut kept: Vec<(f64, f64, f64, usize, usize)> = vec![];
            for r in runs {
                if !kept.iter().any(|k| (k.1 - r.1).abs() < h.sc_same_lane) {
                    kept.push(r);
                }
            }
            kept.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            for r in &kept {
                for c in covered.iter_mut().take(r.4 + 1).skip(r.3) {
                    *c = 1;
                }
                out.push(TrackRun { track: r.0, lane: r.1 });
            }
            runs_of.push(out);
        }
        // `streetcarLinkRanges` over the whole city.
        let join_m = 2.5;
        let held_near = |i: usize| {
            let mut held = false;
            near(xs[i], zs[i], join_m, &mut |j| {
                if !held && covered[j] != 0 && (xs[j] - xs[i]).hypot(zs[j] - zs[i]) <= join_m {
                    held = true;
                }
            });
            held
        };
        let radius = js.wire_radius(WireKind::Contact);
        let mut links: HashMap<(i32, i32), Vec<Wire>> = HashMap::new();
        for &(_, first, last) in &ranges {
            let mut i = first;
            while i <= last {
                if covered[i] != 0 {
                    i += 1;
                    continue;
                }
                let mut j = i;
                while j < last && covered[j + 1] == 0 {
                    j += 1;
                }
                let length = (j - i + 2) as f64 * h.sc_sample_step;
                let start_held = i > first || held_near(i);
                let end_held = j < last || held_near(j);
                if length <= h.sc_link_max && start_held && end_held {
                    let (from, to) = (if i > first { i - 1 } else { i }, if j < last { j + 1 } else { j });
                    if to > from {
                        let points: Vec<[f32; 3]> = (from..=to).map(|k| f3(xs[k], road_datum(w, xs[k], zs[k]) + h.contact_height, zs[k])).collect();
                        let wire = Wire { kind: WireKind::Contact, system: WireSystem::Streetcar, points, radius_m: radius };
                        links.entry(owner_of(&wire)).or_default().push(wire);
                    }
                }
                i = j + 1;
            }
        }
        (runs_of, links)
}

/// The JS `roadDatumAt`: terrain + `roadLift`.
fn road_datum(w: &PropsWorld, x: f64, z: f64) -> f64 {
    w.street.terrain.ground(x, z) + w.street.o.road_lift
}

impl Overhead {
    fn build_distribution_gate(&mut self, w: &PropsWorld) {
        let entries = &w.street.plan.entries;
        let end_key = |name: &str, p: [f64; 2]| format!("{}|{}|{}", name, js_round(p[0]), js_round(p[1]));
        let mut underground: HashMap<String, Vec<u32>> = HashMap::new();
        let mut strung: HashMap<String, Vec<u32>> = HashMap::new();
        let ends = |ei: usize| -> [String; 2] {
            let e = &entries[ei];
            let name = self.street_name(w, ei);
            [end_key(name, e.points[0]), end_key(name, e.points[e.points.len() - 1])]
        };
        for (ei, e) in entries.iter().enumerate() {
            if self.street_name(w, ei).is_empty() || e.points.len() < 2 || e.structure_leg.is_some() {
                continue;
            }
            let into = if self.dist[ei].is_some() { &mut strung } else { &mut underground };
            for k in ends(ei) {
                into.entry(k).or_default().push(ei as u32);
            }
        }
        let mut gated = vec![];
        for ei in 0..entries.len() {
            let Some(d) = &self.dist[ei] else { continue };
            if d.mapped || self.street_name(w, ei).is_empty() || entries[ei].points.len() < 2 {
                continue;
            }
            let mut queue: std::collections::VecDeque<String> = ends(ei).into_iter().filter(|k| underground.contains_key(k)).collect();
            if queue.is_empty() {
                continue;
            }
            let mut visited: HashSet<u32> = HashSet::new();
            let mut opens = true;
            'bfs: while let Some(k) = queue.pop_front() {
                for &gap in underground.get(&k).map(|v| v.as_slice()).unwrap_or(&[]) {
                    if !visited.insert(gap) {
                        continue;
                    }
                    for far in ends(gap as usize) {
                        if far == k {
                            continue;
                        }
                        if strung.get(&far).is_some_and(|v| v.iter().any(|&o| o != ei as u32)) {
                            opens = false;
                            break 'bfs;
                        }
                        if underground.contains_key(&far) {
                            queue.push_back(far);
                        }
                    }
                }
            }
            if opens {
                gated.push(ei);
            }
        }
        for ei in gated {
            self.dist[ei] = None;
        }
        for ei in 0..entries.len() {
            if self.dist[ei].is_some() {
                let name = self.street_name(w, ei).to_string();
                self.dist_by_name.entry(name).or_default().push(ei as u32);
            }
        }
    }

    // ---- datums -------------------------------------------------------------

    fn road_datum(&self, w: &PropsWorld, x: f64, z: f64) -> f64 {
        w.street.terrain.ground(x, z) + w.street.o.road_lift
    }

    fn footway(&self, w: &PropsWorld, x: f64, z: f64) -> f64 {
        w.ground(x, z)
    }

    // ---- inputs -------------------------------------------------------------

    fn node_signals(&self, w: &PropsWorld, ni: u32) -> Arc<Vec<Prop>> {
        cached(&self.node_signal_cache, ni, 8192, || {
            let mut v = vec![];
            crate::signals::plan_node(w, ni as usize, &mut v);
            v
        })
    }

    fn entry_trees(&self, w: &PropsWorld, ei: u32) -> Arc<Vec<Prop>> {
        cached(&self.tree_cache, ei, 8192, || crate::trees::plan_entry(w, ei as usize))
    }

    fn input_tile(&self, w: &PropsWorld, key: (i32, i32)) -> Arc<InputTile> {
        cached(&self.input_cache, key, 4096, || {
            let t0 = std::time::Instant::now();
            let t = self.plan_input_tile(w, key);
            self.input_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t
        })
    }

    /// Nanoseconds spent planning the inputs (signals, SFMTA posts, surveyed trees) so far.
    pub fn input_ns(&self) -> u64 {
        self.input_ns.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn plan_input_tile(&self, w: &PropsWorld, key: (i32, i32)) -> InputTile {
        {
            let mut t = InputTile::default();
            let inside = |x: f64, z: f64| eo_street::tile_key(x, z) == key;
            let radius = |k: &str| self.js.consts["furnitureRadius"][k].as_f64().unwrap_or(f64::NAN);
            let (tree_r, palm_r, sign_r) = (radius("tree"), radius("palm"), radius("signPole"));
            let clearance = |r: f64| if r.is_finite() { r + 0.55 } else { self.js.h("signPropClearanceM") };
            let mut nodes: Vec<u32> = vec![];
            let mut entries: Vec<u32> = vec![];
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(tr) = w.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                        nodes.extend(tr.nodes.iter().copied().filter(|&ni| w.street.plan.nodes[ni as usize].signalised()));
                        if dx == 0 && dz == 0 {
                            entries.extend(tr.spans.iter().map(|s| s.0));
                        }
                    }
                }
            }
            nodes.sort_unstable();
            nodes.dedup();
            entries.sort_unstable();
            entries.dedup();
            for ni in nodes {
                for p in self.node_signals(w, ni).iter() {
                    if !inside(p.pos[0], p.pos[2]) {
                        continue;
                    }
                    match p.model {
                        Model::SignalPole => t.signal.push(SignalPoleIn { x: p.pos[0], z: p.pos[2], h: p.scale[1] as f64 }),
                        // `drawnSignalHardware`: the head body band and radius, the arm along its local +X.
                        Model::SignalHead => t.hardware.push(HwIn { a: [p.pos[0], p.pos[2]], b: [p.pos[0], p.pos[2]], y0: p.pos[1] - 0.68, y1: p.pos[1] + 0.70, radius: 0.36 }),
                        Model::MastArm => {
                            let l = p.scale[0] as f64;
                            // a rising arm (`signals::ArmClass`, `--no-arm-rise` off) reaches its rise higher at its end
                            let rise = (p.variant as usize).checked_sub(1).and_then(|c| w.std.signal_arms.get(c)).map_or(0.0, |c| c.rise);
                            if l > 0.1 {
                                t.hardware.push(HwIn { a: [p.pos[0], p.pos[2]], b: [p.pos[0] + p.yaw.cos() * l, p.pos[2] - p.yaw.sin() * l], y0: p.pos[1] - 0.12, y1: p.pos[1] + rise + 0.12, radius: 0.1 });
                            }
                        }
                        _ => {}
                    }
                }
            }
            for ei in entries {
                for p in self.entry_trees(w, ei).iter() {
                    if !inside(p.pos[0], p.pos[2]) {
                        continue;
                    }
                    let r = if p.model == Model::Palm { palm_r } else { tree_r };
                    t.drawn.push(DrawnIn { x: p.pos[0], z: p.pos[2], radius: r, clearance: clearance(r), tree: true });
                }
            }
            for p in crate::signs::plan_tile(w, key) {
                if p.model != Model::SignPost {
                    continue;
                }
                // A drawn sign post reserves most of a pitch (`drawnFurnitureFootprints`).
                let c = clearance(sign_r).max(self.h.sign_pitch[0] * 0.3);
                t.drawn.push(DrawnIn { x: p.pos[0], z: p.pos[2], radius: sign_r, clearance: c, tree: false });
            }
            t
        }
    }

    fn inputs_box(&self, w: &PropsWorld, min: [f64; 2], max: [f64; 2]) -> Inputs {
        let (a, b) = (eo_street::tile_key(min[0], min[1]), eo_street::tile_key(max[0], max[1]));
        let keys: Vec<(i32, i32)> = (a.1..=b.1).flat_map(|tz| (a.0..=b.0).map(move |tx| (tx, tz))).collect();
        self.inputs_keys(w, &keys)
    }

    fn inputs_keys(&self, w: &PropsWorld, keys: &[(i32, i32)]) -> Inputs {
        let mut out = Inputs::default();
        {
            for &(tx, tz) in keys {
                let t = self.input_tile(w, (tx, tz));
                for p in &t.signal {
                    out.signal_grid.push(out.signal.len(), p.x, p.z);
                    out.signal.push(*p);
                }
                for p in &t.drawn {
                    out.drawn_grid.push(out.drawn.len(), p.x, p.z);
                    out.drawn.push(*p);
                }
                out.hardware.extend(t.hardware.iter().copied());
            }
        }
        out
    }

    fn entry_inputs(&self, w: &PropsWorld, ei: usize) -> Arc<Inputs> {
        cached(&self.inputs_cache, ei as u32, 8192, || {
            // The input tiles along the run (not its bounding box: a long diagonal run's box is most of a district).
            let e = &w.street.plan.entries[ei];
            let m = e.half + e.walks[0].max(e.walks[1]) + 12.0;
            let mut keys: Vec<(i32, i32)> = vec![];
            for i in 0..e.points.len().saturating_sub(1) {
                let (a, b) = (e.points[i], e.points[i + 1]);
                let n = 1 + ((b[0] - a[0]).hypot(b[1] - a[1]) / 16.0).ceil() as usize;
                for k in 0..=n {
                    let t = k as f64 / n as f64;
                    let (x, z) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
                    let (lo, hi) = (eo_street::tile_key(x - m, z - m), eo_street::tile_key(x + m, z + m));
                    for tz in lo.1..=hi.1 {
                        for tx in lo.0..=hi.0 {
                            keys.push((tx, tz));
                        }
                    }
                }
            }
            keys.sort_unstable();
            keys.dedup();
            self.inputs_keys(w, &keys)
        })
    }

    // ---- wiring rules -----------------------------------------------------

    fn approach_wired(&self, w: &PropsWorld, ni: usize, ai: usize) -> Option<bool> {
        self.wired[w.street.plan.nodes[ni].approaches[ai].entry]
    }

    fn approach_strung(&self, w: &PropsWorld, ni: usize, ai: usize) -> bool {
        let app = &w.street.plan.nodes[ni].approaches[ai];
        match self.wired[app.entry] {
            None => app.class_rank >= self.h.min_class_rank,
            Some(b) => b,
        }
    }

    /// `holdsJunctionSpan(node)` (the webbing rule of section 2 as well).
    fn node_webbed(&self, w: &PropsWorld, ni: usize) -> bool {
        let n = &w.street.plan.nodes[ni];
        if n.approaches.len() < 3 {
            return false;
        }
        let strung = (0..n.approaches.len()).filter(|&a| self.approach_strung(w, ni, a)).count();
        let any_source = (0..n.approaches.len()).any(|a| self.approach_wired(w, ni, a).is_some());
        strung >= if any_source { 1 } else { 2 }
    }

    // ---- section 1 / 1b: contact wires and their supports -------------------

    fn supports(&self, w: &PropsWorld, ei: u32) -> Arc<Supports> {
        cached(&self.support_cache, ei, 16384, || self.plan_supports(w, ei as usize))
    }

    /// The district lights of one ribbon that stand on a trolley support pole's
    /// spot instead of beside it, so one standard is the lamp and holds the
    /// wires. SF Better Streets Plan, Utilities, Consolidation: "Street
    /// lighting, traffic signal, and MUNI catenary poles should share poles
    /// wherever possible" (https://sfbetterstreets.org/design-guidelines/utilities/); SF Public Works mounts luminaires on trolley poles
    /// (the trolley-pole mounts of `streetlight-sf-residential-pole`). A lamp
    /// takes the nearest free support pole on its own side of the pole's ribbon
    /// (this one's, or a neighbour's at a shared node or plain joint, claimed in
    /// ribbon order) within the lamp walk's own nudge reach (`floor(spacing /
    /// 3)`, as far as `placeStreetLights` already moves a lamp off its station), when the lamp
    /// standard stands taller than every wire seat on the pole and the spot
    /// keeps the lamp kind's gap (`STREET_FURNITURE_KINDS[].gap`, the walk's
    /// least spacing of two of a kind) from every other street light.
    pub fn lamp_moves(&self, w: &PropsWorld, ei: u32) -> Arc<Vec<LampMove>> {
        cached(&w.lamp_moves, ei, 16384, || self.plan_lamp_moves(w, ei as usize)) // (per world: the items are its furniture's)
    }

    fn plan_lamp_moves(&self, w: &PropsWorld, ei: usize) -> Vec<LampMove> {
        let f = w.furniture();
        let Some(spacing) = f.lamp_spacing(w, ei) else { return vec![] };
        let reach = (spacing / 3.0).floor();
        // The poles a lamp of this ribbon may take: its own, then each lower-numbered
        // neighbour's that the neighbour's lamps (and those of its other neighbours numbered
        // below this ribbon) have not taken. A pole is claimed in ribbon order, never twice.
        let mut cands: Vec<Cand> = vec![];
        self.lamp_cands(w, ei, &HashSet::new(), &mut cands);
        for c in self.lamp_neighbours(w, ei).into_iter().filter(|&c| c < ei) {
            let mut claimed: HashSet<usize> = HashSet::new();
            for x in std::iter::once(c).chain(self.lamp_neighbours(w, c).into_iter().filter(|&x| x > c && x < ei)) {
                claimed.extend(self.lamp_moves(w, x as u32).iter().filter(|m| m.pole_entry as usize == c).map(|m| m.pole));
            }
            self.lamp_cands(w, c, &claimed, &mut cands);
        }
        if cands.is_empty() {
            return vec![];
        }
        // Every street light near the poles, where the walks stood them.
        let mut near: Vec<u32> = vec![];
        for p in &cands {
            let key = eo_street::tile_key(p.pos[0], p.pos[2]);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(t) = w.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                        near.extend(t.spans.iter().map(|s| s.0));
                    }
                }
            }
        }
        near.sort_unstable();
        near.dedup();
        let mut lights: Vec<(u32, usize, [f64; 2])> = vec![];
        for &o in &near {
            let items = f.entry(w, o as usize);
            lights.extend(items.items.iter().enumerate().filter(|(_, it)| f.is_street_light(it.kind)).map(|(ii, it)| (o, ii, [it.x, it.z])));
        }
        let fe = f.entry(w, ei);
        let mut taken = vec![false; cands.len()];
        let mut out = vec![];
        for (ii, it) in fe.items.iter().enumerate() {
            if it.entry != ei as u32 || !f.is_street_light(it.kind) {
                continue;
            }
            let tall = f.kinds[it.kind as usize].height * it.height_scale;
            let gap = f.kinds[it.kind as usize].gap;
            let mut best: Option<(f64, usize)> = None;
            for (ci, c) in cands.iter().enumerate() {
                if taken[ci] || c.seat > c.pos[1] + tall - SEAT_UNDER_TOP_M {
                    continue;
                }
                let d = (c.pos[0] - it.x).hypot(c.pos[2] - it.z);
                if d > reach || best.is_some_and(|b| d >= b.0) {
                    continue;
                }
                // the lamp on the pole's side of the pole's own ribbon.
                let side = if c.entry == ei { it.side as f64 } else { crate::project(&w.street.plan.entries[c.entry], it.x, it.z).map(|r| r.2.signum()).unwrap_or(0.0) };
                if side != c.side {
                    continue;
                }
                if lights.iter().any(|&(o, oi, q)| !(o as usize == ei && oi == ii) && (q[0] - c.pos[0]).hypot(q[1] - c.pos[2]) < gap) {
                    continue;
                }
                best = Some((d, ci));
            }
            if let Some((_, ci)) = best {
                taken[ci] = true;
                let c = &cands[ci];
                out.push(LampMove { item: ii, pole_entry: c.entry as u32, pole: c.pole, to: c.pos });
            }
        }
        out
    }

    /// One ribbon's support poles as lamp standards to be: each pole's side of
    /// the ribbon and its highest wire seat (the span and bracket ends at its shaft).
    fn lamp_cands(&self, w: &PropsWorld, ei: usize, claimed: &HashSet<usize>, out: &mut Vec<Cand>) {
        let sup = self.supports(w, ei as u32);
        let e = &w.street.plan.entries[ei];
        for (pi, p) in sup.poles.iter().enumerate() {
            if claimed.contains(&pi) {
                continue;
            }
            let side = crate::project(e, p.pos[0], p.pos[2]).map(|r| r.2.signum()).unwrap_or(0.0);
            let seat = sup
                .wires
                .iter()
                .flat_map(|wr| [wr.points[0], wr.points[wr.points.len() - 1]])
                .filter(|q| (q[0] as f64 - p.pos[0]).hypot(q[2] as f64 - p.pos[2]) < SEAT_REACH_M)
                .map(|q| q[1] as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            out.push(Cand { entry: ei, pole: pi, pos: p.pos, side, seat });
        }
    }

    /// The ribbons a lamp may cross to a neighbour's pole from: those meeting this one at an
    /// end node, and those continuing it through a plain joint.
    fn lamp_neighbours(&self, w: &PropsWorld, ei: usize) -> Vec<usize> {
        let e = &w.street.plan.entries[ei];
        let mut v: Vec<usize> = continuations(w, ei).into_iter().flatten().collect();
        for (ni, _) in [e.approach_start, e.approach_end].into_iter().flatten() {
            v.extend(w.street.plan.nodes[ni].approaches.iter().map(|a| a.entry).filter(|&a| a != ei));
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    fn plan_supports(&self, w: &PropsWorld, ei: usize) -> Supports {
        let h = &self.h;
        let mut out = Supports { contact: vec![], poles: vec![], wires: vec![], signs: vec![] };
        let e = &w.street.plan.entries[ei];
        if e.points.len() < 2 || e.cum.len() != e.points.len() {
            return out;
        }
        let wired = self.wired[ei];
        let trolley = match wired {
            Some(false) => false,
            None => e.class_rank >= h.min_class_rank,
            Some(true) => true,
        };
        let total = e.cum[e.cum.len() - 1];
        let run_start = total.min(e.trim_start.max(0.0));
        let run_end = run_start.max(total - e.trim_end.max(0.0));
        let run = run_end - run_start;
        if run < h.min_run {
            return out;
        }
        let half = if e.half > 0.0 { e.half.max(0.8) } else { 3.2 };
        let pair = [-h.pair_half_gap, h.pair_half_gap];
        // (lane, offsets, streetcar)
        let mut runs: Vec<(f64, Vec<f64>, bool)> = vec![];
        if trolley {
            let lanes: Vec<f64> = if e.oneway { vec![0.0] } else { vec![-half * 0.5, half * 0.5] };
            for l in lanes {
                runs.push((l, pair.to_vec(), false));
            }
            if let Some(ov) = self.overlay[ei]
                && e.oneway
                && !self.overlays[ov].extra_contact_lanes.is_empty()
            {
                let mid = e.frame((run_start + run_end) / 2.0, true);
                let side = observed_side_n(&self.overlays[ov], mid.nx, mid.nz);
                for &u in &self.overlays[ov].extra_contact_lanes {
                    runs.push((u * side, pair.to_vec(), false));
                }
            }
        }
        for t in &self.streetcar[ei] {
            let _ = t.track;
            if runs.iter().any(|r| r.1.iter().any(|o| (r.0 + o - t.lane).abs() < h.sc_trolley_share)) {
                continue;
            }
            runs.push((t.lane, vec![0.0], true));
        }
        if runs.is_empty() {
            return out;
        }
        // At a plain joint (one street's pieces meeting end to end, no junction node) both
        // pieces would stand an end station on the same spot: the lower-numbered piece's holds
        // the wires there, and this one stands none when that piece has a support pole within
        // half a span of the joint.
        let mut joint_held = [false, false];
        for (end, c) in if joint_dedupe() { continuations(w, ei) } else { [None, None] }.into_iter().enumerate() {
            let Some(c) = c.filter(|&c| c < ei) else { continue };
            let p = if end == 0 { e.points[0] } else { e.points[e.points.len() - 1] };
            joint_held[end] = self.supports(w, c as u32).poles.iter().any(|q| (q.pos[0] - p[0]).hypot(q.pos[2] - p[1]) < h.support_spacing / 2.0);
        }
        let spans = 1usize.max((run / h.support_spacing).round() as usize);
        let span_length = run / spans as f64;
        let steps = 2usize.max((run / h.sample_step).ceil() as usize);
        let inputs = self.entry_inputs(w, ei);
        // `segmentHardware`.
        let reach = 6.0f64.max(if e.half > 0.0 { e.half } else { 3.2 } * 2.0 + 4.0);
        let obstacles: Vec<[f64; 6]> = inputs
            .hardware
            .iter()
            .filter_map(|it| {
                let a = project_to_segment(&e.points, &e.cum, it.a[0], it.a[1]);
                let b = if it.b == it.a { a } else { project_to_segment(&e.points, &e.cum, it.b[0], it.b[1]) };
                if a.2.min(b.2) > reach {
                    return None;
                }
                let r = it.radius;
                Some([a.0.min(b.0) - r, a.0.max(b.0) + r, a.1.min(b.1) - r, a.1.max(b.1) + r, it.y0, it.y1])
            })
            .collect();
        let contact_r = self.js.wire_radius(WireKind::Contact);
        // Span boundaries in sample indices: each contact wire is cut per support span.
        let cuts: Vec<usize> = (0..=spans).map(|j| ((j * steps) as f64 / spans as f64).round() as usize).collect();
        for (lane, offsets, streetcar) in &runs {
            let mut adjust: Vec<(f64, f64)> = vec![];
            if !obstacles.is_empty() {
                for k in 0..=steps {
                    let station = run_start + run * k as f64 / steps as f64;
                    let (px, pz, tx, tz) = sample_along(&e.points, &e.cum, station);
                    let (x, z) = (px - tz * lane, pz + tx * lane);
                    let sag = h.support_sag * sag_fraction(station, run_start, span_length);
                    let y = self.road_datum(w, x, z) + h.contact_height - sag;
                    adjust.push(self.hardware_avoidance(&obstacles, station, *lane, y, h.hardware_clear + if offsets.len() > 1 { h.pair_half_gap } else { 0.0 }));
                }
            }
            for &offset in offsets {
                let mut pts: Vec<[f32; 3]> = Vec::with_capacity(steps + 1);
                for k in 0..=steps {
                    let station = run_start + run * k as f64 / steps as f64;
                    let (px, pz, tx, tz) = sample_along(&e.points, &e.cum, station);
                    let a = adjust.get(k).copied().unwrap_or((0.0, 0.0));
                    let lateral = lane + offset + a.0;
                    let (x, z) = (px - tz * lateral, pz + tx * lateral);
                    let sag = h.support_sag * sag_fraction(station, run_start, span_length);
                    pts.push(f3(x, self.road_datum(w, x, z) + h.contact_height - sag - a.1, z));
                }
                for j in 0..spans {
                    let (a, b) = (cuts[j], cuts[j + 1]);
                    if b > a {
                        out.contact.push(Wire { kind: WireKind::Contact, system: if *streetcar { WireSystem::Streetcar } else { WireSystem::Trolley }, points: pts[a..=b].to_vec(), radius_m: contact_r });
                    }
                }
            }
        }
        self.plan_support_poles(w, ei, e, &inputs, run_start, run_end, spans, span_length, &runs, joint_held, &mut out);
        out
    }

    /// `hardwareAvoidance`: (lateral push, drop).
    fn hardware_avoidance(&self, obstacles: &[[f64; 6]], station: f64, lateral: f64, wire_y: f64, need: f64) -> (f64, f64) {
        let h = &self.h;
        let (mut push, mut drop) = (0.0f64, 0.0f64);
        for ob in obstacles {
            let ds = if station < ob[0] { ob[0] - station } else if station > ob[1] { station - ob[1] } else { 0.0 };
            if ds >= h.hardware_influence {
                continue;
            }
            let clear_below = (ob[4] - h.hardware_vertical_clear) - wire_y;
            if clear_below >= 0.0 || wire_y > ob[5] {
                continue;
            }
            let outward = (ob[3] + need) - lateral;
            let inward = lateral - (ob[2] - need);
            if outward <= 0.0 || inward <= 0.0 {
                continue;
            }
            let core = h.sample_step * 0.625;
            let ramp = if ds <= core { 1.0 } else { 1.0 - (ds - core) / (h.hardware_influence - core) };
            let escape = outward.min(inward);
            if escape <= h.hardware_lateral_budget {
                let signed = (if outward <= inward { outward } else { -inward }) * ramp;
                if signed > 0.0 {
                    push = push.max(signed);
                } else {
                    push = push.min(signed);
                }
            } else {
                drop = drop.max(-clear_below * ramp);
            }
        }
        (push, drop)
    }

    /// `supportPoleAt` over the inset list: the pole foot, or None.
    #[allow(clippy::too_many_arguments)]
    fn support_pole_at(&self, w: &PropsWorld, e: &Entry, side: f64, s: f64, band: &FBand, windows: &[RampWin], inputs: &Inputs, poles: &[[f64; 2]]) -> Option<[f64; 3]> {
        for &inset in &self.h.insets {
            if let Some(p) = self.support_pole_at_inset(w, e, side, s, band, windows, inset, inputs, poles) {
                return Some(p);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn support_pole_at_inset(&self, w: &PropsWorld, e: &Entry, side: f64, s: f64, band: &FBand, windows: &[RampWin], inset: f64, inputs: &Inputs, poles: &[[f64; 2]]) -> Option<[f64; 3]> {
        let h = &self.h;
        let lateral = e.half + inset;
        if lateral < band.furnish_inner || lateral > band.furnish_outer {
            return None;
        }
        if in_ramp(windows, s, h.sign_ramp_clear) {
            return None;
        }
        if station_in_yield_span(e, side, s, h.sign_ramp_clear) {
            return None;
        }
        let f = e.frame(s, true);
        let (x, z) = (f.x + f.nx * side * lateral * f.miter, f.z + f.nz * side * lateral * f.miter);
        self.support_pole_site(w, x, z, inputs, poles)
    }

    fn support_pole_site(&self, w: &PropsWorld, x: f64, z: f64, inputs: &Inputs, poles: &[[f64; 2]]) -> Option<[f64; 3]> {
        let h = &self.h;
        if w.roadway.hit(x, z, h.pole_r_base).is_some()
            || w.roadway.ramp_hit(x, z, h.pole_r_base)
            || w.street.streetscape_in_switchback_roadway_at(x, z, h.pole_r_base + 0.20)
            || w.street.streetscape_in_switchback_terrace_at(x, z, 0.25)
        {
            return None;
        }
        let mut blocked = false;
        inputs.drawn_grid.near(x, z, 3.0, |i| {
            let it = inputs.drawn[i];
            let gap = if it.radius.is_finite() { it.radius + h.mid_span_prop_gap } else { h.prop_clearance };
            if (it.x - x).hypot(it.z - z) < gap {
                blocked = true;
            }
        });
        if blocked || inputs.any_signal_within(x, z, h.prop_clearance) {
            return None;
        }
        if poles.iter().any(|p| (p[0] - x).hypot(p[1] - z) < 1.2) {
            return None;
        }
        Some([x, self.footway(w, x, z), z])
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_support_poles(&self, w: &PropsWorld, ei: usize, e: &Entry, inputs: &Inputs, run_start: f64, run_end: f64, spans: usize, span_length: f64, runs: &[(f64, Vec<f64>, bool)], joint_held: [bool; 2], out: &mut Supports) {
        let h = &self.h;
        let bands = [self.fband(w, e, 1.0), self.fband(w, e, -1.0)];
        let ramps = segment_kerb_ramps(e, &w.street.o);
        let key = &self.key[ei];
        // Under `--streetscape`, Market Street carries historic steel transit/Path-of-Gold poles
        // exclusively (never wooden utility poles, `market_vanness` Pin ⑤).
        let steel_only = self.overlay[ei].is_some_and(|o| self.overlays[o].steel_poles)
            || (w.street.o.streetscape && w.segment_of(e).street_name == "Market Street");
        let span_r = self.js.wire_radius(WireKind::Span);
        let bracket_r = self.js.wire_radius(WireKind::Bracket);
        let contact_r = self.js.wire_radius(WireKind::Contact);
        let hanger_r = self.js.wire_radius(WireKind::Hanger);
        let mut placed: Vec<[f64; 2]> = vec![];
        for k in 0..=spans {
            let at_start = k == 0;
            let at_end = k == spans;
            if (at_start && joint_held[0]) || (at_end && joint_held[1]) {
                continue;
            }
            if at_start && e.approach_start.is_some_and(|(ni, _)| self.node_webbed(w, ni)) {
                continue;
            }
            if at_end && e.approach_end.is_some_and(|(ni, _)| self.node_webbed(w, ni)) {
                continue;
            }
            let ideal = run_start + k as f64 * span_length;
            let mut pick: [Option<(f64, [f64; 3])>; 2] = [None, None];
            for (si, side) in [1.0f64, -1.0].into_iter().enumerate() {
                let Some(band) = &bands[si] else { continue };
                for &nudge in &h.nudges {
                    if (at_start && nudge < 0.0) || (at_end && nudge > 0.0) {
                        continue;
                    }
                    let s = ideal + nudge;
                    if s < run_start || s > run_end {
                        continue;
                    }
                    if let Some(p) = self.support_pole_at(w, e, side, s, band, &ramps[si], inputs, &placed) {
                        pick[si] = Some((s, p));
                        break;
                    }
                }
            }
            let station = match (pick[0], pick[1]) {
                (Some(a), Some(b)) => (a.0 + b.0) / 2.0,
                (Some(a), None) | (None, Some(a)) => a.0,
                (None, None) => continue,
            };
            let (px, pz, ptx, ptz) = sample_along(&e.points, &e.cum, station);
            let sag_here = h.support_sag * sag_fraction(station, run_start, span_length);
            let mut holds: Vec<[f64; 3]> = vec![];
            for (lane, offsets, _) in runs {
                for o in offsets {
                    let (x, z) = (px - ptz * (lane + o), pz + ptx * (lane + o));
                    holds.push([x, self.road_datum(w, x, z) + h.contact_height - sag_here, z]);
                }
            }
            if holds.is_empty() {
                continue;
            }
            let top_y = holds.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) + h.mid_span_hanger;
            let mut new_poles: Vec<([f64; 3], i32)> = vec![];
            let hanger_top: Box<dyn Fn(&[f64; 3]) -> [f64; 3]>;
            if let (Some(l), Some(r)) = (pick[0], pick[1]) {
                let (a, b) = (l.1, r.1);
                let width = (b[0] - a[0]).hypot(b[2] - a[2]);
                if !(width >= h.span_min_width && width <= h.span_max_width) {
                    continue;
                }
                let sag = h.span_sag_max.min(h.span_sag_min.max(width * h.span_sag_per_metre));
                let t_of = move |p: &[f64; 3]| {
                    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
                    let mut ww = width * width;
                    if ww == 0.0 {
                        ww = 1.0;
                    }
                    (((p[0] - a[0]) * dx + (p[2] - a[2]) * dz) / ww).clamp(0.0, 1.0)
                };
                if wire_gauge() {
                    // (`--wire-gauge`) The span rope runs pole to fitting to fitting to pole: each
                    // contact wire's ear clamps it to the rope (no hanger), and from the outermost
                    // fitting on each side the rope rises toward its pole at the standard's slope
                    // (CE-019-ST-0032 4.15.1.6), its pole end no higher than the JS lift allows.
                    let g = TrolleyGauge::get();
                    let mut fit: Vec<(f64, [f64; 3])> = holds.iter().map(|p| (t_of(p), [p[0], p[1] + contact_r as f64 + span_r as f64, p[2]])).collect();
                    fit.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let (f0, f1) = (fit[0].1, fit[fit.len() - 1].1);
                    let cap = |base: f64| base + h.pole_height - 0.35;
                    let ya = (f0[1] + g.span_rise * (f0[0] - a[0]).hypot(f0[2] - a[2])).min(cap(a[1]));
                    let yb = (f1[1] + g.span_rise * (f1[0] - b[0]).hypot(f1[2] - b[2])).min(cap(b[1]));
                    let mut pts = vec![f3(a[0], ya, a[2])];
                    pts.extend(fit.iter().map(|(_, p)| f3(p[0], p[1], p[2])));
                    pts.push(f3(b[0], yb, b[2]));
                    out.wires.push(Wire { kind: WireKind::Span, system: WireSystem::None, points: pts, radius_m: span_r });
                    hanger_top = Box::new(|p: &[f64; 3]| *p);
                } else {
                    let mut lift = 0.0f64;
                    for p in &holds {
                        let t = t_of(p);
                        let base = a[1] + (b[1] - a[1]) * t - sag * 4.0 * t * (1.0 - t);
                        lift = lift.max(p[1] + h.mid_span_hanger - base);
                    }
                    lift = lift.min(h.pole_height - 0.35);
                    let (ya, yb) = (a[1] + lift, b[1] + lift);
                    let steps = 4usize.max(14usize.min((width / 3.0).round() as usize));
                    let at = move |t: f64| [a[0] + (b[0] - a[0]) * t, ya + (yb - ya) * t - sag * 4.0 * t * (1.0 - t), a[2] + (b[2] - a[2]) * t];
                    let pts = (0..=steps).map(|i| {
                        let p = at(i as f64 / steps as f64);
                        f3(p[0], p[1], p[2])
                    });
                    out.wires.push(Wire { kind: WireKind::Span, system: WireSystem::None, points: pts.collect(), radius_m: span_r });
                    hanger_top = Box::new(move |p: &[f64; 3]| at(t_of(p)));
                }
                new_poles.push((a, 1));
                new_poles.push((b, -1));
            } else {
                let (single, side) = if let Some(l) = pick[0] { (l, 1) } else { (pick[1].unwrap(), -1) };
                let pole = single.1;
                let mut far: Option<[f64; 3]> = None;
                let mut reach = 0.0;
                for p in &holds {
                    let d = (p[0] - pole[0]).hypot(p[2] - pole[2]);
                    if d > reach {
                        reach = d;
                        far = Some(*p);
                    }
                }
                let Some(far) = far else { continue };
                if reach + 0.4 > h.bracket_max_reach {
                    continue;
                }
                let (ux, uz) = ((far[0] - pole[0]) / reach, (far[2] - pole[2]) / reach);
                let end = [pole[0] + ux * (reach + 0.4), top_y, pole[2] + uz * (reach + 0.4)];
                let mid = [(pole[0] + end[0]) / 2.0, top_y, (pole[2] + end[2]) / 2.0];
                out.wires.push(Wire { kind: WireKind::Bracket, system: WireSystem::None, points: vec![f3(pole[0], top_y, pole[2]), f3(end[0], end[1], end[2])], radius_m: bracket_r });
                let tie_y = (pole[1] + h.pole_height - 0.2).min(top_y + 1.1);
                out.wires.push(Wire { kind: WireKind::Bracket, system: WireSystem::None, points: vec![f3(pole[0], tie_y, pole[2]), f3(mid[0], mid[1], mid[2])], radius_m: bracket_r });
                hanger_top = Box::new(move |p: &[f64; 3]| [p[0], top_y, p[2]]);
                new_poles.push((pole, side));
            }
            for p in &holds {
                let top = hanger_top(p);
                if !(top[1] - p[1] > 0.05) {
                    continue;
                }
                out.wires.push(Wire { kind: WireKind::Hanger, system: WireSystem::None, points: vec![f3(p[0], p[1], p[2]), f3(p[0], top[1], p[2])], radius_m: hanger_r });
            }
            for (pole, side) in new_poles {
                let id = format!("overhead-pole:{key}:support:{k}:{side}");
                let wood = !steel_only && overhead_hash01(&format!("{id}:wood")) < h.wood_share;
                placed.push([pole[0], pole[2]]);
                out.poles.push(OverheadPole {
                    kind: PoleKind::Support,
                    material: if wood { PoleMaterial::Wood } else { PoleMaterial::Steel },
                    pos: pole,
                    yaw: 0.0,
                    height: h.pole_height,
                    radius_base: if wood { h.wood_r_base } else { h.pole_r_base },
                    radius_top: if wood { h.wood_r_top } else { h.pole_r_top },
                    arm: None,
                    lamp_standard: false,
                    id: id.clone(),
                });
                // A regulation stack strapped to the pole.
                if overhead_hash01(&format!("{id}:sign")) < h.pole_sign_share {
                    let flip = if overhead_hash01(&format!("{id}:face")) < 0.5 { 1.0 } else { -1.0 };
                    let yaw = (ptx * flip).atan2(ptz * flip);
                    let radius_at = if wood { h.wood_r_base + (h.wood_r_top - h.wood_r_base) * (2.3 / h.pole_height) } else { h.pole_r_base + (h.pole_r_top - h.pole_r_base) * (2.3 / h.pole_height) };
                    let off = radius_at - h.sign_post_section / 2.0 + 0.008;
                    let variant = if overhead_hash01(&format!("{id}:stack")) < 0.55 { h.pole_sign_variants[0] } else { h.pole_sign_variants[1] };
                    let (sx, sz) = (pole[0] + yaw.sin() * off, pole[2] + yaw.cos() * off);
                    if self.plate_over_road(w, sx, sz, yaw, variant) {
                        continue;
                    }
                    out.signs.push(self.assembly([sx, pole[1], sz], yaw, 1.0, variant, true));
                }
            }
        }
    }

    /// The post and both plate edges of an assembly against every drawn roadway.
    fn plate_over_road(&self, w: &PropsWorld, x: f64, z: f64, yaw: f64, variant: u16) -> bool {
        let widest = self.js.sign_variants[variant as usize].plates.iter().map(|p| p.w).fold(0.3, f64::max);
        let plate_half = 0.53 * widest;
        let (ax, az) = (yaw.cos(), -yaw.sin());
        let (fx, fz) = (yaw.sin() * 0.04, yaw.cos() * 0.04);
        w.roadway.hit(x, z, self.h.sign_post_section).is_some()
            || w.roadway.hit(x + ax * plate_half + fx, z + az * plate_half + fz, 0.02).is_some()
            || w.roadway.hit(x - ax * plate_half + fx, z - az * plate_half + fz, 0.02).is_some()
            || w.street.streetscape_in_switchback_roadway_at(x, z, self.h.sign_post_section + 0.15)
            || w.street.streetscape_in_switchback_terrace_at(x, z, 0.25)
    }

    fn assembly(&self, pos: [f64; 3], yaw: f64, scale: f64, variant: u16, on_pole: bool) -> SignAssembly {
        let spec = &self.js.sign_variants[variant as usize];
        let face_z = self.h.sign_post_section / 2.0 + 0.006;
        let (s, c) = (yaw.sin(), yaw.cos());
        let plates = spec
            .plates
            .iter()
            .map(|p| {
                let (lx, ly, lz) = (p.x.unwrap_or(0.0) * scale, p.y * scale, face_z * scale);
                PlacedPlate {
                    centre: [pos[0] + lx * c + lz * s, pos[1] + ly, pos[2] - lx * s + lz * c],
                    w: p.w * scale,
                    h: p.h * scale,
                    band: p.band.clone(),
                    fill: p.fill.clone(),
                    face: p.face.clone(),
                    rules: p.rules.unwrap_or(0),
                    // the model's art spans `art_in_cell` of its unit frame: the frame that makes it this plate.
                    legend: p.legend.as_deref().and_then(crate::sign_atlas::face_plate).map(|f| (f.index, [(p.w * scale / f.art_in_cell[2]) as f32, (p.h * scale / f.art_in_cell[3]) as f32])),
                }
            })
            .collect();
        SignAssembly { pos, yaw, scale, variant, post_height: spec.post_height_m, on_pole, plates }
    }

    fn fband(&self, w: &PropsWorld, e: &Entry, side: f64) -> Option<FBand> {
        w.band(e, side, 1.05).map(|b| FBand { walk: b.walk, furnish_inner: b.inner + 0.12, furnish_outer: b.outer - b.clear })
    }

    // ---- section 2 and 3: junction spans, corner signs, cabinets -----------

    fn node(&self, w: &PropsWorld, ni: u32) -> Arc<NodePlan> {
        cached(&self.node_cache, ni, 16384, || self.plan_node(w, ni as usize))
    }

    fn plan_node(&self, w: &PropsWorld, ni: usize) -> NodePlan {
        let mut out = NodePlan::default();
        let n = &w.street.plan.nodes[ni];
        let webbed = self.node_webbed(w, ni);
        if !webbed && !n.signalised() {
            return out;
        }
        let c = n.position;
        let inputs = self.inputs_box(w, [c[0] - 48.0, c[1] - 48.0], [c[0] + 48.0, c[1] + 48.0]);
        // The poles already standing round the node: the supports of its approaches.
        let mut standing: Vec<[f64; 2]> = vec![];
        let mut seen: Vec<usize> = vec![];
        for app in &n.approaches {
            if seen.contains(&app.entry) {
                continue;
            }
            seen.push(app.entry);
            for p in &self.supports(w, app.entry as u32).poles {
                standing.push([p.pos[0], p.pos[2]]);
            }
        }
        let h = &self.h;
        let m = n.approaches.len();
        // anchor: (x, z, y, pole index in out.poles or usize::MAX = signal host, base_y, bx, bz, radius)
        let mut anchors: Vec<Option<Option<Anchor>>> = vec![None; m];
        let mut corner_poles: Vec<Option<OverheadPole>> = vec![None; m];
        if webbed {
            let span_r = self.js.wire_radius(WireKind::Span);
            for i in 0..m {
                if !self.approach_strung(w, ni, i) {
                    continue;
                }
                let li = (i + m - 1) % m;
                for idx in [li, i] {
                    if anchors[idx].is_none() {
                        let mut placed: Vec<[f64; 2]> = standing.clone();
                        placed.extend(corner_poles.iter().flatten().map(|p| [p.pos[0], p.pos[2]]));
                        anchors[idx] = Some(self.anchor_for(w, ni, idx, &inputs, &placed));
                    }
                }
                let (Some(Some(left)), Some(Some(right))) = (anchors[li], anchors[i]) else { continue };
                let width = (right.x - left.x).hypot(right.z - left.z);
                if !(width >= h.span_min_width && width <= h.span_max_width) {
                    continue;
                }
                let sag = h.span_sag_max.min(h.span_sag_min.max(width * h.span_sag_per_metre));
                let steps = 4usize.max(14usize.min((width / 3.0).round() as usize));
                let pts = (0..=steps)
                    .map(|k| {
                        let t = k as f64 / steps as f64;
                        f3(left.x + (right.x - left.x) * t, left.y + (right.y - left.y) * t - sag * 4.0 * t * (1.0 - t), left.z + (right.z - left.z) * t)
                    })
                    .collect();
                out.spans.push(Wire { kind: WireKind::Span, system: WireSystem::None, points: pts, radius_m: span_r });
                for (idx, a) in [(li, left), (i, right)] {
                    if a.host || corner_poles[idx].is_some() {
                        continue;
                    }
                    corner_poles[idx] = Some(OverheadPole {
                        kind: PoleKind::Span,
                        material: PoleMaterial::Steel,
                        pos: [a.x, a.base_y, a.z],
                        yaw: 0.0,
                        height: h.pole_height,
                        radius_base: h.pole_r_base,
                        radius_top: h.pole_r_top,
                        arm: None,
                        lamp_standard: false,
                        id: format!("overhead-pole:{}:{}", n.id, idx),
                    });
                }
            }
            if n.signalised() {
                for (idx, a) in anchors.iter().enumerate() {
                    let Some(Some(a)) = a else { continue };
                    if !a.host && corner_poles[idx].is_none() {
                        continue;
                    }
                    let reach = a.radius + 0.035;
                    out.corner_signs.push(CornerSign { pos: [a.x - a.bx * reach, a.base_y + h.corner_sign_height, a.z - a.bz * reach], yaw: (-a.bx).atan2(-a.bz), on_signal_pole: a.host });
                }
            }
            out.poles = corner_poles.into_iter().flatten().collect();
            if wire_junctions() {
                let through = self.junction_through_wires(w, ni, &out.spans);
                out.spans.extend(through);
            }
        }
        if n.signalised() {
            let mut all_poles = standing;
            all_poles.extend(out.poles.iter().map(|p| [p.pos[0], p.pos[2]]));
            out.cabinet = if one_cabinet() { self.junction_cabinet(w, ni, &inputs, &all_poles) } else { self.plan_cabinet(w, ni, &inputs, &all_poles) };
        }
        out
    }

    /// (`--wire-junctions`) The trolley contact wires carried across a webbed junction, and the
    /// hangers that hold them from its span wires.
    ///
    /// Each strung approach's contact runs stop at the ribbon's trim, short of the junction, and
    /// nothing holds their ends. A trolley coach's poles need the wire unbroken through the
    /// junction: the overhead runs straight across it on crossings hung from the junction's span
    /// wires (special work). Here each loose run end at the node (its end within
    /// [`THROUGH_END_REACH_M`] of the node, no other piece of its ribbon ending there) is paired
    /// with the loose end of another approach that lies ahead of it, facing back along it
    /// (directions within [`THROUGH_MAX_TURN_DEG`] of straight) and within
    /// [`THROUGH_MAX_LATERAL_M`] of its line, nearest line first, each end once; the pair is
    /// joined by a contact wire of the run's own system and radius. Its sag is the support span's
    /// (`supportSagM` over `supportSpacingM`) scaled by the square of the length, a parabolic
    /// wire's sag at one tension. Ends left over are then joined round a turn (a quadratic curve
    /// through the crossing of their lines, the coach's right-hand wire staying on its right).
    /// Where the new wire passes under a junction span wire it hangs from it by a hanger. Ends
    /// still unpaired (the end of a route) stay as they were.
    fn junction_through_wires(&self, w: &PropsWorld, ni: usize, spans: &[Wire]) -> Vec<Wire> {
        let h = &self.h;
        let n = &w.street.plan.nodes[ni];
        let c = n.position;
        // (point, unit direction into the junction in plan, system, radius, approach)
        let mut ends: Vec<([f64; 3], [f64; 2], WireSystem, f32, usize)> = vec![];
        let mut seen: Vec<usize> = vec![];
        for (ai, app) in n.approaches.iter().enumerate() {
            if seen.contains(&app.entry) {
                continue;
            }
            seen.push(app.entry);
            let sup = self.supports(w, app.entry as u32);
            let tips: Vec<([f32; 3], [f32; 3])> = sup
                .contact
                .iter()
                .filter(|wi| wi.points.len() >= 2)
                .flat_map(|wi| {
                    let n = wi.points.len();
                    [(wi.points[0], wi.points[1]), (wi.points[n - 1], wi.points[n - 2])]
                })
                .collect();
            for (k, (p, q)) in tips.iter().enumerate() {
                let shared = tips.iter().enumerate().any(|(j, (o, _))| j != k && (o[0] - p[0]).hypot(o[2] - p[2]) < 0.05 && (o[1] - p[1]).abs() < 0.05);
                if shared {
                    continue;
                }
                let (px, pz) = (p[0] as f64, p[2] as f64);
                if (px - c[0]).hypot(pz - c[1]) > THROUGH_END_REACH_M {
                    continue;
                }
                let (dx, dz) = (px - q[0] as f64, pz - q[2] as f64);
                let l = dx.hypot(dz);
                if l < 1e-6 {
                    continue;
                }
                let wire = sup.contact.iter().find(|wi| wi.points.first() == Some(p) || wi.points.last() == Some(p)).unwrap();
                ends.push(([px, p[1] as f64, pz], [dx / l, dz / l], wire.system, wire.radius_m, ai));
            }
        }
        let cos_max = (THROUGH_MAX_TURN_DEG.to_radians()).cos();
        let mut cands: Vec<(f64, usize, usize)> = vec![];
        for i in 0..ends.len() {
            for j in (i + 1)..ends.len() {
                let (a, b) = (&ends[i], &ends[j]);
                if a.4 == b.4 || a.2 != b.2 {
                    continue;
                }
                // facing each other: b's direction opposes a's
                if -(a.1[0] * b.1[0] + a.1[1] * b.1[1]) < cos_max {
                    continue;
                }
                let v = [b.0[0] - a.0[0], b.0[2] - a.0[2]];
                let ahead_a = v[0] * a.1[0] + v[1] * a.1[1];
                let ahead_b = -(v[0] * b.1[0] + v[1] * b.1[1]);
                if ahead_a <= 0.0 || ahead_b <= 0.0 {
                    continue;
                }
                let lat = (v[0] * a.1[1] - v[1] * a.1[0]).abs().max((v[0] * b.1[1] - v[1] * b.1[0]).abs());
                if lat > THROUGH_MAX_LATERAL_M {
                    continue;
                }
                cands.push((lat, i, j));
            }
        }
        cands.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let mut used = vec![false; ends.len()];
        // (i, j, plan control point: None straight, Some(c) a quadratic curve through the turn)
        let mut joins: Vec<(usize, usize, Option<[f64; 2]>)> = vec![];
        for (_, i, j) in cands {
            if used[i] || used[j] {
                continue;
            }
            used[i] = true;
            used[j] = true;
            joins.push((i, j, None));
        }
        // Turns: an end left over meets the left-over end of another approach whose line it
        // crosses ahead of both, turning at most THROUGH_MAX_CURVE_DEG; the wire on the coach's
        // right going in stays on its right going out (sides from each end's pair partner).
        let side = |i: usize| -> f64 {
            let e = &ends[i];
            let mut best = (f64::INFINITY, 0.0);
            for (j, o) in ends.iter().enumerate() {
                if j == i || o.4 != e.4 {
                    continue;
                }
                let v = [o.0[0] - e.0[0], o.0[2] - e.0[2]];
                let d = v[0].hypot(v[1]);
                if d < best.0 && d < 2.0 * h.pair_half_gap + 0.5 {
                    best = (d, (e.1[0] * v[1] - e.1[1] * v[0]).signum());
                }
            }
            best.1
        };
        let cos_curve = (THROUGH_MAX_CURVE_DEG.to_radians()).cos();
        let mut turns: Vec<(f64, usize, usize, [f64; 2])> = vec![];
        for i in 0..ends.len() {
            for j in (i + 1)..ends.len() {
                let (a, b) = (&ends[i], &ends[j]);
                if used[i] || used[j] || a.4 == b.4 || a.2 != b.2 {
                    continue;
                }
                if -(a.1[0] * b.1[0] + a.1[1] * b.1[1]) < cos_curve {
                    continue;
                }
                let (sa, sb) = (side(i), side(j));
                if sa != 0.0 && sb != 0.0 && sa == sb {
                    continue;
                }
                let den = a.1[0] * b.1[1] - a.1[1] * b.1[0];
                if den.abs() < 1e-6 {
                    continue;
                }
                let q = [b.0[0] - a.0[0], b.0[2] - a.0[2]];
                let ta = (q[0] * b.1[1] - q[1] * b.1[0]) / den;
                let tb = (q[0] * a.1[1] - q[1] * a.1[0]) / den;
                if ta <= 0.0 || tb <= 0.0 {
                    continue;
                }
                turns.push((ta + tb, i, j, [a.0[0] + a.1[0] * ta, a.0[2] + a.1[1] * ta]));
            }
        }
        turns.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        for (_, i, j, cp) in turns {
            if used[i] || used[j] {
                continue;
            }
            used[i] = true;
            used[j] = true;
            joins.push((i, j, Some(cp)));
        }
        let mut out: Vec<Wire> = vec![];
        let hanger_r = self.js.wire_radius(WireKind::Hanger);
        for (i, j, cp) in joins {
            let (a, b) = (ends[i].0, ends[j].0);
            let m = cp.unwrap_or([(a[0] + b[0]) / 2.0, (a[2] + b[2]) / 2.0]);
            let len = (m[0] - a[0]).hypot(m[1] - a[2]) + (b[0] - m[0]).hypot(b[2] - m[1]);
            let sag = h.support_sag * (len / h.support_spacing).powi(2);
            let steps = 2usize.max((len / h.sample_step).ceil() as usize);
            let at = |t: f64| {
                let (u, v, w2) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
                [u * a[0] + v * m[0] + w2 * b[0], a[1] + (b[1] - a[1]) * t - sag * 4.0 * t * (1.0 - t), u * a[2] + v * m[1] + w2 * b[2]]
            };
            let r_pts: Vec<[f64; 3]> = (0..=steps).map(|k| at(k as f64 / steps as f64)).collect();
            let pts: Vec<[f32; 3]> = r_pts.iter().map(|p| f3(p[0], p[1], p[2])).collect();
            // hangers where a span wire crosses over the new wire (plan intersection, per piece)
            for piece in r_pts.windows(2) {
                let (a, b) = (piece[0], piece[1]);
                for sp in spans.iter().filter(|s| s.kind == WireKind::Span) {
                    for seg in sp.points.windows(2) {
                        let (p0, p1) = ([seg[0][0] as f64, seg[0][2] as f64], [seg[1][0] as f64, seg[1][2] as f64]);
                        let r = [b[0] - a[0], b[2] - a[2]];
                        let s2 = [p1[0] - p0[0], p1[1] - p0[1]];
                        let den = r[0] * s2[1] - r[1] * s2[0];
                        if den.abs() < 1e-9 {
                            continue;
                        }
                        let q = [p0[0] - a[0], p0[1] - a[2]];
                        let t = (q[0] * s2[1] - q[1] * s2[0]) / den;
                        let u = (q[0] * r[1] - q[1] * r[0]) / den;
                        if !(0.0..1.0).contains(&t) || !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let low = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
                        let top_y = seg[0][1] as f64 + (seg[1][1] - seg[0][1]) as f64 * u;
                        if top_y > low[1] + 0.05 {
                            out.push(Wire { kind: WireKind::Hanger, system: WireSystem::None, points: vec![f3(low[0], low[1], low[2]), f3(low[0], top_y, low[2])], radius_m: hanger_r });
                        }
                    }
                }
            }
            out.push(Wire { kind: WireKind::Contact, system: ends[i].2, points: pts, radius_m: ends[i].3 });
        }
        out
    }

    /// (`--no-one-cabinet` off) The junction's one cabinet: the node's own unless a node offered
    /// it earlier ([`junctions`]) stands it.
    fn junction_cabinet(&self, w: &PropsWorld, ni: usize, inputs: &Inputs, poles: &[[f64; 2]]) -> Option<Cabinet> {
        if let Some(&j) = self.junction_of.get(ni).filter(|&&j| j != u32::MAX) {
            for &nj in &self.junctions[j as usize] {
                if nj as usize == ni {
                    break;
                }
                if self.node(w, nj).cabinet.is_some() {
                    return None;
                }
            }
        }
        self.plan_cabinet(w, ni, inputs, poles)
    }

    fn anchor_for(&self, w: &PropsWorld, ni: usize, ci: usize, inputs: &Inputs, poles: &[[f64; 2]]) -> Option<Anchor> {
        let h = &self.h;
        let n = &w.street.plan.nodes[ni];
        let m = n.approaches.len();
        let corner = match n.corners.get(ci) {
            Some(Some(c)) if c.radius > 0.0 => *c,
            _ => return self.mouth_anchor_for(w, ni, ci, inputs, poles),
        };
        let (a, b) = (&n.approaches[ci], &n.approaches[(ci + 1) % m]);
        let walk = a.width_ccw.max(b.width_cw);
        if walk < h.pole_footway_min {
            return None;
        }
        let (bx, bz) = (corner.bisector[0], corner.bisector[1]);
        let (kx, kz) = (corner.centre[0] - bx * corner.radius, corner.centre[1] - bz * corner.radius);
        let i0 = h.pole_kerb_insets[0];
        if let Some((p, d)) = inputs.nearest_signal_within(kx + bx * i0, kz + bz * i0, h.mast_reuse_radius)
            && d <= h.mast_reuse_radius
            && p.h >= h.mast_min_height
        {
            let base_y = self.footway(w, p.x, p.z);
            return Some(Anchor { x: p.x, z: p.z, y: base_y + h.span_height.min(p.h - 0.5), host: true, base_y, bx, bz, radius: 0.09 });
        }
        let mut stations: Vec<(f64, f64)> = h.pole_kerb_insets.iter().map(|&i| (i, 0.0)).collect();
        let (ta, tb, cc) = (corner.ta, corner.tb, corner.centre);
        let half_sweep = (((ta[0] - cc[0]) * (tb[1] - cc[1]) - (ta[1] - cc[1]) * (tb[0] - cc[0])).atan2((ta[0] - cc[0]) * (tb[0] - cc[0]) + (ta[1] - cc[1]) * (tb[1] - cc[1]))).abs() / 2.0;
        for turn in [0.2, 0.35, 0.5, 0.7, 0.9] {
            if turn > half_sweep - 0.05 {
                break;
            }
            for &inset in &h.pole_kerb_insets {
                if corner.radius - inset < 0.3 {
                    continue;
                }
                stations.push((inset, turn));
                stations.push((inset, -turn));
            }
        }
        let behind = w.street.o.curb_top_width + w.street.o.ramp_run + 0.3;
        for inset in [behind, behind + 0.4] {
            stations.push((inset, 0.0));
        }
        for (inset, turn) in stations {
            if inset > walk - 0.25 {
                continue;
            }
            let (mut x, mut z) = (kx + bx * inset, kz + bz * inset);
            if turn != 0.0 {
                let (c, s) = (turn.cos(), turn.sin());
                let reach = corner.radius - inset;
                x = cc[0] + (-bx * c + bz * s) * reach;
                z = cc[1] + (-bx * s - bz * c) * reach;
            }
            if inputs.any_signal_within(x, z, h.prop_clearance) {
                continue;
            }
            if poles.iter().any(|p| (p[0] - x).hypot(p[1] - z) < 1.2) {
                continue;
            }
            if w.roadway.hit(x, z, h.pole_r_base).is_some()
            || w.roadway.ramp_hit(x, z, h.pole_r_base)
            || w.street.streetscape_in_switchback_roadway_at(x, z, h.pole_r_base + 0.20)
            || w.street.streetscape_in_switchback_terrace_at(x, z, 0.25)
        {
                continue;
            }
            let base_y = self.footway(w, x, z);
            return Some(Anchor { x, z, y: base_y + h.span_height, host: false, base_y, bx, bz, radius: h.pole_r_top });
        }
        None
    }

    fn mouth_anchor_for(&self, w: &PropsWorld, ni: usize, ci: usize, inputs: &Inputs, poles: &[[f64; 2]]) -> Option<Anchor> {
        let h = &self.h;
        let n = &w.street.plan.nodes[ni];
        let m = n.approaches.len();
        let (a, b) = (&n.approaches[ci], &n.approaches[(ci + 1) % m]);
        let (half, trim) = (a.half, a.trim);
        if !(half > 0.0) {
            return None;
        }
        let (px, pz) = (-a.u[1], a.u[0]);
        let sign = if px * b.u[0] + pz * b.u[1] >= 0.0 { 1.0 } else { -1.0 };
        let walk = a.width_ccw.max(a.width_cw);
        if walk < h.pole_footway_min {
            return None;
        }
        for back in [1.5, 3.0, 4.5] {
            for &inset in &h.pole_kerb_insets {
                if inset > walk - 0.25 {
                    continue;
                }
                let x = n.position[0] + a.u[0] * (trim + back) + px * sign * (half + inset);
                let z = n.position[1] + a.u[1] * (trim + back) + pz * sign * (half + inset);
                if inputs.any_signal_within(x, z, h.prop_clearance) {
                    continue;
                }
                if poles.iter().any(|p| (p[0] - x).hypot(p[1] - z) < 1.2) {
                    continue;
                }
                if w.roadway.hit(x, z, h.pole_r_base).is_some()
            || w.roadway.ramp_hit(x, z, h.pole_r_base)
            || w.street.streetscape_in_switchback_roadway_at(x, z, h.pole_r_base + 0.20)
            || w.street.streetscape_in_switchback_terrace_at(x, z, 0.25)
        {
                    continue;
                }
                let base_y = self.footway(w, x, z);
                return Some(Anchor { x, z, y: base_y + h.span_height, host: false, base_y, bx: px * sign, bz: pz * sign, radius: h.pole_r_top });
            }
        }
        None
    }

    fn plan_cabinet(&self, w: &PropsWorld, ni: usize, inputs: &Inputs, poles: &[[f64; 2]]) -> Option<Cabinet> {
        let h = &self.h;
        let n = &w.street.plan.nodes[ni];
        let mut ordered: Vec<usize> = (0..n.approaches.len()).collect();
        ordered.sort_by(|&a, &b| {
            let (pa, pb) = (&n.approaches[a], &n.approaches[b]);
            pb.class_rank.cmp(&pa.class_rank).then_with(|| if self.key[pa.entry] < self.key[pb.entry] { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater })
        });
        let [cw, cd, _] = h.cabinet;
        let model = cabinet_model();
        // (the model) the walk's furniture on the junction's approaches, where it stands
        let walk_props: Vec<[f64; 2]> = if model.is_some() {
            let mut es: Vec<usize> = n.approaches.iter().map(|a| a.entry).collect();
            es.sort_unstable();
            es.dedup();
            // (and the items a switch held back, so holding them moves no cabinet)
            es.iter()
                .flat_map(|&e| {
                    let ep = w.entry_props(e as u32);
                    ep.props.iter().map(|p| [p.pos[0], p.pos[2]]).chain(ep.held.iter().copied()).collect::<Vec<_>>()
                })
                .collect()
        } else {
            vec![]
        };
        // Exhaust every preferred position before following the bends of
        // the actual kerb. On a divided street the other nodes get their
        // normal turn first. Only the last can retry a missing cabinet.
        let retry = model.is_some() && one_cabinet()
            && self.junction_of.get(ni).and_then(|&j| self.junctions.get(j as usize))
                .and_then(|nodes| nodes.last()).copied() == Some(ni as u32);
        let attempts = ordered.iter().map(|&i| (i, false))
            .chain(ordered.iter().filter(|_| retry).map(|&i| (i, true)));
        for (ai, follow_walk) in attempts {
            let app = &n.approaches[ai];
            let e = &w.street.plan.entries[app.entry];
            if e.points.len() < 2 || e.cum.len() != e.points.len() {
                continue;
            }
            let half = if app.half > 0.0 { app.half.max(0.8) } else { 3.2 };
            let trim = app.trim.max(0.0);
            let run_length = if app.run_length > 0.0 { app.run_length } else { e.cum[e.cum.len() - 1] };
            let mut sides = [(1.0f64, app.width_ccw), (-1.0, app.width_cw)];
            if sides[1].1 > sides[0].1 {
                sides.swap(0, 1);
            }
            for (sign, walk) in sides {
                // (`--no-cabinet-model` off) along the kerb, its back the edge zone's offset from
                // the kerb face, the throughway clear behind it; the JS box across the walk else
                let (lateral, hw, hd) = match model {
                    Some([mw, md, _, _, po]) => {
                        let deep = md + 2.0 * po;
                        if walk < w.std.kerb_vertical_offset + deep + w.std.throughway_min {
                            continue;
                        }
                        (half + w.std.kerb_vertical_offset + deep / 2.0, deep / 2.0, mw / 2.0 + po)
                    }
                    None => {
                        if walk < h.cabinet_footway_min {
                            continue;
                        }
                        (half + (h.cabinet_kerb_gap + cd / 2.0).max(walk * 0.5).min(walk - 0.35 - cd / 2.0), cw / 2.0, cd / 2.0)
                    }
                };
                if lateral <= half {
                    continue;
                }
                // (the model) further along the block where the JS's stations find no room
                let more: &[f64] = if model.is_some() { &CABINET_MORE_STATIONS_M } else { &[] };
                let last = run_length - 1.5;
                let along_walk;
                let (preferred, extra): (&[f64], &[f64]) = if follow_walk {
                    along_walk = cabinet_walk_stations(&h.cabinet_stations, last - trim, hd);
                    (&along_walk, &[])
                } else {
                    (&h.cabinet_stations, more)
                };
                for &station in preferred.iter().chain(extra) {
                    let along = trim + station;
                    if along > last {
                        break;
                    }
                    let ([x, z], ux, uz) = if follow_walk {
                        let (s, side) = if app.at_start { (along, sign) } else { (e.length - along, -sign) };
                        let frame = crate::station_at(e, s, false);
                        (frame.at(side * lateral), frame.tx * side, frame.tz * side)
                    } else {
                        let x = n.position[0] + app.u[0] * along - app.u[1] * sign * lateral;
                        let z = n.position[1] + app.u[1] * along + app.u[0] * sign * lateral;
                        ([x, z], app.u[0] * sign, app.u[1] * sign)
                    };
                    if inputs.any_signal_within(x, z, h.cabinet_clearance) {
                        continue;
                    }
                    if poles.iter().any(|p| (p[0] - x).hypot(p[1] - z) < h.cabinet_clearance) {
                        continue;
                    }
                    let corners = [(-hw, -hd), (-hw, hd), (hw, -hd), (hw, hd)];
                    let pt = |a: f64, f: f64| (x - uz * a + ux * f, z + ux * a + uz * f);
                    if w.roadway.hit(x, z, 0.05).is_some() || corners.iter().any(|&(a, f)| {
                        let (qx, qz) = pt(a, f);
                        w.roadway.hit(qx, qz, 0.05).is_some()
                    }) {
                        continue;
                    }
                    if w.roadway.ramp_hit(x, z, 0.05) || corners.iter().any(|&(a, f)| {
                        let (qx, qz) = pt(a, f);
                        w.roadway.ramp_hit(qx, qz, 0.05)
                    }) {
                        continue;
                    }
                    // (the model) nothing standing on its pad: a drawn sign post or tree, nor the
                    // walk's furniture of the junction's approaches (a bollard, a hydrant, a meter)
                    if model.is_some() {
                        let on_pad = |px: f64, pz: f64, r: f64| {
                            let (dx, dz) = (px - x, pz - z);
                            (dx * -uz + dz * ux).abs() < hw + r && (dx * ux + dz * uz).abs() < hd + r
                        };
                        let mut blocked = false;
                        inputs.drawn_grid.near(x, z, hw.hypot(hd) + 1.0, |i| {
                            let it = inputs.drawn[i];
                            if on_pad(it.x, it.z, if it.radius.is_finite() { it.radius } else { 0.3 } + CABINET_PROP_GAP_M) {
                                blocked = true;
                            }
                        });
                        if blocked || walk_props.iter().any(|p| on_pad(p[0], p[1], CABINET_PROP_GAP_M + 0.2)) {
                            continue;
                        }
                    }
                    // (the model) its back the edge zone's offset from any kerb (a corner's other
                    // street too), within the kerb line's few centimetres of drawing tolerance
                    if model.is_some() && [-hd, 0.0, hd].iter().any(|&f| {
                        let (qx, qz) = pt(-hw, f);
                        w.roadway.hit(qx, qz, w.std.kerb_vertical_offset - CABINET_KERB_TOLERANCE_M).is_some()
                    }) {
                        continue;
                    }
                    return Some(match model {
                        // its doors (local +Z) away from the kerb, its width along it
                        Some([mw, md, mh, _, _]) => Cabinet { pos: [x, self.footway(w, x, z), z], yaw: (-uz).atan2(ux), size: [mw, md, mh], node: ni as u32 },
                        None => Cabinet { pos: [x, self.footway(w, x, z), z], yaw: ux.atan2(uz), size: h.cabinet, node: ni as u32 },
                    });
                }
            }
        }
        None
    }

    // ---- section 4: the kerbside sign picket, and 4c lanterns ----------------

    fn rest(&self, w: &PropsWorld, ei: u32) -> Arc<EntryRest> {
        cached(&self.rest_cache, ei, 16384, || self.plan_rest(w, ei as usize))
    }

    fn plan_rest(&self, w: &PropsWorld, ei: usize) -> EntryRest {
        let mut out = EntryRest { picket: vec![], lantern_wires: vec![], lanterns: vec![] };
        let e = &w.street.plan.entries[ei];
        if e.points.len() < 2 || e.cum.len() != e.points.len() {
            return out;
        }
        if e.class_rank >= self.h.sign_min_class_rank {
            out.picket = self.plan_picket(w, ei, e);
        }
        if self.lantern_way[ei] {
            self.plan_lanterns(w, ei, e, &mut out);
        }
        out
    }

    fn plan_picket(&self, w: &PropsWorld, ei: usize, e: &Entry) -> Vec<SignAssembly> {
        let h = &self.h;
        let mut out: Vec<SignAssembly> = vec![];
        let s0 = e.trim_start.max(0.0) + h.sign_end_margin;
        let s1 = e.length - e.trim_end.max(0.0) - h.sign_end_margin;
        if !(s1 - s0 > 4.0) {
            return out;
        }
        let inputs = self.entry_inputs(w, ei);
        // What this pass already stands round the run: support poles (own and the
        // approaches' at both ends), corner poles and cabinets of both end nodes,
        // the stacks strapped to those support poles.
        let mut poles: Vec<[f64; 2]> = vec![];
        let mut cabinets: Vec<[f64; 2]> = vec![];
        let mut signs: Vec<[f64; 2]> = vec![];
        let mut entries: Vec<usize> = vec![ei];
        for (ni, _) in [e.approach_start, e.approach_end].into_iter().flatten() {
            let np = self.node(w, ni as u32);
            poles.extend(np.poles.iter().map(|p| [p.pos[0], p.pos[2]]));
            cabinets.extend(np.cabinet.iter().map(|c| [c.pos[0], c.pos[2]]));
            for app in &w.street.plan.nodes[ni].approaches {
                if !entries.contains(&app.entry) {
                    entries.push(app.entry);
                }
            }
        }
        for &other in &entries {
            let s = self.supports(w, other as u32);
            poles.extend(s.poles.iter().map(|p| [p.pos[0], p.pos[2]]));
            signs.extend(s.signs.iter().map(|p| [p.pos[0], p.pos[2]]));
        }
        let key = &self.key[ei];
        let src = &w.street.city.segments[self.src[ei]];
        let stall_pitch = src.street_type.as_deref().and_then(|t| w.js.consts["kerbStallPitch"][t].as_f64());
        let ramps = segment_kerb_ramps(e, &w.street.o);
        for (si, side) in [1i32, -1].into_iter().enumerate() {
            let sf = side as f64;
            let Some(band) = self.fband(w, e, sf) else { continue };
            if band.walk < h.sign_footway_min {
                continue;
            }
            let windows = &ramps[si];
            let face = format!("{key}:{side}");
            let mut station = s0 + hash_range(&format!("{face}:phase"), 0.0, 9.0);
            let mut i = 0;
            while i < 48 && station <= s1 {
                let k = format!("{face}:{i}");
                let pitch = match stall_pitch {
                    Some(p) => hash_range(&format!("{k}:pitch"), p * 2.0, p * 3.0),
                    None => hash_range(&format!("{k}:pitch"), h.sign_pitch[0], h.sign_pitch[1]),
                };
                let lateral = e.half + hash_range(&format!("{k}:inset"), h.sign_inset[0], h.sign_inset[1]);
                if lateral < band.furnish_inner || lateral > band.furnish_outer {
                    station += pitch;
                    i += 1;
                    continue;
                }
                let mut placed: Option<SignAssembly> = None;
                for nudge in [0.0, 4.5] {
                    let s = station + nudge;
                    if s > s1 {
                        break;
                    }
                    if in_ramp(windows, s, h.sign_ramp_clear) || station_in_yield_span(e, sf, s, h.sign_ramp_clear) {
                        continue;
                    }
                    let f = e.frame(s, true);
                    let (x, z) = (f.x + f.nx * sf * lateral * f.miter, f.z + f.nz * sf * lateral * f.miter);
                    let mut drawn_hit = false;
                    inputs.drawn_grid.near(x, z, 8.0, |j| {
                        let it = inputs.drawn[j];
                        if (it.x - x).hypot(it.z - z) < it.clearance {
                            drawn_hit = true;
                        }
                    });
                    if drawn_hit || inputs.any_signal_within(x, z, h.sign_prop_clearance) {
                        continue;
                    }
                    if poles.iter().chain(cabinets.iter()).any(|p| (p[0] - x).hypot(p[1] - z) < 1.6) || signs.iter().any(|p| (p[0] - x).hypot(p[1] - z) < h.sign_spacing) {
                        continue;
                    }
                    let roll = overhead_hash01(&format!("{k}:variant"));
                    let flip = if overhead_hash01(&format!("{k}:face")) < 0.5 { 1.0 } else { -1.0 };
                    let variant: u16 = if roll < 0.45 {
                        0
                    } else if roll < 0.75 {
                        1
                    } else if roll < 0.9 {
                        2
                    } else {
                        3
                    };
                    let yaw = (f.tx * flip).atan2(f.tz * flip) + hash_range(&format!("{k}:jit"), -0.16, 0.16);
                    if self.plate_over_road(w, x, z, yaw, variant) {
                        continue;
                    }
                    // (sign legends) a stack of inventory faces stands at their sizes and mounting heights.
                    let faced = self.js.sign_variants[variant as usize].plates.iter().any(|p| p.legend.is_some());
                    let scale = if faced { 1.0 } else { hash_range(&format!("{k}:scale"), 0.94, 1.06) };
                    placed = Some(self.assembly([x, self.footway(w, x, z), z], yaw, scale, variant, false));
                    break;
                }
                if let Some(p) = placed {
                    signs.push([p.pos[0], p.pos[2]]);
                    out.push(p);
                }
                station += pitch;
                i += 1;
            }
        }
        out
    }

    fn plan_lanterns(&self, w: &PropsWorld, ei: usize, e: &Entry, out: &mut EntryRest) {
        let h = &self.h;
        let row = &self.js.consts["lantern"];
        let height = row["heightM"].as_f64().unwrap_or(0.0);
        let dims: Vec<f64> = row["dimensionsM"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).collect()).unwrap_or_default();
        if !(height > 0.0) || dims.len() < 3 {
            return;
        }
        let width_m = dims[0].max(dims[2]);
        let floor = self.std.comm_floor_m;
        let sag = h.support_sag / h.support_spacing;
        let total = e.cum[e.cum.len() - 1];
        let run_start = total.min(e.trim_start.max(0.0));
        let run_end = run_start.max(total - e.trim_end.max(0.0));
        let (reach_l, reach_r) = (e.half + e.walks[0], e.half + e.walks[1]);
        let spacing = &self.js.consts["streetLightSpacing"];
        let pitch = spacing[e.highway.as_str()]["medianM"].as_f64().or_else(|| spacing["residential"]["medianM"].as_f64()).unwrap_or(24.0);
        let key = &self.key[ei];
        let rad = self.js.wire_radius(WireKind::Drop);
        let mut s = run_start + pitch / 2.0;
        while s <= run_end {
            let f = e.frame(s, true);
            let a = [f.x + f.nx * reach_l, f.z + f.nz * reach_l];
            let b = [f.x - f.nx * reach_r, f.z - f.nz * reach_r];
            let ya = self.footway(w, a[0], a[1]) + floor + height;
            let yb = self.footway(w, b[0], b[1]) + floor + height;
            let width = (b[0] - a[0]).hypot(b[1] - a[1]);
            let drop = width * sag;
            let steps = 4usize.max((width / h.sample_step).ceil() as usize);
            let at = |t: f64| [a[0] + (b[0] - a[0]) * t, ya + (yb - ya) * t - drop * 4.0 * t * (1.0 - t), a[1] + (b[1] - a[1]) * t];
            out.lantern_wires.push(Wire {
                kind: WireKind::LanternString,
                system: WireSystem::None,
                points: (0..=steps)
                    .map(|i| {
                        let p = at(i as f64 / steps as f64);
                        f3(p[0], p[1], p[2])
                    })
                    .collect(),
                radius_m: rad,
            });
            let count = (width / (3.0 * width_m)).floor() as usize;
            for k in 1..count {
                let p = at(k as f64 / count as f64);
                out.lanterns.push(Lantern { pos: [p[0], p[1] - height, p[2]], yaw: overhead_hash01(&format!("{key}:{s}:{k}")) * std::f64::consts::PI * 2.0 });
            }
            s += pitch;
        }
    }

    // ---- section 4b: overhead distribution -----------------------------------

    /// The survey band of a hairpin follows the road. The stair beside it
    /// follows the block. Look for a foot along that stair's outer edge,
    /// still inside the strip the street solver left clear of crossings.
    fn stair_pole_site(
        &self,
        w: &PropsWorld,
        origin: [f64; 2],
        radius: f64,
        arm: [f64; 2],
        mut check: impl FnMut([f64; 2]) -> Option<[f64; 3]>,
    ) -> Option<([f64; 3], [f64; 2])> {
        use eo_streetscape::geom2d::{
            add, arc_lengths, distance_to_ring_boundary, point_in_polygon, project_point_to_polyline,
            right_normal, sample_polyline, scale,
        };

        let reach = radius + COBRA_LENS_M[0];
        let target = add(origin, scale(arm, reach));
        let tile = w.street.streetscape_tile(eo_street::tile_key(origin[0], origin[1]))?;
        for flank in tile.switchbacks.corridors.iter().flat_map(|c| &c.flanks) {
            if flank.flank_clip_polygon.is_empty()
                || !(point_in_polygon(origin, &flank.polygon) || distance_to_ring_boundary(origin, &flank.polygon) <= radius)
            {
                continue;
            }
            let edge: Vec<_> = flank.outer_edge_3d.iter().map(|p| [p[0], p[2]]).collect();
            let Some((s, _, _, _)) = project_point_to_polyline(origin, &edge) else { continue };
            let stations = arc_lengths(&edge);
            for &along in &self.h.nudges {
                // The replacement lamp aims back toward the walk. Keep the
                // lens at the requested station and allow for its arm.
                let offset = if along == 0.0 { 0.0 } else { along + reach.copysign(along) };
                let (at, tangent) = sample_polyline(&edge, &stations, s + offset);
                let outward = scale(right_normal(tangent), f64::from(flank.side));
                for &inset in &self.h.insets {
                    let p = add(at, scale(outward, inset));
                    if !point_in_polygon(p, &flank.flank_clip_polygon)
                        || distance_to_ring_boundary(p, &flank.flank_clip_polygon) < radius
                        || w.street.streetscape_in_stairway_at(p[0], p[1], radius)
                        || w.street.buildings.push_outside(p[0], p[1], reach + radius).is_some()
                    {
                        continue;
                    }
                    if let Some(foot) = check(p) {
                        // Keep the light aimed at the same section of the walk.
                        let d = [target[0] - p[0], target[1] - p[1]];
                        let len = d[0].hypot(d[1]);
                        return Some((foot, if len > 1e-6 { scale(d, 1.0 / len) } else { scale(outward, -1.0) }));
                    }
                }
            }
        }
        None
    }

    /// One entry's distribution chains. `gap_against` are the poles it must keep the lower-quartile spacing from.
    fn plan_dist_entry(&self, w: &PropsWorld, ei: usize, gap_against: &[[f64; 2]]) -> DistEntry {
        let mut out = DistEntry { chains: vec![] };
        let Some(d) = &self.dist[ei] else { return out };
        let h = &self.h;
        let e = &w.street.plan.entries[ei];
        if e.points.len() < 2 || e.cum.len() != e.points.len() {
            return out;
        }
        let total = e.cum[e.cum.len() - 1];
        let run_start = total.min(e.trim_start.max(0.0));
        let run_end = run_start.max(total - e.trim_end.max(0.0));
        let run = run_end - run_start;
        if run < h.min_run {
            return out;
        }
        let spacing = self.js.consts["distributionSpacingM"].as_f64().unwrap();
        let min_gap = self.js.consts["distributionSpacingP25M"].as_f64().unwrap();
        let comm_offset = self.js.consts["utilityPole"]["shaftRadiusM"].as_f64().unwrap_or(0.0);
        let crown = self.js.consts["streetTreeMaxHalfCrown"].as_f64().unwrap();
        let (first, last) = (e.points[0], e.points[e.points.len() - 1]);
        let mut l = (last[0] - first[0]).hypot(last[1] - first[1]);
        if l == 0.0 {
            l = 1.0;
        }
        let (tx, tz) = ((last[0] - first[0]) / l, (last[1] - first[1]) / l);
        let sides: Vec<i8> = match d.compass {
            'B' => vec![1, -1],
            c => {
                let v = match c {
                    'N' => [0.0, -1.0],
                    'S' => [0.0, 1.0],
                    'E' => [1.0, 0.0],
                    'W' => [-1.0, 0.0],
                    _ => return out,
                };
                vec![if -tz * v[0] + tx * v[1] >= 0.0 { 1 } else { -1 }]
            }
        };
        let inputs = self.entry_inputs(w, ei);
        let supports: Vec<[f64; 2]> = self.supports(w, ei as u32).poles.iter().map(|p| [p.pos[0], p.pos[2]]).collect();
        let ramps = segment_kerb_ramps(e, &w.street.o);
        let key = &self.key[ei];
        let name = self.street_name(w, ei).to_string();
        let mut mine: Vec<[f64; 2]> = vec![];
        for side in sides {
            let sf = side as f64;
            let Some(band) = self.fband(w, e, sf) else { continue };
            let windows = &ramps[if side > 0 { 0 } else { 1 }];
            let n = 1usize.max((run / spacing).round() as usize);
            let mut chain = Chain { entry: ei as u32, side, compass: d.compass, name: if name.is_empty() { key.clone() } else { name.clone() }, poles: vec![] };
            for k in 0..=n {
                let ideal = run_start + run * k as f64 / n as f64;
                let mut got = None;
                'search: for crown_clear in [true, false] {
                    for &nudge in &h.nudges {
                        if (k == 0 && nudge < 0.0) || (k == n && nudge > 0.0) {
                            continue;
                        }
                        let s = ideal + nudge;
                        if s < run_start || s > run_end {
                            continue;
                        }
                        let Some(g) = self.support_pole_at(w, e, sf, s, &band, windows, &inputs, &supports) else { continue };
                        let legal = |[x, z]: [f64; 2]| {
                            if w.roadway.hit(x, z, comm_offset).is_some()
                                || w.street.streetscape_in_switchback_roadway_at(x, z, comm_offset + 0.25)
                                || w.street.streetscape_in_switchback_terrace_at(x, z, 0.25)
                                || mine.iter().chain(gap_against.iter()).any(|p| (p[0] - x).hypot(p[1] - z) < min_gap)
                            {
                                return false;
                            }
                            let mut hit = false;
                            if crown_clear {
                                inputs.drawn_grid.near(x, z, crown, |j| {
                                    let t = inputs.drawn[j];
                                    if t.tree && (t.x - x).hypot(t.z - z) < crown {
                                        hit = true;
                                    }
                                });
                            }
                            !hit
                        };
                        let site = [g[0], g[2]];
                        if !legal(site) {
                            continue;
                        }
                        let f = e.frame(s, true);
                        let arm = [-f.nx * sf, -f.nz * sf];
                        let (foot, dir) = if w.street.streetscape_in_stairway_at(g[0], g[2], comm_offset) {
                            let Some(moved) = self.stair_pole_site(w, site, comm_offset, arm, |p| {
                                if !legal(p) || w.roadway.ramp_hit(p[0], p[1], comm_offset) {
                                    return None;
                                }
                                self.support_pole_site(w, p[0], p[1], &inputs, &supports)
                            }) else { continue };
                            moved
                        } else {
                            (g, arm)
                        };
                        got = Some((foot, dir, site));
                        break 'search;
                    }
                }
                let Some((g, [rx, rz], service)) = got else { continue };
                mine.push([g[0], g[2]]);
                chain.poles.push(DistPole { service, id: format!("distribution-pole:{key}:{side}:{k}"), x: g[0], z: g[2], base_y: g[1], yaw: (-rz).atan2(rx), rx, rz });
            }
            if !chain.poles.is_empty() {
                out.chains.push(chain);
            }
        }
        out
    }

    /// Distribution entries sharing an end node with `ei`.
    fn dist_neighbours(&self, w: &PropsWorld, ei: usize) -> Vec<usize> {
        let e = &w.street.plan.entries[ei];
        let mut v = vec![];
        for (ni, _) in [e.approach_start, e.approach_end].into_iter().flatten() {
            for app in &w.street.plan.nodes[ni].approaches {
                if app.entry != ei && self.dist[app.entry].is_some() && !v.contains(&app.entry) {
                    v.push(app.entry);
                }
            }
        }
        // and the pieces it continues through a plain joint (no node to meet at).
        for c in if joint_dedupe() { continuations(w, ei) } else { [None, None] }.into_iter().flatten() {
            if self.dist[c].is_some() && !v.contains(&c) {
                v.push(c);
            }
        }
        v
    }

    fn dist_raw(&self, w: &PropsWorld, ei: u32) -> Arc<DistEntry> {
        cached(&self.dist_raw_cache, ei, 16384, || self.plan_dist_entry(w, ei as usize, &[]))
    }

    /// The final chains: a run keeps the lower-quartile spacing from the poles of
    /// every lower-numbered distribution run it meets at a node (their unchecked
    /// plan), as the JS keeps it from every pole planned before it.
    fn dist_final(&self, w: &PropsWorld, ei: u32) -> Arc<DistEntry> {
        cached(&self.dist_cache, ei, 16384, || {
            let mut against: Vec<[f64; 2]> = vec![];
            for nb in self.dist_neighbours(w, ei as usize) {
                if nb < ei as usize {
                    for c in &self.dist_raw(w, nb as u32).chains {
                        against.extend(c.poles.iter().map(|p| [p.x, p.z]));
                    }
                }
            }
            if against.is_empty() {
                return DistEntry { chains: self.dist_raw(w, ei).chains.clone() };
            }
            self.plan_dist_entry(w, ei as usize, &against)
        })
    }

    fn seat_at(p: &DistPole, s: &Seat) -> [f64; 3] {
        let (c, sn) = (p.yaw.cos(), p.yaw.sin());
        [p.x + s.x * c + s.z * sn, p.base_y + s.y, p.z - s.x * sn + s.z * c]
    }

    /// `hang(a, b, kind)`.
    fn hang(&self, a: [f64; 3], b: [f64; 3], kind: WireKind) -> Option<Wire> {
        let h = &self.h;
        let length = (b[0] - a[0]).hypot(b[2] - a[2]);
        if !(length > 0.5) {
            return None;
        }
        let steps = 3usize.max((length / h.sample_step).ceil() as usize);
        let sag = length * (h.support_sag / h.support_spacing);
        let points = (0..=steps)
            .map(|i| {
                let t = i as f64 / steps as f64;
                f3(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t - sag * 4.0 * t * (1.0 - t), a[2] + (b[2] - a[2]) * t)
            })
            .collect();
        Some(Wire { kind, system: WireSystem::None, points, radius_m: self.js.wire_radius(kind) })
    }

    /// `span(p, q)`: the conductors between two poles; false where the JS stops a chain.
    fn dist_span(&self, p: &DistPole, q: &DistPole, out: &mut Vec<Wire>) -> bool {
        let seats = &self.js.seats;
        for s in seats {
            match self.hang(Self::seat_at(p, s), Self::seat_at(q, s), if s.arm == 0 { WireKind::Primary } else { WireKind::Secondary }) {
                Some(wr) => out.push(wr),
                None => return false,
            }
        }
        let comm_offset = self.js.consts["utilityPole"]["shaftRadiusM"].as_f64().unwrap_or(0.0);
        let hardware_from = self.js.consts["utilityPole"]["hardwareFromM"].as_f64().unwrap_or_else(|| seats.last().map(|s| s.y).unwrap_or(0.0));
        let floor = self.std.comm_floor_m;
        let cables = self.h.comm_cables;
        for i in 0..cables {
            let hh = floor + (hardware_from - floor) * i as f64 / cables.max(1) as f64;
            let at = |pole: &DistPole| [pole.x + pole.rx * comm_offset, pole.base_y + hh, pole.z + pole.rz * comm_offset];
            match self.hang(at(p), at(q), WireKind::Comm) {
                Some(wr) => out.push(wr),
                None => return false,
            }
        }
        true
    }

    /// Chains a join may reach (same street name, any entry with an end within reach).
    fn join_candidates(&self, w: &PropsWorld, ei: usize, reach: f64) -> Vec<usize> {
        let e = &w.street.plan.entries[ei];
        let ends = [e.points[0], e.points[e.points.len() - 1]];
        let name = self.street_name(w, ei);
        let mut out = vec![];
        for &o in self.dist_by_name.get(name).map(|v| v.as_slice()).unwrap_or(&[]) {
            let oe = &w.street.plan.entries[o as usize];
            let oends = [oe.points[0], oe.points[oe.points.len() - 1]];
            if o as usize == ei || ends.iter().any(|a| oends.iter().any(|b| (a[0] - b[0]).hypot(a[1] - b[1]) <= reach)) {
                out.push(o as usize);
            }
        }
        out
    }

    /// The wires and poles of one entry's distribution (spans, joins it owns, down guys).
    fn dist_wires(&self, w: &PropsWorld, ei: usize, poles: &mut Vec<OverheadPole>, wires: &mut Vec<Wire>) {
        let de = self.dist_final(w, ei as u32);
        if de.chains.is_empty() {
            return;
        }
        let row = &self.js.consts["utilityPole"];
        let (height, shaft) = (row["heightM"].as_f64().unwrap_or(0.0), row["shaftRadiusM"].as_f64().unwrap_or(0.0));
        let mount = self.std.luminaire_height_m;
        for c in &de.chains {
            for p in &c.poles {
                poles.push(OverheadPole {
                    kind: PoleKind::Distribution,
                    material: PoleMaterial::Wood,
                    pos: [p.x, p.base_y, p.z],
                    yaw: p.yaw,
                    height,
                    radius_base: shaft,
                    radius_top: shaft,
                    arm: Some(PoleArm { pos: [p.x + p.rx * shaft, p.base_y + mount, p.z + p.rz * shaft], yaw: p.yaw }),
                    lamp_standard: false,
                    id: p.id.clone(),
                });
            }
            for i in 0..c.poles.len().saturating_sub(1) {
                if !self.dist_span(&c.poles[i], &c.poles[i + 1], wires) {
                    break;
                }
            }
        }
        // Joins across junctions (`joinSpacings`), each owned by the lower (entry, side) chain.
        let spacing = self.js.consts["distributionSpacingM"].as_f64().unwrap();
        let join_max = spacing * self.h.join_spacings;
        let mut joined: HashSet<String> = HashSet::new();
        for o in self.join_candidates(w, ei, join_max + 1.0) {
            let other = self.dist_final(w, o as u32);
            for a in &de.chains {
                for b in &other.chains {
                    if (b.entry, b.side) == (a.entry, a.side) || a.name != b.name || a.compass != b.compass {
                        continue;
                    }
                    let (lo, hi) = if (a.entry, a.side) < (b.entry, b.side) { (a, b) } else { (b, a) };
                    let mut best: Option<(&DistPole, &DistPole, f64)> = None;
                    for p in [&lo.poles[0], &lo.poles[lo.poles.len() - 1]] {
                        for q in [&hi.poles[0], &hi.poles[hi.poles.len() - 1]] {
                            let gap = (p.x - q.x).hypot(p.z - q.z);
                            if best.is_none_or(|b| gap < b.2) {
                                best = Some((p, q, gap));
                            }
                        }
                    }
                    let Some((p, q, gap)) = best else { continue };
                    if gap > join_max || gap < 1.0 {
                        continue;
                    }
                    joined.insert(p.id.clone());
                    joined.insert(q.id.clone());
                    // Same entry, two kerbs: one pair visit owns it.
                    if (a.entry, a.side) == (lo.entry, lo.side) {
                        self.dist_span(p, q, wires);
                    }
                }
            }
        }
        // Down guys at chain ends no join carries on.
        let Some(top) = self.js.seats.iter().copied().reduce(|a, b| if b.y > a.y { b } else { a }) else { return };
        let guy_r = self.js.wire_radius(WireKind::Guy);
        for c in &de.chains {
            if c.poles.len() < 2 {
                continue;
            }
            let n = c.poles.len();
            for (end, next) in [(&c.poles[0], &c.poles[1]), (&c.poles[n - 1], &c.poles[n - 2])] {
                if joined.contains(&end.id) {
                    continue;
                }
                let (dx, dz) = (end.x - next.x, end.z - next.z);
                let mut l = dx.hypot(dz);
                if l == 0.0 {
                    l = 1.0;
                }
                let lead = top.y * self.h.guy_lead_ratio;
                let (ax, az) = (end.x + dx / l * lead, end.z + dz / l * lead);
                wires.push(Wire { kind: WireKind::Guy, system: WireSystem::None, points: vec![f3(end.x, end.base_y + top.y, end.z), f3(ax, self.footway(w, ax, az), az)], radius_m: guy_r });
            }
        }
    }

    /// Prefer the house's original station. A neighbouring pole can serve it
    /// if the new position is hidden behind another building.
    fn clear_drop(
        w: &PropsWorld,
        house: &DropBuilding,
        poles: &[DistPole],
        first: usize,
        seats: &[Seat],
        spacing: f64,
    ) -> Option<(usize, [f64; 2], [f64; 3])> {
        let mut best = None;
        let mut shortest = f64::INFINITY;
        for i in std::iter::once(first).chain((0..poles.len()).filter(|&i| i != first)) {
            let pole = &poles[i];
            if (pole.x - house.ring[0][0]).abs() > spacing + 60.0 || (pole.z - house.ring[0][1]).abs() > spacing + 60.0 {
                continue;
            }
            for ([x, z], gap) in house.anchors([pole.x, pole.z], true) {
                if !(1.0..=spacing).contains(&gap) {
                    continue;
                }
                for seat in seats {
                    let p = Self::seat_at(pole, seat);
                    let d = [x - p[0], z - p[2]];
                    let len = d[0].hypot(d[1]);
                    if !(1.0..=spacing).contains(&len) || len >= shortest {
                        continue;
                    }
                    // Continue straight into the receiving wall. Turning towards a
                    // concave house's centre can drag the lead through its neighbour.
                    let end = [x + DROP_INSET_M * d[0] / len, z + DROP_INSET_M * d[1] / len];
                    if eo_streetscape::geom2d::point_in_polygon(end, &house.ring)
                        && w.street.buildings.ray_wall([p[0], p[2]], d, len - 1e-6).is_none()
                    {
                        best = Some((i, [x, z], p));
                        shortest = len;
                    }
                }
            }
            if i == first && best.is_some() {
                break;
            }
        }
        best
    }

    /// Service drops from the distribution poles owned by `key`.
    fn service_drops(&self, w: &PropsWorld, key: (i32, i32), near_entries: &[u32], out: &mut Vec<Wire>) {
        let spacing = self.js.consts["distributionSpacingM"].as_f64().unwrap();
        let mut poles: Vec<DistPole> = vec![];
        for &ei in near_entries {
            if self.dist[ei as usize].is_none() {
                continue;
            }
            for c in &self.dist_final(w, ei).chains {
                poles.extend(c.poles.iter().cloned());
            }
        }
        let own: Vec<usize> = (0..poles.len()).filter(|&i| eo_street::tile_key(poles[i].x, poles[i].z) == key).collect();
        if own.is_empty() {
            return;
        }
        let max_arm = self.js.seats.iter().map(|s| s.arm).max().unwrap_or(0);
        let low: Vec<Seat> = self.js.seats.iter().copied().filter(|s| s.arm == max_arm).collect();
        if low.is_empty() {
            return;
        }
        let mut cand: Vec<u32> = vec![];
        let r = spacing + 60.0;
        for &i in &own {
            let p = &poles[i];
            for gz in ((p.z - r) / BUILDING_CELL_M).floor() as i32..=((p.z + r) / BUILDING_CELL_M).floor() as i32 {
                for gx in ((p.x - r) / BUILDING_CELL_M).floor() as i32..=((p.x + r) / BUILDING_CELL_M).floor() as i32 {
                    if let Some(v) = self.building_grid.get(&(gx, gz)) {
                        cand.extend(v.iter().copied());
                    }
                }
            }
        }
        cand.sort_unstable();
        cand.dedup();
        for bi in cand {
            let b = &self.buildings[bi as usize];
            if b.ring.len() < 3 || !(b.height > 0.0) || !(b.levels >= 1.0) {
                continue;
            }
            let p0 = b.ring[0];
            // Assign houses at the surveyed stations, before any stair clearance.
            let mut best: Option<(usize, [f64; 2], f64)> = None;
            for (pi, pole) in poles.iter().enumerate() {
                if (pole.service[0] - p0[0]).abs() > spacing + 60.0 || (pole.service[1] - p0[1]).abs() > spacing + 60.0 {
                    continue;
                }
                for (anchor, gap) in b.anchors(pole.service, false) {
                    if best.is_none_or(|bb| gap < bb.2) {
                        best = Some((pi, anchor, gap));
                    }
                }
            }
            let Some((pi, anchor, gap)) = best else { continue };
            if !(1.0..=spacing).contains(&gap) {
                continue;
            }
            let pole = &poles[pi];
            let moved = pole.service != [pole.x, pole.z];
            let (pi, [x, z], seat_pos) = if moved {
                let Some(route) = Self::clear_drop(w, b, &poles, pi, &low, spacing) else { continue };
                route
            } else {
                let gap = |p: &[f64; 3]| (p[0] - anchor[0]).hypot(p[2] - anchor[1]);
                let seat = low.iter().map(|s| Self::seat_at(pole, s)).min_by(|a, b| gap(a).total_cmp(&gap(b))).unwrap();
                (pi, anchor, seat)
            };
            if !own.contains(&pi) {
                continue;
            }
            let base_y = self.footway(w, x, z);
            // CPUC GO 95 Rule 54.8 / PG&E residential service drop: anchor cleanly at the upper eave /
            // parapet weatherhead (below the pole's crossarm) and inset slightly inside the footprint
            // perimeter so drops never slash across second-storey bay windows or dangle in mid-air.
            let max_drop_h = (seat_pos[1] - base_y - 0.35).max(3.6);
            let attach_h = if b.height <= 11.5 {
                let min_h = 3.6f64.min((b.height - 0.20).max(2.6));
                (b.height - 0.30).min(max_drop_h).max(min_h)
            } else {
                ((b.height / b.levels) * 2.0).min(b.height - 0.35).min(max_drop_h).max(4.5)
            };
            let (cx, cz) = b.ring.iter().fold((0.0, 0.0), |(sx, sz), p| (sx + p[0], sz + p[1]));
            let n = b.ring.len() as f64;
            let (ix, iz) = if moved { (x - seat_pos[0], z - seat_pos[2]) } else { (cx / n - x, cz / n - z) };
            let idist = ix.hypot(iz).max(1e-6);
            let inset = if moved { DROP_INSET_M } else { DROP_INSET_M.min(idist * 0.25) };
            let end = [x + ix / idist * inset, base_y + attach_h, z + iz / idist * inset];
            if let Some(wr) = self.hang(seat_pos, end, WireKind::Drop) {
                out.push(wr);
            }
        }
    }

    // ---- the tile ------------------------------------------------------------

    /// Everything the overhead stands in one 128 m street tile.
    pub fn plan_tile(&self, w: &PropsWorld, key: (i32, i32)) -> OverheadTile {
        let mut out = OverheadTile::default();
        let inside = |x: f64, z: f64| eo_street::tile_key(x, z) == key;
        let mut entries: Vec<u32> = vec![];
        let mut nodes: Vec<u32> = vec![];
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(t) = w.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                    entries.extend(t.spans.iter().map(|s| s.0));
                    nodes.extend(t.nodes.iter().copied());
                }
            }
        }
        entries.sort_unstable();
        entries.dedup();
        nodes.sort_unstable();
        nodes.dedup();
        let take_wires = |src: &[Wire], out: &mut Vec<Wire>| out.extend(src.iter().filter(|wr| owner_of(wr) == key).cloned());
        let standards = lamp_standards();
        for &ei in &entries {
            let s = self.supports(w, ei);
            take_wires(&s.contact, &mut out.wires);
            take_wires(&s.wires, &mut out.wires);
            // the lamps that stand on this ribbon's poles: its own, and its higher-numbered neighbours'.
            let moves: Vec<Arc<Vec<LampMove>>> = if standards && !s.poles.is_empty() {
                std::iter::once(ei as usize).chain(self.lamp_neighbours(w, ei as usize).into_iter().filter(|&x| x > ei as usize)).map(|x| self.lamp_moves(w, x as u32)).collect()
            } else {
                vec![]
            };
            out.poles.extend(s.poles.iter().enumerate().filter(|(_, p)| inside(p.pos[0], p.pos[2])).map(|(pi, p)| OverheadPole { lamp_standard: moves.iter().any(|m| m.iter().any(|m| m.pole_entry == ei && m.pole == pi)), ..p.clone() }));
            out.signs.extend(s.signs.iter().filter(|p| inside(p.pos[0], p.pos[2])).cloned());
            let r = self.rest(w, ei);
            out.signs.extend(r.picket.iter().filter(|p| inside(p.pos[0], p.pos[2])).cloned());
            take_wires(&r.lantern_wires, &mut out.wires);
            out.lanterns.extend(r.lanterns.iter().filter(|l| inside(l.pos[0], l.pos[2])).copied());
            if self.dist[ei as usize].is_some() {
                let d = cached(&self.dist_wire_cache, ei, 16384, || {
                    let (mut poles, mut wires) = (vec![], vec![]);
                    self.dist_wires(w, ei as usize, &mut poles, &mut wires);
                    (poles, wires)
                });
                out.poles.extend(d.0.iter().filter(|p| inside(p.pos[0], p.pos[2])).cloned());
                take_wires(&d.1, &mut out.wires);
            }
        }
        self.service_drops(w, key, &entries, &mut out.wires);
        for &ni in &nodes {
            let np = self.node(w, ni);
            out.poles.extend(np.poles.iter().filter(|p| inside(p.pos[0], p.pos[2])).cloned());
            let start = out.wires.len();
            take_wires(&np.spans, &mut out.wires);
            out.junction_contacts += out.wires[start..].iter()
                .filter(|wire| wire.kind == WireKind::Contact && wire.points.len() >= 2).count();
            out.corner_signs.extend(np.corner_signs.iter().filter(|c| inside(c.pos[0], c.pos[2])).copied());
            out.cabinets.extend(np.cabinet.iter().filter(|c| inside(c.pos[0], c.pos[2])).copied());
        }
        if let Some(l) = self.links.get(&key) {
            out.wires.extend(l.iter().cloned());
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Anchor {
    x: f64,
    z: f64,
    y: f64,
    /// Hung off a standing signal mast.
    host: bool,
    base_y: f64,
    bx: f64,
    bz: f64,
    radius: f64,
}

/// `sidewalkBand`'s furnishing zone.
struct FBand {
    walk: f64,
    furnish_inner: f64,
    furnish_outer: f64,
}

/// A support pole a street light may stand on (`Overhead::lamp_moves`).
struct Cand {
    entry: usize,
    pole: usize,
    pos: [f64; 3],
    side: f64,
    seat: f64,
}

/// A wire end within this of a pole's axis is seated on that pole (a span or bracket wire ends
/// at the shaft; the hangers stand over the contact wires, a lane or more away).
const SEAT_REACH_M: f64 = 0.35;
/// The highest wire seat stays this far under a lamp standard's top (the luminaire arm's root).
const SEAT_UNDER_TOP_M: f64 = 0.3;

/// Two pieces of one street meet at a plain joint when an end of each lies within this of the other's.
const JOINT_M: f64 = 0.05;

/// The pieces continuing a ribbon through a plain joint (an end with no
/// junction node, where another ribbon's end without one lies within
/// `JOINT_M`), at its start and its end: the lowest-numbered such piece.
fn continuations(w: &PropsWorld, ei: usize) -> [Option<usize>; 2] {
    let e = &w.street.plan.entries[ei];
    let mut out = [None, None];
    if e.points.len() < 2 {
        return out;
    }
    for (end, open) in [(0usize, e.approach_start.is_none()), (1, e.approach_end.is_none())] {
        if !open {
            continue;
        }
        let p = if end == 0 { e.points[0] } else { e.points[e.points.len() - 1] };
        let key = eo_street::tile_key(p[0], p[1]);
        for dz in -1..=1 {
            for dx in -1..=1 {
                let Some(t) = w.street.tiles.get(&(key.0 + dx, key.1 + dz)) else { continue };
                for &(c, _) in &t.spans {
                    let c = c as usize;
                    let ce = &w.street.plan.entries[c];
                    if c == ei || ce.points.len() < 2 {
                        continue;
                    }
                    let (a, b) = (ce.points[0], ce.points[ce.points.len() - 1]);
                    let meets = (ce.approach_start.is_none() && (a[0] - p[0]).hypot(a[1] - p[1]) < JOINT_M) || (ce.approach_end.is_none() && (b[0] - p[0]).hypot(b[1] - p[1]) < JOINT_M);
                    if meets && out[end].is_none_or(|o| c < o) {
                        out[end] = Some(c);
                    }
                }
            }
        }
    }
    out
}

/// A wire's owner tile: the midpoint of its end points.
pub fn owner_of(w: &Wire) -> (i32, i32) {
    let (a, b) = (w.points[0], w.points[w.points.len() - 1]);
    eo_street::tile_key((a[0] as f64 + b[0] as f64) / 2.0, (a[2] as f64 + b[2] as f64) / 2.0)
}

fn in_ramp(windows: &[RampWin], s: f64, clear: f64) -> bool {
    windows.iter().any(|w| {
        let lo = (if w.flare_lo.is_finite() { w.flare_lo.min(w.lo) } else { w.lo }) - clear;
        let hi = (if w.flare_hi.is_finite() { w.flare_hi.max(w.hi) } else { w.hi }) + clear;
        s > lo && s < hi
    })
}

/// `stationInYieldSpan(segment, side, s, margin)`.
fn station_in_yield_span(e: &Entry, side: f64, s: f64, margin: f64) -> bool {
    let pad = margin.max(0.0);
    let walk = &e.walk_yield_spans[if side > 0.0 { 0 } else { 1 }];
    walk.iter().chain(e.yield_spans.iter()).any(|sp| s >= sp[0] - pad && s <= sp[1] + pad)
}

/// `observedSegmentSide(overlay, frame, 'N')`.
fn observed_side_n(o: &Overlay, nx: f64, nz: f64) -> f64 {
    let (from, to) = (&o.axis["from"], &o.axis["to"]);
    let (fx, fz, tx, tz) = (from["x"].as_f64().unwrap_or(0.0), from["z"].as_f64().unwrap_or(0.0), to["x"].as_f64().unwrap_or(0.0), to["z"].as_f64().unwrap_or(0.0));
    let mut l = (tx - fx).hypot(tz - fz);
    if l == 0.0 {
        l = 1.0;
    }
    let (ax, az) = ((tx - fx) / l, (tz - fz) / l);
    // N normal (x east, z south): (tz, -tx).
    if nx * az + nz * -ax >= 0.0 { 1.0 } else { -1.0 }
}

/// `Math.round` (half up).
fn js_round(v: f64) -> i64 {
    (v + 0.5).floor() as i64
}

// ---------------------------------------------------------------- shared entry point

type Registry = Mutex<Vec<(usize, Arc<Overhead>)>>;

fn registry() -> &'static Registry {
    static R: OnceLock<Registry> = OnceLock::new();
    R.get_or_init(|| Mutex::new(vec![]))
}

/// Build (or replace) the overhead index of a props world, with the buildings service drops land on.
pub fn install(w: &PropsWorld, buildings: Vec<DropBuilding>) -> Result<Arc<Overhead>> {
    let paths = eo_data::DataPaths::discover()?;
    let std = OverheadStandards::load(&eo_data::CaStandards::load(&paths)?)?;
    let o = Arc::new(Overhead::new(w, Arc::new(OverheadJs::load()?), std, buildings));
    let id = Arc::as_ptr(&w.street) as usize;
    let mut r = registry().lock().unwrap();
    r.retain(|(k, _)| *k != id);
    r.push((id, o.clone()));
    Ok(o)
}

/// Return the already-installed overhead index for `w` without triggering a cold build.
pub(crate) fn try_shared(w: &PropsWorld) -> Option<Arc<Overhead>> {
    let id = Arc::as_ptr(&w.street) as usize;
    let r = registry().lock().unwrap();
    r.iter().find(|(k, _)| *k == id).map(|(_, o)| o.clone())
}

/// Foot `[x, z]` positions of overhead utility/trolley/distribution poles, controller cabinets,
/// and kerbside sign pickets near one 128 m tile.
#[derive(Default)]
pub(crate) struct TileOverheadFootprints {
    pub poles: Vec<[f64; 2]>,
    pub pickets: Vec<[f64; 2]>,
}

/// Overhead footprints near 128 m tile `key` (returns empty when `overhead::install` has not been
/// run on `w` and overhead was never initialized).
pub(crate) fn tile_footprints(w: &PropsWorld, key: (i32, i32)) -> TileOverheadFootprints {
    let Some(o) = try_shared(w) else { return TileOverheadFootprints::default() };
    let t = eo_street::STREET_TILE_M;
    let (x0, z0) = (key.0 as f64 * t - 5.0, key.1 as f64 * t - 5.0);
    let (x1, z1) = ((key.0 + 1) as f64 * t + 5.0, (key.1 + 1) as f64 * t + 5.0);
    let near = |x: f64, z: f64| x >= x0 && x <= x1 && z >= z0 && z <= z1;
    let mut entries: Vec<u32> = Vec::new();
    let mut nodes: Vec<u32> = Vec::new();
    for dz in -1..=1 {
        for dx in -1..=1 {
            if let Some(tile) = w.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                entries.extend(tile.spans.iter().map(|s| s.0));
                nodes.extend(tile.nodes.iter().copied());
            }
        }
    }
    entries.sort_unstable();
    entries.dedup();
    nodes.sort_unstable();
    nodes.dedup();
    let mut out = TileOverheadFootprints::default();
    for &ei in &entries {
        let s = o.supports(w, ei);
        for p in &s.poles {
            if near(p.pos[0], p.pos[2]) {
                out.poles.push([p.pos[0], p.pos[2]]);
            }
        }
        let r = o.rest(w, ei);
        for p in &r.picket {
            if near(p.pos[0], p.pos[2]) {
                out.pickets.push([p.pos[0], p.pos[2]]);
            }
        }
        if o.dist[ei as usize].is_some() {
            let d = cached(&o.dist_wire_cache, ei, 16384, || {
                let (mut poles, mut wires) = (vec![], vec![]);
                o.dist_wires(w, ei as usize, &mut poles, &mut wires);
                (poles, wires)
            });
            for p in &d.0 {
                if near(p.pos[0], p.pos[2]) {
                    out.poles.push([p.pos[0], p.pos[2]]);
                }
            }
        }
    }
    for &ni in &nodes {
        let np = o.node(w, ni);
        for p in &np.poles {
            if near(p.pos[0], p.pos[2]) {
                out.poles.push([p.pos[0], p.pos[2]]);
            }
        }
        if let Some(c) = &np.cabinet {
            if near(c.pos[0], c.pos[2]) {
                out.poles.push([c.pos[0], c.pos[2]]);
            }
        }
    }
    out
}

/// The overhead index of a props world (built on first use; service drops
/// need [`install`] with the city's buildings, else the loader's are read here).
pub fn shared(w: &PropsWorld) -> Arc<Overhead> {
    let id = Arc::as_ptr(&w.street) as usize;
    {
        let r = registry().lock().unwrap();
        if let Some((_, o)) = r.iter().find(|(k, _)| *k == id) {
            return o.clone();
        }
    }
    static BUILD: Mutex<()> = Mutex::new(());
    let _g = BUILD.lock().unwrap();
    {
        let r = registry().lock().unwrap();
        if let Some((_, o)) = r.iter().find(|(k, _)| *k == id) {
            return o.clone();
        }
    }
    let buildings = eo_data::DataPaths::discover().ok().and_then(|p| eo_data::City::load(&p).ok()).map(|c| DropBuilding::from_city(&c.buildings)).unwrap_or_default();
    install(w, buildings).expect("overhead index")
}

/// Everything the street overhead stands in one 128 m street tile (owned by
/// position); with the grade-separated roads (`--structures`), kept clear
/// of them (`clearance::clear_overhead`). The shared index and its caches
/// never see the structures: a world without them gets what it always did.
pub fn plan_tile(w: &PropsWorld, key: (i32, i32)) -> OverheadTile {
    plan_tile_stats(w, key).0
}

/// `plan_tile`, with what keeping clear of the structures did there.
pub fn plan_tile_stats(w: &PropsWorld, key: (i32, i32)) -> (OverheadTile, crate::clearance::ClearStats) {
    let mut t = shared(w).plan_tile(w, key);
    crate::fillmore_geary_props::plan_bridge_catenary(w, key, w.clear_structures(), &mut t);
    let mut stats = crate::clearance::ClearStats::default();
    if let Some(s) = w.clear_structures() {
        crate::clearance::clear_overhead(w, s, key, &mut t, &mut stats);
    }
    (t, stats)
}

#[cfg(test)]
mod chinatown_lamp_tests {
    use super::*;

    #[test]
    fn chinatown_lamp_provenance_matches_shipped_glb() {
        let paths = eo_data::DataPaths::discover().expect("discover repo root");
        let prop = try_load_chinatown_lamp(&paths.repo_root).expect("load chinatown-props-v1.provenance.json");
        assert_eq!(prop.path, "public/assets/street-props/lampGrantDragon-v1.glb");
        let glb = paths.repo_root.join(&prop.path);
        let meta = std::fs::metadata(&glb).expect("shipped lampGrantDragon-v1.glb exists");
        assert_eq!(meta.len(), prop.bytes, "GLB byte length must match provenance");
        assert_eq!(prop.sha256.len(), 64, "SHA-256 hex digest");
    }
}
