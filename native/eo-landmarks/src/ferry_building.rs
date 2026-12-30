//! The San Francisco Ferry Building (1896-1898, A. Page Brown) on the city
//! record it stands for (sf-building-558731934, OSM way 558731934), which
//! the native build drew as a plain box: no Blender is installed for the
//! hand-built pipeline and the earlier browser version's code-built module
//! was never ported (the record is in eo-kit's exclusions, so the kit does
//! not plan it either).
//!
//! Every measured value is read from `data/ferry-building.json`, which names
//! its source: the record's footprint (the sf-city record, OSM, ODbL), the
//! tower's stages from the OSM `building:part` ways (shaft to 43.5 m, the
//! belfry to 50.5 m, the lantern stages, the drum and dome to 70 m, the
//! flagstaff to 83.1 m), the 245 ft tower and the four 22 ft clock dials
//! (Wikipedia; NoeHill's landmark page for the hands), the 16.1 m parapet
//! (OSM part 24460886), the 22 nave arches per frontage (Wikipedia), and the
//! Colusa sandstone's colour (California Division of Mines Bulletin 191).
//! The `inferred` block is every proportion no published drawing gave
//! (storey subdivision, opening sizes, cornice profile, the roof monitor),
//! chosen to fit those measurements.
//!
//! The ground plan: the record's footprint is the scaled plan's (the kit's
//! rule: footprints follow `groundscale`, so the collision footprint and the
//! drawn walls agree), while every element (storeys, arches, windows,
//! cornices, the tower, the dials) stays real size; the frontage carries as
//! many bays of the surveyed bay pitch (the record's length / 22) as fit, so
//! at scale 1 it is the cited 22 per frontage. The tower is moved whole: its
//! surveyed centre on the scaled plan, real size.
//!
//! Construction: the walls are planes with their openings cut (round-arched
//! or flat), each opening with its reveal through the wall, a recessed pane
//! (glazing, a shop front, or a dark void for the belfry), an archivolt band
//! and a keystone; the ground floor of the long fronts is an open arcade with
//! a gallery behind it (ceiling, shop fronts on its back wall, a paved floor);
//! cornices, string courses, pilasters, paired columns, sills and copings are
//! boxes and lathes proud of the wall. Faces turned down or set back take a
//! baked sky occlusion in their vertex colour (the kit finish multiplies it).

use crate::geometry::{Frozen, MeshArrays, Rgb, V3};
use serde::Deserialize;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// The spec, read at run time (`eo_data::tables`; the binaries carry a built-in copy).
pub fn ferry_building_json() -> &'static str {
    eo_data::tables::text("eo-landmarks/data/ferry-building.json").expect("eo-landmarks: data/ferry-building.json")
}

/// The city record the Ferry Building is drawn in place of, without its `sf-building-` prefix.
pub const RECORD: &str = "558731934";

/// Sheet A-01 surveyed 1:1 pavilion & clock-tower dimensions (`--ferry-architecture`),
/// shared at module scope so `eo-render` and `ferry_interior` align column axes, bays,
/// cornice cove, clock dial, and parapet height 1:1.
pub const PAV_V2_PITCH_M: f64 = 9.23;
pub const PAV_V2_COL_OFFSETS_M: [f64; 6] = [-20.66, -13.85, -4.62, 4.62, 13.85, 20.66];
pub const PAV_V2_SIDE_BAY_OFFSETS_M: [f64; 2] = [-17.25, 17.25];
pub const PAV_V2_PORTAL_W_M: f64 = 6.60;
pub const PAV_V2_ARCH_W_M: f64 = 7.00;
pub const PAV_V2_CORNICE: [f64; 2] = [14.90, 15.80];
pub const PAV_V2_PARAPET_TOP_M: f64 = 17.90;
pub const PAV_V2_PEDESTAL_TOP_M: f64 = 1.85;
pub const PAV_V2_DIAL_Y_M: f64 = 37.15;

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Record {
    pub id: String,
    pub north_west: [f64; 2],
    pub north_bay: [f64; 2],
    pub south_bay: [f64; 2],
    pub south_west: [f64; 2],
    /// The entrance pavilion's front: (west line, out, out, west line), north to south.
    pub pavilion: [[f64; 2]; 4],
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Stage {
    pub way: i64,
    pub top_m: f64,
    pub side_m: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Round {
    pub top_m: f64,
    pub diameter_m: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Clock {
    pub dial_diameter_m: f64,
    pub minute_hand_m: f64,
    pub hour_hand_m: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Tower {
    pub centre_surveyed: [f64; 2],
    pub stages: Vec<Stage>,
    pub drum: Round,
    pub dome: Round,
    pub finial_top_m: f64,
    pub flagstaff_top_m: f64,
    pub clock: Clock,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Body {
    pub parapet_top_m: f64,
    pub arches_per_frontage: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Stone {
    pub kit: String,
    pub tint_linear: [f64; 3],
    pub trim_tint_linear: [f64; 3],
    /// The tints before the photo fit (`--no-ferry-photo-frontage` restores them).
    pub prior_tint_linear: [f64; 3],
    pub prior_trim_tint_linear: [f64; 3],
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct TowerFinish {
    pub kit: String,
    pub detail_kit: String,
    pub trim_kit: String,
    pub tint_linear: [f64; 3],
    pub trim_tint_linear: [f64; 3],
    /// The tints before the photo fit (`--no-ferry-photo-frontage` restores them).
    pub prior_tint_linear: [f64; 3],
    pub prior_trim_tint_linear: [f64; 3],
}

impl Stone {
    /// The sandstone's body and trim tints: fitted to the photos, or the prior ones while
    /// `features::ferry_photo_frontage` is off.
    pub fn tints(&self) -> ([f64; 3], [f64; 3]) {
        if crate::features::ferry_photo_frontage() { (self.tint_linear, self.trim_tint_linear) } else { (self.prior_tint_linear, self.prior_trim_tint_linear) }
    }
}

impl TowerFinish {
    /// The tower's finish and trim tints: fitted to the photos, or the prior ones while
    /// `features::ferry_photo_frontage` is off.
    pub fn tints(&self) -> ([f64; 3], [f64; 3]) {
        if crate::features::ferry_photo_frontage() { (self.tint_linear, self.trim_tint_linear) } else { (self.prior_tint_linear, self.prior_trim_tint_linear) }
    }
}

/// The INFERRED proportions (no published elevation drawing).
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Inferred {
    pub plinth_m: f64,
    pub wall_m: f64,
    pub gallery_depth_m: f64,
    pub arcade_arch_width_m: f64,
    pub arcade_spring_m: f64,
    pub gallery_ceiling_m: f64,
    pub string_course: [f64; 2],
    pub upper_arch_width_m: f64,
    pub upper_sill_m: f64,
    pub upper_spring_m: f64,
    pub upper_reveal_m: f64,
    pub pilaster_width_m: f64,
    pub frieze: [f64; 2],
    pub cornice: [f64; 2],
    pub cornice_projection_m: f64,
    pub pavilion_parapet_top_m: f64,
    pub pavilion_arch_width_m: f64,
    pub pavilion_arch_spring_m: f64,
    pub pavilion_arch_pitch_m: f64,
    pub pavilion_upper_arch_width_m: f64,
    pub pavilion_upper_sill_m: f64,
    pub pavilion_upper_spring_m: f64,
    pub pavilion_cornice: [f64; 2],
    pub column_diameter_m: f64,
    pub roof_monitor_width_m: f64,
    pub roof_eave_m: f64,
    pub roof_monitor_foot_m: f64,
    pub roof_clerestory_top_m: f64,
    pub roof_ridge_m: f64,
    pub dial_centre_below_shaft_top_m: f64,
    pub clock_hour: f64,
}

/// The second pass's proportions and finishes (`detail` in the spec; INFERRED
/// unless named): drawn while `features::ferry_building_detail` is on.
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Detail {
    /// The ashlar scan's tile and its courses (polyhaven-sandstone), and the course it is drawn at.
    pub scan_tile_m: f64,
    pub scan_courses_per_tile: f64,
    pub ashlar_course_m: f64,
    /// The scan's variation kept (its wall is rough-dressed; the front's sandstone is rubbed smooth).
    pub ashlar_contrast: f64,
    pub upper_reveal_m: f64,
    /// A reveal's tone where it meets the glass (its face edge is 1): the sky it sees falls off with depth.
    pub reveal_deep_tone: f64,
    pub rustication_proud_m: f64,
    pub rustication_joint_m: f64,
    /// The rusticated piers' tone at their foot (splash and grime), rising to 1 over the lowest courses.
    pub rustication_ground_tone: f64,
    pub keystone_proud_m: f64,
    pub modillion_pitch_m: f64,
    pub modillion_width_m: f64,
    pub modillion_height_m: f64,
    pub crown_mould_m: f64,
    pub plinth_m: f64,
    pub plinth_proud_m: f64,
    pub plinth_linear: [f64; 3],
    /// The plinth's tone where it meets the paving (the contact occlusion), rising to 1 at its top.
    pub plinth_contact_tone: f64,
    /// Rain-washed dirt under the cornice and the sills: the darkest tone, fading to 1.
    pub weather_tone: f64,
    pub streak_length_m: f64,
    pub balustrade_m: f64,
    pub baluster_pitch_m: f64,
    pub baluster_diameter_m: f64,
    pub urn_m: f64,
    /// The gallery shops' lit interiors seen through their glass: the spread of their tone.
    pub shop_tone_spread: [f64; 2],
}

impl Detail {
    /// The ashlar scan's repeat scale: its course drawn at `ashlar_course_m`.
    pub fn ashlar_scale(&self) -> f64 {
        self.ashlar_course_m / (self.scan_tile_m / self.scan_courses_per_tile)
    }
}

/// The third pass (`relief` in the spec; INFERRED unless named): the facade's
/// relief read in light at any distance. Drawn while
/// `features::ferry_building_relief` is on (and the second pass).
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Relief {
    /// The wall's tone right under a cornice's bed mould (the sky the corona
    /// hides from it), rising to 1 over `cornice_occlusion_m`: the shadow line
    /// a cornice draws on its frieze in any light, kept at any distance.
    pub cornice_occlusion_tone: f64,
    pub cornice_occlusion_m: f64,
    /// A reveal's tone at the glass (in place of the second pass's `revealDeepTone`).
    pub reveal_deep_tone: f64,
    /// The glazing's roughness (float glass, nearly a mirror) and its frame:
    /// the perimeter frame's width and how far frame and bars stand off the glass.
    pub glass_roughness: f64,
    pub frame_width_m: f64,
    pub frame_proud_m: f64,
    /// Each light of a window its own room tone (the spread of its multiplier),
    /// a share of them with a pale blind or shade drawn behind the glass and its tone (linear).
    pub light_tone_spread: [f64; 2],
    pub blind_share: f64,
    pub blind_linear: [f64; 3],
    /// The archivolts' voussoirs: each stone's tone within this spread of the band's.
    pub voussoir_tone_spread: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Spec {
    pub schema: String,
    pub sources: std::collections::BTreeMap<String, String>,
    pub record: Record,
    pub tower: Tower,
    pub body: Body,
    pub stone: Stone,
    pub tower_finish: TowerFinish,
    pub inferred: Inferred,
    pub detail: Detail,
    pub relief: Relief,
}

/// The stone finish with the detail pass: the kit finish's scan at the
/// ashlar's course and the dressed face's evenness (`<kit>*<scale>~<contrast>`:
/// eo-render draws the finish with its texture repeat that many times larger
/// and its scan's variation around its mean times the contrast).
pub fn detail_stone_kit() -> &'static str {
    static K: OnceLock<String> = OnceLock::new();
    K.get_or_init(|| format!("{}*{:.3}~{:.3}", spec().stone.kit, spec().detail.ashlar_scale(), spec().detail.ashlar_contrast))
}

/// (`--ferry-architecture`) Smooth dressed Colusa sandstone ashlar at the exact 0.6 m course
/// repeat (`~0.240` contrast; paired with dressed normal/POM calibration in `eo-render/src/cc0.rs`
/// so ashlar coursing reads crisp and architectural rather than rough rock-faced quarry blocks).
pub fn arch_v2_stone_kit() -> &'static str {
    static K: OnceLock<String> = OnceLock::new();
    K.get_or_init(|| format!("{}*{:.3}~0.240", spec().stone.kit, spec().detail.ashlar_scale()))
}

/// The smooth painted off-white clock tower shaft finish with the detail pass.
pub fn detail_tower_kit() -> &'static str {
    static K: OnceLock<String> = OnceLock::new();
    K.get_or_init(|| spec().tower_finish.detail_kit.clone())
}

/// The smooth painted pale-grey clock tower trim finish (cornices, belfry, drum, dome).
pub fn tower_trim_kit() -> &'static str {
    static K: OnceLock<String> = OnceLock::new();
    K.get_or_init(|| spec().tower_finish.trim_kit.clone())
}

/// The spec (`data/ferry-building.json`, read at run time).
pub fn spec() -> &'static Spec {
    static S: OnceLock<Spec> = OnceLock::new();
    S.get_or_init(|| serde_json::from_str(ferry_building_json()).expect("eo-landmarks: data/ferry-building.json does not parse"))
}

/// The west front's direction, north to south (unit world x, z): its record's
/// north-west to south-west corner, the plan frame's `u` (uniform ground scale
/// leaves the direction as it is).
pub fn west_front_u() -> [f64; 2] {
    let r = &spec().record;
    let (dx, dz) = (r.south_west[0] - r.north_west[0], r.south_west[1] - r.north_west[1]);
    let l = dx.hypot(dz);
    [dx / l, dz / l]
}

/// One drawn part: a mesh in one finish.
pub struct Part {
    pub key: &'static str,
    /// The kit finish it is drawn in (`None`: its vertex colour, matte).
    pub kit: Option<&'static str>,
    pub cast: bool,
    /// Laid in the street surface's footway paving (the gallery floor).
    pub footway: bool,
    /// A vertex-colour part's roughness and metalness (unused under a kit finish).
    pub rough: f64,
    pub metal: f64,
    pub mesh: Frozen,
}

/// What `LandmarkSet::add_ferry_building` built, for the load trace.
#[derive(Clone, Debug)]
pub struct Report {
    pub base_y: f64,
    pub length_m: f64,
    pub depth_m: f64,
    pub bays: [usize; 3],
    pub triangles: usize,
    pub ms: f64,
}

pub struct Built {
    pub parts: Vec<Part>,
    /// The floor level the building stands on (the footway datum along its plaza front).
    pub base_y: f64,
    /// Length along the Embarcadero and depth, on the drawn (scaled) plan, m.
    pub length_m: f64,
    pub depth_m: f64,
    /// Bays per long frontage (plaza side wings, bay side).
    pub bays: [usize; 3],
    pub triangles: usize,
}

// --- small vector helpers -------------------------------------------------

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn mul(c: Rgb, k: f64) -> Rgb {
    [c[0] * k, c[1] * k, c[2] * k]
}

/// A wall's face in world terms: how far a world point stands out of it.
#[derive(Clone, Copy)]
struct WRef {
    o: V3,
    n: V3,
}

impl WRef {
    /// How far `p` stands out of the face (the wall's `d`).
    fn d(&self, p: V3) -> f64 {
        (p[0] - self.o[0]) * self.n[0] + (p[2] - self.o[2]) * self.n[2]
    }
}

/// A stable hash of a plan point to [0, 1) (bay-to-bay variation).
fn h01(x: f64, z: f64, salt: i64) -> f64 {
    let (a, b) = ((x * 10.0).round() as i64, (z * 10.0).round() as i64);
    let h = (a.wrapping_mul(73_856_093) ^ b.wrapping_mul(19_349_663) ^ salt.wrapping_mul(83_492_791)).rem_euclid(10_007);
    h as f64 / 10_007.0
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The sky a face sees, baked into its vertex colour: a face turned down
/// sees the ground and the building's own soffits (INFERRED factors).
fn sky(c: Rgb, n: V3) -> Rgb {
    if n[1] < -0.5 { mul(c, 0.62) } else if n[1] > 0.5 { c } else { mul(c, 0.94) }
}

/// A quad a-b-c-d (planar, in order round its edge) facing `want`.
fn quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, col: Rgb, want: V3) {
    let n = cross(sub(b, a), sub(d, a));
    let col = sky(col, want);
    if dot(n, want) >= 0.0 { m.quad(a, b, c, d, col) } else { m.quad(d, c, b, a, col) }
}

fn tri(m: &mut MeshArrays, a: V3, b: V3, c: V3, col: Rgb, want: V3) {
    let n = cross(sub(b, a), sub(c, a));
    let col = sky(col, want);
    if dot(n, want) >= 0.0 { m.tri(a, b, c, col) } else { m.tri(a, c, b, col) }
}

/// The building's plan frame: `u` along the Embarcadero front (north to
/// south), `v` toward the plaza (out of the west front), y up from the floor.
#[derive(Clone, Copy)]
struct Frame {
    o: [f64; 2],
    u: [f64; 2],
    n: [f64; 2],
    base: f64,
}

impl Frame {
    fn at(&self, u: f64, v: f64, y: f64) -> V3 {
        [self.o[0] + self.u[0] * u + self.n[0] * v, self.base + y, self.o[1] + self.u[1] * u + self.n[1] * v]
    }
    /// A plan direction (du, dv) and a vertical component, in world axes.
    fn dir(&self, du: f64, dv: f64, dy: f64) -> V3 {
        [self.u[0] * du + self.n[0] * dv, dy, self.u[1] * du + self.n[1] * dv]
    }
    /// A world plan point in frame (u, v).
    fn local(&self, p: [f64; 2]) -> [f64; 2] {
        let d = [p[0] - self.o[0], p[1] - self.o[1]];
        [d[0] * self.u[0] + d[1] * self.u[1], d[0] * self.n[0] + d[1] * self.n[1]]
    }
}

/// A wall plane in the frame: from `a`, along unit `t`, facing unit `n` (both frame (u, v)).
#[derive(Clone, Copy)]
struct Wall {
    a: [f64; 2],
    t: [f64; 2],
    n: [f64; 2],
    len: f64,
}

impl Wall {
    fn new(a: [f64; 2], b: [f64; 2], n: [f64; 2]) -> Self {
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        Self { a, t: [(b[0] - a[0]) / len, (b[1] - a[1]) / len], n, len }
    }
}

/// A wall opening: centre along the wall, width, sill and spring heights, round-arched or flat.
#[derive(Clone, Copy, Debug)]
struct Op {
    s: f64,
    w: f64,
    sill: f64,
    spring: f64,
    arch: bool,
}

impl Op {
    fn r(&self) -> f64 {
        self.w / 2.0
    }
    fn top(&self) -> f64 {
        if self.arch { self.spring + self.r() } else { self.spring }
    }
    fn l(&self) -> f64 {
        self.s - self.r()
    }
    fn rt(&self) -> f64 {
        self.s + self.r()
    }
}

/// Segments of a semicircular arch (even).
const ARC: usize = 14;

/// What lies behind an opening.
#[derive(Clone, Copy, PartialEq)]
enum Back {
    /// Glazing at the reveal's depth, with mullions.
    Glass,
    /// A shop front at the reveal's depth (door, transom).
    Shop,
    /// A dark recess (the belfry's voids).
    Void,
    /// Nothing: the opening goes through (an arcade into its gallery).
    Open,
}

/// The finishes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum F {
    Stone,
    Trim,
    Tower,
    TowerTrim,
    Plinth,
    Glass,
    Shop,
    Frame,
    Roof,
    Skylight,
    Dial,
    Dark,
    Floor,
    RibbonConcrete,
    RibbonGlass,
    /// (`--ferry-architecture`) Warm cream-painted window sashes, diamond-lattice fanlight tracery,
    /// and roofline flagpoles & flags.
    Sash,
    /// (`--ferry-architecture`) Weathered seafoam-sage steel spandrel, lunette framing & mezzanine
    /// fascia on the bayward east facade (`#849497`, `sheet_08` frames `01`–`05`).
    BayMetal,
    /// (`--ferry-architecture`) Two-sided open-backed `PORT OF SAN FRANCISCO` rooftop crimson neon
    /// tubing: dark structural crimson-red enamel/glass by day (0% daytime glow), AgX-safe vivid
    /// ruby-crimson (`#F0414B`, `[1.0, 0.04, 0.03]`) on both East & West faces at night via `LM_PROJ`.
    Neon,
    /// (`--ferry-architecture`) Crystal-clear transparent glazing (`F_GLASS | F_BLEND`) for the
    /// 3 giant central pavilion 2F arched windows looking straight into the real lit 2F interior.
    PavilionGlass,
    /// (`--ferry-architecture`) Continuous recessed linear LED cove strip tucked directly beneath
    /// the projecting pavilion cornice corona (`y = 15.10 m`), stepping cleanly around all 6 column
    /// resaults (cream-stone albedo by day with 0% daytime glow; razor-sharp `5000K` graze at night).
    CorniceCove,
    /// (`--ferry-architecture`) Live-animatable 4-face tower clock hands emitted at exact `12:00`
    /// in deterministic `[face0_hour, face0_minute, ..., face3_hour, face3_minute]` order (`24`
    /// vertices per hand, `192` vertices total) for real-time rotation via `clock_face_specs`.
    ClockHands,
}

/// key, kit finish (kit-material-specs.json), casts, footway, and a vertex-colour part's roughness and metalness.
/// Every part carries either a shared 4K CC0 kit finish or an explicit `:surface` semantic tag suffix.
type PartSpec = (&'static str, Option<&'static str>, bool, bool, f64, f64);
const PARTS: [PartSpec; 21] = [
    ("stone", None, true, false, 0.0, 0.0),       // main body Colusa sandstone (limestone-ashlar), set below
    ("trim", Some("cast-stone-trim"), true, false, 0.0, 0.0),
    ("tower", None, true, false, 0.0, 0.0),       // smooth painted off-white clock tower, set below
    ("tower-trim", None, true, false, 0.0, 0.0),  // smooth pale-grey clock tower cornices/belfry/dome, set below
    ("plinth", Some("cast-stone"), true, false, 0.0, 0.0),
    // the upper windows: float glass over a dark interior, a dielectric
    // (F0 4 %, n = 1.52) whose reflection is its Fresnel term, nearly smooth.
    ("glass", None, false, false, 0.08, 0.0),
    // the shop fronts in the galleries: glazed marketplace entrances over warm lit interiors.
    ("shop:glass", None, false, false, 0.07, 0.0),
    ("frame", Some("painted-steel"), true, false, 0.0, 0.0),
    // the low-slope roofs either side of the monitor (a dark built-up roof, INFERRED).
    ("roof", Some("asphalt-roof"), true, false, 0.0, 0.0),
    // the nave's skylight: glass over the lit nave, as the windows'.
    ("skylight:glass", None, true, false, 0.08, 0.0),
    ("dial", Some("painted-white"), false, false, 0.0, 0.0),
    ("belfry-void:dark", None, false, false, 0.95, 0.0),
    ("floor:concrete", None, false, true, 0.9, 0.0),
    // The Embarcadero "Ribbon of Light": two pale cool-grey 4K CC0 concrete flanking bands
    // (`footway: true`, wets & puddles in drizzle) framing a single recessed central strip of
    // 0.30 m translucent green-slate glass-block pavers.
    ("ribbon-concrete:concrete", None, false, true, 0.9, 0.0),
    ("ribbon-glass:glass-block", None, false, false, 0.20, 0.0),
    ("sash", Some("painted-white"), true, false, 0.0, 0.0),
    ("bay-metal", Some("painted-steel-light"), true, false, 0.0, 0.0),
    ("neon:emissive-glass", None, false, false, 0.22, 0.0),
    ("pavilion-glass:clear-glass", None, false, false, 0.05, 0.0),
    ("cornice-cove:emissive-glass", None, false, false, 0.25, 0.0),
    ("clock-hands", Some("painted-steel"), true, false, 0.0, 0.0),
];

struct B {
    f: Frame,
    m: Vec<MeshArrays>,
    stone: Rgb,
    trim: Rgb,
    tower: Rgb,
    tower_trim: Rgb,
    /// The second pass (None: the first pass, `--no-ferry-building-detail`).
    dt: Option<Detail>,
    /// The third pass (None: the second pass's output, `--no-facade-relief`).
    rl: Option<Relief>,
    /// Authentic Beaux-Arts architectural pass (`--ferry-architecture`).
    arch_v2: bool,
}

impl B {
    fn mesh(&mut self, k: F) -> &mut MeshArrays {
        &mut self.m[k as usize]
    }
    /// The vertex count of a finish's mesh (a mark for `shade_from`).
    fn mark(&self, k: F) -> usize {
        self.m[k as usize].positions.len() / 3
    }
    /// Multiply the colour of every vertex of finish `k` pushed since `from` by `f(world position)`.
    fn shade_from(&mut self, k: F, from: usize, f: &dyn Fn(V3) -> f64) {
        let m = &mut self.m[k as usize];
        for v in from..m.positions.len() / 3 {
            let s = f([m.positions[3 * v], m.positions[3 * v + 1], m.positions[3 * v + 2]]);
            for c in 0..3 {
                m.colors[3 * v + c] *= s;
            }
        }
    }
    /// Wall `w`'s face in world terms, to read a world point's (s, y, d) back.
    fn wref(&self, w: &Wall) -> WRef {
        WRef { o: self.p(w, 0.0, 0.0, 0.0), n: self.wn(w, 1.0) }
    }
    /// The lit shop interior's tone multiplier of a bay at `s` on `w` (1 with the first pass).
    fn shop_tone(&self, w: &Wall, s: f64) -> f64 {
        match &self.dt {
            Some(d) => {
                let c = self.p(w, s, 0.0, 0.0);
                let [lo, hi] = d.shop_tone_spread;
                lo + (hi - lo) * h01(c[0], c[2], 7)
            }
            None => 1.0,
        }
    }
    fn tone(&self, k: F) -> Rgb {
        match k {
            F::Stone => self.stone,
            // crisp cool slate blue-grey trim over cast-stone-trim's smooth bake.
            F::Trim => self.trim,
            // smooth painted crisp off-white / very pale cool-grey clock tower.
            F::Tower => self.tower,
            F::TowerTrim => self.tower_trim,
            // cool weathered slate-granite base course (darker than the sandstone above).
            F::Plinth => self.dt.as_ref().map(|d| d.plinth_linear).unwrap_or([0.35, 0.42, 0.58]),
            // Under `--ferry-architecture`, pure neutral deep charcoal recess by day (ZERO daytime glow)
            // that illuminates cleanly to crisp 5200K architectural white via `LM_PROJ` belfry flood rig at night.
            F::Dark => if self.arch_v2 { [0.022, 0.024, 0.027] } else { [0.014, 0.015, 0.017] },
            // the room behind the upper windows in daylight (INFERRED: a dim interior seen through it).
            F::Glass => [0.028, 0.032, 0.036],
            // warm inviting marketplace shopfront glazing inside the shadowed arcade loggia.
            F::Shop => [0.165, 0.125, 0.078],
            F::Skylight => [0.06, 0.068, 0.076],
            // Herb Caen Way concrete (`footway: true` -> 4K CC0 street concrete + drizzle puddles,
            // staying cool & above 0.576 luma so cc0_p_plaza stays 0.0). Under `--ferry-architecture`,
            // calibrated to match the adjacent Embarcadero sidewalk (#eceeef) so the scored promenade
            // joins the street sidewalk with zero grey-vs-buff seam cliff while RibbonConcrete stays brighter.
            F::Floor => if self.arch_v2 { [0.825, 0.842, 0.852] } else { [0.71, 0.725, 0.735] },
            // Two pale cool-grey concrete flanking bands of the Ribbon of Light (#c8cbc9 on screen via footway: true,
            // ~1.36x brighter than F::Floor so both bands read crisply while darkening & puddling naturally in drizzle).
            F::RibbonConcrete => [0.965, 0.980, 0.970],
            // Recessed central strip of translucent green-slate glass-block pavers (0.30 m modular tiles).
            F::RibbonGlass => [0.155, 0.205, 0.148],
            // Warm off-white / pale cream painted window sashes & diamond-lattice fanlights
            // matching Ferry_Building_1_2024-02-29.jpeg & 08_Farmers_Market...jpg.
            F::Sash => [0.85, 0.83, 0.77],
            // Weathered seafoam-sage painted steel over `painted-steel-light` (#9aa0a3 -> `#849497`,
            // matching East bayfront lunette framing & mezzanine fascia in `sheet_08` frames `01`–`05`).
            F::BayMetal => [0.64, 0.78, 0.77],
            // Dark structural crimson-red neon glass & channel enamel (`#751615` in daylight, ZERO daytime glow;
            // yields exact `[1.00, 0.04, 0.03]` AgX-safe vivid ruby-crimson `#F0414B` under `LM_PROJ` at night).
            F::Neon => [0.180, 0.0080, 0.0075],
            // Crystal-clear architectural glazing (`F_GLASS | F_BLEND`) for the 3 central pavilion 2F arches.
            F::PavilionGlass => [0.49, 0.63, 0.69],
            // Cream-stone albedo by day (0% daytime glow) catching crisp 5000K horizontal LED graze at night.
            F::CorniceCove => [0.78, 0.76, 0.72],
            _ => [1.0; 3],
        }
    }
    /// A point on wall `w`: `s` along it, height `y`, `d` out of its face.
    fn p(&self, w: &Wall, s: f64, y: f64, d: f64) -> V3 {
        self.f.at(w.a[0] + w.t[0] * s + w.n[0] * d, w.a[1] + w.t[1] * s + w.n[1] * d, y)
    }
    fn wn(&self, w: &Wall, k: f64) -> V3 {
        self.f.dir(w.n[0] * k, w.n[1] * k, 0.0)
    }
    fn wt(&self, w: &Wall, k: f64) -> V3 {
        self.f.dir(w.t[0] * k, w.t[1] * k, 0.0)
    }

    /// A box on wall `w` (s0..s1 along, y0..y1, d0..d1 out of the face); `back`: draw its face toward the wall.
    #[allow(clippy::too_many_arguments)]
    fn wbox(&mut self, k: F, w: &Wall, s: [f64; 2], y: [f64; 2], d: [f64; 2], back: bool, bottom: bool, tone: f64) {
        let col = mul(self.tone(k), tone);
        self.wbox_rgb(k, w, s, y, d, back, bottom, col);
    }

    /// Like [`wbox`], using an explicit linear RGB vertex colour.
    #[allow(clippy::too_many_arguments)]
    fn wbox_rgb(&mut self, k: F, w: &Wall, s: [f64; 2], y: [f64; 2], d: [f64; 2], back: bool, bottom: bool, col: Rgb) {
        let c = |b: &B, i: usize, j: usize, l: usize| b.p(w, s[i], y[j], d[l]);
        let pts: Vec<V3> = (0..8).map(|q| c(self, q & 1, (q >> 1) & 1, (q >> 2) & 1)).collect();
        let (nt, nn, up) = (self.wt(w, 1.0), self.wn(w, 1.0), [0.0, 1.0, 0.0]);
        let neg = |v: V3| [-v[0], -v[1], -v[2]];
        let m = &mut self.m[k as usize];
        // index bits: s (1), y (2), d (4)
        quad(m, pts[4], pts[5], pts[7], pts[6], col, nn); // front (d1)
        if back {
            quad(m, pts[0], pts[1], pts[3], pts[2], col, neg(nn));
        }
        quad(m, pts[1], pts[5], pts[7], pts[3], col, nt); // s1 end
        quad(m, pts[0], pts[4], pts[6], pts[2], col, neg(nt)); // s0 end
        quad(m, pts[2], pts[3], pts[7], pts[6], col, up); // top
        if bottom {
            quad(m, pts[0], pts[1], pts[5], pts[4], col, neg(up));
        }
    }

    /// The face of wall `w` at offset `d`, facing `sign` x its normal, over
    /// s0..s1 and y0..y1, with `ops` cut out (each inside y0..y1).
    #[allow(clippy::too_many_arguments)]
    fn panel(&mut self, k: F, w: &Wall, s: [f64; 2], y: [f64; 2], d: f64, sign: f64, ops: &[Op], tone: f64) {
        let col = mul(self.tone(k), tone);
        let want = self.wn(w, sign);
        let mut ops: Vec<Op> = ops.iter().copied().filter(|o| o.rt() > s[0] && o.l() < s[1]).collect();
        ops.sort_by(|a, b| a.s.total_cmp(&b.s));
        let mut cur = s[0];
        let q = |b: &B, s0: f64, s1: f64, y0: f64, y1: f64| [b.p(w, s0, y0, d), b.p(w, s1, y0, d), b.p(w, s1, y1, d), b.p(w, s0, y1, d)];
        let mut quads: Vec<[V3; 4]> = Vec::new();
        let mut tris: Vec<[V3; 3]> = Vec::new();
        for o in &ops {
            let (l, r) = (o.l().max(s[0]), o.rt().min(s[1]));
            if l > cur + 1e-6 {
                quads.push(q(self, cur, l, y[0], y[1]));
            }
            if o.sill > y[0] + 1e-6 {
                quads.push(q(self, l, r, y[0], o.sill));
            }
            if y[1] > o.top() + 1e-6 {
                quads.push(q(self, l, r, o.top(), y[1]));
            }
            if o.arch {
                // the spandrels: each half fanned from its upper corner.
                let pt = |b: &B, i: usize| {
                    let th = PI - PI * i as f64 / ARC as f64;
                    b.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d)
                };
                let (cl, cr) = (self.p(w, o.l(), o.top(), d), self.p(w, o.rt(), o.top(), d));
                for i in 0..ARC {
                    let corner = if i < ARC / 2 { cl } else { cr };
                    tris.push([corner, pt(self, i), pt(self, i + 1)]);
                }
            }
            cur = r;
        }
        if s[1] > cur + 1e-6 {
            quads.push(q(self, cur, s[1], y[0], y[1]));
        }
        let m = &mut self.m[k as usize];
        for [a, b, c, e] in quads {
            quad(m, a, b, c, e, col, want);
        }
        for [a, b, c] in tris {
            tri(m, a, b, c, col, want);
        }
    }

    /// `panel` in horizontal bands split at `splits`: openings stacked over
    /// one another (an arcade arch under an upper window) each go to the band
    /// holding their middle, so no band's openings share a column.
    #[allow(clippy::too_many_arguments)]
    fn panel_bands(&mut self, k: F, w: &Wall, s: [f64; 2], y: [f64; 2], splits: &[f64], d: f64, ops: &[Op], tone: f64) {
        let mut edges = vec![y[0]];
        edges.extend(splits.iter().copied().filter(|v| *v > y[0] && *v < y[1]));
        edges.push(y[1]);
        for b in edges.windows(2) {
            let mine: Vec<Op> = ops.iter().copied().filter(|o| {
                let m = (o.sill + o.top()) / 2.0;
                m >= b[0] && m < b[1]
            }).collect();
            debug_assert!(mine.iter().all(|o| o.sill >= b[0] - 1e-6 && o.top() <= b[1] + 1e-6), "an opening crosses a band edge");
            self.panel(k, w, s, [b[0], b[1]], d, 1.0, &mine, tone);
        }
    }

    /// An opening's reveal through the wall from d0 (face) to d1 (back): its
    /// jambs, the arch soffit or the lintel, and the sill when `sill`.
    #[allow(clippy::too_many_arguments)]
    fn reveal(&mut self, k: F, w: &Wall, o: &Op, d0: f64, d1: f64, sill: bool, tone: f64) {
        let col = mul(self.tone(k), tone);
        let (nt, up) = (self.wt(w, 1.0), [0.0, 1.0, 0.0]);
        let jl = [self.p(w, o.l(), o.sill, d0), self.p(w, o.l(), o.spring, d0), self.p(w, o.l(), o.spring, d1), self.p(w, o.l(), o.sill, d1)];
        let jr = [self.p(w, o.rt(), o.sill, d0), self.p(w, o.rt(), o.spring, d0), self.p(w, o.rt(), o.spring, d1), self.p(w, o.rt(), o.sill, d1)];
        let sl = [self.p(w, o.l(), o.sill, d0), self.p(w, o.rt(), o.sill, d0), self.p(w, o.rt(), o.sill, d1), self.p(w, o.l(), o.sill, d1)];
        let mut arc: Vec<(V3, V3, V3)> = Vec::new();
        if o.arch {
            for i in 0..ARC {
                let (a0, a1) = (PI - PI * i as f64 / ARC as f64, PI - PI * (i + 1) as f64 / ARC as f64);
                let at = |b: &B, th: f64, d: f64| b.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d);
                let mid = (a0 + a1) / 2.0;
                let inward = {
                    let t = self.wt(w, -mid.cos());
                    [t[0], -mid.sin(), t[2]]
                };
                arc.push((at(self, a0, d0), at(self, a1, d0), inward));
                arc.push((at(self, a1, d1), at(self, a0, d1), inward));
            }
        }
        let lintel = [self.p(w, o.l(), o.spring, d0), self.p(w, o.rt(), o.spring, d0), self.p(w, o.rt(), o.spring, d1), self.p(w, o.l(), o.spring, d1)];
        let m = &mut self.m[k as usize];
        quad(m, jl[0], jl[1], jl[2], jl[3], col, nt);
        quad(m, jr[0], jr[1], jr[2], jr[3], col, [-nt[0], -nt[1], -nt[2]]);
        if sill {
            quad(m, sl[0], sl[1], sl[2], sl[3], col, up);
        }
        if o.arch {
            for pair in arc.chunks_exact(2) {
                let ((a, b, n), (c, e, _)) = (pair[0], pair[1]);
                quad(m, a, b, c, e, mul(col, 0.92), n);
            }
        } else {
            quad(m, lintel[0], lintel[1], lintel[2], lintel[3], col, [0.0, -1.0, 0.0]);
        }
    }

    /// The glazing of a window with the third pass: one pane per light (the
    /// mullions' quarter columns and their rails; the fanlight's three sectors
    /// between its radial bars), each its own room tone or drawn linen blind,
    /// plus subtle per-pane hand-set glass tilt so sky and cloud reflections break
    /// up realistically across the arched lights instead of reading as a flat black sheet.
    fn glass_lights(&mut self, w: &Wall, o: &Op, d: f64, rl: &Relief) {
        let want = self.wn(w, 1.0);
        let wt = self.wt(w, 1.0);
        let base = self.tone(F::Glass);
        let c = self.p(w, o.s, o.spring, 0.0);
        let pick = |i: i64| -> Rgb {
            let h = h01(c[0], c[2], 101 + i);
            if h < rl.blind_share {
                rl.blind_linear
            } else {
                let t = h01(c[0], c[2], 211 + 3 * i);
                mul(base, rl.light_tone_spread[0] + (rl.light_tone_spread[1] - rl.light_tone_spread[0]) * t)
            }
        };
        let pane_nrm = |i: i64| -> V3 {
            let tx = (h01(c[0], c[2], 521 + 7 * i) - 0.5) * 0.04;
            let ty = (h01(c[0], c[2], 643 + 11 * i) - 0.5) * 0.04 + 0.015;
            let nx = want[0] + wt[0] * tx;
            let ny = want[1] + ty;
            let nz = want[2] + wt[2] * tx;
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
            [nx / l, ny / l, nz / l]
        };
        let cols = [o.l(), o.s - o.w / 4.0, o.s, o.s + o.w / 4.0, o.rt()];
        let n = ((o.spring - o.sill) / 0.95).round().max(1.0) as usize;
        let mut quads: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let mut tris: Vec<([V3; 3], Rgb, V3)> = Vec::new();
        let mut i = 0;
        for r in 0..n {
            let (y0, y1) = (o.sill + (o.spring - o.sill) * r as f64 / n as f64, o.sill + (o.spring - o.sill) * (r + 1) as f64 / n as f64);
            for cc in cols.windows(2) {
                let q = [self.p(w, cc[0], y0, d), self.p(w, cc[1], y0, d), self.p(w, cc[1], y1, d), self.p(w, cc[0], y1, d)];
                quads.push((q, pick(i), pane_nrm(i)));
                i += 1;
            }
        }
        if o.arch {
            let ctr = self.p(w, o.s, o.spring, d);
            for k in 0..ARC {
                // the radial bars at 45 and 135 degrees split the fan in three.
                let sector = if 4 * k < ARC { 0 } else if 4 * k < 3 * ARC { 1 } else { 2 };
                let col = pick(100 + sector);
                let nrm = pane_nrm(100 + sector);
                let at = |b: &B, j: usize| {
                    let th = PI - PI * j as f64 / ARC as f64;
                    b.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d)
                };
                tris.push(([ctr, at(self, k), at(self, k + 1)], col, nrm));
            }
        }
        let m = self.mesh(F::Glass);
        for (q, col, nrm) in quads {
            let gn = cross(sub(q[1], q[0]), sub(q[3], q[0]));
            let col = sky(col, want);
            if dot(gn, want) >= 0.0 {
                m.quad_n(q[0], q[1], q[2], q[3], col, nrm);
            } else {
                m.quad_n(q[3], q[2], q[1], q[0], col, nrm);
            }
        }
        for (t, col, nrm) in tris {
            let gn = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let col = sky(col, want);
            let (a, b, c) = if dot(gn, want) >= 0.0 { (t[0], t[1], t[2]) } else { (t[0], t[2], t[1]) };
            let (ia, ib, ic) = (m.vertex(a, nrm, col), m.vertex(b, nrm, col), m.vertex(c, nrm, col));
            m.tri_idx(ia, ib, ic);
        }
    }

    /// Warm glazed marketplace shopfront panes behind the recessed arcade loggia:
    /// divided lower display lights (warm golden interior glow with bay variation)
    /// over a dark kickplate rail, plus sky-catching glazed transom & fanlight panes
    /// with subtle per-pane hand-set tilt so the shadowed arcade reads with depth and warmth.
    fn shop_lights(&mut self, w: &Wall, o: &Op, d: f64, k: f64) {
        let want = self.wn(w, 1.0);
        let wt = self.wt(w, 1.0);
        let base = mul(self.tone(F::Shop), k);
        let c = self.p(w, o.s, o.spring, 0.0);
        let clamp_rgb = |rgb: Rgb| [rgb[0].min(0.92), rgb[1].min(0.92), rgb[2].min(0.92)];
        let pane_nrm = |i: i64| -> V3 {
            let tx = (h01(c[0], c[2], 701 + 7 * i) - 0.5) * 0.036;
            let ty = (h01(c[0], c[2], 823 + 11 * i) - 0.5) * 0.036 + 0.015;
            let nx = want[0] + wt[0] * tx;
            let ny = want[1] + ty;
            let nz = want[2] + wt[2] * tx;
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
            [nx / l, ny / l, nz / l]
        };
        let cols_base = [o.l(), o.s - o.w * 0.32, o.s, o.s + o.w * 0.32, o.rt()];
        let cols_v2 = [o.l(), o.s - o.w * 0.28, o.s + o.w * 0.28, o.rt()];
        let cols: &[f64] = if self.arch_v2 { &cols_v2 } else { &cols_base };
        let kick = (o.sill + if self.arch_v2 { 0.52 } else { 0.45 }).min(o.spring - 0.4);
        let transom = (o.sill + 2.6).min(o.spring);
        // (`--ferry-architecture`) Per-bay marketplace merchant color temperature & interior depth:
        // bakery gold, café espresso amber, bright market ivory, wine/specialty warm bronze — lifted
        // gently so deep shadowed arcade stalls read warmly inhabited rather than dark caves.
        let bay_base = if self.arch_v2 {
            let pick = (h01(c[0], c[2], 911) * 4.0).floor() as usize % 4;
            let palette: [Rgb; 4] = [
                [0.360, 0.248, 0.118],
                [0.295, 0.195, 0.098],
                [0.395, 0.322, 0.205],
                [0.285, 0.172, 0.102],
            ];
            mul(palette[pick], k)
        } else {
            base
        };
        let fascia_top = if self.arch_v2 && o.spring > transom + 0.52 {
            (transom + 0.42).min(o.spring - 0.12)
        } else {
            transom
        };
        let rows: Vec<(f64, f64, Rgb)> = if transom > kick + 0.2 {
            if self.arch_v2 {
                let mid_shelf = kick + (transom - kick) * 0.44;
                let mut r = vec![
                    // Lower foreground counter/shadow depth inside the marketplace bay.
                    (kick, mid_shelf, clamp_rgb(mul(bay_base, 0.66))),
                    // Upper warm lit display shelf / interior shop ceiling bounce.
                    (mid_shelf, transom, clamp_rgb(mul(bay_base, 1.24))),
                ];
                if o.spring > fascia_top + 0.10 {
                    r.push((fascia_top, o.spring, clamp_rgb([bay_base[0] * 0.68, bay_base[1] * 0.72, bay_base[2] * 0.84])));
                }
                r
            } else {
                let mut r = vec![(kick, transom, clamp_rgb(base))];
                if o.spring > transom + 0.15 {
                    r.push((transom, o.spring, clamp_rgb([base[0] * 0.72, base[1] * 0.76, base[2] * 0.88])));
                }
                r
            }
        } else {
            vec![(o.sill, o.spring, clamp_rgb(bay_base))]
        };
        let mut quads: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let mut tris: Vec<([V3; 3], Rgb, V3)> = Vec::new();
        let mut idx = 0i64;
        for (y0, y1, row_col) in rows {
            for cc in cols.windows(2) {
                let var = 0.84 + 0.32 * h01(c[0], c[2], 313 + 5 * idx);
                let col = clamp_rgb(mul(row_col, var));
                let q = [self.p(w, cc[0], y0, d), self.p(w, cc[1], y0, d), self.p(w, cc[1], y1, d), self.p(w, cc[0], y1, d)];
                quads.push((q, col, pane_nrm(idx)));
                idx += 1;
            }
        }
        if o.arch {
            let ctr = self.p(w, o.s, o.spring, d);
            let fan_base: Rgb = [0.085, 0.095, 0.105];
            for j in 0..ARC {
                let sector = if 4 * j < ARC { 0 } else if 4 * j < 3 * ARC { 1 } else { 2 };
                let var = 0.88 + 0.24 * h01(c[0], c[2], 419 + sector);
                let col = clamp_rgb(mul(fan_base, var));
                let nrm = pane_nrm(100 + sector);
                let at = |b: &B, jj: usize| {
                    let th = PI - PI * jj as f64 / ARC as f64;
                    b.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d)
                };
                tris.push(([ctr, at(self, j), at(self, j + 1)], col, nrm));
            }
        }
        let m = self.mesh(F::Shop);
        for (q, col, nrm) in quads {
            let gn = cross(sub(q[1], q[0]), sub(q[3], q[0]));
            let col = sky(col, want);
            if dot(gn, want) >= 0.0 {
                m.quad_n(q[0], q[1], q[2], q[3], col, nrm);
            } else {
                m.quad_n(q[3], q[2], q[1], q[0], col, nrm);
            }
        }
        for (t, col, nrm) in tris {
            let gn = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let col = sky(col, want);
            let (a, b, c) = if dot(gn, want) >= 0.0 { (t[0], t[1], t[2]) } else { (t[0], t[2], t[1]) };
            let (ia, ib, ic) = (m.vertex(a, nrm, col), m.vertex(b, nrm, col), m.vertex(c, nrm, col));
            m.tri_idx(ia, ib, ic);
        }
        if kick > o.sill + 0.05 {
            // Solid low shopfront bulkhead / kickplate rail grounding the glazed marketplace doors.
            self.wbox(F::Frame, w, [o.l(), o.rt()], [o.sill, kick], [d, d + 0.09], false, false, 0.85);
            if self.arch_v2 {
                // Molded bronze display sill cap over the bulkhead & brushed-brass double-door push bars.
                self.wbox(F::Frame, w, [o.l(), o.rt()], [kick - 0.05, kick + 0.02], [d + 0.04, d + 0.12], false, true, 0.96);
                let brass_c: Rgb = [0.64, 0.53, 0.31];
                let up_n = self.wn(w, 1.0);
                for off in [-0.10, 0.10] {
                    let pa = self.p(w, o.s + off, kick + 0.44, d + 0.09);
                    let pb = self.p(w, o.s + off, kick + 0.96, d + 0.09);
                    self.mesh(F::Sash).beam_up(pa, pb, 0.026, 0.032, brass_c, Some(up_n));
                }
            }
        }
        if self.arch_v2 && fascia_top > transom + 0.15 {
            // Recessed interior merchant fascia sign band & bold dark-bronze transom beam (`02_SF_Ferry_Building_interior_4.jpg`).
            let sign_tone = 0.72 + 0.24 * h01(c[0], c[2], 641);
            self.wbox(F::Frame, w, [o.l() + 0.06, o.rt() - 0.06], [transom, fascia_top], [d - 0.02, d + 0.06], false, true, sign_tone);
            self.wbox(F::Frame, w, [o.l(), o.rt()], [transom - 0.04, transom + 0.04], [d + 0.02, d + 0.11], false, true, 0.95);
        }
    }

    /// (`--ferry-architecture`, `sheet_01` frame `03`) Warm travertine & sunlit Great Nave
    /// marketplace concourse seen through the three grand central pavilion entrance portals,
    /// framed by brushed-aluminum/satin-pewter triple glass entrance doors, push-bars & transoms.
    fn central_portal_entry(&mut self, w: &Wall, o: &Op, d: f64) {
        let want = self.wn(w, 1.0);
        let wt = self.wt(w, 1.0);
        let c = self.p(w, o.s, o.spring, 0.0);
        let door_top = (o.sill + 2.68).min(o.spring - 0.45);
        let head_top = (o.sill + 3.86).min(o.spring);
        // Four-bay triple-door + sidelight rhythm matching `sheet_01` frame `03`.
        let cols = [o.l(), o.l() + o.w * 0.22, o.s, o.rt() - o.w * 0.22, o.rt()];
        let pane_nrm = |i: i64| -> V3 {
            let tx = (h01(c[0], c[2], 941 + 7 * i) - 0.5) * 0.028;
            let ty = (h01(c[0], c[2], 977 + 11 * i) - 0.5) * 0.028 + 0.012;
            let nx = want[0] + wt[0] * tx;
            let ny = want[1] + ty;
            let nz = want[2] + wt[2] * tx;
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
            [nx / l, ny / l, nz / l]
        };
        let mut quads: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let mut idx = 0i64;
        // Multi-zone warm lit travertine concourse: tiled floor bounce -> sunlit/lit Great Nave hall -> warm upper clerestory glow.
        let zones: [(f64, f64, Rgb); 3] = [
            (o.sill + 0.24, o.sill + 1.15, [0.36, 0.29, 0.21]),
            (o.sill + 1.15, door_top, [0.56, 0.46, 0.32]),
            (door_top, head_top, [0.49, 0.41, 0.30]),
        ];
        for (zi, (y0, y1, zcol)) in zones.into_iter().enumerate() {
            if y1 <= y0 + 0.08 {
                continue;
            }
            for (ci, cc) in cols.windows(2).enumerate() {
                // Brighter warm central concourse passage in the 2 inner door bays, deeper travertine pier shadow on outer sidelights.
                let bay_k = if ci == 1 || ci == 2 { 1.14 } else { 0.84 };
                let var = 0.93 + 0.14 * h01(c[0], c[2], 503 + 13 * idx + zi as i64);
                let col = mul(zcol, bay_k * var);
                let q = [self.p(w, cc[0], y0, d), self.p(w, cc[1], y0, d), self.p(w, cc[1], y1, d), self.p(w, cc[0], y1, d)];
                quads.push((q, col, pane_nrm(idx)));
                idx += 1;
            }
        }
        let m = self.mesh(F::Shop);
        for (q, col, nrm) in quads {
            let gn = cross(sub(q[1], q[0]), sub(q[3], q[0]));
            let col = sky(col, want);
            if dot(gn, want) >= 0.0 {
                m.quad_n(q[0], q[1], q[2], q[3], col, nrm);
            } else {
                m.quad_n(q[3], q[2], q[1], q[0], col, nrm);
            }
        }
        // Brushed aluminum / satin-bronze perimeter jambs, vertical door stiles, transom bar & push rails (`sheet_01` frame `03`).
        let alum_tone = 0.72; // over F::Sash `[0.85, 0.83, 0.77]` -> crisp satin brushed aluminum-pewter
        self.wbox(F::Sash, w, [o.l(), o.rt()], [o.sill, o.sill + 0.24], [d, d + 0.08], false, false, alum_tone * 0.86);
        self.wbox(F::Sash, w, [o.l(), o.rt()], [door_top - 0.06, door_top + 0.06], [d, d + 0.10], false, true, alum_tone);
        self.wbox(F::Sash, w, [o.l(), o.rt()], [head_top - 0.06, head_top + 0.04], [d, d + 0.10], false, true, alum_tone);
        for &sx in &cols {
            let sw = if (sx - o.l()).abs() < 1e-3 || (sx - o.rt()).abs() < 1e-3 { 0.065 } else { 0.048 };
            self.wbox(F::Sash, w, [sx - sw, sx + sw], [o.sill, head_top], [d, d + 0.09], false, false, alum_tone);
        }
        // Horizontal brushed-metal crash/push bars across the central double glass doors.
        self.wbox(F::Sash, w, [cols[1] + 0.08, cols[2] - 0.08], [1.02, 1.07], [d + 0.06, d + 0.12], false, true, 0.92);
        self.wbox(F::Sash, w, [cols[2] + 0.08, cols[3] - 0.08], [1.02, 1.07], [d + 0.06, d + 0.12], false, true, 0.92);
        // Smooth dressed vestibule reveal trim above the upper transom when `head_top < o.spring`.
        if o.spring > head_top + 0.05 {
            self.wbox(F::Trim, w, [o.l(), o.rt()], [head_top, o.spring], [d - 0.02, d + 0.06], false, true, 0.86);
        }
    }

    /// The opening's own shape as a flat pane at `d` facing out (rectangle and half-disc fan).
    fn pane(&mut self, k: F, w: &Wall, o: &Op, d: f64, tone: f64) {
        if let (F::Glass, Some(rl)) = (k, self.rl.clone()) {
            if (tone - 1.0).abs() < 1e-9 && o.spring - o.sill > 0.5 && o.w > 1.2 {
                self.glass_lights(w, o, d, &rl);
                return;
            }
        }
        if matches!(k, F::Shop) && self.rl.is_some() && o.spring - o.sill > 1.0 && o.w > 1.2 {
            self.shop_lights(w, o, d, tone);
            return;
        }
        let col = mul(self.tone(k), tone);
        let want = self.wn(w, 1.0);
        let r = [self.p(w, o.l(), o.sill, d), self.p(w, o.rt(), o.sill, d), self.p(w, o.rt(), o.spring, d), self.p(w, o.l(), o.spring, d)];
        let c = self.p(w, o.s, o.spring, d);
        let pts: Vec<V3> = (0..=ARC).map(|i| {
            let th = PI - PI * i as f64 / ARC as f64;
            self.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d)
        }).collect();
        let m = &mut self.m[k as usize];
        quad(m, r[0], r[1], r[2], r[3], col, want);
        if o.arch {
            for i in 0..ARC {
                tri(m, c, pts[i], pts[i + 1], col, want);
            }
        }
    }

    /// The band round an arch (`band` wide, `proud` out of the face at `d`) and its keystone.
    fn archivolt_in(&mut self, k_trim: F, w: &Wall, o: &Op, band: f64, proud: f64, d: f64) {
        if !o.arch {
            return;
        }
        let col = self.tone(k_trim);
        let want = self.wn(w, 1.0);
        let (r0, r1) = (o.r(), o.r() + band);
        let mut faces: Vec<([V3; 4], V3)> = Vec::new();
        // with the third pass each voussoir (one per arc step) its own stone's tone.
        let vt: Vec<f64> = {
            let c = self.p(w, o.s, o.spring, 0.0);
            let spread = self.rl.as_ref().map(|r| r.voussoir_tone_spread).unwrap_or(0.0);
            (0..ARC).map(|i| 1.0 + spread * (h01(c[0], c[2], 300 + i as i64) - 0.5) * 2.0 - if i % 2 == 1 { spread * 0.5 } else { 0.0 }).collect()
        };
        for i in 0..ARC {
            let (a0, a1) = (PI - PI * i as f64 / ARC as f64, PI - PI * (i + 1) as f64 / ARC as f64);
            let at = |b: &B, th: f64, r: f64, dd: f64| b.p(w, o.s + r * th.cos(), o.spring + r * th.sin(), dd);
            faces.push(([at(self, a0, r0, d + proud), at(self, a1, r0, d + proud), at(self, a1, r1, d + proud), at(self, a0, r1, d + proud)], want));
            let mid = (a0 + a1) / 2.0;
            let out = {
                let t = self.wt(w, mid.cos());
                [t[0], mid.sin(), t[2]]
            };
            faces.push(([at(self, a0, r1, d), at(self, a1, r1, d), at(self, a1, r1, d + proud), at(self, a0, r1, d + proud)], out));
            faces.push(([at(self, a0, r0, d), at(self, a1, r0, d), at(self, a1, r0, d + proud), at(self, a0, r0, d + proud)], [-out[0], -out[1], -out[2]]));
        }
        let m = &mut self.m[k_trim as usize];
        for (j, ([a, b, c, e], n)) in faces.into_iter().enumerate() {
            quad(m, a, b, c, e, mul(col, vt[j / 3]), n);
        }
        // the keystone, and the impost blocks the band springs from.
        let kw = (o.w * 0.11).clamp(0.3, 0.7);
        match self.dt.as_ref().map(|t| t.keystone_proud_m) {
            Some(kp) => {
                // a projecting keystone that casts its own shadow: its foot in the
                // band, its head over it, a capping slab a little wider on top.
                self.wbox(k_trim, w, [o.s - kw / 2.0, o.s + kw / 2.0], [o.top() - band * 0.7, o.top() + band * 1.5], [d, d + kp], false, true, 1.0);
                self.wbox(k_trim, w, [o.s - kw / 2.0 - 0.05, o.s + kw / 2.0 + 0.05], [o.top() + band * 1.5, o.top() + band * 1.5 + 0.1], [d, d + kp + 0.04], false, true, 1.0);
            }
            None => self.wbox(k_trim, w, [o.s - kw / 2.0, o.s + kw / 2.0], [o.top() - band * 0.4, o.top() + band * 1.25], [d, d + proud + 0.06], false, true, 1.0),
        }
        for s in [o.l() - band, o.rt()] {
            self.wbox(k_trim, w, [s, s + band], [o.spring - band * 0.7, o.spring], [d, d + proud], false, true, 1.0);
        }
    }

    /// Mullions and transoms of a glazed or shop opening at the pane's depth `d`.
    fn mullions(&mut self, w: &Wall, o: &Op, d: f64, shop: bool) {
        self.mullions_in(F::Sash, w, o, d, shop);
    }

    fn mullions_in(&mut self, arch_mat: F, w: &Wall, o: &Op, d: f64, shop: bool) {
        if self.arch_v2 && !shop && o.w >= 1.5 {
            self.mullions_arch_v2(arch_mat, w, o, d, if o.w > 5.0 { 5 } else { 3 });
            return;
        }
        let proud = self.rl.as_ref().map(|r| r.frame_proud_m).unwrap_or(0.07);
        let fw = self.rl.as_ref().map(|r| r.frame_width_m).unwrap_or(0.1);
        let (bw, dd) = (0.08, [d, d + proud]);
        // divided lights (INFERRED: quarter-width lights about a metre tall); a shop front's door and side lights.
        let verticals = if shop { vec![o.s - o.w * 0.32, o.s, o.s + o.w * 0.32] } else { vec![o.s - o.w / 4.0, o.s, o.s + o.w / 4.0] };
        let arc_y = |x: f64| if o.arch { o.spring + (o.r() * o.r() - (x - o.s).powi(2)).max(0.0).sqrt() } else { o.spring };
        for x in verticals {
            let top = arc_y(x);
            self.wbox(F::Frame, w, [x - bw / 2.0, x + bw / 2.0], [o.sill, top - 0.02], dd, false, false, 1.0);
        }
        let rails: Vec<f64> = if shop {
            vec![o.sill + 2.6, o.spring]
        } else {
            let n = ((o.spring - o.sill) / 0.95).round().max(1.0) as usize;
            (1..=n).map(|k| o.sill + (o.spring - o.sill) * k as f64 / n as f64).collect()
        };
        for y in rails {
            if y > o.sill + 0.1 && y <= o.spring + 1e-6 {
                self.wbox(F::Frame, w, [o.l(), o.rt()], [y - bw / 2.0, y + bw / 2.0], dd, false, true, 1.0);
            }
        }
        // perimeter frame
        self.wbox(F::Frame, w, [o.l(), o.l() + fw], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(F::Frame, w, [o.rt() - fw, o.rt()], [o.sill, o.spring], dd, false, false, 1.0);
        if self.rl.is_some() {
            // the sill rail of the frame, and the frame round the fanlight's curve.
            self.wbox(F::Frame, w, [o.l(), o.rt()], [o.sill, o.sill + fw], dd, false, true, 1.0);
            if o.arch {
                let col = self.tone(F::Frame);
                let up = self.wn(w, 1.0);
                for i in 0..ARC {
                    let at = |b: &B, j: usize, r: f64| {
                        let th = PI - PI * j as f64 / ARC as f64;
                        b.p(w, o.s + r * th.cos(), o.spring + r * th.sin(), d + proud / 2.0)
                    };
                    let (a, c) = (at(self, i, o.r() - fw / 2.0), at(self, i + 1, o.r() - fw / 2.0));
                    self.mesh(F::Frame).beam_up(a, c, fw, proud, col, Some(up));
                }
            }
        }
        if o.arch {
            // two radial bars in the fanlight
            for th in [PI / 4.0, 3.0 * PI / 4.0] {
                let a = self.p(w, o.s, o.spring, d + 0.035);
                let b = self.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d + 0.035);
                let up = self.wn(w, 1.0);
                let col = self.tone(F::Frame);
                self.mesh(F::Frame).beam_up(a, b, bw, 0.07, col, Some(up));
            }
        }
    }

    /// (`--ferry-architecture`) Authentic painted Beaux-Arts window frames (`F::Sash` warm cream on
    /// the Colusa sandstone West facade, `F::BayMetal` weathered seafoam-sage `#849497` on East bayfront
    /// lunettes): `cols` vertical casement bays, heavy springline & casement transoms, curved outer &
    /// inner arch rings, and intersecting +/-45-deg diagonal diamond-lattice fanlight tracery.
    fn mullions_arch_v2(&mut self, mat: F, w: &Wall, o: &Op, d: f64, cols: usize) {
        let proud = self.rl.as_ref().map(|r| r.frame_proud_m).unwrap_or(0.11);
        let fw = self.rl.as_ref().map(|r| r.frame_width_m).unwrap_or(0.13);
        let dd = [d, d + proud];
        let cols = cols.max(2);
        // Perimeter jambs & sill rail.
        self.wbox(mat, w, [o.l(), o.l() + fw], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(mat, w, [o.rt() - fw, o.rt()], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(mat, w, [o.l(), o.rt()], [o.sill, o.sill + fw], dd, false, true, 1.0);
        // Vertical casement mullions (stopping cleanly at the springline transom!).
        let mw = if cols >= 5 { 0.11 } else { 0.13 };
        for k in 1..cols {
            let x = o.l() + o.w * (k as f64 / cols as f64);
            self.wbox(mat, w, [x - mw * 0.5, x + mw * 0.5], [o.sill, o.spring], dd, false, false, 1.0);
        }
        // Heavy springline transom + upper casement transom bar (matching 08_Farmers_Market...jpg).
        let spring_h = if o.w > 5.0 { 0.22 } else { 0.18 };
        self.wbox(mat, w, [o.l(), o.rt()], [o.spring - spring_h * 0.5, o.spring + spring_h * 0.5], [d, d + proud + 0.03], false, true, 1.0);
        let h_rect = o.spring - o.sill;
        if h_rect > 1.8 {
            let trans_y = o.sill + h_rect * 0.64;
            self.wbox(mat, w, [o.l(), o.rt()], [trans_y - 0.045, trans_y + 0.045], [d, d + proud * 0.85], false, true, 1.0);
            if h_rect > 3.5 {
                let low_y = o.sill + h_rect * 0.30;
                self.wbox(mat, w, [o.l(), o.rt()], [low_y - 0.04, low_y + 0.04], [d, d + proud * 0.8], false, true, 1.0);
            }
        }
        if o.arch {
            self.fanlight_diamond_tracery(w, o, d, proud, fw, mat);
        }
    }

    /// (`--ferry-architecture`) Diagonal diamond-lattice fanlight tracery + concentric arch ring
    /// clipped cleanly inside the semicircular arch `(o.s, o.spring, r = o.r())`, using lean 3-face
    /// bars (front + 2 side cheeks, skipping hidden glass-side backs and end caps: 6 tris/bar).
    fn fanlight_diamond_tracery(&mut self, w: &Wall, o: &Op, d: f64, proud: f64, fw: f64, mat: F) {
        let col = self.tone(mat);
        let front_n = self.wn(w, 1.0);
        let r = o.r();
        // Lean 3-face bar on wall `w` between 2D wall-plane coordinates `(s0, y0)` and `(s1, y1)`.
        let emit_bar = |b: &mut B, s0: f64, y0: f64, s1: f64, y1: f64, width: f64, depth_p: f64| {
            let (ds, dy) = (s1 - s0, y1 - y0);
            let l = ds.hypot(dy);
            if l < 1e-4 {
                return;
            }
            let (ps, py) = (-dy / l * width * 0.5, ds / l * width * 0.5);
            let d0 = d;
            let d1 = d + depth_p;
            let a0 = b.p(w, s0 - ps, y0 - py, d0);
            let a1 = b.p(w, s0 + ps, y0 + py, d0);
            let b0 = b.p(w, s1 - ps, y1 - py, d0);
            let b1 = b.p(w, s1 + ps, y1 + py, d0);
            let fa0 = b.p(w, s0 - ps, y0 - py, d1);
            let fa1 = b.p(w, s0 + ps, y0 + py, d1);
            let fb0 = b.p(w, s1 - ps, y1 - py, d1);
            let fb1 = b.p(w, s1 + ps, y1 + py, d1);
            let side_t = b.wt(w, ps);
            let sn = [side_t[0], py, side_t[2]];
            let m = b.mesh(mat);
            quad(m, fa0, fb0, fb1, fa1, col, front_n);
            quad(m, a1, b1, fb1, fa1, mul(col, 0.88), sn);
            quad(m, a0, b0, fb0, fa0, mul(col, 0.88), [-sn[0], -sn[1], -sn[2]]);
        };
        let outer_segs = if r > 2.4 { 10usize } else { 8usize };
        let inner_segs = if r > 2.4 { 8usize } else { 6usize };
        for (ring_r, rw, rd, segs) in [(r - fw * 0.45, fw, proud, outer_segs), (r * 0.56, 0.065, proud * 0.72, inner_segs)] {
            for i in 0..segs {
                let th0 = PI - PI * i as f64 / segs as f64;
                let th1 = PI - PI * (i + 1) as f64 / segs as f64;
                emit_bar(
                    self,
                    o.s + ring_r * th0.cos(),
                    o.spring + ring_r * th0.sin(),
                    o.s + ring_r * th1.cos(),
                    o.spring + ring_r * th1.sin(),
                    rw,
                    rd,
                );
            }
        }
        // Intersecting +45 deg and -45 deg diagonal lattice muntins clipped to y >= 0, x^2 + y^2 <= r_in^2.
        let r_in = (r - fw * 0.5).max(0.2);
        let pitch = if r > 2.4 { 0.68 } else { 0.86 };
        let bar_w = if r > 2.4 { 0.055 } else { 0.048 };
        let bar_d = proud * 0.65;
        let max_k = ((r_in * 1.41421356) / pitch).floor() as i32;
        for sign in [-1.0_f64, 1.0_f64] {
            for k in -max_k..=max_k {
                let c = (k as f64 + 0.5) * pitch * 1.41421356;
                let disc = 2.0 * r_in * r_in - c * c;
                if disc <= 1e-4 {
                    continue;
                }
                let root = disc.sqrt();
                let mut x0 = (-sign * c - root) * 0.5;
                let mut x1 = (-sign * c + root) * 0.5;
                if x0 > x1 {
                    std::mem::swap(&mut x0, &mut x1);
                }
                let (mut y0, mut y1) = (sign * x0 + c, sign * x1 + c);
                if y0 < 0.0 && y1 < 0.0 {
                    continue;
                }
                if y0 < 0.0 {
                    x0 = -sign * c;
                    y0 = 0.0;
                }
                if y1 < 0.0 {
                    x1 = -sign * c;
                    y1 = 0.0;
                }
                if (x1 - x0).hypot(y1 - y0) < 0.25 {
                    continue;
                }
                emit_bar(self, o.s + x0, o.spring + y0, o.s + x1, o.spring + y1, bar_w, bar_d);
            }
        }
    }

    /// (`--ferry-architecture`) Diagonal-cross cream muntin sash for the flanking pavilion triple windows.
    fn triple_window_sash(&mut self, w: &Wall, o: &Op, d: f64) {
        let proud = 0.10;
        let fw = 0.09;
        let dd = [d, d + proud];
        self.wbox(F::Sash, w, [o.l(), o.l() + fw], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(F::Sash, w, [o.rt() - fw, o.rt()], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(F::Sash, w, [o.l(), o.rt()], [o.sill, o.sill + fw], dd, false, true, 1.0);
        self.wbox(F::Sash, w, [o.l(), o.rt()], [o.spring - fw, o.spring], dd, false, true, 1.0);
        let ym = (o.sill + o.spring) * 0.5;
        self.wbox(F::Sash, w, [o.l(), o.rt()], [ym - 0.035, ym + 0.035], [d, d + proud * 0.8], false, true, 1.0);
        let col = self.tone(F::Sash);
        let up = self.wn(w, 1.0);
        // Crisp diamond/X muntin lattice matching the flanking pavilion windows in Ferry_Building_1_2024-02-29.jpeg.
        for (ya, yb) in [(o.sill + fw, ym), (ym, o.spring - fw)] {
            let p00 = self.p(w, o.l() + fw, ya, d + 0.04);
            let p11 = self.p(w, o.rt() - fw, yb, d + 0.04);
            let p10 = self.p(w, o.rt() - fw, ya, d + 0.04);
            let p01 = self.p(w, o.l() + fw, yb, d + 0.04);
            self.mesh(F::Sash).beam_up(p00, p11, 0.038, 0.05, col, Some(up));
            self.mesh(F::Sash).beam_up(p10, p01, 0.038, 0.05, col, Some(up));
        }
    }

    /// (`--ferry-architecture`, Sheet A-01) Crystal-clear transparent glazing (`F::PavilionGlass`)
    /// + ultra-fine white steel Beaux-Arts filigree (`F::Sash`) for the 3 giant central pavilion
    /// 2F arched windows (`7.00 m` wide, `sill = 6.20 m`, `spring = 9.30 m`, `crown = 12.80 m`):
    /// 6 tall clear vertical panes below the springline transom, plus concentric arch rings,
    /// horizontal/vertical steel muntins (`~0.75 m` grid) and dense `±45°` diagonal cross-lattice
    /// filigree (`0.62 m` diamond spacing) in the semicircular fanlight.
    fn pavilion_arch_filigree(&mut self, w: &Wall, o: &Op, d: f64) {
        // 1. Crystal-clear transparent glass pane (`F::PavilionGlass`, `F_GLASS | F_BLEND`).
        let want = self.wn(w, 1.0);
        let glass_col = self.tone(F::PavilionGlass);
        {
            let r = [
                self.p(w, o.l(), o.sill, d),
                self.p(w, o.rt(), o.sill, d),
                self.p(w, o.rt(), o.spring, d),
                self.p(w, o.l(), o.spring, d),
            ];
            let ctr = self.p(w, o.s, o.spring, d);
            let pts: Vec<V3> = (0..=ARC)
                .map(|i| {
                    let th = PI - PI * i as f64 / ARC as f64;
                    self.p(w, o.s + o.r() * th.cos(), o.spring + o.r() * th.sin(), d)
                })
                .collect();
            let mg = self.mesh(F::PavilionGlass);
            quad(mg, r[0], r[1], r[2], r[3], glass_col, want);
            for i in 0..ARC {
                tri(mg, ctr, pts[i], pts[i + 1], glass_col, want);
            }
        }

        // 2. Ultra-fine white steel filigree (`F::Sash`) proud of the transparent glass.
        let proud = 0.095;
        let fw = 0.095;
        let dd = [d, d + proud];
        // Perimeter jambs & sill rail.
        self.wbox(F::Sash, w, [o.l(), o.l() + fw], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(F::Sash, w, [o.rt() - fw, o.rt()], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(F::Sash, w, [o.l(), o.rt()], [o.sill, o.sill + fw], dd, false, true, 1.0);
        // 5 slender vertical steel mullions dividing the 7.00 m span into 6 tall clear vertical panes.
        let cols = 6usize;
        let mw = 0.062;
        for k in 1..cols {
            let x = o.l() + o.w * (k as f64 / cols as f64);
            self.wbox(F::Sash, w, [x - mw * 0.5, x + mw * 0.5], [o.sill, o.spring], dd, false, false, 1.0);
        }
        // Springline transom bar + slim intermediate lower & upper horizontal transoms.
        self.wbox(F::Sash, w, [o.l(), o.rt()], [o.spring - 0.08, o.spring + 0.08], [d, d + proud + 0.025], false, true, 1.0);
        for ty in [o.sill + 0.54, o.spring - 0.66] {
            self.wbox(F::Sash, w, [o.l(), o.rt()], [ty - 0.024, ty + 0.024], [d, d + proud * 0.80], false, true, 1.0);
        }

        // Lean 3-face filigree bar helper (`6 tris/bar`) for concentric rings, H/V grid & ±45° lattice.
        let col = self.tone(F::Sash);
        let emit_bar = |b: &mut B, s0: f64, y0: f64, s1: f64, y1: f64, width: f64, depth_p: f64| {
            let (ds, dy) = (s1 - s0, y1 - y0);
            let l = ds.hypot(dy);
            if l < 1e-4 {
                return;
            }
            let (ps, py) = (-dy / l * width * 0.5, ds / l * width * 0.5);
            let (d0, d1) = (d, d + depth_p);
            let a0 = b.p(w, s0 - ps, y0 - py, d0);
            let a1 = b.p(w, s0 + ps, y0 + py, d0);
            let b0 = b.p(w, s1 - ps, y1 - py, d0);
            let b1 = b.p(w, s1 + ps, y1 + py, d0);
            let fa0 = b.p(w, s0 - ps, y0 - py, d1);
            let fa1 = b.p(w, s0 + ps, y0 + py, d1);
            let fb0 = b.p(w, s1 - ps, y1 - py, d1);
            let fb1 = b.p(w, s1 + ps, y1 + py, d1);
            let side_t = b.wt(w, ps);
            let sn = [side_t[0], py, side_t[2]];
            let m = b.mesh(F::Sash);
            quad(m, fa0, fb0, fb1, fa1, col, want);
            quad(m, a1, b1, fb1, fa1, mul(col, 0.88), sn);
            quad(m, a0, b0, fb0, fa0, mul(col, 0.88), [-sn[0], -sn[1], -sn[2]]);
        };

        let r = o.r();
        // Concentric outer & inner semicircular arch rings.
        for (ring_r, rw, rd, segs) in [(r - fw * 0.45, fw * 0.88, proud, 14usize), (r * 0.58, 0.052, proud * 0.72, 10usize)] {
            for i in 0..segs {
                let th0 = PI - PI * i as f64 / segs as f64;
                let th1 = PI - PI * (i + 1) as f64 / segs as f64;
                emit_bar(
                    self,
                    o.s + ring_r * th0.cos(),
                    o.spring + ring_r * th0.sin(),
                    o.s + ring_r * th1.cos(),
                    o.spring + ring_r * th1.sin(),
                    rw,
                    rd,
                );
            }
        }

        let r_in = (r - fw * 0.5).max(0.2);
        let grid_w = 0.044;
        let bar_d = proud * 0.65;
        // Vertical fanlight muntins aligned cleanly with the 5 lower mullions.
        for k in 1..cols {
            let x = o.l() + o.w * (k as f64 / cols as f64);
            let dx = x - o.s;
            let disc = r_in * r_in - dx * dx;
            if disc > 0.04 {
                emit_bar(self, x, o.spring, x, o.spring + disc.sqrt(), grid_w, bar_d);
            }
        }
        // Horizontal fanlight muntins (~0.75 m vertical rhythm).
        for y_rel in [0.75_f64, 1.50, 2.25, 2.95] {
            let disc = r_in * r_in - y_rel * y_rel;
            if disc > 0.09 {
                let half_x = disc.sqrt();
                emit_bar(self, o.s - half_x, o.spring + y_rel, o.s + half_x, o.spring + y_rel, grid_w, bar_d);
            }
        }
        // Dense ±45° diagonal cross-lattice filigree (~0.62 m diamond spacing, 0.048 m bars).
        let pitch = 0.62;
        let diag_w = 0.048;
        let max_k = ((r_in * 1.41421356) / pitch).floor() as i32;
        for sign in [-1.0_f64, 1.0_f64] {
            for k in -max_k..=max_k {
                let c = (k as f64 + 0.5) * pitch * 1.41421356;
                let disc = 2.0 * r_in * r_in - c * c;
                if disc <= 1e-4 {
                    continue;
                }
                let root = disc.sqrt();
                let mut x0 = (-sign * c - root) * 0.5;
                let mut x1 = (-sign * c + root) * 0.5;
                if x0 > x1 {
                    std::mem::swap(&mut x0, &mut x1);
                }
                let (mut y0, mut y1) = (sign * x0 + c, sign * x1 + c);
                if y0 < 0.0 && y1 < 0.0 {
                    continue;
                }
                if y0 < 0.0 {
                    x0 = -sign * c;
                    y0 = 0.0;
                }
                if y1 < 0.0 {
                    x1 = -sign * c;
                    y1 = 0.0;
                }
                if (x1 - x0).hypot(y1 - y0) < 0.25 {
                    continue;
                }
                emit_bar(self, o.s + x0, o.spring + y0, o.s + x1, o.spring + y1, diag_w, bar_d);
            }
        }
    }

    /// (`--ferry-architecture`, Sheet A-01) Real 3D recessed architectural 2F pavilion gallery room
    /// directly behind the 3 transparent arched windows (`d = -0.85 .. -6.60`, `y = 5.55..13.50 m`):
    /// warm travertine mezzanine deck, coffered cream-plaster ceiling & curved arch soffits,
    /// warm stone rear/divider walls with recessed interior archways, dark steel truss ties &
    /// interior mezzanine guardrail, and glowing warm-white suspended pendant globes.
    fn pavilion_2f_gallery_room(&mut self, w: &Wall, main_c: [f64; 3], mid: f64) {
        let s_lo = (mid - 13.55).max(0.4);
        let s_hi = (mid + 13.55).min(w.len - 0.4);
        let d_front = -0.85;
        let d_back = -6.60;
        let y_floor = 5.55;
        let y_ceil = 13.50;
        let want_out = self.wn(w, 1.0);
        let nt = self.wt(w, 1.0);
        let up = [0.0, 1.0, 0.0];
        let down = [0.0, -1.0, 0.0];

        // 1. Warm travertine mezzanine floor deck (`y = 5.55 m`) & cream-plaster coffered ceiling (`y = 13.50 m`).
        let floor_col = mul(self.tone(F::Stone), 0.90);
        let ceil_col: Rgb = [0.92, 0.87, 0.78];
        let wall_col = mul(self.tone(F::Stone), 0.94);
        let q_fl = [
            self.p(w, s_lo, y_floor, d_back),
            self.p(w, s_hi, y_floor, d_back),
            self.p(w, s_hi, y_floor, d_front),
            self.p(w, s_lo, y_floor, d_front),
        ];
        quad(self.mesh(F::Stone), q_fl[0], q_fl[1], q_fl[2], q_fl[3], floor_col, up);
        let q_cl = [
            self.p(w, s_lo, y_ceil, d_front),
            self.p(w, s_hi, y_ceil, d_front),
            self.p(w, s_hi, y_ceil, d_back),
            self.p(w, s_lo, y_ceil, d_back),
        ];
        quad(self.mesh(F::Sash), q_cl[0], q_cl[1], q_cl[2], q_cl[3], ceil_col, down);

        // 2. End walls (`s_lo`, `s_hi`) facing inward across the gallery room.
        for (sx, sign) in [(s_lo, 1.0_f64), (s_hi, -1.0_f64)] {
            let qw = [
                self.p(w, sx, y_floor, d_back),
                self.p(w, sx, y_floor, d_front),
                self.p(w, sx, y_ceil, d_front),
                self.p(w, sx, y_ceil, d_back),
            ];
            quad(self.mesh(F::Stone), qw[0], qw[1], qw[2], qw[3], mul(wall_col, 0.88), [nt[0] * sign, 0.0, nt[2] * sign]);
        }

        // 3. Warm stone rear wall (`d = -6.60 m`) with 3 classical recessed arched openings aligned to `main_c`.
        let rear_wall = Wall { a: [w.a[0] + w.n[0] * d_back, w.a[1] + w.n[1] * d_back], ..*w };
        let rear_ops: Vec<Op> = main_c
            .iter()
            .map(|&mc| Op { s: mc, w: 4.40, sill: y_floor, spring: 9.10, arch: true })
            .collect();
        self.panel(F::Stone, &rear_wall, [s_lo, s_hi], [y_floor, y_ceil], 0.0, 1.0, &rear_ops, 0.94);
        for ro in &rear_ops {
            self.reveal(F::Stone, &rear_wall, ro, 0.0, -0.75, false, 0.72);
            // Warm deep-recessed interior backdrop behind each rear archway so rooms show multi-layer depth.
            let rb = [
                self.p(&rear_wall, ro.l(), ro.sill, -0.75),
                self.p(&rear_wall, ro.rt(), ro.sill, -0.75),
                self.p(&rear_wall, ro.rt(), ro.top(), -0.75),
                self.p(&rear_wall, ro.l(), ro.top(), -0.75),
            ];
            quad(self.mesh(F::Stone), rb[0], rb[1], rb[2], rb[3], mul(wall_col, 0.44), want_out);
            // Molded cream architrave ring framing each interior rear arch.
            self.wbox(F::Trim, &rear_wall, [ro.l() - 0.24, ro.l()], [ro.sill, ro.spring], [0.0, 0.14], false, false, 0.94);
            self.wbox(F::Trim, &rear_wall, [ro.rt(), ro.rt() + 0.24], [ro.sill, ro.spring], [0.0, 0.14], false, false, 0.94);
        }

        // 4. Coffered ceiling beams (transverse + longitudinal) & interior bay divider piers (`mid ± 4.62`).
        for &bs in &[s_lo + 0.25, mid - 4.62, mid + 4.62, s_hi - 0.25] {
            self.wbox(F::Trim, w, [bs - 0.24, bs + 0.24], [y_ceil - 0.56, y_ceil], [d_back, d_front], false, true, 0.92);
        }
        for ld in [-2.65_f64, -4.75] {
            self.wbox(F::Trim, w, [s_lo, s_hi], [y_ceil - 0.46, y_ceil], [ld - 0.18, ld + 0.18], true, true, 0.90);
        }
        for &div_s in &[mid - 4.62, mid + 4.62] {
            // Front & rear divider pilasters framing wide interior cross-archways between the 3 bays.
            self.wbox(F::Trim, w, [div_s - 0.34, div_s + 0.34], [y_floor, y_ceil - 0.56], [d_front - 1.15, d_front], true, false, 0.90);
            self.wbox(F::Trim, w, [div_s - 0.34, div_s + 0.34], [y_floor, y_ceil - 0.56], [d_back, d_back + 1.15], true, false, 0.88);
            self.wbox(F::Trim, w, [div_s - 0.34, div_s + 0.34], [11.20, y_ceil - 0.56], [d_back + 1.15, d_front - 1.15], true, true, 0.86);
        }

        // 5. Interior dark-steel roof truss tie-rods, mezzanine guardrail & 6 suspended warm pendant globes.
        let trim_arch_col = mul(self.tone(F::Trim), 0.92);
        let globe_c: Rgb = [0.99, 0.92, 0.76];
        for ty in [9.45_f64, 11.45] {
            self.wbox(F::Frame, w, [s_lo, s_hi], [ty - 0.045, ty + 0.045], [-2.70, -2.60], true, true, 0.88);
        }
        // Mezzanine interior handrail visible through the lower clear panes (`y = 7.15 m`, `d = -1.40 m`).
        self.wbox(F::Frame, w, [s_lo + 0.4, s_hi - 0.4], [7.12, 7.20], [-1.45, -1.35], true, true, 0.86);
        let base = self.f.base;
        for &mc in &main_c {
            // Curved interior plaster arch soffit molding echoing each exterior giant arch.
            let segs = 8usize;
            for i in 0..segs {
                let th0 = PI - PI * i as f64 / segs as f64;
                let th1 = PI - PI * (i + 1) as f64 / segs as f64;
                let r_i = 3.55;
                let p0 = self.p(w, mc + r_i * th0.cos(), 9.30 + r_i * th0.sin(), -1.55);
                let p1 = self.p(w, mc + r_i * th1.cos(), 9.30 + r_i * th1.sin(), -1.55);
                self.mesh(F::Trim).beam_up(p0, p1, 0.22, 0.28, trim_arch_col, Some(want_out));
            }
            // Twin warm-white suspended pendant globes per bay (`d = -3.1 m`, `y = 10.65 m`).
            for &off_g in &[-1.70_f64, 1.70] {
                let gs = mc + off_g;
                let gp = self.p(w, gs, 0.0, -3.10);
                self.wbox(F::Frame, w, [gs - 0.022, gs + 0.022], [10.85, y_ceil], [-3.122, -3.078], true, false, 0.85);
                let globe_prof = [
                    [0.02, base + 10.38],
                    [0.22, base + 10.50],
                    [0.26, base + 10.66],
                    [0.18, base + 10.82],
                    [0.05, base + 10.88],
                ];
                self.mesh(F::Sash).round_lathe(gp[0], gp[2], &globe_prof, 6, globe_c);
            }
        }
    }

    /// (`--ferry-architecture`, Sheet A-01) Wide-open 1898 Grand Stone Staircase rising straight back
    /// inside the recessed right central portal (`idx == 2`, `u = 105.55..112.15`, `d = -2.60 .. -10.52 m`,
    /// `y = 0.02 .. 5.20 m`) with cream limestone bullnose risers, recessed dark bronze-brown non-slip
    /// treads, sloped limestone cheek stringers, and 3 gleaming tubular brass handrails.
    fn pavilion_right_grand_staircase(&mut self, w: &Wall, o: &Op, portal_depth: f64, interior_on: bool) {
        let st_l = o.l() + 0.42;
        let st_r = o.rt() - 0.42;
        let d_start = -2.60;
        let steps = 22usize;
        let step_run = 0.36;
        let d_end = d_start - steps as f64 * step_run; // -10.52 m
        let d_land = d_end - 1.28; // -11.80 m
        let y_bot = 0.02;
        let y_top = 5.20;
        let step_h = (y_top - y_bot) / steps as f64;
        let want_out = self.wn(w, 1.0);
        let want_in = self.wn(w, -1.0);
        let nt = self.wt(w, 1.0);
        let up = [0.0, 1.0, 0.0];

        // Toned limestone bullnose risers & deep charcoal-slate architectural stair treads matching real night/day photos.
        let riser_col = mul(self.tone(F::Trim), 0.72);
        let tread_col: Rgb = [0.048, 0.052, 0.058];

        // 1. 22 crisp architectural stone steps (toned limestone riser + crisp dark slate-bronze front
        //    stair nosing strip on every riser top so steps above eye level remain individually legible,
        //    plus full-width dark slate-charcoal non-slip tread slab).
        for k in 0..steps {
            let d0 = d_start - k as f64 * step_run;
            let d1 = d0 - step_run;
            let y0 = y_bot + k as f64 * step_h;
            let y1 = y_bot + (k + 1) as f64 * step_h;
            let y_nose = y1 - 0.048;
            // Limestone lower riser face (facing West toward Harry Bridges Plaza).
            let rf = [
                self.p(w, st_l, y0, d0),
                self.p(w, st_r, y0, d0),
                self.p(w, st_r, y_nose, d0 + 0.012),
                self.p(w, st_l, y_nose, d0 + 0.012),
            ];
            quad(self.mesh(F::Trim), rf[0], rf[1], rf[2], rf[3], riser_col, want_out);
            // Crisp dark slate-bronze front stair nosing lip (`4.8 cm` tall, +8 mm proud) so every step
            // reads sharply even on upper steps viewed from eye level (`hero2`, `hero3`, `corridor1`).
            let nf = [
                self.p(w, st_l, y_nose, d0 + 0.020),
                self.p(w, st_r, y_nose, d0 + 0.020),
                self.p(w, st_r, y1, d0 + 0.020),
                self.p(w, st_l, y1, d0 + 0.020),
            ];
            quad(self.mesh(F::Frame), nf[0], nf[1], nf[2], nf[3], tread_col, want_out);
            // Full-width dark slate-charcoal tread slab behind the nosing lip.
            let ti = [
                self.p(w, st_l, y1, d0 + 0.020),
                self.p(w, st_r, y1, d0 + 0.020),
                self.p(w, st_r, y1, d1),
                self.p(w, st_l, y1, d1),
            ];
            quad(self.mesh(F::Frame), ti[0], ti[1], ti[2], ti[3], tread_col, up);
        }
        // Flush-framed dark-bronze portal vestibule transom bar (`d = -0.52..-0.34 m`, anchored cleanly
        // into twin vertical jamb posts from `y = 0.0` to `o.spring` with zero overhanging ends).
        self.wbox(F::Frame, w, [o.l(), o.l() + 0.14], [0.0, o.spring], [-0.52, -0.34], true, false, 0.72);
        self.wbox(F::Frame, w, [o.rt() - 0.14, o.rt()], [0.0, o.spring], [-0.52, -0.34], true, false, 0.72);
        self.wbox(F::Frame, w, [o.l() + 0.14, o.rt() - 0.14], [3.52, 3.70], [-0.52, -0.34], true, true, 0.72);

        // Upper landing slab (`d_end .. d_land`, `y = 4.88..5.20 m`) & sloped structural underside carriage.
        self.wbox(F::Trim, w, [st_l, st_r], [y_top - 0.32, y_top], [d_land, d_end], true, true, 1.02);
        {
            let uf = [
                self.p(w, st_l, y_bot, d_start - 0.35),
                self.p(w, st_r, y_bot, d_start - 0.35),
                self.p(w, st_r, y_top - 0.32, d_end),
                self.p(w, st_l, y_top - 0.32, d_end),
            ];
            let soff_n = self.f.dir(0.0, -0.55, -0.83);
            quad(self.mesh(F::Trim), uf[0], uf[1], uf[2], uf[3], mul(riser_col, 0.78), soff_n);
        }

        // 2. Sloped cream-limestone cheek stringers flanking the steps cleanly.
        let cheek_col = mul(self.tone(F::Trim), 1.0);
        for (c0, c1) in [(o.l(), st_l), (st_r, o.rt())] {
            let (n00, n10, n11, n01) = (
                self.p(w, c0, y_bot, d_start),
                self.p(w, c1, y_bot, d_start),
                self.p(w, c1, y_bot + step_h + 0.24, d_start),
                self.p(w, c0, y_bot + step_h + 0.24, d_start),
            );
            let (f00, f10, f11, f01) = (
                self.p(w, c0, y_top - 0.34, d_end),
                self.p(w, c1, y_top - 0.34, d_end),
                self.p(w, c1, y_top + 0.22, d_end),
                self.p(w, c0, y_top + 0.22, d_end),
            );
            let m = self.mesh(F::Trim);
            quad(m, n00, n10, n11, n01, cheek_col, want_out);
            quad(m, n01, n11, f11, f01, mul(cheek_col, 1.02), up);
            quad(m, n00, f00, f01, n01, cheek_col, [-nt[0], -nt[1], -nt[2]]);
            quad(m, f10, n10, n11, f11, cheek_col, nt);
            quad(m, f10, f00, f01, f11, cheek_col, want_in);
        }

        // 3. THREE gleaming tubular brass handrails (`rail_h = 0.94 m`) with vertical stanchions & ball finials.
        let brass_col: Rgb = [0.84, 0.64, 0.24];
        let rail_h = 0.94;
        let base = self.f.base;
        let emit_brass_tube = |b: &mut B, pa: V3, pb: V3, rad: f64| {
            let ax = sub(pb, pa);
            let len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
            if len < 1e-5 {
                return;
            }
            let dir = [ax[0] / len, ax[1] / len, ax[2] / len];
            let hint = if dir[1].abs() > 0.95 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let s1_raw = cross(dir, hint);
            let s1_l = (s1_raw[0] * s1_raw[0] + s1_raw[1] * s1_raw[1] + s1_raw[2] * s1_raw[2]).sqrt().max(1e-9);
            let s1 = [s1_raw[0] / s1_l, s1_raw[1] / s1_l, s1_raw[2] / s1_l];
            let s2 = cross(dir, s1);
            let sides = 6usize;
            let m = b.mesh(F::Sash);
            let mut r0 = [0u32; 6];
            let mut r1 = [0u32; 6];
            for i in 0..sides {
                let ang = 2.0 * PI * i as f64 / sides as f64;
                let (ca, sa) = (ang.cos(), ang.sin());
                let nrm = [s1[0] * ca + s2[0] * sa, s1[1] * ca + s2[1] * sa, s1[2] * ca + s2[2] * sa];
                let p0 = [pa[0] + nrm[0] * rad, pa[1] + nrm[1] * rad, pa[2] + nrm[2] * rad];
                let p1 = [pb[0] + nrm[0] * rad, pb[1] + nrm[1] * rad, pb[2] + nrm[2] * rad];
                r0[i] = m.vertex(p0, nrm, brass_col);
                r1[i] = m.vertex(p1, nrm, brass_col);
            }
            for i in 0..sides {
                let j = (i + 1) % sides;
                m.tri_idx(r0[i], r0[j], r1[j]);
                m.tri_idx(r0[i], r1[j], r1[i]);
            }
        };

        for rs in [st_l + 0.18, o.s, st_r - 0.18] {
            let d_f = d_start - 0.18;
            let y_f = y_bot + step_h + rail_h;
            let p_foot = self.p(w, rs, y_f, d_f);
            let p_top = self.p(w, rs, y_top + rail_h, d_end);
            let p_ret = self.p(w, rs, y_top + rail_h, d_end - 0.85);
            emit_brass_tube(self, p_foot, p_top, 0.032);
            emit_brass_tube(self, p_top, p_ret, 0.032);
            // Spherical gleaming brass finial cap at the bottom newel.
            let fin_prof = [
                [0.015, base + y_f - 0.055],
                [0.054, base + y_f],
                [0.0, base + y_f + 0.055],
            ];
            self.mesh(F::Sash).round_lathe(p_foot[0], p_foot[2], &fin_prof, 6, brass_col);
            // 4 sturdy vertical brass stanchions anchored cleanly onto the limestone treads.
            for frac in [0.0_f64, 0.35, 0.70, 1.0] {
                let ds = d_f + (d_end - d_f) * frac;
                let ys_base = y_bot + step_h + (y_top - (y_bot + step_h)) * frac;
                let pa = self.p(w, rs, ys_base, ds);
                let pb = self.p(w, rs, ys_base + rail_h, ds);
                emit_brass_tube(self, pa, pb, 0.022);
            }
        }

        // 4. Watertight stairwell enclosure behind `-portal_depth` when `--no-ferry-interior` is active
        //    (when `--ferry-interior` is ON, the steps open seamlessly into the Great Nave crossing!).
        if !interior_on {
            let wall_c = mul(self.tone(F::Stone), 0.78);
            for (sx, sign) in [(o.l(), 1.0_f64), (o.rt(), -1.0_f64)] {
                let sw = [
                    self.p(w, sx, 0.0, d_land),
                    self.p(w, sx, 0.0, -portal_depth),
                    self.p(w, sx, 7.60, -portal_depth),
                    self.p(w, sx, 7.60, d_land),
                ];
                quad(self.mesh(F::Stone), sw[0], sw[1], sw[2], sw[3], wall_c, [nt[0] * sign, 0.0, nt[2] * sign]);
            }
            let rw = [
                self.p(w, o.l(), 0.0, d_land),
                self.p(w, o.rt(), 0.0, d_land),
                self.p(w, o.rt(), 7.60, d_land),
                self.p(w, o.l(), 7.60, d_land),
            ];
            quad(self.mesh(F::Stone), rw[0], rw[1], rw[2], rw[3], mul(wall_c, 0.92), want_out);
            let cw = [
                self.p(w, o.l(), 7.60, -portal_depth),
                self.p(w, o.rt(), 7.60, -portal_depth),
                self.p(w, o.rt(), 7.60, d_land),
                self.p(w, o.l(), 7.60, d_land),
            ];
            quad(self.mesh(F::Stone), cw[0], cw[1], cw[2], cw[3], mul(wall_c, 0.85), [0.0, -1.0, 0.0]);
        }
    }

    /// (`--ferry-architecture`, Sheet A-01) Full-height giant-order Corinthian column pair (`P1..P6`):
    /// sidewalk granite/stone pedestal (`0.0..1.85 m`) with recessed front die panel, molded cap ledge
    /// & twin dark cylindrical uplight housings, recessed engaged wall pilaster, paired smooth 12-segment
    /// entasis column shafts (`1.85..12.20 m`) with multi-tiered sculpted Corinthian acanthus capitals
    /// (`12.20..13.45 m`), projecting entablature resault blocks (`13.45..15.80 m`), aligned parapet
    /// attic die (`15.80..die_top`), and forward-stepped `F::CorniceCove` LED strip across the resault.
    #[allow(clippy::too_many_arguments)]
    fn pavilion_corinthian_column_pair(&mut self, w: &Wall, p: f64, foot: f64, die_top: f64, pc0: f64, pc1: f64) {
        let ped_top = PAV_V2_PEDESTAL_TOP_M;
        let base = self.f.base;
        let col_tone = self.tone(F::Trim);

        // 1. Sidewalk pedestal (`y = foot..1.85 m`, `±1.05 m`, proud `0.0..0.95 m`).
        self.wbox(F::Plinth, w, [p - 1.08, p + 1.08], [foot, 0.34], [0.0, 0.98], false, false, 1.0);
        self.wbox(F::Plinth, w, [p - 1.05, p + 1.05], [0.34, 0.38], [0.0, 0.95], false, false, 1.02);
        // Pedestal body with recessed front die panel (`0.38..1.62 m`).
        self.wbox(F::Trim, w, [p - 1.02, p + 1.02], [0.38, 1.62], [0.0, 0.90], false, false, 0.98);
        self.wbox(F::Trim, w, [p - 1.02, p - 0.84], [0.38, 1.62], [0.90, 0.95], false, false, 1.0);
        self.wbox(F::Trim, w, [p + 0.84, p + 1.02], [0.38, 1.62], [0.90, 0.95], false, false, 1.0);
        self.wbox(F::Trim, w, [p - 0.84, p + 0.84], [0.38, 0.54], [0.90, 0.95], false, false, 1.0);
        self.wbox(F::Trim, w, [p - 0.84, p + 0.84], [1.46, 1.62], [0.90, 0.95], false, true, 1.0);
        // Projecting molded pedestal cap ledge (`1.62..1.85 m`).
        self.wbox(F::Trim, w, [p - 1.05, p + 1.05], [1.62, 1.70], [0.0, 0.96], false, true, 1.0);
        self.wbox(F::Trim, w, [p - 1.08, p + 1.08], [1.70, ped_top], [0.0, 1.00], false, true, 1.0);
        self.stain(F::Trim, w, [p - 1.00, p + 1.00], 1.62, 0.45, 0.95, 0.48);

        // 2. Recessed engaged wall pilaster backing the paired Corinthian columns (`1.85..13.45 m`).
        self.wbox(F::Trim, w, [p - 0.92, p + 0.92], [ped_top, 13.45], [0.0, 0.16], false, false, 0.96);

        // 3. Paired smooth entasis Corinthian shafts (`off_c in [-0.50, +0.50]`, `d = 0.48 m`) + sculpted capitals.
        for off_c in [-0.50_f64, 0.50] {
            let cs = p + off_c;
            // Twin dark cylindrical architectural uplight housings mounted on the 1.85 m pedestal cap.
            let lamp_p = self.p(w, cs, 0.0, 0.88);
            let lamp_prof = [[0.085, base + ped_top], [0.085, base + ped_top + 0.24], [0.065, base + ped_top + 0.27]];
            self.mesh(F::Frame).lathe(lamp_p[0], lamp_p[2], &lamp_prof, 6, [0.04, 0.042, 0.045], None, None);

            // Square Attic base plinth pad (`1.85..1.96 m`).
            self.wbox(F::Trim, w, [cs - 0.44, cs + 0.44], [ped_top, 1.96], [0.06, 0.92], false, false, 1.0);

            // Smooth 12-segment `round_lathe`: Attic torus base -> smooth entasis shaft -> astragal ->
            // double-tier flared Corinthian acanthus foliage bell (`1.96..13.30 m`).
            let c = self.p(w, cs, 0.0, 0.48);
            let prof = [
                [0.440, 1.96],
                [0.445, 2.05],
                [0.380, 2.12],
                [0.410, 2.19],
                [0.360, 2.24],
                [0.356, 5.40],
                [0.332, 9.00],
                [0.310, 12.10],
                [0.355, 12.18],
                [0.425, 12.48],
                [0.390, 12.56],
                [0.490, 12.96],
                [0.530, 13.30],
            ];
            let prof_w: Vec<[f64; 2]> = prof.iter().map(|[rr, yy]| [*rr, base + yy]).collect();
            self.mesh(F::Trim).round_lathe(c[0], c[2], &prof_w, 12, col_tone);

            // Carved Corinthian corner volute pads (`13.00..13.30 m`) & molded square abacus slab (`13.30..13.45 m`).
            for &(vs, vd) in &[(-0.36_f64, 0.14_f64), (0.36, 0.14), (-0.36, 0.82), (0.36, 0.82)] {
                self.wbox(F::Trim, w, [cs + vs - 0.11, cs + vs + 0.11], [13.00, 13.30], [vd - 0.11, vd + 0.11], false, true, 0.98);
            }
            self.wbox(F::Trim, w, [cs - 0.48, cs + 0.48], [13.30, 13.45], [0.02, 0.96], false, true, 1.0);
        }

        // 4. Projecting entablature resault blocks (`13.45..15.80 m`, proud `1.15..1.20 m`) & attic die (`15.80..die_top`).
        self.wbox(F::Trim, w, [p - 1.12, p + 1.12], [13.45, 13.80], [0.0, 1.00], false, true, 1.0);
        self.wbox(F::Trim, w, [p - 1.10, p + 1.10], [13.80, pc0], [0.0, 0.96], false, false, 0.98);
        self.wbox(F::Trim, w, [p - 1.14, p + 1.14], [pc0, 15.04], [0.0, 1.04], false, true, 1.0);
        self.wbox(F::Trim, w, [p - 1.14, p + 1.14], [15.04, 15.14], [0.0, 0.82], false, false, 0.96);
        self.wbox(F::Trim, w, [p - 1.18, p + 1.18], [15.14, pc1], [0.0, 1.20], false, true, 1.0);
        self.wbox(F::Trim, w, [p - 1.22, p + 1.22], [pc1, pc1 + 0.14], [0.0, 1.24], false, true, 1.0);
        // Forward-stepped horizontal `F::CorniceCove` LED ribbon along the upper cornice crown ledge (`y = 15.72..15.88 m`).
        self.wbox(F::CorniceCove, w, [p - 1.24, p + 1.24], [15.72, 15.88], [1.02, 1.32], true, true, 1.0);
        // Aligned parapet attic die (`15.80..die_top`, proud `0.26 m`) with coping cap.
        self.wbox(F::Trim, w, [p - 1.08, p + 1.08], [pc1, die_top - 0.28], [0.0, 0.26], false, true, 0.99);
        self.wbox(F::Trim, w, [p - 1.14, p + 1.14], [die_top - 0.28, die_top], [-0.62, 0.34], true, true, 1.0);
    }

    /// An opening complete: reveal, what is behind it, archivolt and sill trim.
    #[allow(clippy::too_many_arguments)]
    fn opening(&mut self, w: &Wall, o: &Op, depth: f64, back: Back, band: f64, sill_trim: bool, reveal_sill: bool) {
        self.opening_in(F::Stone, F::Trim, w, o, depth, back, band, sill_trim, reveal_sill);
    }

    #[allow(clippy::too_many_arguments)]
    fn opening_in(&mut self, k_wall: F, k_trim: F, w: &Wall, o: &Op, depth: f64, back: Back, band: f64, sill_trim: bool, reveal_sill: bool) {
        let at = self.mark(k_wall);
        self.reveal(k_wall, w, o, 0.0, -depth, reveal_sill, 0.8);
        if let Some(deep) = self.rl.as_ref().map(|r| r.reveal_deep_tone).or(self.dt.as_ref().map(|d| d.reveal_deep_tone)) {
            // the sky a reveal sees falls off into the wall: darkest at the glass.
            let r = self.wref(w);
            self.shade_from(k_wall, at, &move |p| 1.0 - (1.0 - deep) * smooth(-r.d(p) / depth));
        }
        match back {
            Back::Glass => {
                self.pane(F::Glass, w, o, -depth, 1.0);
                let arch_mat = if k_wall == F::BayMetal { F::BayMetal } else { F::Sash };
                self.mullions_in(arch_mat, w, o, -depth, false);
            }
            Back::Shop => {
                let k = self.shop_tone(w, o.s);
                self.pane(F::Shop, w, o, -depth, k);
                self.mullions(w, o, -depth, true);
            }
            Back::Void => self.pane(F::Dark, w, o, -depth, 1.0),
            Back::Open => {}
        }
        if band > 0.0 {
            self.archivolt_in(k_trim, w, o, band, 0.09, 0.0);
        }
        if sill_trim {
            self.wbox(k_trim, w, [o.l() - 0.18, o.rt() + 0.18], [o.sill - 0.16, o.sill], [0.0, 0.16], false, true, 1.0);
        }
    }
}

/// The second pass's pieces (each a no-op without `dt`).
impl B {
    /// The base course: granite-grey, proud of the wall, darkest where it meets
    /// the paving (the contact occlusion) and with a weathered top course;
    /// over `spans` along `w` (the wall between its ground openings).
    fn plinth(&mut self, w: &Wall, spans: &[[f64; 2]], foot: f64, first: (f64, f64)) {
        let Some(d) = self.dt.clone() else {
            for s in spans {
                self.wbox(F::Plinth, w, *s, [foot, first.0], [0.0, first.1], false, false, 1.0);
            }
            return;
        };
        let (h, pr) = (d.plinth_m, d.plinth_proud_m);
        let at = self.mark(F::Plinth);
        for s in spans {
            // below the paving (its walls go down past the lowest ground) and the visible course
            self.wbox(F::Plinth, w, *s, [foot, 0.0], [0.0, pr], false, false, 1.0);
            self.wbox(F::Plinth, w, *s, [0.0, h - 0.1], [0.0, pr], false, false, 1.0);
            self.wbox(F::Plinth, w, [s[0] - 0.03, s[1] + 0.03], [h - 0.1, h], [0.0, pr + 0.04], false, true, 1.0);
        }
        let base = self.f.base;
        let c = d.plinth_contact_tone;
        self.shade_from(F::Plinth, at, &move |p| c + (1.0 - c) * smooth((p[1] - base) / (h * 0.8)));
    }

    /// Banded rustication on the ground storey's piers: courses of
    /// `ashlar_course_m` proud of the wall, a channel joint between each, from
    /// the plinth up to `top`, on `spans` along `w`; the lowest courses carry the street's splash.
    fn rustication(&mut self, w: &Wall, spans: &[[f64; 2]], top: f64) {
        let Some(d) = self.dt.clone() else { return };
        let y0 = d.plinth_m;
        let n = ((top - y0) / d.ashlar_course_m).round().max(1.0) as usize;
        let c = (top - y0) / n as f64;
        let at = self.mark(F::Stone);
        for s in spans {
            if s[1] - s[0] < 0.3 {
                continue;
            }
            for k in 0..n {
                let (a, b) = (y0 + c * k as f64 + d.rustication_joint_m / 2.0, y0 + c * (k + 1) as f64 - d.rustication_joint_m / 2.0);
                self.wbox(F::Stone, w, *s, [a, b.min(top)], [0.0, d.rustication_proud_m], false, true, 1.0);
            }
        }
        let base = self.f.base;
        let g = d.rustication_ground_tone;
        self.shade_from(F::Stone, at, &move |p| g + (1.0 - g) * smooth((p[1] - base - y0) / 1.6));
    }

    /// Modillions under a cornice's corona (`soffit`, projecting `proj`) from
    /// the bed mould (`bed` out) along `w` over `s`.
    fn modillions(&mut self, w: &Wall, s: [f64; 2], soffit: f64, bed: f64, proj: f64) {
        self.modillions_in(F::Trim, w, s, soffit, bed, proj);
    }

    fn modillions_in(&mut self, k_trim: F, w: &Wall, s: [f64; 2], soffit: f64, bed: f64, proj: f64) {
        let Some(d) = self.dt.clone() else { return };
        let n = ((s[1] - s[0]) / d.modillion_pitch_m).floor().max(1.0) as usize;
        let p = (s[1] - s[0]) / n as f64;
        for k in 0..n {
            let c = s[0] + p * (k as f64 + 0.5);
            let hw = d.modillion_width_m / 2.0;
            if self.arch_v2 {
                // Single crisp bracket console under the corona (same shadow silhouette from street level, half the tris).
                self.wbox(k_trim, w, [c - hw, c + hw], [soffit - d.modillion_height_m * 0.78, soffit], [bed, proj - 0.1], false, true, 1.0);
            } else {
                // the bracket and its scrolled foot (a smaller block under its front)
                self.wbox(k_trim, w, [c - hw, c + hw], [soffit - d.modillion_height_m * 0.55, soffit], [bed, proj - 0.1], false, true, 1.0);
                self.wbox(k_trim, w, [c - hw * 0.8, c + hw * 0.8], [soffit - d.modillion_height_m, soffit - d.modillion_height_m * 0.55], [bed, bed + 0.16], false, true, 1.0);
            }
        }
    }

    /// The cyma on a corona over `s` at `y`: a lip that throws a second shadow line.
    fn crown(&mut self, w: &Wall, s: [f64; 2], y: f64, proj: f64) {
        let Some(d) = self.dt.clone() else { return };
        self.wbox(F::Trim, w, s, [y, y + d.crown_mould_m], [-0.3, proj + 0.06], false, true, 1.0);
    }

    /// Rain-washed dirt as stain sheets a few millimetres proud of a face, in
    /// the face's own finish (the scan carries on across them, only darker):
    /// a band on `w` over `s` from `y_top` (darkest, `weather_tone`) fading out
    /// down to `y_bot`, at `d` out of the wall.
    fn stain(&mut self, k: F, w: &Wall, s: [f64; 2], y_top: f64, y_bot: f64, d: f64, strength: f64) {
        let Some(dt) = self.dt.clone() else { return };
        if !(s[1] - s[0] > 0.02 && y_top - y_bot > 0.02) {
            return;
        }
        let dark = 1.0 - (1.0 - dt.weather_tone) * strength;
        let col = self.tone(k);
        let want = self.wn(w, 1.0);
        let d = d + 0.004;
        let q = [self.p(w, s[0], y_bot, d), self.p(w, s[1], y_bot, d), self.p(w, s[1], y_top, d), self.p(w, s[0], y_top, d)];
        let m = self.mesh(k);
        let v = m.positions.len() / 3;
        quad(m, q[0], q[1], q[2], q[3], col, want);
        // the two vertices at y_top darker than the two at y_bot
        for i in v..v + 4 {
            if (m.positions[3 * i + 1] - q[2][1]).abs() < 1e-6 {
                for c in 0..3 {
                    m.colors[3 * i + c] *= dark;
                }
            }
        }
    }

    /// The cornice's occlusion on the wall under it with the third pass (in place
    /// of the second pass's dirt sheet there, `stain`): darkest under the bed
    /// mould at `cornice_occlusion_tone`, rising to the dirt's own tone over
    /// `cornice_occlusion_m` and to 1 at `y_bot`. Without the third pass, `stain`.
    fn under_cornice(&mut self, w: &Wall, s: [f64; 2], y_top: f64, y_bot: f64) {
        let (Some(dt), Some(rl)) = (self.dt.clone(), self.rl.clone()) else {
            self.stain(F::Stone, w, s, y_top, y_bot, 0.0, 1.0);
            return;
        };
        if !(s[1] - s[0] > 0.02 && y_top - y_bot > 0.02) {
            return;
        }
        let col = self.tone(F::Stone);
        let want = self.wn(w, 1.0);
        let d = 0.004;
        let y_mid = (y_top - rl.cornice_occlusion_m).max(y_bot + 0.01);
        let rows = [(y_top, rl.cornice_occlusion_tone), (y_mid, dt.weather_tone + (1.0 - dt.weather_tone) * (y_top - y_mid) / (y_top - y_bot)), (y_bot, 1.0)];
        for r in rows.windows(2) {
            let ((ya, ka), (yb, kb)) = (r[0], r[1]);
            let q = [self.p(w, s[0], yb, d), self.p(w, s[1], yb, d), self.p(w, s[1], ya, d), self.p(w, s[0], ya, d)];
            let m = &mut self.m[F::Stone as usize];
            let v = m.positions.len() / 3;
            quad(m, q[0], q[1], q[2], q[3], col, want);
            for i in v..v + 4 {
                let k = if (m.positions[3 * i + 1] - ya).abs() < 1e-6 { ka } else { kb };
                for c in 0..3 {
                    m.colors[3 * i + c] *= k;
                }
            }
        }
    }

    /// Streaks under an opening's sill: two or three narrow runs of dirt from
    /// `y_top` down `len`, their widths and strengths drawn per opening.
    fn sill_streaks(&mut self, k: F, w: &Wall, o: &Op, y_top: f64, len: f64, d: f64) {
        if self.dt.is_none() {
            return;
        }
        let c = self.p(w, o.s, 0.0, 0.0);
        for (i, x) in [-0.3, 0.02, 0.31].iter().enumerate() {
            let h = h01(c[0], c[2], 11 + i as i64);
            if i == 1 && h < 0.4 {
                continue;
            }
            let width = 0.14 + 0.22 * h;
            let s = o.s + x * o.w + (h - 0.5) * 0.3;
            self.stain(k, w, [s - width / 2.0, s + width / 2.0], y_top, y_top - len * (0.55 + 0.45 * h), d, 0.6 + 0.4 * h);
        }
    }

    /// A balustrade round the square of half side `h` about the tower's plan
    /// centre `tc` (frame), standing at `y`: plinth and top rails, balusters,
    /// corner pedestals with urns.
    fn balustrade_in(&mut self, k_trim: F, tc: [f64; 2], h: f64, y: f64, urns: bool) {
        let Some(d) = self.dt.clone() else { return };
        let ht = d.balustrade_m;
        let walls = [
            Wall::new([tc[0] - h, tc[1] + h], [tc[0] + h, tc[1] + h], [0.0, 1.0]),
            Wall::new([tc[0] + h, tc[1] + h], [tc[0] + h, tc[1] - h], [1.0, 0.0]),
            Wall::new([tc[0] + h, tc[1] - h], [tc[0] - h, tc[1] - h], [0.0, -1.0]),
            Wall::new([tc[0] - h, tc[1] - h], [tc[0] - h, tc[1] + h], [-1.0, 0.0]),
        ];
        let col = self.tone(k_trim);
        let base = self.f.base;
        let r = d.baluster_diameter_m / 2.0;
        let ped = 0.5;
        for w in walls {
            self.wbox(k_trim, &w, [0.0, w.len], [y, y + 0.16], [-0.17, 0.17], true, false, 1.0);
            self.wbox(k_trim, &w, [0.0, w.len], [y + ht - 0.15, y + ht], [-0.19, 0.19], true, true, 1.0);
            let run = w.len - 2.0 * ped;
            let pitch = if self.arch_v2 { d.baluster_pitch_m.max(0.52) } else { d.baluster_pitch_m };
            let sides = if self.arch_v2 { 4 } else { 6 };
            let n = (run / pitch).floor().max(1.0) as usize;
            for k in 0..n {
                let s = ped + run * (k as f64 + 0.5) / n as f64;
                let c = self.p(&w, s, 0.0, 0.0);
                let (y0, y1) = (y + 0.16, y + ht - 0.15);
                if self.arch_v2 {
                    let prof = [[r * 0.72, base + y0], [r, base + y0 + (y1 - y0) * 0.34], [r * 0.58, base + y0 + (y1 - y0) * 0.74], [r * 0.75, base + y1]];
                    self.mesh(k_trim).round_lathe(c[0], c[2], &prof, sides, col);
                } else {
                    let prof = [[r * 0.7, y0], [r * 0.75, y0 + 0.06], [r, y0 + (y1 - y0) * 0.3], [r * 0.55, y0 + (y1 - y0) * 0.72], [r * 0.6, y1 - 0.05], [r * 0.75, y1]];
                    let prof: Vec<[f64; 2]> = prof.iter().map(|[a, yy]| [*a, base + yy]).collect();
                    self.mesh(k_trim).round_lathe(c[0], c[2], &prof, sides, col);
                }
            }
            // the pedestal at the wall's start corner (each corner once)
            self.wbox(k_trim, &w, [-ped / 2.0, ped / 2.0], [y, y + ht + 0.08], [-ped / 2.0, ped / 2.0], true, true, 1.0);
            if urns {
                let c = self.p(&w, 0.0, 0.0, 0.0);
                let u = d.urn_m;
                let y0 = y + ht + 0.08;
                let urn_sides = if self.arch_v2 { 6 } else { 8 };
                let prof = [[0.16, y0], [0.12, y0 + 0.12], [0.2, y0 + u * 0.35], [0.24, y0 + u * 0.55], [0.13, y0 + u * 0.75], [0.07, y0 + u * 0.85], [0.1, y0 + u * 0.9], [0.0, y0 + u]];
                let prof: Vec<[f64; 2]> = prof.iter().map(|[a, yy]| [*a, base + yy]).collect();
                self.mesh(k_trim).round_lathe(c[0], c[2], &prof, urn_sides, col);
            }
        }
    }

    /// A moulded surround (architrave) round a flat opening, `bw` wide, `proud` out.
    fn surround(&mut self, w: &Wall, o: &Op, bw: f64, proud: f64) {
        self.surround_in(F::Trim, w, o, bw, proud);
    }

    fn surround_in(&mut self, k_trim: F, w: &Wall, o: &Op, bw: f64, proud: f64) {
        if self.dt.is_none() {
            return;
        }
        self.wbox(k_trim, w, [o.l() - bw, o.l()], [o.sill, o.top()], [0.0, proud], false, false, 1.0);
        self.wbox(k_trim, w, [o.rt(), o.rt() + bw], [o.sill, o.top()], [0.0, proud], false, false, 1.0);
        self.wbox(k_trim, w, [o.l() - bw, o.rt() + bw], [o.top(), o.top() + bw], [0.0, proud], false, true, 1.0);
    }
}

/// `n` bay centres evenly over a..b with at least `pier` of wall at each end.
fn bays(a: f64, b: f64, pitch: f64, pier: f64) -> Vec<f64> {
    let span = b - a - 2.0 * pier;
    if span < pitch * 0.5 {
        return vec![];
    }
    let n = (span / pitch).round().max(1.0) as usize;
    let p = span / n as f64;
    (0..n).map(|k| a + pier + p * (k as f64 + 0.5)).collect()
}

/// The forecourt round the building (Harry Bridges Plaza on its plaza side,
/// the walks past its ends): `FORECOURT_CELL_M` cells out to `FORECOURT_M`,
/// each laid where the street does not pave (`paved_at` None) and over dry
/// ground (`carpet_at` more than `FORECOURT_DRY_M` over the sea), a centimetre
/// under the footway datum so the street's own paving wins where they meet.
/// The paving's bays take a small tone spread (INFERRED, as the street's
/// plaza bays do).
pub const FORECOURT_M: f64 = 45.0;
pub const FORECOURT_CELL_M: f64 = 1.0;
pub const FORECOURT_DRY_M: f64 = 0.6;
const FORECOURT_BAY_M: f64 = 3.0;

/// The Embarcadero "Ribbon of Light" architectural inlay band running parallel to
/// the Ferry Building western frontage (Herb Caen Way..., centred at surveyed v = 13.225 m):
/// two 0.85 m pale cool-grey concrete flanking bands (`12.15..13.00 m` and `13.45..14.30 m`)
/// framing a single 0.45 m recessed (`-4 mm`) central strip (`13.00..13.45 m`) of 0.30 m
/// translucent green-slate glass-block pavers, clearing both the central entrance pavilion
/// (`pd = 8.93 m`) and The Embarcadero eastern sidewalk outer edge (`v_edge >= 15.53 m`).
pub const RIBBON_INNER_V_M: f64 = 12.15;
pub const RIBBON_FLANK_W_M: f64 = 0.85;
pub const RIBBON_GLASS_W_M: f64 = 0.45;
pub const RIBBON_OUTER_V_M: f64 = RIBBON_INNER_V_M + 2.0 * RIBBON_FLANK_W_M + RIBBON_GLASS_W_M;
const RIBBON_GLASS_TILE_M: f64 = 0.30;
const RIBBON_U_START_M: f64 = -6.0;
const RIBBON_U_END_PAD_M: f64 = 14.0;
const APRON_TUCK_M: f64 = 0.18;
/// How far the forecourt apron's edge sits under The Embarcadero sidewalk where it meets it:
/// a flush joint (1 mm keeps the two surfaces from fighting for depth), inside CBC 11B-303.2's
/// 1/4 in (`level-change-vertical-max` in california-street-standards.json, checked by
/// `forecourt_clips_against_sidewalk_and_welds_boundary_elevation`).
const APRON_SEAM_DROP_M: f64 = 0.001;
/// The clipped (`build_stitched`) forecourt's drop under the walk before the photo pass,
/// `--no-ferry-photo-frontage` restores it; the cell-grid forecourt keeps it away from the
/// walk's edge (under the structured apron it overlaps).
const APRON_SEAM_DROP_PRIOR_CLIPPED_M: f64 = 0.01;

/// The Ferry Building on the drawn plan, standing on `level_at` (the footway
/// datum: its plaza front's median level is the floor).
pub fn build(level_at: &dyn Fn(f64, f64) -> f64) -> Built {
    build_with(level_at, &|_, _| None, &|_, _| f64::NEG_INFINITY)
}

/// `build` with its forecourt (see `FORECOURT_M`); no forecourt when
/// `carpet_at` reads everything as under the sea.
pub fn build_with(level_at: &dyn Fn(f64, f64) -> f64, paved_at: &dyn Fn(f64, f64) -> Option<f64>, carpet_at: &dyn Fn(f64, f64) -> f64) -> Built {
    build_stitched(level_at, paved_at, None, carpet_at)
}

/// Like [`build_with`], additionally clipping forecourt cells along external
/// sidewalk outer-edge segments (`clip_segments_for`) and welding boundary
/// vertices flush to adjacent hard paving (`paved_at`); the western promenade
/// apron ends exactly on them, welded 1 cm under the walk, with no tuck strip.
pub fn build_stitched(
    level_at: &dyn Fn(f64, f64) -> f64,
    paved_at: &dyn Fn(f64, f64) -> Option<f64>,
    clip_segments_for: Option<&dyn Fn(f64, f64, f64, f64) -> Vec<([f64; 2], [f64; 2])>>,
    carpet_at: &dyn Fn(f64, f64) -> f64,
) -> Built {
    let plan = FloorPlan {
        architecture: crate::features::ferry_architecture(),
        interior: crate::features::ferry_interior(),
        flush_seams: crate::features::ferry_photo_frontage(),
    };
    build_plan(level_at, paved_at, clip_segments_for, carpet_at, plan)
}

/// The shared exterior footway used by both peers. Geometry controls for
/// decorative facades must never select different floors for two players.
pub fn walk_surface(
    level_at: &dyn Fn(f64, f64) -> f64,
    paved_at: &dyn Fn(f64, f64) -> Option<f64>,
    clip_segments_for: Option<&dyn Fn(f64, f64, f64, f64) -> Vec<([f64; 2], [f64; 2])>>,
    carpet_at: &dyn Fn(f64, f64) -> f64,
) -> crate::promenade::Surfaces {
    let plan = FloorPlan { architecture: true, interior: true, flush_seams: true };
    let built = build_plan(level_at, paved_at, clip_segments_for, carpet_at, plan);
    let mut surfaces = crate::promenade::Surfaces { name: "ferry-building:forecourt", ..Default::default() };
    for part in built.parts {
        // The inset glass strip is flush with the adjoining concrete. Its
        // material is glass so it does not use the footway shader.
        if !part.footway && part.key != "ribbon-glass:glass-block" {
            continue;
        }
        let m = part.mesh;
        for t in m.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| {
                let start = 3 * t[i] as usize;
                [m.positions[start], m.positions[start + 1], m.positions[start + 2]]
            });
            let ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
            if ny > 0.0 {
                surfaces.walk.push([a, b, c]);
            }
        }
    }
    surfaces
}

struct FloorPlan {
    architecture: bool,
    interior: bool,
    flush_seams: bool,
}

fn build_plan(
    level_at: &dyn Fn(f64, f64) -> f64,
    paved_at: &dyn Fn(f64, f64) -> Option<f64>,
    clip_segments_for: Option<&dyn Fn(f64, f64, f64, f64) -> Vec<([f64; 2], [f64; 2])>>,
    carpet_at: &dyn Fn(f64, f64) -> f64,
    plan: FloorPlan,
) -> Built {
    let sp = spec();
    let inf = &sp.inferred;
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_bay), sc(r.south_west));
    // The long axis along the plaza front, north to south; the plaza normal
    // out of it (away from the bay side).
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let mut n = [-u[1], u[0]];
    if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let mut f = Frame { o: nw, u, n, base: 0.0 };
    let depth = -f.local(nb)[1].min(f.local(sb)[1]);
    let length = f.local(sw)[0].max(f.local(sb)[0]);
    let pav: Vec<[f64; 2]> = r.pavilion.iter().map(|p| f.local(sc(*p))).collect();
    let (pu0, pu1, pd) = (pav[0][0].min(pav[1][0]), pav[2][0].max(pav[3][0]), pav[1][1].max(pav[2][1]));
    // The floor: the median footway level along the plaza front, 1.5 m out.
    let mut lv: Vec<f64> = (0..=40).map(|k| {
        let a = length * k as f64 / 40.0;
        let v = if a > pu0 && a < pu1 { pd + 1.5 } else { 1.5 };
        let p = f.at(a, v, 0.0);
        level_at(p[0], p[2])
    }).collect();
    lv.sort_by(|a, b| a.total_cmp(b));
    f.base = lv[lv.len() / 2];
    // The walls go down past the lowest level round the building.
    let foot = (lv[0] - f.base).min(0.0) - 1.2;

    let stone_kit: &'static str = match sp.stone.kit.as_str() {
        "limestone-ashlar" => "limestone-ashlar",
        "cast-stone" => "cast-stone",
        _ => "limestone-ashlar",
    };
    let tower_kit: &'static str = match sp.tower_finish.kit.as_str() {
        "painted-white" => "painted-white",
        "painted-concrete" => "painted-concrete",
        "painted-stucco" => "painted-stucco",
        _ => "painted-white",
    };
    let dt = crate::features::ferry_building_detail().then(|| sp.detail.clone());
    let rl = (dt.is_some() && crate::features::ferry_building_relief()).then(|| sp.relief.clone());
    let arch_v2 = plan.architecture;
    let interior_on = plan.interior;
    // SF sidewalk 3-ft scoring pitch read from `CaStandards` (never a hardcoded literal),
    // driving exact strip cuts and per-vertex `kd` tags on `ferry-building:floor:concrete`.
    let sf_scoring_pitch_m = eo_data::CaStandards::bundled()
        .expect("bundled California street standards")
        .metric("sidewalk-scoring-grid-sf")
        .expect("sidewalk-scoring-grid-sf");
    let floor_strip_w = 4.0 * sf_scoring_pitch_m;
    let mut floor_tags: Vec<i8> = Vec::new();
    let tag_for_kd = |kd: f64| -> i8 {
        ((kd.clamp(sf_scoring_pitch_m, 6.20) / 6.35).min(1.0) * 127.0)
            .round()
            .clamp(18.0, 124.0) as i8
    };
    let (stone, trim) = sp.stone.tints();
    let (tower, tower_trim) = sp.tower_finish.tints();
    let mut b = B {
        f,
        m: PARTS.iter().map(|(k, ..)| MeshArrays::new(&format!("ferry-building:{k}"))).collect(),
        stone,
        trim,
        tower,
        tower_trim,
        dt: dt.clone(),
        rl: rl.clone(),
        arch_v2,
    };
    // the upper windows' reveal (the second pass sets the glazing deeper)
    let upper_reveal = dt.as_ref().map(|d| d.upper_reveal_m).unwrap_or(inf.upper_reveal_m);

    let pitch = {
        // the surveyed bay pitch: the record's surveyed length over its 22 nave arches.
        let l = (r.south_west[0] - r.north_west[0]).hypot(r.south_west[1] - r.north_west[1]);
        l / sp.body.arches_per_frontage
    };
    let top = sp.body.parapet_top_m;
    let (c0, c1) = (inf.cornice[0], inf.cornice[1]);
    let wall_t = inf.wall_m;
    let gallery = inf.gallery_depth_m;
    let ceil = inf.gallery_ceiling_m;
    let corner_pier: f64 = 2.2; // INFERRED: the wing's end piers

    // ---- the main block's walls (frame (u, v); v = 0 the plaza front, -depth the bay front) ----
    let west_n = Wall::new([0.0, 0.0], [pu0, 0.0], [0.0, 1.0]);
    let west_s = Wall::new([pu1, 0.0], [length, 0.0], [0.0, 1.0]);
    let bay = Wall::new([length, -depth], [0.0, -depth], [0.0, -1.0]);
    let end_s = Wall::new([length, 0.0], [length, -depth], [1.0, 0.0]);
    let end_n = Wall::new([0.0, -depth], [0.0, 0.0], [-1.0, 0.0]);
    let mut counts = [0usize; 3];
    for (i, (w, with_gallery, ends)) in [(west_n, true, [true, false]), (west_s, true, [false, true]), (bay, true, [true, true]), (end_s, false, [true, true]), (end_n, false, [true, true])].into_iter().enumerate() {
        let pier0 = if ends[0] { corner_pier } else { 1.6 };
        let pier1 = if ends[1] { corner_pier } else { 1.6 };
        let centres = bays(0.0, w.len, pitch, pier0.max(pier1));
        if i < 3 {
            counts[i] = centres.len();
        }
        let bay_mezz = b.arch_v2 && i == 2;
        let arcade: Vec<Op> = centres
            .iter()
            .map(|&c| Op {
                s: c,
                w: inf.arcade_arch_width_m,
                sill: 0.0,
                spring: if bay_mezz { 4.95 } else { inf.arcade_spring_m },
                arch: !bay_mezz,
            })
            .collect();
        let upper: Vec<Op> = centres
            .iter()
            .map(|&c| {
                if bay_mezz {
                    // Bayward lunette arches sitting cleanly above the cantilevered glass mezzanine
                    // (`y_top = 8.45 m`, lunette sill `9.20 m`, spring `9.85 m`, crown `12.45 m`).
                    Op { s: c, w: 5.2, sill: 9.20, spring: 9.85, arch: true }
                } else {
                    Op { s: c, w: inf.upper_arch_width_m, sill: inf.upper_sill_m, spring: inf.upper_spring_m, arch: true }
                }
            })
            .collect();
        // the overlap at a corner: long boxes run past the wall's ends by their projection.
        let ext = |p: f64| [-p, w.len + p];
        let mut ops = arcade.clone();
        ops.extend(upper.iter().copied());
        if bay_mezz {
            // (`--ferry-architecture`, sheet_02 frame 11): bayward ground storey stays Colusa sandstone
            // while the upper lunette spandrel wall & parapet above the cantilevered glass mezzanine
            // are weathered slate-blue standing-seam metal (`F::BayMetal` -> `painted-steel-light`).
            b.panel_bands(F::Stone, &w, [0.0, w.len], [foot, inf.string_course[0]], &[], 0.0, &arcade, 1.0);
            b.panel_bands(F::BayMetal, &w, [0.0, w.len], [inf.string_course[0], c1], &[], 0.0, &upper, 1.0);
        } else {
            b.panel_bands(F::Stone, &w, [0.0, w.len], [foot, c1], &[inf.string_course[0]], 0.0, &ops, 1.0);
        }
        for o in &arcade {
            let back = if with_gallery { Back::Open } else { Back::Shop };
            b.opening(&w, o, wall_t, back, 0.42, false, false);
        }
        for o in &upper {
            if bay_mezz {
                // Sleek shallow standing-seam metal reveal (`0.22 m` instead of `0.70 m` masonry cave)
                // with a slim flush metal arch rim (NO chunky projecting stone keystone!) so `hero6`
                // views the real glazed diamond-lattice lunettes cleanly above the mezzanine canopy.
                b.opening_in(F::BayMetal, F::BayMetal, &w, o, 0.22, Back::Glass, 0.0, true, true);
                let rim_c = mul(b.tone(F::BayMetal), 0.90);
                let want_b = b.wn(&w, 1.0);
                let (r0, r1, pr_r) = (o.r(), o.r() + 0.11, 0.055);
                for ai in 0..ARC {
                    let a0 = PI - PI * ai as f64 / ARC as f64;
                    let a1 = PI - PI * (ai + 1) as f64 / ARC as f64;
                    let at = |b: &B, th: f64, rr: f64, dd: f64| b.p(&w, o.s + rr * th.cos(), o.spring + rr * th.sin(), dd);
                    let f_q = [at(&b, a0, r0, pr_r), at(&b, a1, r0, pr_r), at(&b, a1, r1, pr_r), at(&b, a0, r1, pr_r)];
                    let o_q = [at(&b, a0, r1, 0.0), at(&b, a1, r1, 0.0), at(&b, a1, r1, pr_r), at(&b, a0, r1, pr_r)];
                    let mid_a = 0.5 * (a0 + a1);
                    let t_a = b.wt(&w, mid_a.cos());
                    let out_n = [t_a[0], mid_a.sin(), t_a[2]];
                    let m_bm = b.mesh(F::BayMetal);
                    quad(m_bm, f_q[0], f_q[1], f_q[2], f_q[3], rim_c, want_b);
                    quad(m_bm, o_q[0], o_q[1], o_q[2], o_q[3], rim_c, out_n);
                }
            } else {
                b.opening(&w, o, upper_reveal, Back::Glass, 0.3, true, true);
                // dirt washed off the sill, down to the string course and over its face
                b.sill_streaks(F::Stone, &w, o, o.sill - 0.16, o.sill - 0.16 - inf.string_course[1], 0.0);
                b.sill_streaks(F::Trim, &w, o, inf.string_course[1], inf.string_course[1] - inf.string_course[0], 0.25);
            }
        }
        // the base course between the arches, and the rusticated piers over it
        let mut spans = Vec::new();
        let mut cur = 0.0;
        for o in &arcade {
            spans.push([cur, o.l()]);
            cur = o.rt();
        }
        spans.push([cur, w.len]);
        b.plinth(&w, &spans, foot, (inf.plinth_m, 0.12));
        b.rustication(&w, &spans, inf.arcade_spring_m);
        // string course, pilasters with their capitals, frieze band, cornice, parapet, coping
        let (sc0, sc1) = (inf.string_course[0], inf.string_course[1]);
        b.wbox(F::Trim, &w, ext(0.25), [sc0, sc1], [0.0, 0.25], false, true, 1.0);
        let pw = inf.pilaster_width_m;
        let mut edges: Vec<f64> = upper.windows(2).map(|p| (p[0].rt() + p[1].l()) / 2.0).collect();
        edges.push(pw / 2.0 + 0.15);
        edges.push(w.len - pw / 2.0 - 0.15);
        for e in edges {
            if bay_mezz {
                // Standing-seam weathered slate-blue metal pilaster ribs between bayward lunettes.
                b.wbox(F::BayMetal, &w, [e - pw * 0.38, e + pw * 0.38], [sc1, inf.frieze[0]], [0.0, 0.12], false, false, 0.92);
            } else {
                b.wbox(F::Trim, &w, [e - pw / 2.0, e + pw / 2.0], [sc1, inf.frieze[0] - 0.3], [0.0, 0.14], false, false, 1.0);
                b.wbox(F::Trim, &w, [e - pw / 2.0 - 0.1, e + pw / 2.0 + 0.1], [inf.frieze[0] - 0.3, inf.frieze[0]], [0.0, 0.22], false, true, 1.0);
                let k = h01(e, w.a[1] + w.len, 3);
                b.stain(F::Trim, &w, [e - pw / 2.0, e + pw / 2.0], inf.frieze[0] - 0.3, inf.frieze[0] - 0.3 - 1.2 - 1.6 * k, 0.14, 0.7 + 0.3 * k);
            }
        }
        let cornice_k = if bay_mezz { F::BayMetal } else { F::Trim };
        b.wbox(cornice_k, &w, ext(0.3), [inf.frieze[0], inf.frieze[0] + 0.18], [0.0, 0.18], false, true, 1.0);
        b.wbox(cornice_k, &w, ext(0.45), [c0, c0 + (c1 - c0) * 0.45], [0.0, 0.45], false, true, 1.0);
        let pr = inf.cornice_projection_m;
        b.wbox(cornice_k, &w, ext(pr), [c0 + (c1 - c0) * 0.45, c1], [0.0, pr], false, true, 1.0);
        // the second pass: modillions under the corona, its crown moulding, and the
        // dirt the cornice's drip washes down the frieze and the pilasters' heads.
        // Bayward standing-seam metal cornice (`sheet_02` frame `11`) has a clean sleek fascia without stone modillions.
        if !bay_mezz {
            b.modillions_in(cornice_k, &w, [0.3, w.len - 0.3], c0 + (c1 - c0) * 0.45, 0.45, pr);
            b.crown(&w, ext(pr + 0.06), c1, pr);
            b.under_cornice(&w, [0.0, w.len], c0, upper.first().map(|o| o.top() + 0.05).unwrap_or(c0 - 1.0));
            b.wbox(F::Stone, &w, [0.0, w.len], [c1, top - 0.12], [-0.5, 0.0], true, false, 1.0);
            b.wbox(F::Trim, &w, ext(0.1), [top - 0.12, top], [-0.6, 0.1], true, true, 1.0);
        } else {
            b.wbox(F::BayMetal, &w, [0.0, w.len], [c1, top - 0.12], [-0.5, 0.0], true, false, 0.96);
            b.wbox(F::BayMetal, &w, ext(0.1), [top - 0.12, top], [-0.6, 0.1], true, true, 0.88);
        }
        // the gallery behind the arcade
        if with_gallery && !arcade.is_empty() {
            let (g0, g1) = (arcade[0].l() - 0.8, arcade[arcade.len() - 1].rt() + 0.8);
            let back_d = -wall_t - gallery;
            // the front wall's inner face (seen through the other arches)
            b.panel(F::Stone, &w, [g0, g1], [0.0, ceil], -wall_t, -1.0, &arcade, 0.68);
            // the ceiling
            {
                let col = mul(b.tone(F::Stone), 0.64);
                let q = [b.p(&w, g0, ceil, -wall_t), b.p(&w, g1, ceil, -wall_t), b.p(&w, g1, ceil, back_d), b.p(&w, g0, ceil, back_d)];
                quad(b.mesh(F::Stone), q[0], q[1], q[2], q[3], col, [0.0, -1.0, 0.0]);
            }
            // the back wall's warm glazed marketplace shop fronts, one per bay
            let shops: Vec<Op> = centres.iter().map(|&c| Op { s: c, w: inf.arcade_arch_width_m - 0.6, sill: 0.0, spring: inf.arcade_spring_m - 0.9, arch: true }).collect();
            let back_wall = Wall { a: [w.a[0] + w.n[0] * back_d, w.a[1] + w.n[1] * back_d], ..w };
            b.panel(F::Stone, &back_wall, [g0, g1], [0.0, ceil], 0.0, 1.0, &shops, 0.72);
            for o in &shops {
                b.reveal(F::Stone, &back_wall, o, 0.0, -0.25, false, 0.65);
                // (`--ferry-interior`) Open the 3 central east bayfront portals (`u = 86.99, 95.91, 104.84`)
                // straight into the walkable Great Nave east cross-passage instead of a solid dead-end pane.
                let open_bay_portal = interior_on
                    && i == 2
                    && crate::ferry_interior::EAST_OPEN_PORTAL_US
                        .iter()
                        .any(|&eu| ((length - o.s) / s - eu).abs() < 1.5);
                if !open_bay_portal {
                    let k = b.shop_tone(&back_wall, o.s);
                    b.pane(F::Shop, &back_wall, o, -0.25, k);
                    b.mullions(&back_wall, o, -0.25, true);
                }
            }
            // its end walls
            for (sx, sign) in [(g0, 1.0), (g1, -1.0)] {
                let q = [b.p(&w, sx, 0.0, -wall_t), b.p(&w, sx, 0.0, back_d), b.p(&w, sx, ceil, back_d), b.p(&w, sx, ceil, -wall_t)];
                let want = b.wt(&w, sign);
                let col = mul(b.tone(F::Stone), 0.68);
                quad(b.mesh(F::Stone), q[0], q[1], q[2], q[3], col, want);
            }
            // the paved floor, out to the face (split into exact scoring strips under `--ferry-architecture`)
            {
                let col = b.tone(F::Floor);
                if b.arch_v2 {
                    // Two clean strips along gallery depth so every quad spans <= 4 * sf_scoring_pitch_m.
                    let mid_d = 0.5 * back_d;
                    for (da, db) in [(0.0, mid_d), (mid_d, back_d)] {
                        let q = [b.p(&w, g0, 0.02, da), b.p(&w, g1, 0.02, da), b.p(&w, g1, 0.02, db), b.p(&w, g0, 0.02, db)];
                        let vs = [b.f.local([q[0][0], q[0][2]])[1], b.f.local([q[1][0], q[1][2]])[1], b.f.local([q[2][0], q[2][2]])[1], b.f.local([q[3][0], q[3][2]])[1]];
                        let vmax = vs.into_iter().fold(f64::NEG_INFINITY, f64::max);
                        let anchor_v = (vmax / floor_strip_w).ceil() * floor_strip_w;
                        let before = b.mesh(F::Floor).positions.len() / 3;
                        quad(b.mesh(F::Floor), q[0], q[1], q[2], q[3], col, [0.0, 1.0, 0.0]);
                        let after = b.mesh(F::Floor).positions.len() / 3;
                        for vi in before..after {
                            let vx = b.mesh(F::Floor).positions[3 * vi];
                            let vz = b.mesh(F::Floor).positions[3 * vi + 2];
                            let v_loc = b.f.local([vx, vz])[1];
                            floor_tags.push(tag_for_kd(sf_scoring_pitch_m + (anchor_v - v_loc)));
                        }
                    }
                } else {
                    let q = [b.p(&w, g0, 0.02, 0.0), b.p(&w, g1, 0.02, 0.0), b.p(&w, g1, 0.02, back_d), b.p(&w, g0, 0.02, back_d)];
                    quad(b.mesh(F::Floor), q[0], q[1], q[2], q[3], col, [0.0, 1.0, 0.0]);
                }
            }
            // (`--ferry-architecture`) Open arcade structural ceiling beams, inner pier bronze half-bowl
            // wall-wash sconces (`sheet_01` frame `04`), and vintage hanging enamel-dome pendant lamps
            // suspended down the centerline of each open nave archway (`08_Farmers_Market...jpg`).
            if b.arch_v2 {
                let pend_d = -wall_t - gallery * 0.44;
                let stem_c = b.tone(F::Frame);
                let globe_c: Rgb = [0.95, 0.84, 0.62];
                for pair in arcade.windows(2) {
                    let pier_s = 0.5 * (pair[0].rt() + pair[1].l());
                    // Transverse structural ceiling beam crossing the open arcade soffit at each pier.
                    b.wbox(F::Trim, &w, [pier_s - 0.24, pier_s + 0.24], [ceil - 0.34, ceil], [back_d, -wall_t], false, true, 0.72);
                    // Dark-bronze half-bowl architectural wall-wash sconce mounted on the inner pier face (`y = 3.25 m`).
                    b.wbox(F::Frame, &w, [pier_s - 0.22, pier_s + 0.22], [3.10, 3.36], [-wall_t - 0.24, -wall_t], true, true, 0.85);
                    b.wbox(F::Sash, &w, [pier_s - 0.18, pier_s + 0.18], [3.35, 3.39], [-wall_t - 0.21, -wall_t - 0.02], false, false, 1.0);
                }
                for o in &arcade {
                    let top_p = b.p(&w, o.s, ceil, pend_d);
                    let lamp_y = ceil - 1.50;
                    // Slender 4-sided suspension stem + flared enamel shade + warm diffuser bowl (28 tris/lamp).
                    b.wbox(F::Frame, &w, [o.s - 0.025, o.s + 0.025], [lamp_y + 0.14, ceil], [pend_d - 0.025, pend_d + 0.025], false, false, 0.90);
                    let shade_prof = [[0.08, b.f.base + lamp_y + 0.22], [0.30, b.f.base + lamp_y + 0.05]];
                    b.mesh(F::Frame).lathe(top_p[0], top_p[2], &shade_prof, 4, stem_c, None, None);
                    let bulb_prof = [[0.16, b.f.base + lamp_y + 0.05], [0.0, b.f.base + lamp_y - 0.12]];
                    b.mesh(F::Sash).lathe(top_p[0], top_p[2], &bulb_prof, 4, globe_c, None, None);
                }
            }
        }
    }

    // ---- the entrance pavilion ----
    let ptop = if b.arch_v2 { PAV_V2_PARAPET_TOP_M } else { inf.pavilion_parapet_top_m };
    let pback = -(14.0_f64.min(depth * 0.4)); // INFERRED: the tall block's depth behind the plaza front
    let pfront = Wall::new([pu0, pd], [pu1, pd], [0.0, 1.0]);
    let pside_n = Wall::new([pu0, pback], [pu0, pd], [-1.0, 0.0]);
    let pside_s = Wall::new([pu1, pd], [pu1, pback], [1.0, 0.0]);
    let prear = Wall::new([pu1, pback], [pu0, pback], [0.0, -1.0]);
    {
        let w = pfront;
        let mid = w.len / 2.0;
        let pp = inf.pavilion_arch_pitch_m;
        if b.arch_v2 {
            // (`--ferry-architecture`, Sheet A-01 1:1 elevation):
            // 3 monumental central bays (`PAV_V2_PITCH_M = 9.23 m`, `6.60 m` portals under slim `1.30 m`
            // spandrel and `7.00 m` giant transparent lacy arches looking into real lit 2F gallery rooms),
            // 2 flanking side bays (`±17.25 m`: `4.40 m` arched ground portals + 3 grouped square lattice windows),
            // all 6 pairs (12) full-height giant-order Corinthian columns (`y = 1.85..13.45 m`),
            // continuous `F::CorniceCove` horizontal LED strip at `y = 15.10 m`, and sleek `2.10 m`
            // stepped classical parapet (`15.80..17.90 m`) topped by 5 roofline flagpoles at `17.90 m`.
            let pp_v2 = PAV_V2_PITCH_M;
            let main_c = [mid - pp_v2, mid, mid + pp_v2];
            let side_c = [mid + PAV_V2_SIDE_BAY_OFFSETS_M[0], mid + PAV_V2_SIDE_BAY_OFFSETS_M[1]];
            let (pc0, pc1) = (PAV_V2_CORNICE[0], PAV_V2_CORNICE[1]);
            let ground_main: Vec<Op> = main_c
                .iter()
                .map(|&c| Op { s: c, w: PAV_V2_PORTAL_W_M, sill: 0.0, spring: 4.90, arch: false })
                .collect();
            let ground_side: Vec<Op> = side_c
                .iter()
                .map(|&c| Op { s: c, w: 4.40, sill: 0.0, spring: 4.60, arch: true })
                .collect();
            let upper_main: Vec<Op> = main_c
                .iter()
                .map(|&c| Op { s: c, w: PAV_V2_ARCH_W_M, sill: 6.20, spring: 9.30, arch: true })
                .collect();
            let mut upper_side: Vec<Op> = Vec::with_capacity(6);
            for &scx in &side_c {
                for off in [-1.42, 0.0, 1.42] {
                    upper_side.push(Op { s: scx + off, w: 1.04, sill: 8.80, spring: 11.40, arch: false });
                }
            }
            // Split front stone face cleanly at P2 (`mid - 13.85`) and P5 (`mid + 13.85`) so flanking
            // 6.80 m arched ground portals (`0..6.80` / `8.80..11.40`, band split `7.80`) and central
            // bays (`0..4.90` / `6.20..12.80`, band split `5.55`) never cross a horizontal band edge.
            let s_l = (mid + PAV_V2_COL_OFFSETS_M[1]).clamp(0.85, w.len - 0.85);
            let s_r = (mid + PAV_V2_COL_OFFSETS_M[4]).clamp(0.85, w.len - 0.85);
            let mut left_ops = vec![ground_side[0]];
            left_ops.extend_from_slice(&upper_side[0..3]);
            let mut center_ops = ground_main.clone();
            center_ops.extend_from_slice(&upper_main);
            let mut right_ops = vec![ground_side[1]];
            right_ops.extend_from_slice(&upper_side[3..6]);
            b.panel_bands(F::Stone, &w, [0.0, s_l], [foot, pc1], &[7.80], 0.0, &left_ops, 1.0);
            b.panel_bands(F::Stone, &w, [s_l, s_r], [foot, pc1], &[5.55], 0.0, &center_ops, 1.0);
            b.panel_bands(F::Stone, &w, [s_r, w.len], [foot, pc1], &[7.80], 0.0, &right_ops, 1.0);

            // 3 Monumental Central Ground Portals (`y = 0.0..4.90 m`, `w = 6.60 m`).
            for (idx, o) in ground_main.iter().enumerate() {
                let portal_depth = wall_t + 2.8;
                let at_rev = b.mark(F::Stone);
                b.reveal(F::Stone, &w, o, 0.0, -portal_depth, false, 0.84);
                if let Some(deep) = b.rl.as_ref().map(|r| r.reveal_deep_tone) {
                    let rref = b.wref(&w);
                    b.shade_from(F::Stone, at_rev, &move |p| 1.0 - (1.0 - deep) * 0.45 * smooth(-rref.d(p) / portal_depth));
                }
                if idx == 2 {
                    // Right central portal: wide-open sightline directly onto the real 1898 Grand Stone Staircase!
                    b.pavilion_right_grand_staircase(&w, o, portal_depth, interior_on);
                } else if !interior_on {
                    b.central_portal_entry(&w, o, -portal_depth);
                } else if o.spring > 3.86 + 0.05 {
                    // (`--ferry-interior`) Keep the dressed stone vestibule lintel above the open
                    // portal transom (`3.86..4.90 m`) while leaving Left & Center west doors wide open.
                    b.wbox(F::Trim, &w, [o.l(), o.rt()], [3.86, o.spring], [-portal_depth - 0.02, -portal_depth + 0.06], false, true, 0.86);
                }
                // Paved vestibule floor continuing scored promenade slabs flush into the vestibule.
                {
                    let floor_d = if idx == 2 { -2.62 } else { -portal_depth };
                    let q = [b.p(&w, o.l(), 0.02, 0.0), b.p(&w, o.rt(), 0.02, 0.0), b.p(&w, o.rt(), 0.02, floor_d), b.p(&w, o.l(), 0.02, floor_d)];
                    let vmax = q.iter().map(|pt| b.f.local([pt[0], pt[2]])[1]).fold(f64::NEG_INFINITY, f64::max);
                    let anchor_v = (vmax / floor_strip_w).ceil() * floor_strip_w;
                    let col = b.tone(F::Floor);
                    let before = b.mesh(F::Floor).positions.len() / 3;
                    quad(b.mesh(F::Floor), q[0], q[1], q[2], q[3], col, [0.0, 1.0, 0.0]);
                    let after = b.mesh(F::Floor).positions.len() / 3;
                    for vi in before..after {
                        let vx = b.mesh(F::Floor).positions[3 * vi];
                        let vz = b.mesh(F::Floor).positions[3 * vi + 2];
                        let v_loc = b.f.local([vx, vz])[1];
                        floor_tags.push(tag_for_kd(sf_scoring_pitch_m + (anchor_v - v_loc)));
                    }
                }
                // Clean molded stone cornice/transom soffit over each portal (`4.90..5.22 m`) under the slim 1.30 m spandrel.
                b.wbox(F::Trim, &w, [o.l() - 0.18, o.rt() + 0.18], [o.spring, o.spring + 0.32], [0.0, 0.22], false, true, 1.0);
                // Center portal (`idx == 1`): cool slate-teal-grey (`#55686B`, linear `[0.092, 0.138, 0.145]`)
                // smooth transom fascia (`y = 3.35..4.90 m`, `fascia_d = -0.10 m`) carrying raised dark-bronze
                // `MARKETPLACE AND FERRIES` lettering (`y = 3.92..4.34 m`, centered across the 6.60 m span).
                if idx == 1 {
                    let fascia_d = -0.10;
                    // Divided by `bay-metal` bake `[0.3231, 0.3515, 0.3663]` * vertical sky `0.94` -> exact `#55686B`.
                    let slate_teal_vc: Rgb = [0.303, 0.418, 0.421];
                    b.wbox_rgb(F::BayMetal, &w, [o.l() + 0.02, o.rt() - 0.02], [3.35, o.spring], [fascia_d - 0.26, fascia_d], true, true, slate_teal_vc);
                    let rail_l = o.l() + 0.50;
                    let rail_r = o.rt() - 0.50;
                    b.wbox(F::Frame, &w, [rail_l, rail_r], [3.875, 3.918], [fascia_d, fascia_d + 0.048], false, true, 0.78);
                    let up_n = b.wn(&w, 1.0);
                    let bronze_c: Rgb = [0.056, 0.044, 0.036];
                    let text_d = fascia_d + 0.058;
                    let run_w = rail_r - rail_l - 0.12;
                    let tokens: [(&str, f64); 3] = [("MARKETPLACE", 1.0), ("AND", 0.62), ("FERRIES", 1.0)];
                    let gap_u = 1.40;
                    let total_units: f64 = 11.0 + gap_u + 3.0 * 0.72 + gap_u + 7.0;
                    let unit_w = run_w / total_units;
                    let mut cur_s = rail_l + 0.06;
                    for (t_idx, (word, h_scale)) in tokens.iter().enumerate() {
                        if t_idx > 0 {
                            cur_s += unit_w * gap_u;
                        }
                        let ch_step = unit_w * if *h_scale < 0.8 { 0.72 } else { 1.0 };
                        let lw = ch_step * 0.72;
                        let lh = 0.42 * h_scale;
                        let st = (lw * 0.25).clamp(0.038, 0.050);
                        let y0 = 3.92;
                        for ch in word.chars() {
                            let x0 = cur_s + (ch_step - lw) * 0.5;
                            let strokes: &[[f64; 4]] = match ch {
                                'M' => &[[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.5, 0.38], [1.0, 1.0, 0.5, 0.38]],
                                'A' => &[[0.0, 0.0, 0.5, 1.0], [1.0, 0.0, 0.5, 1.0], [0.22, 0.36, 0.78, 0.36]],
                                'R' => &[[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.82, 1.0], [0.82, 1.0, 0.82, 0.54], [0.0, 0.54, 0.82, 0.54], [0.46, 0.54, 0.95, 0.0]],
                                'K' => &[[0.05, 0.0, 0.05, 1.0], [0.95, 1.0, 0.12, 0.48], [0.22, 0.54, 0.95, 0.0]],
                                'E' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.92, 1.0], [0.05, 0.52, 0.76, 0.52], [0.05, 0.0, 0.92, 0.0]],
                                'T' => &[[0.0, 1.0, 1.0, 1.0], [0.5, 0.0, 0.5, 1.0]],
                                'P' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.85, 1.0], [0.85, 1.0, 0.85, 0.52], [0.05, 0.52, 0.85, 0.52]],
                                'L' => &[[0.08, 0.0, 0.08, 1.0], [0.08, 0.0, 0.92, 0.0]],
                                'C' => &[[0.92, 1.0, 0.08, 1.0], [0.08, 1.0, 0.08, 0.0], [0.08, 0.0, 0.92, 0.0]],
                                'N' => &[[0.05, 0.0, 0.05, 1.0], [0.95, 0.0, 0.95, 1.0], [0.05, 1.0, 0.95, 0.0]],
                                'D' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.72, 1.0], [0.72, 1.0, 0.95, 0.72], [0.95, 0.72, 0.95, 0.28], [0.95, 0.28, 0.72, 0.0], [0.05, 0.0, 0.72, 0.0]],
                                'F' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.92, 1.0], [0.05, 0.52, 0.76, 0.52]],
                                'I' => &[[0.5, 0.0, 0.5, 1.0]],
                                'S' => &[[0.92, 1.0, 0.08, 1.0], [0.08, 1.0, 0.08, 0.52], [0.08, 0.52, 0.92, 0.52], [0.92, 0.52, 0.92, 0.0], [0.92, 0.0, 0.08, 0.0]],
                                _ => &[],
                            };
                            for &[ax, ay, bx, by] in strokes {
                                let pa = b.p(&w, x0 + ax * lw, y0 + ay * lh, text_d);
                                let pb = b.p(&w, x0 + bx * lw, y0 + by * lh, text_d);
                                b.mesh(F::Frame).beam_up(pa, pb, st, 0.064, bronze_c, Some(up_n));
                            }
                            cur_s += ch_step;
                        }
                    }
                }
            }

            // 2 Flanking Side Bays (`±17.25 m`): arched ground portal (`4.40 m`, `0..6.80 m`) with fine radial/diamond tracery.
            for o in &ground_side {
                b.opening(&w, o, wall_t + 0.8, Back::Shop, 0.34, false, false);
                b.fanlight_diamond_tracery(&w, o, -(wall_t + 0.8), 0.09, 0.10, F::Sash);
            }

            // 3 Giant Transparent 2F Glazed Arches (`7.00 m` wide, `sill = 6.20 m`, `spring = 9.30 m`, `crown = 12.80 m`)
            // backed by our real 3D lit 2F Pavilion Gallery Room!
            let arch_depth = 0.78;
            for o in &upper_main {
                let at_rev = b.mark(F::Stone);
                b.reveal(F::Stone, &w, o, 0.0, -arch_depth, true, 0.82);
                if let Some(deep) = b.rl.as_ref().map(|r| r.reveal_deep_tone) {
                    let rref = b.wref(&w);
                    b.shade_from(F::Stone, at_rev, &move |p| 1.0 - (1.0 - deep) * smooth(-rref.d(p) / arch_depth));
                }
                b.pavilion_arch_filigree(&w, o, -arch_depth);
                b.archivolt_in(F::Trim, &w, o, 0.38, 0.10, 0.0);
                // Molded stone sill ledge at `y = 6.02..6.20 m` capping the slim `1.30 m` spandrel band (`4.90..6.20 m`).
                b.wbox(F::Trim, &w, [o.l() - 0.18, o.rt() + 0.18], [o.sill - 0.18, o.sill], [0.0, 0.20], false, true, 1.0);
                b.sill_streaks(F::Stone, &w, o, o.sill - 0.18, 0.75, 0.0);
                // Sculpted circular Beaux-Arts stone spandrel medallions flanking each giant arch crown.
                let want_m = b.wn(&w, 1.0);
                let col_ring = b.tone(F::Trim);
                let col_boss = mul(col_ring, 0.94);
                let med_y = o.spring + o.r() - 0.52;
                let segs_m = 10usize;
                for sgn in [-1.0_f64, 1.0_f64] {
                    let ms = o.s + sgn * (o.r() - 0.50);
                    let r_out = 0.38;
                    let r_in = 0.22;
                    for j in 0..segs_m {
                        let a0 = 2.0 * PI * j as f64 / segs_m as f64;
                        let a1 = 2.0 * PI * (j + 1) as f64 / segs_m as f64;
                        let p0_o = b.p(&w, ms + r_out * a0.cos(), med_y + r_out * a0.sin(), 0.11);
                        let p1_o = b.p(&w, ms + r_out * a1.cos(), med_y + r_out * a1.sin(), 0.11);
                        let p0_i = b.p(&w, ms + r_in * a0.cos(), med_y + r_in * a0.sin(), 0.08);
                        let p1_i = b.p(&w, ms + r_in * a1.cos(), med_y + r_in * a1.sin(), 0.08);
                        let ctr_b = b.p(&w, ms, med_y, 0.15);
                        let m_tr = b.mesh(F::Trim);
                        quad(m_tr, p0_i, p1_i, p1_o, p0_o, col_ring, want_m);
                        tri(m_tr, ctr_b, p0_i, p1_i, col_boss, want_m);
                    }
                }
            }
            b.pavilion_2f_gallery_room(&w, main_c, mid);

            // Flanking side bay 3 grouped square lattice windows (`y = 8.80..11.40 m`) on continuous molded sill (`8.56..8.80 m`).
            for &scx in &side_c {
                b.wbox(F::Trim, &w, [scx - 2.15, scx + 2.15], [8.56, 8.80], [0.0, 0.22], false, true, 1.0);
            }
            for o in &upper_side {
                let at = b.mark(F::Stone);
                b.reveal(F::Stone, &w, o, 0.0, -upper_reveal, true, 0.78);
                if let Some(deep) = b.rl.as_ref().map(|r| r.reveal_deep_tone) {
                    let rref = b.wref(&w);
                    b.shade_from(F::Stone, at, &move |p| 1.0 - (1.0 - deep) * smooth(-rref.d(p) / upper_reveal));
                }
                b.pane(F::Glass, &w, o, -upper_reveal, 1.0);
                b.triple_window_sash(&w, o, -upper_reveal);
                b.surround(&w, o, 0.15, 0.10);
                b.sill_streaks(F::Stone, &w, o, 8.56, 1.0, 0.0);
            }

            // Ground-floor plinth & banded rustication across piers between the 5 portals.
            let mut ground_all: Vec<Op> = ground_main.iter().chain(ground_side.iter()).copied().collect();
            ground_all.sort_by(|a, b| a.s.total_cmp(&b.s));
            let mut spans = Vec::new();
            let mut cur = 0.0;
            for o in &ground_all {
                spans.push([cur, o.l()]);
                cur = o.rt();
            }
            spans.push([cur, w.len]);
            b.plinth(&w, &spans, foot, (inf.plinth_m, 0.14));
            b.rustication(&w, &spans, 4.90);

            // Continuous architrave over capitals (`13.45..13.78 m`), clean frieze (`13.78..14.66 m`),
            // dentil course (`14.66..14.88 m`), bed-mould (`14.90..15.14 m`), continuous `F::CorniceCove`
            // horizontal LED strip (`15.04..15.14 m`), projecting corona (`15.14..15.80 m`) & modillions.
            b.wbox(F::Trim, &w, [-0.28, w.len + 0.28], [13.45, 13.78], [0.0, 0.22], false, true, 1.0);
            for &mc in &main_c {
                b.wbox(F::Trim, &w, [mc - 2.95, mc + 2.95], [13.92, 14.52], [0.0, 0.12], false, true, 0.94);
            }
            {
                let d_span = w.len - 0.8;
                let d_pitch = 0.48;
                let dn = (d_span / d_pitch).floor().max(1.0) as usize;
                let dp = d_span / dn as f64;
                for dk in 0..dn {
                    let ds = 0.4 + dp * (dk as f64 + 0.5);
                    b.wbox(F::Trim, &w, [ds - 0.09, ds + 0.09], [pc0 - 0.24, pc0 - 0.02], [0.0, 0.28], false, true, 0.96);
                }
            }
            b.wbox(F::Trim, &w, [-0.45, w.len + 0.45], [pc0, 15.14], [0.0, 0.56], false, true, 1.0);
            b.wbox(F::Trim, &w, [-0.96, w.len + 0.96], [15.14, pc1], [0.0, 0.96], false, true, 1.0);
            b.modillions(&w, [0.4, w.len - 0.4], 15.14, 0.56, 0.96);
            b.crown(&w, [-1.02, w.len + 1.02], pc1, 0.96);
            b.under_cornice(&w, [0.0, w.len], pc0, 13.80);
            // Continuous razor-sharp horizontal LED cove ribbon along the upper cornice crown ledge (`y = 15.72..15.88 m`).
            b.wbox(F::CorniceCove, &w, [-1.04, w.len + 1.04], [15.72, 15.88], [0.86, 1.04], true, true, 1.0);

            // Sleek `2.10 m` classical parapet (`15.80..17.90 m`) — only `+1.80 m` taller than the `16.10 m` wings!
            b.wbox(F::Stone, &w, [0.0, w.len], [pc1, ptop - 0.28], [-0.55, 0.0], true, false, 1.0);
            b.wbox(F::Trim, &w, [-0.12, w.len + 0.12], [ptop - 0.28, ptop], [-0.62, 0.24], true, true, 1.0);
            // Framed recessed classical parapet panels between the 6 column pairs (`16.18..17.32 m`).
            let col_axes: [f64; 6] = PAV_V2_COL_OFFSETS_M.map(|off| (mid + off).clamp(0.85, w.len - 0.85));
            for pair in col_axes.windows(2) {
                let (pa, pb) = (pair[0] + 1.25, pair[1] - 1.25);
                if pb - pa > 1.8 {
                    let (ty0, ty1) = (pc1 + 0.36, ptop - 0.56);
                    b.wbox(F::Trim, &w, [pa, pb], [ty0, ty0 + 0.12], [0.0, 0.16], false, true, 0.98);
                    b.wbox(F::Trim, &w, [pa, pb], [ty1 - 0.12, ty1], [0.0, 0.16], false, true, 0.98);
                    b.wbox(F::Trim, &w, [pa, pa + 0.14], [ty0, ty1], [0.0, 0.16], false, false, 0.98);
                    b.wbox(F::Trim, &w, [pb - 0.14, pb], [ty0, ty1], [0.0, 0.16], false, false, 0.98);
                }
            }

            // All 6 Pairs (12) Full-Height Giant-Order Corinthian Columns (`P1..P6`: `1.85..13.45 m`) +
            // sidewalk pedestals, twin uplights, resaults, stepped cornice cove LEDs, and parapet attic dies.
            for p_col in col_axes {
                b.pavilion_corinthian_column_pair(&w, p_col, foot, ptop, pc0, pc1);
            }

            // 5 tapered white roofline flagpoles seated cleanly along the `17.90 m` pavilion parapet
            // + 6 along the north and south `16.10 m` nave parapets, with multi-stripe billowing civic flags.
            let sash_col = b.tone(F::Sash);
            let base = b.f.base;
            #[derive(Clone, Copy)]
            enum FlagStyle {
                Us,
                California,
                SfCity,
                PortSf,
                NavyCivic,
            }
            let emit_flag = |b: &mut B, fu: f64, fv: f64, y_top: f64, flen: f64, fh: f64, style: FlagStyle| {
                let segs = 5usize;
                let rows = 5usize;
                let navy: Rgb = [0.06, 0.11, 0.30];
                let red: Rgb = [0.62, 0.09, 0.09];
                let cream: Rgb = [0.88, 0.86, 0.81];
                let gold: Rgb = [0.84, 0.68, 0.16];
                let bear_brn: Rgb = [0.34, 0.21, 0.11];
                let sf_blue: Rgb = [0.12, 0.24, 0.48];
                for i in 0..segs {
                    let t0 = i as f64 / segs as f64;
                    let t1 = (i + 1) as f64 / segs as f64;
                    let w0 = (t0 * PI * 1.65).sin() * 0.16;
                    let w1 = (t1 * PI * 1.65).sin() * 0.16;
                    let droop0 = -0.14 * t0 * t0;
                    let droop1 = -0.14 * t1 * t1;
                    let u0 = fu + 0.06 + flen * t0;
                    let u1 = fu + 0.06 + flen * t1;
                    let v0 = fv - flen * 0.18 * t0 + w0;
                    let v1 = fv - flen * 0.18 * t1 + w1;
                    let shade = 0.90 + 0.14 * (t0 * PI * 1.65).cos();
                    for r_idx in 0..rows {
                        let f0 = r_idx as f64 / rows as f64;
                        let f1 = (r_idx + 1) as f64 / rows as f64;
                        let c_raw = match style {
                            FlagStyle::Us => {
                                if i < 2 && r_idx >= 2 {
                                    navy
                                } else if r_idx % 2 == 0 {
                                    red
                                } else {
                                    cream
                                }
                            }
                            FlagStyle::California => {
                                if r_idx == 0 {
                                    red
                                } else if i == 0 && r_idx == 4 {
                                    red
                                } else if (i == 2 || i == 3) && r_idx == 2 {
                                    bear_brn
                                } else {
                                    cream
                                }
                            }
                            FlagStyle::SfCity => {
                                if r_idx == 0 || r_idx == rows - 1 || i == 0 || i == segs - 1 {
                                    gold
                                } else if (i == 2) && (r_idx == 2 || r_idx == 3) {
                                    gold
                                } else {
                                    cream
                                }
                            }
                            FlagStyle::PortSf => {
                                if r_idx == 0 || r_idx == rows - 1 {
                                    sf_blue
                                } else if i == 2 && r_idx == 2 {
                                    gold
                                } else {
                                    cream
                                }
                            }
                            FlagStyle::NavyCivic => {
                                if r_idx == 2 && (i == 2 || i == 3) {
                                    gold
                                } else {
                                    navy
                                }
                            }
                        };
                        let c = mul(c_raw, shade);
                        let ya0 = y_top - fh + fh * f0 + droop0;
                        let yc0 = y_top - fh + fh * f1 + droop0;
                        let ya1 = y_top - fh + fh * f0 + droop1;
                        let yc1 = y_top - fh + fh * f1 + droop1;
                        let a = b.f.at(u0, v0, ya0);
                        let bb = b.f.at(u1, v1, ya1);
                        let cc = b.f.at(u1, v1, yc1);
                        let dd = b.f.at(u0, v0, yc0);
                        let nw_f = b.f.dir(0.0, 1.0, 0.0);
                        let sw_f = b.f.dir(0.0, -1.0, 0.0);
                        quad(b.mesh(F::Sash), a, bb, cc, dd, c, nw_f);
                        quad(b.mesh(F::Sash), dd, cc, bb, a, c, sw_f);
                    }
                }
            };
            let flag_specs: [(f64, f64, f64, f64, Option<FlagStyle>); 11] = [
                (pu0 + 2.8, pd - 0.35, ptop, 6.2, Some(FlagStyle::NavyCivic)),
                (pu0 + 11.2, pd - 0.35, ptop, 6.8, Some(FlagStyle::California)),
                ((pu0 + pu1) * 0.5, pd - 0.35, ptop, 7.2, Some(FlagStyle::SfCity)),
                (pu1 - 11.2, pd - 0.35, ptop, 6.8, Some(FlagStyle::PortSf)),
                (pu1 - 2.8, pd - 0.35, ptop, 6.2, Some(FlagStyle::NavyCivic)),
                (18.0, -0.35, top, 5.8, Some(FlagStyle::Us)),
                (42.0, -0.35, top, 5.8, None),
                (pu0 - 10.0, -0.35, top, 5.8, Some(FlagStyle::PortSf)),
                (pu1 + 10.0, -0.35, top, 5.8, Some(FlagStyle::SfCity)),
                (length - 42.0, -0.35, top, 5.8, None),
                (length - 18.0, -0.35, top, 5.8, Some(FlagStyle::California)),
            ];
            for (fp_u, fp_v, y_foot, pole_h, flag_style) in flag_specs {
                let p = b.f.at(fp_u, fp_v, 0.0);
                let prof = [
                    [0.095, base + y_foot],
                    [0.068, base + y_foot + pole_h * 0.5],
                    [0.042, base + y_foot + pole_h],
                    [0.105, base + y_foot + pole_h + 0.14],
                    [0.0, base + y_foot + pole_h + 0.26],
                ];
                b.mesh(F::Sash).lathe(p[0], p[2], &prof, 6, sash_col, None, None);
                if let Some(style) = flag_style {
                    emit_flag(&mut b, fp_u, fp_v, y_foot + pole_h - 0.15, 2.35, 1.45, style);
                }
            }
            // Iconic American flag atop the 83.1 m Ferry Building clock tower flagstaff.
            let tc_flag = b.f.local(sc(sp.tower.centre_surveyed));
            emit_flag(&mut b, tc_flag[0], tc_flag[1], sp.tower.flagstaff_top_m - 0.45, 3.2, 1.95, FlagStyle::Us);
        } else {
            let mut centres: Vec<f64> = vec![mid - pp, mid, mid + pp];
            let inner = pp + inf.pavilion_arch_width_m / 2.0 + 1.6;
            let side = bays(0.0, mid - inner + 0.0, pitch, 2.4);
            for c in &side {
                centres.push(*c);
                centres.push(w.len - c);
            }
            centres.sort_by(|a, b| a.total_cmp(b));
            let main = |c: f64| (c - mid).abs() <= pp + 0.1;
            let ground: Vec<Op> = centres.iter().map(|&c| Op { s: c, w: inf.pavilion_arch_width_m, sill: 0.0, spring: inf.pavilion_arch_spring_m, arch: true }).collect();
            let upper: Vec<Op> = centres.iter().map(|&c| Op { s: c, w: inf.pavilion_upper_arch_width_m, sill: inf.pavilion_upper_sill_m, spring: inf.pavilion_upper_spring_m, arch: true }).collect();
            let (pc0, pc1) = (inf.pavilion_cornice[0], inf.pavilion_cornice[1]);
            let attic: Vec<Op> = centres.iter().map(|&c| Op { s: c, w: 1.6, sill: pc1 + 0.8, spring: pc1 + 2.3, arch: false }).collect();
            let mut ops = ground.clone();
            ops.extend(upper.iter().copied());
            ops.extend(attic.iter().copied());
            let scy = inf.pavilion_arch_spring_m + inf.pavilion_arch_width_m / 2.0 + 0.25;
            b.panel_bands(F::Stone, &w, [0.0, w.len], [foot, ptop - 0.3], &[scy, pc1], 0.0, &ops, 1.0);
            for o in &ground {
                // the entrances: a vestibule with glazed doors at its back (wide open when `--ferry-interior` is on).
                let d = if main(o.s) { wall_t + 2.4 } else { wall_t };
                let back = if interior_on && main(o.s) { Back::Open } else { Back::Shop };
                b.opening(&w, o, d, back, 0.5, false, false);
            }
            for o in &upper {
                b.opening(&w, o, upper_reveal, Back::Glass, 0.32, true, true);
                b.sill_streaks(F::Stone, &w, o, o.sill - 0.16, 1.2, 0.0);
            }
            for o in &attic {
                b.opening(&w, o, if b.dt.is_some() { 0.45 } else { 0.3 }, Back::Glass, 0.0, true, true);
                b.surround(&w, o, 0.18, 0.1);
            }
            let mut spans = Vec::new();
            let mut cur = 0.0;
            for o in &ground {
                spans.push([cur, o.l()]);
                cur = o.rt();
            }
            spans.push([cur, w.len]);
            b.plinth(&w, &spans, foot, (inf.plinth_m, 0.14));
            b.rustication(&w, &spans, inf.pavilion_arch_spring_m);
            // string course over the entrances, the entablature, cornice, attic cornice, parapet
            b.wbox(F::Trim, &w, [-0.3, w.len + 0.3], [scy, scy + 0.5], [0.0, 0.3], false, true, 1.0);
            b.wbox(F::Trim, &w, [-0.45, w.len + 0.45], [pc0, pc0 + 0.35], [0.0, 0.45], false, true, 1.0);
            b.wbox(F::Trim, &w, [-1.0, w.len + 1.0], [pc0 + 0.35, pc1], [0.0, 1.0], false, true, 1.0);
            b.modillions(&w, [0.4, w.len - 0.4], pc0 + 0.35, 0.45, 1.0);
            b.crown(&w, [-1.06, w.len + 1.06], pc1, 1.0);
            let heads = upper.iter().map(|o| o.top()).fold(scy + 0.5, f64::max);
            b.under_cornice(&w, [0.0, w.len], pc0, heads + 0.05);
            b.wbox(F::Trim, &w, [-0.5, w.len + 0.5], [ptop - 0.6, ptop - 0.3], [0.0, 0.5], false, true, 1.0);
            b.wbox(F::Stone, &w, [0.0, w.len], [ptop - 0.3, ptop], [-0.5, 0.0], true, false, 1.0);
            // the paired Corinthian columns either side of the main bays, on their pedestals
            let cd = inf.column_diameter_m;
            let col_tone = b.tone(F::Trim);
            let mut posts: Vec<f64> = vec![mid - 1.5 * pp, mid - 0.5 * pp, mid + 0.5 * pp, mid + 1.5 * pp];
            posts.retain(|p| *p > 1.0 && *p < w.len - 1.0);
            let y0 = scy + 0.5;
            for p in posts {
                for off in [-0.62, 0.62] {
                    let cs = p + off;
                    b.wbox(F::Trim, &w, [cs - cd * 0.7, cs + cd * 0.7], [y0, y0 + 0.9], [0.0, cd * 1.05], false, false, 1.0);
                    let c = b.p(&w, cs, 0.0, cd * 0.45);
                    let base = b.f.base;
                    let prof = [[cd * 0.62, y0 + 0.9], [cd * 0.56, y0 + 1.15], [cd * 0.5, y0 + 1.25], [cd * 0.5, pc0 - 1.0], [cd * 0.45, pc0 - 0.9], [cd * 0.6, pc0 - 0.45], [cd * 0.72, pc0 - 0.2], [cd * 0.72, pc0]];
                    let prof: Vec<[f64; 2]> = prof.iter().map(|[rr, y]| [*rr, base + y]).collect();
                    b.mesh(F::Trim).round_lathe(c[0], c[2], &prof, 12, col_tone);
                }
            }
        }
    }
    for w in [pside_n, pside_s] {
        // the projecting part's end of the wall (pside_n runs out to the plaza, pside_s back from it)
        let front_at_end = w.t[1] > 0.0;
        let mid = if front_at_end { w.len - pd / 2.0 } else { pd / 2.0 };
        let ext = |p: f64| if front_at_end { [0.0, w.len + p] } else { [-p, w.len] };
        let ground_op = Op { s: mid, w: inf.arcade_arch_width_m * 0.8, sill: 0.0, spring: if b.arch_v2 { 4.60 } else { inf.pavilion_arch_spring_m }, arch: true };
        // Three side-by-side rectangular multi-pane windows above the pavilion side entrance arch (matching real SF return elevation).
        let (msill, mspring) = if b.arch_v2 { (8.80, 11.40) } else { (10.6, 13.3) };
        let mezz_ops = [-1.52, 0.0, 1.52].map(|off| Op { s: mid + off, w: 1.12, sill: msill, spring: mspring, arch: false });
        let mut ops = vec![ground_op];
        ops.extend(mezz_ops);
        let scy = if b.arch_v2 { 7.60 } else { inf.pavilion_arch_spring_m + inf.pavilion_arch_width_m / 2.0 + 0.25 };
        let side_ptop = ptop;
        if interior_on {
            // (`--ferry-interior`) Keep the projecting exterior pavilion return (`v = 0..pd`) 100% intact
            // full height while clipping the hidden interior tail (`v = pback..0`) strictly above the wing
            // roof (`c1 - 0.1 .. side_ptop - 0.28`) so zero blank stone curtain blocks 2F clerestory arches!
            let (ext_span, int_span) = if front_at_end {
                ([w.len - pd, w.len], [0.0, w.len - pd])
            } else {
                ([0.0, pd], [pd, w.len])
            };
            b.panel_bands(F::Stone, &w, ext_span, [foot, side_ptop - 0.28], &[scy], 0.0, &ops, 1.0);
            b.panel(F::Stone, &w, int_span, [c1 - 0.1, side_ptop - 0.28], 0.0, 1.0, &[], 1.0);
        } else {
            b.panel_bands(F::Stone, &w, [0.0, w.len], [foot, side_ptop - 0.28], &[scy], 0.0, &ops, 1.0);
        }
        b.opening(&w, &ground_op, wall_t + 0.6, Back::Shop, 0.42, false, false);
        if b.arch_v2 {
            b.fanlight_diamond_tracery(&w, &ground_op, -(wall_t + 0.6), 0.10, 0.12, F::Sash);
            b.wbox(F::Trim, &w, [mid - 2.25, mid + 2.25], [msill - 0.24, msill], [0.0, 0.22], false, true, 1.0);
        }
        for o in &mezz_ops {
            if b.arch_v2 {
                let at = b.mark(F::Stone);
                b.reveal(F::Stone, &w, o, 0.0, -upper_reveal, true, 0.78);
                if let Some(deep) = b.rl.as_ref().map(|r| r.reveal_deep_tone) {
                    let rref = b.wref(&w);
                    b.shade_from(F::Stone, at, &move |p| 1.0 - (1.0 - deep) * smooth(-rref.d(p) / upper_reveal));
                }
                b.pane(F::Glass, &w, o, -upper_reveal, 1.0);
                b.triple_window_sash(&w, o, -upper_reveal);
            } else {
                b.opening(&w, o, upper_reveal, Back::Glass, 0.0, true, true);
            }
            b.surround(&w, o, 0.16, 0.09);
            b.sill_streaks(F::Stone, &w, o, o.sill - 0.16, 0.9, 0.0);
        }
        let (pc0, pc1) = if b.arch_v2 { (PAV_V2_CORNICE[0], PAV_V2_CORNICE[1]) } else { (inf.pavilion_cornice[0], inf.pavilion_cornice[1]) };
        if !b.arch_v2 {
            b.wbox(F::Trim, &w, ext(0.32), [scy, scy + 0.50], [0.0, 0.30], false, true, 1.0);
        }
        let corona_y0 = if b.arch_v2 { 15.14 } else { pc0 + 0.35 };
        let bed_proj = if b.arch_v2 { 0.56 } else { 0.45 };
        let cor_proj = if b.arch_v2 { 0.96 } else { 1.0 };
        b.wbox(F::Trim, &w, ext(bed_proj), [pc0, corona_y0], [0.0, bed_proj], false, true, 1.0);
        b.wbox(F::Trim, &w, ext(cor_proj), [corona_y0, pc1], [0.0, cor_proj], false, true, 1.0);
        b.modillions(&w, [0.4, w.len - 0.4], corona_y0, bed_proj, cor_proj);
        b.crown(&w, ext(cor_proj + 0.06), pc1, cor_proj);
        b.under_cornice(&w, [0.0, w.len], pc0, mspring + 0.2);
        if b.arch_v2 {
            b.wbox(F::CorniceCove, &w, ext(1.04), [15.72, 15.88], [0.86, 1.04], true, true, 1.0);
            b.wbox(F::Trim, &w, ext(0.24), [side_ptop - 0.28, side_ptop], [-0.62, 0.24], true, true, 1.0);
        } else {
            b.wbox(F::Trim, &w, ext(0.5), [side_ptop - 0.6, side_ptop - 0.3], [0.0, 0.5], false, true, 1.0);
            b.wbox(F::Stone, &w, [0.0, w.len], [side_ptop - 0.3, side_ptop], [-0.5, 0.0], true, false, 1.0);
        }
        let spans = if interior_on {
            if front_at_end {
                [[w.len - pd, ground_op.l()], [ground_op.rt(), w.len]]
            } else {
                [[0.0, ground_op.l()], [ground_op.rt(), pd]]
            }
        } else {
            [[0.0, ground_op.l()], [ground_op.rt(), w.len]]
        };
        b.plinth(&w, &spans, foot, (inf.plinth_m, 0.14));
        b.rustication(&w, &spans, if b.arch_v2 { 4.90 } else { inf.pavilion_arch_spring_m });
    }
    {
        let w = prear;
        // (`--ferry-interior`) Start `prear` cleanly above wing roof eave (`c1 + 0.1 = 15.7 m`) so
        // the pavilion attic rear wall stays watertight outside while leaving the 2F clerestory light-court open.
        let prear_y0 = if interior_on { c1 + 0.1 } else { c1 - 1.0 };
        b.panel(F::Stone, &w, [0.0, w.len], [prear_y0, ptop - 0.3], 0.0, 1.0, &[], 1.0);
        b.wbox(F::Stone, &w, [0.0, w.len], [ptop - 0.3, ptop], [-0.5, 0.0], true, false, 1.0);
        b.wbox(F::Trim, &w, [-0.5, w.len + 0.5], [ptop - 0.6, ptop - 0.3], [0.0, 0.5], false, true, 1.0);
    }
    // the pavilion's flat roof inside its parapet
    {
        let col = b.tone(F::Roof);
        let y = ptop - 0.5;
        let q = [b.f.at(pu0 + 0.4, pback + 0.4, y), b.f.at(pu1 - 0.4, pback + 0.4, y), b.f.at(pu1 - 0.4, pd - 0.4, y), b.f.at(pu0 + 0.4, pd - 0.4, y)];
        quad(b.mesh(F::Roof), q[0], q[1], q[2], q[3], col, [0.0, 1.0, 0.0]);
    }

    // ---- the roof: hipped from the parapets up to the nave's skylit monitor ----
    {
        let mw = inf.roof_monitor_width_m;
        let inset = (depth - mw) / 2.0;
        let (eave, mfoot, ctop, ridge) = (inf.roof_eave_m, inf.roof_monitor_foot_m, inf.roof_clerestory_top_m, inf.roof_ridge_m);
        let r0 = [[0.5, -0.5], [length - 0.5, -0.5], [length - 0.5, -depth + 0.5], [0.5, -depth + 0.5]];
        let r1 = [[inset, -inset], [length - inset, -inset], [length - inset, -depth + inset], [inset, -depth + inset]];
        let col = b.tone(F::Roof);
        let f = b.f;
        for i in 0..4 {
            let j = (i + 1) % 4;
            let (a, bb, c, d) = (f.at(r0[i][0], r0[i][1], eave), f.at(r0[j][0], r0[j][1], eave), f.at(r1[j][0], r1[j][1], mfoot), f.at(r1[i][0], r1[i][1], mfoot));
            let mid = [(r0[i][0] + r0[j][0]) / 2.0 - length / 2.0, (r0[i][1] + r0[j][1]) / 2.0 + depth / 2.0];
            let want = f.dir(mid[0], mid[1], 30.0);
            quad(b.mesh(F::Roof), a, bb, c, d, col, want);
        }
        // the clerestory: glazing between posts round the monitor
        let mlen = length - 2.0 * inset;
        let walls = [
            Wall::new(r1[0], r1[1], [0.0, 1.0]),
            Wall::new(r1[1], r1[2], [1.0, 0.0]),
            Wall::new(r1[2], r1[3], [0.0, -1.0]),
            Wall::new(r1[3], r1[0], [-1.0, 0.0]),
        ];
        for w in walls {
            let col = b.tone(F::Skylight);
            let q = [b.p(&w, 0.0, mfoot, 0.0), b.p(&w, w.len, mfoot, 0.0), b.p(&w, w.len, ctop, 0.0), b.p(&w, 0.0, ctop, 0.0)];
            let want = b.wn(&w, 1.0);
            quad(b.mesh(F::Skylight), q[0], q[1], q[2], q[3], col, want);
            let posts = (w.len / 3.0).floor().max(1.0) as usize;
            for k in 0..=posts {
                let ps = w.len * k as f64 / posts as f64;
                b.wbox(F::Frame, &w, [ps - 0.09, ps + 0.09], [mfoot, ctop], [0.0, 0.1], false, false, 1.0);
            }
            b.wbox(F::Frame, &w, [-0.3, w.len + 0.3], [mfoot - 0.1, mfoot + 0.35], [0.0, 0.2], false, false, 1.0);
            b.wbox(F::Frame, &w, [-0.3, w.len + 0.3], [ctop - 0.1, ctop + 0.15], [0.0, 0.35], false, true, 1.0);
        }
        // the skylight: a glazed ridge over the monitor, gable ends in the roof's metal, glazing bars
        let vc = -depth / 2.0;
        let (ea, eb) = (-inset, -depth + inset);
        let sky = b.tone(F::Skylight);
        for (v0, sign) in [(ea, 1.0), (eb, -1.0)] {
            let q = [f.at(inset, v0, ctop), f.at(length - inset, v0, ctop), f.at(length - inset, vc, ridge), f.at(inset, vc, ridge)];
            quad(b.mesh(F::Skylight), q[0], q[1], q[2], q[3], sky, f.dir(0.0, sign, 1.0));
        }
        for (u0, sign) in [(inset, -1.0), (length - inset, 1.0)] {
            let t = [f.at(u0, ea, ctop), f.at(u0, eb, ctop), f.at(u0, vc, ridge)];
            tri(b.mesh(F::Frame), t[0], t[1], t[2], col, f.dir(sign, 0.0, 0.0));
        }
        let bars = (mlen / 2.4).floor().max(1.0) as usize;
        let frame = b.tone(F::Frame);
        for k in 0..=bars {
            let uu = inset + mlen * k as f64 / bars as f64;
            for v0 in [ea, eb] {
                let (p0, p1) = (f.at(uu, v0, ctop + 0.05), f.at(uu, vc, ridge + 0.05));
                b.mesh(F::Frame).beam_up(p0, p1, 0.1, 0.12, frame, None);
            }
        }
        let (p0, p1) = (f.at(inset, vc, ridge + 0.08), f.at(length - inset, vc, ridge + 0.08));
        b.mesh(F::Frame).beam_up(p0, p1, 0.5, 0.25, col, None);
    }

    // ---- (`--ferry-architecture`) bayward cantilevered steel-and-glass mezzanine & rooftop PORT OF SAN FRANCISCO sign ----
    if b.arch_v2 {
        // 1. Bayward cantilevered brushed-pewter steel-and-glass mezzanine overhang (`12_day_bay_mezzanine_cafes.jpg`
        //    & `10_Ferry_Building_clock_tower...jpg`): weathered slate-pewter fascia (`F::BayMetal`), diagonal
        //    pier brackets, and clear ribbon glazing topping out at `y = 8.45 m` cleanly below lunette sills (`9.20 m`),
        //    with flush roof cap `d = -0.15..proj + 0.14` so ZERO arch rims ever clip through the canopy (`hero6`).
        let proj = 2.25;
        let (y_bot, y_sill, y_head, y_top) = (5.05, 5.45, 8.05, 8.45);
        let (s0, s1) = (2.0, bay.len - 2.0);
        b.wbox(F::BayMetal, &bay, [s0, s1], [y_bot, y_sill], [0.0, proj], false, true, 0.90);
        b.wbox(F::BayMetal, &bay, [s0, s1], [y_head, y_top], [-0.15, proj + 0.14], false, true, 0.96);
        b.wbox(F::BayMetal, &bay, [s0, s0 + 0.35], [y_sill, y_head], [0.0, proj], false, false, 0.94);
        b.wbox(F::BayMetal, &bay, [s1 - 0.35, s1], [y_sill, y_head], [0.0, proj], false, false, 0.94);
        // Continuous ribbon glazing set back 0.14 m inside the pewter fascia.
        let m_gl = Op { s: (s0 + s1) * 0.5, w: s1 - s0 - 0.70, sill: y_sill, spring: y_head, arch: false };
        let glass_d = proj - 0.14;
        let bays_m = ((m_gl.w / 2.25).round().max(12.0)) as usize;
        let bw_m = m_gl.w / bays_m as f64;
        let want_bay = b.wn(&bay, 1.0);
        // Bright coastal sky-reflective slate-blue glazing so 2F bayfront ribbon windows reflect SF sky
        // (with subtle warm lower interior office band) instead of reading dead black in `hero6`.
        let base_g_sky: Rgb = [0.24, 0.34, 0.42];
        let base_g_low: Rgb = [0.20, 0.25, 0.28];
        let y_gl_split = y_sill + (y_head - y_sill) * 0.34;
        for k in 0..bays_m {
            let x0 = m_gl.l() + bw_m * k as f64;
            let x1 = x0 + bw_m;
            let t = 0.88 + 0.26 * h01(x0, 91.0, 51 + k as i64);
            let q_lo = [
                b.p(&bay, x0, y_sill, glass_d),
                b.p(&bay, x1, y_sill, glass_d),
                b.p(&bay, x1, y_gl_split, glass_d),
                b.p(&bay, x0, y_gl_split, glass_d),
            ];
            let q_hi = [
                b.p(&bay, x0, y_gl_split, glass_d),
                b.p(&bay, x1, y_gl_split, glass_d),
                b.p(&bay, x1, y_head, glass_d),
                b.p(&bay, x0, y_head, glass_d),
            ];
            quad(b.mesh(F::Glass), q_lo[0], q_lo[1], q_lo[2], q_lo[3], mul(base_g_low, t), want_bay);
            quad(b.mesh(F::Glass), q_hi[0], q_hi[1], q_hi[2], q_hi[3], mul(base_g_sky, t), want_bay);
            if k > 0 {
                b.wbox(F::BayMetal, &bay, [x0 - 0.045, x0 + 0.045], [y_sill, y_head], [glass_d, proj], false, false, 0.88);
            }
        }
        let mid_my = y_sill + (y_head - y_sill) * 0.65;
        b.wbox(F::BayMetal, &bay, [m_gl.l(), m_gl.rt()], [mid_my - 0.04, mid_my + 0.04], [glass_d, proj], false, true, 0.88);
        // Cantilevered diagonal steel brackets beneath the mezzanine at every nave pier, anchored solidly
        // into bolted pewter steel wall corbel plates (`d = -0.05..0.14`) and upper soffit gussets (ZERO gap!).
        let frame_c = b.tone(F::BayMetal);
        let bay_centres = bays(0.0, bay.len, pitch, corner_pier);
        for w_pair in bay_centres.windows(2) {
            let pier_s = (w_pair[0] + w_pair[1]) * 0.5;
            if pier_s > s0 + 1.0 && pier_s < s1 - 1.0 {
                b.wbox(F::BayMetal, &bay, [pier_s - 0.18, pier_s + 0.18], [y_bot - 1.24, y_bot - 0.82], [-0.05, 0.14], true, true, 0.86);
                b.wbox(F::BayMetal, &bay, [pier_s - 0.14, pier_s + 0.14], [y_bot - 0.12, y_bot + 0.02], [proj - 0.42, proj - 0.14], true, true, 0.86);
                let p0 = b.p(&bay, pier_s, y_bot - 1.04, -0.04);
                let p1 = b.p(&bay, pier_s, y_bot + 0.02, proj - 0.25);
                b.mesh(F::BayMetal).beam_up(p0, p1, 0.16, 0.18, mul(frame_c, 0.82), None);
            }
        }

        // 2. Iconic two-sided open-backed rooftop `PORT OF SAN FRANCISCO` crimson neon sign
        //    (Sheet A-02 sightline calibration): positioned near the East bayfront roof slope at
        //    `v = -0.84 * depth`, `y = 21.40..23.85 m` (mid `22.625 m`, matched 1:1 with `eo-render`
        //    `FERRY_NEON_DEPTH_FRAC = -0.84`, `FERRY_NEON_Y_MID_M = 22.625`) with solid `F::Frame`
        //    vertical stanchions & angled stay braces down to `roof_eave_m` (NEVER floating!).
        //    100% of `PORT OF SAN FRANCISCO` clears both the East bay parapet AND Pier 1 roof in `hero1`
        //    while staying cleanly tucked behind the West wing parapet from Harry Bridges Plaza (`corridor7`).
        let sign_v = -0.84 * depth;
        let sign_w = Wall::new([length, sign_v], [0.0, sign_v], [0.0, -1.0]);
        let sign_y0 = 21.40;
        let sign_h = 2.45;
        let sign_y1 = sign_y0 + sign_h;
        let port_s0 = (length - pu1 - 35.0).max(6.0);
        let port_s1 = (length - pu1 - 13.5).max(port_s0 + 18.0);
        let sf_s0 = (length - pu0 + 4.5).min(length - 36.0);
        let sf_s1 = (length - pu0 + 32.5).min(length - 6.0);
        let emit_sign_run = |b: &mut B, text: &str, rs0: f64, rs1: f64| {
            let truss_d = 0.0;
            // Structural open dark-steel backing rails, stanchions & roof stay braces strictly in
            // `F::Frame` (NO bottom bar under `sign_y0`, NO top cap above `sign_y1`).
            b.wbox(F::Frame, &sign_w, [rs0 - 0.35, rs1 + 0.35], [sign_y0 + 0.32, sign_y0 + 0.42], [truss_d - 0.04, truss_d + 0.04], true, true, 0.90);
            b.wbox(F::Frame, &sign_w, [rs0 - 0.35, rs1 + 0.35], [sign_y0 + 1.66, sign_y0 + 1.76], [truss_d - 0.04, truss_d + 0.04], true, true, 0.90);
            let posts = ((rs1 - rs0) / 4.2).round().max(3.0) as usize;
            let fc = b.tone(F::Frame);
            for i in 0..=posts {
                let ps = (rs0 - 0.25) + ((rs1 - rs0) + 0.5) * (i as f64 / posts as f64);
                // Vertical steel stanchion anchored solidly down to the nave roof deck (`roof_eave_m`).
                b.wbox(F::Frame, &sign_w, [ps - 0.055, ps + 0.055], [inf.roof_eave_m, sign_y1 - 0.18], [truss_d - 0.045, truss_d + 0.045], true, false, 0.90);
                // Asymmetric East (lower hipped roof slope) & West (upper roof slope) angled stay braces.
                let brace_top = b.p(&sign_w, ps, sign_y0 + 0.36, truss_d);
                let brace_e = b.p(&sign_w, ps, inf.roof_eave_m + 0.55, truss_d + 2.8);
                let brace_w = b.p(&sign_w, ps, inf.roof_eave_m + 1.90, truss_d - 2.8);
                b.mesh(F::Frame).beam_up(brace_top, brace_e, 0.085, 0.085, fc, None);
                b.mesh(F::Frame).beam_up(brace_top, brace_w, 0.085, 0.085, fc, None);
                if i < posts {
                    let ps_n = (rs0 - 0.25) + ((rs1 - rs0) + 0.5) * ((i + 1) as f64 / posts as f64);
                    let d0 = b.p(&sign_w, ps, sign_y0 + 0.36, truss_d);
                    let d1 = b.p(&sign_w, ps_n, sign_y0 + 1.70, truss_d);
                    b.mesh(F::Frame).beam_up(d0, d1, 0.05, 0.05, fc, None);
                }
            }
            // Bold 3D block sans-serif channel letters: slim dark steel channel body (`d = 0.0`)
            // flanked by two-sided open-backed crimson neon tubes (`F::Neon`) proud on BOTH East (`d = +0.18`)
            // and West (`d = -0.22`) faces so vivid ruby-crimson glows from SF Bay AND Harry Bridges Plaza.
            let chars: Vec<char> = text.chars().collect();
            let step = (rs1 - rs0) / chars.len() as f64;
            let lw = (step * 0.72).min(1.65);
            let lh = sign_h;
            let st = (lw * 0.22).clamp(0.18, 0.28);
            for (idx, ch) in chars.into_iter().enumerate() {
                if ch == ' ' {
                    continue;
                }
                let x0 = rs0 + step * (idx as f64 + 0.5) - lw * 0.5;
                let strokes: &[[f64; 4]] = match ch {
                    'P' => &[[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.85, 1.0], [0.85, 1.0, 0.85, 0.52], [0.0, 0.52, 0.85, 0.52]],
                    'O' => &[[0.05, 0.0, 0.05, 1.0], [0.95, 0.0, 0.95, 1.0], [0.05, 1.0, 0.95, 1.0], [0.05, 0.0, 0.95, 0.0]],
                    'R' => &[[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.85, 1.0], [0.85, 1.0, 0.85, 0.54], [0.0, 0.54, 0.85, 0.54], [0.48, 0.54, 0.95, 0.0]],
                    'T' => &[[0.0, 1.0, 1.0, 1.0], [0.5, 0.0, 0.5, 1.0]],
                    'F' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.95, 1.0], [0.05, 0.52, 0.78, 0.52]],
                    'S' => &[[0.92, 1.0, 0.08, 1.0], [0.08, 1.0, 0.08, 0.52], [0.08, 0.52, 0.92, 0.52], [0.92, 0.52, 0.92, 0.0], [0.92, 0.0, 0.08, 0.0]],
                    'A' => &[[0.0, 0.0, 0.5, 1.0], [1.0, 0.0, 0.5, 1.0], [0.22, 0.36, 0.78, 0.36]],
                    'N' => &[[0.05, 0.0, 0.05, 1.0], [0.95, 0.0, 0.95, 1.0], [0.05, 1.0, 0.95, 0.0]],
                    'C' => &[[0.95, 1.0, 0.08, 1.0], [0.08, 1.0, 0.08, 0.0], [0.08, 0.0, 0.95, 0.0]],
                    'I' => &[[0.5, 0.0, 0.5, 1.0], [0.22, 1.0, 0.78, 1.0], [0.22, 0.0, 0.78, 0.0]],
                    _ => &[],
                };
                let up_east = b.wn(&sign_w, 1.0);
                let up_west = b.wn(&sign_w, -1.0);
                let fc = b.tone(F::Frame);
                let nc = b.tone(F::Neon);
                for &[ax, ay, bx, by] in strokes {
                    // Slim dark steel structural channel return body (`d = 0.0`).
                    let pa = b.p(&sign_w, x0 + ax * lw, sign_y0 + ay * lh, 0.0);
                    let pb = b.p(&sign_w, x0 + bx * lw, sign_y0 + by * lh, 0.0);
                    b.mesh(F::Frame).beam_up(pa, pb, st, 0.14, fc, Some(up_east));
                    // East (Bay-facing) crimson neon tube (`d = +0.18`, proud of dark steel channel).
                    let ea = b.p(&sign_w, x0 + ax * lw, sign_y0 + ay * lh, 0.18);
                    let eb = b.p(&sign_w, x0 + bx * lw, sign_y0 + by * lh, 0.18);
                    b.mesh(F::Neon).beam_up(ea, eb, st * 0.72, 0.095, nc, Some(up_east));
                    // West (reverse-glowing Harry Bridges Plaza silhouette) crimson neon tube (`d = -0.22`).
                    let wa = b.p(&sign_w, x0 + ax * lw, sign_y0 + ay * lh, -0.22);
                    let wb = b.p(&sign_w, x0 + bx * lw, sign_y0 + by * lh, -0.22);
                    b.mesh(F::Neon).beam_up(wa, wb, st * 0.72, 0.095, nc, Some(up_west));
                }
            }
        };
        emit_sign_run(&mut b, "PORT OF", port_s0, port_s1);
        emit_sign_run(&mut b, "SAN FRANCISCO", sf_s0, sf_s1);
    }

    // ---- the clock tower (smooth painted off-white/pale-grey above the slate-blue pavilion) ----
    {
        let t = &sp.tower;
        let tc = b.f.local(sc(t.centre_surveyed));
        let st = &t.stages;
        // A square stage's four faces as walls of the frame, `h` the half side.
        let faces = |h: f64| -> [Wall; 4] {
            [
                Wall::new([tc[0] - h, tc[1] + h], [tc[0] + h, tc[1] + h], [0.0, 1.0]),
                Wall::new([tc[0] + h, tc[1] + h], [tc[0] + h, tc[1] - h], [1.0, 0.0]),
                Wall::new([tc[0] + h, tc[1] - h], [tc[0] - h, tc[1] - h], [0.0, -1.0]),
                Wall::new([tc[0] - h, tc[1] - h], [tc[0] - h, tc[1] + h], [-1.0, 0.0]),
            ]
        };
        let frame_w = Wall { a: [0.0, 0.0], t: [1.0, 0.0], n: [0.0, 1.0], len: 1.0 };
        // a frame-aligned box about the tower's centre
        let cbox = |b: &mut B, k: F, h: f64, y0: f64, y1: f64| {
            b.wbox(k, &frame_w, [tc[0] - h, tc[0] + h], [y0, y1], [tc[1] - h, tc[1] + h], true, true, 1.0);
        };
        // the shaft, from inside the pavilion roof to its bracketed cornice
        let h0 = st[0].side_m / 2.0;
        let shaft_y0 = c1 - 1.0;
        let shaft_top = st[0].top_m;
        let dial_y = if b.arch_v2 { PAV_V2_DIAL_Y_M } else { shaft_top - inf.dial_centre_below_shaft_top_m };
        let dial_r = t.clock.dial_diameter_m / 2.0;
        let cp = 1.25; // INFERRED: crisp classical corner pilasters on the smooth painted shaft
        for w in faces(h0) {
            // Shaft recessed slit windows below the clock + 5 crisp recessed dark square clerestory
            // vents directly under the shaft cornice modillions (`--ferry-architecture`, Sheet A-01).
            let mut ops = Vec::new();
            if b.arch_v2 {
                // Real 3-slit triangle pattern (`2` lower at ±2.6 m, y=23.0..25.5; `1` upper at 0.0 m, y=27.6..30.2).
                for off in [-2.6, 2.6] {
                    ops.push(Op { s: w.len / 2.0 + off, w: 0.78, sill: 23.0, spring: 25.5, arch: false });
                }
                ops.push(Op { s: w.len / 2.0, w: 0.78, sill: 27.6, spring: 30.2, arch: false });
                // 5 crisp recessed dark square clerestory vents (`y = 41.2..42.2 m`, `0.95 x 0.95 m`) directly below modillions.
                let vent_span = w.len - 2.9;
                let vent_pitch = vent_span / 5.0;
                for k in 0..5 {
                    let s_vent = 1.45 + vent_pitch * (k as f64 + 0.5);
                    ops.push(Op { s: s_vent, w: 0.95, sill: 41.20, spring: 42.15, arch: false });
                }
            } else {
                for (sill, spring) in [(ptop + 3.2, ptop + 6.1), (ptop + 8.3, ptop + 10.6)] {
                    for off in [-1.45, 1.45] {
                        ops.push(Op { s: w.len / 2.0 + off, w: 0.92, sill, spring, arch: true });
                    }
                }
            }
            let shaft_splits: &[f64] = if b.arch_v2 { &[26.5, 39.5] } else { &[ptop + 7.4] };
            b.panel_bands(F::Tower, &w, [0.0, w.len], [shaft_y0, shaft_top - 0.6], shaft_splits, 0.0, &ops, 1.0);
            for o in &ops {
                if b.arch_v2 && o.sill > dial_y {
                    // Dark recessed square clerestory vent (stays matte shadow day & night, NOT belfry-floodlit).
                    let at_v = b.mark(F::Tower);
                    b.reveal(F::Tower, &w, o, 0.0, -0.42, true, 0.72);
                    if let Some(deep) = b.rl.as_ref().map(|r| r.reveal_deep_tone) {
                        let rref = b.wref(&w);
                        b.shade_from(F::Tower, at_v, &move |p| 1.0 - (1.0 - deep) * smooth(-rref.d(p) / 0.42));
                    }
                    b.wbox_rgb(F::Frame, &w, [o.l(), o.rt()], [o.sill, o.spring], [-0.46, -0.40], false, false, [0.018, 0.020, 0.024]);
                    b.surround_in(F::TowerTrim, &w, o, 0.12, 0.10);
                    b.wbox(F::TowerTrim, &w, [o.l() - 0.12, o.rt() + 0.12], [o.sill - 0.10, o.sill], [0.0, 0.12], false, true, 1.0);
                } else {
                    b.opening_in(F::Tower, F::TowerTrim, &w, o, 0.38, Back::Glass, 0.12, true, true);
                    if b.arch_v2 && o.sill < dial_y {
                        b.sill_streaks(F::Tower, &w, o, o.sill - 0.14, 1.1, 0.0);
                    }
                }
            }
            // refined smooth corner pilasters, subtly proud of the painted shaft
            for s0 in [-0.15, w.len - cp + 0.15] {
                b.wbox(F::Tower, &w, [s0, s0 + cp], [shaft_y0, shaft_top - 0.6], [0.0, 0.15], false, false, 1.0);
            }
            // crisp classical string courses and bracketed dentils under the shaft cornice
            b.wbox(F::TowerTrim, &w, [-0.22, w.len + 0.22], [ptop + 1.4, ptop + 1.75], [0.0, 0.22], false, true, 1.0);
            b.wbox(F::TowerTrim, &w, [-0.22, w.len + 0.22], [dial_y - dial_r - 1.35, dial_y - dial_r - 1.05], [0.0, 0.22], false, true, 1.0);
            if b.arch_v2 {
                // Subtle rainwater weathering beneath shaft cornice, string course & clock bezel.
                b.stain(F::Tower, &w, [cp - 0.15, w.len - cp + 0.15], shaft_top - 0.6, shaft_top - 1.25, 0.0, 0.72);
                b.stain(F::Tower, &w, [cp - 0.15, w.len - cp + 0.15], dial_y - dial_r - 1.35, dial_y - dial_r - 2.35, 0.0, 0.55);
                b.stain(F::Tower, &w, [w.len * 0.5 - dial_r * 0.75, w.len * 0.5 + dial_r * 0.75], dial_y - dial_r - 0.45, dial_y - dial_r - 1.05, 0.0, 0.65);
            }
            b.modillions_in(F::TowerTrim, &w, [0.4, w.len - 0.4], shaft_top - 0.6, 0.12, 0.55);
            // the 22-foot clock: sculpted pale-grey outer bezel, 24-scroll garland wreath, dark perimeter rim,
            // two-zone dial, pure-black Roman numerals (arch_v2) or 12 hour markers, hands and hub boss.
            let cs = w.len / 2.0;
            let ring_tinted = |b: &mut B, r0: f64, r1: f64, d0: f64, d1: f64, k: F, col: Rgb| {
                let want = b.wn(&w, 1.0);
                let segs = if b.arch_v2 { 24 } else { 32 };
                for i in 0..segs {
                    let (a0, a1) = (2.0 * PI * i as f64 / segs as f64, 2.0 * PI * (i + 1) as f64 / segs as f64);
                    let at = |b: &B, a: f64, r: f64, d: f64| b.p(&w, cs + r * a.cos(), dial_y + r * a.sin(), d);
                    let q = [at(&*b, a0, r0, d1), at(&*b, a1, r0, d1), at(&*b, a1, r1, d1), at(&*b, a0, r1, d1)];
                    let out = {
                        let tt = b.wt(&w, ((a0 + a1) / 2.0).cos());
                        [tt[0], ((a0 + a1) / 2.0).sin(), tt[2]]
                    };
                    let e = [at(&*b, a0, r1, d0), at(&*b, a1, r1, d0), at(&*b, a1, r1, d1), at(&*b, a0, r1, d1)];
                    let m = b.mesh(k);
                    if r0 > 0.0 {
                        quad(m, q[0], q[1], q[2], q[3], col, want);
                    } else {
                        tri(m, q[0], q[2], q[3], col, want);
                    }
                    quad(m, e[0], e[1], e[2], e[3], col, out);
                }
            };
            let ring = |b: &mut B, r0: f64, r1: f64, d0: f64, d1: f64, k: F| {
                let col = b.tone(k);
                ring_tinted(b, r0, r1, d0, d1, k, col);
            };
            ring(&mut b, dial_r + 0.08, dial_r + 0.44, 0.0, 0.28, F::TowerTrim);
            if b.arch_v2 {
                // Sharpened 24 scalloped outer stone garland/scroll teeth (`r = dial_r + 0.34 .. dial_r + 0.58 m`, deeper relief `d = 0.24 m`).
                let tooth_c = b.tone(F::TowerTrim);
                let up = b.wn(&w, 1.0);
                for k in 0..24 {
                    let a = 2.0 * PI * k as f64 / 24.0;
                    let p0 = b.p(&w, cs + (dial_r + 0.34) * a.cos(), dial_y + (dial_r + 0.34) * a.sin(), 0.24);
                    let p1 = b.p(&w, cs + (dial_r + 0.58) * a.cos(), dial_y + (dial_r + 0.58) * a.sin(), 0.24);
                    b.mesh(F::TowerTrim).beam_up(p0, p1, 0.28, 0.22, tooth_c, Some(up));
                }
            }
            ring(&mut b, dial_r - 0.02, dial_r + 0.09, 0.14, 0.25, F::Frame);
            if b.arch_v2 {
                // Sheet A-01 two-zone backlit clock dial:
                // Inner sunburst circle (`0 .. 0.58 * dial_r`): pale warm ivory `[0.86, 0.85, 0.78]`;
                // Outer Roman chapter ring (`0.58 * dial_r .. dial_r`): crisp off-white `[0.78, 0.78, 0.76]`.
                let r_split = 0.58 * dial_r;
                ring_tinted(&mut b, r_split, dial_r, 0.0, 0.12, F::Dial, [0.78, 0.78, 0.76]);
                ring_tinted(&mut b, 0.0, r_split, 0.0, 0.12, F::Dial, [0.86, 0.85, 0.78]);
                ring(&mut b, r_split - 0.04, r_split + 0.04, 0.18, 0.24, F::Frame);
                ring(&mut b, 0.84, 0.91, 0.18, 0.23, F::Frame);
            } else {
                ring(&mut b, 0.0, dial_r, 0.0, 0.12, F::Dial);
                ring(&mut b, dial_r - 0.86, dial_r - 0.77, 0.15, 0.195, F::Frame);
            }
            // seen from outside a face, `t` runs to the viewer's right (the frame keeps n = t turned a
            // quarter turn the same way on every wall), so clockwise from 12 is +t.
            if b.arch_v2 {
                // Authentic 1898 watchmaker's Roman numerals (`XII..XI` with historic `IIII`) centered inside chapter ring.
                let numerals: [&str; 12] = ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"];
                let num_col: Rgb = [0.020, 0.022, 0.024];
                let up = b.wn(&w, 1.0);
                let r_mid = 0.79 * dial_r;
                let char_h = 0.56;
                let char_w = 0.22;
                let stroke_w = 0.080;
                for (k, label) in numerals.iter().enumerate() {
                    let a = 2.0 * PI * k as f64 / 12.0;
                    let (rx, ry) = (a.sin(), a.cos());
                    let (tx, ty) = (a.cos(), -a.sin());
                    let n_ch = label.len() as f64;
                    let total_w = n_ch * char_w + (n_ch - 1.0).max(0.0) * 0.048;
                    for (ci, ch) in label.chars().enumerate() {
                        let cx_off = -total_w * 0.5 + (ci as f64 + 0.5) * char_w + ci as f64 * 0.048;
                        let segs: &[[f64; 4]] = match ch {
                            'I' => &[[0.0, -0.5, 0.0, 0.5]],
                            'V' => &[[-0.45, 0.5, 0.0, -0.5], [0.45, 0.5, 0.0, -0.5]],
                            'X' => &[[-0.45, -0.5, 0.45, 0.5], [0.45, -0.5, -0.45, 0.5]],
                            _ => &[],
                        };
                        for &[ax, ay, bx, by] in segs {
                            let s0 = cs + rx * (r_mid + ay * char_h) + tx * (cx_off + ax * char_w);
                            let y0 = dial_y + ry * (r_mid + ay * char_h) + ty * (cx_off + ax * char_w);
                            let s1 = cs + rx * (r_mid + by * char_h) + tx * (cx_off + bx * char_w);
                            let y1 = dial_y + ry * (r_mid + by * char_h) + ty * (cx_off + bx * char_w);
                            let p0 = b.p(&w, s0, y0, 0.265);
                            let p1 = b.p(&w, s1, y1, 0.265);
                            b.mesh(F::Frame).beam_up(p0, p1, stroke_w, 0.055, num_col, Some(up));
                        }
                    }
                }
            } else {
                for k in 0..12 {
                    let a = 2.0 * PI * k as f64 / 12.0;
                    let (sx, sy) = (a.sin(), a.cos());
                    let (r0, r1) = (dial_r - 0.73, dial_r - 0.14);
                    let (p0, p1) = (b.p(&w, cs + sx * r0, dial_y + sy * r0, 0.175), b.p(&w, cs + sx * r1, dial_y + sy * r1, 0.175));
                    let up = b.wn(&w, 1.0);
                    let col = b.tone(F::Frame);
                    b.mesh(F::Frame).beam_up(p0, p1, if k % 3 == 0 { 0.30 } else { 0.17 }, 0.05, col, Some(up));
                }
            }
            if b.arch_v2 {
                // (`--ferry-architecture`, Sheet A-02) Live-animatable sculpted 3D dark-bronze clock hands
                // emitted into `F::ClockHands` at exact `12:00` (`ang = 0.0`) in strict deterministic order
                // `[face0_hour, face0_minute, ..., face3_hour, face3_minute]`, with EXACTLY 24 vertices
                // (6 outward quads = 12 triangles) per hand (192 vertices total across all 8 hands).
                let hand_col: Rgb = [0.020, 0.022, 0.024];
                let emit_tapered_hand = |b: &mut B, tail_m: f64, len_m: f64, tail_w: f64, tip_w: f64, d_mid: f64, thick: f64| {
                    let (ht0, ht1, hd) = (tail_w * 0.5, tip_w * 0.5, thick * 0.5);
                    let (y0, y1) = (dial_y - tail_m, dial_y + len_m);
                    let (d0, d1) = (d_mid - hd, d_mid + hd);
                    // 8 corners of tapered 3D clock hand pointing straight UP (`12:00`):
                    // bottom ring at `y0` (tail), top ring at `y1` (tip)
                    let b_lf = b.p(&w, cs - ht0, y0, d1);
                    let b_rf = b.p(&w, cs + ht0, y0, d1);
                    let b_rb = b.p(&w, cs + ht0, y0, d0);
                    let b_lb = b.p(&w, cs - ht0, y0, d0);
                    let t_lf = b.p(&w, cs - ht1, y1, d1);
                    let t_rf = b.p(&w, cs + ht1, y1, d1);
                    let t_rb = b.p(&w, cs + ht1, y1, d0);
                    let t_lb = b.p(&w, cs - ht1, y1, d0);
                    let n_out = b.wn(&w, 1.0);
                    let n_in = b.wn(&w, -1.0);
                    let n_rt = b.wt(&w, 1.0);
                    let n_lt = b.wt(&w, -1.0);
                    let m = b.mesh(F::ClockHands);
                    quad(m, b_lf, b_rf, t_rf, t_lf, hand_col, n_out); // front face (+normal)
                    quad(m, b_rb, b_lb, t_lb, t_rb, hand_col, n_in);  // back face (-normal)
                    quad(m, b_rf, b_rb, t_rb, t_rf, hand_col, n_rt);  // right flank (+right)
                    quad(m, b_lb, b_lf, t_lf, t_lb, hand_col, n_lt);  // left flank (-right)
                    quad(m, b_lb, b_rb, b_rf, b_lf, hand_col, [0.0, -1.0, 0.0]); // tail cap
                    quad(m, t_lf, t_rf, t_rb, t_lb, hand_col, [0.0, 1.0, 0.0]);  // tip cap
                };
                emit_tapered_hand(&mut b, 0.45, t.clock.hour_hand_m, 0.36, 0.12, 0.320, 0.036);
                emit_tapered_hand(&mut b, 0.50, t.clock.minute_hand_m.min(dial_r - 0.15), 0.25, 0.08, 0.366, 0.032);
            } else {
                let hour = inf.clock_hour.rem_euclid(12.0);
                let hand_d = 0.225;
                let hand_col = b.tone(F::Frame);
                for (len_m, wdt, ang) in [(t.clock.hour_hand_m, 0.30, hour / 12.0 * 2.0 * PI), (t.clock.minute_hand_m.min(dial_r - 0.15), 0.20, (inf.clock_hour.fract()) * 2.0 * PI)] {
                    let (sx, sy) = (ang.sin(), ang.cos());
                    let (p0, p1) = (b.p(&w, cs - sx * 0.40, dial_y - sy * 0.40, hand_d), b.p(&w, cs + sx * len_m, dial_y + sy * len_m, hand_d));
                    let up = b.wn(&w, 1.0);
                    b.mesh(F::Frame).beam_up(p0, p1, wdt, 0.065, hand_col, Some(up));
                }
            }
            let (hub_r, hub_d1) = if arch_v2 { (0.30, 0.41) } else { (0.24, 0.26) };
            ring(&mut b, 0.0, hub_r, 0.18, hub_d1, F::Frame);
        }
        // the shaft's cornice, and the balustrade round the belfry's foot on it
        cbox(&mut b, F::TowerTrim, h0 + 0.35, shaft_top - 0.6, shaft_top - 0.25);
        cbox(&mut b, F::TowerTrim, h0 + 0.7, shaft_top - 0.25, shaft_top);
        b.balustrade_in(F::TowerTrim, tc, h0 + 0.42, shaft_top, true);
        // the upper stages: 5-opening colonnaded belfry + hanging bell + 3-opening square lantern (`arch_v2`)
        let mut y = shaft_top;
        for (i, stg) in st.iter().enumerate().skip(1) {
            let h = stg.side_m / 2.0;
            let tall = stg.top_m - y;
            for w in faces(h) {
                if i == 1 {
                    // Belfry stage (43.5..50.5 m): 5 tall flat-lintel colonnaded openings + 4 round columns
                    // + dark cast-iron hanging bell & yoke silhouette in center opening `k == 2` (`arch_v2`, Sheet A-01).
                    let pier = if b.arch_v2 { 1.28 } else { (stg.side_m * 0.14).max(1.2) };
                    let run = w.len - 2.0 * pier;
                    let count = if b.arch_v2 { 5usize } else { 4usize };
                    let pitch = run / count as f64;
                    let ow = if b.arch_v2 { (pitch * 0.72).min(1.22) } else { (pitch * 0.72).min(1.45) };
                    let sill = y + tall * if b.arch_v2 { 0.16 } else { 0.20 };
                    let spring = if b.arch_v2 { stg.top_m - 1.15 } else { stg.top_m - 1.25 };
                    let belfry_depth = if b.arch_v2 { 0.48 } else { 0.65 };
                    let ops: Vec<Op> = (0..count).map(|k| Op { s: pier + pitch * (k as f64 + 0.5), w: ow, sill, spring, arch: false }).collect();
                    b.panel(F::Tower, &w, [0.0, w.len], [y, stg.top_m - 0.4], 0.0, 1.0, &ops, 1.0);
                    for (k, o) in ops.iter().enumerate() {
                        b.opening_in(F::Tower, F::TowerTrim, &w, o, belfry_depth, Back::Void, 0.0, true, true);
                        if b.arch_v2 {
                            // Classical stone balustrade railing across each belfry colonnade bay sill.
                            b.wbox(F::TowerTrim, &w, [o.l(), o.rt()], [sill + 0.68, sill + 0.80], [-0.12, 0.12], true, true, 1.0);
                            for bk in 0..2 {
                                let bs = o.l() + o.w * (bk as f64 + 0.5) / 2.0;
                                b.wbox(F::TowerTrim, &w, [bs - 0.055, bs + 0.055], [sill, sill + 0.68], [-0.06, 0.06], true, false, 0.96);
                            }
                            // Authentic dark cast-iron hanging bell & yoke silhouette in center opening (`k == 2`).
                            if k == 2 {
                                let bell_col: Rgb = [0.024, 0.026, 0.030];
                                let base = b.f.base;
                                // Overhead cast-iron headstock yoke & twin hanger straps down from the lintel.
                                b.wbox_rgb(F::Frame, &w, [o.s - 0.42, o.s + 0.42], [46.72, 46.92], [-0.26, -0.10], true, true, bell_col);
                                for hs in [-0.30_f64, 0.30] {
                                    b.wbox_rgb(F::Frame, &w, [o.s + hs - 0.04, o.s + hs + 0.04], [46.92, spring], [-0.22, -0.14], true, false, bell_col);
                                }
                                // Flared cast-iron bell body & clapper centered at `d = -0.18` in front of backlit `-0.48` void.
                                let bc = b.p(&w, o.s, 0.0, -0.18);
                                let bell_prof = [
                                    [0.02, base + 45.18],
                                    [0.08, base + 45.28],
                                    [0.04, base + 45.36],
                                    [0.42, base + 45.38],
                                    [0.35, base + 45.52],
                                    [0.24, base + 45.88],
                                    [0.20, base + 46.34],
                                    [0.15, base + 46.62],
                                    [0.06, base + 46.74],
                                ];
                                b.mesh(F::Frame).round_lathe(bc[0], bc[2], &bell_prof, 10, bell_col);
                            }
                        }
                    }
                    // Slim classical round columns between belfry bays + corner pilasters + belfry cornice brackets.
                    let col_tone = b.tone(F::TowerTrim);
                    let base = b.f.base;
                    for k in 1..count {
                        let cs = pier + pitch * k as f64;
                        let c = b.p(&w, cs, 0.0, 0.06);
                        let (r_b, r_m, r_c) = if b.arch_v2 { (0.20, 0.15, 0.21) } else { (0.24, 0.16, 0.25) };
                        let prof = [
                            [r_b, sill],
                            [r_b * 0.92, sill + 0.20],
                            [r_m * 1.10, sill + 0.30],
                            [r_m, spring - 0.35],
                            [r_c * 0.90, spring - 0.15],
                            [r_c, spring],
                        ];
                        let prof: Vec<[f64; 2]> = prof.iter().map(|[r, yy]| [*r, base + yy]).collect();
                        b.mesh(F::TowerTrim).round_lathe(c[0], c[2], &prof, 10, col_tone);
                    }
                    for s0 in [-0.14, w.len - pier + 0.14] {
                        b.wbox(F::Tower, &w, [s0, s0 + pier], [y, stg.top_m - 0.4], [0.0, 0.14], false, false, 1.0);
                    }
                    b.modillions_in(F::TowerTrim, &w, [0.35, w.len - 0.35], stg.top_m - 0.4, 0.10, 0.45);
                } else if b.arch_v2 && i == 3 {
                    // Stage 3 Square Lantern (`54.2..60.5 m`, Sheet A-01): 3 crisp colonnaded openings per face
                    // (`ow = 1.05 m`) separated by 2 slender classical piers, backlit via `belfry-void:dark`.
                    let pier = 0.85;
                    let run = w.len - 2.0 * pier;
                    let count = 3usize;
                    let pitch = run / count as f64;
                    let ow = 1.05_f64.min(pitch * 0.74);
                    let sill = y + tall * 0.16;
                    let spring = stg.top_m - 0.95;
                    let ops: Vec<Op> = (0..count).map(|k| Op { s: pier + pitch * (k as f64 + 0.5), w: ow, sill, spring, arch: false }).collect();
                    b.panel(F::Tower, &w, [0.0, w.len], [y, stg.top_m - 0.4], 0.0, 1.0, &ops, 1.0);
                    for o in &ops {
                        b.opening_in(F::Tower, F::TowerTrim, &w, o, 0.40, Back::Void, 0.0, false, true);
                    }
                    let col_tone = b.tone(F::TowerTrim);
                    let base = b.f.base;
                    for k in 1..count {
                        let cs = pier + pitch * k as f64;
                        b.wbox(F::TowerTrim, &w, [cs - 0.16, cs + 0.16], [sill, spring], [-0.08, 0.14], false, false, 1.0);
                    }
                    for s0 in [-0.14, w.len - pier + 0.14] {
                        b.wbox(F::Tower, &w, [s0, s0 + pier], [y, stg.top_m - 0.4], [0.0, 0.14], false, false, 1.0);
                    }
                    if b.dt.is_some() {
                        let c = b.p(&w, -0.05, 0.0, 0.2);
                        let (y0, y1) = (y, stg.top_m - 0.4);
                        let prof = [[0.36, y0], [0.36, y0 + 0.2], [0.27, y0 + 0.32], [0.25, y1 - 0.55], [0.3, y1 - 0.35], [0.38, y1 - 0.12], [0.38, y1]];
                        let prof: Vec<[f64; 2]> = prof.iter().map(|[r, yy]| [*r, base + yy]).collect();
                        b.mesh(F::TowerTrim).round_lathe(c[0], c[2], &prof, 10, col_tone);
                    }
                } else {
                    let (count, ow) = match i {
                        3 => (1, 2.3),
                        _ => (1, (stg.side_m * 0.26).max(1.0)),
                    };
                    let pitch = w.len / count as f64;
                    let lan_depth = if b.arch_v2 { 0.40 } else { 0.55 };
                    let ops: Vec<Op> = (0..count).map(|k| {
                        let spring = y + tall * 0.62;
                        Op { s: pitch * (k as f64 + 0.5), w: ow, sill: y + tall * 0.16, spring: spring.min(stg.top_m - 0.55 - ow / 2.0), arch: true }
                    }).collect();
                    b.panel(F::Tower, &w, [0.0, w.len], [y, stg.top_m - 0.4], 0.0, 1.0, &ops, 1.0);
                    for o in &ops {
                        b.opening_in(F::Tower, F::TowerTrim, &w, o, lan_depth, Back::Void, 0.14, false, true);
                    }
                    let pier = (stg.side_m * 0.11).max(0.5);
                    for s0 in [-0.14, w.len - pier + 0.14] {
                        b.wbox(F::Tower, &w, [s0, s0 + pier], [y, stg.top_m - 0.4], [0.0, 0.14], false, false, 1.0);
                    }
                    if b.dt.is_some() && i == 3 {
                        // the lantern's corners: an engaged column with base and capital at each
                        let c = b.p(&w, -0.05, 0.0, 0.2);
                        let base = b.f.base;
                        let (y0, y1) = (y, stg.top_m - 0.4);
                        let prof = [[0.36, y0], [0.36, y0 + 0.2], [0.27, y0 + 0.32], [0.25, y1 - 0.55], [0.3, y1 - 0.35], [0.38, y1 - 0.12], [0.38, y1]];
                        let prof: Vec<[f64; 2]> = prof.iter().map(|[r, yy]| [*r, base + yy]).collect();
                        let col = b.tone(F::TowerTrim);
                        b.mesh(F::TowerTrim).round_lathe(c[0], c[2], &prof, 10, col);
                    }
                }
            }
            cbox(&mut b, F::TowerTrim, h + 0.25, stg.top_m - 0.4, stg.top_m - 0.15);
            cbox(&mut b, F::TowerTrim, h + 0.45, stg.top_m - 0.15, stg.top_m);
            if b.dt.is_some() {
                // the second pass: a balustrade with corner urns at each setback up to the lantern
                if i + 1 < st.len() && i <= 2 {
                    b.balustrade_in(F::TowerTrim, tc, h + 0.22, stg.top_m, true);
                }
            } else if i == 1 {
                // the belfry's balustrade line on its cornice
                cbox(&mut b, F::TowerTrim, h + 0.35, stg.top_m, stg.top_m + 0.7);
            }
            y = stg.top_m;
        }
        // the drum, the dome, the finial and the flagstaff (lathes, smooth off-white tower finish)
        let c = b.f.at(tc[0], tc[1], 0.0);
        let base = b.f.base;
        let (dr, dm) = (t.drum.diameter_m / 2.0, t.dome.diameter_m / 2.0);
        let trim = b.tone(F::TowerTrim);
        if b.arch_v2 {
            // Round Corinthian tholos drum (`64.5..68.2 m`, Sheet A-01): glowing backlit drum core
            // (`belfry-void:dark` at `r = dr - 0.12 m`) ringed by 12 engaged slender round classical
            // columns (`r = dr + 0.08 m`, `col_r = 0.14 m`) between molded base & cornice crowns.
            let core_prof = [
                [dr - 0.12, base + y + 0.24],
                [dr - 0.12, base + t.drum.top_m - 0.38],
            ];
            let dark_col = b.tone(F::Dark);
            b.mesh(F::Dark).round_lathe(c[0], c[2], &core_prof, 16, dark_col);
            let ring_r = dr + 0.08;
            for k in 0..12 {
                let ang = 2.0 * PI * k as f64 / 12.0;
                let cp_w = b.f.at(tc[0] + ring_r * ang.cos(), tc[1] + ring_r * ang.sin(), 0.0);
                let col_prof = [
                    [0.17, base + y + 0.24],
                    [0.14, base + y + 0.42],
                    [0.13, base + t.drum.top_m - 0.62],
                    [0.17, base + t.drum.top_m - 0.38],
                ];
                b.mesh(F::TowerTrim).round_lathe(cp_w[0], cp_w[2], &col_prof, 8, trim);
            }
            // Base plinth ring (`y .. y + 0.26 m`) + upper entablature/dome/finial (`t.drum.top_m - 0.38 .. finial`).
            let base_ring: Vec<[f64; 2]> = [
                [dr + 0.24, y],
                [dr + 0.24, y + 0.24],
                [dr - 0.10, y + 0.24],
            ]
            .iter()
            .map(|[r, yy]| [*r, base + yy])
            .collect();
            b.mesh(F::TowerTrim).round_lathe(c[0], c[2], &base_ring, 20, trim);
            let upper_prof: Vec<[f64; 2]> = [
                [dr - 0.10, t.drum.top_m - 0.38],
                [dr + 0.22, t.drum.top_m - 0.34],
                [dr + 0.26, t.drum.top_m - 0.18],
                [dr + 0.26, t.drum.top_m],
                [dm, t.drum.top_m],
                [dm, t.drum.top_m + 0.15],
                [dm * 0.92, t.drum.top_m + (t.dome.top_m - t.drum.top_m) * 0.45],
                [dm * 0.7, t.drum.top_m + (t.dome.top_m - t.drum.top_m) * 0.75],
                [dm * 0.35, t.dome.top_m - 0.08],
                [0.2, t.dome.top_m],
                [0.2, t.dome.top_m + 1.2],
                [0.42, t.dome.top_m + 1.6],
                [0.46, t.dome.top_m + 2.0],
                [0.42, t.dome.top_m + 2.4],
                [0.12, t.dome.top_m + 2.8],
                [0.08, t.finial_top_m],
                [0.0, t.finial_top_m],
            ]
            .iter()
            .map(|[r, yy]| [*r, base + yy])
            .collect();
            b.mesh(F::TowerTrim).round_lathe(c[0], c[2], &upper_prof, 20, trim);
        } else {
            let prof: Vec<[f64; 2]> = [
                [dr, y],
                [dr, t.drum.top_m - 0.35],
                [dr + 0.2, t.drum.top_m - 0.2],
                [dr + 0.2, t.drum.top_m],
                [dm, t.drum.top_m],
                [dm, t.drum.top_m + 0.15],
                [dm * 0.92, t.drum.top_m + (t.dome.top_m - t.drum.top_m) * 0.45],
                [dm * 0.7, t.drum.top_m + (t.dome.top_m - t.drum.top_m) * 0.75],
                [dm * 0.35, t.dome.top_m - 0.08],
                [0.2, t.dome.top_m],
                [0.2, t.dome.top_m + 1.2],
                [0.42, t.dome.top_m + 1.6],
                [0.46, t.dome.top_m + 2.0],
                [0.42, t.dome.top_m + 2.4],
                [0.12, t.dome.top_m + 2.8],
                [0.08, t.finial_top_m],
                [0.0, t.finial_top_m],
            ]
            .iter()
            .map(|[r, yy]| [*r, base + yy])
            .collect();
            b.mesh(F::TowerTrim).round_lathe(c[0], c[2], &prof, 20, trim);
        }
        let pole = [[0.09, base + t.finial_top_m], [0.05, base + t.flagstaff_top_m], [0.0, base + t.flagstaff_top_m]];
        let white = b.tone(F::Dial);
        b.mesh(F::Dial).round_lathe(c[0], c[2], &pole, 8, white);
    }

    // ---- the forecourt: flush graded western promenade apron + Embarcadero "Ribbon of Light" ----
    {
        let sea = eo_water::shoreline::SEA_LEVEL_Y;
        let f = b.f;
        // (`--urban-curb-edges`, `build_stitched`) the external sidewalk outer-edge segments round
        // the forecourt: the apron ends on them exactly and the grid cells are cut along them.
        let pad = crate::plaza::WELD_REACH_M + 0.5;
        let clip_segs: Vec<[f64; 4]> = match clip_segments_for {
            Some(fetch) => {
                let corners = [
                    f.at(-FORECOURT_M, FORECOURT_M, 0.0),
                    f.at(length + FORECOURT_M, FORECOURT_M, 0.0),
                    f.at(length + FORECOURT_M, -depth, 0.0),
                    f.at(-FORECOURT_M, -depth, 0.0),
                ];
                let min_x = corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min) - pad;
                let max_x = corners.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max) + pad;
                let min_z = corners.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min) - pad;
                let max_z = corners.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max) + pad;
                fetch(min_x, min_z, max_x, max_z)
                    .into_iter()
                    .filter(|(a, b)| (b[0] - a[0]).hypot(b[1] - a[1]) > 1e-6)
                    .map(|(a, b)| [a[0], a[1], b[0], b[1]])
                    .collect()
            }
            None => Vec::new(),
        };
        let base_tone = b.tone(F::Floor);
        let flank_tone = b.tone(F::RibbonConcrete);
        let glass_tone = b.tone(F::RibbonGlass);
        let rail_tone: Rgb = [0.056, 0.062, 0.060];
        let grout_tone: Rgb = [0.052, 0.058, 0.056];

        // Ribbon of Light band limits in frame `v` (real-size 0.85 m concrete flanks + 0.45 m
        // recessed central glass-block channel, centred on Herb Caen Way at 13.225 * s, always
        // clear of the pavilion face `pd`).
        let rib_ctr = (RIBBON_INNER_V_M + RIBBON_FLANK_W_M + RIBBON_GLASS_W_M * 0.5) * s;
        let rib_i0 = (rib_ctr - RIBBON_FLANK_W_M - RIBBON_GLASS_W_M * 0.5).max(pd + 1.5);
        let rib_g0 = rib_i0 + RIBBON_FLANK_W_M;
        let rib_g1 = rib_g0 + RIBBON_GLASS_W_M;
        let rib_o1 = rib_g1 + RIBBON_FLANK_W_M;

        let u_min = RIBBON_U_START_M * s;
        let u_max = length + RIBBON_U_END_PAD_M * s;

        // Build sorted stations along the western frontage, snapping exact building/pavilion corners.
        let mut us: Vec<f64> = Vec::new();
        let mut cur_u = u_min;
        while cur_u < u_max - 0.05 {
            us.push(cur_u);
            cur_u += 1.0;
        }
        us.push(u_max);
        for &snap in &[0.0, pu0, pu1, length] {
            if snap >= u_min && snap <= u_max {
                us.push(snap);
            }
        }
        us.sort_by(f64::total_cmp);
        us.dedup_by(|a, b| (*a - *b).abs() < 0.04);

        #[derive(Clone, Copy)]
        struct Station {
            u: f64,
            v_edge: f64,
            y_edge: f64,
            has_street: bool,
            dry: bool,
            // (`build_stitched`) `v_edge` is the exact crossing of a sidewalk outer-edge segment:
            // the apron welds 1 cm under the walk there and needs no tuck strip.
            clipped: bool,
        }

        // Probe westward from just outside the facade (`v_probe0`) to locate exact Embarcadero sidewalk edge.
        // (`build_stitched`) along the frontage line at `u`, the clip segment crossing nearest `v_near`
        // (within 0.6 m), as a `v`.
        let clip_crossing = |u: f64, v_near: f64| -> Option<f64> {
            let (v_lo, v_hi) = (v_near - 0.6, v_near + 0.6);
            let (a, b_) = (f.at(u, v_lo, 0.0), f.at(u, v_hi, 0.0));
            let (dx, dz) = (b_[0] - a[0], b_[2] - a[2]);
            let mut best: Option<f64> = None;
            for sg in &clip_segs {
                let (ex, ez) = (sg[2] - sg[0], sg[3] - sg[1]);
                let den = dx * ez - dz * ex;
                if den.abs() < 1e-12 {
                    continue;
                }
                let (wx, wz) = (sg[0] - a[0], sg[1] - a[2]);
                let t = (wx * ez - wz * ex) / den;
                let k = (wx * dz - wz * dx) / den;
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&k) {
                    let v = v_lo + t * (v_hi - v_lo);
                    if best.is_none_or(|bv| (v - v_near).abs() < (bv - v_near).abs()) {
                        best = Some(v);
                    }
                }
            }
            best
        };
        let probe_station = |u: f64| -> Station {
            let v_probe0 = if u > pu0 + 0.02 && u < pu1 - 0.02 { pd } else { 0.0 };
            let p_near = f.at(u, v_probe0 + 0.5, 0.0);
            if carpet_at(p_near[0], p_near[2]) < sea + FORECOURT_DRY_M {
                return Station { u, v_edge: v_probe0, y_edge: level_at(p_near[0], p_near[2]), has_street: false, dry: false, clipped: false };
            }
            let mut v = v_probe0 + 0.25;
            while v <= FORECOURT_M {
                let p = f.at(u, v, 0.0);
                if carpet_at(p[0], p[2]) < sea + FORECOURT_DRY_M {
                    return Station { u, v_edge: (v - 0.25).max(v_probe0), y_edge: level_at(p[0], p[2]), has_street: false, dry: v > v_probe0 + 0.5, clipped: false };
                }
                if let Some(y_hi) = paved_at(p[0], p[2]) {
                    if v <= v_probe0 + 0.26 {
                        return Station { u, v_edge: v_probe0, y_edge: y_hi, has_street: true, dry: false, clipped: false };
                    }
                    // Binary search [v - 0.25, v] to ~0.008 m precision for watertight sidewalk seam.
                    let (mut lo, mut hi, mut y_edge) = (v - 0.25, v, y_hi);
                    for _ in 0..5 {
                        let mid = 0.5 * (lo + hi);
                        let pm = f.at(u, mid, 0.0);
                        if let Some(ym) = paved_at(pm[0], pm[2]) {
                            hi = mid;
                            y_edge = ym;
                        } else {
                            lo = mid;
                        }
                    }
                    // (`build_stitched`) the exact crossing of the sidewalk's outer edge, when one is near.
                    if let Some(vc) = clip_crossing(u, hi) {
                        let pc = f.at(u, vc + 0.02, 0.0);
                        let yc = paved_at(pc[0], pc[2]).unwrap_or(y_edge);
                        return Station { u, v_edge: vc, y_edge: yc, has_street: true, dry: true, clipped: true };
                    }
                    return Station { u, v_edge: hi, y_edge, has_street: true, dry: true, clipped: false };
                }
                v += 0.25;
            }
            // No street hit within FORECOURT_M (e.g. synthetic unit tests with dry carpet & empty paved_at):
            // extend cleanly past the Ribbon of Light to 18 m at level_at.
            let v_def = (rib_o1 + 3.4).min(FORECOURT_M);
            let pe = f.at(u, v_def, 0.0);
            Station { u, v_edge: v_def, y_edge: level_at(pe[0], pe[2]), has_street: false, dry: true, clipped: false }
        };

        let mut stations: Vec<Station> = us.iter().map(|&u| probe_station(u)).collect();
        // Adaptively bisect any span where the Embarcadero sidewalk edge jogs (such as the
        // +1.22 m L-step at u ~= 202.4 where sf-seg-2790 meets sf-seg-269) down to ~0.03 m so
        // the outer apron + tuck strip seal every rectangular step corner 100% watertight.
        for _ in 0..6 {
            let mut refined: Vec<Station> = Vec::with_capacity(stations.len() + 16);
            let mut inserted = false;
            for i in 0..stations.len() {
                let s0 = stations[i];
                refined.push(s0);
                if let Some(&s1) = stations.get(i + 1) {
                    let du = s1.u - s0.u;
                    let edge_jump = (s1.v_edge - s0.v_edge).abs() > 0.10
                        || s0.has_street != s1.has_street
                        || s0.dry != s1.dry;
                    if edge_jump && du > 0.04 {
                        refined.push(probe_station(0.5 * (s0.u + s1.u)));
                        inserted = true;
                    }
                }
            }
            stations = refined;
            if !inserted {
                break;
            }
        }

        // Smooth promenade elevation: dead level at `level_at` for v <= v_ramp0 (5.0 m on wings
        // so arcade cafe patios at v=1.25..3.95 sit 0.000 m flush; smoothly rises to pd + 0.1 m
        // across the central pavilion), then linearly graded to meet `y_edge` flush at `v_edge`.
        let apron_y = |st: &Station, v: f64| -> f64 {
            let pav_w = smooth((st.u - (pu0 - 6.0)) / 6.0) * (1.0 - smooth((st.u - pu1) / 6.0));
            let v_ramp0 = (5.0 * s) + (pd + 0.1 - 5.0 * s).max(0.0) * pav_w;
            let p = f.at(st.u, v, 0.0);
            let base_y = level_at(p[0], p[2]);
            if !st.has_street || v <= v_ramp0 || st.v_edge <= v_ramp0 + 0.25 {
                base_y
            } else {
                let pe = f.at(st.u, st.v_edge, 0.0);
                let dy = (st.y_edge - level_at(pe[0], pe[2])).clamp(-0.25, 0.85);
                let t = ((v - v_ramp0) / (st.v_edge - v_ramp0)).clamp(0.0, 1.0);
                base_y + dy * t
            }
        };

        let pt_at = |st: &Station, v: f64, y_off: f64| -> V3 {
            let p = f.at(st.u, v, 0.0);
            [p[0], apron_y(st, v) + y_off, p[2]]
        };

        let bay_tone = |um: f64, vm: f64| -> Rgb {
            let bay = ((um / FORECOURT_BAY_M).floor() as i64, (vm / FORECOURT_BAY_M).floor() as i64);
            let h = (bay.0.wrapping_mul(73_856_093) ^ bay.1.wrapping_mul(19_349_663)).rem_euclid(41) as f64;
            let k = 1.0 + (h - 20.0) / 20.0 * 0.035;
            mul(base_tone, k)
        };

        let mut floor_q: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let mut flank_q: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let mut glass_q: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let up = [0.0, 1.0, 0.0];
        let n_east = f.dir(0.0, -1.0, 0.0);
        let n_west = f.dir(0.0, 1.0, 0.0);

        for pair in stations.windows(2) {
            let (s0, s1) = (pair[0], pair[1]);
            if !s0.dry || !s1.dry {
                continue;
            }
            let um = 0.5 * (s0.u + s1.u);
            let in_pav = um > pu0 && um < pu1;
            let v_in = if in_pav { pd } else { 0.0 };
            let ve0 = s0.v_edge;
            let ve1 = s1.v_edge;
            if ve0 <= v_in + 0.1 || ve1 <= v_in + 0.1 {
                continue;
            }

            // 1. Inner apron (`F::Floor`): from facade (`v_in`) out to the inner Ribbon flank (`rib_i0`).
            let v_inner_end0 = ve0.min(rib_i0);
            let v_inner_end1 = ve1.min(rib_i0);
            if v_inner_end0 > v_in + 0.02 && v_inner_end1 > v_in + 0.02 {
                // Split cleanly at v = 5.0 * s and pd + 0.1 so the grade bend stays strictly planar;
                // under `--ferry-architecture`, also split at exact multiples of `floor_strip_w`
                // (`4 * sidewalk-scoring-grid-sf`) so every quad carries a strictly linear `kd` strip.
                let v_min_end = v_inner_end0.min(v_inner_end1);
                let mut cuts = vec![v_in];
                for &cv in &[5.0 * s, pd + 0.1] {
                    if cv > v_in + 0.25 && cv < v_min_end - 0.25 {
                        cuts.push(cv);
                    }
                }
                if b.arch_v2 {
                    let mut sv = ((v_in / floor_strip_w).floor() + 1.0) * floor_strip_w;
                    while sv < v_min_end - 0.15 {
                        if sv > v_in + 0.15 {
                            cuts.push(sv);
                        }
                        sv += floor_strip_w;
                    }
                }
                cuts.push(v_min_end);
                cuts.sort_by(f64::total_cmp);
                cuts.dedup_by(|a, b_| (*a - *b_).abs() < 0.05);
                for c in cuts.windows(2) {
                    let (va, vb) = (c[0], c[1]);
                    let vb0 = if (vb - cuts[cuts.len() - 1]).abs() < 1e-6 { v_inner_end0 } else { vb };
                    let vb1 = if (vb - cuts[cuts.len() - 1]).abs() < 1e-6 { v_inner_end1 } else { vb };
                    let col = bay_tone(um, 0.5 * (va + vb));
                    floor_q.push(([pt_at(&s0, va, 0.0), pt_at(&s1, va, 0.0), pt_at(&s1, vb1, 0.0), pt_at(&s0, vb0, 0.0)], col, up));
                }
            }

            // Helper for a pale cool-grey concrete Ribbon of Light flanking band (`footway: true`).
            let mut push_flank = |va: f64, vb_max: f64, salt: i64, east_meets_floor: bool| {
                let vb0 = ve0.min(vb_max);
                let vb1 = ve1.min(vb_max);
                if vb0 <= va + 0.04 || vb1 <= va + 0.04 {
                    return;
                }
                let slab = (um / 1.8).floor() as i64;
                let h = ((slab.wrapping_mul(31_415_927) ^ salt.wrapping_mul(19_349_663)).rem_euclid(29) as f64) / 28.0;
                let col = mul(flank_tone, 0.968 + 0.032 * h);
                flank_q.push(([pt_at(&s0, va, 0.002), pt_at(&s1, va, 0.002), pt_at(&s1, vb1, 0.002), pt_at(&s0, vb0, 0.002)], col, up));
                // Non-coplanar step edges: 2 mm lip against F::Floor (0.000), 6 mm recess down to F::RibbonGlass (-0.004).
                let east_bot = if east_meets_floor { 0.0 } else { -0.004 };
                let west_bot = if east_meets_floor { -0.004 } else { 0.0 };
                let east_edge_col = mul(flank_tone, if east_meets_floor { 0.78 } else { 0.74 });
                let west_edge_col = mul(flank_tone, if east_meets_floor { 0.74 } else { 0.78 });
                flank_q.push(([pt_at(&s0, va, east_bot), pt_at(&s1, va, east_bot), pt_at(&s1, va, 0.002), pt_at(&s0, va, 0.002)], east_edge_col, n_east));
                if (vb0 - vb_max).abs() < 1e-4 && (vb1 - vb_max).abs() < 1e-4 {
                    flank_q.push(([pt_at(&s0, vb_max, west_bot), pt_at(&s1, vb_max, west_bot), pt_at(&s1, vb_max, 0.002), pt_at(&s0, vb_max, 0.002)], west_edge_col, n_west));
                }
            };

            // 2. Inner pale cool-grey concrete Ribbon flank (`rib_i0..rib_g0`, 0.85 m wide).
            push_flank(rib_i0, rib_g0, 11, true);

            // 3. Single central recessed (`-4 mm`) translucent green-slate glass-block paver channel
            // (`rib_g0..rib_g1`, 0.45 m wide): thin dark steel/mortar side rails framing exact
            // world-aligned 0.30 m modular glass-block pavers + dark transverse mortar joints.
            {
                let vg0 = rib_g0;
                let vg1_0 = ve0.min(rib_g1);
                let vg1_1 = ve1.min(rib_g1);
                if vg1_0 > vg0 + 0.06 && vg1_1 > vg0 + 0.06 {
                    let rail_w = 0.028;
                    let va_tile = vg0 + rail_w;
                    let west_full = (vg1_0 - rib_g1).abs() < 1e-4 && (vg1_1 - rib_g1).abs() < 1e-4;
                    let vb_tile_cap = if west_full { rib_g1 - rail_w } else { rib_g1 };
                    // East continuous channel rail.
                    glass_q.push(([pt_at(&s0, vg0, -0.004), pt_at(&s1, vg0, -0.004), pt_at(&s1, va_tile, -0.004), pt_at(&s0, va_tile, -0.004)], rail_tone, up));
                    // West continuous channel rail when full width fits inside `v_edge`.
                    if west_full {
                        glass_q.push(([pt_at(&s0, rib_g1 - rail_w, -0.004), pt_at(&s1, rib_g1 - rail_w, -0.004), pt_at(&s1, rib_g1, -0.004), pt_at(&s0, rib_g1, -0.004)], rail_tone, up));
                    }
                    // World-aligned 0.30 m modular glass blocks (0.265 m tile + 0.035 m mortar joint)
                    // invariant to station spacing across adaptive bisection steps.
                    let du = (s1.u - s0.u).max(1e-6);
                    let interp = |u_val: f64| -> Station {
                        let frac = ((u_val - s0.u) / du).clamp(0.0, 1.0);
                        Station {
                            u: u_val,
                            v_edge: s0.v_edge + (s1.v_edge - s0.v_edge) * frac,
                            y_edge: s0.y_edge + (s1.y_edge - s0.y_edge) * frac,
                            has_street: s0.has_street && s1.has_street,
                            dry: true,
                            clipped: s0.clipped && s1.clipped,
                        }
                    };
                    let tile_len = 0.265;
                    let m0 = (s0.u / RIBBON_GLASS_TILE_M).floor() as i64;
                    let m1 = (s1.u / RIBBON_GLASS_TILE_M).ceil() as i64;
                    for m in m0..m1 {
                        let mod_u0 = m as f64 * RIBBON_GLASS_TILE_M;
                        let mod_u1 = mod_u0 + RIBBON_GLASS_TILE_M;
                        let joint_u = mod_u0 + tile_len;

                        let (ta, tb) = (mod_u0.max(s0.u), joint_u.min(s1.u));
                        if tb - ta > 0.004 {
                            let (sa, sb) = (interp(ta), interp(tb));
                            let (vba, vbb) = (sa.v_edge.min(vb_tile_cap), sb.v_edge.min(vb_tile_cap));
                            if vba > va_tile + 0.01 && vbb > va_tile + 0.01 {
                                let h = (m.wrapping_mul(73_856_093).rem_euclid(17) as f64) / 16.0;
                                let alt = if m.rem_euclid(2) == 0 { 0.93 } else { 1.07 };
                                let col = mul(glass_tone, alt * (0.93 + 0.14 * h));
                                glass_q.push(([pt_at(&sa, va_tile, -0.004), pt_at(&sb, va_tile, -0.004), pt_at(&sb, vbb, -0.004), pt_at(&sa, vba, -0.004)], col, up));
                            }
                        }

                        let (ga, gb) = (joint_u.max(s0.u), mod_u1.min(s1.u));
                        if gb - ga > 0.004 {
                            let (sa, sb) = (interp(ga), interp(gb));
                            let (vba, vbb) = (sa.v_edge.min(vb_tile_cap), sb.v_edge.min(vb_tile_cap));
                            if vba > va_tile + 0.01 && vbb > va_tile + 0.01 {
                                glass_q.push(([pt_at(&sa, va_tile, -0.004), pt_at(&sb, va_tile, -0.004), pt_at(&sb, vbb, -0.004), pt_at(&sa, vba, -0.004)], grout_tone, up));
                            }
                        }
                    }
                }
            }

            // 4. Outer pale cool-grey concrete Ribbon flank (`rib_g1..rib_o1`, 0.85 m wide).
            push_flank(rib_g1, rib_o1, 29, false);

            // 5. Outer apron (`F::Floor`): from outer Ribbon edge (`rib_o1`) flush to `v_edge`.
            if ve0 > rib_o1 + 0.02 && ve1 > rib_o1 + 0.02 {
                // A flush joint with the sidewalk (CBC 11B-303.2), on both build paths; the clipped
                // path's 10 mm drop only while `features::ferry_photo_frontage` is off.
                let clipped_drop = if plan.flush_seams { APRON_SEAM_DROP_M } else { APRON_SEAM_DROP_PRIOR_CLIPPED_M };
                let seam_y = |st: &Station| if st.clipped { -clipped_drop } else if st.has_street { -APRON_SEAM_DROP_M } else { 0.0 };
                let (e0_y, e1_y) = (seam_y(&s0), seam_y(&s1));
                let v_min_end = ve0.min(ve1);
                let mut cuts = vec![rib_o1];
                if b.arch_v2 {
                    let mut sv = ((rib_o1 / floor_strip_w).floor() + 1.0) * floor_strip_w;
                    while sv < v_min_end - 0.15 {
                        if sv > rib_o1 + 0.15 {
                            cuts.push(sv);
                        }
                        sv += floor_strip_w;
                    }
                }
                cuts.push(v_min_end);
                for (ci, c) in cuts.windows(2).enumerate() {
                    let is_last = ci + 2 == cuts.len();
                    let (va, vb) = (c[0], c[1]);
                    let vb0 = if is_last { ve0 } else { vb };
                    let vb1 = if is_last { ve1 } else { vb };
                    let y0_a = if ci == 0 { 0.0 } else { e0_y * ((va - rib_o1) / (ve0 - rib_o1).max(1e-6)) };
                    let y1_a = if ci == 0 { 0.0 } else { e1_y * ((va - rib_o1) / (ve1 - rib_o1).max(1e-6)) };
                    let y0_b = if is_last { e0_y } else { e0_y * ((vb0 - rib_o1) / (ve0 - rib_o1).max(1e-6)) };
                    let y1_b = if is_last { e1_y } else { e1_y * ((vb1 - rib_o1) / (ve1 - rib_o1).max(1e-6)) };
                    let col = bay_tone(um, 0.5 * (va + 0.5 * (vb0 + vb1)));
                    floor_q.push(([pt_at(&s0, va, y0_a), pt_at(&s1, va, y1_a), pt_at(&s1, vb1, y1_b), pt_at(&s0, vb0, y0_b)], col, up));
                }
            }

            // 6. Watertight tuck strip tucked 7 mm underneath The Embarcadero sidewalk edge.
            // Extending to `ve0.max(ve1) + APRON_TUCK_M` (clamped safely east of the curb) seals
            // rectangular segment L-steps (e.g. +1.22 m jog at u ~= 202.4) with zero triangular notch.
            // (`build_stitched`: not where the apron ends on a clipped sidewalk edge.)
            if s0.has_street && s1.has_street && !(s0.clipped && s1.clipped) {
                let col = bay_tone(um, 0.5 * (ve0 + ve1));
                let step_tuck = (ve0.max(ve1) + APRON_TUCK_M).min(ve0.min(ve1) + 3.5);
                let t0_v = step_tuck.max(ve0 + APRON_TUCK_M);
                let t1_v = step_tuck.max(ve1 + APRON_TUCK_M);
                let p0 = pt_at(&s0, ve0, -APRON_SEAM_DROP_M);
                let p1 = pt_at(&s1, ve1, -APRON_SEAM_DROP_M);
                let t0 = f.at(s0.u, t0_v, 0.0);
                let t1 = f.at(s1.u, t1_v, 0.0);
                floor_q.push((
                    [
                        p0,
                        p1,
                        [t1[0], s1.y_edge - 0.007, t1[2]],
                        [t0[0], s0.y_edge - 0.007, t0[2]],
                    ],
                    col,
                    up,
                ));
            }
        }

        // Remaining cell-grid forecourt outside the structured western promenade apron
        // (past the north/south ends and east walks beside the end walls).
        let c = FORECOURT_CELL_M;
        let (n_u, n_v) = (((length + 2.0 * FORECOURT_M) / c).ceil() as i64, ((depth + FORECOURT_M) / c).ceil() as i64);
        let covered_by_structured = |um: f64, vm: f64| -> bool {
            if um < u_min || um > u_max || vm < -0.05 {
                return false;
            }
            let idx = stations.partition_point(|st| st.u < um);
            let v_lim = match (idx.checked_sub(1).and_then(|i| stations.get(i)), stations.get(idx)) {
                (Some(a), Some(b_)) if a.dry && b_.dry => a.v_edge.max(b_.v_edge),
                (Some(a), _) if a.dry => a.v_edge,
                (_, Some(b_)) if b_.dry => b_.v_edge,
                _ => return false,
            };
            vm <= v_lim + 0.5
        };
        let mut tris: Vec<([V3; 3], Rgb)> = Vec::new();
        for j in 0..n_v {
            let v0 = FORECOURT_M - (j + 1) as f64 * c;
            for i in 0..n_u {
                let u0 = -FORECOURT_M + i as f64 * c;
                let (um, vm) = (u0 + c / 2.0, v0 + c / 2.0);
                // not inside the building (the main block or the pavilion), not beside its bay front
                let in_block = um > -0.2 && um < length + 0.2 && vm > -depth - 0.2 && vm < 0.2;
                let in_pavilion = um > pu0 - 0.2 && um < pu1 + 0.2 && vm >= 0.0 && vm < pd + 0.2;
                let bay_side = vm < -depth + 0.2 && um > 0.0 && um < length;
                if in_block || in_pavilion || bay_side || covered_by_structured(um, vm) {
                    continue;
                }
                let m = f.at(um, vm, 0.0);
                if carpet_at(m[0], m[2]) < sea + FORECOURT_DRY_M {
                    continue;
                }
                let col = bay_tone(um, vm);
                if !clip_segs.is_empty() {
                    let pt2 = |du: f64, dv: f64| {
                        let p = f.at(u0 + du, v0 + dv, 0.0);
                        [p[0], p[2]]
                    };
                    let cell = vec![pt2(0.0, 0.0), pt2(c, 0.0), pt2(c, c), pt2(0.0, c)];
                    let min_x = cell.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                    let max_x = cell.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
                    let min_z = cell.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                    let max_z = cell.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                    let local: Vec<[f64; 4]> = clip_segs
                        .iter()
                        .copied()
                        .filter(|s| s[0].max(s[2]) >= min_x && s[0].min(s[2]) <= max_x && s[1].max(s[3]) >= min_z && s[1].min(s[3]) <= max_z)
                        .collect();
                    for piece in crate::plaza::cut_convex(cell, &local) {
                        let cm = crate::plaza::convex_centroid(&piece);
                        if paved_at(cm[0], cm[1]).is_some() || carpet_at(cm[0], cm[1]) < sea + FORECOURT_DRY_M {
                            continue;
                        }
                        let verts: Vec<V3> = piece
                            .iter()
                            .map(|p| {
                                let base_y = level_at(p[0], p[1]);
                                // 10 mm under the apron inside; on the walk's edge, the apron's flush joint.
                                let on_seam = local.iter().any(|&sg| crate::plaza::nearest_on_segment(p[0], p[1], sg).0 < 1e-3);
                                let drop = if on_seam && plan.flush_seams { APRON_SEAM_DROP_M } else { APRON_SEAM_DROP_PRIOR_CLIPPED_M };
                                let y = crate::plaza::weld_vertex_y(p[0], p[1], base_y, &clip_segs, paved_at) - drop;
                                [p[0], y, p[1]]
                            })
                            .collect();
                        for idx in 1..verts.len() - 1 {
                            tris.push(([verts[0], verts[idx], verts[idx + 1]], col));
                        }
                    }
                } else {
                    // Without clip segments, check midpoint, all 4 corners, and all 4 edge midpoints
                    // so no forecourt cell overhangs onto hard street/sidewalk paving.
                    let mut overlaps_paved = false;
                    for (du, dv) in [
                        (0.5 * c, 0.5 * c),
                        (0.0, 0.0),
                        (c, 0.0),
                        (c, c),
                        (0.0, c),
                        (0.5 * c, 0.0),
                        (c, 0.5 * c),
                        (0.5 * c, c),
                        (0.0, 0.5 * c),
                    ] {
                        let p = f.at(u0 + du, v0 + dv, 0.0);
                        if paved_at(p[0], p[2]).is_some() {
                            overlaps_paved = true;
                            break;
                        }
                    }
                    if overlaps_paved {
                        continue;
                    }
                    let corner = |du: f64, dv: f64| {
                        let p = f.at(u0 + du, v0 + dv, 0.0);
                        let base_y = level_at(p[0], p[2]);
                        let y = crate::plaza::weld_vertex_y(p[0], p[2], base_y, &[], paved_at) - 0.01;
                        [p[0], y, p[2]]
                    };
                    let (q0, q1, q2, q3) = (corner(0.0, 0.0), corner(c, 0.0), corner(c, c), corner(0.0, c));
                    tris.push(([q0, q1, q2], col));
                    tris.push(([q0, q2, q3], col));
                }
            }
        }

        // (`--ferry-architecture`, `card8/0034..0060`) Flush scored concrete promenade apron bridging
        // south past `FORECOURT_M` (`u = 244.5..316.5 m`) right up to the Agriculture Building (`104599975`)
        // north & west plinths (`u = 264.43..315.19 m`, `v = -39.2..0.12 m`), sealing the DEM terrain trench
        // and welding cleanly to The Embarcadero sidewalk edge (`v_edge`).
        if arch_v2 {
            let ag_north_u = 264.35 * s;
            let mut ag_us: Vec<f64> = Vec::new();
            let mut cur = (length + FORECOURT_M - 1.0 * s).max(u_max);
            while cur < 316.5 * s {
                ag_us.push(cur);
                cur += 4.0 * s;
            }
            ag_us.push(ag_north_u);
            ag_us.push(316.5 * s);
            ag_us.sort_by(f64::total_cmp);
            ag_us.dedup_by(|a, b_| (*a - *b_).abs() < 0.05);
            let ag_st: Vec<Station> = ag_us.into_iter().map(probe_station).collect();
            let clipped_drop = if plan.flush_seams { APRON_SEAM_DROP_M } else { APRON_SEAM_DROP_PRIOR_CLIPPED_M };
            for pair in ag_st.windows(2) {
                let (s0, s1) = (pair[0], pair[1]);
                if !s0.dry || !s1.dry {
                    continue;
                }
                let um = 0.5 * (s0.u + s1.u);
                let v_in = if um < ag_north_u { -38.8 * s } else { -0.45 * s };
                let ve0 = s0.v_edge;
                let ve1 = s1.v_edge;
                if ve0 <= v_in + 0.1 || ve1 <= v_in + 0.1 {
                    continue;
                }
                let seam_y = |st: &Station| {
                    let drop = if st.clipped { clipped_drop } else if st.has_street { APRON_SEAM_DROP_M } else { 0.0 };
                    st.y_edge - drop
                };
                let (y0, y1) = (seam_y(&s0), seam_y(&s1));
                let v_min_end = ve0.min(ve1);
                let mut cuts = vec![v_in];
                let mut sv = ((v_in / floor_strip_w).floor() + 1.0) * floor_strip_w;
                while sv < v_min_end - 0.25 {
                    if sv > v_in + 0.25 {
                        cuts.push(sv);
                    }
                    sv += floor_strip_w;
                }
                cuts.push(v_min_end);
                for (ci, cc) in cuts.windows(2).enumerate() {
                    let is_last = ci + 2 == cuts.len();
                    let va = cc[0];
                    let vb0 = if is_last { ve0 } else { cc[1] };
                    let vb1 = if is_last { ve1 } else { cc[1] };
                    let pa0 = f.at(s0.u, va, 0.0);
                    let pa1 = f.at(s1.u, va, 0.0);
                    let pb1 = f.at(s1.u, vb1, 0.0);
                    let pb0 = f.at(s0.u, vb0, 0.0);
                    let col = bay_tone(um, 0.5 * (va + 0.5 * (vb0 + vb1)));
                    floor_q.push((
                        [
                            [pa0[0], y0, pa0[2]],
                            [pa1[0], y1, pa1[2]],
                            [pb1[0], y1, pb1[2]],
                            [pb0[0], y0, pb0[2]],
                        ],
                        col,
                        up,
                    ));
                }
            }
        }

        let mut ribbon_tags: Vec<i8> = Vec::new();
        {
            let tri_strip_w = 3.0 * sf_scoring_pitch_m;
            let m = b.mesh(F::Floor);
            for (q, col, want) in floor_q {
                let before = m.positions.len() / 3;
                quad(m, q[0], q[1], q[2], q[3], col, want);
                if arch_v2 {
                    let after = m.positions.len() / 3;
                    let vmax = (before..after)
                        .map(|vi| f.local([m.positions[3 * vi], m.positions[3 * vi + 2]])[1])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let anchor_v = ((vmax - 1e-5) / floor_strip_w).floor() * floor_strip_w + floor_strip_w;
                    for vi in before..after {
                        let v_loc = f.local([m.positions[3 * vi], m.positions[3 * vi + 2]])[1];
                        floor_tags.push(tag_for_kd(sf_scoring_pitch_m + (anchor_v - v_loc)));
                    }
                }
            }
            for (t, col) in tris {
                let before = m.positions.len() / 3;
                tri(m, t[0], t[1], t[2], col, up);
                if arch_v2 {
                    let after = m.positions.len() / 3;
                    let vmax = (before..after)
                        .map(|vi| f.local([m.positions[3 * vi], m.positions[3 * vi + 2]])[1])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let anchor_v = (vmax / tri_strip_w).ceil() * tri_strip_w;
                    for vi in before..after {
                        let v_loc = f.local([m.positions[3 * vi], m.positions[3 * vi + 2]])[1];
                        floor_tags.push(tag_for_kd(sf_scoring_pitch_m + (anchor_v - v_loc)));
                    }
                }
            }
        }
        {
            // (`--ferry-architecture`): tag Ribbon of Light concrete flanks with orthogonal SF scoring
            // kerb-distance tags (`ribbon_tags`) so `cc0_promenade_scoring`'s 45-degree diagonal X/Z grid
            // NEVER cuts diagonally across the Ribbon border (`corridor2`/`corridor8`).
            let m = b.mesh(F::RibbonConcrete);
            for (q, col, want) in flank_q {
                let before = m.positions.len() / 3;
                quad(m, q[0], q[1], q[2], q[3], col, want);
                if arch_v2 {
                    let after = m.positions.len() / 3;
                    let vmax = (before..after)
                        .map(|vi| f.local([m.positions[3 * vi], m.positions[3 * vi + 2]])[1])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let anchor_v = ((vmax - 1e-5) / floor_strip_w).floor() * floor_strip_w + floor_strip_w;
                    for vi in before..after {
                        let v_loc = f.local([m.positions[3 * vi], m.positions[3 * vi + 2]])[1];
                        ribbon_tags.push(tag_for_kd(sf_scoring_pitch_m + (anchor_v - v_loc)));
                    }
                }
            }
        }
        {
            let m = b.mesh(F::RibbonGlass);
            for (q, col, want) in glass_q {
                quad(m, q[0], q[1], q[2], q[3], col, want);
            }
        }
        let mut parts = Vec::new();
        let mut triangles = 0;
        for (i, (key, kit, cast, footway, rough, metal)) in PARTS.iter().enumerate() {
            let mut mesh = b.m[i].freeze();
            if mesh.is_empty() {
                continue;
            }
            if *key == "floor:concrete" && arch_v2 && floor_tags.len() == mesh.vertices() {
                mesh.tags = Some(std::mem::take(&mut floor_tags));
            } else if *key == "ribbon-concrete:concrete" && arch_v2 && ribbon_tags.len() == mesh.vertices() {
                mesh.tags = Some(std::mem::take(&mut ribbon_tags));
            }
            triangles += mesh.triangles();
            let kit = match *key {
                "stone" => Some(if dt.is_some() { if arch_v2 { arch_v2_stone_kit() } else { detail_stone_kit() } } else { stone_kit }),
                "tower" => Some(if dt.is_some() { detail_tower_kit() } else { tower_kit }),
                "tower-trim" => Some(if dt.is_some() { tower_trim_kit() } else { tower_kit }),
                _ => *kit,
            };
            let rough = match (&rl, *key) {
                (Some(r), "glass") => r.glass_roughness,
                _ => *rough,
            };
            // (`--ferry-interior`) Exterior roof monitor skylight must not cast opaque shadows so
            // real engine sun shafts & truss shadows stream down into the triple-height Great Nave.
            let cast = if interior_on && *key == "skylight:glass" { false } else { *cast };
            parts.push(Part { key, kit, cast, footway: *footway, rough, metal: *metal, mesh });
        }
        let mut ferry_lights = arcade_lights(f.base);
        // Route `--ferry-architecture` central portal downlights & `--corridor-plaza-arch`
        // Harry Bridges Plaza granite pools with `covered_road = true` so `models.rs:476`
        // (`lt_interior_shop`) lights them inside resident props tiles (`sky_lights.wgsl:456`
        // suppresses `lt_lamps` inside loaded props tiles; OFF emits 0 extra lights).
        for mut pl in portal_lights(f.base) {
            pl.covered_road = true;
            ferry_lights.push(pl);
        }
        ferry_lights.extend(pavilion_gallery_2f_lights(f.base));
        ferry_lights.extend(crate::plaza_architecture::harry_bridges_plaza_night_pools(f.base));
        ferry_lights.extend(crate::plaza_architecture::bayfront_pier_night_pools(f.base));
        crate::lights::record_ferry_lighting(
            interior_volumes(f.base),
            interior_probes(f.base),
            ferry_lights,
        );
        return Built { parts, base_y: f.base, length_m: length, depth_m: depth, bays: counts, triangles };
    }
}

/// Top of the Ferry Building clock shaft in world Y (`base_y + shaft_top`),
/// separating the four backlit 22-ft clock dials from the unlit white flagstaff
/// high above the dome.
pub fn dial_emissive_ceiling_y(base_y: f64) -> f64 {
    base_y + spec().tower.stages[0].top_m
}

/// Geometric pivot & right-handed orthonormal dial basis for one of the four Ferry Building clock
/// faces (`[0] West (+v)`, `[1] South (+u)`, `[2] East (-v)`, `[3] North (-u)`), matching the exact
/// deterministic face order of `ferry-building:clock-hands`.
///
/// For every face:
/// - `up == [0.0, 1.0, 0.0]` points to `12 o'clock`,
/// - `right` points to `3 o'clock` as seen from outside facing the clock dial,
/// - `normal` points outward from the tower face, with `right × up == +normal`.
///
/// Rotating clockwise by `theta` (`12 -> 3 -> 6 -> 9`) maps dial-plane offset `(x, y)` to
/// `(x * cos(theta) + y * sin(theta), -x * sin(theta) + y * cos(theta))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockFaceSpec {
    pub hub: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub normal: [f64; 3],
}

/// Exact world-space hub pivots and dial bases for all four Ferry Building clock faces at `base_y`
/// (`--ferry-architecture` dial height `PAV_V2_DIAL_Y_M = 37.15 m`).
pub fn clock_face_specs(base_y: f64) -> [ClockFaceSpec; 4] {
    let sp = spec();
    let ap = arcade_plan(base_y);
    let s = eo_data::groundscale::scale();
    let tc = ap.frame.local([sp.tower.centre_surveyed[0] * s, sp.tower.centre_surveyed[1] * s]);
    let h0 = sp.tower.stages[0].side_m / 2.0;
    let dial_y = PAV_V2_DIAL_Y_M;
    let hand_d = 0.343;
    let walls = [
        Wall::new([tc[0] - h0, tc[1] + h0], [tc[0] + h0, tc[1] + h0], [0.0, 1.0]),
        Wall::new([tc[0] + h0, tc[1] + h0], [tc[0] + h0, tc[1] - h0], [1.0, 0.0]),
        Wall::new([tc[0] + h0, tc[1] - h0], [tc[0] - h0, tc[1] - h0], [0.0, -1.0]),
        Wall::new([tc[0] - h0, tc[1] - h0], [tc[0] - h0, tc[1] + h0], [-1.0, 0.0]),
    ];
    std::array::from_fn(|i| {
        let w = walls[i];
        let cs = w.len * 0.5;
        let hu = w.a[0] + w.t[0] * cs + w.n[0] * hand_d;
        let hv = w.a[1] + w.t[1] * cs + w.n[1] * hand_d;
        ClockFaceSpec {
            hub: ap.frame.at(hu, hv, dial_y),
            right: ap.frame.dir(w.t[0], w.t[1], 0.0),
            up: [0.0, 1.0, 0.0],
            normal: ap.frame.dir(w.n[0], w.n[1], 0.0),
        }
    })
}

struct ArcadePlan {
    frame: Frame,
    length: f64,
    depth: f64,
    pu0: f64,
    pu1: f64,
    pitch: f64,
}

fn arcade_plan(base_y: f64) -> ArcadePlan {
    let sp = spec();
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_bay), sc(r.south_west));
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let mut n = [-u[1], u[0]];
    if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let frame = Frame { o: nw, u, n, base: base_y };
    let depth = -frame.local(nb)[1].min(frame.local(sb)[1]);
    let length = frame.local(sw)[0].max(frame.local(sb)[0]);
    let pav: Vec<[f64; 2]> = r.pavilion.iter().map(|p| frame.local(sc(*p))).collect();
    let (pu0, pu1) = (pav[0][0].min(pav[1][0]), pav[2][0].max(pav[3][0]));
    let raw_l = (r.south_west[0] - r.north_west[0]).hypot(r.south_west[1] - r.north_west[1]);
    let pitch = raw_l / sp.body.arches_per_frontage;
    ArcadePlan { frame, length, depth, pu0, pu1, pitch }
}

/// Pure-data `InteriorVolumeSpec` descriptors for the Ferry Building's three
/// ground-floor open sandstone arcade galleries (Plaza north wing, Plaza south
/// wing, and Bay-side gallery).
pub fn interior_volumes(base_y: f64) -> Vec<crate::lights::InteriorVolumeSpec> {
    let sp = spec();
    let inf = &sp.inferred;
    let ap = arcade_plan(base_y);
    let wall_t = inf.wall_m;
    let gallery = inf.gallery_depth_m;
    let ceil = inf.gallery_ceiling_m;
    let total_d = wall_t + gallery;
    let corner_pier = 2.2;
    let wings: [(&str, f64, f64, f64, [f32; 3]); 3] = [
        ("ferry_building_arcade_west_north", 0.0, ap.pu0, -total_d, [0.38, 0.34, 0.28]),
        ("ferry_building_arcade_west_south", ap.pu1, ap.length, -total_d, [0.38, 0.34, 0.28]),
        ("ferry_building_arcade_bay", 0.0, ap.length, -ap.depth, [0.32, 0.35, 0.38]),
    ];
    let mut out = Vec::with_capacity(3);
    for (id, u0, u1, v_start, bounce_rgb) in wings {
        let span = u1 - u0;
        let centres = bays(0.0, span, ap.pitch, corner_pier);
        if centres.is_empty() {
            continue;
        }
        let g0 = u0 + (centres[0] - inf.arcade_arch_width_m * 0.5 - 0.8).max(0.0);
        let g1 = u0 + (centres[centres.len() - 1] + inf.arcade_arch_width_m * 0.5 + 0.8).min(span);
        let width = g1 - g0;
        let depth = total_d;
        let origin_3 = ap.frame.at(g0, v_start, 0.0);
        let origin = [origin_3[0], origin_3[2]];
        let floor_y = base_y - 0.05;
        let ceil_y = base_y + ceil + 0.05;
        let (probe_box_min, probe_box_max) = crate::lights::oriented_aabb(
            origin,
            ap.frame.u,
            ap.frame.n,
            width,
            depth,
            floor_y,
            ceil_y,
        );
        let mid_3 = ap.frame.at(0.5 * (g0 + g1), v_start + depth * 0.5, 2.35);
        out.push(crate::lights::InteriorVolumeSpec {
            id: id.into(),
            origin,
            axis_u: ap.frame.u,
            axis_v: ap.frame.n,
            width,
            depth,
            floor_y,
            ceil_y,
            portal_fade_m: 1.4,
            seal_sun: 0.88,
            seal_sky: 0.72,
            ambient_bounce_rgb: bounce_rgb,
            ambient_irrad: 0.16,
            depth_haze_rgb: [0.55, 0.50, 0.44],
            depth_haze_density: 0.0025,
            micro_ao: true,
            probe_box_min,
            probe_box_max,
            probe_pos: mid_3,
            exposure_target: 0.0,
        });
    }
    out.extend(crate::ferry_interior::interior_volumes(base_y));
    out
}

/// Static local reflection cubemap probe anchors centered inside the Ferry
/// Building ground-floor open arcade galleries (plus 3 Great Nave probes when `--ferry-interior` is on).
pub fn interior_probes(base_y: f64) -> Vec<crate::lights::InteriorProbeSpec> {
    let mut out: Vec<crate::lights::InteriorProbeSpec> = interior_volumes(base_y)
        .into_iter()
        .filter(|v| !v.id.starts_with("ferry_building_nave_"))
        .map(|v| crate::lights::InteriorProbeSpec {
            id: v.id.clone(),
            pos: v.probe_pos,
            box_min: v.probe_box_min,
            box_max: v.probe_box_max,
            radius_m: 48.0,
            volume_id: Some(v.id),
        })
        .collect();
    out.extend(crate::ferry_interior::interior_probes(base_y));
    out
}

/// Recessed warm lantern downlights centered in the ceiling of every ground-floor
/// open arcade bay along the Ferry Building's plaza and bay fronts.
pub fn arcade_lights(base_y: f64) -> Vec<crate::LandmarkLight> {
    let sp = spec();
    let inf = &sp.inferred;
    let ap = arcade_plan(base_y);
    let wall_t = inf.wall_m;
    let gallery = inf.gallery_depth_m;
    let ceil = inf.gallery_ceiling_m;
    let corner_pier: f64 = 2.2;
    let colour = crate::lights::unit_luminance(0xffcf8c);
    let angle = 68.0_f64.to_radians();
    let candela = 420.0;
    let range = 11.5;

    let west_n = Wall::new([0.0, 0.0], [ap.pu0, 0.0], [0.0, 1.0]);
    let west_s = Wall::new([ap.pu1, 0.0], [ap.length, 0.0], [0.0, 1.0]);
    let bay = Wall::new([ap.length, -ap.depth], [0.0, -ap.depth], [0.0, -1.0]);

    let mut out = Vec::new();
    for (w, ends) in [(west_n, [true, false]), (west_s, [false, true]), (bay, [true, true])] {
        let pier0 = if ends[0] { corner_pier } else { 1.6 };
        let pier1 = if ends[1] { corner_pier } else { 1.6 };
        let centres = bays(0.0, w.len, ap.pitch, pier0.max(pier1));
        let d_mid = -(wall_t + gallery * 0.5);
        for s in centres {
            let u = w.a[0] + w.t[0] * s + w.n[0] * d_mid;
            let v = w.a[1] + w.t[1] * s + w.n[1] * d_mid;
            out.push(crate::lights::light(
                ap.frame.at(u, v, ceil - 0.18),
                ap.frame.at(u, v, 0.02),
                colour,
                candela,
                range,
                angle,
                0.40,
            ));
        }
    }
    out.extend(crate::ferry_interior::interior_day_lights(base_y));
    out
}

/// (`--ferry-architecture`, Sheet A-01) Warm interior vestibule ceiling downlights centered inside
/// the three grand central pavilion entrance portals (`PAV_V2_PITCH_M = 9.23 m`), warmly lighting
/// the left/center travertine vestibules and the wide-open Right-bay 1898 Grand Stone Staircase.
pub fn portal_lights(base_y: f64) -> Vec<crate::LandmarkLight> {
    if !crate::features::ferry_architecture() {
        return Vec::new();
    }
    let sp = spec();
    let ap = arcade_plan(base_y);
    let s = eo_data::groundscale::scale();
    let pav: Vec<[f64; 2]> = sp.record.pavilion.iter().map(|p| ap.frame.local([p[0] * s, p[1] * s])).collect();
    let pd = pav[1][1].max(pav[2][1]);
    let mid_pav = 0.5 * (ap.pu0 + ap.pu1);
    let pp = PAV_V2_PITCH_M;
    let colour = crate::lights::unit_luminance(0xffbd72);
    [mid_pav - pp, mid_pav, mid_pav + pp]
        .into_iter()
        .enumerate()
        .map(|(idx, cx)| {
            // Right bay (`idx == 2`) lights the visible Grand Stone Staircase rising straight back into the pavilion.
            let (v_off, y_pos, cd) = if idx == 2 { (2.6, 4.65, 1_450.0) } else { (1.9, 4.65, 1_150.0) };
            crate::lights::light(
                ap.frame.at(cx, pd - v_off, y_pos),
                ap.frame.at(cx, pd - v_off - if idx == 2 { 1.4 } else { 0.0 }, 0.02),
                colour,
                cd,
                16.0,
                78.0_f64.to_radians(),
                0.48,
            )
        })
        .collect()
}

/// (`--ferry-architecture`, Sheet A-01) Three warm `3500K` `covered_road = true` interior practical
/// lights illuminating the real 3D 2F Pavilion Gallery room behind the 3 transparent `pavilion-glass`
/// arched windows (`mid ± 9.23 m`, `v = pd - 3.6 m`, `y = 11.6 m`). Emits 0 lights when OFF.
pub fn pavilion_gallery_2f_lights(base_y: f64) -> Vec<crate::LandmarkLight> {
    if !crate::features::ferry_architecture() {
        return Vec::new();
    }
    let sp = spec();
    let ap = arcade_plan(base_y);
    let s = eo_data::groundscale::scale();
    let pav: Vec<[f64; 2]> = sp.record.pavilion.iter().map(|p| ap.frame.local([p[0] * s, p[1] * s])).collect();
    let pd = pav[1][1].max(pav[2][1]);
    let mid_pav = 0.5 * (ap.pu0 + ap.pu1);
    let pp = PAV_V2_PITCH_M;
    let warm_2900k = crate::lights::unit_luminance(0xffc074);
    [mid_pav - pp, mid_pav, mid_pav + pp]
        .into_iter()
        .map(|cx| {
            let mut l = crate::lights::light(
                ap.frame.at(cx, pd - 3.4, 11.8),
                ap.frame.at(cx, pd - 3.4, 5.55),
                warm_2900k,
                6_400.0,
                19.0,
                104.0_f64.to_radians(),
                0.58,
            );
            l.covered_road = true;
            l
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_spec_parses_and_cites_its_sources() {
        let s = spec();
        assert_eq!(s.record.id, format!("sf-building-{RECORD}"));
        for k in ["record", "osm-parts", "wikipedia", "noehill", "cdmg-191"] {
            assert!(s.sources.contains_key(k), "source {k}");
        }
        // 245 ft, the four 22 ft dials.
        assert!((s.tower.finial_top_m - 245.0 * 0.3048).abs() < 0.01);
        assert!((s.tower.clock.dial_diameter_m - 22.0 * 0.3048).abs() < 0.01);
        // the stages rise and narrow.
        for p in s.tower.stages.windows(2) {
            assert!(p[1].top_m > p[0].top_m && p[1].side_m < p[0].side_m);
        }
    }

    #[test]
    fn the_detail_pass_adds_to_the_first_and_names_its_scaled_ashlar() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_building_detail(false);
        let a = build(&|_, _| 3.0);
        crate::features::set_ferry_building_detail(true);
        let b = build(&|_, _| 3.0);
        assert!(b.triangles > a.triangles && b.triangles < 150_000, "{} -> {} triangles", a.triangles, b.triangles);
        let kit = |x: &Built| x.parts.iter().find(|p| p.key == "stone").and_then(|p| p.kit).unwrap();
        assert_eq!(kit(&a), "limestone-ashlar");
        assert_eq!(kit(&b), detail_stone_kit());
        // 0.6 m courses drawn from the scan's eleven over its 2 m tile.
        assert!((spec().detail.ashlar_scale() - 3.3).abs() < 1e-9);
        // the second pass's pieces stay on the building: nothing below its foot or over the flagstaff.
        let (lo, hi) = b.parts.iter().flat_map(|p| p.mesh.positions.chunks_exact(3).map(|v| v[1] as f64)).fold((f64::MAX, f64::MIN), |(l, h), y| (l.min(y), h.max(y)));
        assert!(lo > 3.0 - 6.0 && hi <= 3.0 + spec().tower.flagstaff_top_m + 1e-3, "{lo} .. {hi}");
    }

    /// The passes' switches are process-wide: the tests that flip them take turns.
    pub(crate) static PASSES: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn the_relief_pass_splits_the_glazing_into_lights_within_the_budget() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_building_detail(true);
        crate::features::set_ferry_building_relief(false);
        let a = build(&|_, _| 3.0);
        crate::features::set_ferry_building_relief(true);
        let b = build(&|_, _| 3.0);
        let part = |x: &Built, k: &str| x.parts.iter().find(|p| p.key == k).map(|p| (p.mesh.triangles(), p.rough)).unwrap();
        let (ga, gb) = (part(&a, "glass"), part(&b, "glass"));
        // a pane a light (the fanlights stay fans): more than twice the glazing's triangles; the glass a near-mirror.
        assert!(gb.0 > 2 * ga.0, "glass {} -> {} triangles", ga.0, gb.0);
        assert!((ga.1 - 0.08).abs() < 1e-9 && (gb.1 - spec().relief.glass_roughness).abs() < 1e-9);
        // the frames round the fanlights, and the budget.
        assert!(part(&b, "frame").0 > part(&a, "frame").0);
        assert!(b.triangles < 150_000, "{} triangles", b.triangles);
        // the cornices' occlusion darkens the wall under them past the second pass's dirt.
        let darkest = |x: &Built| x.parts.iter().find(|p| p.key == "stone").unwrap().mesh.colors.chunks_exact(3).map(|c| c[1] as f64).fold(f64::MAX, f64::min);
        assert!(darkest(&b) <= darkest(&a) + 1e-9);
    }

    #[test]
    fn bays_fill_the_frontage_evenly() {
        let c = bays(0.0, 100.0, 9.0, 2.0);
        assert_eq!(c.len(), 11);
        assert!((c[0] - (2.0 + 96.0 / 22.0)).abs() < 1e-9);
        assert!(bays(0.0, 3.0, 9.0, 2.0).is_empty());
    }

    #[test]
    fn arcade_volumes_probes_and_recessed_lights_align_with_the_galleries() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_interior(false);
        let base_y = 3.0;
        let vols = interior_volumes(base_y);
        let probes = interior_probes(base_y);
        let lights = arcade_lights(base_y);
        assert_eq!(vols.len(), 3);
        assert_eq!(probes.len(), 3);
        assert!(lights.len() >= 20, "expected recessed arcade lanterns across all bays, got {}", lights.len());
        for v in &vols {
            assert!(v.is_valid(), "invalid ferry volume: {v:?}");
            assert!(v.contains_world(v.probe_pos));
        }
        for p in &probes {
            assert!(p.is_valid(), "invalid ferry probe: {p:?}");
        }
        for l in &lights {
            assert!(vols.iter().any(|v| v.contains_world(l.pos)), "arcade lantern outside gallery volumes: {:?}", l.pos);
            assert!(l.intensity > 0.0 && l.pos[1] > l.base[1]);
        }
        assert!(dial_emissive_ceiling_y(base_y) > base_y + 35.0);
    }

    #[test]
    fn tower_sandstone_body_and_ribbon_of_light_apron_meet_spec() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_building_detail(true);
        crate::features::set_ferry_building_relief(true);

        // Simulate real Embarcadero seam from #98/#110 including the +1.22 m sidewalk L-step at u = 202.4
        // where sf-seg-2790 (v_edge = 15.53) meets sf-seg-269 (v_edge = 16.75), +0.32 m above level_at.
        let sp = spec();
        let s = eo_data::groundscale::scale();
        let nw = [sp.record.north_west[0] * s, sp.record.north_west[1] * s];
        let sw = [sp.record.south_west[0] * s, sp.record.south_west[1] * s];
        let nb = [sp.record.north_bay[0] * s, sp.record.north_bay[1] * s];
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut n = [-u[1], u[0]];
        if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        let local_uv = |x: f64, z: f64| -> (f64, f64) {
            let (dx, dz) = (x - nw[0], z - nw[1]);
            (dx * u[0] + dz * u[1], dx * n[0] + dz * n[1])
        };

        let level_y = 2.10;
        let street_y = 2.42;
        let step_u = 202.4 * s;
        let street_v_n = 15.53 * s;
        let street_v_s = 16.75 * s;
        let built = build_with(
            &|_, _| level_y,
            &|x, z| {
                let (lu, lv) = local_uv(x, z);
                let edge_v = if lu < step_u { street_v_n } else { street_v_s };
                (lv >= edge_v).then_some(street_y)
            },
            &|_, _| 2.0,
        );

        let find = |k: &str| built.parts.iter().find(|p| p.key == k).unwrap_or_else(|| panic!("missing part {k}"));
        let stone = find("stone");
        let tower = find("tower");
        let tower_trim = find("tower-trim");
        let shop = find("shop:glass");
        let floor = find("floor:concrete");
        let rib_conc = find("ribbon-concrete:concrete");
        let rib_glass = find("ribbon-glass:glass-block");

        // Complete semantic tagging audit: every part carries either a kit material or an explicit `:surface` tag.
        for p in &built.parts {
            assert!(
                p.kit.is_some() || p.key == "glass" || p.key.contains(':'),
                "part `{}` lacks kit material or explicit `:surface` semantic tag",
                p.key
            );
        }

        // Pin 1: the painted clock tower's kit, apart from the Colusa sandstone body.
        assert_eq!(tower.kit, Some(detail_tower_kit()));
        assert_eq!(tower_trim.kit, Some(tower_trim_kit()));
        assert!(tower.kit.unwrap().starts_with("painted-white"));
        // `--no-ferry-photo-frontage`: #94's slate-blue sandstone under an off-white tower.
        let (pst, ptw) = (sp.stone.prior_tint_linear, sp.tower_finish.prior_tint_linear);
        assert!(ptw[1] > pst[1] + 0.20, "prior: tower must be brighter than sandstone body");
        assert!(pst[2] > pst[1] && pst[1] > pst[0] && pst[2] / pst[1] >= 1.55, "prior: slate-blue sandstone {pst:?}");
        crate::features::set_ferry_photo_frontage(false);
        assert_eq!((sp.stone.tints().0, sp.tower_finish.tints().0), (pst, ptw));
        crate::features::set_ferry_photo_frontage(true);
        // Pin 2: the photo pass (commons-ferry-2024: sandstone and tower one warm beige). Both tints
        // lose blue against the prior, the sandstone the most (it was the bluest).
        let (st, tw) = (sp.stone.tints().0, sp.tower_finish.tints().0);
        assert_eq!((st, tw), (sp.stone.tint_linear, sp.tower_finish.tint_linear));
        let rg = |c: [f64; 3]| c[0] / c[1];
        let bg = |c: [f64; 3]| c[2] / c[1];
        assert!(rg(st) > rg(pst) && bg(st) < bg(pst) && bg(tw) < bg(ptw), "photo tints must be less blue than the prior: {st:?} {tw:?}");
        assert!(bg(pst) - bg(st) > bg(ptw) - bg(tw), "the sandstone moves the furthest from blue");
        // ... and the albedo they make with their kit's bake (eo-render scales a natural scan to the
        // bake's mean, a painted one to its luminance) is a stone's: red over green over blue, never
        // the olive a greener fit to the play look's warm sun gives in shade.
        let kits: serde_json::Value = serde_json::from_str(include_str!("../../eo-assets/data/kit-material-specs.json")).unwrap();
        let bake = |kit: &str| -> [f64; 3] {
            let hex = kits["specs"][kit]["p"]["color"].as_str().unwrap_or_else(|| panic!("kit `{kit}` has no bake colour"));
            let lin = |i: usize| {
                let c = u8::from_str_radix(&hex[1 + 2 * i..3 + 2 * i], 16).unwrap() as f64 / 255.0;
                if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
            };
            [lin(0), lin(1), lin(2)]
        };
        for (what, kit, tint) in [("sandstone", sp.stone.kit.as_str(), st), ("tower", sp.tower_finish.kit.as_str(), tw)] {
            let b = bake(kit);
            let a = [tint[0] * b[0], tint[1] * b[1], tint[2] * b[2]];
            assert!(a[0] >= a[1] - 1e-3 && a[1] > a[2], "{what} albedo {a:?} is not a stone's (r >= g > b)");
        }
        assert!(sp.detail.ashlar_contrast <= 0.30, "ashlar contrast too coarse: {}", sp.detail.ashlar_contrast);
        assert!(shop.mesh.triangles() > 500, "expected subdivided warm shopfront panes, got {}", shop.mesh.triangles());
        // Verify stone stays on main body/pavilion and tower reaches the top stage (64.5 m).
        let max_y = |p: &Part| p.mesh.positions.chunks_exact(3).map(|v| v[1] as f64).fold(f64::MIN, f64::max);
        assert!(max_y(stone) <= level_y + sp.inferred.pavilion_parapet_top_m + 0.05);
        assert!(max_y(tower) >= level_y + sp.tower.stages.last().unwrap().top_m - 1.0);

        // Pin 3: Ribbon of Light — two wettable cool-grey 4K CC0 concrete flanking bands (`footway: true`)
        // framing a single recessed central strip of 0.30 m translucent green-slate glass-block pavers.
        assert!(rib_conc.footway && rib_conc.kit.is_none());
        assert!(!rib_glass.footway && rib_glass.kit.is_none() && rib_glass.rough <= 0.25);
        assert!(rib_conc.mesh.triangles() >= 800, "ribbon concrete tris: {}", rib_conc.mesh.triangles());
        assert!(rib_glass.mesh.triangles() >= 2500, "ribbon glass-block tris: {}", rib_glass.mesh.triangles());

        // Check floor vertices spanning the south-wing cafe patio band (v = 0.0..5.0 m) stay dead flush at level_y,
        // outer edge vertices meet street_y flush, and the +1.22 m L-step at u = 202.4 is sealed watertight!
        let mut cafe_hits = 0usize;
        let mut edge_hits = 0usize;
        let mut step_sealed_hits = 0usize;
        for v in floor.mesh.positions.chunks_exact(3) {
            let (lu, lv) = local_uv(v[0] as f64, v[2] as f64);
            let y = v[1] as f64;
            if (123.5..=198.0).contains(&lu) && (0.0..=5.05).contains(&lv) {
                if lv > 0.05 || (y - level_y).abs() < 0.01 {
                    assert!((y - level_y).abs() < 0.01, "cafe patio apron at u={lu:.1} v={lv:.2} y={y:.4} != {level_y}");
                    cafe_hits += 1;
                }
            }
            if (10.0..=195.0).contains(&lu) && (lv - street_v_n).abs() < 0.05 {
                assert!((y - street_y).abs() < 0.015, "outer seam at u={lu:.1} v={lv:.2} y={y:.4} != {street_y}");
                edge_hits += 1;
            }
            if (lu - step_u).abs() <= 0.06 && lv >= street_v_s + 0.05 {
                step_sealed_hits += 1;
            }
        }
        assert!(cafe_hits > 100 && edge_hits > 50, "cafe_hits={cafe_hits} edge_hits={edge_hits}");
        assert!(step_sealed_hits >= 2, "expected adaptive bisection + watertight tuck covering u={step_u:.2} L-step corner, got {step_sealed_hits}");

        // Check BOTH F::Floor and F::RibbonConcrete stay neutral-cool & above 0.576 luma (never trip cc0_p_plaza).
        for (label, part) in [("floor", floor), ("ribbon-concrete", rib_conc)] {
            for c in part.mesh.colors.chunks_exact(3) {
                let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                assert!(luma > 0.59, "{label} luma too dark (risks cobblestone plaza misclass): {luma}");
                assert!(c[0] <= c[2] + 0.01, "{label} too warm (risks concrete-paver plaza misclass): {c:?}");
            }
        }

        // Check overall landmark triangle budget stays well under 150k.
        assert!(built.triangles < 150_000, "triangles {} exceeded budget", built.triangles);
        eprintln!(
            "ferry-building parts: total={} tris (stone={}, tower={}, tower-trim={}, shop={}, floor={}, ribbon-concrete={}, ribbon-glass={})",
            built.triangles,
            stone.mesh.triangles(),
            tower.mesh.triangles(),
            tower_trim.mesh.triangles(),
            shop.mesh.triangles(),
            floor.mesh.triangles(),
            rib_conc.mesh.triangles(),
            rib_glass.mesh.triangles(),
        );
    }

    #[test]
    fn forecourt_clips_against_sidewalk_and_welds_boundary_elevation() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        let sp = spec();
        let s = eo_data::groundscale::scale();
        let nw = [sp.record.north_west[0] * s, sp.record.north_west[1] * s];
        let sw = [sp.record.south_west[0] * s, sp.record.south_west[1] * s];
        let nb = [sp.record.north_bay[0] * s, sp.record.north_bay[1] * s];
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut n = [-u[1], u[0]];
        if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        // Put a sidewalk starting 20.3 m out in front of the plaza facade (non-aligned with 1 m grid),
        // at elevation 3.12 m vs plaza base datum 3.00 m.
        let edge_v = 20.3;
        let walk_y = 3.12;
        let base_y = 3.00;
        let v_of = |x: f64, z: f64| (x - nw[0]) * n[0] + (z - nw[1]) * n[1];
        let paved_hard_at = |x: f64, z: f64| -> Option<f64> {
            if v_of(x, z) > edge_v { Some(walk_y) } else { None }
        };
        let p_a = [nw[0] - u[0] * 100.0 + n[0] * edge_v, nw[1] - u[1] * 100.0 + n[1] * edge_v];
        let p_b = [sw[0] + u[0] * 100.0 + n[0] * edge_v, sw[1] + u[1] * 100.0 + n[1] * edge_v];

        // The real-world joint: CBC 11B-303.2 lets a walking surface change level by up to 1/4 in
        // with no bevel; the apron may tuck under the walk but never stand above it.
        let lip_max = eo_data::CaStandards::bundled().unwrap().metric("level-change-vertical-max").unwrap();
        // The apron's binary search finds the walk's edge to 0.25 m / 2^5.
        let search_m = 0.25 / 32.0;
        let stitched_floor = || {
            let b = build_stitched(&|_, _| base_y, &paved_hard_at, Some(&|_, _, _, _| vec![(p_a, p_b)]), &|_, _| 2.0);
            b.parts.into_iter().find(|p| p.key == "floor:concrete").expect("floor part (`floor:concrete` since #94)")
        };
        let seam_ys = |floor: &Part| -> Vec<f64> {
            let mut ys = vec![];
            for v in floor.mesh.positions.chunks_exact(3) {
                let (vx, vy, vz) = (v[0] as f64, v[1] as f64, v[2] as f64);
                let dist_v = v_of(vx, vz);
                // Frozen mesh stores f32 positions (~0.24 mm ULP at x ~ 2300 m).
                assert!(dist_v <= edge_v + 5e-4, "clipped forecourt vertex extended past sidewalk edge: v={dist_v} > {edge_v}");
                if (dist_v - edge_v).abs() < 1e-3 {
                    ys.push(vy);
                }
            }
            assert!(!ys.is_empty(), "expected clipped forecourt vertices on the sidewalk edge");
            ys
        };
        // the photo pass (default): the clipped apron meets the walk flush.
        for vy in seam_ys(&stitched_floor()) {
            assert!(vy <= walk_y + 1e-4, "forecourt seam stands above the walk: {vy:.4} > {walk_y}");
            assert!(walk_y - vy <= lip_max, "forecourt seam {:.4} m under the walk, past CBC 11B-303.2's {lip_max} m", walk_y - vy);
        }
        // `--no-ferry-photo-frontage`: the 10 mm drop, as before.
        crate::features::set_ferry_photo_frontage(false);
        let prior = seam_ys(&stitched_floor());
        crate::features::set_ferry_photo_frontage(true);
        for vy in prior {
            assert!((vy - (walk_y - APRON_SEAM_DROP_PRIOR_CLIPPED_M)).abs() < 1e-3, "prior seam welded at {:.3}, got {vy:.3}", walk_y - APRON_SEAM_DROP_PRIOR_CLIPPED_M);
        }

        // Without clip segments (`build_with`) the apron runs to the edge its search found and its
        // tuck strip runs on under the walk (#94): past the edge, every vertex is under the walk
        // surface and within the tuck's reach; at the edge, the joint is flush.
        let unclipped = build_with(&|_, _| base_y, &paved_hard_at, &|_, _| 2.0);
        let floor2 = unclipped.parts.iter().find(|p| p.key == "floor:concrete").expect("floor part (`floor:concrete` since #94)");
        let mut tucked = 0;
        for v in floor2.mesh.positions.chunks_exact(3) {
            let (vy, dist_v) = (v[1] as f64, v_of(v[0] as f64, v[2] as f64));
            if dist_v > edge_v + 5e-4 {
                tucked += 1;
                assert!(dist_v <= edge_v + search_m + APRON_TUCK_M + 5e-4, "unclipped forecourt vertex past the tuck: v={dist_v} > {edge_v} + {APRON_TUCK_M}");
                assert!(vy < walk_y, "unclipped forecourt vertex past the edge stands at or above the walk: {vy:.4} >= {walk_y}");
                if dist_v <= edge_v + search_m + 5e-4 {
                    assert!(walk_y - vy <= lip_max, "unclipped seam {:.4} m under the walk, past CBC 11B-303.2's {lip_max} m", walk_y - vy);
                }
            }
        }
        assert!(tucked > 0, "expected the tuck strip under the walk");
    }

    #[test]
    fn ferry_architecture_v2_adds_tracery_sign_mezzanine_and_kills_cleanly() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_building_detail(true);
        crate::features::set_ferry_building_relief(true);
        crate::features::set_ferry_architecture(false);
        let base_a = build(&|_, _| 3.0);
        assert!(base_a.parts.iter().all(|p| p.key != "sash"), "baseline must omit sash");

        crate::features::set_ferry_architecture(true);
        let arch = build(&|_, _| 3.0);
        let arch_portal_lights = portal_lights(3.0);
        let arch_2f_lights = pavilion_gallery_2f_lights(3.0);
        crate::features::set_ferry_architecture(false);
        let base_b = build(&|_, _| 3.0);
        assert!(portal_lights(3.0).is_empty(), "baseline must emit zero central portal lights");
        assert!(pavilion_gallery_2f_lights(3.0).is_empty(), "baseline must emit zero 2F pavilion gallery lights");
        assert_eq!(arch_portal_lights.len(), 3, "expected 3 central pavilion vestibule downlights");
        assert_eq!(arch_2f_lights.len(), 3, "expected 3 warm 3500K 2F pavilion gallery lights");
        assert!(arch_2f_lights.iter().all(|l| l.covered_road));

        assert_eq!(base_a.triangles, base_b.triangles, "kill switch must restore exact baseline triangles");
        assert_eq!(base_a.parts.iter().find(|p| p.key == "stone").unwrap().kit, Some(detail_stone_kit()));
        assert!(base_a.parts.iter().find(|p| p.key == "floor:concrete").unwrap().mesh.tags.is_none());
        assert!(base_a.parts.iter().all(|p| p.key != "bay-metal"), "baseline must omit bay-metal");
        assert!(base_a.parts.iter().all(|p| p.key != "neon:emissive-glass"), "baseline must omit neon:emissive-glass");
        assert!(base_a.parts.iter().all(|p| p.key != "pavilion-glass:clear-glass"), "baseline must omit pavilion-glass:clear-glass");
        assert!(base_a.parts.iter().all(|p| p.key != "cornice-cove:emissive-glass"), "baseline must omit cornice-cove:emissive-glass");
        assert!(base_a.parts.iter().all(|p| p.key != "clock-hands"), "baseline must omit clock-hands");

        let sash = arch.parts.iter().find(|p| p.key == "sash").expect("sash part present with --ferry-architecture");
        assert_eq!(sash.kit, Some("painted-white"));
        assert!(sash.mesh.triangles() > 2_500, "expected west diamond tracery + flagpoles in sash, got {}", sash.mesh.triangles());
        let stone_v2 = arch.parts.iter().find(|p| p.key == "stone").unwrap();
        assert_eq!(stone_v2.kit, Some(arch_v2_stone_kit()));
        let stone_v2_top = stone_v2.mesh.positions.chunks_exact(3).map(|v| v[1] as f64).fold(f64::MIN, f64::max);
        assert!(
            (stone_v2_top - (3.0 + PAV_V2_PARAPET_TOP_M)).abs() <= 0.35,
            "Sheet A-01 pavilion stone must top cleanly at 17.90 m parapet, got rel_y={:.2}",
            stone_v2_top - 3.0
        );
        let pav_glass = arch.parts.iter().find(|p| p.key == "pavilion-glass:clear-glass").expect("pavilion-glass:clear-glass present");
        assert!(pav_glass.kit.is_none() && !pav_glass.cast && pav_glass.mesh.triangles() >= 48, "expected 3 transparent 2F pavilion arches, got {}", pav_glass.mesh.triangles());
        let cove = arch.parts.iter().find(|p| p.key == "cornice-cove:emissive-glass").expect("cornice-cove:emissive-glass present");
        assert!(cove.kit.is_none() && !cove.cast && cove.mesh.triangles() >= 60, "expected continuous cornice cove LED + 6 resault steps, got {}", cove.mesh.triangles());
        assert!(cove.mesh.min_y >= 3.0 + 15.65 && cove.mesh.max_y <= 3.0 + 15.95, "cornice cove Y bounds {:.2}..{:.2}", cove.mesh.min_y - 3.0, cove.mesh.max_y - 3.0);
        let bay_metal = arch.parts.iter().find(|p| p.key == "bay-metal").expect("bay-metal part present with --ferry-architecture");
        assert_eq!(bay_metal.kit, Some("painted-steel-light"));
        assert!(bay_metal.mesh.triangles() > 2_000, "expected bayward seafoam-sage metal spandrel & lunette tracery, got {}", bay_metal.mesh.triangles());
        let neon = arch.parts.iter().find(|p| p.key == "neon:emissive-glass").expect("neon:emissive-glass part present with --ferry-architecture");
        assert!(neon.kit.is_none() && !neon.cast && neon.mesh.triangles() > 1_000, "expected two-sided rooftop crimson neon tubes, got {}", neon.mesh.triangles());
        assert!(
            neon.mesh.min_y >= 3.0 + 21.20 && neon.mesh.max_y <= 3.0 + 24.05,
            "Sheet A-02 rooftop neon must sit at 21.40..23.85 m on east roof slope, got {:.2}..{:.2}",
            neon.mesh.min_y - 3.0,
            neon.mesh.max_y - 3.0
        );
        let clock_hands = arch.parts.iter().find(|p| p.key == "clock-hands").expect("clock-hands part present with --ferry-architecture");
        assert_eq!(clock_hands.kit, Some("painted-steel"));
        assert!(clock_hands.cast && !clock_hands.footway);
        assert_eq!(clock_hands.mesh.vertices(), 192, "expected 8 clock hands * 24 vertices = 192 vertices");
        assert_eq!(clock_hands.mesh.triangles(), 96, "expected 8 clock hands * 12 triangles = 96 triangles");
        for p in &arch.parts {
            assert!(p.kit.is_some() || p.key == "glass" || p.key.contains(':'), "part `{}` lacks semantic/kit tag", p.key);
            for n in p.mesh.normals.chunks_exact(3) {
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!((l - 1.0).abs() < 1e-3, "arch_v2 {}: normal length {l}", p.key);
            }
            for tri in p.mesh.indices.chunks_exact(3) {
                let pt = |idx: u32| -> V3 {
                    let k = 3 * idx as usize;
                    [f64::from(p.mesh.positions[k]), f64::from(p.mesh.positions[k + 1]), f64::from(p.mesh.positions[k + 2])]
                };
                let vn = |idx: u32| -> V3 {
                    let k = 3 * idx as usize;
                    [f64::from(p.mesh.normals[k]), f64::from(p.mesh.normals[k + 1]), f64::from(p.mesh.normals[k + 2])]
                };
                let (a, bb, c) = (pt(tri[0]), pt(tri[1]), pt(tri[2]));
                let gn = cross(sub(bb, a), sub(c, a));
                let gl = (gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]).sqrt();
                if gl < 1e-10 {
                    continue;
                }
                let avg_n = [
                    vn(tri[0])[0] + vn(tri[1])[0] + vn(tri[2])[0],
                    vn(tri[0])[1] + vn(tri[1])[1] + vn(tri[2])[1],
                    vn(tri[0])[2] + vn(tri[1])[2] + vn(tri[2])[2],
                ];
                assert!(dot(gn, avg_n) >= 0.0, "arch_v2 {}: inside-out triangle detected", p.key);
            }
        }
        let (lo, hi) = arch.parts.iter().flat_map(|p| p.mesh.positions.chunks_exact(3).map(|v| v[1] as f64)).fold((f64::MAX, f64::MIN), |(l, h), y| (l.min(y), h.max(y)));
        assert!(lo > 3.0 - 6.0 && hi <= 3.0 + spec().tower.flagstaff_top_m + 1e-3, "bounds {lo}..{hi}");
        assert!(arch.triangles < 150_000, "ferry_architecture triangles {} exceeded 150k budget", arch.triangles);
        // Also verify with forecourt included stays strictly under the 150k ceiling and carries valid SF concrete scoring tags.
        crate::features::set_ferry_architecture(true);
        let arch_fc = build_with(&|_, _| 2.5, &|_, _| None, &|_, _| 2.0);
        crate::features::set_ferry_architecture(false);
        assert!(arch_fc.triangles < 150_000, "ferry_architecture + forecourt triangles {} exceeded 150k budget", arch_fc.triangles);
        let floor_fc = arch_fc.parts.iter().find(|p| p.key == "floor:concrete").expect("floor:concrete part");
        let tags = floor_fc.mesh.tags.as_ref().expect("floor:concrete must carry SF scoring kd tags under --ferry-architecture");
        assert_eq!(tags.len(), floor_fc.mesh.vertices());
        assert!(tags.iter().all(|&t| (18..=124).contains(&t)), "unexpected floor kd tag range");
        let rib_fc = arch_fc.parts.iter().find(|p| p.key == "ribbon-concrete:concrete").expect("ribbon-concrete:concrete part");
        let rtags = rib_fc.mesh.tags.as_ref().expect("ribbon-concrete:concrete must carry orthogonal SF scoring tags under --ferry-architecture");
        assert_eq!(rtags.len(), rib_fc.mesh.vertices());
        assert!(rtags.iter().all(|&t| (18..=124).contains(&t)), "unexpected ribbon kd tag range");
        assert!(base_a.parts.iter().find(|p| p.key == "ribbon-concrete:concrete").is_none_or(|p| p.mesh.tags.is_none()));
        eprintln!(
            "ferry-architecture-v2: baseline={} tris, v2={} tris, v2+forecourt={} tris (sash={} tris, bay-metal={} tris)",
            base_a.triangles,
            arch.triangles,
            arch_fc.triangles,
            sash.mesh.triangles(),
            bay_metal.mesh.triangles(),
        );
    }

    #[test]
    fn ferry_interior_opens_portals_unblocks_skylight_and_restores_exact_baseline_when_off() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_building_detail(true);
        crate::features::set_ferry_building_relief(true);
        crate::features::set_ferry_architecture(true);
        crate::features::set_ferry_interior(false);

        let off_a = build(&|_, _| 2.4);
        let vols_off = interior_volumes(2.4);
        let probes_off = interior_probes(2.4);
        let lights_off = arcade_lights(2.4);

        crate::features::set_ferry_interior(true);
        let on = build(&|_, _| 2.4);
        let vols_on = interior_volumes(2.4);
        let probes_on = interior_probes(2.4);
        let lights_on = arcade_lights(2.4);

        crate::features::set_ferry_interior(false);
        crate::features::set_ferry_architecture(false);
        let off_b = build(&|_, _| 2.4);
        let _ = off_b;
        crate::features::set_ferry_architecture(true);
        let off_c = build(&|_, _| 2.4);
        crate::features::set_ferry_architecture(false);

        assert_eq!(off_a.triangles, off_c.triangles, "turning ferry_interior off must restore exact exterior triangles");
        fn find_part<'a>(x: &'a Built, k: &str) -> &'a Part {
            x.parts.iter().find(|p| p.key == k).unwrap_or_else(|| panic!("missing part {k}"))
        }
        assert!(find_part(&off_a, "skylight:glass").cast, "baseline skylight keeps cast=true");
        assert!(!find_part(&on, "skylight:glass").cast, "ferry_interior skylight must disable shadow casting for sun shafts");
        assert!(
            find_part(&on, "shop:glass").mesh.triangles() < find_part(&off_a, "shop:glass").mesh.triangles(),
            "opening 3 west + 3 east portals must remove dead-end shop:glass panes"
        );
        assert_eq!(vols_off.len(), 3);
        assert_eq!(vols_on.len(), 6);
        assert_eq!(probes_off.len(), 3);
        assert_eq!(probes_on.len(), 6);
        let expected_int_lights = crate::ferry_interior::interior_day_lights(2.4).len();
        crate::features::set_ferry_interior(true);
        let expected_int_lights_on = crate::ferry_interior::interior_day_lights(2.4).len();
        crate::features::set_ferry_interior(false);
        assert_eq!(expected_int_lights, 0);
        assert!(expected_int_lights_on >= 38 && expected_int_lights_on <= crate::ferry_interior::MAX_LIGHTS);
        assert_eq!(lights_on.len(), lights_off.len() + expected_int_lights_on);
    }

    #[test]
    fn clock_face_specs_and_clock_hands_match_clockwise_twelve_oclock_contract() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        let base_y = 2.4;
        crate::features::set_ferry_building_detail(true);
        crate::features::set_ferry_building_relief(true);
        crate::features::set_ferry_architecture(true);
        let built = build(&|_, _| base_y);
        let specs = clock_face_specs(base_y);
        crate::features::set_ferry_architecture(false);

        let hands = built.parts.iter().find(|p| p.key == "clock-hands").expect("clock-hands part");
        assert_eq!(hands.mesh.vertices(), 192);
        assert_eq!(hands.mesh.triangles(), 96);

        let sp = spec();
        let hr_len = sp.tower.clock.hour_hand_m;
        let min_len = sp.tower.clock.minute_hand_m.min(sp.tower.clock.dial_diameter_m * 0.5 - 0.15);

        for (fi, spec) in specs.iter().enumerate() {
            // Orthonormal right-handed basis: `right × up == +normal`, `up == [0, 1, 0]`,
            // and viewing from outside (`gaze = -normal`), viewer's right (`3 o'clock`) = `gaze × up == right`.
            assert_eq!(spec.up, [0.0, 1.0, 0.0]);
            let lr = (spec.right[0].powi(2) + spec.right[1].powi(2) + spec.right[2].powi(2)).sqrt();
            let ln = (spec.normal[0].powi(2) + spec.normal[1].powi(2) + spec.normal[2].powi(2)).sqrt();
            assert!((lr - 1.0).abs() < 1e-9 && (ln - 1.0).abs() < 1e-9);
            assert!(dot(spec.right, spec.up).abs() < 1e-9);
            assert!(dot(spec.right, spec.normal).abs() < 1e-9);
            assert!(dot(spec.up, spec.normal).abs() < 1e-9);
            let rxu = cross(spec.right, spec.up);
            assert!((dot(rxu, spec.normal) - 1.0).abs() < 1e-9, "face {fi}: right x up must equal +normal");
            let gaze = [-spec.normal[0], -spec.normal[1], -spec.normal[2]];
            let viewer_right = cross(gaze, spec.up);
            assert!((dot(viewer_right, spec.right) - 1.0).abs() < 1e-9, "face {fi}: right must point to 3 o'clock");

            // Check clockwise 12 -> 3 -> 6 -> 9 rotation math for (x=0, y=1) at 12:00:
            for (theta, want) in [
                (0.0_f64, spec.up),
                (PI * 0.5, spec.right),
                (PI, [0.0, -1.0, 0.0]),
                (PI * 1.5, [-spec.right[0], -spec.right[1], -spec.right[2]]),
            ] {
                let (rx, ry) = (theta.sin(), theta.cos());
                let dir = [
                    spec.right[0] * rx + spec.up[0] * ry,
                    spec.right[1] * rx + spec.up[1] * ry,
                    spec.right[2] * rx + spec.up[2] * ry,
                ];
                assert!((dot(dir, want) - 1.0).abs() < 1e-9, "face {fi}: clockwise theta={theta:.2} mismatch");
            }

            // Verify both hour (slot 0) and minute (slot 1) hands in deterministic order `[face0_h, face0_m, ...]`
            // lie cleanly at exact `12:00` centered on `spec.hub` with exact 24 vertices each.
            for (slot, want_len) in [(0usize, hr_len), (1usize, min_len)] {
                let v_start = (fi * 2 + slot) * 24;
                let mut min_u = f64::INFINITY;
                let mut max_u = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                let mut max_abs_n = 0.0_f64;
                for vi in v_start..(v_start + 24) {
                    let p = [
                        f64::from(hands.mesh.positions[3 * vi]),
                        f64::from(hands.mesh.positions[3 * vi + 1]),
                        f64::from(hands.mesh.positions[3 * vi + 2]),
                    ];
                    let rel = sub(p, spec.hub);
                    let ru = dot(rel, spec.right);
                    let ry = dot(rel, spec.up);
                    let rn = dot(rel, spec.normal);
                    min_u = min_u.min(ru);
                    max_u = max_u.max(ru);
                    min_y = min_y.min(ry);
                    max_y = max_y.max(ry);
                    max_abs_n = max_abs_n.max(rn.abs());
                }
                assert!((min_u + max_u).abs() < 1e-3, "face {fi} slot {slot}: hand not centered at 12:00 ({min_u:.3}..{max_u:.3})");
                assert!((max_y - want_len).abs() < 1e-3, "face {fi} slot {slot}: tip {max_y:.3} != {want_len:.3}");
                assert!(min_y < -0.35 && min_y > -0.60, "face {fi} slot {slot}: tail {min_y:.3}");
                assert!(max_abs_n < 0.08, "face {fi} slot {slot}: depth offset {max_abs_n:.3} too large");
            }
        }
    }
}
