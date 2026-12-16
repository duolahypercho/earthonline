//! The street's physically based surface pass (`--street-pbr`, off by
//! default; street_pbr.wgsl). Every term sits behind `SF_STREET_PBR`
//! (look::ShaderFeatures::street_pbr): without the switch the code is
//! compiled out and the frame is the one before it.
//!
//! What it draws, on the street surface the earlier stages compose
//! (draw.wgsl `street_surface`, the CC0 scans, the weathering):
//!
//!  * the carriageway at a weathered asphalt's albedo, one world-anchored
//!    macro field across every lane (no tone step at the crown), wheel paths
//!    polished smoother and lighter, an oil-drip band down each lane's middle,
//!    the patch quilt in the road's own frame with sealed saw cuts and a lip,
//!    the cracks' sealant as bitumen (black, glossy, a few millimetres proud)
//!    and open cracks occluding their floor;
//!  * the gutter pan as poured concrete with its cold joint to the asphalt and
//!    the silt of its flow line;
//!  * kerbs with a rounded arris, chipped in pieces, and the concave
//!    corner's occlusion at the flow line;
//!  * markings worn through to the road in the asphalt's own texture, the
//!    road's cracks and sealant running on through them;
//!  * scored walks whose slabs settle each at its own small tilt, with dark
//!    recessed joints, a few cracked slabs and broken corners;
//!  * the plazas' paving from its scan, stochastically tiled (the random
//!    setts: no repeat, no rails), parallax-occlusion mapped near the eye and
//!    self-shadowed toward the sun (a march over the height near, the
//!    relief's mean masking far), crowns polished along the foot traffic,
//!    at the measured albedo of its material;
//!  * in the wet: the asphalt soaked to the film's tone, water standing where
//!    the relief (ruts, birdbaths, the gutter's flow line) is deeper than
//!    what has drained, the markings wet and glossy.
//!
//! Street dimensions come from the California street standards table
//! (`eo_data::standards`): the lane, parking lane and design vehicle widths,
//! the kerb height and the scoring pitch. The rest are material values with
//! their sources below, or shading choices named as such.

/// Weathered asphalt pavement's solar reflectance: LBNL Heat Island Group
/// (Cool Pavements) gives fresh asphalt 0.04-0.06 and weathered asphalt
/// about 0.10-0.18; the street draws the middle of the weathered band.
pub const ASPHALT_ALBEDO: f64 = 0.14;
/// Aged Portland-cement concrete (the gutter pan): ACPA / LBNL measure new
/// grey concrete 0.35-0.40, weathering and traffic soil it to 0.20-0.30;
/// a gutter holds the street's silt, so the low end.
pub const GUTTER_ALBEDO: f64 = 0.21;
/// Perceptual roughness of oxidised asphalt binder over its aggregate
/// (a matte, open texture), and of wheel paths whose aggregate tops the
/// traffic has polished (still matte at normal incidence, a broad sheen
/// toward a low sun).
pub const ASPHALT_ROUGH: f64 = 0.82;
pub const ASPHALT_ROUGH_POLISHED: f64 = 0.52;
/// (`--matte-wheel-paths`, look::MATTE_WHEEL_PATHS) the wheel paths' polish
/// as drawn with it (a shading choice, matched to a photograph): at 0.52
/// the paths in a building's shade reflected the bright sky down the street
/// as sky-blue bands from the eye's feet to the far end (Mission at 3rd,
/// noon); a photograph of that street from the same corner (Wikimedia
/// Commons, CC0, 2011) shows the near carriageway matte and the polish only
/// as a faint sheen far down the road toward grazing, which 0.68 keeps.
pub const ASPHALT_ROUGH_POLISHED_MATTE: f64 = 0.68;
/// The share of the design vehicle's width between its wheel paths' centres
/// (a shading choice: a car's or bus's tyres run inside its body).
pub const TRACK_SHARE: f64 = 0.7;
/// The rounded arris of a kerb as a share of the kerb height (a shading
/// choice: a tooled, worn edge of a few centimetres).
pub const ARRIS_SHARE: f64 = 0.17;
/// How much further down the face a broken-out piece of the arris reaches
/// than the rounded edge (a multiple of its radius: chips of a few
/// centimetres; a shading choice from the look of SF kerbs).
pub const ARRIS_BREAK: f64 = 2.2;
/// A scored slab's settlement tilt (radians, one standard deviation-ish
/// either way), and the share of heaved slabs (a shading choice from the
/// look of SF walks: most within a degree, a few lifted by roots).
pub const SLAB_TILT_RAD: f64 = 0.012;
pub const SLAB_HEAVE_SHARE: f64 = 0.06;
/// The share of slabs with a crack across them, and with a broken corner.
pub const SLAB_CRACK_SHARE: f64 = 0.16;
pub const SLAB_CORNER_SHARE: f64 = 0.07;
/// Each slab its own pour: the batches' tone spread (+- this share), the
/// share of slabs replaced since (a newer, paler paste: new grey concrete's
/// 0.35-0.40 against an aged walk's ~0.30, ACPA / LBNL, so x1.2), and the
/// share darkened by spills (shading choices from the look of SF walks).
pub const SLAB_TONE: f64 = 0.07;
pub const SLAB_NEW_SHARE: f64 = 0.06;
pub const SLAB_NEW_TONE: f64 = 1.2;
pub const SLAB_STAINED_SHARE: f64 = 0.05;

// ---- `--slab-pours` (SU3/SU4; street_pbr.wgsl `sp_pour_tone`) -----------------------------
// Each walk slab's tone measured from photographs instead of the shading choices above.
// Source: engine-loop rounds/r2/surfaces/measure-slab-model.json, from per-slab median
// linear luminance (tools/patch_stats.py) on two Commons photographs of SF walks:
// R2 "Sunset District homes, October 2025" (CC0, overcast, frontal; 26 slabs) and
// B "Mission and 30th, 2026" (street-colour-check, sunlit; 11 slabs). n = 37: small.
// The structure: SF property owners repair the walk in front of their own lot (SF Public
// Works Code s. 706; sfpublicworks.org "Your responsibility for the sidewalk"), so the walk
// is poured in runs one lot long; the city's historical lot is 25-30 ft wide (SF Planning,
// Guidelines for Ground Floor Residential Design), and the run is 25 ft.

/// The pooled slab tones over their mean, at the 0, 1/8 .. 8/8 quantiles (R2 + B, each
/// photo normalised to its own median first): a run's tone and an odd slab's are drawn here.
pub const SLAB_POUR_Q: [f64; 9] = [0.546, 0.661, 0.726, 0.876, 1.005, 1.104, 1.23, 1.375, 1.49];
/// The share of slabs poured apart from their run (tone off the run's median by over 1.25x
/// either way: 6 of 26 slabs in R2's three runs).
pub const SLAB_POUR_PATCH_SHARE: f64 = 0.231;
/// The spread of slabs within one run (coefficient of variation: R2's right run 0.147 over
/// 8 slabs, its third 0.079 over 4; their mean), drawn uniform: half-width sqrt(3) * cv.
pub const SLAB_POUR_RUN_CV: f64 = 0.113;
/// One run's length along the walk: a 25 ft lot (m).
pub const SLAB_POUR_RUN_M: f64 = 25.0 * 0.3048;

// ---- `--lane-wear` (SU4; street_pbr.wgsl `sp_lane_wear`) ------------------------------------
// A green lane's tyre marks and relief measured from a photograph instead of the inferred
// soft wheel-path streaks of weathering.rs `AREA_TYRE`. Source: engine-loop
// rounds/r3/surfaces/measure-c-streaks.json and measure-real-lane.jsonl, from photo C
// "Side-running bike lane on Valencia Street, June 2025" (Wikimedia Commons,
// Pi.1415926535, CC BY-SA 4.0; street-colour-check/real, sunlit 12:36), tools
// streak_runs.py and lane_stats.py there. The ruler is the lane's solid white line beside
// the streaks, 4-6 in (CA MUTCD, standards row `bike-lane-line-width`), 160 px across:
// 6 in gives the values below (4 in would make the marks 1/3 narrower and 1/3 denser).
// Runs of green pixels under 0.85 of their column's running mean, 3 px or longer.

/// Tyre marks crossing a line across the lane, per metre (1.5 per 100 px at 1050 px/m).
pub const LANE_STREAK_PER_M: f64 = 16.0;
/// A mark's half-width (m): its run across, median 3-6 px of 160 px for 0.1524 m, so ~5 mm.
pub const LANE_STREAK_HALF_M: f64 = 0.0025;
/// A mark's luminance over the paint beside it: the runs' median 0.763 and their 10th
/// percentile 0.595 (each mark draws its own between these).
pub const LANE_STREAK_TONE: [f64; 2] = [0.763, 0.595];
/// The share of a mark's measured depth (1 - tone) it is drawn at. The photograph's tones are of
/// its dark pixels, edges and blur included; drawn at full depth, the arm's-length frame's dark
/// pixels (rounds/r3/surfaces, l5, the same tool) came out at median 0.672 / p10 0.479 against
/// photo C's 0.763 / 0.595, a depth 1.39x / 1.29x too deep. Calibrated against that measurement.
pub const LANE_STREAK_DEPTH: f64 = 0.75;
/// The marks lie along the lane in bundles, each bundle its own slight angle off the lane's
/// axis (up to this slope; read off the photograph, where the bundles cross at a few
/// degrees: an estimate, not a measurement) over a run of this length (m; the marks in C
/// run through the whole 3-4 m near field).
pub const LANE_STREAK_SLOPE: f64 = 0.08;
pub const LANE_STREAK_RUN_M: f64 = 6.0;
/// The lateral cell one mark occupies in each of the two bundles (m): two bundles of one
/// mark in a share `p` of cells give 2 p / cell crossings per metre.
pub const LANE_STREAK_CELL_M: f64 = 0.05;

/// A mark's extent along its run: it starts in the first `LANE_STREAK_START` of the run and
/// runs `LANE_STREAK_LEN` of it (uniform between the two), faded over `LANE_STREAK_FADE_M` at
/// each end (shading choices of the model's form; the density below is held to the measurement).
pub const LANE_STREAK_START: f64 = 0.2;
pub const LANE_STREAK_LEN: [f64; 2] = [0.48, 0.8];
pub const LANE_STREAK_FADE_M: f64 = 0.4;
/// The tracks' form (estimates read off photo C, not measurements; the density and tones above
/// are held to the measurement): a bundle sways across the lane by up to `SWAY_M` over
/// `SWAY_L` (m), as a steered wheel does; each mark wanders off the bundle's line by up to
/// `WANDER_M` over `WANDER_L`; its rubber thins to `LAY_MIN` of its depth in breaks about
/// `BREAK_L` long; its width spreads 0.6-1.4 x `LANE_STREAK_HALF_M`.
pub const LANE_STREAK_SWAY_M: f64 = 0.04;
pub const LANE_STREAK_SWAY_L: f64 = 4.0;
pub const LANE_STREAK_WANDER_M: f64 = 0.02;
pub const LANE_STREAK_WANDER_L: f64 = 1.2;
pub const LANE_STREAK_LAY_MIN: f64 = 0.35;
pub const LANE_STREAK_BREAK_L: f64 = 0.5;
/// The resin's aggregate grain: the share of the asphalt scan's albedo spread the paint takes,
/// set so the paint's spread over its local mean in the arm's-length frame (l5) comes to photo
/// C's (measure-real-lane.jsonl: CV 0.116-0.174, gradient rms 0.080-0.134; the game with marks
/// only, 0.118 / 0.067; at 0.4, 0.238 / 0.192, so the grain's own share adds in quadrature to
/// 0.207 / 0.180 per 0.4 and the photographs' middle, 0.145 / 0.107, needs 0.16-0.18).
/// Calibrated against that measurement (rounds/r3/surfaces/measure-lane-proof.txt).
pub const LANE_GRAIN: f64 = 0.17;

/// The mean share of a run a mark covers (its mean length less half of each fade).
pub fn lane_streak_extent() -> f64 {
    0.5 * (LANE_STREAK_LEN[0] + LANE_STREAK_LEN[1]) - LANE_STREAK_FADE_M / LANE_STREAK_RUN_M
}

/// The share of lateral cells holding a mark, so that the marks crossing a line across the
/// lane come to the measured density: two bundles, one mark a cell, over its mean extent.
pub fn lane_streak_share() -> f64 {
    LANE_STREAK_PER_M * LANE_STREAK_CELL_M / (2.0 * lane_streak_extent())
}

static LANE_WEAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable `--lane-wear` process-wide (opt-in; set before the city shaders are made).
pub fn set_lane_wear(on: bool) {
    LANE_WEAR.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static LANE_WEAR_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// True when `--lane-wear` is on.
pub fn lane_wear() -> bool {
    LANE_WEAR_SCOPE.with(|s| s.get()).unwrap_or_else(|| LANE_WEAR.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `body` with `--lane-wear` forced to `on` on the current thread (tests).
pub fn with_lane_wear<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = LANE_WEAR_SCOPE.with(|s| s.replace(Some(on)));
    let r = body();
    LANE_WEAR_SCOPE.with(|s| s.set(old));
    r
}

static SLAB_POURS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable `--slab-pours` process-wide (opt-in; set before the city shaders are made).
pub fn set_slab_pours(on: bool) {
    SLAB_POURS.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static SLAB_POURS_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// True when `--slab-pours` is on.
pub fn slab_pours() -> bool {
    SLAB_POURS_SCOPE.with(|s| s.get()).unwrap_or_else(|| SLAB_POURS.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `body` with `--slab-pours` forced to `on` on the current thread (tests).
pub fn with_slab_pours<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SLAB_POURS_SCOPE.with(|s| s.replace(Some(on)));
    let r = body();
    SLAB_POURS_SCOPE.with(|s| s.set(old));
    r
}

/// The tone a slab draws from `SLAB_POUR_Q` at `u` in [0, 1] (piecewise linear, as the shader).
pub fn slab_pour_q(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0) * 8.0;
    let i = (x.floor() as usize).min(7);
    let t = x - i as f64;
    SLAB_POUR_Q[i] * (1.0 - t) + SLAB_POUR_Q[i + 1] * t
}

// ---- `--road-wear`, `--pavement-age` (look::ROAD_WEAR, look::PAVEMENT_AGE; street_pbr.wgsl `rw_*`) ----
//
// Each travel lane's traffic wear as the traffic lays it, and each street's
// pavement by its age and condition (the city's survey, eo-data `pavement`,
// cc0_decals.rs `DK_LANE`, `DK_SURFACE`). A wheel path is not one stripe:
// the tyres of cars, vans and buses run at their own tracks, each wandering
// about its lane (a bell, no edges), so a path is a few overlapping tracks
// with thin lines of rubber and polish along the travel; between them the
// drips gather, most where the traffic waits at a stop. Real wheel paths are
// only a little lighter than the lane round them (cores trafficked two years
// and more: 10-20 % higher lightness, UK Energy Research Centre report "The
// effect of pavement material on road lighting performance"), and the polish
// is fine-scale under a coarse texture that stays rough: a glint toward a low
// sun, not a mirror of the sky.

/// Fresh asphalt's albedo over the weathered calibration: new binder ~0.05
/// against aged 0.10-0.15 (the reference sheet 2.1, LBNL / EPA, as
/// weathering.rs `PATCH_NEW`), 0.05 / 0.11.
pub const RW_FRESH_TONE: f64 = 0.45;
/// The binder's oxidation and wear toward the weathered grey (years, the
/// e-folding time): most of the change in the first few years. INFERRED.
pub const RW_OXIDATION_YEARS: f64 = 2.5;
/// The fresh binder film over the stones' tops, worn off by the traffic
/// (years): a new road shows no polished aggregate. INFERRED.
pub const RW_FILM_YEARS: f64 = 1.5;
/// The lanes' wear growing with the pavement's age (years, e-folding). INFERRED.
pub const RW_WEAR_YEARS: f64 = 4.0;
/// The tracks: half a vehicle's track (tyre centre from the lane's line of
/// travel, m), the spread of its wander (m: lateral wander's standard
/// deviation 0.2-0.6 m, Timm & Priest, "Wheel wander at the NCAT test track";
/// a tyre's width folded in) and its share. Vehicle dimensions, not street
/// ones: a passenger car's track 1.5-1.65 m; vans and SUVs ~1.7 m; a transit
/// bus's rear duals ~1.8 m centre to centre (bus axle listings 1756-1840 mm)
/// and its front ~2.1 m. INFERRED shares.
pub const RW_CAR_HALF_M: f64 = 0.78;
pub const RW_CAR_SIGMA_M: f64 = 0.20;
pub const RW_CAR_W: f64 = 1.0;
pub const RW_VAN_HALF_M: f64 = 0.86;
pub const RW_VAN_SIGMA_M: f64 = 0.22;
pub const RW_VAN_W: f64 = 0.55;
pub const RW_BUS_HALF_M: f64 = 0.95;
pub const RW_BUS_SIGMA_M: f64 = 0.17;
pub const RW_BUS_W: f64 = 0.3;
/// A bus's share in a kerb lane beside a transit stop (it pulls in and stands).
pub const RW_BUS_W_STOP: f64 = 0.8;
/// The tracks' sum at its fullest (it saturates there: 1).
pub const RW_TRACK_NORM: f64 = 1.35;
/// The wheel path's lift in albedo at its fullest (10-20 % lightness, UKERC).
pub const RW_LIGHT: f64 = 0.14;
/// The tyres' lines inside it: darker rubber and polish streaks, their
/// spacing across (m: a tread rib's) and their darkening. INFERRED.
pub const RW_LINE_M: f64 = 0.045;
pub const RW_RUBBER: f64 = 0.18;
/// The polish: the lanes' roughness eased this share in the tracks (the coarse
/// texture stays rough). INFERRED.
pub const RW_POLISH: f64 = 0.12;
/// With `--street-pbr`: the polished roughness's share in the tracks (0.85 before).
pub const RW_PBR_POLISH: f64 = 0.3;
/// With `--street-glare`, `--street-aggregate`: the wheel paths' extra polish
/// and exposed tops taken at this share (1 before).
pub const RW_GLARE_SHARE: f64 = 0.35;
/// The tracks spread into the junction's turns over this much before a stop end (m),
/// and the drips gather over a queue of this length behind it (m: four cars). INFERRED.
pub const RW_STOP_FADE_M: f64 = 6.0;
pub const RW_QUEUE_M: f64 = 28.0;
/// The drips' band about the lane's line of travel (half-width, m: under the
/// engine and gearbox, between the tracks). INFERRED.
pub const RW_DRIP_HALF_M: f64 = 0.45;
/// The weathering's and street pass's patches: their tone's departure from
/// the road's kept at this share (old patches 16-38 % lighter before). INFERRED.
pub const RW_PATCH_CONTRAST: f64 = 0.35;
/// The road's cracks by its age: none on a new surface, all of them by the
/// second figure (years). INFERRED.
pub const RW_CRACK_START_YEARS: f64 = 1.5;
pub const RW_CRACK_FULL_YEARS: f64 = 6.0;

// ---- `--street-wear` (look::STREET_WEAR; street_pbr.wgsl `sw_*`) ----------------------
//
// The carriageway's distress laid out by its causes, as the FHWA's Distress
// Identification Manual for the LTPP (FHWA-RD-03-031) sorts it: transverse
// cracks across the road (thermal: from one edge, or across it, meandering),
// longitudinal cracks along the paving lanes' joints and in the wheel paths,
// fatigue ("alligator") cracking only in the wheel paths, in pieces under
// 0.3 m; sealed cracks under an overband of hot-poured sealant (FHWA-RD-99-147,
// "Materials and Procedures for Sealing and Filling Cracks in Asphalt-Surfaced
// Pavements": overband ("band-aid") configurations 75-125 mm wide over the
// crack; SF's are narrower, worn down by the traffic).

/// The crack web's cell (m): one crack line per few metres of road either
/// way, as SF's mild climate cracks a road every 5-20 m across it (a shading
/// choice), and the shares of its edges that crack: running across the road
/// (thermal cracks), along it (block cracking, where the road is older), at
/// a junction pad either way (the turning traffic's and the utility cuts'
/// stresses: denser).
pub const WEAR_WEB_CELL_M: f64 = 3.4;
pub const WEAR_WEB_ACROSS_SHARE: f64 = 0.8;
pub const WEAR_WEB_ALONG_SHARE: f64 = 0.4;
pub const WEAR_WEB_PAD_SHARE: f64 = 0.9;
/// An open crack's half-width (m): a hairline (most: under 3 mm across, LTPP's
/// low severity), a few millimetres (some) and up to a couple of centimetres
/// (a few: LTPP's moderate severity, 6-19 mm, with spalled lips), and those
/// shares; how dark the crack's floor and its broken-out lips read.
pub const WEAR_HAIR_HALF_M: f64 = 0.0011;
pub const WEAR_OPEN_HALF_M: f64 = 0.004;
pub const WEAR_WIDE_HALF_M: f64 = 0.009;
pub const WEAR_OPEN_SHARE: f64 = 0.25;
pub const WEAR_WIDE_SHARE: f64 = 0.08;
pub const WEAR_CRACK_DARK: f64 = 0.8;
pub const WEAR_SPALL_DARK: f64 = 0.35;
/// The dirty margin along an open crack (m, half-width: grit and water held
/// at its lips over a centimetre or two) and how much it darkens the road.
pub const WEAR_MARGIN_M: f64 = 0.012;
pub const WEAR_MARGIN_DARK: f64 = 0.34;
/// Fatigue cracking's pieces (m; LTPP: "many-sided, sharp-angled pieces,
/// usually less than 0.3 m on the longest side") and the share of a wheel
/// path's length it covers (a shading choice: an old street's worst stretches).
pub const WEAR_FATIGUE_CELL_M: f64 = eo_street::options::FATIGUE_PIECE_M;
pub const WEAR_FATIGUE_SHARE: f64 = 0.22;
/// The share of the cracks sealed (SF seals the wider and older ones; the
/// hairlines of the web are left), and the overband's half-width (m: 50-80
/// mm across, the narrow end of FHWA-RD-99-147's band, worn down by the traffic).
pub const WEAR_SEALED_SHARE: f64 = 0.3;
/// How far the cracks are drawn (m): their lines are under a pixel past it
/// on the cards' views (a cost choice; the weathering's web went to 170 m).
pub const WEAR_CRACK_FAR_M: f64 = 110.0;
pub const WEAR_SEAL_HALF_M: f64 = 0.032;
/// The sealant's finish with the web (perceptual roughness): fresh, a cast
/// film (as SEAL_ROUGH); oxidised, its surface crazed and holding the
/// street's grit, nearly as matte as the road (a shading choice: the street
/// pass's aged 0.56 drew old bands as bright ribbons toward a low sun).
pub const WEAR_SEAL_ROUGH: f64 = 0.34;
pub const WEAR_SEAL_ROUGH_AGED: f64 = 0.7;
/// Oil drips down a lane's middle: one chance of a drip's pool per cell of
/// this size across (m; 1.6 x it along), and how much a fresh pool darkens
/// the road (a shading choice: drips 3-9 cm across, black when fresh).
pub const WEAR_DRIP_CELL_M: f64 = 0.2;
pub const WEAR_DRIP_DARK: f64 = 0.45;

// ---- `--street-glare` (look::STREET_GLARE; street_pbr.wgsl `sg_*`) ----------------------
//
// Asphalt reflects as two surfaces: the oxidised binder and fines in the
// texture's valleys (rough, the road's own roughness) and the coarse
// aggregate's tops, which the traffic polishes and the binder films over
// (smoother). Toward grazing the valleys are masked by the tops (Smith's
// masking of the macrotexture, its slope spread from a dense-graded mix's
// 0.5-1 mm mean texture depth over 9.5-12.5 mm aggregate), so the share of
// what the eye sees that is polished tops grows, and the road's specular
// response with it: the low sun's glare down a road, brightest on the wheel
// paths. The tops are drawn as a smooth layer over the road (look_light.wgsl's
// coat: F0 0.04 on the surface's plane), weighted by the share of tops seen.

/// The macrotexture's slope spread (GGX alpha of the tops-and-valleys relief).
pub const GLARE_MACRO_SLOPE: f64 = 0.25;
/// The share of the road's plan that is exposed aggregate tops, between the
/// wheel paths and in them (worn to the stone), and how polished they are.
pub const GLARE_TOPS: f64 = 0.28;
pub const GLARE_TOPS_WHEEL: f64 = 0.45;
pub const GLARE_POLISH: f64 = 0.4;
pub const GLARE_POLISH_WHEEL: f64 = 0.85;
/// The polished tops' roughness (perceptual; at 0.5 and over the screen-space
/// trace leaves them to the sky: no trace over the road's whole area, which
/// cost up to a millisecond on the wheel paths at 0.46).
pub const GLARE_COAT_ROUGH: f64 = 0.5;
pub const GLARE_COAT_ROUGH_WHEEL: f64 = 0.5;
/// The coarse aggregate's size (m): near the eye, the tops polished stone by stone.
pub const GLARE_AGGREGATE_M: f64 = 0.009;
/// Granite setts' crowns polished by feet (the share of the crown's layer)
/// and their roughness; the setts' own relief spread is SP_PAVE_SLOPE.
pub const GLARE_SETT_POLISH: f64 = 0.55;
/// A marking wider than these (m) is a coloured surfacing (a bike or bus lane:
/// an anti-skid resin carrying its own aggregate, matte), not a line's cast
/// film: its layer this much less (a crosswalk's bars, 0.3-0.6 m, mostly kept).
pub const GLARE_WIDE_MIN_M: f64 = 0.7;
pub const GLARE_WIDE_MAX_M: f64 = 1.2;
pub const GLARE_WIDE_MATTE: f64 = 0.7;
pub const GLARE_SETT_ROUGH: f64 = 0.5;

// ---- `--street-aggregate` (look::STREET_AGGREGATE; street_pbr.wgsl `sa_*`) --------------
//
// A dense-graded hot mix seen from a few metres: the coarse aggregate's stones
// set in the mastic (binder, fines and the street's dust), each stone its own
// rock, its top worn out of the binder film by the traffic (most in the wheel
// paths) and polished, its fractured faces tilted each its own way, its
// arris rounded down into the mastic. SF's streets are paved with Caltrans
// Type A hot mix at 1/2 in (12.5 mm) maximum aggregate (Caltrans Standard
// Specifications section 39; SF Public Works' standard asphalt section): the
// stones that show at the surface are the 4.75-12.5 mm fraction, 6-12 mm
// across, set at about one per 9.5 mm (the 3/8 in sieve). The layer is drawn
// where a stone spans a few pixels and goes to its mean (every term divided
// by the layout's measured mean, `aggregate_means`) as it shrinks, so the
// road's calibrated tone and finish hold at every distance.

/// The stones' pitch (m): a Voronoi cell per coarse stone.
pub const AGG_STONE_M: f64 = 0.0095;
/// The share of cells holding a coarse stone at the surface (the rest a
/// pocket of mastic and fines; a dense-graded mix shows about four in five).
pub const AGG_STONE_SHARE: f64 = 0.8;
/// The mastic between two stones (half of it on each side), as a share of
/// the pitch: from stones nearly touching to a few millimetres of fines.
pub const AGG_GAP_MIN: f64 = 0.02;
pub const AGG_GAP_MAX: f64 = 0.1;
/// The rounded arris's width (share of the pitch).
pub const AGG_EDGE: f64 = 0.08;
/// The share of a stone's top worn out of its binder film, between the wheel
/// paths and in them (a shading choice: an SF street ten to twenty years
/// down, the film worn off half the tops and nearly all in the tracks).
pub const AGG_EXPOSED: f64 = 0.45;
pub const AGG_EXPOSED_WHEEL: f64 = 0.85;
/// Reflectances: the binder film on a stone (LBNL Cool Pavements: fresh
/// asphalt 0.04-0.06, its binder), the mastic (binder, fines, dust: an aged
/// surface's low end) and the rocks the Bay Area quarries crush (shading
/// values inside the published bands of the USGS spectral library's rock
/// samples: greywacke and sandstone 0.2-0.3, basalt and greenstone about
/// 0.1, pale chert and quartzite 0.3-0.4, red chert about 0.2).
pub const AGG_FILM_ALBEDO: f64 = 0.055;
pub const AGG_MASTIC_ALBEDO: f64 = 0.09;
pub const AGG_GREY: f64 = 0.23;
pub const AGG_DARK: f64 = 0.11;
pub const AGG_PALE: f64 = 0.33;
pub const AGG_RED: f64 = 0.19;
/// The lithologies' shares (the rest greywacke).
pub const AGG_DARK_SHARE: f64 = 0.22;
pub const AGG_PALE_SHARE: f64 = 0.13;
pub const AGG_RED_SHARE: f64 = 0.1;
/// Each lithology's tint (linear RGB over its luminance-ish tone).
pub const AGG_GREY_TINT: [f64; 3] = [1.0, 0.98, 0.94];
pub const AGG_DARK_TINT: [f64; 3] = [0.95, 1.0, 1.01];
pub const AGG_PALE_TINT: [f64; 3] = [1.0, 0.99, 0.96];
pub const AGG_RED_TINT: [f64; 3] = [1.17, 0.93, 0.8];
/// Finishes (perceptual roughness): a polished top, between the tracks and
/// in them (the "polished aggregate" of skid-resistance studies), the film
/// on an unworn top, and the open mastic.
pub const AGG_TOP_ROUGH: f64 = 0.5;
pub const AGG_TOP_ROUGH_WHEEL: f64 = 0.36;
pub const AGG_FILM_ROUGH: f64 = 0.62;
pub const AGG_MASTIC_ROUGH: f64 = 0.92;
/// The relief (slopes of the normal's lean): a fractured face's tilt (about
/// 9 degrees either way), the top's crown, and the arris falling into the
/// mastic (the mean texture depth of 0.5-1 mm over a stone's edge).
pub const AGG_FACET: f64 = 0.16;
pub const AGG_CROWN: f64 = 0.3;
pub const AGG_ARRIS_SLOPE: f64 = 0.8;
/// The mastic's sky occlusion under the tops (a shading choice: a millimetre down between stones).
pub const AGG_MASTIC_AO: f64 = 0.85;
/// How much of the asphalt scans' relief the aggregate takes the place of
/// (their blotchy 5-10 cm normal field: what the scans are at the road's
/// scale is the mean of the aggregate, which this layer now draws).
pub const AGG_SCAN_RELIEF_OUT: f64 = 0.65;
/// (`--aged-aggregate`, look::AGED_AGGREGATE) An old street's grime film (tyre
/// rubber, brake dust, soil) over stones and mastic alike: each stone's tone
/// keeps this share of its departure from the layout's mean, the rest the
/// mean's own. A shading choice matched to a photograph: Mission at 3rd (the
/// same corner, CC0, 2011) shows the shaded carriageway 2-4 m from the eye a
/// near-even grey, its fine contrast (linear luminance less a 6 px blur, its
/// spread over its mean) 0.13, where the stones' full tones drew 0.76.
pub const AGG_AGED_TONE: f64 = 0.3;
/// (`--aged-aggregate`) The stones' tones resolved only while a stone spans a
/// few pixels or more across the view: whole up to a footprint of this share
/// of the pitch (a stone over ten pixels), gone at the second (four pixels),
/// as a camera's lens and sensor take a three-pixel grain's contrast down (the
/// relief and finish keep their own fade). Without it the tones held to a
/// stone of a pixel, the tops widened by the footprint brighter than the
/// layout's mean (the street 16% lighter than its calibrated tone at 3 m).
pub const AGG_AGED_NEAR: f64 = 0.1;
pub const AGG_AGED_FAR: f64 = 0.25;

// ---- `--plaza-setts` (look::PLAZA_SETTS; street_pbr.wgsl `ss_*`) ------------------------
//
// The grey-stone plazas' cobble scan (cobblestone_floor_08: split granite
// setts in sand) with what its one patch cannot carry over a plaza: the
// joints' fill at a level of its own along each stretch (swept in nearly
// flush, or washed out to the stones' feet), drawn as its own material
// (jointing sand, packed grit and soil, moss) where it lies over the scan's
// floor, the parallax ray stopping on it; each sett's own wear over the tops;
// the crowns (the scan's height over its local mean) cleaned and polished by
// soles. Heights are in the scan's units (0 its deepest joint, 1 its highest
// crown, over SP_PAVE_DEPTH): measured on the 2k displacement map, the joints'
// floor lies under 0.35 (15 % of the plan), the tops over 0.5 (61 %).

/// The fill's level, lowest and highest (scan height units: 0.2 just over the
/// joints' floor, 0.33 up to the foot of the stones' rounded sides, which
/// start at 0.35; a fill over them would sink the setts in a bed), and the
/// stretch over which it changes (m: a few setts; a shading choice).
pub const SETT_FILL_LOW: f64 = 0.2;
pub const SETT_FILL_HIGH: f64 = 0.33;
pub const SETT_FILL_M: f64 = 0.83;
/// The fill's materials (linear albedo): kiln-dried jointing sand dulled by
/// the street's grit (dry sand 0.35-0.45, Oke's "Boundary Layer Climates"
/// table 1.1; less in a joint's dirt), dark packed soil (0.05-0.15, the same
/// table), and moss (green, ~0.05-0.08 in the visible).
pub const SETT_SAND: [f64; 3] = [0.23, 0.215, 0.18];
pub const SETT_SOIL: [f64; 3] = [0.085, 0.075, 0.06];
pub const SETT_MOSS: [f64; 3] = [0.045, 0.07, 0.028];
/// The scan's own joint luminance (linear, its heights under 0.35 on the 2k
/// diffuse map: sand and grit), which the fill's grain is taken over.
pub const SETT_SCAN_JOINT_LUMA: f64 = 0.17;
/// The most of a damp, unswept stretch's fill that is moss, and the fill's sky
/// occlusion at its deepest (a joint 1.5 cm under the crowns, 1-2 cm wide:
/// shading choices).
pub const SETT_MOSS_COVER: f64 = 0.7;
pub const SETT_FILL_AO: f64 = 0.5;
/// The local mean the crowns stand over: the scan's height blurred by this
/// footprint multiple (about a stone across at the scan's scale).
pub const SETT_BLUR: f64 = 6.0;
/// Each sett's wear and soiling: a field at the stones' scale (m) over the
/// tops, its tone spread (+- this share), and the crowns' cleaning (lighter)
/// and polish (smoother) where the soles run (shading choices).
pub const SETT_STONE_M: f64 = 0.23;
pub const SETT_STONE_TONE: f64 = 0.12;
pub const SETT_CROWN_CLEAN: f64 = 0.1;
pub const SETT_CROWN_POLISH: f64 = 0.35;
/// Concrete and brick plaza pavers (`CC0_L_PATTERNED_CONCRETE_PAVERS`,
/// `CC0_L_HERRINGBONE_PAVEMENT` under `--plaza-setts`): paver-scale tone and
/// mineral variation, fine porous grain breakup, recessed joint grit and sky
/// occlusion, and worn crown polish (shading choices).
pub const PAVER_CONCRETE_STONE_M: f64 = 0.30;
pub const PAVER_BRICK_STONE_M: f64 = 0.22;
pub const PAVER_STONE_TONE: f64 = 0.11;
pub const PAVER_GRAIN_TONE: f64 = 0.075;
pub const PAVER_CROWN_CLEAN: f64 = 0.06;
pub const PAVER_CROWN_POLISH: f64 = 0.24;
pub const PAVER_JOINT_FILL: f64 = 0.55;
pub const PAVER_JOINT_DARK: f64 = 0.18;
pub const PAVER_JOINT_AO: f64 = 0.52;

// ---- `--walk-relief` (look::WALK_RELIEF; street_pbr.wgsl `wr_*`) ---------------------------
//
// The kerbs as cast concrete in segments, spalled at random along the arris,
// with a silt and water line at their foot; the walk's tooled joints in
// relief between slabs that each settled to a height of their own. The
// segment's length is a count of the walk's scoring squares (the registry's
// 'sidewalk-scoring-grid-sf' pitch: the kerb's joints fall on the walk's
// lines); the rest are material and wear values, named as shading choices.

/// The kerb's cast segments: a contraction joint at every third scoring line
/// (about 2.7 m: cast-in-place kerb joints run 3-4.5 m, precast units 0.9-1
/// m; a shading choice between them that keeps the joints on the walk's), its
/// gap's half-width (m), each segment's tone spread (+- this share) and yaw
/// out of line (radians).
pub const KERB_SEG_SQUARES: f64 = 3.0;
pub const KERB_JOINT_HALF_M: f64 = 0.003;
pub const KERB_TONE: f64 = 0.1;
pub const KERB_YAW: f64 = 0.012;
/// Each segment's nose worn to its own radius: this range times the street
/// pass's arris (ARRIS_SHARE of the kerb height).
pub const KERB_NOSE_MIN: f64 = 0.6;
pub const KERB_NOSE_MAX: f64 = 1.8;
/// Spalls: one cell (m) in this share holds one, its half-length between
/// these (m: breaks 4-20 cm long), its fracture this much lighter than the
/// weathered skin (fresh paste and aggregate).
pub const KERB_SPALL_CELL_M: f64 = 0.6;
pub const KERB_SPALL_SHARE: f64 = 0.45;
pub const KERB_SPALL_MIN_M: f64 = 0.03;
pub const KERB_SPALL_MAX_M: f64 = 0.11;
pub const KERB_SPALL_LIGHT: f64 = 0.35;
/// The share of spalls recent enough to be lighter (the rest hold the street's
/// dirt in their open fracture: this much darker).
pub const KERB_SPALL_FRESH: f64 = 0.25;
pub const KERB_SPALL_DIRT: f64 = 0.18;
/// The silt and water line at the face's foot: its mean height (m) and how
/// much darker the silt is (a shading choice from SF kerbs: the run-off's
/// line a few centimetres up).
pub const KERB_TIDE_M: f64 = 0.035;
pub const KERB_TIDE_DARK: f64 = 0.55;
/// The walk's tooled joints: the groove's half-width and depth (m: an edger's
/// 6-10 mm groove a quarter of the slab deep, ACI 302.1R's contraction joint
/// depth), the tooled nose's radius (m: 6-10 mm edgers), and the slabs'
/// settlement lip either way and a heaved slab's lift (m: ADA's 1/4 in
/// vertical change is the trip-hazard line SF repairs past; roots lift
/// slabs a centimetre or more).
pub const WALK_JOINT_HALF_M: f64 = 0.005;
pub const WALK_JOINT_DEPTH_M: f64 = 0.02;
pub const WALK_NOSE_M: f64 = 0.008;
pub const WALK_LIP_M: f64 = 0.0025;
pub const WALK_HEAVE_M: f64 = 0.012;
/// A slab replaced with cold-patch asphalt settles under its neighbours (m).
pub const WALK_PATCH_SINK_M: f64 = 0.006;
/// The groove's floor (its dirt and shade: tone and sky occlusion), the far
/// riser's sky occlusion inside the groove and above the near slab (its lip).
pub const WALK_FLOOR_TONE: f64 = 0.3;
pub const WALK_FLOOR_AO: f64 = 0.25;
/// The far riser's tone inside the groove (its face in the groove's shade and
/// dirt: the sub-pixel cavity's darkening carried in the albedo, as a cavity
/// map would, since the frame's ambient terms read the occlusion only weakly).
pub const WALK_RISER_TONE: f64 = 0.55;
/// The band either side of a joint over which the slabs' own terms fade (m: the
/// along coordinate's noise, a few centimetres at the far end of a block).
pub const WALK_SEAM_M: f64 = 0.03;
/// The dirt soles grind into the tooled noses and a margin past them (m), and
/// its tone (what keeps an old joint legible as a line down the walk).
pub const WALK_MARGIN_M: f64 = 0.012;
pub const WALK_MARGIN_TONE: f64 = 0.8;
pub const WALK_RISER_AO: f64 = 0.45;
pub const WALK_LIP_AO: f64 = 0.85;
/// The steepest ray descent the joint's profile is taken at (looking down
/// along a joint: its plan, no parallax).
pub const WALK_T_MAX: f64 = 40.0;

/// The shader's hash (draw.wgsl `st_hash`), for measuring the layout here.
fn st_hash(p: [f32; 2]) -> f32 {
    let fr = |v: f32| v - v.floor();
    let q = [fr(p[0] * 0.1031), fr(p[1] * 0.1030)];
    let d = q[0] * (q[1] + 33.33) + q[1] * (q[0] + 33.33);
    let r = [q[0] + d, q[1] + d];
    fr((r[0] + r[1]) * r[0])
}

/// One sample of the aggregate layout (street_pbr.wgsl `sa_aggregate`, its
/// near terms without the pixel's widening): (stone cover, exposed-top
/// cover, the stone's tone as linear RGB) at `p` in pitches.
fn aggregate_sample(p: [f32; 2], expo_mean: f32) -> (f32, f32, [f32; 3]) {
    let b = [p[0].floor(), p[1].floor()];
    let (mut f1, mut f2) = (1e9f32, 1e9f32);
    let (mut c1, mut c2, mut k1) = ([0f32; 2], [0f32; 2], [0f32; 2]);
    for j in -1..=1 {
        for i in -1..=1 {
            let c = [b[0] + i as f32, b[1] + j as f32];
            let pt = [c[0] + 0.1 + 0.8 * st_hash([c[0] + 2.3, c[1] + 8.1]), c[1] + 0.1 + 0.8 * st_hash([c[0] + 6.7, c[1] + 3.9])];
            let d = [p[0] - pt[0], p[1] - pt[1]];
            let dd = d[0] * d[0] + d[1] * d[1];
            if dd < f1 {
                f2 = f1;
                c2 = c1;
                f1 = dd;
                c1 = pt;
                k1 = c;
            } else if dd < f2 {
                f2 = dd;
                c2 = pt;
            }
        }
    }
    let _ = f2;
    let mut e = [c2[0] - c1[0] + 1e-6, c2[1] - c1[1]];
    let el = (e[0] * e[0] + e[1] * e[1]).sqrt();
    e = [e[0] / el, e[1] / el];
    let mid = [0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1])];
    let inner = (mid[0] - p[0]) * e[0] + (mid[1] - p[1]) * e[1];
    let h = |o: [f32; 2]| st_hash([k1[0] + o[0], k1[1] + o[1]]);
    let (h0, h1, h2, h3) = (h([4.1, 1.7]), h([9.3, 5.2]), h([1.1, 7.7]), h([5.9, 2.6]));
    let ss = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let gap = AGG_GAP_MIN as f32 + (AGG_GAP_MAX - AGG_GAP_MIN) as f32 * h1;
    let m = if h0 < AGG_STONE_SHARE as f32 { ss(gap, gap + AGG_EDGE as f32, inner) } else { 0.0 };
    let (tone, tint) = if h2 < AGG_DARK_SHARE as f32 {
        (AGG_DARK, AGG_DARK_TINT)
    } else if h2 < (AGG_DARK_SHARE + AGG_PALE_SHARE) as f32 {
        (AGG_PALE, AGG_PALE_TINT)
    } else if h2 < (AGG_DARK_SHARE + AGG_PALE_SHARE + AGG_RED_SHARE) as f32 {
        (AGG_RED, AGG_RED_TINT)
    } else {
        (AGG_GREY, AGG_GREY_TINT)
    };
    let t = tone as f32 * (0.85 + 0.3 * h3);
    let inner_n = ((inner - gap) / (0.5 - gap)).clamp(0.0, 1.0);
    let expo = (expo_mean + (h3 - 0.5) * 0.5).clamp(0.0, 1.0);
    let ex = m * ss(1.0 - expo.sqrt() - 0.08, 1.0 - expo.sqrt() + 0.08, inner_n);
    (m, ex, [t * tint[0] as f32, t * tint[1] as f32, t * tint[2] as f32])
}

/// `aggregate_means` between the tracks (AGG_EXPOSED, polish 0) and in them
/// (AGG_EXPOSED_WHEEL, polish 1), written out (the test
/// `the_aggregate_averages_to_weathered_asphalt` measures them again).
pub const AGG_MEANS: [([f64; 3], f64, f64, f64); 2] = [
    ([0.12038539964444765, 0.11855698706342105, 0.11598795633427789], 0.7271058790312914, 0.9285496144920468, 0.29829076655337583),
    ([0.1492969290532521, 0.1463453334343689, 0.14222029987935714], 0.6364667495738108, 0.9285496144920468, 0.48628469785557044),
];

/// The layout's means at the binder film's worn share `expo_mean` (measured
/// over 96 x 96 pitches): (albedo RGB, roughness at the tracks' polish
/// `wheel`, the mastic's occlusion, the exposed tops' cover).
pub fn aggregate_means(expo_mean: f64, wheel: f64) -> ([f64; 3], f64, f64, f64) {
    let n = 96;
    let s = 6;
    let (mut alb, mut rough, mut ao, mut tops) = ([0f64; 3], 0f64, 0f64, 0f64);
    let top_rough = AGG_TOP_ROUGH + (AGG_TOP_ROUGH_WHEEL - AGG_TOP_ROUGH) * wheel;
    for y in 0..n * s {
        for x in 0..n * s {
            let p = [(x as f32 + 0.5) / s as f32, (y as f32 + 0.5) / s as f32];
            let (m, ex, t) = aggregate_sample(p, expo_mean as f32);
            let (m, ex) = (m as f64, ex as f64);
            for c in 0..3 {
                let stone = AGG_FILM_ALBEDO + (t[c] as f64 - AGG_FILM_ALBEDO) * (ex / m.max(1e-6)).min(1.0);
                alb[c] += AGG_MASTIC_ALBEDO + (stone - AGG_MASTIC_ALBEDO) * m;
            }
            let stone_r = AGG_FILM_ROUGH + (top_rough - AGG_FILM_ROUGH) * (ex / m.max(1e-6)).min(1.0);
            rough += AGG_MASTIC_ROUGH + (stone_r - AGG_MASTIC_ROUGH) * m;
            ao += AGG_MASTIC_AO + (1.0 - AGG_MASTIC_AO) * m;
            tops += ex;
        }
    }
    let k = 1.0 / (n * s * n * s) as f64;
    ([alb[0] * k, alb[1] * k, alb[2] * k], rough * k, ao * k, tops * k)
}

/// (`--street-glare`) The share of what the eye sees that is the macrotexture's
/// tops at the view's cosine `mu` to the surface (street_pbr.wgsl `sg_top_share`):
/// `tops` of the plan, the valleys masked by Smith's G1 (GGX) at `slope`.
pub fn glare_top_share(mu: f64, slope: f64, tops: f64) -> f64 {
    let mu = mu.clamp(0.02, 1.0);
    let t2 = (1.0 - mu * mu) / (mu * mu);
    let g1 = 2.0 / (1.0 + (1.0 + slope * slope * t2).sqrt());
    tops / (tops + (1.0 - tops) * g1)
}

/// The paving's relief (m) from its scan's height 0 to 1: setts' joints sit
/// 5-10 mm under their arrises and their crowns a few millimetres over them
/// (BS 7533-7 laying tolerances; the critic's 5-10 mm joint depth).
pub const PAVE_DEPTH_M: f64 = 0.02;
/// The stochastic tiling's cell (scan repeats across: 2.5 m of a 2 m scan,
/// seams few and far apart), how far a tile's barycentric weight raises its
/// stones over the others' (narrow seams), and the height band in which two
/// tiles share a pixel (the seam follows the stones' edges).
pub const HEX_CELL: f64 = 1.25;
pub const HEX_GAIN: f64 = 3.0;
pub const HEX_SOFT: f64 = 0.1;
/// The stochastic tiling takes over from the scan's own tiling over this
/// distance to 1.5 x it (m): near, whole stones as laid; beyond, where the
/// repeat would line up into rails toward the horizon, none.
pub const HEX_NEAR_M: f64 = 12.0;
/// Parallax occlusion out to this distance (m; a 2 cm relief is under a
/// pixel's parallax past it), the self-shadow march to this one (m; past it
/// the relief's mean masking), and the march's reach (m; a 2 cm stone's
/// shadow at a 4 degree sun).
pub const POM_FAR_M: f64 = 10.0;
pub const SHADOW_FAR_M: f64 = 40.0;
pub const SHADOW_REACH_M: f64 = 0.3;
/// The self-shadow's penumbra (the soft width per metre of reach: the sun's
/// disc is 0.0047, widened to what a pixel resolves of a 2 cm relief).
pub const PENUMBRA: f64 = 0.03;
/// The march's start over its own height (share of the relief): the
/// filtered height field's slope inside a pixel, so a stone never shadows
/// itself where its own mip leans.
pub const SHADOW_BIAS: f64 = 0.03;
/// The paving's RMS slope for its masking far off (Smith G1, Beckmann): the
/// joints and crowns of setts, ~14 degrees.
pub const PAVE_SLOPE: f64 = 0.25;

/// The wheel paths' mean rut depth (m): ASTM D6433 rates rutting from 6 mm
/// (low severity); most of SF's streets are under that, so 4.5 mm mean,
/// varying along the road 0.35-1.65 x as the base gave way.
pub const RUT_M: f64 = 0.0045;
/// Settled depressions ("birdbaths") anywhere on the carriageway, up to this
/// depth (m; ASTM D6433 rates depressions from 13 mm: these are unrated).
pub const BIRDBATH_M: f64 = 0.006;
/// The run-off standing in the gutter's flow line (m at the kerb, none at
/// the pan's edge), between the high spots of the pour.
pub const GUTTER_DIP_M: f64 = 0.008;
/// What has drained (m): no puddle where the relief is shallower than this
/// times (1 - the weather's puddle fill); a long rain (fill 0.6) leaves water
/// in relief over 2.6 mm, an hour after it (damp, 0.45) over 3.6 mm.
pub const POND_DRAIN_M: f64 = 0.0065;
/// Wet asphalt's reflectance is the film's and the binder's: the weathered
/// aggregate's lighter dry tone goes with the water (Lekner & Dorf 1988, "Why
/// some things are darker when wet": darkening grows with the surface's
/// porosity and albedo), so the soaked surface comes back to the scans' aged
/// asphalt (cc0.rs ASPHALT_ALBEDO) before the wet layer's own darkening.
pub fn wet_darken() -> f64 {
    crate::cc0::ASPHALT_ALBEDO as f64 / ASPHALT_ALBEDO
}
/// How far the wet film flattens the asphalt's fine relief toward its own
/// plane (at full wetness): a film of 0.2-0.5 mm over a dense-graded mix's
/// mean texture depth of about 0.6 mm (ASTM E965) fills a little over half of
/// it (a shading choice inside that band).
pub const WET_FILL: f64 = 0.55;
/// The gutter pan's concrete soaks as the wet layer has it (no extra).
pub const GUTTER_WET_DARKEN: f64 = 1.0;
/// Splash-zone darkening on damp/wet kerb faces near the gutter toe (vertical
/// kerb faces take road spray and retain moisture longer than upper slabs).
pub const KERB_WET_DARKEN: f64 = 0.72;
/// Historic San Francisco downtown / cable-car granite kerb crystalline
/// roughness bands: dry weathered/bush-hammered granite (`0.42–0.78`) and
/// damp/wet crystalline stone (`0.28–0.46`).
pub const KERB_GRANITE_DRY_MIN: f64 = 0.42;
pub const KERB_GRANITE_DRY_MAX: f64 = 0.78;
pub const KERB_GRANITE_WET_MIN: f64 = 0.28;
pub const KERB_GRANITE_WET_MAX: f64 = 0.46;
/// Thermoplastic and paint do not soak: the film darkens them only by its
/// own interface (Lekner & Dorf: a few to ten percent for a bright,
/// non-porous surface) and makes intact thermoplastic crisp and glossy
/// (`0.12–0.18`) while worn-through aggregate patches stay rougher (`0.32–0.42`).
pub const PAINT_WET_DARKEN: f64 = 0.9;
pub const PAINT_WET_ROUGH: f64 = 0.15;
pub const PAINT_WET_GLOSS: f64 = 0.15;
pub const PAINT_WET_WORN: f64 = 0.37;

/// Crack sealant (hot-poured rubberised bitumen, ASTM D6690, laid as an
/// overband over the routed crack): fresh, its reflectance is the binder's
/// (LBNL Cool Pavements: new asphalt 0.04-0.05, the black of its binder);
/// oxidised and holding the road's dust it greys toward a weathered
/// surface's low end. Its finish is a cast film, near-smooth: glossy fresh
/// and dulled as it ages (shading choices from the look of SF's sealed
/// streets, still smoother than the open-textured binder round it).
pub const SEAL_ALBEDO: f64 = 0.04;
pub const SEAL_ALBEDO_AGED: f64 = 0.085;
pub const SEAL_ROUGH: f64 = 0.3;
pub const SEAL_ROUGH_AGED: f64 = 0.56;
/// The overband's crown over the road (m): squeegeed bands stand 1/16-1/8 in
/// proud (Caltrans Maintenance Manual, crack sealing), the middle of it.
pub const SEAL_PROUD_M: f64 = 0.0024;
/// How much of the sky an open crack's walls hide from its floor (the
/// specular occlusion's input at the crack: a few millimetres wide, as deep).
pub const CRACK_OCCLUSION: f64 = 0.7;
/// Worn marking paint: the share of a line's area worn through to the road,
/// on a lately re-striped line and on an old one (between them the
/// weathering's slow age field), and the band at the line's edges where the
/// wear is heavier (the edge of a film chips first) (shading choices from
/// the look of SF's markings).
pub const PAINT_WORN: f64 = 0.06;
pub const PAINT_WORN_OLD: f64 = 0.22;
pub const PAINT_EDGE_M: f64 = 0.012;
/// A line's finish: thermoplastic is a cast resin film with its glass beads,
/// smooth when laid and chalking as it weathers (a shading choice: the fresh
/// film smoother than the road's polished wheel paths, so a line in a low
/// sun's glare off the road glares with it and stays read).
pub const PAINT_ROUGH: f64 = 0.4;
pub const PAINT_ROUGH_AGED: f64 = 0.52;
/// The open spaces' paving at its material's reflectance (the plaza styles'
/// display tones are 0.45-0.7 linear): grey granite setts (granite's solar
/// reflectance 0.25-0.40 clean, dark grey setts soiled by foot traffic and
/// the street's dust below its low end: 0.2-0.25), clay brick pavers (LBNL Cool Pavements: brick about 0.3) and grey
/// concrete pavers (ACPA / LBNL weathered concrete 0.20-0.30, the upper end:
/// pavers are swept).
pub const SETT_ALBEDO: f64 = 0.22;
pub const BRICK_PAVER_ALBEDO: f64 = 0.28;
pub const CONCRETE_PAVER_ALBEDO: f64 = 0.3;

/// `--brick-tone` (SU1, material colour): the clay brick pavers' colour and lightness
/// read against the concrete beside them in the same light, on photographs of Market
/// Street's brick walks (engine-loop rounds/w2r2/surfaces/tools/chroma_pairs.py: each
/// patch's mean linear RGB of the pixels within 10 % of its median luminance, the
/// brick's over the concrete's, scaled to equal Rec. 709 luminance for the colour;
/// measure/real-brick-over-concrete.json and real-brick-over-paint.json). J (Market St
/// lanes, 2014, CC BY-SA 2.0): sunlit brick over the sunlit kerb top 1.880 0.821 0.625,
/// lightness 0.609. P (Panoramax 360 at Market and Kearny, 2026-07-17 19:41 PDT,
/// CC-BY-SA-4.0): shaded brick over the shaded kerb ramp 1.704 0.824 0.714, lightness
/// 0.402; two shaded brick patches over the crosswalk's white paint, each divided by
/// the ramp over the same paint, 1.564 0.856 0.795 (0.424) and 1.668 0.835 0.716
/// (0.469). Per-channel medians below (B/R 0.424); the real brick is under half as
/// light as its concrete (0.40-0.61, median 0.446). `BRICK_PAVER_ALBEDO`'s 0.28 is the
/// LBNL solar reflectance, lifted by the near infrared a red brick reflects.
pub const BRICK_OVER_CONCRETE_REAL: [f64; 3] = [1.686, 0.8295, 0.715];
pub const BRICK_OVER_CONCRETE_Y_REAL: f64 = 0.446;
/// The same reading on the play look with `--walk-chroma` (round w2r1's captures at
/// 4888ecc5d; measure/ours-brick-over-kerb-w2r1.json): card1, shaded brick over the
/// kerb top, 2.004 0.797 0.477 and 1.888 0.806 0.495; p01, sunlit, 2.236 0.691 0.354.
/// Per-channel medians: B/R 0.238 (more orange than the real 0.424) and lightness
/// 1.18-1.75 (lighter than its kerb, where the real brick is darker).
pub const BRICK_OVER_KERB_OURS: [f64; 3] = [2.004, 0.797, 0.477];
/// The same reading again with `--brick-tone`'s first pass on (round w2r2's pass-1 captures
/// at 0419c0e0d; measure/ours-brick-over-kerb-after.json): card1 1.949 0.764 0.800 and
/// 1.906 0.769 0.804, p01 1.783 0.781 0.803. B/R and lightness landed in the real range
/// (0.410-0.450, 0.35-0.53), green did not move (G/R 0.39-0.44 against the real 0.49: a
/// purple cast in the shade); the display curve's toe is not linear in the darker tone,
/// so the second pass corrects by real over this reading, as the first did.
pub const BRICK_OVER_KERB_OURS_PASS2: [f64; 3] = [1.906, 0.769, 0.803];

/// `--brick-tone`'s brick albedo (luminance): the measured brick-over-concrete lightness
/// times the aged walk concrete's albedo (`look::CONCRETE_AGED_ALBEDO`).
pub fn brick_tone_albedo() -> f64 {
    BRICK_OVER_CONCRETE_Y_REAL * crate::look::CONCRETE_AGED_ALBEDO
}

/// The plaza brick tone the street draws by (landmarks-js.json `plazaBrick`, linear;
/// cc0.wgsl `CC0_PLAZA_BRICK`).
pub fn plaza_brick_linear() -> [f64; 3] {
    eo_landmarks::LandmarksJs::get().open_space.colors.get("plazaBrick").and_then(|h| eo_assets::kit::hex_to_linear(h)).unwrap_or([1.0; 3])
}

/// `--brick-tone`'s per-channel factor on the plaza brick tone: real over ours per
/// channel at each pass (`BRICK_OVER_KERB_OURS`, then `BRICK_OVER_KERB_OURS_PASS2` read
/// with the first pass on), scaled so the tone's luminance is kept (the lightness is
/// set apart, by `brick_tone_albedo` in `sp_pave_cal`).
pub fn brick_tone_fix() -> [f64; 3] {
    let y = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let tone = plaza_brick_linear();
    let r: [f64; 3] = std::array::from_fn(|i| {
        BRICK_OVER_CONCRETE_REAL[i] / BRICK_OVER_KERB_OURS[i] * BRICK_OVER_CONCRETE_REAL[i] / BRICK_OVER_KERB_OURS_PASS2[i]
    });
    let k = y(tone) / y(std::array::from_fn(|i| tone[i] * r[i]));
    r.map(|v| v * k)
}

/// The brick pavers' albedo the shaders draw: measured with `--brick-tone`, else `BRICK_PAVER_ALBEDO`.
pub fn brick_paver_albedo() -> f64 {
    if brick_tone() { brick_tone_albedo() } else { BRICK_PAVER_ALBEDO }
}

static BRICK_TONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable `--brick-tone` process-wide (opt-in; set before the city shaders are made).
pub fn set_brick_tone(on: bool) {
    BRICK_TONE.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static BRICK_TONE_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// True when `--brick-tone` is on.
pub fn brick_tone() -> bool {
    BRICK_TONE_SCOPE.with(|s| s.get()).unwrap_or_else(|| BRICK_TONE.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `body` with `--brick-tone` forced to `on` on the current thread (tests).
pub fn with_brick_tone<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = BRICK_TONE_SCOPE.with(|s| s.replace(Some(on)));
    let r = body();
    BRICK_TONE_SCOPE.with(|s| s.set(old));
    r
}

static MARKET_CORRIDOR_LOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable `--market-corridor-look` shader calibration process-wide (opt-in; off by default).
pub fn set_market_corridor_look(on: bool) {
    MARKET_CORRIDOR_LOOK.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static MARKET_CORRIDOR_LOOK_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// True when `--market-corridor-look` is active.
pub fn market_corridor_look() -> bool {
    MARKET_CORRIDOR_LOOK_SCOPE.with(|s| s.get()).unwrap_or_else(|| MARKET_CORRIDOR_LOOK.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `body` with `--market-corridor-look` forced to `on` on the current thread (tests).
pub fn with_market_corridor_look<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = MARKET_CORRIDOR_LOOK_SCOPE.with(|s| s.replace(Some(on)));
    let r = body();
    MARKET_CORRIDOR_LOOK_SCOPE.with(|s| s.set(old));
    r
}

/// (`--real-paving` / `--no-real-paving`) Switch names for real-life street/sidewalk paving dispatch.
pub const REAL_PAVING_SWITCH: &str = "--real-paving";
pub const NO_REAL_PAVING_SWITCH: &str = "--no-real-paving";

/// Canonical `PavingMaterial` / `CurbMaterial` shader IDs, compile-time synchronized
/// with `eo_street::special_paving` (`eo_streetscape::paving_material`).
pub const RP_PACKED_BIT: u32 = eo_street::special_paving::REAL_PAVING_PACKED_BIT as u32;
pub const RP_MAT_CONCRETE_BROOM: u32 = eo_street::special_paving::PavingMaterial::ConcreteBroom as u32;
pub const RP_MAT_CONCRETE_COMMERCIAL: u32 = eo_street::special_paving::PavingMaterial::ConcreteCommercial as u32;
pub const RP_MAT_CONCRETE_PAVERS: u32 = eo_street::special_paving::PavingMaterial::ConcretePavers as u32;
pub const RP_MAT_BRICK_HERRINGBONE: u32 = eo_street::special_paving::PavingMaterial::BrickHerringbone as u32;
pub const RP_MAT_BRICK_RUNNING_BOND: u32 = eo_street::special_paving::PavingMaterial::BrickRunningBond as u32;
pub const RP_MAT_GRANITE_SETT: u32 = eo_street::special_paving::PavingMaterial::GraniteSett as u32;
pub const RP_MAT_COBBLESTONE: u32 = eo_street::special_paving::PavingMaterial::Cobblestone as u32;
pub const RP_MAT_GRAVEL: u32 = eo_street::special_paving::PavingMaterial::Gravel as u32;
pub const RP_MAT_COMPACTED: u32 = eo_street::special_paving::PavingMaterial::Compacted as u32;
pub const RP_MAT_ASPHALT_FRESH: u32 = eo_street::special_paving::PavingMaterial::AsphaltFresh as u32;
pub const RP_MAT_ASPHALT_WORN: u32 = eo_street::special_paving::PavingMaterial::AsphaltWorn as u32;
pub const RP_MAT_ASPHALT_DAMAGED: u32 = eo_street::special_paving::PavingMaterial::AsphaltDamaged as u32;
pub const RP_CURB_CONCRETE: u32 = eo_street::special_paving::CurbMaterial::ConcreteCurb as u32;
pub const RP_CURB_GRANITE: u32 = eo_street::special_paving::CurbMaterial::GraniteCurb as u32;
pub const RP_CURB_FLUSH: u32 = eo_street::special_paving::CurbMaterial::FlushCurb as u32;

static REAL_PAVING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static REAL_PAVING_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Enable or disable `--real-paving` process-wide (default: false until verified).
pub fn set_real_paving(on: bool) {
    REAL_PAVING.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// True when `--real-paving` shader dispatch is active.
pub fn real_paving() -> bool {
    REAL_PAVING_SCOPE
        .with(|s| s.get())
        .unwrap_or_else(|| REAL_PAVING.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `body` with `--real-paving` forced to `on` on the current thread (for deterministic tests).
pub fn with_real_paving<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = REAL_PAVING_SCOPE.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            REAL_PAVING_SCOPE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// The street dimensions the pass reads from the standards table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dims {
    /// A travel lane (HDM's urban low-speed minimum, the SF lane at a bulb-out).
    pub lane_m: f64,
    /// A parallel parking lane (the CA MUTCD parking-space marking layout).
    pub parking_m: f64,
    /// The design vehicle's width (CVC 35100).
    pub vehicle_m: f64,
    /// Detectable warning pad depth from back of curb (Caltrans A88A note 10; SFPW RX-6 note 3).
    pub dome_depth_m: f64,
    /// Truncated-dome center-to-center spacing on SF curb ramps (SFPW RX-6 Details 3-4).
    pub dome_spacing_m: f64,
    /// Truncated-dome base radius (Caltrans A88A; SFPW RX-6).
    pub dome_radius_m: f64,
}

/// The dimensions from the table (0 where an entry has no verified value:
/// the term that needs it is not drawn).
pub fn dims() -> Dims {
    static D: std::sync::OnceLock<Dims> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let Some(t) = eo_data::DataPaths::discover().ok().and_then(|p| eo_data::CaStandards::load(&p).ok()) else {
            return Dims::default();
        };
        let mid = |r: [f64; 2]| 0.5 * (r[0] + r[1]);
        Dims {
            lane_m: t.metric("travel-lane-width-state-highway-urban-low-speed-min").unwrap_or(0.0),
            parking_m: t.metric_key("parking-space-marking-layout", "laneWidth").unwrap_or(0.0),
            vehicle_m: t.metric("vehicle-width-max").unwrap_or(0.0),
            dome_depth_m: t.metric_key("detectable-warning-size", "depthMin").unwrap_or(0.0),
            dome_spacing_m: t.metric_range("detectable-warning-dome-geometry", "spacingSF").map(mid).unwrap_or(0.0),
            dome_radius_m: t.metric_range("detectable-warning-dome-geometry", "baseDia").map(|r| 0.5 * mid(r)).unwrap_or(0.0),
        }
    })
}

/// The pass's constants (appended to the city shader with street_pbr.wgsl).
pub fn wgsl() -> String {
    let d = dims();
    let f = |v: f64| format!("{v:.6}");
    let mut s = String::from("\n// generated by street_pbr.rs wgsl\n");
    s.push_str(&format!("const SP_DISTRESS: bool = {};\n", eo_street::options::pavement_distress()));
    s.push_str(&format!("const SP_DEMO_GUTTERS: bool = {};\n", !eo_street::options::sf_street_profiles()));
    for (k, v) in [
        ("SP_ASPHALT_ALBEDO", ASPHALT_ALBEDO),
        ("SP_GUTTER_ALBEDO", GUTTER_ALBEDO),
        ("SP_ASPHALT_ROUGH", ASPHALT_ROUGH),
        ("SP_ASPHALT_ROUGH_POLISHED", ASPHALT_ROUGH_POLISHED),
        ("SP_ASPHALT_ROUGH_POLISHED_MATTE", ASPHALT_ROUGH_POLISHED_MATTE),
        ("SP_LANE_M", d.lane_m),
        ("SP_PARKING_M", d.parking_m),
        ("SP_TRACK_M", d.vehicle_m * TRACK_SHARE),
        ("SSL_DOME_DEPTH_M", d.dome_depth_m),
        ("SSL_DOME_SPACING_M", d.dome_spacing_m),
        ("SSL_DOME_RADIUS_M", d.dome_radius_m),
        ("SP_ARRIS_SHARE", ARRIS_SHARE),
        ("SP_ARRIS_BREAK", ARRIS_BREAK),
        ("SP_SLAB_TILT", SLAB_TILT_RAD),
        ("SP_SLAB_HEAVE_SHARE", SLAB_HEAVE_SHARE),
        ("SP_SLAB_CRACK_SHARE", SLAB_CRACK_SHARE),
        ("SP_SLAB_CORNER_SHARE", SLAB_CORNER_SHARE),
        ("SP_SLAB_TONE", SLAB_TONE),
        ("SP_SLAB_NEW_SHARE", SLAB_NEW_SHARE),
        ("SP_SLAB_NEW_TONE", SLAB_NEW_TONE),
        ("SP_SLAB_STAINED_SHARE", SLAB_STAINED_SHARE),
        ("SP_PAVE_DEPTH", PAVE_DEPTH_M),
        ("SP_HEX_CELL", HEX_CELL),
        ("SP_HEX_GAIN", HEX_GAIN),
        ("SP_HEX_SOFT", HEX_SOFT),
        ("SP_HEX_NEAR", HEX_NEAR_M),
        ("SP_POM_FAR", POM_FAR_M),
        ("SP_SHADOW_FAR", SHADOW_FAR_M),
        ("SP_SHADOW_REACH", SHADOW_REACH_M),
        ("SP_PENUMBRA", PENUMBRA),
        ("SP_SHADOW_BIAS", SHADOW_BIAS),
        ("SP_PAVE_SLOPE", PAVE_SLOPE),
        ("SP_RUT_M", RUT_M),
        ("SP_BIRDBATH_M", BIRDBATH_M),
        ("SP_GUTTER_DIP_M", GUTTER_DIP_M),
        ("SP_POND_DRAIN_M", POND_DRAIN_M),
        ("SP_WET_DARKEN", wet_darken()),
        ("SP_WET_FILL", WET_FILL),
        ("SP_CONCRETE_WET_DARKEN", GUTTER_WET_DARKEN),
        ("SP_KERB_WET_DARKEN", KERB_WET_DARKEN),
        ("SP_GRANITE_DRY_MIN", KERB_GRANITE_DRY_MIN),
        ("SP_GRANITE_DRY_MAX", KERB_GRANITE_DRY_MAX),
        ("SP_GRANITE_WET_MIN", KERB_GRANITE_WET_MIN),
        ("SP_GRANITE_WET_MAX", KERB_GRANITE_WET_MAX),
        ("SP_PAINT_WET_DARKEN", PAINT_WET_DARKEN),
        ("SP_PAINT_WET_ROUGH", PAINT_WET_ROUGH),
        ("SP_PAINT_WET_GLOSS", PAINT_WET_GLOSS),
        ("SP_PAINT_WET_WORN", PAINT_WET_WORN),
        ("SP_SEAL_ALBEDO", SEAL_ALBEDO),
        ("SP_SEAL_ALBEDO_AGED", SEAL_ALBEDO_AGED),
        ("SP_SEAL_ROUGH", SEAL_ROUGH),
        ("SP_SEAL_ROUGH_AGED", SEAL_ROUGH_AGED),
        ("SP_SEAL_PROUD_M", SEAL_PROUD_M),
        ("SP_CRACK_OCCLUSION", CRACK_OCCLUSION),
        ("SP_PAINT_WORN", PAINT_WORN),
        ("SP_PAINT_WORN_OLD", PAINT_WORN_OLD),
        ("SP_PAINT_EDGE_M", PAINT_EDGE_M),
        ("SP_PAINT_ROUGH", PAINT_ROUGH),
        ("SP_PAINT_ROUGH_AGED", PAINT_ROUGH_AGED),
        ("SP_SETT_ALBEDO", SETT_ALBEDO),
        ("SP_BRICK_PAVER_ALBEDO", brick_paver_albedo()),
        ("SP_CONCRETE_PAVER_ALBEDO", CONCRETE_PAVER_ALBEDO),
        ("SW_WEB_CELL_M", WEAR_WEB_CELL_M),
        ("SW_WEB_ACROSS_SHARE", WEAR_WEB_ACROSS_SHARE),
        ("SW_WEB_ALONG_SHARE", WEAR_WEB_ALONG_SHARE),
        ("SW_WEB_PAD_SHARE", WEAR_WEB_PAD_SHARE),
        ("SW_HAIR_HALF_M", WEAR_HAIR_HALF_M),
        ("SW_OPEN_HALF_M", WEAR_OPEN_HALF_M),
        ("SW_WIDE_HALF_M", WEAR_WIDE_HALF_M),
        ("SW_OPEN_SHARE", WEAR_OPEN_SHARE),
        ("SW_WIDE_SHARE", WEAR_WIDE_SHARE),
        ("SW_CRACK_DARK", WEAR_CRACK_DARK),
        ("SW_SPALL_DARK", WEAR_SPALL_DARK),
        ("SW_MARGIN_M", WEAR_MARGIN_M),
        ("SW_MARGIN_DARK", WEAR_MARGIN_DARK),
        ("SW_FATIGUE_CELL_M", WEAR_FATIGUE_CELL_M),
        ("SW_FATIGUE_SHARE", WEAR_FATIGUE_SHARE),
        ("SW_SEALED_SHARE", WEAR_SEALED_SHARE),
        ("SW_CRACK_FAR_M", WEAR_CRACK_FAR_M),
        ("SW_SEAL_HALF_M", WEAR_SEAL_HALF_M),
        ("SW_SEAL_ROUGH", WEAR_SEAL_ROUGH),
        ("SW_SEAL_ROUGH_AGED", WEAR_SEAL_ROUGH_AGED),
        ("SW_DRIP_CELL_M", WEAR_DRIP_CELL_M),
        ("SW_DRIP_DARK", WEAR_DRIP_DARK),
        ("RW_FRESH_TONE", RW_FRESH_TONE),
        ("RW_OXIDATION_YEARS", RW_OXIDATION_YEARS),
        ("RW_FILM_YEARS", RW_FILM_YEARS),
        ("RW_WEAR_YEARS", RW_WEAR_YEARS),
        ("RW_CAR_HALF_M", RW_CAR_HALF_M),
        ("RW_CAR_SIGMA_M", RW_CAR_SIGMA_M),
        ("RW_CAR_W", RW_CAR_W),
        ("RW_VAN_HALF_M", RW_VAN_HALF_M),
        ("RW_VAN_SIGMA_M", RW_VAN_SIGMA_M),
        ("RW_VAN_W", RW_VAN_W),
        ("RW_BUS_HALF_M", RW_BUS_HALF_M),
        ("RW_BUS_SIGMA_M", RW_BUS_SIGMA_M),
        ("RW_BUS_W", RW_BUS_W),
        ("RW_BUS_W_STOP", RW_BUS_W_STOP),
        ("RW_TRACK_NORM", RW_TRACK_NORM),
        ("RW_LIGHT", RW_LIGHT),
        ("RW_LINE_M", RW_LINE_M),
        ("RW_RUBBER", RW_RUBBER),
        ("RW_POLISH", RW_POLISH),
        ("RW_PBR_POLISH", RW_PBR_POLISH),
        ("RW_GLARE_SHARE", RW_GLARE_SHARE),
        ("RW_STOP_FADE_M", RW_STOP_FADE_M),
        ("RW_QUEUE_M", RW_QUEUE_M),
        ("RW_DRIP_HALF_M", RW_DRIP_HALF_M),
        ("RW_PATCH_CONTRAST", RW_PATCH_CONTRAST),
        ("RW_CRACK_START_YEARS", RW_CRACK_START_YEARS),
        ("RW_CRACK_FULL_YEARS", RW_CRACK_FULL_YEARS),
        ("SG_MACRO_SLOPE", GLARE_MACRO_SLOPE),
        ("SG_TOPS", GLARE_TOPS),
        ("SG_TOPS_WHEEL", GLARE_TOPS_WHEEL),
        ("SG_POLISH", GLARE_POLISH),
        ("SG_POLISH_WHEEL", GLARE_POLISH_WHEEL),
        ("SG_COAT_ROUGH", GLARE_COAT_ROUGH),
        ("SG_COAT_ROUGH_WHEEL", GLARE_COAT_ROUGH_WHEEL),
        ("SG_AGGREGATE_M", GLARE_AGGREGATE_M),
        ("SG_SETT_POLISH", GLARE_SETT_POLISH),
        ("SG_WIDE_MIN_M", GLARE_WIDE_MIN_M),
        ("SG_WIDE_MAX_M", GLARE_WIDE_MAX_M),
        ("SG_WIDE_MATTE", GLARE_WIDE_MATTE),
        ("SG_SETT_ROUGH", GLARE_SETT_ROUGH),
        ("SA_STONE_M", AGG_STONE_M),
        ("SA_AGED_TONE", AGG_AGED_TONE),
        ("SA_AGED_NEAR", AGG_AGED_NEAR),
        ("SA_AGED_FAR", AGG_AGED_FAR),
        ("SA_STONE_SHARE", AGG_STONE_SHARE),
        ("SA_GAP_MIN", AGG_GAP_MIN),
        ("SA_GAP_MAX", AGG_GAP_MAX),
        ("SA_EDGE", AGG_EDGE),
        ("SA_EXPOSED", AGG_EXPOSED),
        ("SA_EXPOSED_WHEEL", AGG_EXPOSED_WHEEL),
        ("SA_FILM_ALBEDO", AGG_FILM_ALBEDO),
        ("SA_MASTIC_ALBEDO", AGG_MASTIC_ALBEDO),
        ("SA_GREY", AGG_GREY),
        ("SA_DARK", AGG_DARK),
        ("SA_PALE", AGG_PALE),
        ("SA_RED", AGG_RED),
        ("SA_DARK_SHARE", AGG_DARK_SHARE),
        ("SA_PALE_SHARE", AGG_PALE_SHARE),
        ("SA_RED_SHARE", AGG_RED_SHARE),
        ("SA_TOP_ROUGH", AGG_TOP_ROUGH),
        ("SA_TOP_ROUGH_WHEEL", AGG_TOP_ROUGH_WHEEL),
        ("SA_FILM_ROUGH", AGG_FILM_ROUGH),
        ("SA_MASTIC_ROUGH", AGG_MASTIC_ROUGH),
        ("SA_FACET", AGG_FACET),
        ("SA_CROWN", AGG_CROWN),
        ("SA_ARRIS_SLOPE", AGG_ARRIS_SLOPE),
        ("SA_MASTIC_AO", AGG_MASTIC_AO),
        ("SA_SCAN_RELIEF_OUT", AGG_SCAN_RELIEF_OUT),
        ("WR_KERB_SQUARES", KERB_SEG_SQUARES),
        ("WR_KERB_JOINT_M", KERB_JOINT_HALF_M),
        ("WR_KERB_TONE", KERB_TONE),
        ("WR_KERB_YAW", KERB_YAW),
        ("WR_NOSE_MIN", KERB_NOSE_MIN),
        ("WR_NOSE_MAX", KERB_NOSE_MAX),
        ("WR_SPALL_CELL_M", KERB_SPALL_CELL_M),
        ("WR_SPALL_SHARE", KERB_SPALL_SHARE),
        ("WR_SPALL_MIN_M", KERB_SPALL_MIN_M),
        ("WR_SPALL_MAX_M", KERB_SPALL_MAX_M),
        ("WR_SPALL_LIGHT", KERB_SPALL_LIGHT),
        ("WR_SPALL_FRESH", KERB_SPALL_FRESH),
        ("WR_SPALL_DIRT", KERB_SPALL_DIRT),
        ("WR_TIDE_M", KERB_TIDE_M),
        ("WR_TIDE_DARK", KERB_TIDE_DARK),
        ("WR_JOINT_HALF_M", WALK_JOINT_HALF_M),
        ("WR_JOINT_DEPTH_M", WALK_JOINT_DEPTH_M),
        ("WR_NOSE_M", WALK_NOSE_M),
        ("WR_LIP_M", WALK_LIP_M),
        ("WR_HEAVE_M", WALK_HEAVE_M),
        ("WR_PATCH_SINK_M", WALK_PATCH_SINK_M),
        ("WR_FLOOR_TONE", WALK_FLOOR_TONE),
        ("WR_RISER_TONE", WALK_RISER_TONE),
        ("WR_SEAM_M", WALK_SEAM_M),
        ("WR_MARGIN_M", WALK_MARGIN_M),
        ("WR_MARGIN_TONE", WALK_MARGIN_TONE),
        ("WR_FLOOR_AO", WALK_FLOOR_AO),
        ("WR_RISER_AO", WALK_RISER_AO),
        ("WR_LIP_AO", WALK_LIP_AO),
        ("WR_T_MAX", WALK_T_MAX),
        ("SS_FILL_LOW", SETT_FILL_LOW),
        ("SS_FILL_HIGH", SETT_FILL_HIGH),
        ("SS_FILL_M", SETT_FILL_M),
        ("SS_SCAN_JOINT_LUMA", SETT_SCAN_JOINT_LUMA),
        ("SS_MOSS_COVER", SETT_MOSS_COVER),
        ("SS_FILL_AO", SETT_FILL_AO),
        ("SS_BLUR", SETT_BLUR),
        ("SS_STONE_M", SETT_STONE_M),
        ("SS_STONE_TONE", SETT_STONE_TONE),
        ("SS_CROWN_CLEAN", SETT_CROWN_CLEAN),
        ("SS_CROWN_POLISH", SETT_CROWN_POLISH),
        ("SS_PAVER_CONCRETE_M", PAVER_CONCRETE_STONE_M),
        ("SS_PAVER_BRICK_M", PAVER_BRICK_STONE_M),
        ("SS_PAVER_TONE", PAVER_STONE_TONE),
        ("SS_PAVER_GRAIN", PAVER_GRAIN_TONE),
        ("SS_PAVER_CROWN_CLEAN", PAVER_CROWN_CLEAN),
        ("SS_PAVER_CROWN_POLISH", PAVER_CROWN_POLISH),
        ("SS_PAVER_JOINT_FILL", PAVER_JOINT_FILL),
        ("SS_PAVER_JOINT_DARK", PAVER_JOINT_DARK),
        ("SS_PAVER_JOINT_AO", PAVER_JOINT_AO),
    ] {
        s.push_str(&format!("const {k}: f32 = {};\n", f(v)));
    }
    let v3 = |v: [f64; 3]| format!("vec3<f32>({}, {}, {})", f(v[0]), f(v[1]), f(v[2]));
    for (k, v) in [
        ("SA_GREY_TINT", AGG_GREY_TINT),
        ("SA_DARK_TINT", AGG_DARK_TINT),
        ("SA_PALE_TINT", AGG_PALE_TINT),
        ("SA_RED_TINT", AGG_RED_TINT),
        ("SS_SAND", SETT_SAND),
        ("SS_SOIL", SETT_SOIL),
        ("SS_MOSS", SETT_MOSS),
    ] {
        s.push_str(&format!("const {k}: vec3<f32> = {};\n", v3(v)));
    }
    // the layout's measured means between the tracks (0) and in them (1): every term over its mean
    for (i, (alb, rough, ao, tops)) in AGG_MEANS.iter().enumerate() {
        s.push_str(&format!("const SA_MEAN_ALB{i}: vec3<f32> = {};\n", v3(*alb)));
        s.push_str(&format!("const SA_MEAN_ROUGH{i}: f32 = {};\n", f(*rough)));
        s.push_str(&format!("const SA_MEAN_AO{i}: f32 = {};\n", f(*ao)));
        s.push_str(&format!("const SA_MEAN_TOPS{i}: f32 = {};\n", f(*tops)));
    }
    // (`--real-paving` / `--no-real-paving`, or localized `--real-switchbacks`) compile-time shader feature toggle and canonical IDs.
    // When off (default), emits empty 1-line stubs so default/agent/prop Metal shaders pay zero IR cost.
    let rp_on = real_paving() || (crate::look::shader_features().street & (crate::look::REAL_PAVING | crate::look::REAL_SWITCHBACKS) != 0);
    s.push_str(&format!("const SF_REAL_PAVING: bool = {rp_on};\n"));
    // (`--slab-pours`) the walk's measured pours
    s.push_str(&format!("const SF_SLAB_POURS: bool = {};\n", slab_pours()));
    s.push_str(&format!(
        "const SP_POUR_Q = array<f32, 9>({});\n",
        SLAB_POUR_Q.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", ")
    ));
    s.push_str(&format!("const SP_POUR_PATCH_SHARE: f32 = {SLAB_POUR_PATCH_SHARE:.6};\n"));
    s.push_str(&format!("const SP_POUR_RUN_HALF: f32 = {:.6};\n", 3f64.sqrt() * SLAB_POUR_RUN_CV));
    s.push_str(&format!("const SP_POUR_RUN_M: f32 = {SLAB_POUR_RUN_M:.6};\n"));
    // (`--brick-tone`) the brick pavers' measured colour (their albedo is SP_BRICK_PAVER_ALBEDO's)
    let bf = if brick_tone() { brick_tone_fix() } else { [1.0; 3] };
    s.push_str(&format!("const SF_BRICK_TONE: bool = {};\n", brick_tone()));
    s.push_str(&format!("const SP_BRICK_TONE_FIX: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n", bf[0], bf[1], bf[2]));
    // (`--market-corridor-look`) 1:1 vlog-referenced Market Street brick, asphalt & grazing facade calibration
    s.push_str(&format!("const SF_MARKET_CORRIDOR_LOOK: bool = {};\n", market_corridor_look()));
    // (`--lane-wear`) a green lane's measured tyre marks and relief
    s.push_str(&format!("const SF_LANE_WEAR: bool = {};\n", lane_wear()));
    s.push_str(&format!("const SP_LANE_STREAK_SHARE: f32 = {:.6};\n", lane_streak_share()));
    s.push_str(&format!("const SP_LANE_STREAK_HALF_M: f32 = {LANE_STREAK_HALF_M:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_TONE: vec2<f32> = vec2<f32>({:.6}, {:.6});\n", 1.0 - LANE_STREAK_DEPTH * (1.0 - LANE_STREAK_TONE[0]), 1.0 - LANE_STREAK_DEPTH * (1.0 - LANE_STREAK_TONE[1])));
    s.push_str(&format!("const SP_LANE_STREAK_SLOPE: f32 = {LANE_STREAK_SLOPE:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_RUN_M: f32 = {LANE_STREAK_RUN_M:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_CELL_M: f32 = {LANE_STREAK_CELL_M:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_START: f32 = {LANE_STREAK_START:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_LEN: vec2<f32> = vec2<f32>({:.6}, {:.6});\n", LANE_STREAK_LEN[0], LANE_STREAK_LEN[1]));
    s.push_str(&format!("const SP_LANE_STREAK_FADE_M: f32 = {LANE_STREAK_FADE_M:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_EXTENT: f32 = {:.6};\n", lane_streak_extent()));
    s.push_str(&format!("const SP_LANE_GRAIN: f32 = {LANE_GRAIN:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_SWAY_M: f32 = {LANE_STREAK_SWAY_M:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_SWAY_L: f32 = {LANE_STREAK_SWAY_L:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_WANDER_M: f32 = {LANE_STREAK_WANDER_M:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_WANDER_L: f32 = {LANE_STREAK_WANDER_L:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_LAY_MIN: f32 = {LANE_STREAK_LAY_MIN:.6};\n"));
    s.push_str(&format!("const SP_LANE_STREAK_BREAK_L: f32 = {LANE_STREAK_BREAK_L:.6};\n"));
    for (k, v) in [
        ("RP_PACKED_BIT", RP_PACKED_BIT),
        ("RP_MAT_CONCRETE_BROOM", RP_MAT_CONCRETE_BROOM),
        ("RP_MAT_CONCRETE_COMMERCIAL", RP_MAT_CONCRETE_COMMERCIAL),
        ("RP_MAT_CONCRETE_PAVERS", RP_MAT_CONCRETE_PAVERS),
        ("RP_MAT_BRICK_HERRINGBONE", RP_MAT_BRICK_HERRINGBONE),
        ("RP_MAT_BRICK_RUNNING_BOND", RP_MAT_BRICK_RUNNING_BOND),
        ("RP_MAT_GRANITE_SETT", RP_MAT_GRANITE_SETT),
        ("RP_MAT_COBBLESTONE", RP_MAT_COBBLESTONE),
        ("RP_MAT_GRAVEL", RP_MAT_GRAVEL),
        ("RP_MAT_COMPACTED", RP_MAT_COMPACTED),
        ("RP_MAT_ASPHALT_FRESH", RP_MAT_ASPHALT_FRESH),
        ("RP_MAT_ASPHALT_WORN", RP_MAT_ASPHALT_WORN),
        ("RP_MAT_ASPHALT_DAMAGED", RP_MAT_ASPHALT_DAMAGED),
        ("RP_CURB_CONCRETE", RP_CURB_CONCRETE),
        ("RP_CURB_GRANITE", RP_CURB_GRANITE),
        ("RP_CURB_FLUSH", RP_CURB_FLUSH),
    ] {
        s.push_str(&format!("const {k}: u32 = {v}u;\n"));
    }
    if rp_on {
        s.push_str(RP_WGSL_ACTIVE);
    } else {
        s.push_str(RP_WGSL_STUBS);
    }
    s
}

/// Zero-IR-overhead WGSL stubs emitted when `--real-paving` is off.
const RP_WGSL_STUBS: &str = r#"
fn rp_is_scored_concrete(pave_id: u32) -> bool { return true; }
fn rp_is_dark_charcoal_paver(tint: vec3<f32>, flags: u32) -> bool { return false; }
fn rp_block_concrete_tint(s: ptr<function, Surface>, world_xz: vec2<f32>, vseed: f32, fw: f32) {}
fn rp_paving_apply(s: ptr<function, Surface>, world: vec3<f32>, n_geom: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, fw: f32, pave_id: u32, vseed: f32, is_road: bool) {}
fn rp_brick_roadway_apply(s: ptr<function, Surface>, world: vec3<f32>, n_geom: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, fw: f32, road_uv: vec2<f32>, road_gx: vec2<f32>, road_gy: vec2<f32>, wheel_u: f32, gutter_d: f32, vseed: f32, dark_charcoal: bool) {}
fn rp_curb_apply(s: ptr<function, Surface>, world: vec3<f32>, face: bool, kd: f32, n_geom: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, fw: f32, curb_id: u32) -> f32 { return 0.0; }
"#;

/// Compact single-tap 4K CC0 paving & curb dispatch emitted only when `--real-paving` is active.
const RP_WGSL_ACTIVE: &str = r#"
fn rp_is_scored_concrete(pave_id: u32) -> bool {
    return pave_id == RP_MAT_CONCRETE_BROOM || pave_id == RP_MAT_CONCRETE_COMMERCIAL;
}

// Detect dark-charcoal weathered running-bond brick pavers (`#5c5d5a`, Fillmore Bridge sidewalks)
// via explicit `SSL_FLAG_DARK_PAVER` bit (`1 << 16`) or calibrated neutral dark-charcoal vertex
// tint (`sat < 0.18 && luma in 0.03..0.22`), leaving Lombard rose-burgundy clay brick untouched.
fn rp_is_dark_charcoal_paver(tint: vec3<f32>, flags: u32) -> bool {
    if ((flags & 65536u) != 0u) {
        return true;
    }
    let cmax = max(tint.r, max(tint.g, tint.b));
    let cmin = min(tint.r, min(tint.g, tint.b));
    let sat = (cmax - cmin) / max(cmax, 1e-4);
    let luma = dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722));
    return sat < 0.18 && luma > 0.03 && luma < 0.22;
}

// Deterministic per-block concrete pour tone, cement warmth, and roughness aging (~96 m noise cell,
// matching `sp_kerb_granite`'s block hash; not a street dimension) so adjacent city blocks read as
// distinct concrete pours rather than uniform copy-pasted grey strips.
fn rp_block_concrete_tint(s: ptr<function, Surface>, world_xz: vec2<f32>, vseed: f32, fw: f32) {
    let blk = floor(world_xz / 96.0);
    let h0 = select(st_hash(blk + vec2<f32>(19.3, 73.1)), fract(vseed * 7.31 + 0.17), vseed >= 0.0);
    let h1 = select(st_hash(blk + vec2<f32>(47.7, 11.9)), fract(vseed * 13.73 + 0.43), vseed >= 0.0);
    let h2 = st_hash(blk + vec2<f32>(83.1, 29.5));
    let keep = 1.0 - smoothstep(1.2, 4.5, fw);
    let tone = mix(0.91, 1.09, 0.65 * h0 + 0.35 * h2);
    let warm = (h1 - 0.5) * 0.07;
    let tint = vec3<f32>(1.0 + warm, 1.0, 1.0 - warm) * tone;
    (*s).albedo = (*s).albedo * mix(vec3<f32>(1.0), tint, keep);
    (*s).rough = clamp((*s).rough + (h0 - 0.5) * 0.08 * keep, 0.48, 0.98);
}

// Procedural fallback PBR result for laid masonry pavers (`BrickHerringbone`, `BrickRunningBond`,
// `GraniteSett`, `Cobblestone`, `ConcretePavers`) when 4K `external/cc0` scans are absent.
struct RpProc {
    alb: vec3<f32>,
    n_off: vec2<f32>,
    rough: f32,
    ao: f32,
};

// Crisp SF Market St red-terracotta clay pavers in true 45-deg 2:1 herringbone bond (~20 x 10 cm):
// deep dark sandy-charcoal mortar crevices, brick-edge bevel normals, per-brick kiln hue/value
// variation, fine fired-clay micro-grain roughness (0.68..0.88), and clean distance AA.
fn rp_proc_brick_herringbone(p: vec2<f32>, fw: f32) -> RpProc {
    let w = 0.10;
    let inv_s2 = 0.70710678;
    let rot = vec2<f32>(p.x + p.y, p.y - p.x) * inv_s2;
    let q = rot / w;
    let ix = floor(q.x);
    let iy = floor(q.y);
    let fx = q.x - ix;
    let fy = q.y - iy;
    let sum = ix + iy;
    let s = i32(round(sum - 4.0 * floor(sum * 0.25)));

    var bid = vec2<f32>(ix, iy);
    var bu = fx;
    var bv = fy;
    var horiz = true;
    if (s == 1) {
        bid = vec2<f32>(ix - 1.0, iy);
        bu = fx + 1.0;
        bv = fy;
        horiz = true;
    } else if (s == 2) {
        bid = vec2<f32>(ix, iy);
        bu = fy;
        bv = fx;
        horiz = false;
    } else if (s == 3) {
        bid = vec2<f32>(ix, iy - 1.0);
        bu = fy + 1.0;
        bv = fx;
        horiz = false;
    }

    let keep = 1.0 - smoothstep(0.012, 0.13, fw);
    let wob = (st_noise(p * 26.0 + vec2<f32>(2.3, 7.1)) - 0.5) * 0.0022 * keep;
    let du = min(bu, 2.0 - bu) * w;
    let dv = min(bv, 1.0 - bv) * w;
    let de = min(du, dv) + wob;

    let joint = (1.0 - smoothstep(0.0038, 0.0074 + 0.65 * fw, de)) * keep;
    let bevel = (1.0 - smoothstep(0.0064, 0.0165 + 0.60 * fw, de)) * (1.0 - joint) * keep;

    let h0 = st_hash(bid + vec2<f32>(11.3, 37.9));
    let h1 = st_hash(bid + vec2<f32>(53.7, 19.1));
    let h2 = st_hash(bid + vec2<f32>(89.3, 61.7));
    let h3 = st_hash(bid + vec2<f32>(29.1, 73.3));

    // Authentic fired SF Market St terracotta / sienna / ochre-brick clay palette.
    let c_terra = vec3<f32>(0.335, 0.118, 0.072);
    let c_sienna = vec3<f32>(0.245, 0.092, 0.060);
    let c_ochre = vec3<f32>(0.375, 0.158, 0.088);
    let c_clinker = vec3<f32>(0.168, 0.070, 0.052);
    var brick_c = mix(mix(c_sienna, c_terra, h0), c_ochre, h1 * 0.55);
    if (h2 > 0.84) {
        brick_c = mix(brick_c, c_clinker, 0.72);
    }
    // Fine fired-clay pore micro-grain and subtle pedestrian dusting.
    let clay_m = st_noise(p / 0.028 + vec2<f32>(4.1, 9.7)) - 0.5;
    let clay_f = st_noise(p / 0.010 + vec2<f32>(13.3, 2.9)) - 0.5;
    let grain = (clay_m * 0.60 + clay_f * 0.40) * keep;
    let macro_wear = 0.90 + 0.20 * st_noise(p / 4.8 + vec2<f32>(6.3, 1.7));
    brick_c = brick_c * (0.92 + 0.16 * h3) * (1.0 + 0.22 * grain) * macro_wear;

    let mortar_c = vec3<f32>(0.048, 0.043, 0.040) * (0.85 + 0.30 * st_noise(p * 42.0 + 3.1));
    // Area-weighted far-field brick + mortar mean so distant sidewalks stay rich terracotta without popping.
    let far_mean = vec3<f32>(0.265, 0.102, 0.064) * macro_wear;
    let near_alb = mix(brick_c, mortar_c, joint);
    let alb = mix(far_mean, near_alb, 0.20 + 0.80 * keep);

    // Crisp brick-edge bevel normal rotated back from the 45-deg herringbone frame + seating tilt.
    let gu = select(1.0, -1.0, bu < 1.0);
    let gv = select(1.0, -1.0, bv < 0.5);
    let edge_u = select(0.0, gu, du <= dv);
    let edge_v = select(0.0, gv, dv < du);
    let loc_g = select(vec2<f32>(edge_v, edge_u), vec2<f32>(edge_u, edge_v), horiz);
    let rx = vec2<f32>(inv_s2, -inv_s2);
    let ry = vec2<f32>(inv_s2, inv_s2);
    let world_g = rx * loc_g.x + ry * loc_g.y;
    let tilt = (vec2<f32>(h0, h1) - 0.5) * (0.065 * keep * (1.0 - joint));
    let g_bump = vec2<f32>(clay_m, clay_f) * (0.12 * keep * (1.0 - joint));
    let n_off = world_g * (0.44 * bevel) + tilt + g_bump;

    let brick_r = clamp(mix(0.70, 0.86, 0.55 * (1.0 - h2) + 0.45 * h1) + 0.08 * grain, 0.68, 0.88);
    let rough = mix(mix(0.80, brick_r, keep), 0.95, joint);
    let ao = mix(0.92, mix(0.97, 0.30, joint) * (1.0 - 0.10 * bevel), keep);
    return RpProc(alb, n_off, rough, ao);
}

// Staggered running-bond clay bricks (~20 x 10 cm) for `BrickRunningBond` fallback.
fn rp_proc_brick_running_bond(p: vec2<f32>, fw: f32) -> RpProc {
    let row = floor(p.y / 0.10);
    let fy = fract(p.y / 0.10);
    let stag = 0.5 * (row - 2.0 * floor(row * 0.5));
    let col_f = p.x / 0.20 + stag;
    let col = floor(col_f);
    let fx = col_f - col;
    let bid = vec2<f32>(col, row);
    let keep = 1.0 - smoothstep(0.012, 0.13, fw);
    let wob = (st_noise(p * 24.0 + vec2<f32>(4.7, 1.3)) - 0.5) * 0.0022 * keep;
    let du = min(fx, 1.0 - fx) * 0.20;
    let dv = min(fy, 1.0 - fy) * 0.10;
    let de = min(du, dv) + wob;
    let joint = (1.0 - smoothstep(0.0038, 0.0074 + 0.65 * fw, de)) * keep;
    let bevel = (1.0 - smoothstep(0.0064, 0.0165 + 0.60 * fw, de)) * (1.0 - joint) * keep;
    let h0 = st_hash(bid + vec2<f32>(17.3, 41.9));
    let h1 = st_hash(bid + vec2<f32>(63.1, 13.7));
    let clay_m = (st_noise(p / 0.026 + vec2<f32>(7.1, 3.3)) - 0.5) * keep;
    let macro_wear = 0.90 + 0.20 * st_noise(p / 5.2 + vec2<f32>(2.1, 8.4));
    let brick_c = mix(vec3<f32>(0.23, 0.088, 0.058), vec3<f32>(0.34, 0.125, 0.076), h0) * (0.90 + 0.20 * h1) * (1.0 + 0.20 * clay_m) * macro_wear;
    let mortar_c = vec3<f32>(0.052, 0.047, 0.044);
    let alb = mix(vec3<f32>(0.255, 0.098, 0.062) * macro_wear, mix(brick_c, mortar_c, joint), 0.20 + 0.80 * keep);
    let gx = select(0.0, select(1.0, -1.0, fx < 0.5), du <= dv);
    let gy = select(0.0, select(1.0, -1.0, fy < 0.5), dv < du);
    let n_off = vec2<f32>(gx, gy) * (0.42 * bevel) + (vec2<f32>(h0, h1) - 0.5) * (0.06 * keep * (1.0 - joint));
    let rough = mix(mix(0.80, clamp(0.72 + 0.14 * h1 + 0.06 * clay_m, 0.68, 0.88), keep), 0.95, joint);
    let ao = mix(0.92, mix(0.97, 0.32, joint) * (1.0 - 0.09 * bevel), keep);
    return RpProc(alb, n_off, rough, ao);
}

// Crisp Embarcadero grey granite cobblestone setts (~10 x 15 cm gently arched/staggered courses):
// varied cool/warm Sierra grey granite stones, salt-and-pepper mineral speckle, deep dark sand-joint
// crevices & AO, and pillowed split-granite micro-bevel normals.
fn rp_proc_granite_sett(p: vec2<f32>, fw: f32, warm_cobble: bool) -> RpProc {
    let keep = 1.0 - smoothstep(0.014, 0.14, fw);
    // Gentle hand-laid fan/arch course modulation matching Embarcadero promenade & median cobbles.
    let wave = 0.048 * sin(p.x * 1.15) * cos(p.y * 0.42);
    let row_f = (p.y + wave) / 0.10;
    let row = floor(row_f);
    let fy = row_f - row;
    let row_h = st_hash(vec2<f32>(row, 13.7));
    let stag = 0.5 * (row - 2.0 * floor(row * 0.5)) + (row_h - 0.5) * 0.32;
    let col_f = p.x / 0.15 + stag;
    let col = floor(col_f);
    let fx = col_f - col;
    let sid = vec2<f32>(col, row);

    let wob = (st_noise(p * 28.0 + vec2<f32>(5.1, 1.9)) - 0.5) * 0.0038 * keep;
    let du = min(fx, 1.0 - fx) * 0.15;
    let dv = min(fy, 1.0 - fy) * 0.10;
    let de = min(du, dv) + wob;

    let joint = (1.0 - smoothstep(0.0062, 0.0112 + 0.68 * fw, de)) * keep;
    let bevel = (1.0 - smoothstep(0.0095, 0.0255 + 0.65 * fw, de)) * (1.0 - joint) * keep;

    let h0 = st_hash(sid + vec2<f32>(19.3, 47.1));
    let h1 = st_hash(sid + vec2<f32>(71.7, 23.9));
    let h2 = st_hash(sid + vec2<f32>(37.1, 83.3));
    let h3 = st_hash(sid + vec2<f32>(91.9, 11.7));

    // Varied Sierra granite stones: cool blue-grey, neutral grey, quartz-pale, warm buff-grey, dark basaltic.
    let c_cool = vec3<f32>(0.152, 0.168, 0.190);
    let c_mid = vec3<f32>(0.205, 0.206, 0.202);
    let c_pale = vec3<f32>(0.278, 0.275, 0.266);
    let c_warm = vec3<f32>(0.232, 0.216, 0.194);
    let c_dark = vec3<f32>(0.118, 0.122, 0.128);
    var stone_c = mix(mix(c_cool, c_mid, h0), c_pale, smoothstep(0.45, 0.95, h1) * 0.72);
    stone_c = mix(stone_c, c_warm, smoothstep(0.55, 0.95, h2) * select(0.55, 0.85, warm_cobble));
    if (h3 > 0.83) {
        stone_c = mix(stone_c, c_dark, 0.68);
    }
    if (warm_cobble) {
        stone_c = stone_c * vec3<f32>(1.04, 0.98, 0.90);
    }

    // Granite salt-and-pepper mineral speckle (quartz & biotite flecks).
    let spk_c = st_noise(p / 0.017 + vec2<f32>(8.3, 14.1)) - 0.5;
    let spk_f = st_noise(p / 0.007 + vec2<f32>(3.7, 21.9)) - 0.5;
    let speckle = (spk_c * 0.55 + spk_f * 0.45) * keep;
    let macro_wear = 0.88 + 0.24 * st_noise(p / 6.0 + vec2<f32>(9.1, 4.3));
    stone_c = stone_c * (1.0 + 0.30 * speckle) * macro_wear;

    let sand_c = vec3<f32>(0.044, 0.042, 0.039) * (0.85 + 0.30 * st_noise(p * 38.0 + 1.7));
    let far_mean = select(vec3<f32>(0.165, 0.168, 0.172), vec3<f32>(0.175, 0.165, 0.150), warm_cobble) * macro_wear;
    let alb = mix(far_mean, mix(stone_c, sand_c, joint), 0.20 + 0.80 * keep);

    // Pillowed split-granite crown & micro-bevel normal.
    let gx = select(0.0, select(1.0, -1.0, fx < 0.5), du <= dv);
    let gy = select(0.0, select(1.0, -1.0, fy < 0.5), dv < du);
    let dome = vec2<f32>((fx - 0.5) * 0.14, (fy - 0.5) * 0.16) * keep * (1.0 - joint);
    let tilt = (vec2<f32>(h0, h2) - 0.5) * (0.11 * keep * (1.0 - joint));
    let g_bump = vec2<f32>(spk_c, spk_f) * (0.16 * keep * (1.0 - joint));
    let n_off = vec2<f32>(gx, gy) * (0.50 * bevel) + dome + tilt + g_bump;

    let crown_r = clamp(mix(0.54, 0.74, h1) + 0.08 * speckle, 0.48, 0.82);
    let rough = mix(mix(0.72, crown_r, keep), 0.95, joint);
    let ao = mix(0.88, mix(0.96, 0.26, joint) * (1.0 - 0.11 * bevel), keep);
    return RpProc(alb, n_off, rough, ao);
}

// Architectural interlocking concrete pavers (~20 x 20 cm) procedural fallback.
fn rp_proc_concrete_pavers(p: vec2<f32>, fw: f32) -> RpProc {
    let keep = 1.0 - smoothstep(0.014, 0.15, fw);
    let row = floor(p.y / 0.20);
    let fy = fract(p.y / 0.20);
    let col_f = p.x / 0.20 + 0.5 * (row - 2.0 * floor(row * 0.5));
    let col = floor(col_f);
    let fx = col_f - col;
    let pid = vec2<f32>(col, row);
    let du = min(fx, 1.0 - fx) * 0.20;
    let dv = min(fy, 1.0 - fy) * 0.20;
    let de = min(du, dv);
    let joint = (1.0 - smoothstep(0.0030, 0.0062 + 0.60 * fw, de)) * keep;
    let bevel = (1.0 - smoothstep(0.0055, 0.0135 + 0.55 * fw, de)) * (1.0 - joint) * keep;
    let h0 = st_hash(pid + vec2<f32>(13.1, 29.7));
    let h1 = st_hash(pid + vec2<f32>(59.3, 7.1));
    let grain = (st_noise(p / 0.024 + vec2<f32>(3.3, 8.9)) - 0.5) * keep;
    let paver_c = vec3<f32>(SP_CONCRETE_PAVER_ALBEDO) * mix(vec3<f32>(0.93, 0.94, 0.95), vec3<f32>(1.06, 1.04, 1.01), h0) * (1.0 + 0.16 * grain);
    let mortar_c = vec3<f32>(0.085, 0.082, 0.078);
    let alb = mix(vec3<f32>(SP_CONCRETE_PAVER_ALBEDO) * 0.94, mix(paver_c, mortar_c, joint), 0.20 + 0.80 * keep);
    let gx = select(0.0, select(1.0, -1.0, fx < 0.5), du <= dv);
    let gy = select(0.0, select(1.0, -1.0, fy < 0.5), dv < du);
    let n_off = vec2<f32>(gx, gy) * (0.34 * bevel) + (vec2<f32>(h0, h1) - 0.5) * (0.04 * keep * (1.0 - joint));
    let rough = mix(clamp(0.72 + 0.12 * h1 + 0.06 * grain, 0.64, 0.88), 0.94, joint);
    let ao = mix(0.94, mix(0.98, 0.42, joint) * (1.0 - 0.07 * bevel), keep);
    return RpProc(alb, n_off, rough, ao);
}

// Single-tap 4K CC0 dispatch (with rich procedural PBR fallback when `external/cc0` scans are absent)
// for all 12 canonical `PavingMaterial` classes.
fn rp_paving_apply(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n_geom: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    fw: f32,
    pave_id: u32,
    vseed: f32,
    is_road: bool,
) {
    var la: i32 = CC0_L_DIRTY_CONCRETE;
    var base_alb: vec3<f32> = vec3<f32>(0.30, 0.295, 0.285);
    var target_rough: f32 = 0.85;
    var uv_scale: f32 = 1.0;
    var n_str: f32 = 0.72;
    var blend_k: f32 = 0.88;

    switch (pave_id) {
        case RP_MAT_CONCRETE_BROOM: {
            la = CC0_L_DIRTY_CONCRETE;
            base_alb = vec3<f32>(0.34, 0.332, 0.318);
            target_rough = 0.86;
            n_str = 0.48;
            blend_k = 0.55;
        }
        case RP_MAT_CONCRETE_COMMERCIAL: {
            la = CC0_L_CONCRETE_FLOOR_WORN_001;
            base_alb = vec3<f32>(0.30, 0.295, 0.285);
            target_rough = 0.78;
            n_str = 0.56;
            blend_k = 0.65;
        }
        case RP_MAT_CONCRETE_PAVERS: {
            la = CC0_L_PATTERNED_CONCRETE_PAVERS;
            base_alb = vec3<f32>(SP_CONCRETE_PAVER_ALBEDO) * vec3<f32>(0.99, 0.98, 0.96);
            target_rough = 0.76;
            n_str = 0.85;
        }
        case RP_MAT_BRICK_HERRINGBONE: {
            la = CC0_L_HERRINGBONE_PAVEMENT;
            // Rich sun-baked Market St red-terracotta clay herringbone pavers.
            base_alb = vec3<f32>(SP_BRICK_PAVER_ALBEDO) * vec3<f32>(1.18, 0.50, 0.34);
            target_rough = 0.78;
            n_str = 1.0;
        }
        case RP_MAT_BRICK_RUNNING_BOND: {
            la = CC0_L_RED_BRICKS_04;
            // Weathered SF rose-burgundy clay stair & landing bricks (matching real Lombard stairs).
            base_alb = vec3<f32>(SP_BRICK_PAVER_ALBEDO) * vec3<f32>(0.68, 0.33, 0.32);
            target_rough = 0.80;
            uv_scale = 1.40;
            n_str = 0.94;
        }
        case RP_MAT_GRANITE_SETT: {
            la = CC0_L_COBBLESTONE_FLOOR_08;
            // Embarcadero speckled Sierra grey granite cobblestone setts.
            base_alb = vec3<f32>(SP_SETT_ALBEDO) * vec3<f32>(0.95, 0.98, 1.03);
            target_rough = 0.64;
            n_str = 1.05;
        }
        case RP_MAT_COBBLESTONE: {
            la = CC0_L_COBBLESTONE_FLOOR_08;
            base_alb = vec3<f32>(SP_SETT_ALBEDO) * vec3<f32>(1.02, 0.96, 0.88);
            target_rough = 0.74;
            uv_scale = 1.15;
            n_str = 1.0;
        }
        case RP_MAT_GRAVEL: {
            la = CC0_L_GRAVEL_FLOOR_03;
            base_alb = vec3<f32>(0.24, 0.23, 0.21);
            target_rough = 0.93;
            n_str = 0.82;
        }
        case RP_MAT_COMPACTED: {
            la = CC0_L_GRAVEL_FLOOR_03;
            base_alb = vec3<f32>(0.27, 0.235, 0.185);
            target_rough = 0.91;
            uv_scale = 0.85;
            n_str = 0.62;
        }
        case RP_MAT_ASPHALT_FRESH: {
            la = CC0_L_CLEAN_ASPHALT;
            base_alb = vec3<f32>(SP_ASPHALT_ALBEDO * 0.58) * vec3<f32>(0.97, 0.98, 1.01);
            target_rough = 0.76;
            n_str = 0.45;
            blend_k = select(0.75, 0.65, is_road);
        }
        case RP_MAT_ASPHALT_WORN: {
            la = CC0_L_WORN_ASPHALT;
            base_alb = vec3<f32>(SP_ASPHALT_ALBEDO) * vec3<f32>(0.98, 0.99, 1.01);
            target_rough = 0.84;
            n_str = 0.55;
            blend_k = select(0.70, 0.40, is_road);
        }
        case RP_MAT_ASPHALT_DAMAGED: {
            la = CC0_L_ROAD_DAMAGED;
            base_alb = vec3<f32>(SP_ASPHALT_ALBEDO * 0.88) * vec3<f32>(1.01, 0.99, 0.96);
            target_rough = 0.90;
            n_str = 0.80;
            blend_k = select(0.85, 0.72, is_road);
        }
        default: {
            return;
        }
    }

    let is_laid = !rp_is_scored_concrete(pave_id) && pave_id < RP_MAT_ASPHALT_FRESH;
    if (is_laid) {
        blend_k = 0.96;
    }

    let dist = length(frame.cam_pos.xyz - world);
    let near_k = 1.0 - smoothstep(CC0_EXTRA_FAR * 0.75, CC0_EXTRA_FAR * 1.15, dist);
    let macro_n = 0.92 + 0.16 * st_noise(world.xz / 14.0 + vseed * 9.0);
    var alb = base_alb * macro_n;
    var rough = target_rough;
    var ao = 1.0;

    if (near_k > 0.01 && cc0_on(CC0_RUN_STREET)) {
        let inv = cc0_linv(la) * uv_scale;
        let off = vec2<f32>(fract(vseed * 3.17), fract(vseed * 5.71)) * 0.25;
        let t = cc0_tap(world.xz * inv + off, dpx.xz * inv, dpy.xz * inv, la);
        let lm = cc0_lmean(la);
        let lx = cc0_lmisc(la);
        let rel = clamp(t.alb.rgb / max(lm.rgb, vec3<f32>(1e-3)), vec3<f32>(0.42), vec3<f32>(1.75));
        alb = alb * mix(vec3<f32>(1.0), rel, near_k);
        let ao_ratio = t.ao / max(lx.y, 0.05);
        rough = clamp(target_rough * mix(1.0, t.rough / max(lx.x, 0.05), 0.65 * near_k), 0.28, 0.98);
        ao = clamp(mix(1.0, ao_ratio, 0.82 * near_k), 0.30, 1.0);
        if (is_laid) {
            // Enhance brick/sett masonry character (zero extra texture taps): per-unit kiln/mineral
            // variation, deeply occluded sandy mortar joints, and foot-burnished crowns catching sun.
            let joint_k = (1.0 - smoothstep(0.62, 0.92, ao_ratio)) * near_k;
            let crown_k = smoothstep(0.88, 1.12, ao_ratio) * near_k;
            let unit_n = (st_noise(world.xz / 0.17 + vec2<f32>(3.7, 9.1)) - 0.5) * 2.0 * wx_keep(0.14, fw);
            let grain_n = (st_noise(world.xz / 0.032 + vec2<f32>(11.3, 4.7)) - 0.5) * 2.0 * wx_keep(0.03, fw);
            let is_brick = pave_id == RP_MAT_BRICK_HERRINGBONE || pave_id == RP_MAT_BRICK_RUNNING_BOND;
            let kiln_tint = select(
                vec3<f32>(1.0 + unit_n * 0.05, 1.0 + unit_n * 0.04, 1.0 + unit_n * 0.03),
                vec3<f32>(1.0 + unit_n * 0.10, 1.0 + unit_n * 0.04, 1.0 - unit_n * 0.06),
                is_brick,
            );
            alb = alb * kiln_tint * (1.0 + grain_n * 0.09) * (1.0 + 0.07 * crown_k);
            let mortar_col = select(
                vec3<f32>(0.24, 0.23, 0.21),
                select(vec3<f32>(0.18, 0.16, 0.14), vec3<f32>(0.220, 0.214, 0.206), pave_id == RP_MAT_BRICK_RUNNING_BOND),
                is_brick,
            );
            alb = mix(alb, mortar_col, joint_k * 0.45);
            rough = clamp(mix(rough * mix(1.0, 0.84, crown_k), 0.94, joint_k), 0.32, 0.98);
            ao = clamp(ao * (1.0 - 0.28 * joint_k), 0.26, 1.0);
            (*s).n = normalize(n_geom + vec3<f32>(t.n.x, 0.0, -t.n.y) * (n_str * near_k));
        } else {
            sp_lean(s, vec2<f32>(t.n.x, -t.n.y) * (n_str * near_k * blend_k));
        }
    } else if (is_laid) {
        if (pave_id == RP_MAT_BRICK_HERRINGBONE) {
            let pr = rp_proc_brick_herringbone(world.xz, fw);
            alb = pr.alb;
            rough = pr.rough;
            ao = pr.ao;
            (*s).n = normalize(n_geom + vec3<f32>(pr.n_off.x, 0.0, pr.n_off.y));
        } else if (pave_id == RP_MAT_BRICK_RUNNING_BOND) {
            let pr = rp_proc_brick_running_bond(world.xz, fw);
            alb = pr.alb;
            rough = pr.rough;
            ao = pr.ao;
            (*s).n = normalize(n_geom + vec3<f32>(pr.n_off.x, 0.0, pr.n_off.y));
        } else if (pave_id == RP_MAT_GRANITE_SETT || pave_id == RP_MAT_COBBLESTONE) {
            let pr = rp_proc_granite_sett(world.xz, fw, pave_id == RP_MAT_COBBLESTONE);
            alb = pr.alb;
            rough = pr.rough;
            ao = pr.ao;
            (*s).n = normalize(n_geom + vec3<f32>(pr.n_off.x, 0.0, pr.n_off.y));
        } else if (pave_id == RP_MAT_CONCRETE_PAVERS) {
            let pr = rp_proc_concrete_pavers(world.xz, fw);
            alb = pr.alb;
            rough = pr.rough;
            ao = pr.ao;
            (*s).n = normalize(n_geom + vec3<f32>(pr.n_off.x, 0.0, pr.n_off.y));
        } else {
            (*s).n = n_geom;
        }
    }

    (*s).albedo = mix((*s).albedo, alb, blend_k);
    (*s).rough = mix((*s).rough, rough, blend_k);
    if (is_laid) {
        (*s).ao = mix((*s).ao, ao, blend_k);
    } else {
        (*s).ao = (*s).ao * mix(1.0, ao, blend_k);
    }

    if (rp_is_scored_concrete(pave_id)) {
        rp_block_concrete_tint(s, world.xz, vseed, fw);
    }
}

// Curve-following 4K PBR running-bond paving brick blocks for brick carriageways (Lombard St
// 1000 block rose-burgundy clay when `dark_charcoal == false`) and dark-charcoal architectural
// bridge sidewalk pavers (`#5c5d5a` calibrated linear charcoal when `dark_charcoal == true`, e.g.
// Fillmore Bridge sidewalks): transverse running-bond courses (~21.5 x 10.5 cm) with PR #154
// anisotropic per-axis brick AA, crisp mortar joints, 4K `CC0_L_CONCRETE_FLOOR_WORN_001` mineral
// pore micro-grain & normal detail, and realistic roughness variation.
fn rp_brick_roadway_apply(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n_geom: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    fw: f32,
    road_uv: vec2<f32>,
    road_gx: vec2<f32>,
    road_gy: vec2<f32>,
    wheel_u: f32,
    gutter_d: f32,
    vseed: f32,
    dark_charcoal: bool,
) {
    let dist = length(frame.cam_pos.xyz - world);
    let near_k = 1.0 - smoothstep(CC0_EXTRA_FAR * 0.75, CC0_EXTRA_FAR * 1.15, dist);
    // Fall back cleanly to world-XZ derivatives if a plaza/sidewalk mesh omits strip UVs.
    let uv_valid = (abs(road_gx.x) + abs(road_gx.y) + abs(road_gy.x) + abs(road_gy.y)) > 1e-5;
    let eff_uv = select(world.xz, road_uv, uv_valid);
    let eff_gx = select(dpx.xz, road_gx, uv_valid);
    let eff_gy = select(dpy.xz, road_gy, uv_valid);
    // Anisotropic procedural footprint along course (`s`, 0.105 m) and transverse (`u`, 0.215 m)
    // brick axes so flat brick aprons/sidewalks viewed at shallow grazing angles (~5 deg from 15-25 m)
    // keep crisp individual running-bond blocks and mortar joints instead of blurring to flat mean.
    let fw_s = max(abs(eff_gx.x), abs(eff_gy.x));
    let fw_u = max(abs(eff_gx.y), abs(eff_gy.y));
    let keep_s = 1.0 - smoothstep(0.014, 0.105, fw_s);
    let keep_u = 1.0 - smoothstep(0.020, 0.200, fw_u);
    let keep = max(keep_s, keep_u);

    // Recover curve-aligned world-XZ tangent `(s_dir)` and across `(u_dir)` basis from screen derivatives.
    let det_r = dpx.x * dpy.z - dpx.z * dpy.x;
    var s_dir = vec2<f32>(1.0, 0.0);
    var u_dir = vec2<f32>(0.0, 1.0);
    if (abs(det_r) > 1e-10) {
        let g_s = vec2<f32>(eff_gx.x * dpy.z - eff_gy.x * dpx.z, dpx.x * eff_gy.x - dpy.x * eff_gx.x) / det_r;
        let g_u = vec2<f32>(eff_gx.y * dpy.z - eff_gy.y * dpx.z, dpx.x * eff_gy.y - dpy.x * eff_gx.y) / det_r;
        let ls = length(g_s);
        let lu = length(g_u);
        if (ls > 1e-4) { s_dir = g_s / ls; }
        if (lu > 1e-4) { u_dir = g_u / lu; }
    }

    // 1-brick longitudinal header/soldier border course along both concrete curbs (`gutter_d < 0.22 m`),
    // transitioning cleanly into transverse running-bond paving brick blocks (`0.105 m` course along `s`,
    // `0.215 m` length across `u`, half-brick staggered per course).
    let is_border = gutter_d >= 0.0 && gutter_d < 0.22;
    var bid = vec2<f32>(0.0, 0.0);
    var du = 0.0;
    var dv = 0.0;
    var gs = 0.0;
    var gu = 0.0;
    if (is_border) {
        let side_id = select(-1000.0, 1000.0, eff_uv.y >= 0.0);
        let row_b = floor(eff_uv.x / 0.105);
        let fs_b = fract(eff_uv.x / 0.105);
        let fu_b = clamp(gutter_d / 0.22, 0.0, 1.0);
        bid = vec2<f32>(row_b, side_id);
        dv = min(fs_b, 1.0 - fs_b) * 0.105;
        du = min(fu_b, 1.0 - fu_b) * 0.22;
        gs = select(1.0, -1.0, fs_b < 0.5);
        let curb_out = select(-1.0, 1.0, eff_uv.y >= 0.0);
        gu = select(-curb_out, curb_out, fu_b < 0.5);
    } else {
        let row = floor(eff_uv.x / 0.105);
        let fs = fract(eff_uv.x / 0.105);
        let stag = 0.5 * (row - 2.0 * floor(row * 0.5));
        let col_f = eff_uv.y / 0.215 + stag;
        let col = floor(col_f);
        let fu = col_f - col;
        bid = vec2<f32>(row, col);
        dv = min(fs, 1.0 - fs) * 0.105;
        du = min(fu, 1.0 - fu) * 0.215;
        gs = select(1.0, -1.0, fs < 0.5);
        gu = select(1.0, -1.0, fu < 0.5);
    }

    let wob = (st_noise(eff_uv * 24.0 + vec2<f32>(3.1, 7.7)) - 0.5) * 0.0022 * keep;
    let joint_s = (1.0 - smoothstep(0.0040, 0.0082 + 0.55 * fw_s, dv + wob)) * keep_s;
    let joint_u = (1.0 - smoothstep(0.0040, 0.0082 + 0.55 * fw_u, du + wob)) * keep_u;
    let joint = max(joint_s, joint_u);
    let bevel_s = (1.0 - smoothstep(0.0072, 0.0185 + 0.50 * fw_s, dv + wob)) * (1.0 - joint) * keep_s;
    let bevel_u = (1.0 - smoothstep(0.0072, 0.0185 + 0.50 * fw_u, du + wob)) * (1.0 - joint) * keep_u;
    let bevel = max(bevel_s, bevel_u);

    let h0 = st_hash(bid + vec2<f32>(17.3, 41.9));
    let h1 = st_hash(bid + vec2<f32>(63.1, 13.7));
    let h2 = st_hash(bid + vec2<f32>(91.7, 29.3));
    let h3 = st_hash(bid + vec2<f32>(31.1, 79.1));

    var brick_c: vec3<f32>;
    if (dark_charcoal) {
        // Fillmore Bridge weathered dark-charcoal interlocking concrete/clay pavers (`#5c5d5a`,
        // linear ~0.107, 0.110, 0.102): graphite, basalt, warm weathered ash, and foot-burnished slate.
        let c_base = vec3<f32>(0.106, 0.109, 0.103);
        let c_dark = vec3<f32>(0.078, 0.080, 0.078);
        let c_warm = vec3<f32>(0.124, 0.122, 0.112);
        let c_cool = vec3<f32>(0.092, 0.097, 0.100);
        let c_worn = vec3<f32>(0.136, 0.138, 0.132);
        brick_c = mix(mix(c_dark, c_base, h0), c_warm, h1 * 0.42);
        if (h2 > 0.76) {
            brick_c = mix(brick_c, c_cool, 0.62);
        } else if (h2 < 0.16) {
            brick_c = mix(brick_c, c_worn, 0.52);
        }
    } else {
        // Authentic weathered Lombard Street clay brick palette (measured against real eye-level photos):
        // deeper rose-burgundy, muted rust-brown, warm terracotta accents, kiln-burned plum clinkers, and dusty-rose.
        let c_rose = vec3<f32>(0.158, 0.068, 0.066);
        let c_rust = vec3<f32>(0.122, 0.056, 0.056);
        let c_terra = vec3<f32>(0.188, 0.076, 0.066);
        let c_plum = vec3<f32>(0.082, 0.046, 0.052);
        let c_dust = vec3<f32>(0.194, 0.106, 0.102);
        brick_c = mix(mix(c_rust, c_rose, h0), c_terra, h1 * 0.45);
        if (h2 > 0.76) {
            brick_c = mix(brick_c, c_plum, 0.70);
        } else if (h2 < 0.15) {
            brick_c = mix(brick_c, c_dust, 0.55);
        }
    }

    let macro_wear = 0.91 + 0.18 * st_noise(eff_uv / 5.4 + vec2<f32>(vseed * 7.0 + 2.3, 4.9));
    let clay_m = (st_noise(eff_uv / 0.028 + vec2<f32>(4.1, 9.7)) - 0.5) * keep;
    let clay_f = (st_noise(eff_uv / 0.011 + vec2<f32>(13.3, 2.9)) - 0.5) * keep;
    brick_c = brick_c * (0.91 + 0.18 * h3) * (1.0 + 0.16 * (clay_m * 0.6 + clay_f * 0.4)) * macro_wear;

    // Mortar joints: pale dusty warm-grey sand on Lombard; crisp recessed dark polymeric-sand mortar on Fillmore.
    let mortar_n = 0.88 + 0.24 * st_noise(eff_uv * 36.0 + vec2<f32>(5.1, 2.3));
    let mortar_c = select(vec3<f32>(0.228, 0.222, 0.214), vec3<f32>(0.048, 0.048, 0.046), dark_charcoal) * mortar_n;

    var rough = mix(clamp(select(0.72, 0.70, dark_charcoal) + 0.15 * h1 + 0.06 * clay_m, 0.66, 0.88), 0.95, joint);
    var ao = mix(0.95, mix(0.98, select(0.54, 0.40, dark_charcoal), joint) * (1.0 - 0.10 * bevel), keep);

    // World-space brick-edge bevel + per-brick seating micro-tilt + mineral pore grain normal.
    let bevel_xz = (s_dir * (gs * bevel_s) + u_dir * (gu * bevel_u)) * 0.46;
    let tilt_xz = (s_dir * (h0 - 0.5) + u_dir * (h1 - 0.5)) * (0.065 * keep * (1.0 - joint));
    var n_pert = bevel_xz + tilt_xz + (s_dir * clay_m + u_dir * clay_f) * (0.10 * keep * (1.0 - joint));

    // Blend monolithic 4K scanned mineral pore relief (`CC0_L_CONCRETE_FLOOR_WORN_001` — no wall-brick
    // sub-seams!) onto each individual paving brick face for authentic fired-clay/paver micro-grain.
    if (near_k > 0.01 && cc0_on(CC0_RUN_STREET)) {
        let la = CC0_L_CONCRETE_FLOOR_WORN_001;
        let inv = cc0_linv(la) * 1.90;
        let t = cc0_tap(eff_uv * inv + vec2<f32>(0.17, 0.43), eff_gx * inv, eff_gy * inv, la);
        let lm = cc0_lmean(la);
        let lx = cc0_lmisc(la);
        let rel = clamp(t.alb.rgb / max(lm.rgb, vec3<f32>(1e-3)), vec3<f32>(0.68), vec3<f32>(1.32));
        brick_c = brick_c * mix(vec3<f32>(1.0), rel, 0.30 * near_k);
        rough = clamp(rough * mix(1.0, t.rough / max(lx.x, 0.05), 0.38 * near_k * (1.0 - joint)), 0.58, 0.96);
        ao = clamp(ao * mix(1.0, clamp(t.ao / max(lx.y, 0.05), 0.72, 1.05), 0.32 * near_k * (1.0 - joint)), 0.36, 1.0);
        n_pert = n_pert + (s_dir * t.n.x + u_dir * (-t.n.y)) * (0.36 * near_k * (1.0 - joint));
    }

    // Subtle downhill rubber wheel-track patina along the dual car wheel ruts + gutter dust along curbs.
    let wheel_dt = abs(abs(wheel_u) - 0.42);
    let wheel_k = select(0.0, exp(-(wheel_dt * wheel_dt) / 0.048), wheel_u > -1.5);
    let curb_dust = select(0.0, (1.0 - smoothstep(0.0, 0.28, gutter_d)) * 0.24, gutter_d >= 0.0);

    let near_alb = mix(brick_c, mortar_c, joint);
    let far_mean = select(vec3<f32>(0.146, 0.074, 0.074), vec3<f32>(0.102, 0.104, 0.099), dark_charcoal) * macro_wear;
    var alb = mix(far_mean, near_alb, 0.22 + 0.78 * keep);
    alb = alb * (1.0 - 0.09 * wheel_k) * mix(vec3<f32>(1.0), vec3<f32>(0.86, 0.85, 0.82), curb_dust);
    rough = clamp(rough * (1.0 - 0.10 * wheel_k) + 0.06 * curb_dust, 0.54, 0.97);

    (*s).albedo = mix((*s).albedo, alb, 0.97);
    (*s).rough = mix((*s).rough, rough, 0.96);
    (*s).ao = mix((*s).ao, ao, 0.96);
    (*s).n = normalize(n_geom + vec3<f32>(n_pert.x, 0.0, n_pert.y));
}

// Single-tap 4K CC0 curb material dispatch (`ConcreteCurb`, `GraniteCurb`, `FlushCurb`).
// Returns granite weight (`0.0..=1.0`) for `sp_kerb_wet`.
fn rp_curb_apply(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    face: bool,
    kd: f32,
    n_geom: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    fw: f32,
    curb_id: u32,
) -> f32 {
    if (curb_id == RP_CURB_CONCRETE) {
        return 0.0;
    }
    let dist = length(frame.cam_pos.xyz - world);
    let near_k = 1.0 - smoothstep(CC0_EXTRA_FAR * 0.65, CC0_EXTRA_FAR, dist);
    let la = select(CC0_L_GRANITE_WALL, CC0_L_PATTERNED_CONCRETE_PAVERS, curb_id == RP_CURB_FLUSH);

    var p = world.xz;
    var gx = dpx.xz;
    var gy = dpy.xz;
    if (abs(n_geom.y) < 0.6) {
        if (abs(n_geom.x) > abs(n_geom.z)) {
            p = world.zy;
            gx = dpx.zy;
            gy = dpy.zy;
        } else {
            p = world.xy;
            gx = dpx.xy;
            gy = dpy.xy;
        }
    }

    if (near_k > 0.01 && cc0_on(CC0_RUN_STREET)) {
        let inv = cc0_linv(la) * select(1.4, 1.0, curb_id == RP_CURB_FLUSH);
        let t = cc0_tap(p * inv, gx * inv, gy * inv, la);
        let lm = cc0_lmean(la);
        let lx = cc0_lmisc(la);
        let rel = clamp(t.alb.rgb / max(lm.rgb, vec3<f32>(1e-3)), vec3<f32>(0.55), vec3<f32>(1.55));
        (*s).albedo = (*s).albedo * mix(vec3<f32>(1.0), rel, 0.72 * near_k);
        (*s).ao = (*s).ao * mix(1.0, clamp(t.ao / max(lx.y, 0.05), 0.50, 1.0), 0.65 * near_k);
    }

    if (curb_id == RP_CURB_GRANITE) {
        let keep = wx_keep(0.014, fw);
        let macro_n = st_noise(world.xz / 1.85 + vec2<f32>(4.3, 9.1));
        let cryst = mix(0.5, st_noise(world.xz / 0.022 + world.y * 28.0 + vec2<f32>(1.7, 5.3)), keep);
        let tone = mix(vec3<f32>(0.93, 0.95, 0.99), vec3<f32>(1.03, 1.01, 0.97), macro_n);
        (*s).albedo = (*s).albedo * tone * (0.91 + 0.18 * cryst);
        let worn_top = select(0.18, 0.0, face);
        let dry_t = clamp(0.22 + 0.72 * cryst - worn_top, 0.0, 1.0);
        (*s).rough = mix((*s).rough, mix(SP_GRANITE_DRY_MIN, SP_GRANITE_DRY_MAX, dry_t), 0.88);
        return 1.0;
    }

    (*s).albedo = (*s).albedo * vec3<f32>(0.96, 0.95, 0.93);
    (*s).rough = clamp(mix((*s).rough, 0.78, 0.6), 0.45, 0.95);
    return 0.0;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_come_from_the_standards_table() {
        let d = dims();
        let t = eo_data::CaStandards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        assert_eq!(d.lane_m, t.metric("travel-lane-width-state-highway-urban-low-speed-min").unwrap());
        assert_eq!(d.parking_m, t.metric_key("parking-space-marking-layout", "laneWidth").unwrap());
        assert_eq!(d.vehicle_m, t.metric("vehicle-width-max").unwrap());
        assert!(d.lane_m > d.parking_m && d.parking_m > 0.0 && d.vehicle_m > SP_TRACK_FLOOR, "{d:?}");
    }

    const SP_TRACK_FLOOR: f64 = 1.0;

    #[test]
    fn constants_are_generated() {
        let w = wgsl();
        for k in ["SP_ASPHALT_ALBEDO", "SP_LANE_M", "SP_PARKING_M", "SP_TRACK_M", "SP_ARRIS_SHARE", "SP_PAVE_DEPTH", "SP_HEX_CELL", "SP_POND_DRAIN_M", "SP_WET_DARKEN"] {
            assert!(w.contains(&format!("const {k}: f32 = ")), "{k}");
        }
        assert!((0.10..=0.18).contains(&ASPHALT_ALBEDO), "inside the weathered band");
    }

    /// The sealant is darker and smoother than the road it seals (the tar
    /// snakes catch the sky), fresh more than aged; the open spaces' paving
    /// sits inside its materials' measured bands, darker than its display tones.
    #[test]
    fn sealant_and_paving_are_their_materials() {
        assert!(SEAL_ALBEDO < SEAL_ALBEDO_AGED && SEAL_ALBEDO_AGED < ASPHALT_ALBEDO);
        assert!(SEAL_ROUGH < ASPHALT_ROUGH_POLISHED && SEAL_ROUGH < SEAL_ROUGH_AGED && SEAL_ROUGH_AGED < ASPHALT_ROUGH);
        assert!(SEAL_PROUD_M > 0.0015 && SEAL_PROUD_M < 0.0032, "1/16-1/8 in");
        assert!(PAINT_WORN < PAINT_WORN_OLD && PAINT_WORN_OLD < 0.5);
        assert!(PAINT_ROUGH < PAINT_ROUGH_AGED && PAINT_ROUGH_AGED <= ASPHALT_ROUGH_POLISHED);
        // (`--matte-wheel-paths`) still polished, short of the open binder
        assert!(ASPHALT_ROUGH_POLISHED < ASPHALT_ROUGH_POLISHED_MATTE && ASPHALT_ROUGH_POLISHED_MATTE < ASPHALT_ROUGH);
        for a in [SETT_ALBEDO, BRICK_PAVER_ALBEDO, CONCRETE_PAVER_ALBEDO] {
            assert!((0.2..=0.4).contains(&a), "{a}");
        }
        let w = wgsl();
        for k in ["SP_SEAL_ALBEDO", "SP_SEAL_ROUGH", "SP_CRACK_OCCLUSION", "SP_PAINT_WORN", "SP_SETT_ALBEDO"] {
            assert!(w.contains(&format!("const {k}: f32 = ")), "{k}");
        }
    }

    /// (`--street-wear`, `--street-glare`) The distress and the polished tops
    /// inside their sources' bands: an overband 50-80 mm across, fatigue's pieces
    /// under LTPP's 0.3 m, under half the web sealed, the open cracks from a
    /// hairline to LTPP's moderate severity; the tops' layer smoother than
    /// the road and its wheel paths no rougher than the street pass's polish,
    /// its share the plan's at normal view and growing toward grazing.
    #[test]
    fn wear_and_glare_stay_in_their_bands() {
        assert!((0.025..=0.04).contains(&WEAR_SEAL_HALF_M), "{WEAR_SEAL_HALF_M}");
        assert!(WEAR_FATIGUE_CELL_M < 0.3 && WEAR_FATIGUE_SHARE < 0.5);
        assert!(WEAR_SEALED_SHARE > 0.2 && WEAR_SEALED_SHARE < 0.5);
        assert!(WEAR_SEAL_ROUGH < WEAR_SEAL_ROUGH_AGED && WEAR_SEAL_ROUGH_AGED < ASPHALT_ROUGH);
        assert!(WEAR_MARGIN_M > WEAR_WIDE_HALF_M && WEAR_MARGIN_M < 0.025 && WEAR_MARGIN_DARK < 0.5);
        assert!(WEAR_WEB_ALONG_SHARE < WEAR_WEB_ACROSS_SHARE && WEAR_WEB_ACROSS_SHARE <= 1.0 && WEAR_WEB_PAD_SHARE <= 1.0 && WEAR_DRIP_DARK < 0.6);
        assert!(2.0 * WEAR_HAIR_HALF_M * 1.4 <= 0.0032, "a hairline stays under 3 mm across (LTPP low severity)");
        assert!(WEAR_HAIR_HALF_M < WEAR_OPEN_HALF_M && WEAR_OPEN_HALF_M < WEAR_WIDE_HALF_M && 2.0 * WEAR_WIDE_HALF_M <= 0.019, "LTPP moderate: 6-19 mm");
        assert!(WEAR_OPEN_SHARE + WEAR_WIDE_SHARE < 0.5, "most of the web hairlines");
        assert!(GLARE_COAT_ROUGH_WHEEL <= GLARE_COAT_ROUGH && GLARE_COAT_ROUGH < ASPHALT_ROUGH && GLARE_COAT_ROUGH_WHEEL <= ASPHALT_ROUGH_POLISHED);
        assert!(GLARE_TOPS < GLARE_TOPS_WHEEL && GLARE_POLISH < GLARE_POLISH_WHEEL && GLARE_POLISH_WHEEL <= 1.0);
        let normal = glare_top_share(1.0, GLARE_MACRO_SLOPE, GLARE_TOPS);
        assert!((normal - GLARE_TOPS).abs() < 1e-9, "{normal}");
        let mut last = normal;
        for deg in [30.0f64, 60.0, 75.0, 85.0, 88.0] {
            let t = glare_top_share(deg.to_radians().cos(), GLARE_MACRO_SLOPE, GLARE_TOPS);
            assert!(t > last && t < 1.0, "{deg}: {t}");
            last = t;
        }
        let w = wgsl();
        for k in ["SW_WEB_CELL_M", "SW_HAIR_HALF_M", "SW_SEAL_HALF_M", "SW_DRIP_DARK", "SG_MACRO_SLOPE", "SG_COAT_ROUGH", "SG_SETT_ROUGH"] {
            assert!(w.contains(&format!("const {k}: f32 = ")), "{k}");
        }
    }

    /// (`--street-aggregate`) The layout's means: the stones, the binder film and
    /// the mastic average to a weathered asphalt's tone (LBNL: 0.10-0.18), the
    /// tracks' worn tops lighter and smoother than between them, the mastic's
    /// occlusion mild; a sample's stones cover what a dense mix shows.
    #[test]
    fn the_aggregate_averages_to_weathered_asphalt() {
        let (a0, r0, ao0, t0) = aggregate_means(AGG_EXPOSED, 0.0);
        let (a1, r1, ao1, t1) = aggregate_means(AGG_EXPOSED_WHEEL, 1.0);
        // the shader's constants are this measurement (AGG_MEANS, written out so the
        // startup does not run it)
        for (i, (a, r, ao, t)) in [(a0, r0, ao0, t0), (a1, r1, ao1, t1)].into_iter().enumerate() {
            let m = AGG_MEANS[i];
            assert!((0..3).all(|c| (m.0[c] - a[c]).abs() < 1e-6) && (m.1 - r).abs() < 1e-6 && (m.2 - ao).abs() < 1e-6 && (m.3 - t).abs() < 1e-6, "{i}: {a:?} {r} {ao} {t}");
        }
        let l = |a: [f64; 3]| 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
        assert!((0.08..=0.18).contains(&l(a0)), "{a0:?}");
        assert!(l(a1) > l(a0) && l(a1) < 0.2, "{a1:?}");
        assert!(r1 < r0 && r0 < AGG_MASTIC_ROUGH && r1 > AGG_TOP_ROUGH_WHEEL, "{r0} {r1}");
        assert!(ao0 > 0.85 && ao0 < 1.0 && (ao0 - ao1).abs() < 1e-9);
        assert!(t1 > t0 && t0 > 0.1 && t1 < 0.8, "{t0} {t1}");
        // the stones' cover (the mastic's occlusion is its complement)
        let cover = (ao0 - AGG_MASTIC_AO) / (1.0 - AGG_MASTIC_AO);
        assert!((0.4..=0.8).contains(&cover), "{cover}");
        assert!(AGG_TOP_ROUGH_WHEEL < AGG_TOP_ROUGH && AGG_TOP_ROUGH < AGG_FILM_ROUGH && AGG_FILM_ROUGH < AGG_MASTIC_ROUGH);
        // (`--aged-aggregate`) the grime keeps a share of each tone, and the tones fade out
        // over footprints of a tenth to a quarter of the pitch: before the layer's own fade begins
        assert!(AGG_AGED_TONE > 0.0 && AGG_AGED_TONE < 1.0);
        assert!(AGG_AGED_NEAR < AGG_AGED_FAR && AGG_AGED_FAR <= 0.3);
        let w = wgsl();
        for k in ["SA_STONE_M", "SA_MEAN_ALB0", "SA_MEAN_ROUGH1", "SA_MEAN_TOPS0", "SA_GREY_TINT", "SA_AGED_TONE", "SA_AGED_NEAR", "SA_AGED_FAR"] {
            assert!(w.contains(&format!("const {k}: ")), "{k}");
        }
    }

    /// (`--walk-relief`, `--plaza-setts`) The kerb's segments fall on the walk's
    /// scoring lines and stay inside cast kerbs' joint spacing; spalls are a
    /// sparse scatter of breaks a few centimetres to two decimetres long; the
    /// walk's lips stay under ADA's quarter inch but for heaved slabs, the groove
    /// narrower than its depth; the setts' fill lies between the scan's joint
    /// floor and its tops, its materials inside their measured bands.
    #[test]
    fn walk_relief_and_setts_fill_stay_in_their_bands() {
        let scoring = crate::cc0::scoring_pitch_m() as f64;
        assert!(scoring > 0.8 && scoring < 1.0, "{scoring}");
        let seg = scoring * KERB_SEG_SQUARES;
        assert!(KERB_SEG_SQUARES.fract() == 0.0 && (1.5..=4.5).contains(&seg), "{seg}");
        assert!(KERB_SPALL_SHARE < 0.5 && KERB_SPALL_MIN_M < KERB_SPALL_MAX_M && 2.0 * KERB_SPALL_MAX_M <= 0.25);
        assert!(KERB_SPALL_CELL_M * 0.2 > KERB_SPALL_MAX_M, "a spall stays inside its own cell");
        assert!(KERB_NOSE_MIN < 1.0 && KERB_NOSE_MAX > 1.0);
        assert!(WALK_LIP_M <= 0.00635 && WALK_HEAVE_M > 0.00635 && WALK_HEAVE_M < 0.03);
        assert!(2.0 * WALK_JOINT_HALF_M < WALK_JOINT_DEPTH_M && WALK_NOSE_M < 0.012);
        assert!(WALK_FLOOR_AO < WALK_RISER_AO && WALK_RISER_AO < WALK_LIP_AO && WALK_LIP_AO < 1.0);
        assert!(SETT_FILL_LOW >= 0.2 && SETT_FILL_LOW < SETT_FILL_HIGH && SETT_FILL_HIGH < 0.35, "over the scan's joint floor, under its stones' sides");
        let l = |a: [f64; 3]| 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
        assert!(l(SETT_SOIL) < l(SETT_SAND) && l(SETT_SAND) < 0.45 && l(SETT_SOIL) > 0.05);
        assert!(SETT_MOSS[1] > SETT_MOSS[0] && SETT_MOSS[1] > SETT_MOSS[2] && l(SETT_MOSS) < 0.1);
        assert!(PAVER_BRICK_STONE_M < PAVER_CONCRETE_STONE_M && PAVER_STONE_TONE > 0.0 && PAVER_STONE_TONE < 0.25);
        assert!(PAVER_GRAIN_TONE > 0.0 && PAVER_GRAIN_TONE < 0.15 && PAVER_CROWN_POLISH > 0.0 && PAVER_CROWN_POLISH < 0.5);
        assert!(PAVER_JOINT_AO > 0.2 && PAVER_JOINT_AO < 0.8 && PAVER_JOINT_FILL > 0.0 && PAVER_JOINT_FILL <= 1.0);
        let w = wgsl();
        for k in ["WR_KERB_SQUARES", "WR_SPALL_SHARE", "WR_JOINT_HALF_M", "WR_LIP_M", "SS_FILL_LOW", "SS_SAND", "SS_PAVER_CONCRETE_M", "SS_PAVER_JOINT_AO"] {
            assert!(w.contains(&format!("const {k}: ")), "{k}");
        }
    }

    /// The soaked asphalt comes back to the scans' aged asphalt (no lifted
    /// blacks in the rain), and puddles stand in ruts only past what drains.
    #[test]
    fn the_wet_street_is_the_film_s_tone_and_ruts_hold_water() {
        let wet = ASPHALT_ALBEDO * wet_darken();
        assert!((wet - crate::cc0::ASPHALT_ALBEDO as f64).abs() < 1e-6, "{wet}");
        assert!(wet_darken() < 1.0);
        // the deepest rut holds water in a long rain (fill 0.6) and an hour after it (0.45), the mean one only in the rain
        let deepest = RUT_M * 1.65;
        assert!(deepest > POND_DRAIN_M * (1.0 - 0.45) && deepest > POND_DRAIN_M * (1.0 - 0.6));
        assert!(RUT_M > POND_DRAIN_M * (1.0 - 0.6));
        // a mean rut stays under ASTM D6433's low-severity rutting (6 mm)
        assert!(RUT_M < 0.006);
        // wet kerb splash darkening, historic SF granite kerb bands, and wet crosswalk paint bands
        assert!((0.65..=0.78).contains(&KERB_WET_DARKEN), "{KERB_WET_DARKEN}");
        assert!(KERB_GRANITE_DRY_MIN >= 0.40 && KERB_GRANITE_DRY_MAX <= 0.80 && KERB_GRANITE_DRY_MIN < KERB_GRANITE_DRY_MAX);
        assert!(KERB_GRANITE_WET_MIN >= 0.25 && KERB_GRANITE_WET_MAX <= 0.48 && KERB_GRANITE_WET_MIN < KERB_GRANITE_WET_MAX);
        assert!((0.12..=0.18).contains(&PAINT_WET_GLOSS) && (0.32..=0.42).contains(&PAINT_WET_WORN));
        let w = wgsl();
        for k in ["SP_KERB_WET_DARKEN", "SP_GRANITE_DRY_MIN", "SP_GRANITE_WET_MAX", "SP_PAINT_WET_GLOSS", "SP_PAINT_WET_WORN"] {
            assert!(w.contains(&format!("const {k}: f32 = ")), "{k}");
        }
    }

    /// (`--lane-wear`) the mark model drawn as the shader draws it comes to the photograph's
    /// density across the lane (16 marks a metre, photo C), each mark's tone inside the measured
    /// pair; off by default; the city street shader validates with it on and off.
    #[test]
    fn lane_wear_model_matches_the_measurement() {
        use crate::look::{CITY_STREET, ShaderFeatures, city_shader_source_class, with_shader_features};
        let share = lane_streak_share();
        assert!(share > 0.0 && share < 1.0, "share {share}");
        assert!(LANE_STREAK_TONE[1] < LANE_STREAK_TONE[0] && LANE_STREAK_TONE[0] < 1.0);
        // count marks under a line across a 1.5 m lane at random places along it: two bundles,
        // one mark in `share` of the cells, present where its extent covers the line
        let mut seed = 777u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let (width, trials) = (1.5, 40_000);
        let cells = (width / LANE_STREAK_CELL_M).round() as usize;
        let mut marks = 0usize;
        for _ in 0..trials {
            let lu = r() * LANE_STREAK_RUN_M;
            for _bundle in 0..2 {
                for _ in 0..cells {
                    if r() < share {
                        let a0 = r() * LANE_STREAK_START * LANE_STREAK_RUN_M;
                        let a1 = a0 + (LANE_STREAK_LEN[0] + r() * (LANE_STREAK_LEN[1] - LANE_STREAK_LEN[0])) * LANE_STREAK_RUN_M;
                        let f = LANE_STREAK_FADE_M;
                        let s = |e0: f64, e1: f64, x: f64| {
                            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                            t * t * (3.0 - 2.0 * t)
                        };
                        if s(a0, a0 + f, lu) * (1.0 - s(a1 - f, a1, lu)) > 0.5 {
                            marks += 1;
                        }
                    }
                }
            }
        }
        let per_m = marks as f64 / trials as f64 / width;
        assert!((per_m - LANE_STREAK_PER_M).abs() < 1.5, "model {per_m:.2} marks/m vs measured {LANE_STREAK_PER_M}");
        assert!(!lane_wear(), "--lane-wear is opt-in");
        for on in [false, true] {
            with_lane_wear(on, || {
                assert!(wgsl().contains(&format!("const SF_LANE_WEAR: bool = {on};")));
                with_shader_features(ShaderFeatures { street_pbr: true, ..ShaderFeatures::NONE }, || {
                    let src = city_shader_source_class(CITY_STREET);
                    let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("lane-wear {on}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("lane-wear {on}: {e:?}"));
                    assert!(src.contains("sp_lane_wear(&s,"));
                });
            });
        }
    }

    /// (`--slab-pours`) the measured table: rising, mean 1 (the walk's mean albedo kept, so the
    /// validator's ranges and the asphalt-to-walk ratio hold), and the model's slab-to-slab spread
    /// near the photographs' pooled 0.275 (R2 + B); off by default; the city street shader
    /// validates with it on and off.
    #[test]
    fn slab_pours_model_matches_the_measurement() {
        use crate::look::{CITY_STREET, ShaderFeatures, WALK_RELIEF, city_shader_source_class, with_shader_features};
        assert!(SLAB_POUR_Q.windows(2).all(|w| w[0] < w[1]));
        let n = 200_000;
        let mean = (0..n).map(|i| slab_pour_q((i as f64 + 0.5) / n as f64)).sum::<f64>() / n as f64;
        assert!((mean - 1.0).abs() < 0.01, "table mean {mean}");
        // the model drawn as the shader draws it (a cheap LCG for the hashes): runs of tones, a share apart
        let mut seed = 12345u64;
        let mut u = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let half = 3f64.sqrt() * SLAB_POUR_RUN_CV;
        let mut v = Vec::new();
        for _ in 0..20_000 {
            let run = slab_pour_q(u());
            for _ in 0..5 {
                v.push(if u() < SLAB_POUR_PATCH_SHARE { slab_pour_q(u()) } else { run * (1.0 + (2.0 * u() - 1.0) * half) });
            }
        }
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let cv = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / m;
        assert!((cv - 0.275).abs() < 0.04, "model cv {cv} vs measured 0.275");
        assert!(!slab_pours(), "--slab-pours is opt-in");
        for on in [false, true] {
            with_slab_pours(on, || {
                assert!(wgsl().contains(&format!("const SF_SLAB_POURS: bool = {on};")));
                with_shader_features(ShaderFeatures { street_pbr: true, street: WALK_RELIEF, ..ShaderFeatures::NONE }, || {
                    let src = city_shader_source_class(CITY_STREET);
                    let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("slab-pours {on}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("slab-pours {on}: {e:?}"));
                    assert!(src.contains("fn sp_pour_tone("));
                });
            });
        }
    }

    /// (`--brick-tone`) the readings are luminance-normalised, the real brick sits in its measured
    /// band against its concrete and ours is more orange; the fix keeps the tone's luminance and
    /// moves its B/R by real over ours; the albedo is the measured lightness of the aged walk's;
    /// off by default, the shader constants follow the switch and the street shader validates both ways.
    #[test]
    fn brick_tone_matches_the_measurement() {
        use crate::look::{CITY_STREET, ShaderFeatures, PLAZA_SETTS, city_shader_source_class, with_shader_features};
        let y = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let br = |c: [f64; 3]| c[2] / c[0];
        for c in [BRICK_OVER_CONCRETE_REAL, BRICK_OVER_KERB_OURS, BRICK_OVER_KERB_OURS_PASS2] {
            assert!((y(c) - 1.0).abs() < 0.04, "{c:?}");
        }
        assert!(br(BRICK_OVER_CONCRETE_REAL) > 0.33 && br(BRICK_OVER_CONCRETE_REAL) < 0.51);
        assert!(br(BRICK_OVER_KERB_OURS) < 0.33);
        assert!(BRICK_OVER_CONCRETE_Y_REAL > 0.40 && BRICK_OVER_CONCRETE_Y_REAL < 0.61);
        let t = plaza_brick_linear();
        let x = brick_tone_fix();
        let tx: [f64; 3] = std::array::from_fn(|i| t[i] * x[i]);
        assert!((y(tx) - y(t)).abs() < 1e-9);
        // each pass moves B/R and G/R by real over that pass's reading
        let gr = |c: [f64; 3]| c[1] / c[0];
        let want = br(t) * br(BRICK_OVER_CONCRETE_REAL) / br(BRICK_OVER_KERB_OURS) * br(BRICK_OVER_CONCRETE_REAL) / br(BRICK_OVER_KERB_OURS_PASS2);
        let want_g = gr(t) * gr(BRICK_OVER_CONCRETE_REAL) / gr(BRICK_OVER_KERB_OURS) * gr(BRICK_OVER_CONCRETE_REAL) / gr(BRICK_OVER_KERB_OURS_PASS2);
        assert!((gr(tx) - want_g).abs() < 1e-9, "{} vs {want_g}", gr(tx));
        // the first pass left green short (G/R under the real's) and B/R in the real band
        assert!(gr(BRICK_OVER_KERB_OURS_PASS2) < gr(BRICK_OVER_CONCRETE_REAL));
        assert!((br(BRICK_OVER_KERB_OURS_PASS2) - br(BRICK_OVER_CONCRETE_REAL)).abs() < 0.03);
        assert!((br(tx) - want).abs() < 1e-9, "{} vs {want}", br(tx));
        assert!(br(tx) > br(t));
        assert!((brick_tone_albedo() - BRICK_OVER_CONCRETE_Y_REAL * crate::look::CONCRETE_AGED_ALBEDO).abs() < 1e-12);
        assert!(brick_tone_albedo() < BRICK_PAVER_ALBEDO);
        assert!(!brick_tone(), "--brick-tone is opt-in");
        assert_eq!(brick_paver_albedo(), BRICK_PAVER_ALBEDO);
        for on in [false, true] {
            with_brick_tone(on, || {
                let w = wgsl();
                assert!(w.contains(&format!("const SF_BRICK_TONE: bool = {on};")));
                assert_eq!(w.contains("const SP_BRICK_TONE_FIX: vec3<f32> = vec3<f32>(1.000000, 1.000000, 1.000000);"), !on);
                assert_eq!(brick_paver_albedo(), if on { brick_tone_albedo() } else { BRICK_PAVER_ALBEDO });
                with_shader_features(ShaderFeatures { street_pbr: true, street: PLAZA_SETTS, ..ShaderFeatures::NONE }, || {
                    let src = city_shader_source_class(CITY_STREET);
                    let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("brick-tone {on}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("brick-tone {on}: {e:?}"));
                    assert!(src.contains("SP_BRICK_TONE_FIX / max(ST_CONCRETE_BASE"));
                });
            });
        }
    }

    #[test]
    fn market_corridor_look_shaders_validate_on_and_off() {
        use crate::look::{
            CITY_GENERAL, CITY_LANDMARK, CITY_STREET, PLAZA_SETTS, ShaderFeatures,
            city_shader_source_class, with_shader_features,
        };
        assert!(!market_corridor_look(), "--market-corridor-look is opt-in");
        for on in [false, true] {
            with_market_corridor_look(on, || {
                let w = wgsl();
                assert!(w.contains(&format!("const SF_MARKET_CORRIDOR_LOOK: bool = {on};")));
                with_shader_features(
                    ShaderFeatures {
                        street_pbr: true,
                        aaa_buildings: 3,
                        glass_rt: true,
                        street: PLAZA_SETTS,
                        ..ShaderFeatures::NONE
                    },
                    || {
                        for class in [CITY_STREET, CITY_LANDMARK, CITY_GENERAL] {
                            let src = city_shader_source_class(class);
                            if class == CITY_GENERAL {
                                assert!(
                                    src.contains("const SF_MARKET_CORRIDOR_LOOK: bool = false;"),
                                    "CITY_GENERAL must fold SF_MARKET_CORRIDOR_LOOK out for zero city-wide GPU cost"
                                );
                            }
                            let module = wgpu::naga::front::wgsl::parse_str(&src)
                                .unwrap_or_else(|e| panic!("market-corridor-look {on} class {class}: {}", e.emit_to_string(&src)));
                            wgpu::naga::valid::Validator::new(
                                wgpu::naga::valid::ValidationFlags::all(),
                                wgpu::naga::valid::Capabilities::all(),
                            )
                            .validate(&module)
                            .unwrap_or_else(|e| panic!("market-corridor-look {on} class {class}: {e:?}"));
                        }
                    },
                );
            });
        }
    }

    #[test]
    fn real_paving_shaders_validate_on_and_off() {
        use crate::look::{
            CITY_GENERAL, CITY_LANDMARK, CITY_SPECIAL, CITY_STREET, PAVEMENT_AGE, ROAD_WEAR,
            STREETSCAPE_LOOK, ShaderFeatures, WALK_RELIEF, city_shader_source_class,
            with_shader_features,
        };
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };

        // Default off: SF_REAL_PAVING must be false and WGSL must validate cleanly.
        assert!(!real_paving(), "--real-paving must default to off until verified");
        with_real_paving(false, || {
            let w = wgsl();
            assert!(w.contains("const SF_REAL_PAVING: bool = false;"), "off must emit SF_REAL_PAVING = false");
            assert!(!w.contains("switch (pave_id)"), "off must omit real-paving switch body (zero Metal IR cost)");
            assert!(!w.contains("fn rp_proc_brick_herringbone("), "off must omit procedural brick PBR (bit-identical medium)");
            assert!(!w.contains("fn rp_proc_granite_sett("), "off must omit procedural granite sett PBR (bit-identical medium)");
            for f in [
                ShaderFeatures::NONE,
                ShaderFeatures { street: STREETSCAPE_LOOK, ..ShaderFeatures::NONE },
                ShaderFeatures {
                    street_pbr: true,
                    grime: true,
                    street: STREETSCAPE_LOOK | WALK_RELIEF | ROAD_WEAR | PAVEMENT_AGE,
                    ..ShaderFeatures::NONE
                },
            ] {
                with_shader_features(f, || {
                    let s = city_shader_source_class(CITY_STREET);
                    assert!(s.contains("const SF_REAL_PAVING: bool = false;"));
                    validate("real-paving-off-street", &s);
                });
            }
        });

        // Enabled: SF_REAL_PAVING = true, all canonical RP_MAT_* / RP_CURB_* constants emitted,
        // and naga validates every city class (standalone and stacked with street_pbr/streetscape_look).
        with_real_paving(true, || {
            let w = wgsl();
            assert!(w.contains("const SF_REAL_PAVING: bool = true;"), "on must emit SF_REAL_PAVING = true");
            for k in [
                "RP_PACKED_BIT",
                "RP_MAT_CONCRETE_BROOM",
                "RP_MAT_CONCRETE_COMMERCIAL",
                "RP_MAT_CONCRETE_PAVERS",
                "RP_MAT_BRICK_HERRINGBONE",
                "RP_MAT_BRICK_RUNNING_BOND",
                "RP_MAT_GRANITE_SETT",
                "RP_MAT_COBBLESTONE",
                "RP_MAT_GRAVEL",
                "RP_MAT_COMPACTED",
                "RP_MAT_ASPHALT_FRESH",
                "RP_MAT_ASPHALT_WORN",
                "RP_MAT_ASPHALT_DAMAGED",
                "RP_CURB_CONCRETE",
                "RP_CURB_GRANITE",
                "RP_CURB_FLUSH",
            ] {
                assert!(w.contains(&format!("const {k}: u32 = ")), "missing WGSL constant {k}");
            }
            for f in [
                ShaderFeatures::NONE,
                ShaderFeatures { street_pbr: true, ..ShaderFeatures::NONE },
                ShaderFeatures { street: STREETSCAPE_LOOK, ..ShaderFeatures::NONE },
                ShaderFeatures {
                    street_pbr: true,
                    grime: true,
                    street: STREETSCAPE_LOOK | WALK_RELIEF | ROAD_WEAR | PAVEMENT_AGE,
                    ..ShaderFeatures::NONE
                },
            ] {
                with_shader_features(f, || {
                    for (name, class) in [
                        ("street", CITY_STREET),
                        ("general", CITY_GENERAL),
                        ("landmark", CITY_LANDMARK),
                        ("special", CITY_SPECIAL),
                    ] {
                        let s = city_shader_source_class(class);
                        assert!(s.contains("fn rp_paving_apply("), "{name}: missing rp_paving_apply");
                        assert!(s.contains("fn rp_proc_brick_herringbone("), "{name}: missing procedural herringbone brick PBR");
                        assert!(s.contains("fn rp_proc_granite_sett("), "{name}: missing procedural granite sett PBR");
                        assert!(s.contains("fn rp_curb_apply("), "{name}: missing rp_curb_apply");
                        assert!(s.contains("switch (pave_id)"), "{name}: missing active real-paving switch");
                        validate(&format!("real-paving-on-{name}"), &s);
                    }
                });
            }
        });
    }

    #[test]
    fn real_paving_cc0_assets_are_4k_cc0_and_in_material_sets() {
        use eo_street::special_paving::{CurbMaterial, PavingMaterial};
        let manifest = eo_assets::cc0::Cc0Manifest::get();
        for &m in &PavingMaterial::ALL {
            let id = m.cc0_asset_id();
            assert!(
                eo_assets::cc0::MATERIAL_SETS.iter().any(|s| s.id == id),
                "PavingMaterial::{m:?} asset \"{id}\" missing from MATERIAL_SETS"
            );
            let asset = manifest
                .asset(id)
                .unwrap_or_else(|| panic!("PavingMaterial::{m:?} asset \"{id}\" missing from cc0-manifest.json"));
            assert_eq!(asset.licence, "CC0-1.0", "{id} must be CC0-1.0");
            let alb = asset.file("albedo").expect("albedo file");
            assert!(eo_assets::cc0::is_4k_resolution(&alb.resolution), "{id} albedo must be >= 4K, got {}", alb.resolution);
        }
        for &c in &CurbMaterial::ALL {
            let id = c.cc0_asset_id();
            assert!(
                eo_assets::cc0::MATERIAL_SETS.iter().any(|s| s.id == id),
                "CurbMaterial::{c:?} asset \"{id}\" missing from MATERIAL_SETS"
            );
            let asset = manifest
                .asset(id)
                .unwrap_or_else(|| panic!("CurbMaterial::{c:?} asset \"{id}\" missing from cc0-manifest.json"));
            assert_eq!(asset.licence, "CC0-1.0", "{id} must be CC0-1.0");
            let alb = asset.file("albedo").expect("albedo file");
            assert!(eo_assets::cc0::is_4k_resolution(&alb.resolution), "{id} albedo must be >= 4K, got {}", alb.resolution);
        }
    }

    #[test]
    fn fillmore_geary_dark_brick_transit_and_curb_shaders_validate() {
        use crate::look::{
            CITY_GENERAL, CITY_GLASS, CITY_STREET, NATURE_TURF, PAVEMENT_AGE, REAL_PAVING,
            REAL_SWITCHBACKS, ROAD_WEAR, STREETSCAPE_LOOK, ShaderFeatures, WALK_RELIEF,
            city_shader_source_class, with_shader_features,
        };
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let mut msl_opts = wgpu::naga::back::msl::Options::default();
                msl_opts.lang_version = (2, 4);
                let pipe_opts = wgpu::naga::back::msl::PipelineOptions::default();
                wgpu::naga::back::msl::write_string(&module, &info, &msl_opts, &pipe_opts)
                    .unwrap_or_else(|e| panic!("{label} MSL 2.4: {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };
        crate::optics_pbr::with_enabled(true, || {
            for (lbl, f) in [
                (
                    "play-look-switchbacks",
                    ShaderFeatures {
                        street_pbr: true,
                        grime: true,
                        structures: true,
                        structure_weather: true,
                        clump_sward: true,
                        nature: NATURE_TURF,
                        street: REAL_SWITCHBACKS | WALK_RELIEF | ROAD_WEAR | PAVEMENT_AGE,
                        ..ShaderFeatures::NONE
                    },
                ),
                (
                    "streetscape-real-paving",
                    ShaderFeatures {
                        street_pbr: true,
                        grime: true,
                        structures: true,
                        structure_weather: true,
                        clump_sward: true,
                        nature: NATURE_TURF,
                        street: STREETSCAPE_LOOK | REAL_PAVING | REAL_SWITCHBACKS | WALK_RELIEF | ROAD_WEAR | PAVEMENT_AGE,
                        ..ShaderFeatures::NONE
                    },
                ),
            ] {
                with_shader_features(f, || {
                    let st = city_shader_source_class(CITY_STREET);
                    assert!(st.contains("fn rp_is_dark_charcoal_paver("), "{lbl}: missing dark charcoal paver detector");
                    assert!(st.contains("dark_charcoal: bool"), "{lbl}: missing anisotropic brick dark_charcoal variant");
                    assert!(st.contains("is_red_transit"), "{lbl}: missing SFMTA terracotta-red transit lane PBR");
                    assert!(st.contains("SSL_CURB_COLOR_SHIFT"), "{lbl}: missing SFMTA 6-color curb bitfield");
                    assert!(st.contains("weathered_grn"), "{lbl}: missing SFMTA green curb calibration");
                    assert!(st.contains("SC_CONCRETE_DECK"), "{lbl}: missing unified concrete bridge deck class");
                    assert!(!st.contains("fg_opt == -13"), "{lbl}: obsolete -13 geary-shoulder hack must be removed");
                    validate(&format!("{lbl}-street"), &st);
                    let general = city_shader_source_class(CITY_GENERAL);
                    assert!(!general.contains("fg_opt == -13"), "{lbl}: obsolete -13 hack must be removed from general");
                    assert!(general.contains("cc0_clump_sward_apply("), "{lbl}: clump_sward must remain active for :grass");
                    validate(&format!("{lbl}-general"), &general);
                    let glass = city_shader_source_class(CITY_GLASS);
                    assert!(glass.contains("CC0_L_FILLMORE_GLASS"), "{lbl}: Fillmore Bridge laminated blue glass must stay preserved");
                    validate(&format!("{lbl}-glass"), &glass);
                });
            }
        });
    }
}
