//! Fillmore Street Bridge & Geary Boulevard Underpass 1:1 architectural detail
//! (`--no-fillmore-geary-detail` disables all geometry, walkable bridge decks,
//! and underpass/canopy/median night lights, cleanly restoring previous output).
//!
//! Grounded directly in California street standards (`CaStandards`,
//! `scripts/world-data/sources/california-street-standards.json`), OpenStreetMap
//! surveyed geometry (`254466689` Fillmore Bridge roadway, `1392188645` /
//! `1392188646` West & East bridge footways, `398846302` / `398846303` Geary
//! underpass bores), and exact-spot open-licensed eye-level photography
//! (KartaView CC-BY-SA & Wikimedia Commons CC BY / CC BY-SA):
//!
//! 1. **Walkable Fillmore Bridge Sidewalks & Architectural Concrete Fascia Girders**:
//!    wide West & East pedestrian decks paved in interlocking concrete pavers
//!    (`:plaza`, walkable via `promenade_surfaces`), SF transit-red `BUS STOP -
//!    TOWAWAY` curbs (`curb-height-sf-standard`), flush cast-iron sidewalk utility
//!    manhole covers, and chamfered precast concrete fascia girders (`:precast`)
//!    with recessed soffit reveals spanning both West and East bridge portals.
//! 2. **3D Architectural `F I L L M O R E` Fascia Lettering**:
//!    beveled dark-bronze anodized metal 3D block letters mounted proud (`+0.055 m`)
//!    on BOTH west-facing and east-facing bridge concrete fascia beams.
//! 3. **Mildred Howard / Winder Gibson Blue Laminated Glass Walls & Cantilevered Canopies**:
//!    dark charcoal concrete knee-wall, smooth 16-sided cylindrical dark navy-blue
//!    steel columns, angled cantilevered steel roof rafters & purlins, stainless-steel
//!    4-point spider clamps, tall slender galvanized overhead trolley/accent masts,
//!    3-tier laminated cobalt/cerulean/ice-cyan blue architectural glass windscreens,
//!    frosted pale-blue cantilevered glass canopy roof panels (all tagged `glass-pane`
//!    with `laminated_blue: true` for true Fresnel RT reflections & backlit blue
//!    transmission), and warm linear concealed canopy downlights (`LandmarkLight`).
//! 4. **Underpass Recessed Soffit Luminaires & Practical Lights**:
//!    two crisp longitudinal rows of recessed extruded-aluminum ceiling luminaire
//!    housings with frosted lenses mounted cleanly under the Fillmore Bridge soffit
//!    over Geary EB & WB lanes, paired with `LandmarkLight { covered_road: true }`.
//! 5. **Geary Blvd Center Median, Fluted Double-Arm Cobra Streetlamps & Twin Banners**:
//!    continuous smoothly sloped 1.8 m raised chamfered concrete center median islands
//!    on both West & East approaches stopping cleanly 1.0 m outside the underpass center
//!    pier, flush painted yellow curb-nose accents & ADA yellow truncated-dome refuge pads,
//!    smooth-shaded fluted galvanized double-arm arched cobra-head streetlamps with slim
//!    steel banner arms and refined multi-band vertical fabric banners (`JapantownSF`
//!    deep sage-green/warm gold/ivory & `Fillmore Jazz` slate-indigo/terracotta/ivory)
//!    and cobra `LandmarkLight`s.
//! 6. **Retaining Wall Finishing Details**:
//!    smoothly sloped beveled concrete parapet coping caps, continuous dark forest-green
//!    tubular steel vertical-picket safety guardrail fences along both North & South trench
//!    walls, recessed north-wall utility access-door alcove, sculpted circular architectural
//!    wall medallions, and yellow/black diagonal-striped 3D `OM-3` gore hazard markers.
//! 7. **Muni 38/38R & 22 Bus Stop Furniture & 4-Corner Streetscape Craft**:
//!    exact `0.455 m`-high perforated steel & hardwood benches (matching `Family::SitBench`),
//!    NextMuni dark-bronze transit totems with glowing amber LED strips, corner ADA
//!    yellow tactile pads, smooth-turned white SF fire hydrants, and dark-green
//!    Bigbelly solar waste/recycling stations.

use crate::LandmarkLight;
use crate::data::Material;
use crate::geometry::{ALL, Faces, Frozen, MeshArrays, NO_BOTTOM, Rgb, V3, srgb_hex};
use crate::russian_hill_detail::{
    CorridorPlant, PLANT_HEDGE_BOXWOOD_SEG, PLANT_HILLSIDE_EVERGREEN, PLANT_HILLSIDE_PERENNIAL,
    PLANT_HYDRANGEA_CREAM, PLANT_HYDRANGEA_LAVENDER,
};
use crate::set::{Structure, plain_material};
use anyhow::{Context, Result, ensure};
use eo_data::CaStandards;
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// Command-line kill switch (`eo-app --no-fillmore-geary-detail`) restoring previous output.
pub const SWITCH: &str = "--no-fillmore-geary-detail";
/// Explicit enable switch (`eo-app --fillmore-geary-detail`).
pub const ENABLE_SWITCH: &str = "--fillmore-geary-detail";
/// Cache bypass switch (`eo-app --no-fillmore-geary-detail-cache`) forcing a cold rebuild.
pub const NO_CACHE_SWITCH: &str = "--no-fillmore-geary-detail-cache";

const CACHE_DIR: &str = "fillmore-geary-detail";
const CACHE_MAGIC: &[u8; 8] = b"EOFGDT01";
const CACHE_FORMAT: u32 = 6;
// The source panel extrusion and the optical path share this dimension.
const WINDSCREEN_THICKNESS_M: f64 = 0.022;
const SOURCE_SELF: &[u8] = include_bytes!("fillmore_geary_detail.rs");

/// Whether the build-once startup disk cache is enabled (`--no-fillmore-geary-detail-cache` disables reads).
pub fn cache_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == NO_CACHE_SWITCH))
}

// 0 = read CLI args, 1 = forced off, 2 = forced on (for deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

std::thread_local! {
    static OVERRIDE_TEST: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Run `body` with a thread-local Fillmore-Geary detail override (restored on drop/unwind).
pub fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            OVERRIDE_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = OVERRIDE_TEST.with(|c| c.replace(Some(on)));
    let _g = Guard(prev);
    body()
}

/// Explicitly enable or disable Fillmore-Geary detail (for tests and CLI wiring).
pub fn set_enabled(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Restore default CLI-driven toggle state.
pub fn clear_override() {
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether Fillmore-Geary detail is active (default ON; `--no-fillmore-geary-detail` or
/// `EO_FILLMORE_GEARY_DETAIL=0` turns it off).
pub fn enabled() -> bool {
    if let Some(v) = OVERRIDE_TEST.with(Cell::get) {
        return v;
    }
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| {
                let mut on = true;
                if let Ok(v) = std::env::var("EO_FILLMORE_GEARY_DETAIL") {
                    match v.trim().to_ascii_lowercase().as_str() {
                        "1" | "true" | "on" | "yes" => on = true,
                        "0" | "false" | "off" | "no" => on = false,
                        _ => {}
                    }
                }
                for a in std::env::args() {
                    if a == SWITCH {
                        on = false;
                    } else if a == ENABLE_SWITCH {
                        on = true;
                    }
                }
                on
            })
        }
    }
}

/// Surveyed 1:1 OSM coordinates from `sf-city.json.gz` (scaled via `eo_data::groundscale::plan`).
/// - Fillmore Bridge roadway `254466689`: South end `(-1188.4, -687.5)` to North end `(-1193.7, -721.3)`.
/// - West bridge footway `1392188645`: `(-1202.7, -715.5) -> (-1198.5, -689.6)`.
/// - East bridge footway `1392188646`: `(-1184.8, -718.5) -> (-1180.9, -693.4)`.
/// - Geary underpass portals (`398846302`, `398846303`): West `u_x ≈ -13.0 m`, East `u_x ≈ +12.7 m`.
pub const FILLMORE_BRIDGE_S_SURVEYED: [f64; 2] = [-1188.4, -687.5];
pub const FILLMORE_BRIDGE_N_SURVEYED: [f64; 2] = [-1193.7, -721.3];
pub const FILLMORE_BRIDGE_CENTER_SURVEYED: [f64; 2] = [-1191.05, -704.4];

/// Exact bench seat top elevation above sidewalk matching `eo_agents::Family::SitBench`.
pub const BENCH_SEAT_HEIGHT_M: f64 = 0.455;

/// Signed CA MUTCD vertical clearance (`14'-0"` = `4.267 m`) plus safe structural margin (`0.10 m`).
const MIN_CLEARANCE_HEADROOM_M: f64 = 4.37;

/// California street standards values read through `eo_data::CaStandards`.
#[derive(Clone, Copy, Debug)]
pub struct FillmoreStandards {
    /// SF standard curb height (`curb-height-sf-standard`, 0.152 m).
    pub curb_height: f64,
    /// ADA detectable warning depth (`detectable-warning-size.depthMin`, 0.914 m).
    pub tactile_depth_m: f64,
    /// Truncated dome height (`detectable-warning-dome-geometry.height` midpoint, 0.0055 m).
    pub dome_height_m: f64,
    /// SF dome spacing (`detectable-warning-dome-geometry.spacingSF` midpoint, 0.0425 m).
    pub dome_spacing_m: f64,
    /// Minimum unobstructed pedestrian throughway (`sidewalk-throughway-zone-sf.default`, 1.829 m).
    pub throughway_min_m: f64,
    /// Clear offset from curb face to vertical elements (`sidewalk-edge-zone-sf.verticalElementOffsetFromCurb`, 0.457 m).
    pub edge_offset_m: f64,
    /// Bridge superstructure depth-to-span ratio (`superstructure-depth-min-span-ratio.cipBoxContinuous`, 0.04).
    pub girder_depth_ratio: f64,
    /// Local roadway vertical clearance (`structure-vertical-clearance-local`, 4.572 m).
    pub local_clearance_m: f64,
    /// Pedestrian railing typical height (`minor-sidewalk-encroachment-heights-sf.fenceTypicalMax`, 0.914 m;
    /// elevated bridge/wall guardrails use standard 1.07 m / 42 in pedestrian barrier height).
    pub guardrail_min_h: f64,
}

impl FillmoreStandards {
    pub fn load(ca: &CaStandards) -> Result<Self> {
        let dh = ca.metric_range("detectable-warning-dome-geometry", "height")?;
        let ds = ca.metric_range("detectable-warning-dome-geometry", "spacingSF")?;
        Ok(Self {
            curb_height: ca.metric("curb-height-sf-standard")?,
            tactile_depth_m: ca.metric_key("detectable-warning-size", "depthMin")?,
            dome_height_m: 0.5 * (dh[0] + dh[1]),
            dome_spacing_m: 0.5 * (ds[0] + ds[1]),
            throughway_min_m: ca.metric_key("sidewalk-throughway-zone-sf", "default")?,
            edge_offset_m: ca.metric_key("sidewalk-edge-zone-sf", "verticalElementOffsetFromCurb")?,
            girder_depth_ratio: ca.metric_key("superstructure-depth-min-span-ratio", "cipBoxContinuous")?,
            local_clearance_m: ca.metric("structure-vertical-clearance-local")?,
            guardrail_min_h: ca.metric_key("minor-sidewalk-encroachment-heights-sf", "fenceTypicalMax")?,
        })
    }
}

/// Street-world query interface provided by `eo-app`, keeping `eo-landmarks` decoupled from `eo-street`.
pub struct StreetQuery<'a> {
    /// Drawn surface elevation (road or sidewalk) at `(x, z)`.
    pub surface_at: &'a dyn Fn(f64, f64) -> f64,
    /// Optional built `eo-structures` bridge deck surface elevation at `(x, z)` for
    /// Fillmore Street Bridge (`254466689`), including exact end-crown and cross-slope.
    pub bridge_deck_at: Option<&'a dyn Fn(f64, f64) -> Option<f64>>,
    /// True when `(x, z)` lies on carriageway/gutter asphalt.
    pub is_carriageway: &'a dyn Fn(f64, f64) -> bool,
    /// True when `(x, z)` lies inside a building footprint.
    pub is_building: &'a dyn Fn(f64, f64) -> bool,
    /// True when `(x, z)` lies on a curb ramp.
    pub is_ramp: &'a dyn Fn(f64, f64) -> bool,
    /// Street marking lift over road/sidewalk paving (`StreetOptions::marking_lift`).
    pub marking_lift: f64,
    /// Measured Fillmore Street Bridge paved roadway half-width (`254466689` = 3.05 m).
    pub fillmore_half_width: f64,
}

/// Summary counters for start-up diagnostics and verification tests.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub bridge_sidewalk_decks: usize,
    pub fascia_letters: usize,
    pub blue_glass_panels: usize,
    pub canopy_columns: usize,
    pub trolley_masts: usize,
    pub soffit_luminaires: usize,
    pub median_cobra_lamps: usize,
    pub street_banners: usize,
    pub retaining_fence_posts: usize,
    pub planter_shrubs: usize,
    pub baywheels_docks: usize,
    pub totems: usize,
    pub l5_lights: usize,
    pub triangles: usize,
    pub lights: usize,
    pub cache_hit: bool,
    pub ms: f64,
}

/// Output meshes, practical lights, walkable decks, barrier faces, GPU-instanced plants, and report.
#[derive(Clone, Debug, Default)]
pub struct FillmoreGearyDetail {
    pub structures: Vec<Structure>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub barrier_faces: Vec<[[f32; 3]; 3]>,
    pub plants: Vec<CorridorPlant>,
    pub report: Report,
}

// ---------------------------------------------------------------------------
// Local right-handed architectural frame (+X = East along Geary, +Y = Up, +Z = South along Fillmore)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct LocalFrame {
    ox: f64,
    oy: f64,
    oz: f64,
    /// Unit vector along local +X (East along Geary Blvd).
    ux: f64,
    uz: f64,
    /// Unit vector along local +Z (South along Fillmore St; right-hand cross(+X, +Y) = (-uz, 0, ux)).
    vx: f64,
    vz: f64,
}

impl LocalFrame {
    fn fillmore_geary() -> (Self, f64) {
        let s_end = eo_data::groundscale::plan(FILLMORE_BRIDGE_S_SURVEYED);
        let n_end = eo_data::groundscale::plan(FILLMORE_BRIDGE_N_SURVEYED);
        let mid = [0.5 * (s_end[0] + n_end[0]), 0.5 * (s_end[1] + n_end[1])];
        // South vector (N -> S): (+5.3, +33.8)
        let sx = s_end[0] - n_end[0];
        let sz = s_end[1] - n_end[1];
        let span_m = sx.hypot(sz).max(1.0);
        let vx = sx / span_m;
        let vz = sz / span_m;
        // East vector (+X = cross(+Y, +Z) = (vz, -vx)): (+0.9879, -0.1549)
        let ux = vz;
        let uz = -vx;
        (Self { ox: mid[0], oy: 0.0, oz: mid[1], ux, uz, vx, vz }, span_m)
    }

    #[inline]
    fn pt(&self, lx: f64, ly: f64, lz: f64) -> V3 {
        [
            self.ox + self.ux * lx + self.vx * lz,
            self.oy + ly,
            self.oz + self.uz * lx + self.vz * lz,
        ]
    }

    #[inline]
    fn xz(&self, lx: f64, lz: f64) -> [f64; 2] {
        [
            self.ox + self.ux * lx + self.vx * lz,
            self.oz + self.uz * lx + self.vz * lz,
        ]
    }

    #[inline]
    fn dir_world(&self, dx: f64, dy: f64, dz: f64) -> V3 {
        let wx = self.ux * dx + self.vx * dz;
        let wz = self.uz * dx + self.vz * dz;
        let l = (wx * wx + dy * dy + wz * wz).sqrt().max(1e-12);
        [wx / l, dy / l, wz / l]
    }

    #[inline]
    fn yaw(&self) -> f64 {
        self.uz.atan2(self.ux)
    }

    /// Axis-aligned box in local `(lx, ly, lz)` coordinates.
    #[allow(clippy::too_many_arguments)]
    fn add_box(&self, m: &mut MeshArrays, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64, col: Rgb, faces: Faces) {
        let (xa, xb) = (x0.min(x1), x0.max(x1));
        let (ya, yb) = (y0.min(y1), y0.max(y1));
        let (za, zb) = (z0.min(z1), z0.max(z1));
        let hx = 0.5 * (xb - xa);
        let hz = 0.5 * (zb - za);
        if hx < 1e-5 || hz < 1e-5 || (yb - ya) < 1e-5 {
            return;
        }
        let p = self.pt(0.5 * (xa + xb), 0.0, 0.5 * (za + zb));
        m.box_(p[0], p[2], self.oy + ya, self.oy + yb, hx, hz, self.yaw(), col, faces);
    }

    /// Chamfered/beveled box with a clean top bevel lip (architectural curbs, fascia ledges, knee-walls).
    #[allow(clippy::too_many_arguments)]
    fn add_beveled_top_box(
        &self,
        m: &mut MeshArrays,
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        z0: f64,
        z1: f64,
        bevel: f64,
        col: Rgb,
        col_top: Rgb,
        bottom: bool,
    ) {
        let (xa, xb) = (x0.min(x1), x0.max(x1));
        let (ya, yb) = (y0.min(y1), y0.max(y1));
        let (za, zb) = (z0.min(z1), z0.max(z1));
        let b = bevel.min(0.35 * (xb - xa)).min(0.35 * (zb - za)).min(0.40 * (yb - ya));
        if b < 1e-4 {
            self.add_box(m, xa, xb, ya, yb, za, zb, col, Faces { top: true, bottom });
            return;
        }
        let ym = yb - b;
        // Lower vertical body
        self.add_box(m, xa, xb, ya, ym, za, zb, col, Faces { top: false, bottom });
        // Chamfered upper frustum ring
        let ring_m = [
            self.pt(xa, ym, za),
            self.pt(xa, ym, zb),
            self.pt(xb, ym, zb),
            self.pt(xb, ym, za),
        ];
        let ring_t = [
            self.pt(xa + b, yb, za + b),
            self.pt(xa + b, yb, zb - b),
            self.pt(xb - b, yb, zb - b),
            self.pt(xb - b, yb, za + b),
        ];
        m.hexahedron(ring_m, ring_t, col_top, Faces { top: true, bottom: false });
    }

    /// Smoothly sloped rectangular prism running along local `Z` (`za -> zb`), with exact
    /// planar outward normals and zero stair-step discontinuities between adjacent segments.
    #[allow(clippy::too_many_arguments)]
    fn add_sloped_z_box(
        &self,
        m: &mut MeshArrays,
        x0: f64,
        x1: f64,
        y0_a: f64,
        y1_a: f64,
        y0_b: f64,
        y1_b: f64,
        za: f64,
        zb: f64,
        col: Rgb,
        faces: Faces,
        cap_z0: bool,
        cap_z1: bool,
    ) {
        let (xa, xb) = (x0.min(x1), x0.max(x1));
        let (z_lo, z_hi, ya0, ya1, yb0, yb1) = if za <= zb {
            (za, zb, y0_a.min(y1_a), y0_a.max(y1_a), y0_b.min(y1_b), y0_b.max(y1_b))
        } else {
            (zb, za, y0_b.min(y1_b), y0_b.max(y1_b), y0_a.min(y1_a), y0_a.max(y1_a))
        };
        if (xb - xa) < 1e-5 || (z_hi - z_lo) < 1e-5 || (ya1 - ya0) < 1e-5 || (yb1 - yb0) < 1e-5 {
            return;
        }
        let b = [
            self.pt(xa, ya0, z_lo),
            self.pt(xa, yb0, z_hi),
            self.pt(xb, yb0, z_hi),
            self.pt(xb, ya0, z_lo),
        ];
        let t = [
            self.pt(xa, ya1, z_lo),
            self.pt(xa, yb1, z_hi),
            self.pt(xb, yb1, z_hi),
            self.pt(xb, ya1, z_lo),
        ];
        // -X and +X longitudinal faces
        m.quad(b[0], b[1], t[1], t[0], col);
        m.quad(b[2], b[3], t[3], t[2], col);
        if cap_z1 {
            m.quad(b[1], b[2], t[2], t[1], col);
        }
        if cap_z0 {
            m.quad(b[3], b[0], t[0], t[3], col);
        }
        if faces.top {
            m.quad(t[0], t[1], t[2], t[3], col);
        }
        if faces.bottom {
            m.quad(b[3], b[2], b[1], b[0], col);
        }
    }

    /// Smoothly sloped beveled-top prism running along local `Z` (`za -> zb`), beveling
    /// longitudinal `-X` / `+X` edges continuously without interior V-notches or stair steps.
    #[allow(clippy::too_many_arguments)]
    fn add_sloped_beveled_z_strip(
        &self,
        m: &mut MeshArrays,
        x0: f64,
        x1: f64,
        y0_a: f64,
        y1_a: f64,
        y0_b: f64,
        y1_b: f64,
        za: f64,
        zb: f64,
        bevel: f64,
        col: Rgb,
        col_top: Rgb,
        bottom: bool,
        cap_z0: bool,
        cap_z1: bool,
    ) {
        let (xa, xb) = (x0.min(x1), x0.max(x1));
        let (z_lo, z_hi, ya0, ya1, yb0, yb1) = if za <= zb {
            (za, zb, y0_a.min(y1_a), y0_a.max(y1_a), y0_b.min(y1_b), y0_b.max(y1_b))
        } else {
            (zb, za, y0_b.min(y1_b), y0_b.max(y1_b), y0_a.min(y1_a), y0_a.max(y1_a))
        };
        let min_h = (ya1 - ya0).min(yb1 - yb0);
        if (xb - xa) < 1e-5 || (z_hi - z_lo) < 1e-5 || min_h < 1e-5 {
            return;
        }
        let b = bevel.min(0.35 * (xb - xa)).min(0.40 * min_h);
        if b < 1e-4 {
            self.add_sloped_z_box(m, xa, xb, ya0, ya1, yb0, yb1, z_lo, z_hi, col, Faces { top: true, bottom }, cap_z0, cap_z1);
            return;
        }
        let pa = [
            self.pt(xa, ya0, z_lo),
            self.pt(xa, ya1 - b, z_lo),
            self.pt(xa + b, ya1, z_lo),
            self.pt(xb - b, ya1, z_lo),
            self.pt(xb, ya1 - b, z_lo),
            self.pt(xb, ya0, z_lo),
        ];
        let pb = [
            self.pt(xa, yb0, z_hi),
            self.pt(xa, yb1 - b, z_hi),
            self.pt(xa + b, yb1, z_hi),
            self.pt(xb - b, yb1, z_hi),
            self.pt(xb, yb1 - b, z_hi),
            self.pt(xb, yb0, z_hi),
        ];
        // -X side, -X chamfer, top deck, +X chamfer, +X side
        m.quad(pa[0], pb[0], pb[1], pa[1], col);
        m.quad(pa[1], pb[1], pb[2], pa[2], col_top);
        m.quad(pa[2], pb[2], pb[3], pa[3], col_top);
        m.quad(pa[3], pb[3], pb[4], pa[4], col_top);
        m.quad(pa[4], pb[4], pb[5], pa[5], col);
        if bottom {
            m.quad(pa[5], pb[5], pb[0], pa[0], col);
        }
        if cap_z0 {
            m.quad(pa[5], pa[0], pa[1], pa[4], col);
            m.quad(pa[4], pa[1], pa[2], pa[3], col_top);
        }
        if cap_z1 {
            m.quad(pb[0], pb[5], pb[4], pb[1], col);
            m.quad(pb[1], pb[4], pb[3], pb[2], col_top);
        }
    }

    /// Smoothly sloped rectangular prism running along local `X` (`xa -> xb`).
    #[allow(clippy::too_many_arguments)]
    fn add_sloped_x_box(
        &self,
        m: &mut MeshArrays,
        xa: f64,
        xb: f64,
        y0_a: f64,
        y1_a: f64,
        y0_b: f64,
        y1_b: f64,
        z0: f64,
        z1: f64,
        col: Rgb,
        faces: Faces,
        cap_x0: bool,
        cap_x1: bool,
    ) {
        let (zn, zp) = (z0.min(z1), z0.max(z1));
        let (x_lo, x_hi, ya0, ya1, yb0, yb1) = if xa <= xb {
            (xa, xb, y0_a.min(y1_a), y0_a.max(y1_a), y0_b.min(y1_b), y0_b.max(y1_b))
        } else {
            (xb, xa, y0_b.min(y1_b), y0_b.max(y1_b), y0_a.min(y1_a), y0_a.max(y1_a))
        };
        if (x_hi - x_lo) < 1e-5 || (zp - zn) < 1e-5 || (ya1 - ya0) < 1e-5 || (yb1 - yb0) < 1e-5 {
            return;
        }
        let pa0 = self.pt(x_lo, ya0, zn);
        let pa1 = self.pt(x_lo, ya1, zn);
        let pa2 = self.pt(x_lo, ya1, zp);
        let pa3 = self.pt(x_lo, ya0, zp);
        let pb0 = self.pt(x_hi, yb0, zn);
        let pb1 = self.pt(x_hi, yb1, zn);
        let pb2 = self.pt(x_hi, yb1, zp);
        let pb3 = self.pt(x_hi, yb0, zp);
        // -Z (North) and +Z (South) faces
        m.quad(pa0, pa1, pb1, pb0, col);
        m.quad(pa2, pa3, pb3, pb2, col);
        if faces.top {
            m.quad(pa1, pa2, pb2, pb1, col);
        }
        if faces.bottom {
            m.quad(pa3, pa0, pb0, pb3, col);
        }
        if cap_x0 {
            m.quad(pa0, pa3, pa2, pa1, col);
        }
        if cap_x1 {
            m.quad(pb3, pb0, pb1, pb2, col);
        }
    }

    /// Smoothly sloped box extrusion along local `X` (`xa -> xb`) whose `Z` edges (`z0..z1`)
    /// also vary linearly from `xa` to `xb` so retaining walls and promenade sidewalks track
    /// curved/tapered OSM road alignments with exact shared station vertices (zero seam steps).
    #[allow(clippy::too_many_arguments)]
    fn add_sloped_xz_box(
        &self,
        m: &mut MeshArrays,
        xa: f64,
        xb: f64,
        y0_a: f64,
        y1_a: f64,
        y0_b: f64,
        y1_b: f64,
        z0_a: f64,
        z1_a: f64,
        z0_b: f64,
        z1_b: f64,
        col: Rgb,
        faces: Faces,
        cap_x0: bool,
        cap_x1: bool,
    ) {
        let (x_lo, x_hi, ya0, ya1, yb0, yb1, zna, zpa, znb, zpb) = if xa <= xb {
            (
                xa,
                xb,
                y0_a.min(y1_a),
                y0_a.max(y1_a),
                y0_b.min(y1_b),
                y0_b.max(y1_b),
                z0_a.min(z1_a),
                z0_a.max(z1_a),
                z0_b.min(z1_b),
                z0_b.max(z1_b),
            )
        } else {
            (
                xb,
                xa,
                y0_b.min(y1_b),
                y0_b.max(y1_b),
                y0_a.min(y1_a),
                y0_a.max(y1_a),
                z0_b.min(z1_b),
                z0_b.max(z1_b),
                z0_a.min(z1_a),
                z0_a.max(z1_a),
            )
        };
        if (x_hi - x_lo) < 1e-5
            || (zpa - zna) < 1e-5
            || (zpb - znb) < 1e-5
            || (ya1 - ya0).max(yb1 - yb0) < 1e-5
        {
            return;
        }
        let pa0 = self.pt(x_lo, ya0, zna);
        let pa1 = self.pt(x_lo, ya1, zna);
        let pa2 = self.pt(x_lo, ya1, zpa);
        let pa3 = self.pt(x_lo, ya0, zpa);
        let pb0 = self.pt(x_hi, yb0, znb);
        let pb1 = self.pt(x_hi, yb1, znb);
        let pb2 = self.pt(x_hi, yb1, zpb);
        let pb3 = self.pt(x_hi, yb0, zpb);
        m.quad(pa0, pa1, pb1, pb0, col);
        m.quad(pa2, pa3, pb3, pb2, col);
        if faces.top {
            m.quad(pa1, pa2, pb2, pb1, col);
        }
        if faces.bottom {
            m.quad(pa3, pa0, pb0, pb3, col);
        }
        if cap_x0 {
            m.quad(pa0, pa3, pa2, pa1, col);
        }
        if cap_x1 {
            m.quad(pb3, pb0, pb1, pb2, col);
        }
    }

    /// Smoothly sloped (and optionally tapered in width) beveled-top extrusion running along
    /// local `X` (`xa -> xb`), with exact planar trapezoid/parallelogram faces and zero seam notches.
    #[allow(clippy::too_many_arguments)]
    fn add_sloped_beveled_x_strip(
        &self,
        m: &mut MeshArrays,
        xa: f64,
        xb: f64,
        z_neg_a: f64,
        z_pos_a: f64,
        z_neg_b: f64,
        z_pos_b: f64,
        y0_a: f64,
        y1_a: f64,
        y0_b: f64,
        y1_b: f64,
        bevel: f64,
        col: Rgb,
        col_top: Rgb,
        bottom: bool,
        cap_x0: bool,
        cap_x1: bool,
    ) {
        let (x_lo, x_hi, zna, zpa, znb, zpb, ya0, ya1, yb0, yb1) = if xa <= xb {
            (
                xa,
                xb,
                z_neg_a.min(z_pos_a),
                z_neg_a.max(z_pos_a),
                z_neg_b.min(z_pos_b),
                z_neg_b.max(z_pos_b),
                y0_a.min(y1_a),
                y0_a.max(y1_a),
                y0_b.min(y1_b),
                y0_b.max(y1_b),
            )
        } else {
            (
                xb,
                xa,
                z_neg_b.min(z_pos_b),
                z_neg_b.max(z_pos_b),
                z_neg_a.min(z_pos_a),
                z_neg_a.max(z_pos_a),
                y0_b.min(y1_b),
                y0_b.max(y1_b),
                y0_a.min(y1_a),
                y0_a.max(y1_a),
            )
        };
        let min_w = (zpa - zna).min(zpb - znb);
        let min_h = (ya1 - ya0).min(yb1 - yb0);
        if (x_hi - x_lo) < 1e-5 || min_w < 1e-5 || min_h < 1e-5 {
            return;
        }
        let b = bevel.min(0.35 * min_w).min(0.40 * min_h);
        if b < 1e-4 {
            self.add_sloped_x_box(m, x_lo, x_hi, ya0, ya1, yb0, yb1, zna, zpa, col, Faces { top: true, bottom }, cap_x0, cap_x1);
            return;
        }
        let pa = [
            self.pt(x_lo, ya0, zna),
            self.pt(x_lo, ya1 - b, zna),
            self.pt(x_lo, ya1, zna + b),
            self.pt(x_lo, ya1, zpa - b),
            self.pt(x_lo, ya1 - b, zpa),
            self.pt(x_lo, ya0, zpa),
        ];
        let pb = [
            self.pt(x_hi, yb0, znb),
            self.pt(x_hi, yb1 - b, znb),
            self.pt(x_hi, yb1, znb + b),
            self.pt(x_hi, yb1, zpb - b),
            self.pt(x_hi, yb1 - b, zpb),
            self.pt(x_hi, yb0, zpb),
        ];
        // -Z vertical, -Z chamfer, top deck, +Z chamfer, +Z vertical
        m.quad(pa[0], pa[1], pb[1], pb[0], col);
        m.quad(pa[1], pa[2], pb[2], pb[1], col_top);
        m.quad(pa[2], pa[3], pb[3], pb[2], col_top);
        m.quad(pa[3], pa[4], pb[4], pb[3], col_top);
        m.quad(pa[4], pa[5], pb[5], pb[4], col);
        if bottom {
            m.quad(pa[5], pa[0], pb[0], pb[5], col);
        }
        if cap_x0 {
            m.quad(pa[0], pa[5], pa[4], pa[1], col);
            m.quad(pa[1], pa[4], pa[3], pa[2], col_top);
        }
        if cap_x1 {
            m.quad(pb[5], pb[0], pb[1], pb[4], col);
            m.quad(pb[4], pb[1], pb[2], pb[3], col_top);
        }
    }

    /// Flush painted curb-nose accent skin lifted cleanly `lift` metres (+0.015 m) above
    /// a sloped beveled `X`-axis median island nose (top + chamfers + upper curb bands, zero Z-fighting).
    #[allow(clippy::too_many_arguments)]
    fn add_sloped_beveled_x_paint_wrap(
        &self,
        m: &mut MeshArrays,
        xa: f64,
        xb: f64,
        z_neg_a: f64,
        z_pos_a: f64,
        z_neg_b: f64,
        z_pos_b: f64,
        y_top_a: f64,
        y_top_b: f64,
        bevel: f64,
        lift: f64,
        curb_band_h: f64,
        col: Rgb,
        cap_x0: bool,
        cap_x1: bool,
    ) {
        let (x_lo, x_hi, zna, zpa, znb, zpb, ya, yb) = if xa <= xb {
            (xa, xb, z_neg_a.min(z_pos_a), z_neg_a.max(z_pos_a), z_neg_b.min(z_pos_b), z_neg_b.max(z_pos_b), y_top_a, y_top_b)
        } else {
            (xb, xa, z_neg_b.min(z_pos_b), z_neg_b.max(z_pos_b), z_neg_a.min(z_pos_a), z_neg_a.max(z_pos_a), y_top_b, y_top_a)
        };
        let min_w = (zpa - zna).min(zpb - znb);
        if (x_hi - x_lo) < 1e-5 || min_w < 0.12 {
            return;
        }
        let b = bevel.min(0.35 * min_w);
        let pa = [
            self.pt(x_lo, ya - b - curb_band_h, zna - lift),
            self.pt(x_lo, ya - b, zna - lift),
            self.pt(x_lo, ya + lift, zna + b),
            self.pt(x_lo, ya + lift, zpa - b),
            self.pt(x_lo, ya - b, zpa + lift),
            self.pt(x_lo, ya - b - curb_band_h, zpa + lift),
        ];
        let pb = [
            self.pt(x_hi, yb - b - curb_band_h, znb - lift),
            self.pt(x_hi, yb - b, znb - lift),
            self.pt(x_hi, yb + lift, znb + b),
            self.pt(x_hi, yb + lift, zpb - b),
            self.pt(x_hi, yb - b, zpb + lift),
            self.pt(x_hi, yb - b - curb_band_h, zpb + lift),
        ];
        m.quad(pa[0], pa[1], pb[1], pb[0], col);
        m.quad(pa[1], pa[2], pb[2], pb[1], col);
        m.quad(pa[2], pa[3], pb[3], pb[2], col);
        m.quad(pa[3], pa[4], pb[4], pb[3], col);
        m.quad(pa[4], pa[5], pb[5], pb[4], col);
        if cap_x0 {
            let ca = [
                self.pt(x_lo - lift, ya - b - curb_band_h, zna - lift),
                self.pt(x_lo - lift, ya - b, zna - lift),
                self.pt(x_lo - lift, ya + lift, zna + b),
                self.pt(x_lo - lift, ya + lift, zpa - b),
                self.pt(x_lo - lift, ya - b, zpa + lift),
                self.pt(x_lo - lift, ya - b - curb_band_h, zpa + lift),
            ];
            m.quad(ca[0], ca[5], ca[4], ca[1], col);
            m.quad(ca[1], ca[4], ca[3], ca[2], col);
        }
        if cap_x1 {
            let cb = [
                self.pt(x_hi + lift, yb - b - curb_band_h, znb - lift),
                self.pt(x_hi + lift, yb - b, znb - lift),
                self.pt(x_hi + lift, yb + lift, znb + b),
                self.pt(x_hi + lift, yb + lift, zpb - b),
                self.pt(x_hi + lift, yb - b, zpb + lift),
                self.pt(x_hi + lift, yb - b - curb_band_h, zpb + lift),
            ];
            m.quad(cb[5], cb[0], cb[1], cb[4], col);
            m.quad(cb[4], cb[1], cb[2], cb[3], col);
        }
    }

    /// Smooth-shaded vertical cylinder/frustum with analytical radial vertex normals (optional fluting).
    #[allow(clippy::too_many_arguments)]
    fn add_smooth_cyl(
        &self,
        m: &mut MeshArrays,
        cx: f64,
        cz: f64,
        y0: f64,
        y1: f64,
        r0: f64,
        r1: f64,
        segs: usize,
        flutes: usize,
        flute_amp: f64,
        col_bot: Rgb,
        col_top: Rgb,
        top_cap: bool,
        bot_cap: bool,
    ) {
        let segs = segs.max(8);
        let dy = (y1 - y0).max(1e-5);
        let slope_y = (r0 - r1) / dy;
        let mut bot_idx = Vec::with_capacity(segs + 1);
        let mut top_idx = Vec::with_capacity(segs + 1);
        let mut bot_pts = Vec::with_capacity(segs);
        let mut top_pts = Vec::with_capacity(segs);

        for i in 0..=segs {
            let a = (i % segs) as f64 / segs as f64 * TAU;
            let (ca, sa) = (a.cos(), a.sin());
            let k = if flutes > 0 { 1.0 + flute_amp * (flutes as f64 * a).cos() } else { 1.0 };
            let rb = r0 * k;
            let rt = r1 * k;
            let pb = self.pt(cx + ca * rb, y0, cz + sa * rb);
            let pt = self.pt(cx + ca * rt, y1, cz + sa * rt);
            // Smooth analytical radial normal (modulated gently by flute derivative if fluted).
            let dtheta = if flutes > 0 { -flute_amp * (flutes as f64) * (flutes as f64 * a).sin() } else { 0.0 };
            let nx_l = ca - dtheta * sa * 0.65;
            let nz_l = sa + dtheta * ca * 0.65;
            let n_w = self.dir_world(nx_l, slope_y, nz_l);
            bot_idx.push(m.vertex(pb, n_w, col_bot));
            top_idx.push(m.vertex(pt, n_w, col_top));
            if i < segs {
                bot_pts.push(pb);
                top_pts.push(pt);
            }
        }
        for i in 0..segs {
            // Outward CCW winding when viewed from outside (+radial normal)
            m.tri_idx(bot_idx[i + 1], bot_idx[i], top_idx[i]);
            m.tri_idx(bot_idx[i + 1], top_idx[i], top_idx[i + 1]);
        }
        if top_cap && r1 > 1e-5 {
            let c_top = m.vertex(self.pt(cx, y1, cz), [0.0, 1.0, 0.0], col_top);
            for i in 0..segs {
                let j = (i + 1) % segs;
                let a = m.vertex(top_pts[j], [0.0, 1.0, 0.0], col_top);
                let b = m.vertex(top_pts[i], [0.0, 1.0, 0.0], col_top);
                m.tri_idx(c_top, a, b);
            }
        }
        if bot_cap && r0 > 1e-5 {
            let c_bot = m.vertex(self.pt(cx, y0, cz), [0.0, -1.0, 0.0], col_bot);
            for i in 0..segs {
                let j = (i + 1) % segs;
                let a = m.vertex(bot_pts[i], [0.0, -1.0, 0.0], col_bot);
                let b = m.vertex(bot_pts[j], [0.0, -1.0, 0.0], col_bot);
                m.tri_idx(c_bot, a, b);
            }
        }
    }

    /// Smooth-shaded curved circular tube swept along a 3D local polyline (cobra arms, handrails).
    fn add_smooth_tube(&self, m: &mut MeshArrays, pts: &[[f64; 3]], radii: &[f64], segs: usize, col: Rgb) {
        if pts.len() < 2 || pts.len() != radii.len() {
            return;
        }
        let segs = segs.max(6);
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(pts.len());
        for (pi, &p) in pts.iter().enumerate() {
            let tan = if pi == 0 {
                [pts[1][0] - p[0], pts[1][1] - p[1], pts[1][2] - p[2]]
            } else if pi + 1 == pts.len() {
                [p[0] - pts[pi - 1][0], p[1] - pts[pi - 1][1], p[2] - pts[pi - 1][2]]
            } else {
                [pts[pi + 1][0] - pts[pi - 1][0], pts[pi + 1][1] - pts[pi - 1][1], pts[pi + 1][2] - pts[pi - 1][2]]
            };
            let tl = (tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]).sqrt().max(1e-9);
            let t = [tan[0] / tl, tan[1] / tl, tan[2] / tl];
            let up = if t[1].abs() > 0.94 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let s_raw = [t[1] * up[2] - t[2] * up[1], t[2] * up[0] - t[0] * up[2], t[0] * up[1] - t[1] * up[0]];
            let sl = (s_raw[0] * s_raw[0] + s_raw[1] * s_raw[1] + s_raw[2] * s_raw[2]).sqrt().max(1e-9);
            let side = [s_raw[0] / sl, s_raw[1] / sl, s_raw[2] / sl];
            let b_vec = [
                side[1] * t[2] - side[2] * t[1],
                side[2] * t[0] - side[0] * t[2],
                side[0] * t[1] - side[1] * t[0],
            ];
            let r = radii[pi];
            let mut ring = Vec::with_capacity(segs + 1);
            for k in 0..=segs {
                let a = (k % segs) as f64 / segs as f64 * TAU;
                let (ca, sa) = (a.cos(), a.sin());
                let nl = [side[0] * ca + b_vec[0] * sa, side[1] * ca + b_vec[1] * sa, side[2] * ca + b_vec[2] * sa];
                let wp = self.pt(p[0] + nl[0] * r, p[1] + nl[1] * r, p[2] + nl[2] * r);
                let wn = self.dir_world(nl[0], nl[1], nl[2]);
                ring.push(m.vertex(wp, wn, col));
            }
            rings.push(ring);
        }
        for r in 0..rings.len() - 1 {
            for k in 0..segs {
                let a = rings[r][k];
                let b = rings[r][k + 1];
                let c = rings[r + 1][k + 1];
                let d = rings[r + 1][k];
                // Outward CCW winding matching analytical +radial vertex normals
                m.tri_idx(a, c, b);
                m.tri_idx(a, d, c);
            }
        }
    }

    fn add_beam(&self, m: &mut MeshArrays, p0: [f64; 3], p1: [f64; 3], w: f64, d: f64, col: Rgb) {
        m.beam(self.pt(p0[0], p0[1], p0[2]), self.pt(p1[0], p1[1], p1[2]), w, d, col);
    }

    /// Emit a planar upward-facing quad (`+Y` normal) and optionally record walkable triangles.
    fn add_up_quad(
        &self,
        m: &mut MeshArrays,
        walk: Option<&mut Vec<[[f32; 3]; 3]>>,
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
        d: [f64; 3],
        col: Rgb,
    ) {
        let pa = self.pt(a[0], a[1], a[2]);
        let pb = self.pt(b[0], b[1], b[2]);
        let pc = self.pt(c[0], c[1], c[2]);
        let pd = self.pt(d[0], d[1], d[2]);
        let e1 = [pb[0] - pa[0], pb[2] - pa[2]];
        let e2 = [pd[0] - pa[0], pd[2] - pa[2]];
        let ordered = if e1[1] * e2[0] - e1[0] * e2[1] > 0.0 {
            [pa, pb, pc, pd]
        } else {
            [pd, pc, pb, pa]
        };
        m.quad_n(ordered[0], ordered[1], ordered[2], ordered[3], col, [0.0, 1.0, 0.0]);
        if let Some(wf) = walk {
            let f = |p: V3| [p[0] as f32, p[1] as f32, p[2] as f32];
            wf.push([f(ordered[0]), f(ordered[1]), f(ordered[2])]);
            wf.push([f(ordered[0]), f(ordered[2]), f(ordered[3])]);
        }
    }

    /// Record a two-sided vertical barrier quad in `barrier_faces` so players cannot step off decks/walls.
    fn add_barrier_quad(
        &self,
        barriers: &mut Vec<[[f32; 3]; 3]>,
        p0: [f64; 3],
        p1: [f64; 3],
        h: f64,
    ) {
        let a = self.pt(p0[0], p0[1], p0[2]);
        let b = self.pt(p1[0], p1[1], p1[2]);
        let c = self.pt(p1[0], p1[1] + h, p1[2]);
        let d = self.pt(p0[0], p0[1] + h, p0[2]);
        let f = |p: V3| [p[0] as f32, p[1] as f32, p[2] as f32];
        barriers.push([f(a), f(b), f(c)]);
        barriers.push([f(a), f(c), f(d)]);
    }
}

fn hash_u32(mut x: u64) -> u32 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as u32
}

fn hash_f64(seed: u64) -> f64 {
    (hash_u32(seed) as f64) / (u32::MAX as f64)
}

fn shade(c: Rgb, k: f64) -> Rgb {
    [(c[0] * k).clamp(0.03, 0.85), (c[1] * k).clamp(0.03, 0.85), (c[2] * k).clamp(0.03, 0.85)]
}

// ---------------------------------------------------------------------------
// Batches routed through shared 4K CC0 PBR materials & global glass-pane shader
// ---------------------------------------------------------------------------

struct Batches {
    bridge_concrete: MeshArrays,
    median_concrete: MeshArrays,
    geary_asphalt: MeshArrays,
    tactile_yellow: MeshArrays,
    fascia_letters: MeshArrays,
    canopy_steel: MeshArrays,
    hardware_metal: MeshArrays,
    planter_soil: MeshArrays,
    courtyard_brick: MeshArrays,
    courtyard_lawn: MeshArrays,
    parking_asphalt: MeshArrays,
    sf_sidewalk: MeshArrays,
    parking_paint: MeshArrays,
    banners_fabric: MeshArrays,
    soffit_lenses: MeshArrays,
    blue_glass_wall: MeshArrays,
    wall_faces: Vec<u32>,
    blue_glass_canopy: MeshArrays,
    walk_faces: Vec<[[f32; 3]; 3]>,
    barrier_faces: Vec<[[f32; 3]; 3]>,
    plants: Vec<CorridorPlant>,
    lights: Vec<LandmarkLight>,
}

impl Batches {
    fn new() -> Self {
        Self {
            bridge_concrete: MeshArrays::new("fillmore-geary:bridge-concrete:precast"),
            median_concrete: MeshArrays::new("fillmore-geary:median-concrete:concrete"),
            geary_asphalt: MeshArrays::new("fillmore-geary:geary-shoulder:asphalt"),
            tactile_yellow: MeshArrays::new("fillmore-geary:tactile-yellow:precast"),
            fascia_letters: MeshArrays::new("fillmore-geary:fascia-letters:metal"),
            canopy_steel: MeshArrays::new("fillmore-geary:canopy-steel:steel"),
            hardware_metal: MeshArrays::new("fillmore-geary:hardware-metal:metallic"),
            planter_soil: MeshArrays::new("fillmore-geary:planter-soil:planting"),
            courtyard_brick: MeshArrays::new("fillmore-geary:courtyard-brick:brick"),
            courtyard_lawn: MeshArrays::new("fillmore-geary:webster-courtyard-lawn:grass"),
            parking_asphalt: MeshArrays::new("fillmore-geary:parking-asphalt:asphalt"),
            sf_sidewalk: MeshArrays::new("fillmore-geary:sf-sidewalk:concrete"),
            parking_paint: MeshArrays::new("fillmore-geary:parking-paint:precast"),
            banners_fabric: MeshArrays::new("fillmore-geary:banners-fabric:stucco"),
            soffit_lenses: MeshArrays::new("fillmore-geary:soffit-lenses:precast"),
            blue_glass_wall: MeshArrays::new("fillmore-geary:blue-glass-wall:glass"),
            wall_faces: Vec::new(),
            blue_glass_canopy: MeshArrays::new("fillmore-geary:blue-glass-canopy:glass"),
            walk_faces: Vec::new(),
            barrier_faces: Vec::new(),
            plants: Vec::new(),
            lights: Vec::new(),
        }
    }

    fn into_structures(self) -> Vec<Structure> {
        let mut out = Vec::new();
        let mut push = |mesh: MeshArrays, cast: bool, footway: bool, material: Material| {
            let mut frozen = mesh.freeze();
            if material.surface_options.as_ref().is_some_and(|o| o["slabThicknessM"].is_number()) {
                let mut tags = vec![0i8; frozen.vertices()];
                for &first in &self.wall_faces {
                    // Only the two opposing broad faces. End caps and the
                    // decorative etching in the same draw have no slab path.
                    tags[first as usize..first as usize + 8].fill(i8::MAX);
                }
                frozen.tags = Some(tags);
            }
            if !frozen.is_empty() {
                out.push(Structure {
                    name: frozen.name.clone(),
                    cast,
                    footway,
                    kit: None,
                    material,
                    mesh: frozen,
                });
            }
        };
        let laminated_glass = |opacity: f64, roughness: f64| Material {
            draw: Some("glass-pane".into()),
            surface_options: Some(serde_json::json!({
                "opacity": opacity,
                "laminated_blue": true,
            })),
            ..plain_material(roughness, 0.0, "facade-glass")
        };

        // Opaque structures use `kit: None` + semantic CC0 suffixes so `eo_render::cc0::structure_class_for`
        // binds 4K CC0 PBR textures cleanly through the global shaders (`draw.wgsl` + `cc0.wgsl` + `look_light.wgsl`).
        push(self.bridge_concrete, true, false, plain_material(0.82, 0.0, "facade-masonry"));
        push(self.median_concrete, true, false, plain_material(0.88, 0.0, "sidewalk"));
        push(self.geary_asphalt, false, false, plain_material(0.88, 0.0, "asphalt"));
        push(self.tactile_yellow, false, false, plain_material(0.74, 0.0, "sidewalk"));
        push(self.fascia_letters, true, false, plain_material(0.26, 0.90, "facade-metal"));
        push(self.canopy_steel, true, false, plain_material(0.42, 0.0, "painted-metal"));
        push(self.hardware_metal, true, false, plain_material(0.28, 0.90, "facade-metal"));
        push(self.planter_soil, false, false, plain_material(0.92, 0.0, "ground"));
        push(self.courtyard_brick, false, false, plain_material(0.84, 0.0, "sidewalk"));
        push(self.courtyard_lawn, false, false, plain_material(0.88, 0.0, "ground"));
        push(self.parking_asphalt, false, false, plain_material(0.84, 0.0, "asphalt"));
        push(self.sf_sidewalk, true, false, plain_material(0.86, 0.0, "sidewalk"));
        push(self.parking_paint, false, false, plain_material(0.76, 0.0, "sidewalk"));
        push(self.banners_fabric, true, false, plain_material(0.86, 0.0, "fabric"));
        push(self.soffit_lenses, false, false, plain_material(0.24, 0.0, "facade-glass"));

        // Blended dark-tinted laminated architectural glass (`F_GLASS | F_BLEND`, `laminated_blue: true`).
        let mut wall = laminated_glass(0.46, 0.05);
        wall.surface_options.as_mut().unwrap()["slabThicknessM"] = serde_json::json!(WINDSCREEN_THICKNESS_M);
        push(self.blue_glass_wall, false, false, wall);
        push(self.blue_glass_canopy, false, false, laminated_glass(0.54, 0.14));

        out
    }
}

// ---------------------------------------------------------------------------
// Bridge elevation profile aligned with Fillmore St N/S ends & Geary underpass
// ---------------------------------------------------------------------------

const BRIDGE_PROFILE_SAMPLES: usize = 17;

struct BridgeProfile {
    half_span: f64,
    west_y: [f64; BRIDGE_PROFILE_SAMPLES],
    east_y: [f64; BRIDGE_PROFILE_SAMPLES],
    girder_depth: f64,
    /// Outer fascia edges aligned to `eo-street` Fillmore Bridge `4.80 m` dark-brick sidewalks
    /// (`west_outer_x = -12.55 m`, inner knee-wall `-12.20 m`; `east_outer_x = +11.55 m`, inner `+11.20 m`).
    west_outer_x: f64,
    east_outer_x: f64,
    /// Unified `13.80 m` curb-to-curb Fillmore Bridge roadway edges (`lx ∈ [-7.40, +6.40]`).
    west_curb_x: f64,
    east_curb_x: f64,
}

impl BridgeProfile {
    fn compute(frame: &LocalFrame, span_m: f64, std: &FillmoreStandards, q: &StreetQuery<'_>) -> Self {
        let half_span = 0.5 * span_m;
        let s_pt = eo_data::groundscale::plan(FILLMORE_BRIDGE_S_SURVEYED);
        let n_pt = eo_data::groundscale::plan(FILLMORE_BRIDGE_N_SURVEYED);
        let y_s_raw = (q.surface_at)(s_pt[0], s_pt[1]) + std.curb_height;
        let y_n_raw = (q.surface_at)(n_pt[0], n_pt[1]) + std.curb_height;

        // Sample Geary EB & WB roadbed directly underneath Fillmore Bridge.
        let mut under_max = f64::NEG_INFINITY;
        for &ux in &[-8.0_f64, 0.0, 8.0] {
            for &uz in &[-6.5_f64, 0.0, 6.5] {
                let p = frame.xz(ux, uz);
                under_max = under_max.max((q.surface_at)(p[0], p[1]));
            }
        }
        let underpass_floor_y = if under_max.is_finite() { under_max } else { y_s_raw - 5.2 };

        // Unified `13.80 m` Fillmore Bridge roadway (`254466689`, `lx ∈ [-7.40, +6.40]`, `half = 6.90 m`)
        // flanked by `4.80 m` native dark-brick sidewalks (`[-12.20, -7.40]` & `[+6.40, +11.20]`)
        // and `0.35 m` charcoal concrete knee-walls (`west_outer_x = -12.55`, `east_outer_x = +11.55`).
        let gs = eo_data::groundscale::scale();
        let road_half_x = q.fillmore_half_width.clamp(2.80, 8.50);
        let west_curb_x = -7.40 * gs;
        let east_curb_x = 6.40 * gs;
        let west_outer_x = -12.55 * gs;
        let east_outer_x = 11.55 * gs;

        let linear_mid = 0.5 * (y_s_raw + y_n_raw);
        let fallback_mid = linear_mid.max(underpass_floor_y + MIN_CLEARANCE_HEADROOM_M + 0.35);
        let fallback_lift = (fallback_mid - linear_mid).max(0.0);
        let fallback_y = |t: f64| -> f64 {
            let lin = y_n_raw + (y_s_raw - y_n_raw) * t;
            if fallback_lift < 1e-4 {
                lin
            } else {
                let s = (std::f64::consts::PI * t).sin();
                lin + fallback_lift * (s * s)
            }
        };

        // Sample per-side Fillmore Bridge deck gutter heights directly from `eo-structures`
        // (`254466689` swept cross-section at `west_curb_x = -7.40` / `east_curb_x = +6.40`,
        // falling back to `±road_half_x.min(6.40)` if `--no-underpass-bridge-fix` narrows the deck)
        // + SF 152 mm curb so knee-walls, canopies, fascia & manholes seat flush (`0 mm` gap).
        let mut west_y = [0.0_f64; BRIDGE_PROFILE_SAMPLES];
        let mut east_y = [0.0_f64; BRIDGE_PROFILE_SAMPLES];
        let fb_hw = road_half_x.min(6.40 * gs);
        for i in 0..BRIDGE_PROFILE_SAMPLES {
            let t = i as f64 / (BRIDGE_PROFILE_SAMPLES - 1) as f64;
            let lz = -half_span + 2.0 * half_span * t;
            let fb = fallback_y(t);
            let wp = frame.xz(west_curb_x, lz);
            let wp_fb = frame.xz(-fb_hw, lz);
            let ep = frame.xz(east_curb_x, lz);
            let ep_fb = frame.xz(fb_hw, lz);
            west_y[i] = q
                .bridge_deck_at
                .and_then(|f| f(wp[0], wp[1]).or_else(|| f(wp_fb[0], wp_fb[1])))
                .map(|ry| ry + std.curb_height)
                .unwrap_or(fb);
            east_y[i] = q
                .bridge_deck_at
                .and_then(|f| f(ep[0], ep[1]).or_else(|| f(ep_fb[0], ep_fb[1])))
                .map(|ry| ry + std.curb_height)
                .unwrap_or(fb);
        }

        let mid_idx = BRIDGE_PROFILE_SAMPLES / 2;
        let y_mid_deck = 0.5 * (west_y[mid_idx] + east_y[mid_idx]);
        let girder_depth = (y_mid_deck - (underpass_floor_y + 3.95))
            .clamp(0.68, (span_m * std.girder_depth_ratio).clamp(0.82, 0.96));

        Self {
            half_span,
            west_y,
            east_y,
            girder_depth,
            west_outer_x,
            east_outer_x,
            west_curb_x,
            east_curb_x,
        }
    }

    fn sample_table(table: &[f64; BRIDGE_PROFILE_SAMPLES], half_span: f64, lz: f64) -> f64 {
        let t = ((lz + half_span) / (2.0 * half_span)).clamp(0.0, 1.0);
        let scaled = t * (BRIDGE_PROFILE_SAMPLES - 1) as f64;
        let i0 = (scaled.floor() as usize).min(BRIDGE_PROFILE_SAMPLES - 2);
        let frac = scaled - i0 as f64;
        table[i0] + (table[i0 + 1] - table[i0]) * frac
    }

    /// Exact sidewalk top elevation on West (`side < 0`) or East (`side > 0`) bridge deck at `lz`.
    #[inline]
    fn deck_y_side(&self, side: f64, lz: f64) -> f64 {
        if side < 0.0 {
            Self::sample_table(&self.west_y, self.half_span, lz)
        } else {
            Self::sample_table(&self.east_y, self.half_span, lz)
        }
    }

    /// Mean bridge deck elevation at `lz` (used for centerline soffit luminaires).
    #[inline]
    fn deck_y(&self, lz: f64) -> f64 {
        0.5 * (self.deck_y_side(-1.0, lz) + self.deck_y_side(1.0, lz))
    }

    #[inline]
    fn soffit_y_side(&self, side: f64, lz: f64) -> f64 {
        self.deck_y_side(side, lz) - self.girder_depth
    }

    #[inline]
    fn soffit_y(&self, lz: f64) -> f64 {
        self.deck_y(lz) - self.girder_depth
    }
}

// ---------------------------------------------------------------------------
// Subsystem 1: Fillmore Bridge Concrete Fascia Girders, Soffits, Manholes & Walk Collision
// (Roadway `[-7.40, +6.40]` is drawn natively by `eo-structures`; `4.80 m` dark running-bond
// brick sidewalks, crimson curbs, curved corner aprons, and ADA tactile ramps are drawn
// natively by `eo-street` — ZERO double-drawn pavers, asphalt strips, or corner pads here!)
// ---------------------------------------------------------------------------

fn build_bridge_fascia_and_manholes(
    f: &LocalFrame,
    p: &BridgeProfile,
    _std: &FillmoreStandards,
    b: &mut Batches,
    rep: &mut Report,
) {
    let concrete_main = srgb_hex(0x8e8a80); // weathered warm taupe-grey SF bridge concrete (Photo 03)
    let concrete_coping = srgb_hex(0x9c988e);
    let concrete_soffit = srgb_hex(0x76736a);
    let concrete_reveal = srgb_hex(0x6d6a62); // recessed architectural fascia reveal panel behind FILLMORE

    let walk_z_lo = -12.80_f64.max(-p.half_span);
    let walk_z_hi = 12.80_f64.min(p.half_span);
    let fascia_z_lo = -10.35_f64.max(-p.half_span);
    let fascia_z_hi = 11.35_f64.min(p.half_span);
    let segs: usize = BRIDGE_PROFILE_SAMPLES - 1;

    for &(side, outer_x, curb_x) in &[
        (-1.0_f64, p.west_outer_x, p.west_curb_x),
        (1.0_f64, p.east_outer_x, p.east_curb_x),
    ] {
        let inward = -side;
        let walk_outer_x = outer_x + inward * 0.35; // -12.20 West / +11.20 East (flush with knee-wall inner face)
        let (wx0, wx1) = (curb_x.min(walk_outer_x), curb_x.max(walk_outer_x));
        // Underside structural soffit slab recessed strictly below (`ya - 0.045 m`) and behind
        // `eo-street`'s native dark-brick sidewalk paving so zero Z-fighting ever occurs.
        let slab_in_x = curb_x + side * 0.16;
        let slab_out_x = outer_x - side * 0.06;
        let (slab_x0, slab_x1) = (slab_in_x.min(slab_out_x), slab_in_x.max(slab_out_x));

        for i in 0..segs {
            let za = walk_z_lo + (walk_z_hi - walk_z_lo) * (i as f64 / segs as f64);
            let zb = walk_z_lo + (walk_z_hi - walk_z_lo) * ((i + 1) as f64 / segs as f64);
            let zm = 0.5 * (za + zb);
            let ya = p.deck_y_side(side, za);
            let yb = p.deck_y_side(side, zb);
            let sof_a = p.soffit_y_side(side, za);
            let sof_b = p.soffit_y_side(side, zb);
            let cap_z0 = i == 0;
            let cap_z1 = i + 1 == segs;

            // 1. Collision-only walkable deck triangles (ZERO duplicate rendered surface: `eo-street`
            //    draws the `BrickRunningBond` sidewalk paving natively!) keeping `Decks` / `corridor_life`
            //    and player traversal rock-solid over the `4.80 m` elevated bridge walks.
            {
                let wp0 = f.pt(wx0, ya, za);
                let wp1 = f.pt(wx1, ya, za);
                let wp2 = f.pt(wx1, yb, zb);
                let wp3 = f.pt(wx0, yb, zb);
                let to3 = |v: V3| [v[0] as f32, v[1] as f32, v[2] as f32];
                b.walk_faces.push([to3(wp0), to3(wp2), to3(wp1)]);
                b.walk_faces.push([to3(wp0), to3(wp3), to3(wp2)]);
            }

            // 2. Smoothly sloped architectural concrete fascia girder across the depressed Geary
            //    expressway span (`fascia_z_lo..fascia_z_hi`) carrying `F I L L M O R E`!
            if zm >= fascia_z_lo && zm <= fascia_z_hi {
                let upper_bot_a = ya - 0.76;
                let upper_bot_b = yb - 0.76;
                let fascia_in = outer_x - side * 0.42;
                let upper_x0 = outer_x.min(fascia_in);
                let upper_x1 = outer_x.max(fascia_in);
                let fcap0 = za <= fascia_z_lo + 1.8;
                let fcap1 = zb >= fascia_z_hi - 1.8;

                // Top overhanging beveled coping lip (+0.055 m proud, smoothly sloped from `ya` to `yb`)
                let lip_out = outer_x + side * 0.055;
                let (lx0, lx1) = (lip_out.min(fascia_in), lip_out.max(fascia_in));
                f.add_sloped_beveled_z_strip(
                    &mut b.bridge_concrete,
                    lx0,
                    lx1,
                    ya - 0.11,
                    ya + 0.03,
                    yb - 0.11,
                    yb + 0.03,
                    za,
                    zb,
                    0.02,
                    concrete_coping,
                    shade(concrete_coping, 1.04),
                    true,
                    fcap0,
                    fcap1,
                );

                // Main vertical fascia beam face
                let bay_k = 0.985 + 0.03 * hash_f64((i as u64) * 53 + if side < 0.0 { 1 } else { 2 });
                let fcol = shade(concrete_main, bay_k);
                f.add_sloped_z_box(
                    &mut b.bridge_concrete,
                    upper_x0,
                    upper_x1,
                    upper_bot_a,
                    ya - 0.10,
                    upper_bot_b,
                    yb - 0.10,
                    za,
                    zb,
                    fcol,
                    ALL,
                    fcap0,
                    fcap1,
                );

                // Subtle horizontal architectural fascia frame moldings & smooth recessed dark-slate
                // architectural spandrel backing panel behind `F I L L M O R E` so champagne-bronze
                // letters read with crisp contrast day & night even under rain-wet concrete.
                if zm >= -9.1 && zm <= 8.4 {
                    let panel_out = outer_x + side * 0.014;
                    let (px0, px1) = (outer_x.min(panel_out), outer_x.max(panel_out));
                    f.add_sloped_z_box(
                        &mut b.canopy_steel,
                        px0,
                        px1,
                        ya - 0.70,
                        ya - 0.16,
                        yb - 0.70,
                        yb - 0.16,
                        za,
                        zb,
                        srgb_hex(0x2b2f35),
                        ALL,
                        false,
                        false,
                    );
                    let trim_out = outer_x + side * 0.032;
                    let (tx0, tx1) = (outer_x.min(trim_out), outer_x.max(trim_out));
                    f.add_sloped_z_box(
                        &mut b.bridge_concrete,
                        tx0,
                        tx1,
                        ya - 0.18,
                        ya - 0.125,
                        yb - 0.18,
                        yb - 0.125,
                        za,
                        zb,
                        concrete_reveal,
                        ALL,
                        false,
                        false,
                    );
                    f.add_sloped_z_box(
                        &mut b.bridge_concrete,
                        tx0,
                        tx1,
                        ya - 0.735,
                        ya - 0.68,
                        yb - 0.735,
                        yb - 0.68,
                        za,
                        zb,
                        concrete_reveal,
                        ALL,
                        false,
                        false,
                    );
                }

                // Recessed lower shadow girder step (inset 0.16 m from outer fascia, smoothly sloped to `soffit_y`)
                let lower_out = outer_x - side * 0.16;
                let (bx0, bx1) = if side < 0.0 {
                    (lower_out, curb_x + 0.25)
                } else {
                    (curb_x - 0.25, lower_out)
                };
                f.add_sloped_z_box(
                    &mut b.bridge_concrete,
                    bx0,
                    bx1,
                    sof_a,
                    upper_bot_a + 0.02,
                    sof_b,
                    upper_bot_b + 0.02,
                    za,
                    zb,
                    concrete_soffit,
                    ALL,
                    fcap0,
                    fcap1,
                );
            }

            // 3. Structural underside sidewalk soffit deck slab closing gap cleanly between girder & roadway.
            f.add_sloped_z_box(
                &mut b.bridge_concrete,
                slab_x0,
                slab_x1,
                ya - 0.34,
                ya - 0.045,
                yb - 0.34,
                yb - 0.045,
                za,
                zb,
                concrete_soffit,
                Faces { top: false, bottom: true },
                cap_z0,
                cap_z1,
            );
        }

        // 4. Clean flush circular SF weathered cast-iron utility manhole lids centered in the 4.80 m
        //    Fillmore Bridge sidewalks (matching Photo 11!).
        let walk_mid_x = 0.5 * (wx0 + wx1);
        let iron_collar = srgb_hex(0x666a70);
        let iron_groove = srgb_hex(0x4a4e54);
        let iron_lid = srgb_hex(0x5c6066);
        for &mz in &[-5.6_f64, 5.2_f64] {
            let r_outer = 0.39_f64;
            let r_mid = 0.345_f64;
            let r_inner = 0.305_f64;
            let sides = 20usize;
            let ctr_y = p.deck_y_side(side, mz) + 0.008;
            let ctr = f.pt(walk_mid_x, ctr_y, mz);
            for k in 0..sides {
                let a0 = TAU * (k as f64) / (sides as f64);
                let a1 = TAU * ((k + 1) as f64) / (sides as f64);
                let (c0, s0) = (a0.cos(), a0.sin());
                let (c1, s1) = (a1.cos(), a1.sin());
                let (x0_i, z0_i) = (walk_mid_x + r_inner * c0, mz + r_inner * s0);
                let (x1_i, z1_i) = (walk_mid_x + r_inner * c1, mz + r_inner * s1);
                let (x0_m, z0_m) = (walk_mid_x + r_mid * c0, mz + r_mid * s0);
                let (x1_m, z1_m) = (walk_mid_x + r_mid * c1, mz + r_mid * s1);
                let (x0_o, z0_o) = (walk_mid_x + r_outer * c0, mz + r_outer * s0);
                let (x1_o, z1_o) = (walk_mid_x + r_outer * c1, mz + r_outer * s1);
                let y0_i = p.deck_y_side(side, z0_i) + 0.008;
                let y1_i = p.deck_y_side(side, z1_i) + 0.008;
                let y0_m = p.deck_y_side(side, z0_m) + 0.006;
                let y1_m = p.deck_y_side(side, z1_m) + 0.006;
                let y0_o = p.deck_y_side(side, z0_o) + 0.002;
                let y1_o = p.deck_y_side(side, z1_o) + 0.002;
                let p0i = f.pt(x0_i, y0_i, z0_i);
                let p1i = f.pt(x1_i, y1_i, z1_i);
                let p0m = f.pt(x0_m, y0_m, z0_m);
                let p1m = f.pt(x1_m, y1_m, z1_m);
                let p0o = f.pt(x0_o, y0_o, z0_o);
                let p1o = f.pt(x1_o, y1_o, z1_o);
                b.hardware_metal.tri(ctr, p1i, p0i, iron_lid);
                b.hardware_metal.quad(p0i, p1i, p1m, p0m, iron_groove);
                b.hardware_metal.quad(p0m, p1m, p1o, p0o, iron_collar);
            }
        }

        // 5. End closure pilasters anchoring the bridge fascia cleanly into the N/S retaining-wall abutments
        //    (`-9.55 m` North, `+10.55 m` South — keeping all 4 curved concrete bridge corners 100% open!).
        for &end_z in &[-9.55_f64, 10.55_f64] {
            let ey = p.deck_y_side(side, end_z);
            let esof = p.soffit_y_side(side, end_z);
            f.add_box(
                &mut b.bridge_concrete,
                (outer_x - side * 0.45).min(outer_x + side * 0.06),
                (outer_x - side * 0.45).max(outer_x + side * 0.06),
                esof - 0.15,
                ey + 0.04,
                end_z - 0.25,
                end_z + 0.25,
                concrete_main,
                ALL,
            );
        }

        rep.bridge_sidewalk_decks += 1;
    }
}

// ---------------------------------------------------------------------------
// Subsystem 2: 3D Architectural `F I L L M O R E` Fascia Lettering (West & East)
// ---------------------------------------------------------------------------

/// Emit a single crisp 3D beveled architectural sans-serif glyph in the fascia plane (`u` = left-to-right
/// along fascia as viewed from oncoming traffic, `v` = vertical height in `[0, h]`, `depth` proud of face).
#[allow(clippy::too_many_arguments)]
fn add_fascia_glyph(
    f: &LocalFrame,
    m: &mut MeshArrays,
    ch: char,
    face_x: f64,
    out_sign: f64, // -1.0 for West fascia (facing -X), +1.0 for East fascia (facing +X)
    center_z: f64,
    y_bot: f64,
    h: f64,
    w: f64,
    t: f64,     // stroke width
    depth: f64, // proud relief (+0.055 m)
    col: Rgb,
) {
    // Looking East (+X) at West fascia (out_sign = -1): left-to-right is North (-Z) -> South (+Z), so u_dir = +1.
    // Looking West (-X) at East fascia (out_sign = +1): left-to-right is South (+Z) -> North (-Z), so u_dir = -1.
    let u_dir = -out_sign;
    let x0 = face_x - out_sign * 0.005;
    let x1 = face_x + out_sign * depth;
    let bar = |m: &mut MeshArrays, u0: f64, u1: f64, v0: f64, v1: f64| {
        let za = center_z + u_dir * (u0 - 0.5) * w;
        let zb = center_z + u_dir * (u1 - 0.5) * w;
        f.add_box(m, x0, x1, y_bot + v0 * h, y_bot + v1 * h, za, zb, col, ALL);
    };
    let diag = |m: &mut MeshArrays, ua: f64, va: f64, ub: f64, vb: f64| {
        let xm = 0.5 * (x0 + x1);
        let za = center_z + u_dir * (ua - 0.5) * w;
        let zb = center_z + u_dir * (ub - 0.5) * w;
        f.add_beam(m, [xm, y_bot + va * h, za], [xm, y_bot + vb * h, zb], depth, t, col);
    };

    let tw = (t / w).clamp(0.14, 0.30);
    let th = (t / h).clamp(0.12, 0.24);

    match ch {
        'F' => {
            bar(m, 0.0, tw, 0.0, 1.0);
            bar(m, 0.0, 1.0, 1.0 - th, 1.0);
            bar(m, 0.0, 0.78, 0.48 - 0.5 * th, 0.48 + 0.5 * th);
        }
        'I' => {
            bar(m, 0.5 - 0.5 * tw, 0.5 + 0.5 * tw, 0.0, 1.0);
            bar(m, 0.16, 0.84, 0.0, th * 0.85);
            bar(m, 0.16, 0.84, 1.0 - th * 0.85, 1.0);
        }
        'L' => {
            bar(m, 0.0, tw, 0.0, 1.0);
            bar(m, 0.0, 0.95, 0.0, th);
        }
        'M' => {
            bar(m, 0.0, tw, 0.0, 1.0);
            bar(m, 1.0 - tw, 1.0, 0.0, 1.0);
            diag(m, 0.5 * tw, 0.94, 0.50, 0.24);
            diag(m, 1.0 - 0.5 * tw, 0.94, 0.50, 0.24);
        }
        'O' => {
            let cut = 0.16;
            bar(m, 0.0, tw, cut, 1.0 - cut);
            bar(m, 1.0 - tw, 1.0, cut, 1.0 - cut);
            bar(m, cut, 1.0 - cut, 0.0, th);
            bar(m, cut, 1.0 - cut, 1.0 - th, 1.0);
            // Chamfered corners for crisp architectural oval 'O'
            diag(m, 0.5 * tw, 1.0 - cut, cut, 1.0 - 0.5 * th);
            diag(m, 1.0 - cut, 1.0 - 0.5 * th, 1.0 - 0.5 * tw, 1.0 - cut);
            diag(m, 0.5 * tw, cut, cut, 0.5 * th);
            diag(m, 1.0 - cut, 0.5 * th, 1.0 - 0.5 * tw, cut);
        }
        'R' => {
            bar(m, 0.0, tw, 0.0, 1.0);
            bar(m, 0.0, 0.84, 1.0 - th, 1.0);
            bar(m, 0.0, 0.84, 0.48 - 0.5 * th, 0.48 + 0.5 * th);
            bar(m, 0.84 - tw, 0.92, 0.52, 1.0 - 0.5 * th);
            diag(m, 0.54, 0.48, 0.96, 0.04);
        }
        'E' => {
            bar(m, 0.0, tw, 0.0, 1.0);
            bar(m, 0.0, 0.96, 1.0 - th, 1.0);
            bar(m, 0.0, 0.78, 0.50 - 0.5 * th, 0.50 + 0.5 * th);
            bar(m, 0.0, 0.96, 0.0, th);
        }
        _ => {}
    }
}

fn build_fascia_lettering(f: &LocalFrame, p: &BridgeProfile, b: &mut Batches, rep: &mut Report) {
    let letters: [char; 8] = ['F', 'I', 'L', 'L', 'M', 'O', 'R', 'E'];
    // High-contrast brushed champagne-bronze architectural metal over the recessed dark-slate
    // fascia frieze band so `F I L L M O R E` reads cleanly both in daylight and wet-night underpass.
    let bronze_col = srgb_hex(0xcab58a);
    let letter_h = 0.47;
    let letter_w = 0.36;
    let stroke_t = 0.080;
    let relief_depth = 0.070;
    // Centered cleanly inside the open underpass span (`lz ∈ [-8.12, +7.42]`) so all 8 letters
    // `F  I  L  L  M  O  R  E` sit 100% unclipped with comfortable margins at both abutments.
    let z_center = -0.35_f64;
    let pitch_z = 2.22_f64;
    let total_span = pitch_z * (letters.len() - 1) as f64;

    for &(face_x, out_sign) in &[(p.west_outer_x, -1.0_f64), (p.east_outer_x, 1.0_f64)] {
        let u_dir = -out_sign;
        let mount_x = face_x + out_sign * 0.014;
        for (idx, &ch) in letters.iter().enumerate() {
            let cz = z_center + u_dir * (-0.5 * total_span + idx as f64 * pitch_z);
            let y_bot = p.deck_y_side(out_sign, cz) - 0.665;
            add_fascia_glyph(
                f,
                &mut b.fascia_letters,
                ch,
                mount_x,
                out_sign,
                cz,
                y_bot,
                letter_h,
                letter_w,
                stroke_t,
                relief_depth,
                bronze_col,
            );
            rep.fascia_letters += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Subsystem 3: Mildred Howard / Winder Gibson Blue Laminated Glass Walls & Canopies
// ---------------------------------------------------------------------------

fn build_blue_glass_canopies(f: &LocalFrame, p: &BridgeProfile, b: &mut Batches, rep: &mut Report) {
    // Palette calibrated strictly from Photos 01, 03, and 11 (linear range 0.03..0.85):
    // Lifted architectural charcoal knee-wall (`0x3a3e44`) so concrete form texture reads cleanly instead of crushed black.
    let knee_charcoal = srgb_hex(0x3a3e44);
    let knee_top = srgb_hex(0x484d54);
    let navy_steel = srgb_hex(0x1f3a5c); // signature Fillmore Bridge cylindrical blue steel columns (Photo 11)
    let navy_dark = srgb_hex(0x192e4a);
    let stainless = srgb_hex(0xb8c0c8); // spider clamps & glazing standoffs
    let mast_galv = srgb_hex(0xa8aeb4); // tall vertical overhead trolley/accent masts (Photo 03)
    let luminaire_bar = srgb_hex(0x464c52);

    // 3-tier dark architectural laminated glass palette calibrated to real-world photos
    // (deep smoked slate-navy -> muted steel-teal -> cool smoked slate-blue; all satisfy `b > max(r, g) * 1.12`)
    let glass_cobalt = srgb_hex(0x1c3252);
    let glass_cerulean = srgb_hex(0x284b66);
    let glass_ice = srgb_hex(0x466378);
    let glass_canopy_sky = srgb_hex(0x3a5a6e); // Photo 11 muted frosted slate-teal canopy glass

    // Span the 3-tier blue laminated glass windscreen, charcoal concrete knee-wall, navy columns,
    // and cantilevered glass canopy STRICTLY across the open depressed Geary expressway trench
    // (`-9.45 m` North retaining wall to `+10.45 m` South retaining wall, matching Photo 11!).
    // Keeping `[-13.25..-9.45]` & `[+10.45..+13.25]` open lets all 4 Geary promenade sidewalks connect
    // straight onto the Fillmore Bridge pedestrian deck with zero blocking glass wall!
    let z_lo = -9.45_f64;
    let z_hi = 10.45_f64;
    let bays: usize = 9;
    let bay_len = (z_hi - z_lo) / bays as f64; // ~2.21 m per bay (matches real Photo 11 column spacing!)
    let knee_h = 0.76;
    let col_h = 3.04;
    let canopy_reach = 2.65; // cantilevered ~55% over the ~4.8 m pedestrian sidewalk (Photo 11)

    for &(side, outer_x) in &[(-1.0_f64, p.west_outer_x), (1.0_f64, p.east_outer_x)] {
        let inward = -side; // +1 for West side (cantilevers East over walk), -1 for East side (cantilevers West)
        // Knee-wall (`0.35 m` wide) sits flush against `eo-street`'s bridge sidewalk edge (`-12.20` W / `+11.20` E).
        // Navy steel columns stand flush along the inner knee-wall shoulder (`-12.25` W / `+11.25` E, matching Photo 11)
        // leaving 100% clear space for native `eo-props` benches at `-11.85` W / `+10.85` E!
        let wall_x = outer_x + inward * 0.175;
        let col_x = outer_x + inward * 0.30;
        let glass_x = outer_x + inward * 0.175;
        let poem_etch_col = srgb_hex(0x6488a2); // frosted pale ice-cyan poem etching (b > max(r,g)*1.12)

        // 1. Continuous smoothly sloped beveled dark-charcoal concrete knee-wall + safety barrier faces.
        for i in 0..bays {
            let za = z_lo + i as f64 * bay_len;
            let zb = za + bay_len;
            let ya = p.deck_y_side(side, za);
            let yb = p.deck_y_side(side, zb);
            f.add_sloped_beveled_z_strip(
                &mut b.bridge_concrete,
                wall_x - 0.175,
                wall_x + 0.175,
                ya - 0.04,
                ya + knee_h,
                yb - 0.04,
                yb + knee_h,
                za,
                zb,
                0.03,
                knee_charcoal,
                knee_top,
                false,
                i == 0,
                i + 1 == bays,
            );
            f.add_barrier_quad(&mut b.barrier_faces, [wall_x, ya, za], [wall_x, yb, zb], 2.4);
        }

        // 2. Smooth 16-sided cylindrical navy-blue steel columns, angled cantilevered rafters & spider fittings.
        for i in 0..=bays {
            let cz = z_lo + i as f64 * bay_len;
            let y0 = p.deck_y_side(side, cz);

            // Circular bolted steel base flange
            f.add_smooth_cyl(
                &mut b.canopy_steel,
                col_x,
                cz,
                y0 - 0.01,
                y0 + 0.06,
                0.155,
                0.145,
                16,
                0,
                0.0,
                navy_dark,
                navy_steel,
                true,
                false,
            );
            // Smooth 16-sided cylindrical navy-blue steel shaft
            f.add_smooth_cyl(
                &mut b.canopy_steel,
                col_x,
                cz,
                y0 + 0.05,
                y0 + col_h,
                0.105,
                0.105,
                16,
                0,
                0.0,
                navy_dark,
                navy_steel,
                true,
                false,
            );
            // Horizontal collar bracket connecting column to outer glazing stanchion
            f.add_beam(
                &mut b.canopy_steel,
                [col_x, y0 + knee_h + 0.18, cz],
                [glass_x, y0 + knee_h + 0.18, cz],
                0.07,
                0.07,
                navy_steel,
            );
            f.add_beam(
                &mut b.canopy_steel,
                [col_x, y0 + col_h - 0.14, cz],
                [glass_x, y0 + col_h - 0.14, cz],
                0.08,
                0.09,
                navy_steel,
            );
            // Outer vertical dark-steel glazing fin mullion at each column line
            f.add_box(
                &mut b.canopy_steel,
                glass_x - 0.045,
                glass_x + 0.045,
                y0 + knee_h - 0.02,
                y0 + col_h - 0.04,
                cz - 0.045,
                cz + 0.045,
                navy_dark,
                ALL,
            );

            // Angled cantilevered steel canopy rafter beam extending inward over the pedestrian sidewalk (Photo 11)
            let rafter_out = [outer_x - inward * 0.12, y0 + col_h - 0.16, cz];
            let rafter_in = [col_x + inward * canopy_reach, y0 + col_h + 0.24, cz];
            f.add_beam(&mut b.canopy_steel, rafter_out, rafter_in, 0.11, 0.16, navy_steel);
            // Diagonal knee brace strut under the cantilevered rafter
            f.add_beam(
                &mut b.canopy_steel,
                [col_x, y0 + col_h - 0.56, cz],
                [col_x + inward * 0.92, y0 + col_h + 0.02, cz],
                0.075,
                0.09,
                navy_dark,
            );

            rep.canopy_columns += 1;

            // Tall slender silver-galvanized vertical overhead trolley/accent masts rising above canopy (Photo 03)
            if i == 1 || i == 3 || i == 5 || i == 7 || i == 8 {
                let mast_x = outer_x + inward * 0.14;
                f.add_smooth_cyl(
                    &mut b.hardware_metal,
                    mast_x,
                    cz,
                    y0 + col_h - 0.10,
                    y0 + col_h + 2.95,
                    0.062,
                    0.040,
                    12,
                    0,
                    0.0,
                    mast_galv,
                    shade(mast_galv, 1.06),
                    true,
                    false,
                );
                // Top decorative finial cap collar
                f.add_smooth_cyl(
                    &mut b.hardware_metal,
                    mast_x,
                    cz,
                    y0 + col_h + 2.92,
                    y0 + col_h + 3.04,
                    0.056,
                    0.024,
                    12,
                    0,
                    0.0,
                    stainless,
                    stainless,
                    true,
                    false,
                );
                rep.trolley_masts += 1;
            }
        }

        // Brushed-steel rainwater downspouts tucked neatly inside columns 2 and 7 (Photo 11)
        for &di in &[2usize, 7] {
            let dz = z_lo + di as f64 * bay_len;
            let dy0 = p.deck_y_side(side, dz);
            let px = col_x - inward * 0.14;
            f.add_smooth_cyl(
                &mut b.hardware_metal,
                px,
                dz,
                dy0 + 0.02,
                dy0 + col_h - 0.12,
                0.032,
                0.032,
                10,
                0,
                0.0,
                stainless,
                shade(stainless, 0.92),
                true,
                false,
            );
        }

        // 3. Longitudinal canopy steel header beams, purlins, 3-tier blue laminated glass wall panels,
        //    stainless steel spider clamps, cantilevered frosted pale-blue glass roof, and canopy downlights!
        let bands: [(f64, f64, Rgb); 3] = [
            (knee_h + 0.03, knee_h + 0.71, glass_cobalt),
            (knee_h + 0.74, knee_h + 1.43, glass_cerulean),
            (knee_h + 1.46, col_h - 0.16, glass_ice),
        ];

        for i in 0..bays {
            let za = z_lo + i as f64 * bay_len;
            let zb = za + bay_len;
            let z_mid = 0.5 * (za + zb);
            let ya = p.deck_y_side(side, za);
            let yb = p.deck_y_side(side, zb);
            let ym = p.deck_y_side(side, z_mid);

            // Longitudinal header beams along column line, outer eaves, and cantilevered mid-purlin
            f.add_beam(&mut b.canopy_steel, [col_x, ya + col_h - 0.06, za], [col_x, yb + col_h - 0.06, zb], 0.12, 0.16, navy_steel);
            f.add_beam(
                &mut b.canopy_steel,
                [outer_x - inward * 0.06, ya + col_h - 0.14, za],
                [outer_x - inward * 0.06, yb + col_h - 0.14, zb],
                0.08,
                0.11,
                navy_dark,
            );
            f.add_beam(
                &mut b.canopy_steel,
                [col_x + inward * (canopy_reach * 0.56), ya + col_h + 0.08, za],
                [col_x + inward * (canopy_reach * 0.56), yb + col_h + 0.08, zb],
                0.08,
                0.10,
                navy_steel,
            );
            // Outer sleek roof fascia drip bar at cantilevered edge
            f.add_beam(
                &mut b.canopy_steel,
                [col_x + inward * (canopy_reach - 0.18), ya + col_h + 0.20, za],
                [col_x + inward * (canopy_reach - 0.18), yb + col_h + 0.20, zb],
                0.065,
                0.085,
                navy_dark,
            );

            // Mid-bay slender glazing stanchion dividing each structural bay into 2 crisp glass sub-panels
            f.add_box(
                &mut b.canopy_steel,
                glass_x - 0.028,
                glass_x + 0.028,
                ym + knee_h - 0.01,
                ym + col_h - 0.12,
                z_mid - 0.024,
                z_mid + 0.024,
                navy_dark,
                ALL,
            );

            // 3-tier laminated blue glass windscreen panels (2 sub-panels × 3 horizontal bands = 6 panes/bay),
            // smoothly sloped along `deck_y_side(side, s0)..deck_y_side(side, s1)` with crisp planar outward normals.
            let sub_spans = [(za + 0.055, z_mid - 0.035), (z_mid + 0.035, zb - 0.055)];
            for &(s0, s1) in &sub_spans {
                let sy0 = p.deck_y_side(side, s0);
                let sy1 = p.deck_y_side(side, s1);
                for (bi, &(by0, by1, base_col)) in bands.iter().enumerate() {
                    let drift = 0.96 + 0.08 * hash_f64((i as u64) * 97 + (bi as u64) * 19 + if side > 0.0 { 7 } else { 0 });
                    let gcol = shade(base_col, drift);
                    // Real 22 mm thick architectural laminated glass slab (`glass-pane` + `laminated_blue: true`)
                    let first = b.blue_glass_wall.vertex_count();
                    f.add_sloped_z_box(
                        &mut b.blue_glass_wall,
                        glass_x - 0.5 * WINDSCREEN_THICKNESS_M,
                        glass_x + 0.5 * WINDSCREEN_THICKNESS_M,
                        sy0 + by0,
                        sy0 + by1,
                        sy1 + by0,
                        sy1 + by1,
                        s0,
                        s1,
                        gcol,
                        ALL,
                        true,
                        true,
                    );
                    if b.blue_glass_wall.vertex_count() == first + 24 {
                        b.wall_faces.push(first);
                    }
                    rep.blue_glass_panels += 1;

                    // Crisp 4-point stainless-steel spider clamps aligned to sloped glass panel corners (Photo 11)
                    for &cz_c in &[s0 + 0.06, s1 - 0.06] {
                        let sy_c = p.deck_y_side(side, cz_c);
                        for &cy_c in &[sy_c + by0 + 0.07, sy_c + by1 - 0.07] {
                            f.add_box(
                                &mut b.hardware_metal,
                                glass_x - 0.028,
                                glass_x + 0.028,
                                cy_c - 0.024,
                                cy_c + 0.024,
                                cz_c - 0.024,
                                cz_c + 0.024,
                                stainless,
                                ALL,
                            );
                        }
                    }

                    // Subtle etched frosted horizontal poetry bands on middle cerulean tier (Mildred Howard's
                    // "Three Shades of Blue" / Quincy Troupe's "Shades of Blue for a Blue Bridge", A1).
                    if bi == 1 {
                        let span_s = (s1 - s0).max(0.2);
                        for li in 0..3 {
                            let frac_y = 0.26 + li as f64 * 0.24;
                            let hy = by0 + (by1 - by0) * frac_y;
                            let h_line = 0.011;
                            let inset_a = 0.10 + 0.05 * hash_f64((i as u64) * 31 + li as u64 * 7);
                            let inset_b = 0.12 + 0.09 * hash_f64((i as u64) * 47 + li as u64 * 13);
                            let ea = s0 + span_s * inset_a;
                            let eb = s1 - span_s * inset_b;
                            if eb > ea + 0.12 {
                                let eya = p.deck_y_side(side, ea) + hy;
                                let eyb = p.deck_y_side(side, eb) + hy;
                                let gx_in = glass_x + inward * 0.013;
                                f.add_sloped_z_box(
                                    &mut b.blue_glass_wall,
                                    gx_in.min(gx_in + inward * 0.003),
                                    gx_in.max(gx_in + inward * 0.003),
                                    eya - h_line,
                                    eya + h_line,
                                    eyb - h_line,
                                    eyb + h_line,
                                    ea,
                                    eb,
                                    poem_etch_col,
                                    ALL,
                                    true,
                                    true,
                                );
                            }
                        }
                    }
                }
            }

            // Cantilevered frosted pale-blue laminated glass canopy roof panel (exact +6.3° upward pitch, R8 / Photo 11)
            // Seated flush directly on top of the angled steel rafters (`rafter_out` top `col_h - 0.08`,
            // `header` top `col_h + 0.02`, `rafter_in` top `col_h + 0.32`) with stainless glazing standoffs
            // connecting every rafter & purlin to the glass slab (eliminating the floating-plate air gap!).
            let rx_out = outer_x - inward * 0.14;
            let rx_in = col_x + inward * (canopy_reach + 0.06);
            let ry_out_a = ya + col_h - 0.03;
            let ry_out_b = yb + col_h - 0.03;
            let ry_in_a = ya + col_h + 0.335;
            let ry_in_b = yb + col_h + 0.335;
            let g_thick = 0.022;
            let rcol = shade(glass_canopy_sky, 0.97 + 0.06 * hash_f64((i as u64) * 41));
            let (rz0, rz1) = (za + 0.025, zb - 0.025);
            // Order corners strictly (x_min, rz0) -> (x_min, rz1) -> (x_max, rz1) -> (x_max, rz0)
            // so faces wind strictly outward CCW on BOTH West & East canopies with exact sloped normals.
            let (x_lo, y_lo_a, y_lo_b, x_hi, y_hi_a, y_hi_b) = if rx_out < rx_in {
                (rx_out, ry_out_a, ry_out_b, rx_in, ry_in_a, ry_in_b)
            } else {
                (rx_in, ry_in_a, ry_in_b, rx_out, ry_out_a, ry_out_b)
            };
            let bot_r = [
                f.pt(x_lo, y_lo_a, rz0),
                f.pt(x_lo, y_lo_b, rz1),
                f.pt(x_hi, y_hi_b, rz1),
                f.pt(x_hi, y_hi_a, rz0),
            ];
            let top_r = [
                f.pt(x_lo, y_lo_a + g_thick, rz0),
                f.pt(x_lo, y_lo_b + g_thick, rz1),
                f.pt(x_hi, y_hi_b + g_thick, rz1),
                f.pt(x_hi, y_hi_a + g_thick, rz0),
            ];
            for e in 0..4 {
                let ne = (e + 1) % 4;
                b.blue_glass_canopy.quad(bot_r[e], bot_r[ne], top_r[ne], top_r[e], rcol);
            }
            b.blue_glass_canopy.quad(top_r[0], top_r[1], top_r[2], top_r[3], rcol);
            b.blue_glass_canopy.quad(bot_r[3], bot_r[2], bot_r[1], bot_r[0], rcol);
            rep.blue_glass_panels += 1;

            // Stainless-steel glazing standoff saddles seating each glass roof panel directly onto the rafters.
            for &(rz_pin, ry_a, ry_b) in &[(za + 0.06, ry_out_a, ry_in_a), (zb - 0.06, ry_out_b, ry_in_b)] {
                for &frac in &[0.16_f64, 0.58, 0.94] {
                    let px = rx_out + (rx_in - rx_out) * frac;
                    let py_glass = ry_a + (ry_b - ry_a) * frac;
                    f.add_box(
                        &mut b.hardware_metal,
                        px - 0.032,
                        px + 0.032,
                        py_glass - 0.075,
                        py_glass + 0.008,
                        rz_pin - 0.032,
                        rz_pin + 0.032,
                        stainless,
                        ALL,
                    );
                }
            }

            // Subtle anodized aluminum ceramic-frit trim bar seated flush along cantilevered canopy leading edge
            f.add_beam(
                &mut b.hardware_metal,
                [rx_in, ry_in_a + 0.011, rz0],
                [rx_in, ry_in_b + 0.011, rz1],
                0.032,
                0.026,
                stainless,
            );

            // Concealed linear canopy downlight housing tucked cleanly *beneath* the cantilevered
            // glass canopy ceiling rafters (directed strictly downward onto the dark brick sidewalk
            // & softly backlighting the blue glass — shielded by navy side baffles with zero exposed
            // emissive spheres above the roofline; 5 per side = 10 total).
            if i % 2 == 0 {
                let lx = col_x + inward * 0.92;
                let ly = ym + col_h - 0.14;
                // Shielded linear aluminum extrusion + side glare baffles tucked beneath rafters
                f.add_box(
                    &mut b.canopy_steel,
                    lx - 0.095,
                    lx + 0.095,
                    ly - 0.055,
                    ly + 0.035,
                    z_mid - 0.68,
                    z_mid + 0.68,
                    navy_dark,
                    ALL,
                );
                f.add_box(
                    &mut b.hardware_metal,
                    lx - 0.075,
                    lx + 0.075,
                    ly - 0.042,
                    ly + 0.025,
                    z_mid - 0.64,
                    z_mid + 0.64,
                    luminaire_bar,
                    NO_BOTTOM,
                );
                // Recessed downward-only luminous underside diffuser strip (CCW seen from below -> -Y normal)
                let da = f.pt(lx - 0.050, ly - 0.056, z_mid - 0.58);
                let db = f.pt(lx + 0.050, ly - 0.056, z_mid - 0.58);
                let dc = f.pt(lx + 0.050, ly - 0.056, z_mid + 0.58);
                let dd = f.pt(lx - 0.050, ly - 0.056, z_mid + 0.58);
                b.soffit_lenses.lens_quads.push(b.soffit_lenses.vertex_count());
                b.soffit_lenses.quad_n(da, db, dc, dd, srgb_hex(0xe6eef4), [0.0, -1.0, 0.0]);

                let lamp_pos = f.pt(lx, ly - 0.09, z_mid);
                let lamp_base = f.pt(lx, ym, z_mid);
                let canopy_h = (ly - 0.09 - ym).max(2.2);
                // L3: shielded 4000K architectural linear canopy LED downlight washing sidewalk & glass
                // (routed in `eo-app` via downward `GpuShopLight` linear tubes, zero floating glare orbs!)
                let canopy_col: [f32; 3] = [0.97, 0.93, 0.85];
                b.lights.push(LandmarkLight {
                    meshed_lens: true,
                    covered_road: false,
                    pos: lamp_pos,
                    base: lamp_base,
                    colour_linear: canopy_col,
                    intensity: (eo_sky::photometry::nadir_candela_for_pool(canopy_h)
                        * 0.42
                        * eo_sky::night::lamp_units_per_lux()) as f32,
                    range_m: 10.0,
                    decay: 2.0,
                    angle: 1.02,
                    penumbra: 0.55,
                    source_lift_m: 0.0,
                });
            }
        }
    }
    // Note: Fillmore St Muni 22 twin `H = 5.8 m` trolleybus catenary & cross-span wires are
    // strung natively by `eo-props/src/overhead.rs` (`props_wires.wgsl`), anchored directly to
    // our 10 galvanized canopy trolley masts (`west_mast_x = -12.41`, `east_mast_x = +11.41`).
}

// ---------------------------------------------------------------------------
// Subsystem 4: Underpass Recessed Soffit Luminaire Fixtures & Practical Lights (L2: 12x, 3500K)
// ---------------------------------------------------------------------------

fn build_underpass_soffit_luminaires(
    f: &LocalFrame,
    p: &BridgeProfile,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    let housing_col = srgb_hex(0x464a50);
    let lens_col = srgb_hex(0xf4eee0);

    // L2: Two continuous longitudinal rows centered over Geary EB (+6.5 m South) and Geary WB (-6.5 m North),
    // 6 stations per row = 12 recessed vapor-tight soffit luminaires (`H ≈ 5.1 m`, `3500K` warm-neutral).
    let row_zs = [6.5_f64, -6.5_f64];
    let stations_x = [-10.0_f64, -6.0, -2.0, 2.0, 6.0, 10.0];

    for &rz in &row_zs {
        let sof_y = p.soffit_y(rz);
        for &sx in &stations_x {
            let road_xz = f.xz(sx, rz);
            let road_y = (q.surface_at)(road_xz[0], road_xz[1]);
            // Keep fixture dead-flush on underside of bridge soffit while guaranteeing >= 4.34 m headroom.
            let fix_top = sof_y.max(road_y + 4.34);
            let fix_bot = fix_top - 0.075;

            // Beveled extruded-aluminum recessed luminaire housing
            f.add_box(
                &mut b.hardware_metal,
                sx - 0.88,
                sx + 0.88,
                fix_bot,
                fix_top + 0.04,
                rz - 0.18,
                rz + 0.18,
                housing_col,
                ALL,
            );
            // Downward-facing frosted acrylic diffuser lens (`lens_quads` recorded cleanly, CCW from below -> -Y)
            let la = f.pt(sx - 0.80, fix_bot - 0.004, rz - 0.13);
            let lb = f.pt(sx + 0.80, fix_bot - 0.004, rz - 0.13);
            let lc = f.pt(sx + 0.80, fix_bot - 0.004, rz + 0.13);
            let ld = f.pt(sx - 0.80, fix_bot - 0.004, rz + 0.13);
            b.soffit_lenses.lens_quads.push(b.soffit_lenses.vertex_count());
            b.soffit_lenses.quad_n(la, lb, lc, ld, lens_col, [0.0, -1.0, 0.0]);

            // Real covered-road practical luminaire (`3500K` warm-neutral) illuminating Geary asphalt & walls!
            b.lights.push(LandmarkLight {
                meshed_lens: true,
                covered_road: true,
                pos: f.pt(sx, fix_bot - 0.03, rz),
                base: [road_xz[0], road_y, road_xz[1]],
                colour_linear: [1.0, 0.91, 0.74], // 3500K warm-neutral vapor-tight LED
                intensity: 1450.0,
                range_m: 15.0,
                decay: 2.0,
                angle: 1.18,
                penumbra: 0.52,
                source_lift_m: 0.0,
            });
            rep.soffit_luminaires += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Subsystem 5: Geary Blvd Center Median, Double-Arm Cobra Streetlamps & Banners
// ---------------------------------------------------------------------------

fn build_center_median_and_cobra_lamps(
    f: &LocalFrame,
    _p: &BridgeProfile,
    std: &FillmoreStandards,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    // Dusty weathered poured SF concrete center median (Wikimedia Photos 01 & 07) & worn ochre traffic yellow
    let median_concrete = srgb_hex(0x7c7971);
    let median_top = srgb_hex(0x88847b);
    let yellow_paint = srgb_hex(0xb88f28);
    let yellow_dome = srgb_hex(0xc9a030);
    let pole_galv = srgb_hex(0xa8aeb4);
    let pole_dark = srgb_hex(0x5a6066);
    let cobra_body = srgb_hex(0x888f96);
    let cobra_lens = srgb_hex(0xf4efe0);

    // Refined SF civic multi-band street banner palettes (calibrated linear dielectric tones):
    // East approach (JapantownSF): deep sage-green + muted warm gold + warm ivory
    let jt_sage = srgb_hex(0x2f5d46);
    let jt_gold = srgb_hex(0xc6a24a);
    let jt_ivory = srgb_hex(0xd9d4c6);
    // West approach (Fillmore Jazz District): deep slate-indigo + muted terracotta + warm ivory
    let fj_indigo = srgb_hex(0x283b56);
    let fj_terracotta = srgb_hex(0xa84438);
    let fj_ivory = srgb_hex(0xd8d1c2);
    let banner_sleeve = srgb_hex(0x2a2e33);

    // 1. Continuous, smoothly sloped raised concrete center median islands (1.90 m wide, +0.165 m
    //    crisp beveled SF curb height above TRUE Geary EB/WB asphalt grade) + flush 4K weathered
    //    asphalt inner buffer decks (shaded via the exact `eo-street` 4K `asphalt_04` pipeline!)
    //    sealing 100% of the gap between EB and WB carriageways from Steiner (-126 m) through
    //    both Fillmore Bridge portals all the way to Webster (+128 m).
    let curb_h = std.curb_height.max(0.165);
    let half_w = 0.95_f64; // 1.90 m total raised concrete median width (fits cleanly inside [-2.00, +1.58] pier)
    let bevel = 0.045_f64;
    let paint_lift = q.marking_lift.max(0.012) + 0.005; // +0.017 m cleanly over `eo-street`'s 0.012 m white edge stripe
    let asphalt_col = srgb_hex(0x4c4e52); // neutral fallback (overridden by CC0_ASPHALT_ALBEDO in draw.wgsl -13)
    let skirt_dark = srgb_hex(0x46484b);

    // Stop median islands cleanly OUTSIDE the widened Fillmore Bridge fascia (`west_outer_x = -12.55`,
    // `east_outer_x = +11.55`) with comfortable clearance (`west_stop <= -13.45`, `east_start >= +12.45`)
    // so neither the concrete island, yellow nose wrap, nor portal closure skirt can ever enter the
    // bridge footprint or sample the elevated Fillmore Bridge deck (`y ≈ 38.2 m`)!
    let gs = eo_data::groundscale::scale();
    let hs = eo_data::groundscale::height_scale();
    let west_stop = (-13.45 * gs).min(_p.west_outer_x - 0.90).min(-13.45);
    let east_start = (12.45 * gs).max(_p.east_outer_x + 0.90).max(12.45);
    let portal_trench_max_y = 34.0 * hs;

    // Sample TRUE sunken Geary WB (North, lz ≈ -5.9 m, inner edge ≈ -3.45 m) and EB (South, lz ≈ +7.1 m,
    // inner edge ≈ +4.55 m) carriageway asphalt elevations — NEVER the elevated Fillmore Bridge deck
    // (`y ≈ 38.2 m`) or sunken terrain carpet at lz = 0.
    let sample_road_edge = |x: f64, z_inner: f64, z_center: f64| -> f64 {
        let near_bridge = x.abs() < 18.0;
        let pi = f.xz(x, z_inner);
        let pc = f.xz(x, z_center);
        let mut yc = (q.surface_at)(pc[0], pc[1]);
        if near_bridge && yc > portal_trench_max_y {
            // `surface_at` hit the elevated bridge deck/apron; fall back to pure sunken Geary outside `|x| = 18 m`.
            let x_safe = if x < 0.0 { -18.5 } else { 18.5 };
            let ps = f.xz(x_safe, z_center);
            yc = (q.surface_at)(ps[0], ps[1]).min(portal_trench_max_y);
        }
        let y_out = if (q.is_carriageway)(pi[0], pi[1]) {
            let yi = (q.surface_at)(pi[0], pi[1]);
            // Guard against elevated bridge deck & stray DEM/curb spikes.
            if !(near_bridge && yi > portal_trench_max_y) && (yi - yc).abs() <= 0.25 {
                yi
            } else {
                yc - 0.025
            }
        } else {
            yc - 0.025
        };
        if near_bridge {
            y_out.min(portal_trench_max_y)
        } else {
            y_out
        }
    };

    // Roadway elevations (y_wb, y_eb, y_mid) at local x along Geary Blvd.
    let road_elevs = |x: f64| -> (f64, f64, f64) {
        let mut y_wb = sample_road_edge(x, -3.45, -5.95);
        let mut y_eb = sample_road_edge(x, 4.55, 7.05);
        if x.abs() < 18.0 {
            y_wb = y_wb.min(portal_trench_max_y);
            y_eb = y_eb.min(portal_trench_max_y);
        }
        let y_mid = 0.5 * (y_wb + y_eb);
        (y_wb, y_eb, y_mid)
    };

    let median_elevs = |x: f64, _hw: f64| -> (f64, f64) {
        let (y_wb, y_eb, y_mid) = road_elevs(x);
        let y_min = y_wb.min(y_eb);
        // Embed median base -0.35 m beneath flush asphalt so zero underside crack can appear.
        (y_min - 0.35, y_mid + curb_h)
    };

    let median_hw = |x: f64, x_lo: f64, x_hi: f64, outer_is_lo: bool| -> f64 {
        let outer_k = if outer_is_lo {
            ((x - x_lo) / 4.0).clamp(0.48, 1.0)
        } else {
            ((x_hi - x) / 4.0).clamp(0.48, 1.0)
        };
        let pier_k = if outer_is_lo {
            ((x_hi - x) / 2.0).clamp(0.84, 1.0)
        } else {
            ((x - x_lo) / 2.0).clamp(0.84, 1.0)
        };
        half_w * outer_k.min(pier_k)
    };

    // Outer asphalt buffer edges aligned cleanly to surveyed OSM Geary WB & EB inner edges:
    // WB centerline: -5.70 @ -131 -> -5.90 @ -13 -> -6.00 @ +13 -> -6.43 @ +135
    // EB centerline: +7.45 @ -131 -> +7.07 @ -13 -> +7.05 @ +13 -> +6.81 @ +135
    // Inside `|sx| < 12.6 m`, EB smoothly tucks under 3-lane tunnel `398846303` (`lz = +3.02 m`).
    let wb_outer_z = |sx: f64| -> f64 {
        if sx < 0.0 {
            let t = ((-13.0 - sx) / 118.0).clamp(0.0, 1.0);
            -3.05 + 0.20 * t
        } else {
            let t = ((sx - 12.6) / 123.0).clamp(0.0, 1.0);
            -3.05 - 0.45 * t
        }
    };
    let eb_outer_z = |sx: f64| -> f64 {
        if sx < 0.0 {
            if sx > -12.6 {
                let u = ((sx + 12.6) / 3.8).clamp(0.0, 1.0);
                4.12 - 1.10 * u
            } else {
                let t = ((-12.6 - sx) / 118.4).clamp(0.0, 1.0);
                4.12 + 0.36 * t
            }
        } else if sx < 12.6 {
            let u = ((12.6 - sx) / 4.0).clamp(0.0, 1.0);
            4.12 - 1.10 * u
        } else {
            let t = ((sx - 12.6) / 123.0).clamp(0.0, 1.0);
            4.12 - 0.24 * t
        }
    };

    // Build West approach `[-126.0, west_stop]` and East approach `[east_start, +128.0]`
    // with exact shared station vertices (zero overlapping flat segments, zero stair steps,
    // zero sunken ditches, and zero black portal pits).
    for &(x_lo, x_hi, outer_is_lo) in &[(-126.0_f64, west_stop, true), (east_start, 128.0_f64, false)] {
        if x_hi <= x_lo + 2.0 {
            continue;
        }
        let step = 2.0_f64;
        let mut xs: Vec<f64> = Vec::new();
        let mut x = x_lo;
        while x < x_hi - 0.35 {
            xs.push(x);
            x += step;
        }
        xs.push(x_hi);

        let n = xs.len();
        let hws: Vec<f64> = xs.iter().map(|&sx| median_hw(sx, x_lo, x_hi, outer_is_lo)).collect();
        let roads: Vec<(f64, f64, f64)> = xs.iter().map(|&sx| road_elevs(sx)).collect();
        let elevs: Vec<(f64, f64)> = xs.iter().zip(&hws).map(|(&sx, &hw)| median_elevs(sx, hw)).collect();

        for i in 0..n - 1 {
            let xa = xs[i];
            let xb = xs[i + 1];
            let xm = 0.5 * (xa + xb);
            let k = 0.985 + 0.03 * hash_f64((xm.round() as i64 as u64).wrapping_mul(37));

            // 1a. Flush 4K weathered asphalt inner buffer decks flanking the raised concrete median
            //     from WB inner asphalt edge (`z_wb`) -> North median curb (`-hw`) and
            //     South median curb (`+hw`) -> EB inner asphalt edge (`z_eb`).
            let (y_wba, y_eba, y_ma) = roads[i];
            let (y_wbb, y_ebb, y_mb) = roads[i + 1];
            let z_wba = wb_outer_z(xa);
            let z_wbb = wb_outer_z(xb);
            let z_eba = eb_outer_z(xa);
            let z_ebb = eb_outer_z(xb);
            let end_dip = |sx: f64| -> f64 {
                let d_out = if outer_is_lo { sx - x_lo } else { x_hi - sx };
                if d_out < 3.0 { -0.025 * (1.0 - (d_out / 3.0).clamp(0.0, 1.0)) } else { 0.0 }
            };
            let da = end_dip(xa);
            let db = end_dip(xb);
            let eb_portal_dip = |sx: f64| -> f64 {
                if sx.abs() < 13.0 {
                    -0.025
                } else if sx.abs() < 16.5 {
                    -0.008
                } else {
                    0.004
                }
            };
            let wb_portal_dip = |sx: f64| -> f64 {
                if sx.abs() < 13.0 {
                    -0.018
                } else if sx.abs() < 16.5 {
                    -0.006
                } else {
                    0.004
                }
            };
            let acol = shade(asphalt_col, 0.98 + 0.04 * hash_f64((i as u64) * 23));

            // North buffer (WB inner lane -> North median curb)
            f.add_up_quad(
                &mut b.geary_asphalt,
                Some(&mut b.walk_faces),
                [xa, y_wba + wb_portal_dip(xa) + da, z_wba - 0.26],
                [xb, y_wbb + wb_portal_dip(xb) + db, z_wbb - 0.26],
                [xb, y_mb + db, -hws[i + 1] + 0.06],
                [xa, y_ma + da, -hws[i] + 0.06],
                acol,
            );
            // South buffer (South median curb -> EB inner lane)
            f.add_up_quad(
                &mut b.geary_asphalt,
                Some(&mut b.walk_faces),
                [xa, y_ma + da, hws[i] - 0.06],
                [xb, y_mb + db, hws[i + 1] - 0.06],
                [xb, y_ebb + eb_portal_dip(xb) + db, z_ebb + 0.16],
                [xa, y_eba + eb_portal_dip(xa) + da, z_eba + 0.16],
                acol,
            );

            // Solid vertical closure skirts along the portal ends of both shoulders (-1.6 m deep,
            // tucked -0.03 m cleanly beneath road asphalt so zero pale concrete line peeks through).
            let at_portal_end = if outer_is_lo { i + 2 == n } else { i == 0 };
            if at_portal_end {
                let (xp, ywp, yep, zw, ze) = if outer_is_lo {
                    (xb, y_wbb, y_ebb, z_wbb, z_ebb)
                } else {
                    (xa, y_wba, y_eba, z_wba, z_eba)
                };
                let y_top = ywp.min(yep) - 0.03;
                let y_bot = y_top - 1.6;
                f.add_box(&mut b.bridge_concrete, xp - 0.12, xp + 0.12, y_bot, y_top, zw, ze, skirt_dark, ALL);
            }

            // 1b. Authentic SFMTA Geary Rapid weathered ochre-yellow outer buffer boundary stripes
            //     (real-life Dec 2020 Wikimedia Photo 01!): cleanly covers `eo-street`'s stray white
            //     inner edge lines on BOTH EB (`[z_eb - 0.03, z_eb + 0.16]`) and WB
            //     (`[z_wb - 0.26, z_wb - 0.07]`), separating the 2 live traffic lanes from the buffer.
            let in_stripe_run = xm.abs() >= 13.5 && if outer_is_lo { xm > x_lo + 4.5 } else { xm < x_hi - 4.5 };
            if in_stripe_run {
                let y_wsa = y_wba + wb_portal_dip(xa).max(0.0) + da + paint_lift;
                let y_wsb = y_wbb + wb_portal_dip(xb).max(0.0) + db + paint_lift;
                let y_esa = y_eba + eb_portal_dip(xa).max(0.0) + da + paint_lift;
                let y_esb = y_ebb + eb_portal_dip(xb).max(0.0) + db + paint_lift;
                f.add_up_quad(
                    &mut b.tactile_yellow,
                    None,
                    [xa, y_wsa, z_wba - 0.26],
                    [xb, y_wsb, z_wbb - 0.26],
                    [xb, y_wsb, z_wbb - 0.07],
                    [xa, y_wsa, z_wba - 0.07],
                    yellow_paint,
                );
                f.add_up_quad(
                    &mut b.tactile_yellow,
                    None,
                    [xa, y_esa, z_eba - 0.03],
                    [xb, y_esb, z_ebb - 0.03],
                    [xb, y_esb, z_ebb + 0.16],
                    [xa, y_esa, z_eba + 0.16],
                    yellow_paint,
                );
            }

            // 1c. Continuous beveled raised dusty poured-concrete center median island (`1.90 m` wide)
            //     routed to `b.median_concrete` (optic tag `-14`, zero diagonal promenade tile grid!).
            f.add_sloped_beveled_x_strip(
                &mut b.median_concrete,
                xa,
                xb,
                -hws[i],
                hws[i],
                -hws[i + 1],
                hws[i + 1],
                elevs[i].0,
                elevs[i].1,
                elevs[i + 1].0,
                elevs[i + 1].1,
                bevel,
                shade(median_concrete, k),
                shade(median_top, k),
                false,
                i == 0,
                i + 2 == n,
            );
            // Emit walk faces along the raised concrete median top too.
            f.add_up_quad(
                &mut b.median_concrete,
                Some(&mut b.walk_faces),
                [xa, elevs[i].1 + 0.001, -hws[i] + bevel],
                [xb, elevs[i + 1].1 + 0.001, -hws[i + 1] + bevel],
                [xb, elevs[i + 1].1 + 0.001, hws[i + 1] - bevel],
                [xa, elevs[i].1 + 0.001, hws[i] - bevel],
                shade(median_top, k),
            );

            // Clean flush muted yellow curb-nose warning accents ONLY at the outer Steiner/Webster
            // pedestrian refuge noses (3.2 m) and Fillmore pier-facing noses (1.4 m).
            let in_outer_nose = if outer_is_lo { xm < x_lo + 3.2 } else { xm > x_hi - 3.2 };
            let in_pier_nose = if outer_is_lo { xm > x_hi - 1.4 } else { xm < x_lo + 1.4 };
            if in_outer_nose || in_pier_nose {
                f.add_sloped_beveled_x_paint_wrap(
                    &mut b.tactile_yellow,
                    xa,
                    xb,
                    -hws[i],
                    hws[i],
                    -hws[i + 1],
                    hws[i + 1],
                    elevs[i].1,
                    elevs[i + 1].1,
                    bevel,
                    paint_lift,
                    0.11,
                    yellow_paint,
                    i == 0,
                    i + 2 == n,
                );
            }
        }

        // 1d. Spaced SFMTA Geary Rapid diagonal weathered ochre-yellow buffer cross-hatch bars
        //     (`0.11 m` wide, spaced every `7.5 m`, matching real-life Dec 2020 Wikimedia Photo 01!).
        let hatch_lo = if outer_is_lo { x_lo + 7.0 } else { 18.0 };
        let hatch_hi = if outer_is_lo { -18.0 } else { x_hi - 7.0 };
        let mut hx = hatch_lo;
        while hx <= hatch_hi {
            let hw_in = median_hw(hx, x_lo, x_hi, outer_is_lo);
            let bar_hw = 0.055_f64;
            let bar_skew = 2.0_f64; // angled forward in traffic direction
            // South EB buffer diagonal hatch bar (traffic flows +X)
            let (eb_x0, eb_x1) = (hx, (hx + bar_skew).min(hatch_hi + 2.5));
            let (_, y_eb0, y_m0) = road_elevs(eb_x0);
            let (_, y_eb1, _) = road_elevs(eb_x1);
            let z_eb_in = hw_in + 0.10;
            let z_eb_out = eb_outer_z(eb_x1) - 0.03;
            if z_eb_out > z_eb_in + 0.35 {
                f.add_up_quad(
                    &mut b.tactile_yellow,
                    None,
                    [eb_x0 - bar_hw, y_m0 + paint_lift, z_eb_in],
                    [eb_x0 + bar_hw, y_m0 + paint_lift, z_eb_in],
                    [eb_x1 + bar_hw, y_eb1 + 0.004 + paint_lift, z_eb_out],
                    [eb_x1 - bar_hw, y_eb1 + 0.004 + paint_lift, z_eb_out],
                    shade(yellow_paint, 0.96),
                );
                let _ = y_eb0;
            }
            // North WB buffer diagonal hatch bar (traffic flows -X)
            let (wb_x0, wb_x1) = (hx, (hx - bar_skew).max(hatch_lo - 2.5));
            let (_, _, y_mw0) = road_elevs(wb_x0);
            let (y_wb1, _, _) = road_elevs(wb_x1);
            let z_wb_in = -(hw_in + 0.10);
            let z_wb_out = wb_outer_z(wb_x1) - 0.07;
            if z_wb_out < z_wb_in - 0.35 {
                f.add_up_quad(
                    &mut b.tactile_yellow,
                    None,
                    [wb_x1 - bar_hw, y_wb1 + 0.004 + paint_lift, z_wb_out],
                    [wb_x1 + bar_hw, y_wb1 + 0.004 + paint_lift, z_wb_out],
                    [wb_x0 + bar_hw, y_mw0 + paint_lift, z_wb_in],
                    [wb_x0 - bar_hw, y_mw0 + paint_lift, z_wb_in],
                    shade(yellow_paint, 0.96),
                );
            }
            hx += 7.5;
        }
    }

    // 2. Pedestrian refuge ADA yellow truncated-dome pads cleanly conformed (+0.017 m) to the
    //    sloped concrete median top at both outer Steiner/Webster refuge ends.
    for &end_x in &[-124.2_f64, 126.2_f64] {
        let xa = end_x - 0.45;
        let xb = end_x + 0.45;
        let ya = median_elevs(xa, half_w * 0.65).1 + paint_lift;
        let yb = median_elevs(xb, half_w * 0.65).1 + paint_lift;
        f.add_sloped_x_box(
            &mut b.tactile_yellow,
            xa,
            xb,
            ya,
            ya + 0.010,
            yb,
            yb + 0.010,
            -0.42,
            0.42,
            yellow_paint,
            NO_BOTTOM,
            true,
            true,
        );
        for d in 0..4 {
            let dz = -0.30 + d as f64 * 0.20;
            let da = end_x - 0.30;
            let db = end_x + 0.30;
            let dya = median_elevs(da, half_w * 0.65).1 + paint_lift + 0.010;
            let dyb = median_elevs(db, half_w * 0.65).1 + paint_lift + 0.010;
            f.add_sloped_x_box(
                &mut b.tactile_yellow,
                da,
                db,
                dya,
                dya + 0.008,
                dyb,
                dyb + 0.008,
                dz - 0.024,
                dz + 0.024,
                yellow_dome,
                NO_BOTTOM,
                true,
                true,
            );
        }
    }

    // 3. L1 + A3: 8x Geary median twin-arm fluted galvanized cobra-head poles (`H = 9.5 m`,
    //    `~30 m` spacing, `4000K` neutral-white LED) + 16 dual vertical neighborhood banners
    //    (Fillmore Jazz District West; JapantownSF East), including hero poles at -22.5 m & +21.5 m!
    let lamp_xs = [-111.5_f64, -81.5, -51.5, -22.5, 21.5, 51.5, 81.5, 111.5];
    for (li, &lx) in lamp_xs.iter().enumerate() {
        let ly = median_elevs(lx, half_w).1;
        let pole_h = 8.65; // +0.85 m upswept davit arch rise -> luminaire head at H = 9.50 m (Blueprint L1)

        // Octagonal cast-aluminum transformer pedestal base embedded cleanly into concrete median
        f.add_smooth_cyl(
            &mut b.hardware_metal,
            lx,
            0.0,
            ly - 0.08,
            ly + 0.42,
            0.19,
            0.15,
            8,
            0,
            0.0,
            pole_dark,
            pole_galv,
            true,
            false,
        );
        // Tapered 16-sided fluted galvanized steel shaft (`8` crisp flutes, smooth analytical normals)
        f.add_smooth_cyl(
            &mut b.hardware_metal,
            lx,
            0.0,
            ly + 0.40,
            ly + pole_h,
            0.108,
            0.064,
            16,
            8,
            0.032,
            pole_galv,
            shade(pole_galv, 1.05),
            true,
            false,
        );
        // Spherical finial cap on pole crown
        f.add_smooth_cyl(
            &mut b.hardware_metal,
            lx,
            0.0,
            ly + pole_h,
            ly + pole_h + 0.14,
            0.072,
            0.025,
            12,
            0,
            0.0,
            pole_galv,
            shade(pole_galv, 1.08),
            true,
            false,
        );

        // Twin gracefully arched upswept cobra-head davit arms extending South (+Z, EB) and North (-Z, WB)
        for &arm_dir in &[-1.0_f64, 1.0_f64] {
            let mut arm_pts = Vec::with_capacity(7);
            let mut arm_rads = Vec::with_capacity(7);
            for s in 0..=6 {
                let t = s as f64 / 6.0;
                let az = arm_dir * (0.06 + 2.32 * t);
                // Graceful upward sweep arching cleanly to horizontal at luminaire head (Photo 03 & Photo 01)
                let ay = ly + pole_h - 0.55 + 1.38 * (1.0 - (1.0 - t).powi(2));
                arm_pts.push([lx, ay, az]);
                arm_rads.push(0.046 * (1.0 - 0.30 * t));
            }
            f.add_smooth_tube(&mut b.hardware_metal, &arm_pts, &arm_rads, 8, pole_galv);

            // Aerodynamic cobra-head luminaire housing at arm tip
            let tip = *arm_pts.last().unwrap();
            f.add_beveled_top_box(
                &mut b.hardware_metal,
                lx - 0.16,
                lx + 0.16,
                tip[1] - 0.06,
                tip[1] + 0.11,
                tip[2] - 0.28,
                tip[2] + 0.28,
                0.04,
                cobra_body,
                shade(cobra_body, 1.08),
                true,
            );
            // Luminous glass cobra diffuser underside (CCW from below -> -Y)
            let la = f.pt(lx - 0.11, tip[1] - 0.064, tip[2] - 0.18);
            let lb = f.pt(lx + 0.11, tip[1] - 0.064, tip[2] - 0.18);
            let lc = f.pt(lx + 0.11, tip[1] - 0.064, tip[2] + 0.18);
            let ld = f.pt(lx - 0.11, tip[1] - 0.064, tip[2] + 0.18);
            b.soffit_lenses.lens_quads.push(b.soffit_lenses.vertex_count());
            b.soffit_lenses.quad_n(la, lb, lc, ld, cobra_lens, [0.0, -1.0, 0.0]);

            // Real cobra roadway `LandmarkLight` calibrated to SF RP-8 nadir pool photometry (L1: 4000K LED)
            let road_base = f.xz(lx, tip[2]);
            let road_y = (q.surface_at)(road_base[0], road_base[1]);
            let head_y = tip[1] - 0.08;
            let head_h = (head_y - road_y).max(5.5);
            let cutoff = eo_sky::lights::STREET_CUTOFF_DEG.to_radians() as f32;
            let peak = eo_sky::lights::STREET_PEAK_DEG.to_radians() as f32;
            let cobra_col: [f32; 3] = [1.0, 0.94, 0.85]; // 4000K neutral-white Geary LED
            b.lights.push(LandmarkLight {
                meshed_lens: true,
                covered_road: false,
                pos: f.pt(lx, head_y, tip[2]),
                base: [road_base[0], road_y, road_base[1]],
                colour_linear: cobra_col,
                intensity: (eo_sky::photometry::nadir_candela_for_pool(head_h)
                    * eo_sky::night::lamp_units_per_lux()) as f32,
                range_m: (head_h * 2.8) as f32,
                decay: 2.0,
                angle: cutoff,
                penumbra: 1.0 - peak / cutoff,
                source_lift_m: 0.0,
            });
        }

        // Refined SF civic multi-band vertical fabric banners with slim steel banner arms & pole collars
        // (East approach: JapantownSF deep sage-green / muted warm gold / ivory;
        //  West approach: Fillmore Jazz District deep slate-indigo / muted terracotta / warm ivory).
        let ban_y0 = ly + 3.92;
        let ban_y1 = ly + 5.72;
        let ban_h = ban_y1 - ban_y0;
        let is_japantown_side = lx > 0.0;

        // Upper & lower cast-steel mounting collar bands clasping the fluted pole shaft
        for &cy in &[ban_y0 - 0.025, ban_y1 + 0.025] {
            f.add_smooth_cyl(
                &mut b.hardware_metal,
                lx,
                0.0,
                cy - 0.032,
                cy + 0.032,
                0.098,
                0.098,
                12,
                0,
                0.0,
                pole_dark,
                pole_galv,
                true,
                true,
            );
        }

        for &b_side in &[-1.0_f64, 1.0_f64] {
            let z_in = b_side * 0.14;
            let z_out = b_side * 0.76;
            let (bz0, bz1) = (z_in.min(z_out), z_in.max(z_out));

            // Slim beveled cylindrical horizontal steel banner arms with compact end finials
            for &arm_y in &[ban_y0 - 0.022, ban_y1 + 0.022] {
                let arm_end = z_out + b_side * 0.065;
                f.add_smooth_tube(
                    &mut b.hardware_metal,
                    &[[lx, arm_y, b_side * 0.07], [lx, arm_y, arm_end]],
                    &[0.017, 0.015],
                    8,
                    pole_dark,
                );
                f.add_beveled_top_box(
                    &mut b.hardware_metal,
                    lx - 0.022,
                    lx + 0.022,
                    arm_y - 0.022,
                    arm_y + 0.022,
                    arm_end - 0.016,
                    arm_end + 0.016,
                    0.006,
                    pole_galv,
                    shade(pole_galv, 1.08),
                    true,
                );
            }

            // Tensioned top & bottom fabric rod-sleeve hems
            f.add_box(&mut b.banners_fabric, lx - 0.014, lx + 0.014, ban_y0 - 0.005, ban_y0 + 0.038, bz0, bz1, banner_sleeve, ALL);
            f.add_box(&mut b.banners_fabric, lx - 0.014, lx + 0.014, ban_y1 - 0.038, ban_y1 + 0.005, bz0, bz1, banner_sleeve, ALL);

            // Non-overlapping horizontal + subtle vertical edge-strip architectural graphic composition
            let k = 0.97 + 0.05 * hash_f64((li as u64) * 29 + if b_side > 0.0 { 3 } else { 1 });
            let y_in0 = ban_y0 + 0.038;
            let y_in1 = ban_y1 - 0.038;
            let h_in = y_in1 - y_in0;
            let y_at = |t: f64| y_in0 + h_in * t;

            // Split the inner canvas horizontally into clean non-overlapping bands, with a subtle
            // 14% vertical accent strip along the outer edge of the central field (zero Z-fighting!).
            let strip_w = 0.085;
            let (main_z0, main_z1, strip_z0, strip_z1) = if b_side > 0.0 {
                (bz0, bz1 - strip_w, bz1 - strip_w, bz1)
            } else {
                (bz0 + strip_w, bz1, bz0, bz0 + strip_w)
            };

            // Gentle SF coastal-breeze bowed fabric ribbon (`bow(t) = -0.065 * 4*t*(1-t)`):
            // naturally tilts the upper half of the camera-facing West face up toward the twin
            // glowing overhead cobra heads and the lower half toward the lit concrete median bounce,
            // illuminating both banner sides realistically at night without fake emissive.
            let bow_x = |t: f64| lx - 0.065 * (4.0 * t * (1.0 - t));
            let emit_band = |b: &mut Batches, t0: f64, t1: f64, za: f64, zb: f64, col: Rgb| {
                let c = shade(col, k);
                let ht = 0.011;
                let sub = 2usize;
                for s in 0..sub {
                    let ta = t0 + (t1 - t0) * (s as f64 / sub as f64);
                    let tb = t0 + (t1 - t0) * ((s + 1) as f64 / sub as f64);
                    let xa = bow_x(ta);
                    let xb = bow_x(tb);
                    let ya = y_at(ta);
                    let yb = y_at(tb);
                    // +X (East) sloped face
                    let e00 = f.pt(xa + ht, ya, zb);
                    let e10 = f.pt(xa + ht, ya, za);
                    let e11 = f.pt(xb + ht, yb, za);
                    let e01 = f.pt(xb + ht, yb, zb);
                    b.banners_fabric.quad(e00, e10, e11, e01, c);
                    // -X (West) sloped face
                    let w00 = f.pt(xa - ht, ya, za);
                    let w10 = f.pt(xa - ht, ya, zb);
                    let w11 = f.pt(xb - ht, yb, zb);
                    let w01 = f.pt(xb - ht, yb, za);
                    b.banners_fabric.quad(w00, w10, w11, w01, c);
                    // Thin ±Z fabric edges
                    b.banners_fabric.quad(e10, w00, w01, e11, c);
                    b.banners_fabric.quad(w10, e00, e01, w11, c);
                    if s == 0 {
                        b.banners_fabric.quad(w00, e10, e00, w10, c);
                    }
                    if s + 1 == sub {
                        b.banners_fabric.quad(w11, e01, e11, w01, c);
                    }
                }
            };

            if is_japantown_side {
                // JapantownSF: ivory header/footer + muted warm-gold architectural rules + deep sage field
                emit_band(b, 0.00, 0.13, bz0, bz1, jt_ivory);
                emit_band(b, 0.13, 0.175, bz0, bz1, jt_gold);
                emit_band(b, 0.825, 0.87, bz0, bz1, jt_gold);
                emit_band(b, 0.87, 1.00, bz0, bz1, jt_ivory);

                // Subtle vertical accent strip on the outer edge of the mid-field
                let vstrip_col = if b_side > 0.0 { jt_gold } else { jt_ivory };
                emit_band(b, 0.175, 0.825, strip_z0, strip_z1, vstrip_col);

                // Central deep sage-green field punctuated by refined warm-gold & ivory architectural bars
                emit_band(b, 0.175, 0.455, main_z0, main_z1, jt_sage);
                emit_band(b, 0.455, 0.505, main_z0, main_z1, jt_gold);
                emit_band(b, 0.505, 0.545, main_z0, main_z1, jt_ivory);
                emit_band(b, 0.545, 0.825, main_z0, main_z1, jt_sage);
            } else {
                // Fillmore Jazz District: warm ivory header/footer + muted terracotta bands + deep slate-indigo field
                emit_band(b, 0.00, 0.13, bz0, bz1, fj_ivory);
                emit_band(b, 0.13, 0.18, bz0, bz1, fj_terracotta);
                emit_band(b, 0.82, 0.87, bz0, bz1, fj_terracotta);
                emit_band(b, 0.87, 1.00, bz0, bz1, fj_ivory);

                // Subtle vertical accent strip along outer edge of the mid-field
                let vstrip_col = if b_side > 0.0 { fj_ivory } else { fj_terracotta };
                emit_band(b, 0.18, 0.82, strip_z0, strip_z1, vstrip_col);

                // Deep slate-indigo field with horizontal muted-terracotta & warm-ivory architectural rhythm bands
                emit_band(b, 0.18, 0.37, main_z0, main_z1, fj_indigo);
                emit_band(b, 0.37, 0.43, main_z0, main_z1, fj_terracotta);
                emit_band(b, 0.43, 0.47, main_z0, main_z1, fj_ivory);
                emit_band(b, 0.47, 0.55, main_z0, main_z1, fj_indigo);
                emit_band(b, 0.55, 0.64, main_z0, main_z1, fj_terracotta);
                emit_band(b, 0.64, 0.82, main_z0, main_z1, fj_indigo);
            }

            let _ = ban_h;
            rep.street_banners += 1;
        }

        rep.median_cobra_lamps += 1;
    }
}

// ---------------------------------------------------------------------------
// Subsystem 6: Slim Trench Retaining Walls (1.5–1.8 m), 0.5 m Planter Troughs +
// GPU-Instanced Evergreen Shrubs (`switchback_plants`), Green Picket Guardrails,
// Recessed Utility Alcove, 4 Sculpted Adinkra/Jazz Medallions & OM-3 Markers
// ---------------------------------------------------------------------------

fn build_retaining_wall_details(
    f: &LocalFrame,
    p: &BridgeProfile,
    std: &FillmoreStandards,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    let coping_col = srgb_hex(0x949086);
    let coping_top = srgb_hex(0xa29e94);
    let wall_col = srgb_hex(0x888378);
    let curb_stone = srgb_hex(0xa6a49c);
    let planter_concrete = srgb_hex(0x7c7a73);
    let planter_soil = srgb_hex(0x2e251d);
    let park_green = srgb_hex(0x243e33); // iconic SF dark forest-green tubular picket railing (Photo 07 & Photo 03)
    let park_green_hi = srgb_hex(0x2d4c3e);
    let alcove_frame = srgb_hex(0x525456);
    let alcove_door = srgb_hex(0x64686a);
    let medallion_stone = srgb_hex(0xd4d0c5);
    let medallion_shadow = srgb_hex(0x3c3e3a);
    let hazard_yellow = srgb_hex(0xdcb125);
    let hazard_black = srgb_hex(0x1e2022);

    // Real-life slim `1.5–1.8 m` Geary trench retaining-wall dividers (Photos 01 & 07, Sheet 2 & Sheet 4):
    // - `0.40 m` vertical poured-concrete retaining wall + beveled parapet coping (`parapet_h = 0.42 m`)
    //   topped with continuous `1.18 m` dark forest-green tubular steel picket safety guardrail;
    // - `0.50 m` recessed concrete planter trough (`:planting` soil) holding GPU-instanced evergreen shrubs
    //   (*Agapanthus*, pittosporum, cascading rosemary/ivy via `switchback_plants`, ZERO static shrub boxes);
    // - `0.12 m` beveled concrete planter lip + slim concrete frontage curb cap (`0.54–0.66 m`),
    //   total divider width `1.56–1.68 m`, restoring full NE & NW Geary frontage carriageway widths
    //   for the terracotta-red `38/38R` bus lanes (`lz ∈ [-20.40, -14.00]` North, `[+14.00, +20.50]` SE,
    //   `[+12.80, +21.70]` SW)! Zero oversized concrete promenade slabs and zero wall-top pedestrians/trees.
    let curb_h = std.curb_height; // 0.152 m
    let parapet_h = 0.42_f64;
    let rail_h = (std.guardrail_min_h.max(1.07) - parapet_h + 0.12).max(0.76); // ~1.18 m total guard height
    let wall_thick = 0.40_f64;
    let planter_inner_w = 0.50_f64;
    let planter_lip_w = 0.12_f64;

    // Exact surveyed OSM trench retaining-wall face baseline `face_z_base(x, side_z)`
    // across Steiner (-131 m) -> Fillmore (0 m) -> Webster (+135 m).
    let face_z_base = |sx: f64, side_z: f64| -> f64 {
        if side_z < 0.0 {
            if sx < 0.0 {
                let t = (-sx / 131.0).clamp(0.0, 1.0);
                -9.22 + 0.26 * t
            } else {
                let t = (sx / 135.0).clamp(0.0, 1.0);
                -9.22 - 0.42 * t
            }
        } else if sx < 0.0 {
            let t = (-sx / 131.0).clamp(0.0, 1.0);
            10.02 + 0.02 * t
        } else {
            let t = (sx / 135.0).clamp(0.0, 1.0);
            10.16 - 0.16 * t
        }
    };

    // Strict outer frontage-curb clearance ceiling per `@street-builder` contract (#19):
    // North WB frontages begin at `lz = -14.00` (keep wall strictly >= -13.80);
    // SE EB frontage begins at `lz = +14.00` (keep wall <= +13.80);
    // SW EB frontage begins at `lz = +12.80` (keep wall <= +12.70).
    let max_outer_z = |sx: f64, side_z: f64| -> f64 {
        if side_z < 0.0 {
            -13.80
        } else if sx < 0.0 {
            12.70
        } else {
            13.80
        }
    };

    // Probe depressed expressway edge `face_z` and compute slim `1.56–1.68 m` divider outer curb `curb_z`,
    // strictly clearing all upper Geary frontage carriageways (`NE/NW` red `38/38R` bus lanes!).
    let probe_station_geom = |sx: f64, side_z: f64| -> (f64, f64) {
        let base_f = face_z_base(sx, side_z);
        let tr_z = if side_z < 0.0 { base_f + 2.5 } else { base_f - 2.5 };
        let p_tr = f.xz(sx, tr_z);
        let y_tr = (q.surface_at)(p_tr[0], p_tr[1]);
        let mut fz = base_f;
        // If `base_f` touches depressed carriageway, step gently outward first.
        for _ in 0..8 {
            let p_cur = f.xz(sx, fz);
            if !(q.is_carriageway)(p_cur[0], p_cur[1]) {
                break;
            }
            fz += side_z * 0.06;
        }
        // Within the depressed cut (`|sx| <= 112 m`), scan outward from expressway center to seat
        // our poured-concrete wall `5 mm` outside the depressed carriageway edge (`2.5 cm` proud of
        // `eo-structures` `Kind::Cut` `GAP_M = 0.03 m`, zero dark Cut-wall bleed-through).
        if sx.abs() <= 112.0 {
            let scan_limit = max_outer_z(sx, side_z) - side_z * 1.50;
            let mut z_scan = side_z * 5.6;
            let mut last_road = None;
            while (z_scan - scan_limit) * side_z < 0.0 {
                let ps = f.xz(sx, z_scan);
                let ys = (q.surface_at)(ps[0], ps[1]);
                if (q.is_carriageway)(ps[0], ps[1]) && ys <= y_tr + 1.25 {
                    last_road = Some(z_scan);
                }
                z_scan += side_z * 0.04;
            }
            if let Some(edge_z) = last_road {
                let target_z = edge_z + side_z * 0.005;
                if (target_z - fz).abs() <= 2.40 {
                    fz = target_z;
                }
            }
        }
        // Pull face slightly proud of any `eo-street` upper concrete retaining lip overhanging the trench.
        let mut step_in = 0.08_f64;
        while step_in <= 0.48 {
            let z_in = fz - side_z * step_in;
            let p_in = f.xz(sx, z_in);
            if (q.is_carriageway)(p_in[0], p_in[1]) {
                break;
            }
            let y_in = (q.surface_at)(p_in[0], p_in[1]);
            if y_in > y_tr + 0.38 {
                fz = z_in - side_z * 0.04;
            } else {
                break;
            }
            step_in += 0.08;
        }
        // Seat divider outer curb flush to `eo-street`'s upper frontage curb (`-13.80` N / `+13.80` SE / `+12.70` SW)
        // while pulling back cleanly if `is_carriageway` starts closer, keeping at least `1.56 m` thickness
        // (`0.40 m` concrete wall + `>=0.50 m` recessed planter trough + `0.12 m` lip + flush frontage curb cap).
        // Zero bare 8 m terrain gap between the OSM 2-lane trench cut and widened Geary frontage curbs, and
        // zero oversized bright concrete promenade slab (`:plaza` deleted 100%).
        let outer_lim = max_outer_z(sx, side_z);
        let mut cz = outer_lim;
        let mut s = 1.50_f64;
        while s <= 5.20 {
            let z_try = fz + side_z * s;
            if (z_try - outer_lim) * side_z > 0.0 {
                break;
            }
            let p_try = f.xz(sx, z_try);
            if (q.is_carriageway)(p_try[0], p_try[1]) {
                let y_try = (q.surface_at)(p_try[0], p_try[1]);
                if y_try > y_tr + 0.30 {
                    let cand = z_try - side_z * 0.04;
                    cz = if side_z > 0.0 { cz.min(cand) } else { cz.max(cand) };
                    break;
                }
            }
            s += 0.12;
        }
        let min_cz = fz + side_z * 1.56;
        cz = if side_z > 0.0 { cz.max(min_cz) } else { cz.min(min_cz) };
        (fz, cz)
    };

    // Sample exact frontage gutter (always cleanly on upper frontage road `cz + 0.85`), trench floor,
    // upper retaining curb top, and trench rise.
    let sample_station_at = |sx: f64, side_z: f64, fz: f64, cz: f64| -> (f64, f64, f64, f64) {
        let p_gut = f.xz(sx, cz + side_z * 0.85);
        let y_gut = (q.surface_at)(p_gut[0], p_gut[1]);
        let trench_z = if side_z < 0.0 { fz + 2.5 } else { fz - 2.5 };
        let p_tr = f.xz(sx, trench_z);
        let y_tr = (q.surface_at)(p_tr[0], p_tr[1]);
        let mut y_slab = y_gut + curb_h;
        for si in 0..=4 {
            let t = si as f64 / 4.0;
            let z_p = (fz + side_z * 0.08) + ((cz - side_z * 0.08) - (fz + side_z * 0.08)) * t;
            let p_s = f.xz(sx, z_p);
            let ys = (q.surface_at)(p_s[0], p_s[1]);
            if ys > y_tr + 0.15 && ys <= y_gut + 2.4 {
                y_slab = y_slab.max(ys);
            }
        }
        let y_full = (y_gut + curb_h + 0.008).max(y_slab + 0.018);
        let rise = (y_full - y_tr).max(0.0);
        let end_blend = ((rise - 0.08) / 0.32).clamp(0.0, 1.0);
        let mut y_top = (y_slab + 0.005) + (y_full - (y_slab + 0.005)) * end_blend;
        // Over the final 5 m approaching Fillmore Bridge, smoothly weld wall cap height flush into
        // the bridge sidewalk elevation (`deck_y + curb_h`, 0 mm step against the curved bridge apron!).
        let (br_side, br_x) = if sx < 0.0 { (-1.0, p.west_outer_x) } else { (1.0, p.east_outer_x) };
        let d_br = (sx - br_x).abs();
        if d_br < 5.0 {
            let br_walk_y = p.deck_y_side(br_side, side_z * 12.80) + curb_h;
            let k_br = (1.0 - d_br / 5.0).clamp(0.0, 1.0);
            let k_smooth = k_br * k_br * (3.0 - 2.0 * k_br);
            y_top = y_top + (br_walk_y - y_top) * k_smooth;
        }
        (y_gut, y_tr, y_top, rise)
    };

    // 4 full-length slim retaining wall dividers: Steiner (-130 m) -> Fillmore -> Webster (+132 m),
    // tucking `0.35 m` beneath Fillmore Bridge's dark-brick sidewalk outer edges (`-12.20` / `+11.20`)
    // so zero recessed dark seam gap appears behind the blue canopy columns!
    let wings: [(f64, f64, f64); 4] = [
        (-130.0, p.west_outer_x + 0.38, -1.0), // West approach, North wall (Steiner -> Fillmore)
        (-130.0, p.west_outer_x + 0.38, 1.0),  // West approach, South wall (Steiner -> Fillmore, Photo 07!)
        (p.east_outer_x - 0.38, 132.0, -1.0),  // East approach, North wall (Fillmore -> Webster, below AMC Kabuki)
        (p.east_outer_x - 0.38, 132.0, 1.0),   // East approach, South wall (Fillmore -> Webster, Photo 01!)
    ];

    let bay_pitch = 2.0_f64;
    let geary_yaw = f.yaw() as f32;
    let mut wing_faces: [Vec<(f64, f64)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut wing_tops: [Vec<(f64, f64)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for (wing_idx, &(x_start, x_end, side_z)) in wings.iter().enumerate() {
        let mut xs: Vec<f64> = Vec::new();
        let mut sx = x_start;
        while sx < x_end - 0.25 {
            xs.push(sx);
            sx += bay_pitch;
        }
        xs.push(x_end);
        let ns = xs.len();
        if ns < 2 {
            continue;
        }
        let raw_geom: Vec<(f64, f64)> = xs.iter().map(|&x| probe_station_geom(x, side_z)).collect();
        let mut fzs: Vec<f64> = raw_geom.iter().map(|g| g.0).collect();
        let mut czs: Vec<f64> = raw_geom.iter().map(|g| g.1).collect();
        for _ in 0..2 {
            let prev_f = fzs.clone();
            let prev_c = czs.clone();
            for i in 1..ns - 1 {
                let avg_f = 0.25 * prev_f[i - 1] + 0.50 * prev_f[i] + 0.25 * prev_f[i + 1];
                fzs[i] = if side_z > 0.0 { avg_f.min(prev_f[i]) } else { avg_f.max(prev_f[i]) };
                czs[i] = 0.25 * prev_c[i - 1] + 0.50 * prev_c[i] + 0.25 * prev_c[i + 1];
            }
        }
        let stations: Vec<(f64, f64, f64, f64)> = (0..ns)
            .map(|i| sample_station_at(xs[i], side_z, fzs[i], czs[i]))
            .collect();
        wing_faces[wing_idx] = xs.iter().copied().zip(fzs.iter().copied()).collect();
        wing_tops[wing_idx] = xs.iter().copied().zip(stations.iter().map(|s| s.2)).collect();

        let mut prev_built = false;
        let mut shrub_seq = 0u32;
        for i in 0..ns - 1 {
            let x = xs[i];
            let x1 = xs[i + 1];
            let xm = 0.5 * (x + x1);
            let (y_fa, y_ta, y_wa, rise_a) = stations[i];
            let (y_fb, y_tb, y_wb, rise_b) = stations[i + 1];
            let wall_rise = rise_a.max(rise_b);

            let fza = fzs[i];
            let fzb = fzs[i + 1];
            let bza = fza + side_z * wall_thick;
            let bzb = fzb + side_z * wall_thick;
            let wza = 0.5 * (fza + bza);
            let wzb = 0.5 * (fzb + bzb);
            let (wz0_a, wz1_a) = (fza.min(bza), fza.max(bza));
            let (wz0_b, wz1_b) = (fzb.min(bzb), fzb.max(bzb));
            let cza = czs[i];
            let czb = czs[i + 1];

            // Recessed planter soil trough (`>= 0.50 m`) spanning cleanly between the `0.40 m` concrete
            // parapet wall (`bza`) and the slim `0.32 m` concrete planter lip + frontage curb (`cza`),
            // eliminating both oversized bright concrete promenade slabs AND bare 8 m terrain seams.
            let curb_border_w = 0.22_f64;
            let soil_w_a = ((cza - bza) * side_z - planter_lip_w - curb_border_w).max(planter_inner_w);
            let soil_w_b = ((czb - bzb) * side_z - planter_lip_w - curb_border_w).max(planter_inner_w);
            let p_soil_out_a = bza + side_z * soil_w_a;
            let p_soil_out_b = bzb + side_z * soil_w_b;
            let p_lip_out_a = p_soil_out_a + side_z * planter_lip_w;
            let p_lip_out_b = p_soil_out_b + side_z * planter_lip_w;

            let soil_in_a = bza + side_z * 0.015;
            let soil_end_a = p_soil_out_a - side_z * 0.015;
            let soil_in_b = bzb + side_z * 0.015;
            let soil_end_b = p_soil_out_b - side_z * 0.015;
            let (pl0_a, pl1_a) = (soil_in_a.min(soil_end_a), soil_in_a.max(soil_end_a));
            let (pl0_b, pl1_b) = (soil_in_b.min(soil_end_b), soil_in_b.max(soil_end_b));

            let (wk0_a, wk1_a) = (bza.min(cza), bza.max(cza));
            let (wk0_b, wk1_b) = (bzb.min(czb), bzb.max(czb));

            if wall_rise >= 0.08 {
                let next_built = if i + 2 < ns {
                    stations[i + 1].3.max(stations[i + 2].3) >= 0.08
                } else {
                    false
                };
                let cap_x0 = !prev_built;
                let cap_x1 = !next_built;
                let k = 0.97 + 0.05 * hash_f64((xm.round() as i64 as u64).wrapping_mul(43) ^ if side_z > 0.0 { 11 } else { 5 });

                // Smoothly taper concrete parapet height (`0.42 m -> 0.0 m`) as trench rises to grade.
                let par_h_a = parapet_h * ((rise_a - 0.16) / 0.52).clamp(0.0, 1.0);
                let par_h_b = parapet_h * ((rise_b - 0.16) / 0.52).clamp(0.0, 1.0);
                let par_top_a = y_wa + par_h_a;
                let par_top_b = y_wb + par_h_b;

                // 1. Continuous flush vertical poured-concrete retaining wall from depressed trench
                //    floor straight up to the smoothly tapered parapet crown.
                f.add_sloped_xz_box(
                    &mut b.bridge_concrete,
                    x,
                    x1,
                    y_ta - 0.25,
                    par_top_a - 0.06,
                    y_tb - 0.25,
                    par_top_b - 0.06,
                    wz0_a,
                    wz1_a,
                    wz0_b,
                    wz1_b,
                    shade(wall_col, k),
                    Faces { top: false, bottom: false },
                    cap_x0,
                    cap_x1,
                );
                // Smoothly sloped beveled precast concrete parapet coping cap flush on wall crown.
                let cope_h_a = 0.08 + 0.02 * (par_h_a / parapet_h);
                let cope_h_b = 0.08 + 0.02 * (par_h_b / parapet_h);
                f.add_sloped_beveled_x_strip(
                    &mut b.bridge_concrete,
                    x,
                    x1,
                    wz0_a - 0.020,
                    wz1_a + 0.020,
                    wz0_b - 0.020,
                    wz1_b + 0.020,
                    par_top_a - cope_h_a,
                    par_top_a,
                    par_top_b - cope_h_b,
                    par_top_b,
                    0.028,
                    shade(coping_col, k),
                    shade(coping_top, k),
                    false,
                    cap_x0,
                    cap_x1,
                );

                // 2. Slim concrete divider base & frontage curb cap routed to 4K `sf_sidewalk` broom concrete!
                let slab_bot_a = y_fa.min(y_wa - curb_h) - 0.18;
                let slab_bot_b = y_fb.min(y_wb - curb_h) - 0.18;
                f.add_sloped_xz_box(
                    &mut b.sf_sidewalk,
                    x,
                    x1,
                    slab_bot_a,
                    y_wa,
                    slab_bot_b,
                    y_wb,
                    wk0_a,
                    wk1_a,
                    wk0_b,
                    wk1_b,
                    shade(coping_col, k),
                    NO_BOTTOM,
                    cap_x0,
                    cap_x1,
                );
                // Crisp frontage curb bordering the upper Geary frontage carriageway along `curb_z`
                let cza_in = cza - side_z * 0.18;
                let czb_in = czb - side_z * 0.18;
                let (cz0_a, cz1_a) = (cza_in.min(cza + side_z * 0.02), cza_in.max(cza + side_z * 0.02));
                let (cz0_b, cz1_b) = (czb_in.min(czb + side_z * 0.02), czb_in.max(czb + side_z * 0.02));
                f.add_sloped_beveled_x_strip(
                    &mut b.bridge_concrete,
                    x,
                    x1,
                    cz0_a,
                    cz1_a,
                    cz0_b,
                    cz1_b,
                    y_fa - 0.06,
                    y_wa + 0.006,
                    y_fb - 0.06,
                    y_wb + 0.006,
                    0.024,
                    shade(curb_stone, k),
                    shade(curb_stone, k * 1.04),
                    false,
                    cap_x0,
                    cap_x1,
                );

                // 3. Recessed `0.50 m` concrete planter trough (`:planting` soil) along the deep retaining
                //    wall span (`|x| ∈ [14.5, 112.0]`, `wall_rise >= 0.45 m`) + GPU-instanced evergreen
                //    shrubs (*Agapanthus*, pittosporum, cascading rosemary/ivy via `CorridorPlant`).
                let in_planter = |mid_x: f64, rise: f64| mid_x.abs() >= 14.5 && mid_x.abs() <= 112.0 && rise >= 0.45;
                if in_planter(xm, wall_rise) {
                    let prev_in_planter = i > 0
                        && in_planter(0.5 * (xs[i - 1] + xs[i]), stations[i - 1].3.max(stations[i].3));
                    let next_in_planter = i + 2 < ns
                        && in_planter(0.5 * (xs[i + 1] + xs[i + 2]), stations[i + 1].3.max(stations[i + 2].3));
                    let pt_a = y_wa + 0.26;
                    let pt_b = y_wb + 0.26;
                    let (lip0_a, lip1_a) = (p_soil_out_a.min(p_lip_out_a), p_soil_out_a.max(p_lip_out_a));
                    let (lip0_b, lip1_b) = (p_soil_out_b.min(p_lip_out_b), p_soil_out_b.max(p_lip_out_b));
                    f.add_sloped_beveled_x_strip(
                        &mut b.bridge_concrete,
                        x,
                        x1,
                        lip0_a,
                        lip1_a,
                        lip0_b,
                        lip1_b,
                        y_wa - 0.02,
                        pt_a,
                        y_wb - 0.02,
                        pt_b,
                        0.020,
                        shade(planter_concrete, k),
                        shade(coping_top, k),
                        false,
                        !prev_in_planter,
                        !next_in_planter,
                    );
                    if !prev_in_planter {
                        let (r0, r1) = (bza.min(p_lip_out_a), bza.max(p_lip_out_a));
                        f.add_box(&mut b.bridge_concrete, x, x + 0.10, y_wa - 0.02, pt_a, r0, r1, shade(planter_concrete, k), NO_BOTTOM);
                    }
                    if !next_in_planter {
                        let (r0, r1) = (bzb.min(p_lip_out_b), bzb.max(p_lip_out_b));
                        f.add_box(&mut b.bridge_concrete, x1 - 0.10, x1, y_wb - 0.02, pt_b, r0, r1, shade(planter_concrete, k), NO_BOTTOM);
                    }
                    // Rich dark `:planting` mulch (`park_dirt` 4K PBR) recessed cleanly inside the `0.50 m` trough.
                    let soil_k = 0.90 + 0.20 * hash_f64((wing_idx as u64) * 131 + (i as u64) * 43);
                    f.add_sloped_xz_box(
                        &mut b.planter_soil,
                        x,
                        x1,
                        y_wa,
                        pt_a - 0.055,
                        y_wb,
                        pt_b - 0.055,
                        pl0_a,
                        pl1_a,
                        pl0_b,
                        pl1_b,
                        shade(planter_soil, soil_k),
                        NO_BOTTOM,
                        !prev_in_planter,
                        !next_in_planter,
                    );

                    // Emit dense, continuous GPU-instanced evergreen hedging (`CorridorPlant` -> `switchback_plants`)
                    // inside both North and South trench planter troughs (3x density with varied scale & species:
                    // interlocking pittosporum cushions, compact boxwood hedging, trailing rosemary/perennials,
                    // and lavender/cream *Agapanthus* clusters — lush SF concrete-planter hedging, zero bare gaps!).
                    let dx_bay = (x1 - x).max(1e-3);
                    let slope_x = ((y_wb - y_wa) / dx_bay) as f32;
                    let grad = [slope_x * f.ux as f32, slope_x * f.uz as f32];
                    let avg_soil_w = 0.5 * (soil_w_a + soil_w_b);
                    let row_specs: &[(f64, f64)] = if avg_soil_w <= 0.90 {
                        // 6 overlapping shrubs per ~2 m bay along slim 0.50–0.90 m troughs
                        &[
                            (0.08, 0.36),
                            (0.25, 0.64),
                            (0.42, 0.44),
                            (0.58, 0.60),
                            (0.75, 0.38),
                            (0.92, 0.56),
                        ]
                    } else if avg_soil_w <= 1.50 {
                        // 9 staggered shrubs across 2 dense interlocking rows
                        &[
                            (0.10, 0.26),
                            (0.22, 0.72),
                            (0.34, 0.34),
                            (0.46, 0.78),
                            (0.56, 0.48),
                            (0.68, 0.26),
                            (0.78, 0.74),
                            (0.88, 0.36),
                            (0.95, 0.68),
                        ]
                    } else {
                        // 12 lush multi-tier shrubs across 3 staggered rows in wide bridge-head beds
                        &[
                            (0.08, 0.20),
                            (0.16, 0.52),
                            (0.24, 0.82),
                            (0.32, 0.26),
                            (0.40, 0.60),
                            (0.48, 0.84),
                            (0.56, 0.22),
                            (0.64, 0.50),
                            (0.72, 0.78),
                            (0.80, 0.28),
                            (0.88, 0.58),
                            (0.94, 0.82),
                        ]
                    };
                    for &(t, z_frac) in row_specs {
                        let px = x + (x1 - x) * t;
                        let pfz = fza + (fzb - fza) * t;
                        let sw_here = soil_w_a + (soil_w_b - soil_w_a) * t;
                        let py_soil = (pt_a + (pt_b - pt_a) * t) - 0.080;
                        let seed = hash_u32(((wing_idx as u64) << 32) ^ (shrub_seq as u64).wrapping_mul(2654435761));
                        let h = (seed as f64) / (u32::MAX as f64);
                        let h2 = hash_f64(seed as u64 ^ 0x9e37_79b9);
                        let h3 = hash_f64(seed as u64 ^ 0x517c_c1b7);
                        let z_jit = (h3 - 0.5) * 0.08;
                        let z_clamped = (z_frac + z_jit).clamp(0.16, 0.84);
                        let plz = pfz + side_z * (wall_thick + z_clamped * sw_here);
                        let wpos = f.pt(px, py_soil, plz);
                        // Scale up lushly with trough width while staying clear of adjacent carriageway.
                        let w_boost = ((sw_here - 0.50) * 0.14).clamp(0.0, 0.24);
                        let (kind, is_hedge, w_sc, h_sc) = match shrub_seq % 7 {
                            0 | 3 => (
                                PLANT_HILLSIDE_EVERGREEN,
                                false,
                                (0.46 + w_boost + 0.16 * h) as f32,
                                (0.50 + 0.24 * h2) as f32,
                            ),
                            1 | 4 => (
                                PLANT_HILLSIDE_PERENNIAL,
                                false,
                                (0.48 + w_boost + 0.15 * h) as f32,
                                (0.46 + 0.22 * h2) as f32,
                            ),
                            2 | 5 => (
                                PLANT_HEDGE_BOXWOOD_SEG,
                                true,
                                (0.44 + w_boost + 0.12 * h) as f32,
                                (0.48 + 0.18 * h2) as f32,
                            ),
                            _ => (
                                if shrub_seq % 14 == 6 { PLANT_HYDRANGEA_LAVENDER } else { PLANT_HYDRANGEA_CREAM },
                                false,
                                (0.42 + w_boost * 0.85 + 0.14 * h) as f32,
                                (0.48 + 0.22 * h2) as f32,
                            ),
                        };
                        let tint = [
                            (0.80 + 0.20 * h) as f32,
                            (0.88 + 0.16 * h2) as f32,
                            (0.78 + 0.16 * h3) as f32,
                        ];
                        b.plants.push(CorridorPlant {
                            kind,
                            pos: wpos,
                            yaw: if is_hedge { geary_yaw + ((h - 0.5) * 0.18) as f32 } else { (h * TAU) as f32 },
                            scale: [w_sc, h_sc, w_sc],
                            tint,
                            grad,
                            seed: seed & 255,
                            is_hedge,
                        });
                        shrub_seq += 1;
                        rep.planter_shrubs += 1;
                    }
                }

                // 4. Dark forest-green tubular steel vertical-picket safety guardrail seated flush on
                //    the tapered parapet crown all the way out to `wall_rise >= 0.24 m` (`H ≈ 1.18 m`).
                let has_rail = wall_rise >= 0.24;
                if has_rail {
                    let rail_ya = par_top_a;
                    let rail_yb = par_top_b;
                    let next_has_rail = if i + 2 < ns {
                        stations[i + 1].3.max(stations[i + 2].3) >= 0.24
                    } else {
                        false
                    };
                    f.add_box(
                        &mut b.canopy_steel,
                        x - 0.075,
                        x + 0.075,
                        rail_ya - 0.01,
                        rail_ya + 0.03,
                        wza - 0.075,
                        wza + 0.075,
                        park_green,
                        NO_BOTTOM,
                    );
                    f.add_box(
                        &mut b.canopy_steel,
                        x - 0.034,
                        x + 0.034,
                        rail_ya,
                        rail_ya + rail_h,
                        wza - 0.034,
                        wza + 0.034,
                        park_green,
                        NO_BOTTOM,
                    );
                    rep.retaining_fence_posts += 1;

                    f.add_beam(&mut b.canopy_steel, [x, rail_ya + rail_h - 0.025, wza], [x1, rail_yb + rail_h - 0.025, wzb], 0.056, 0.048, park_green_hi);
                    f.add_beam(&mut b.canopy_steel, [x, rail_ya + rail_h - 0.14, wza], [x1, rail_yb + rail_h - 0.14, wzb], 0.042, 0.038, park_green);
                    f.add_beam(&mut b.canopy_steel, [x, rail_ya + 0.09, wza], [x1, rail_yb + 0.09, wzb], 0.042, 0.038, park_green);

                    let pickets = (((x1 - x) / 0.25).round() as usize).clamp(3, 8);
                    for pk in 1..pickets {
                        let t = pk as f64 / pickets as f64;
                        let px = x + (x1 - x) * t;
                        let py = rail_ya + (rail_yb - rail_ya) * t;
                        let pz = wza + (wzb - wza) * t;
                        f.add_box(
                            &mut b.canopy_steel,
                            px - 0.012,
                            px + 0.012,
                            py + 0.09,
                            py + rail_h - 0.14,
                            pz - 0.012,
                            pz + 0.012,
                            park_green,
                            Faces { top: false, bottom: false },
                        );
                    }

                    if !next_has_rail {
                        f.add_box(
                            &mut b.canopy_steel,
                            x1 - 0.075,
                            x1 + 0.075,
                            rail_yb - 0.01,
                            rail_yb + 0.03,
                            wzb - 0.075,
                            wzb + 0.075,
                            park_green,
                            NO_BOTTOM,
                        );
                        f.add_box(
                            &mut b.canopy_steel,
                            x1 - 0.036,
                            x1 + 0.036,
                            rail_yb,
                            rail_yb + rail_h,
                            wzb - 0.036,
                            wzb + 0.036,
                            park_green,
                            NO_BOTTOM,
                        );
                        rep.retaining_fence_posts += 1;
                    }
                    f.add_barrier_quad(&mut b.barrier_faces, [x, y_wa, wza], [x1, y_wb, wzb], par_h_a.max(par_h_b) + rail_h);
                }
                prev_built = true;
            } else {
                prev_built = false;
            }
        }
    }

    let sample_wing_curve = |curve: &[(f64, f64)], x: f64, fallback: f64| -> f64 {
        if curve.is_empty() {
            return fallback;
        }
        if x <= curve[0].0 {
            return curve[0].1;
        }
        for w in curve.windows(2) {
            if x >= w[0].0 && x <= w[1].0 {
                let span = (w[1].0 - w[0].0).max(1e-6);
                let t = ((x - w[0].0) / span).clamp(0.0, 1.0);
                return w[0].1 + (w[1].1 - w[0].1) * t;
            }
        }
        curve.last().map_or(fallback, |p| p.1)
    };

    // 5. Signature recessed utility access-door alcove on North/left west-approach wall face (Photo 03!)
    {
        let ax = -20.5_f64;
        let az = sample_wing_curve(&wing_faces[0], ax, probe_station_geom(ax, -1.0).0);
        let tp = f.xz(ax, -7.0);
        let ay = (q.surface_at)(tp[0], tp[1]);
        f.add_box(&mut b.bridge_concrete, ax - 0.78, ax + 0.78, ay - 0.06, ay + 2.38, az - 0.06, az + 0.11, alcove_frame, ALL);
        f.add_box(&mut b.canopy_steel, ax - 0.62, ax + 0.62, ay + 0.02, ay + 2.22, az - 0.02, az + 0.14, alcove_door, ALL);
        f.add_box(&mut b.hardware_metal, ax + 0.42, ax + 0.56, ay + 1.02, ay + 1.08, az + 0.14, az + 0.22, srgb_hex(0x9ea4aa), ALL);
    }

    // 6. A2: 4 Sculpted Circular Fillmore Jazz / Adinkra Wall Relief Medallions (`1.44 m` dia)
    //    mounted flush on all 4 retaining wall faces (muted crimson West-North; carved stone East-North AMC & South walls).
    let medallion_crimson = srgb_hex(0x7c2d2a);
    let wall_medallions: [(usize, f64, f64, Rgb); 4] = [
        (1, -25.5, -1.0, medallion_stone),   // West-South wall facing Geary EB (KartaView 03!)
        (0, -27.5, 1.0, medallion_crimson),  // West-North wall facing Geary WB (Photo 07!)
        (2, 24.5, 1.0, medallion_stone),     // East-North wall below AMC Kabuki (Photo 01!)
        (3, 26.5, -1.0, medallion_stone),    // East-South wall facing Geary EB
    ];
    for &(wing_idx, mx, inward_z, disc_col) in &wall_medallions {
        let side_z = -inward_z;
        let mz = sample_wing_curve(&wing_faces[wing_idx], mx, probe_station_geom(mx, side_z).0);
        let tp = f.xz(mx, side_z * 6.5);
        let fp = f.xz(mx, side_z * 16.8);
        let my = 0.5 * ((q.surface_at)(tp[0], tp[1]) + (q.surface_at)(fp[0], fp[1])) + 0.28;
        let segs = 24usize;
        let r_outer = 0.72;
        let r_inner = 0.50;
        let r_core = 0.24;
        for i in 0..segs {
            let a0 = (i as f64 / segs as f64) * TAU;
            let a1 = ((i + 1) as f64 / segs as f64) * TAU;
            let (c0, s0) = (a0.cos(), a0.sin());
            let (c1, s1) = (a1.cos(), a1.sin());
            let z_front = mz + inward_z * 0.095;
            let z_back = mz - inward_z * 0.015;
            let n_face = f.dir_world(0.0, 0.0, inward_z);

            let p_c = f.pt(mx, my, z_front);
            let p_a = f.pt(mx + c0 * r_outer, my + s0 * r_outer, z_front);
            let p_b = f.pt(mx + c1 * r_outer, my + s1 * r_outer, z_front);
            let ic = b.bridge_concrete.vertex(p_c, n_face, disc_col);
            let ia = b.bridge_concrete.vertex(p_a, n_face, disc_col);
            let ib = b.bridge_concrete.vertex(p_b, n_face, disc_col);
            if inward_z > 0.0 {
                b.bridge_concrete.tri_idx(ic, ia, ib);
            } else {
                b.bridge_concrete.tri_idx(ic, ib, ia);
            }
            let pa_b = f.pt(mx + c0 * r_outer, my + s0 * r_outer, z_back);
            let pb_b = f.pt(mx + c1 * r_outer, my + s1 * r_outer, z_back);
            if inward_z > 0.0 {
                b.bridge_concrete.quad(pa_b, p_a, p_b, pb_b, shade(disc_col, 0.84));
            } else {
                b.bridge_concrete.quad(pb_b, p_b, p_a, pa_b, shade(disc_col, 0.84));
            }
            if i % 2 == 0 {
                let p0 = f.pt(mx + c0 * r_inner, my + s0 * r_inner, z_front + inward_z * 0.018);
                let p1 = f.pt(mx + c1 * r_inner, my + s1 * r_inner, z_front + inward_z * 0.018);
                b.bridge_concrete.beam(p0, p1, 0.065, 0.026, medallion_shadow);
            }
            if i % 6 == 0 {
                let p0 = f.pt(mx + c0 * r_core, my + s0 * r_core, z_front + inward_z * 0.022);
                let p1 = f.pt(mx + c0 * r_inner, my + s0 * r_inner, z_front + inward_z * 0.022);
                b.bridge_concrete.beam(p0, p1, 0.055, 0.026, medallion_shadow);
            }
        }
    }

    // 7. Cast-iron Geary expressway gutter storm-drain grates along all 4 retaining-wall bases
    let grate_iron = srgb_hex(0x363a3e);
    for &gx in &[-64.0_f64, -36.0, -18.0, 18.0, 36.0, 62.0] {
        for &(gz, road_z) in &[(-8.75_f64, -6.0_f64), (9.85_f64, 7.0_f64)] {
            let gp = f.xz(gx, gz);
            let rp = f.xz(gx, road_z);
            let gy = (q.surface_at)(gp[0], gp[1]).min((q.surface_at)(rp[0], rp[1])) + 0.008;
            f.add_box(
                &mut b.hardware_metal,
                gx - 0.42,
                gx + 0.42,
                gy - 0.02,
                gy + 0.012,
                gz - 0.24,
                gz + 0.24,
                grate_iron,
                NO_BOTTOM,
            );
        }
    }

    // 8. Yellow/black diagonal-striped 3D `OM-3` gore hazard markers seated cleanly on the slim
    //    retaining-wall divider noses at Geary expressway/frontage splits (Photo 07!).
    for &(w_idx, gx, side_z, face_dir) in &[
        (0usize, -108.0_f64, -1.0_f64, -1.0_f64), // West-North gore nose facing EB traffic
        (1usize, -108.0_f64, 1.0_f64, -1.0_f64),  // West-South gore nose facing EB traffic
        (2usize, 108.0_f64, -1.0_f64, 1.0_f64),   // East-North gore nose facing WB traffic
        (3usize, 108.0_f64, 1.0_f64, 1.0_f64),    // East-South gore nose facing WB traffic
    ] {
        let fz = sample_wing_curve(&wing_faces[w_idx], gx, face_z_base(gx, side_z));
        let gz = fz + side_z * 1.15;
        let gp = f.xz(gx, gz);
        if (q.is_carriageway)(gp[0], gp[1]) || (q.is_building)(gp[0], gp[1]) {
            continue;
        }
        let gy = sample_wing_curve(&wing_tops[w_idx], gx, (q.surface_at)(gp[0], gp[1]));
        f.add_box(&mut b.hardware_metal, gx - 0.025, gx + 0.025, gy - 0.05, gy + 1.85, gz - 0.025, gz + 0.025, srgb_hex(0x9ca2a8), NO_BOTTOM);
        let px0 = gx + face_dir * 0.025;
        let px1 = gx + face_dir * 0.055;
        let bands = 6usize;
        let band_h = 0.90 / bands as f64;
        for bi in 0..bands {
            let by0 = gy + 0.88 + bi as f64 * band_h;
            let by1 = by0 + band_h;
            let col = if bi % 2 == 0 { hazard_yellow } else { hazard_black };
            f.add_box(&mut b.tactile_yellow, px0, px1, by0, by1, gz - 0.15, gz + 0.15, col, ALL);
        }
    }
}

// ---------------------------------------------------------------------------
// Subsystem 7: Site-Unique Corridor Heroes, L5 Warm Landmark Lights, NW Brick
// Bus-Bulb Border, SW Steiner 31-Dock Bay Wheels & Webster Tower SE Courtyard
// (Hydrants, Bigbelly bins, benches & transit shelters are native `eo-props` 4K GLBs!)
// ---------------------------------------------------------------------------

/// Dark-bronze backlit NextMuni vertical transit totem with crimson Muni crest,
/// emissive amber LED arrival strip (`soffit_lenses`), and warm `2700K` `L5` glow.
fn add_nextmuni_totem(f: &LocalFrame, b: &mut Batches, rep: &mut Report, cx: f64, cy: f64, cz: f64) {
    let bronze = srgb_hex(0x24262a);
    let muni_red = srgb_hex(0xb22a24);
    let amber_led = srgb_hex(0xf0b24a);
    let map_ivory = srgb_hex(0xd4d0c4);

    for &oz in &[-0.19_f64, 0.19_f64] {
        f.add_box(&mut b.canopy_steel, cx - 0.032, cx + 0.032, cy - 0.03, cy + 2.52, cz + oz - 0.032, cz + oz + 0.032, bronze, NO_BOTTOM);
    }
    f.add_box(&mut b.canopy_steel, cx - 0.05, cx + 0.05, cy + 0.88, cy + 2.48, cz - 0.21, cz + 0.21, bronze, ALL);
    // Muni red route header (`22 / 38 / 38R`)
    f.add_box(&mut b.banners_fabric, cx - 0.058, cx + 0.058, cy + 2.16, cy + 2.42, cz - 0.17, cz + 0.17, muni_red, ALL);
    // Backlit emissive NextMuni amber LED arrival faces on both -X and +X sides
    for &sign_x in &[-1.0_f64, 1.0_f64] {
        let fx = cx + sign_x * 0.062;
        let (za, zb) = if sign_x > 0.0 { (cz + 0.16, cz - 0.16) } else { (cz - 0.16, cz + 0.16) };
        let p0 = f.pt(fx, cy + 1.94, za);
        let p1 = f.pt(fx, cy + 1.94, zb);
        let p2 = f.pt(fx, cy + 2.08, zb);
        let p3 = f.pt(fx, cy + 2.08, za);
        b.soffit_lenses.lens_quads.push(b.soffit_lenses.vertex_count());
        b.soffit_lenses.quad(p0, p1, p2, p3, amber_led);
    }
    // Route map display panel
    f.add_box(&mut b.banners_fabric, cx - 0.056, cx + 0.056, cy + 0.98, cy + 1.86, cz - 0.16, cz + 0.16, map_ivory, ALL);

    // L5 warm 2700K backlit totem practical glow
    b.lights.push(LandmarkLight {
        meshed_lens: true,
        covered_road: false,
        pos: f.pt(cx, cy + 2.02, cz),
        base: f.pt(cx, cy, cz),
        colour_linear: [1.0, 0.78, 0.46],
        intensity: 110.0,
        range_m: 6.5,
        decay: 2.0,
        angle: 1.40,
        penumbra: 0.65,
        source_lift_m: 0.0,
    });
    rep.totems += 1;
    rep.l5_lights += 1;
}

/// Sculptural Japantown / Kinokuniya warm 2700K plaza pedestrian lantern (`L5`).
fn add_japantown_lantern(f: &LocalFrame, b: &mut Batches, rep: &mut Report, cx: f64, cy: f64, cz: f64) {
    let bronze = srgb_hex(0x2c2b29);
    let roof_dark = srgb_hex(0x232527);
    let lantern_glow = srgb_hex(0xf6d8a2);
    // Tapered dark-bronze pedestal & shaft (`H = 3.25 m`)
    f.add_smooth_cyl(&mut b.canopy_steel, cx, cz, cy - 0.04, cy + 0.42, 0.14, 0.10, 8, 0, 0.0, bronze, bronze, true, false);
    f.add_smooth_cyl(&mut b.canopy_steel, cx, cz, cy + 0.40, cy + 3.10, 0.068, 0.054, 12, 0, 0.0, bronze, bronze, true, false);
    // Frosted glass square shoji-inspired lantern cage (`y + 3.10 .. y + 3.62`)
    let r = 0.16_f64;
    let y0 = cy + 3.10;
    let y1 = cy + 3.58;
    // Emissive warm 2700K lantern side panels (4 outward CCW quads)
    let faces_xz = [
        ([cx - r, cz - r], [cx - r, cz + r]),
        ([cx - r, cz + r], [cx + r, cz + r]),
        ([cx + r, cz + r], [cx + r, cz - r]),
        ([cx + r, cz - r], [cx - r, cz - r]),
    ];
    for &(a, c) in &faces_xz {
        let p0 = f.pt(a[0], y0, a[1]);
        let p1 = f.pt(c[0], y0, c[1]);
        let p2 = f.pt(c[0], y1, c[1]);
        let p3 = f.pt(a[0], y1, a[1]);
        b.soffit_lenses.lens_quads.push(b.soffit_lenses.vertex_count());
        b.soffit_lenses.quad(p0, p1, p2, p3, lantern_glow);
    }
    // Corner mullions & pitched pagoda cap
    for &ox in &[-r, r] {
        for &oz in &[-r, r] {
            f.add_box(&mut b.canopy_steel, cx + ox - 0.018, cx + ox + 0.018, y0 - 0.02, y1 + 0.02, cz + oz - 0.018, cz + oz + 0.018, bronze, ALL);
        }
    }
    f.add_beveled_top_box(&mut b.canopy_steel, cx - 0.28, cx + 0.28, y1, y1 + 0.14, cz - 0.28, cz + 0.28, 0.10, roof_dark, shade(roof_dark, 1.08), true);

    b.lights.push(LandmarkLight {
        meshed_lens: true,
        covered_road: false,
        pos: f.pt(cx, cy + 3.34, cz),
        base: f.pt(cx, cy, cz),
        colour_linear: [1.0, 0.78, 0.46], // 2700K warm Japantown lantern glow
        intensity: 260.0,
        range_m: 11.5,
        decay: 2.0,
        angle: 1.45,
        penumbra: 0.65,
        source_lift_m: 0.0,
    });
    rep.l5_lights += 1;
}

/// NW Geary WB Bus-Bulb Curb-Flush Red-Brick Coping Border (Photo 05, `:brick` -> 4K `red_bricks_04`).
/// Probes the exact carriageway-to-sidewalk curb line along `lx ∈ [-44.5, -16.5]` so the narrow
/// `0.58 m` weathered dark-terracotta brick coping strip hugs directly behind the red curb face
/// (never wandering mid-sidewalk or colliding with mid-sidewalk signposts!).
fn build_nw_bus_bulb_brick_border(f: &LocalFrame, q: &StreetQuery<'_>, b: &mut Batches) {
    // Calibrated weathered dark-terracotta SF clay-brick pavers (desaturated so 4K `red_bricks_04`
    // mortar & brick grain read crisply without oversaturated orange-ribbon clipping).
    let brick_a = srgb_hex(0x6b4238);
    let brick_b = srgb_hex(0x5e3830);
    let brick_c = srgb_hex(0x72493e);
    let header_stone = srgb_hex(0x8c887e);
    let curb_cap_w = 0.18_f64;
    let border_w = 0.58_f64;
    let header_w = 0.07_f64;
    let x_start = -44.5_f64;
    let x_end = -16.5_f64;
    let steps = 48usize;

    // Probe the actual NW Geary carriageway outer edge `z_curb(lx)` via `q.is_carriageway`,
    // falling back cleanly to the surveyed NW curb line (`-20.25`) in synthetic no-carriageway tests.
    let probe_curb_z = |lx: f64| -> f64 {
        let p_road = f.xz(lx, -18.5);
        if !(q.is_carriageway)(p_road[0], p_road[1]) {
            return -20.25;
        }
        let mut lo = -18.5_f64; // inside carriageway
        let mut hi = -23.2_f64; // onto NW sidewalk
        for step_k in 1..=24 {
            let z_try = -18.5 - step_k as f64 * 0.20;
            let wp = f.xz(lx, z_try);
            if !(q.is_carriageway)(wp[0], wp[1]) {
                hi = z_try;
                break;
            }
            lo = z_try;
        }
        for _ in 0..7 {
            let mid = 0.5 * (lo + hi);
            let wp = f.xz(lx, mid);
            if (q.is_carriageway)(wp[0], wp[1]) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi.clamp(-22.2, -19.2)
    };

    // Sample & smooth the probed curb profile (3 smoothing passes) so the red-brick coping stays
    // 100% continuous across Geary's `lx = -33` grade inflection with zero dip or split.
    let mut xs = Vec::with_capacity(steps + 1);
    let mut raw_z = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let lx = x_start + (x_end - x_start) * (i as f64 / steps as f64);
        xs.push(lx);
        raw_z.push(probe_curb_z(lx));
    }
    let mut curb_z = raw_z;
    for _ in 0..3 {
        let prev = curb_z.clone();
        for i in 1..steps {
            curb_z[i] = 0.25 * prev[i - 1] + 0.50 * prev[i] + 0.25 * prev[i + 1];
        }
    }

    for i in 0..steps {
        let xa = xs[i];
        let xb = xs[i + 1];
        let z_fa = curb_z[i] - curb_cap_w;
        let z_fb = curb_z[i + 1] - curb_cap_w;
        let z_ba = z_fa - border_w;
        let z_bb = z_fb - border_w;
        let mid = f.xz(0.5 * (xa + xb), 0.5 * (z_fa + z_ba));
        if (q.is_building)(mid[0], mid[1]) || (q.is_ramp)(mid[0], mid[1]) {
            continue;
        }
        let p0 = f.xz(xa, z_ba);
        let p1 = f.xz(xb, z_bb);
        let p2 = f.xz(xb, z_fb);
        let p3 = f.xz(xa, z_fa);
        let y_mid = (q.surface_at)(mid[0], mid[1]);
        let y0_r = (q.surface_at)(p0[0], p0[1]);
        let y1_r = (q.surface_at)(p1[0], p1[1]);
        let y2_r = (q.surface_at)(p2[0], p2[1]);
        let y3_r = (q.surface_at)(p3[0], p3[1]);
        let y_avg = 0.25 * (y0_r + y1_r + y2_r + y3_r);
        let ridge = (y_mid - y_avg).clamp(0.0, 0.06);
        let lift = 0.022 + ridge;
        let y0 = y0_r + lift;
        let y1 = y1_r + lift;
        let y2 = y2_r + lift;
        let y3 = y3_r + lift;
        let base_c = match i % 3 {
            0 => brick_a,
            1 => brick_b,
            _ => brick_c,
        };
        let col = shade(base_c, 0.94 + 0.12 * hash_f64((i as u64).wrapping_mul(37) ^ 0x4b1c));
        f.add_up_quad(
            &mut b.courtyard_brick,
            None,
            [xa, y0, z_ba],
            [xb, y1, z_bb],
            [xb, y2, z_fb],
            [xa, y3, z_fa],
            col,
        );
        // Subtle flush precast concrete header strip along the sidewalk side framing the brick inlay.
        let z_ha = z_ba - header_w;
        let z_hb = z_bb - header_w;
        let ph0 = f.xz(xa, z_ha);
        let ph1 = f.xz(xb, z_hb);
        if !(q.is_building)(ph0[0], ph0[1]) && !(q.is_building)(ph1[0], ph1[1]) {
            let yh0 = (q.surface_at)(ph0[0], ph0[1]) + lift + 0.001;
            let yh1 = (q.surface_at)(ph1[0], ph1[1]) + lift + 0.001;
            f.add_up_quad(
                &mut b.bridge_concrete,
                None,
                [xa, yh0, z_ha],
                [xb, yh1, z_hb],
                [xb, y1 + 0.001, z_bb],
                [xa, y0 + 0.001, z_ba],
                shade(header_stone, 0.96 + 0.06 * hash_f64(i as u64 * 19)),
            );
        }
    }
}

/// SW Steiner 31-Dock Bay Wheels Bike-Share Station (`-150.55, +38.81`, Raymond Kimbell Playground,
/// exact GBFS `baywheels_near.json` capacity & location) using shared 4K `:metallic` / `:steel` / `:precast`.
fn build_sw_steiner_baywheels_station(
    f: &LocalFrame,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    let docks: usize = 31;
    let pitch = 0.72_f64; // 31 docks × 0.72 m = 22.32 m row centered on lz = +38.81
    let center_z = 38.81_f64;
    // Surveyed GBFS station sits at `lx = -150.55` along Steiner St west curb / Raymond Kimbell Playground;
    // place dock base rail cleanly at `-151.65` (shifting west if Steiner carriageway reaches there).
    let mut rail_x = -151.65_f64;
    for _ in 0..6 {
        let probe = f.xz(rail_x + 0.65, center_z);
        if !(q.is_carriageway)(probe[0], probe[1]) && !(q.is_building)(probe[0], probe[1]) {
            break;
        }
        rail_x -= 0.45;
    }

    let galv = srgb_hex(0xa8aeb4);
    let galv_dark = srgb_hex(0x6c7278);
    let pad_conc = srgb_hex(0x9a9890);
    let bw_blue = srgb_hex(0x285684);      // Bay Wheels / Lyft slate-blue painted metal frame
    let bw_ebike_silver = srgb_hex(0xb8bec4);
    let kiosk_dark = srgb_hex(0x242930);
    let tire_rubber = srgb_hex(0x26282c);
    let led_green = srgb_hex(0x5ad478);

    let z_start = center_z - 0.5 * (docks - 1) as f64 * pitch;

    // 1. Continuous terrain-conformed flush concrete pad & galvanized steel modular base rail
    for i in 0..docks {
        let dz = z_start + i as f64 * pitch;
        let za = dz - 0.5 * pitch;
        let zb = dz + 0.5 * pitch;
        let pa = f.xz(rail_x, za);
        let pb = f.xz(rail_x, zb);
        let ya = (q.surface_at)(pa[0], pa[1]);
        let yb = (q.surface_at)(pb[0], pb[1]);
        let ym = 0.5 * (ya + yb);

        // Low beveled concrete apron pad (`1.90 m` wide) beneath docks & bikes
        f.add_sloped_z_box(
            &mut b.bridge_concrete,
            rail_x - 1.15,
            rail_x + 0.75,
            ya - 0.08,
            ya + 0.025,
            yb - 0.08,
            yb + 0.025,
            za,
            zb,
            pad_conc,
            NO_BOTTOM,
            i == 0,
            i + 1 == docks,
        );
        // Galvanized modular Bay Wheels base deck channel (`0.46 m` wide × `0.05 m` thick)
        f.add_sloped_z_box(
            &mut b.hardware_metal,
            rail_x - 0.23,
            rail_x + 0.23,
            ya + 0.02,
            ya + 0.075,
            yb + 0.02,
            yb + 0.075,
            za,
            zb,
            galv_dark,
            NO_BOTTOM,
            i == 0,
            i + 1 == docks,
        );

        // Sleek galvanized triangular docking stanchion + LED status collar (`H = 0.78 m`)
        f.add_beveled_top_box(
            &mut b.hardware_metal,
            rail_x - 0.14,
            rail_x + 0.16,
            ym + 0.07,
            ym + 0.76,
            dz - 0.065,
            dz + 0.065,
            0.022,
            galv,
            shade(galv, 1.06),
            false,
        );
        // Bike wheel receiver slot & dark collar
        f.add_box(
            &mut b.canopy_steel,
            rail_x - 0.18,
            rail_x - 0.02,
            ym + 0.44,
            ym + 0.64,
            dz - 0.055,
            dz + 0.055,
            kiosk_dark,
            ALL,
        );
        // Subtle green ready status light pip on dock head
        f.add_box(
            &mut b.banners_fabric,
            rail_x + 0.14,
            rail_x + 0.175,
            ym + 0.67,
            ym + 0.71,
            dz - 0.025,
            dz + 0.025,
            led_green,
            ALL,
        );
        rep.baywheels_docks += 1;

        // Docked Bay Wheels classic & e-bikes (~60% occupancy = 18 bikes parked cleanly pointing East into docks)
        let has_bike = hash_u32((i as u64).wrapping_mul(2654435761) ^ 0x517cc1b7) % 10 < 6;
        if has_bike {
            let is_ebike = i % 3 == 0;
            let frame_col = if is_ebike { bw_ebike_silver } else { bw_blue };
            let r_wheel = 0.31_f64;
            let front_x = rail_x - 0.24;
            let rear_x = rail_x - 1.24;
            let wy_hub = ym + 0.05 + r_wheel;
            // Front & rear bicycle wheels (smooth 12-sided rims + rubber tires)
            for &wx in &[front_x, rear_x] {
                let segs = 12usize;
                let mut ring = Vec::with_capacity(segs + 1);
                for k in 0..=segs {
                    let a = (k % segs) as f64 / segs as f64 * TAU;
                    ring.push([wx + r_wheel * a.cos(), wy_hub + r_wheel * a.sin(), dz]);
                }
                let rads = vec![0.026_f64; ring.len()];
                f.add_smooth_tube(&mut b.geary_asphalt, &ring, &rads, 6, tire_rubber);
                // Metallic wheel hub
                f.add_beam(&mut b.hardware_metal, [wx, wy_hub, dz - 0.055], [wx, wy_hub, dz + 0.055], 0.036, 0.036, galv);
            }
            // Step-through tubular bicycle frame, fork, rear stay, handlebars, basket & saddle
            let bb = [rail_x - 0.76, wy_hub - 0.06, dz];
            let head_bot = [front_x - 0.10, wy_hub + 0.26, dz];
            let head_top = [front_x - 0.14, wy_hub + 0.54, dz];
            let seat_top = [rear_x + 0.36, wy_hub + 0.56, dz];
            let fork_top = [front_x - 0.08, wy_hub + 0.24, dz];
            f.add_beam(&mut b.canopy_steel, bb, head_bot, 0.042, 0.042, frame_col); // down tube
            f.add_beam(&mut b.canopy_steel, bb, seat_top, 0.038, 0.038, frame_col); // seat tube
            f.add_beam(&mut b.canopy_steel, bb, [rear_x, wy_hub, dz], 0.028, 0.028, frame_col); // chain stay
            f.add_beam(&mut b.canopy_steel, [rear_x + 0.38, wy_hub + 0.42, dz], [rear_x, wy_hub, dz], 0.024, 0.024, frame_col); // seat stay
            f.add_beam(&mut b.hardware_metal, [front_x, wy_hub, dz], fork_top, 0.032, 0.032, galv); // fork
            f.add_beam(&mut b.hardware_metal, fork_top, head_top, 0.034, 0.034, galv); // stem
            // Handlebars (`0.56 m` wide)
            f.add_beam(&mut b.hardware_metal, [head_top[0] - 0.04, head_top[1] + 0.03, dz - 0.27], [head_top[0] - 0.04, head_top[1] + 0.03, dz + 0.27], 0.024, 0.024, galv_dark);
            // Front galvanized commuter basket
            f.add_box(&mut b.hardware_metal, front_x - 0.10, front_x + 0.14, wy_hub + 0.30, wy_hub + 0.46, dz - 0.16, dz + 0.16, galv_dark, ALL);
            // Contoured saddle
            f.add_box(&mut b.geary_asphalt, seat_top[0] - 0.13, seat_top[0] + 0.10, seat_top[1] - 0.02, seat_top[1] + 0.04, dz - 0.08, dz + 0.08, tire_rubber, ALL);
        }
    }

    // 2. Bay Wheels solar payment/info kiosk at the north end of the 31-dock row (`z_start - 0.95`)
    let kz = z_start - 0.95;
    let kp = f.xz(rail_x, kz);
    let ky = (q.surface_at)(kp[0], kp[1]);
    f.add_beveled_top_box(&mut b.canopy_steel, rail_x - 0.18, rail_x + 0.18, ky - 0.02, ky + 2.24, kz - 0.34, kz + 0.34, 0.03, kiosk_dark, bw_blue, false);
    // Blue Bay Wheels brand crown band + angled solar cap
    f.add_box(&mut b.canopy_steel, rail_x - 0.19, rail_x + 0.19, ky + 1.88, ky + 2.18, kz - 0.32, kz + 0.32, bw_blue, ALL);
    f.add_box(&mut b.hardware_metal, rail_x - 0.22, rail_x + 0.22, ky + 2.24, ky + 2.30, kz - 0.38, kz + 0.38, galv_dark, ALL);
    // Backlit interactive kiosk touchscreen & map panel facing East (+X toward Steiner sidewalk)
    {
        let fx = rail_x + 0.195;
        let p0 = f.pt(fx, ky + 1.02, kz + 0.24);
        let p1 = f.pt(fx, ky + 1.02, kz - 0.24);
        let p2 = f.pt(fx, ky + 1.78, kz - 0.24);
        let p3 = f.pt(fx, ky + 1.78, kz + 0.24);
        b.soffit_lenses.lens_quads.push(b.soffit_lenses.vertex_count());
        b.soffit_lenses.quad(p0, p1, p2, p3, srgb_hex(0xddecf8));
    }
    b.lights.push(LandmarkLight {
        meshed_lens: true,
        covered_road: false,
        pos: f.pt(rail_x + 0.35, ky + 1.55, kz),
        base: f.pt(rail_x + 0.35, ky, kz),
        colour_linear: [0.95, 0.90, 0.80],
        intensity: 85.0,
        range_m: 6.0,
        decay: 2.0,
        angle: 1.35,
        penumbra: 0.60,
        source_lift_m: 0.0,
    });
    rep.l5_lights += 1;
}

/// Real-life USGS NAIP ground-truth parcels along Fillmore–Geary (Steiner to Webster):
///   A. Webster Tower & Terrace SE Corner Garden + Safeway / Webster Plaza Surface Parking Lot
///      (`1335–1489 Webster St`, matching `naip_webster_se_courtyard.png`: real diagonal walkway
///      `546016849`, tree-shaded mulch/lawn corner garden with ZERO checkerboard squares, and real
///      4K weathered-asphalt commercial surface parking lot `b.parking_asphalt` with white stalls,
///      wheel stops, and planted shade-tree islands!)
///   B. SE Steiner & Geary Surface Parking Lot (`1875 Geary / 1585 Steiner`, matching
///      `naip_steiner_geary.png`: real paved 4K asphalt commercial lot covering OSM driveway
///      `547188389`/`563358765`, white stalls, wheel stops, flush perimeter curbs, zero dirt drop!)
///   C. SW Steiner & Geary Raymond Kimbell Playground (`naip_steiner_geary.png`: flush broom-concrete
///      park entrance & curbs, curved park paths tracing OSM `494952601`, circular rubber playground
///      plaza with benches, lush continuous `--clump-sward` lawn, dense border shrubs & park fence!)
fn build_webster_tower_se_courtyard(
    f: &LocalFrame,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    let asph_col = srgb_hex(0x474b52);
    let walk_col = srgb_hex(0xb2afa7);
    let brick_col = srgb_hex(0x6b4138);
    let lawn_col = srgb_hex(0x4f6d3a); // uniform natural SF turf (ZERO checkerboard!)
    let mulch_col = srgb_hex(0x2d241c);
    let curb_col = srgb_hex(0xa4a096);
    let skirt_col = srgb_hex(0x88847a);
    let paint_w = srgb_hex(0xdcdad2);

    // Helper: fit a clean gently-pitched architectural grade plane (`<= 3.8%`) guaranteed `>= clearance`
    // above sampled terrain points inside `[x0..x1] × [z0..z1]`.
    let fit_grade_plane = |x0: f64, x1: f64, z0: f64, z1: f64, step: f64, clearance: f64| -> Option<(f64, f64, f64, f64, f64)> {
        let cx = 0.5 * (x0 + x1);
        let cz = 0.5 * (z0 + z1);
        let mut pts = Vec::new();
        let mut hmin = f64::INFINITY;
        let mut hmax = f64::NEG_INFINITY;
        let mut x = x0;
        while x <= x1 + 0.01 {
            let mut z = z0;
            while z <= z1 + 0.01 {
                let wp = f.xz(x, z);
                if !(q.is_building)(wp[0], wp[1]) && !(q.is_carriageway)(wp[0], wp[1]) {
                    let hy = (q.surface_at)(wp[0], wp[1]);
                    if hy.is_finite() {
                        hmin = hmin.min(hy);
                        hmax = hmax.max(hy);
                        pts.push((x, z, hy));
                    }
                }
                z += step;
            }
            x += step;
        }
        if pts.is_empty() {
            return None;
        }
        let (gx, gz) = if (hmax - hmin) <= 0.50 {
            (0.0, 0.0)
        } else {
            let n = pts.len() as f64;
            let mx = pts.iter().map(|s| s.0 - cx).sum::<f64>() / n;
            let mz = pts.iter().map(|s| s.1 - cz).sum::<f64>() / n;
            let my = pts.iter().map(|s| s.2).sum::<f64>() / n;
            let (mut sxx, mut szz, mut sxz, mut sxy, mut szy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &(px, pz, hy) in &pts {
                let dx = (px - cx) - mx;
                let dz = (pz - cz) - mz;
                let dy = hy - my;
                sxx += dx * dx;
                szz += dz * dz;
                sxz += dx * dz;
                sxy += dx * dy;
                szy += dz * dy;
            }
            let det = (sxx * szz - sxz * sxz).max(1e-6);
            (
                ((szz * sxy - sxz * szy) / det).clamp(-0.038, 0.038),
                ((sxx * szy - sxz * sxy) / det).clamp(-0.038, 0.038),
            )
        };
        let mut base = f64::NEG_INFINITY;
        for &(px, pz, hy) in &pts {
            base = base.max(hy - (gx * (px - cx) + gz * (pz - cz)));
        }
        Some((cx, cz, base + clearance, gx, gz))
    };

    let push_shrub = |b: &mut Batches, rep: &mut Report, sx: f64, sy: f64, sz: f64, gx: f64, gz: f64, si: usize, salt: u64, scale_mul: f64| {
        let wp = f.xz(sx, sz);
        if (q.is_building)(wp[0], wp[1]) || (q.is_carriageway)(wp[0], wp[1]) {
            return;
        }
        let seed = hash_u32(salt ^ (si as u64).wrapping_mul(1664525));
        let h = (seed as f64) / (u32::MAX as f64);
        let h2 = hash_f64(seed as u64 ^ 0xa5a5_1234);
        let kind = match si % 4 {
            0 => PLANT_HILLSIDE_EVERGREEN,
            1 => PLANT_HILLSIDE_PERENNIAL,
            2 => PLANT_HEDGE_BOXWOOD_SEG,
            _ => if si % 8 == 3 { PLANT_HYDRANGEA_CREAM } else { PLANT_HYDRANGEA_LAVENDER },
        };
        b.plants.push(CorridorPlant {
            kind,
            pos: [wp[0], sy - 0.03, wp[1]],
            yaw: (h * TAU) as f32,
            scale: [
                ((0.68 + 0.28 * h) * scale_mul) as f32,
                ((0.62 + 0.26 * h2) * scale_mul) as f32,
                ((0.68 + 0.28 * h) * scale_mul) as f32,
            ],
            tint: [(0.86 + 0.12 * h) as f32, (0.94 + 0.08 * h2) as f32, (0.84 + 0.10 * h) as f32],
            grad: [gx as f32, gz as f32],
            seed: seed & 255,
            is_hedge: kind == PLANT_HEDGE_BOXWOOD_SEG,
        });
        rep.planter_shrubs += 1;
    };

    // =========================================================================
    // A. WEBSTER TOWER NE CORNER GARDEN + SAFEWAY / WEBSTER PLAZA PARKING LOT
    //    (Real USGS NAIP: `naip_webster_se_courtyard.png`)
    // =========================================================================
    // Fit the NE corner garden (`z < 41.5`) cleanly on its own architectural terrace plane, AND
    // conform the Safeway / Webster Plaza 4K weathered-asphalt commercial parking lot (`z >= 41.5`,
    // `x ∈ [98.0, 137.5]`) smoothly to terrain WITHOUT rejecting internal OSM parking-aisle
    // `is_carriageway` driveways (`546016849`/`546016850`) so ZERO asphalt cells drop out!
    if let Some((cx, cz, base, gx, gz)) = fit_grade_plane(106.0, 137.5, 26.0, 41.5, 2.0, 0.16) {
        let py_g = |lx: f64, lz: f64| base + gx * (lx - cx) + gz * (lz - cz);
        let xs_g = [106.0, 112.0, 118.0, 124.0, 130.0, 132.5, 137.5];
        let zs_g = [26.0, 27.5, 33.0, 38.8, 41.5];
        let nxg = xs_g.len() - 1;
        let nzg = zs_g.len() - 1;
        let mut valid_g = vec![vec![false; nxg]; nzg];
        for iz in 0..nzg {
            for ix in 0..nxg {
                let (x0, x1) = (xs_g[ix], xs_g[ix + 1]);
                let (z0, z1) = (zs_g[iz], zs_g[iz + 1]);
                let ok = [[0.5 * (x0 + x1), 0.5 * (z0 + z1)], [x0, z0], [x1, z0], [x1, z1], [x0, z1]]
                    .iter()
                    .all(|&[px, pz]| {
                        let wp = f.xz(px, pz);
                        !(q.is_building)(wp[0], wp[1]) && !(q.is_carriageway)(wp[0], wp[1])
                    });
                valid_g[iz][ix] = ok;
            }
        }
        for iz in 0..nzg {
            let (z0, z1) = (zs_g[iz], zs_g[iz + 1]);
            let zm = 0.5 * (z0 + z1);
            for ix in 0..nxg {
                if !valid_g[iz][ix] {
                    continue;
                }
                let (x0, x1) = (xs_g[ix], xs_g[ix + 1]);
                let xm = 0.5 * (x0 + x1);
                let (y00, y10, y11, y01) = (py_g(x0, z0), py_g(x1, z0), py_g(x1, z1), py_g(x0, z1));
                let in_garden = (112.0..=132.5).contains(&xm) && (27.5..=38.8).contains(&zm);
                if in_garden {
                    let lift = 0.035;
                    f.add_up_quad(
                        &mut b.courtyard_lawn,
                        None,
                        [x0, y00 + lift, z0],
                        [x1, y10 + lift, z0],
                        [x1, y11 + lift, z1],
                        [x0, y01 + lift, z1],
                        lawn_col,
                    );
                } else {
                    f.add_up_quad(
                        &mut b.courtyard_brick,
                        Some(&mut b.walk_faces),
                        [x0, y00, z0],
                        [x1, y10, z0],
                        [x1, y11, z1],
                        [x0, y01, z1],
                        brick_col,
                    );
                }
                let skirt_bot = |px: f64, pz: f64, yt: f64| {
                    let wp = f.xz(px, pz);
                    (q.surface_at)(wp[0], wp[1]).min(yt) - 0.65
                };
                if iz == 0 || !valid_g[iz - 1][ix] {
                    f.add_sloped_beveled_x_strip(&mut b.sf_sidewalk, x0, x1, z0 - 0.16, z0 + 0.02, z0 - 0.16, z0 + 0.02, skirt_bot(x0, z0, y00), y00 + 0.02, skirt_bot(x1, z0, y10), y10 + 0.02, 0.02, skirt_col, curb_col, false, false, false);
                }
                if iz + 1 == nzg || !valid_g[iz + 1][ix] {
                    f.add_sloped_beveled_x_strip(&mut b.sf_sidewalk, x0, x1, z1 - 0.02, z1 + 0.16, z1 - 0.02, z1 + 0.16, skirt_bot(x0, z1, y01), y01 + 0.02, skirt_bot(x1, z1, y11), y11 + 0.02, 0.02, skirt_col, curb_col, false, false, false);
                }
                if ix == 0 || !valid_g[iz][ix - 1] {
                    f.add_sloped_beveled_z_strip(&mut b.sf_sidewalk, x0 - 0.16, x0 + 0.02, skirt_bot(x0, z0, y00), y00 + 0.02, skirt_bot(x0, z1, y01), y01 + 0.02, z0, z1, 0.02, skirt_col, curb_col, false, false, false);
                }
                if ix + 1 == nxg || !valid_g[iz][ix + 1] {
                    f.add_sloped_beveled_z_strip(&mut b.sf_sidewalk, x1 - 0.02, x1 + 0.16, skirt_bot(x1, z0, y10), y10 + 0.02, skirt_bot(x1, z1, y11), y11 + 0.02, z0, z1, 0.02, skirt_col, curb_col, false, false, false);
                }
            }
        }
        // Corner garden edging curb + dense organic shrub clusters framing Webster Tower's NE garden
        let g_ring = crate::ground_cover::WEBSTER_COURTYARD_LAWN_BEDS_LOCAL[0];
        for i in 0..g_ring.len() {
            let a = g_ring[i];
            let c = g_ring[(i + 1) % g_ring.len()];
            f.add_beam(&mut b.sf_sidewalk, [a[0], py_g(a[0], a[1]) + 0.055, a[1]], [c[0], py_g(c[0], c[1]) + 0.055, c[1]], 0.16, 0.12, curb_col);
        }
        for si in 0..28 {
            let t = si as f64 / 27.0;
            let (sx, sz) = if si < 10 {
                (113.0 + (si as f64) * 2.05, 28.4)
            } else if si < 20 {
                (113.0 + ((si - 10) as f64) * 2.05, 37.8)
            } else {
                (113.0 + if si % 2 == 0 { 0.3 } else { 18.4 }, 29.8 + t * 7.5)
            };
            push_shrub(b, rep, sx, py_g(sx, sz) + 0.04, sz, gx, gz, si, 0x7765_6273, 1.15);
        }
    }

    // Real Safeway / Webster Plaza 4K weathered-asphalt commercial parking lot (`x ∈ [98..137.5]`, `z ∈ [41.5..90.0]`):
    // Conform smoothly to terrain (`+0.14 m` clearance over local hillside) while NEVER rejecting internal
    // parking aisles (`is_carriageway`), so the full 4K weathered asphalt lot renders unbroken like `06c`!
    {
        let xs_p = [98.0, 103.5, 109.0, 114.5, 120.0, 125.5, 131.5, 137.5];
        let zs_p = [41.5, 47.0, 52.5, 58.0, 64.0, 70.0, 76.5, 83.0, 90.0];
        let nxp = xs_p.len();
        let nzp = zs_p.len();
        let mut yg = vec![vec![0.0_f64; nxp]; nzp];
        for iz in 0..nzp {
            for ix in 0..nxp {
                let wp = f.xz(xs_p[ix], zs_p[iz]);
                yg[iz][ix] = (q.surface_at)(wp[0], wp[1]) + 0.14;
            }
        }
        // Smooth vertex heights slightly while guaranteeing every vertex stays `>= ground + 0.13`
        for _ in 0..2 {
            let prev = yg.clone();
            for iz in 1..nzp - 1 {
                for ix in 1..nxp - 1 {
                    let avg = 0.25 * (prev[iz - 1][ix] + prev[iz + 1][ix] + prev[iz][ix - 1] + prev[iz][ix + 1]);
                    yg[iz][ix] = yg[iz][ix].max(avg);
                }
            }
        }
        let lot_y = |lx: f64, lz: f64| -> f64 {
            let mut ix = 0usize;
            while ix + 2 < nxp && lx > xs_p[ix + 1] {
                ix += 1;
            }
            let mut iz = 0usize;
            while iz + 2 < nzp && lz > zs_p[iz + 1] {
                iz += 1;
            }
            let tx = ((lx - xs_p[ix]) / (xs_p[ix + 1] - xs_p[ix]).max(1e-6)).clamp(0.0, 1.0);
            let tz = ((lz - zs_p[iz]) / (zs_p[iz + 1] - zs_p[iz]).max(1e-6)).clamp(0.0, 1.0);
            let y0 = yg[iz][ix] * (1.0 - tx) + yg[iz][ix + 1] * tx;
            let y1 = yg[iz + 1][ix] * (1.0 - tx) + yg[iz + 1][ix + 1] * tx;
            y0 * (1.0 - tz) + y1 * tz
        };
        let mut valid_p = vec![vec![false; nxp - 1]; nzp - 1];
        for iz in 0..nzp - 1 {
            for ix in 0..nxp - 1 {
                let (x0, x1) = (xs_p[ix], xs_p[ix + 1]);
                let (z0, z1) = (zs_p[iz], zs_p[iz + 1]);
                let ok = [[0.5 * (x0 + x1), 0.5 * (z0 + z1)], [x0, z0], [x1, z0], [x1, z1], [x0, z1]]
                    .iter()
                    .all(|&[px, pz]| !(q.is_building)(f.xz(px, pz)[0], f.xz(px, pz)[1]));
                valid_p[iz][ix] = ok;
            }
        }
        for iz in 0..nzp - 1 {
            let (z0, z1) = (zs_p[iz], zs_p[iz + 1]);
            for ix in 0..nxp - 1 {
                if !valid_p[iz][ix] {
                    continue;
                }
                let (x0, x1) = (xs_p[ix], xs_p[ix + 1]);
                let (y00, y10, y11, y01) = (yg[iz][ix], yg[iz][ix + 1], yg[iz + 1][ix + 1], yg[iz + 1][ix]);
                f.add_up_quad(
                    &mut b.parking_asphalt,
                    Some(&mut b.walk_faces),
                    [x0, y00, z0],
                    [x1, y10, z0],
                    [x1, y11, z1],
                    [x0, y01, z1],
                    asph_col,
                );
                let sb = |px: f64, pz: f64, yt: f64| (q.surface_at)(f.xz(px, pz)[0], f.xz(px, pz)[1]).min(yt) - 0.65;
                if iz == 0 || !valid_p[iz - 1][ix] {
                    f.add_sloped_beveled_x_strip(&mut b.sf_sidewalk, x0, x1, z0 - 0.14, z0 + 0.04, z0 - 0.14, z0 + 0.04, sb(x0, z0, y00), y00 + 0.04, sb(x1, z0, y10), y10 + 0.04, 0.02, skirt_col, curb_col, false, false, false);
                }
                if iz + 1 == nzp - 1 || !valid_p[iz + 1][ix] {
                    f.add_sloped_beveled_x_strip(&mut b.sf_sidewalk, x0, x1, z1 - 0.04, z1 + 0.14, z1 - 0.04, z1 + 0.14, sb(x0, z1, y01), y01 + 0.04, sb(x1, z1, y11), y11 + 0.04, 0.02, skirt_col, curb_col, false, false, false);
                }
                if ix == 0 || !valid_p[iz][ix - 1] {
                    f.add_sloped_beveled_z_strip(&mut b.sf_sidewalk, x0 - 0.14, x0 + 0.04, sb(x0, z0, y00), y00 + 0.04, sb(x0, z1, y01), y01 + 0.04, z0, z1, 0.02, skirt_col, curb_col, false, false, false);
                }
                if ix + 1 == nxp - 1 || !valid_p[iz][ix + 1] {
                    let zm = 0.5 * (z0 + z1);
                    if (zm - 56.2).abs() > 3.6 {
                        f.add_sloped_beveled_z_strip(&mut b.sf_sidewalk, x1 - 0.04, x1 + 0.14, sb(x1, z0, y10), y10 + 0.04, sb(x1, z1, y11), y11 + 0.04, z0, z1, 0.02, skirt_col, curb_col, false, false, false);
                    }
                }
            }
        }
        // Crisp white painted parking stalls + concrete wheel stops across Safeway / Webster Plaza lot!
        let mut stall_z = 44.5_f64;
        while stall_z <= 87.5 {
            if (stall_z - 56.2).abs() > 3.6 {
                let p_mid = f.xz(133.5, stall_z);
                if !(q.is_building)(p_mid[0], p_mid[1]) {
                    let y0 = lot_y(131.0, stall_z) + 0.018;
                    let y1 = lot_y(136.2, stall_z) + 0.018;
                    f.add_up_quad(&mut b.parking_paint, None, [131.0, y0, stall_z - 0.06], [136.2, y1, stall_z - 0.06], [136.2, y1, stall_z + 0.06], [131.0, y0, stall_z + 0.06], paint_w);
                    if stall_z + 2.7 <= 88.0 && ((stall_z + 1.35) - 56.2).abs() > 3.2 {
                        let wz = stall_z + 1.35;
                        let wy = lot_y(135.4, wz);
                        f.add_box(&mut b.sf_sidewalk, 135.30, 135.48, wy, wy + 0.13, wz - 0.85, wz + 0.85, curb_col, NO_BOTTOM);
                    }
                }
            }
            stall_z += 2.75;
        }
        // Center double parking bays (`x ∈ [109.0, 121.0]`, `z = 60..88`) + spine stripe + 2 shade-tree islands!
        let mut cz_s = 61.0_f64;
        while cz_s <= 87.5 {
            let y0 = lot_y(109.5, cz_s) + 0.018;
            let y1 = lot_y(120.5, cz_s) + 0.018;
            f.add_up_quad(&mut b.parking_paint, None, [109.5, y0, cz_s - 0.06], [120.5, y1, cz_s - 0.06], [120.5, y1, cz_s + 0.06], [109.5, y0, cz_s + 0.06], paint_w);
            if cz_s + 2.75 <= 87.5 {
                let sz0 = cz_s;
                let sz1 = cz_s + 2.75;
                f.add_up_quad(&mut b.parking_paint, None, [114.92, lot_y(115.0, sz0) + 0.018, sz0], [115.08, lot_y(115.0, sz0) + 0.018, sz0], [115.08, lot_y(115.0, sz1) + 0.018, sz1], [114.92, lot_y(115.0, sz1) + 0.018, sz1], paint_w);
            }
            cz_s += 2.75;
        }
        for (ii, &(ix0, ix1, iz0, iz1)) in [(109.5, 120.5, 44.0, 48.0), (109.5, 120.5, 72.0, 75.5)].iter().enumerate() {
            let (iy00, iy10, iy11, iy01) = (lot_y(ix0, iz0), lot_y(ix1, iz0), lot_y(ix1, iz1), lot_y(ix0, iz1));
            f.add_up_quad(&mut b.planter_soil, None, [ix0 + 0.15, iy00 + 0.15, iz0 + 0.15], [ix1 - 0.15, iy10 + 0.15, iz0 + 0.15], [ix1 - 0.15, iy11 + 0.15, iz1 - 0.15], [ix0 + 0.15, iy01 + 0.15, iz1 - 0.15], mulch_col);
            for (pa, pb) in [([ix0, iz0], [ix1, iz0]), ([ix1, iz0], [ix1, iz1]), ([ix1, iz1], [ix0, iz1]), ([ix0, iz1], [ix0, iz0])] {
                f.add_beam(&mut b.sf_sidewalk, [pa[0], lot_y(pa[0], pa[1]) + 0.09, pa[1]], [pb[0], lot_y(pb[0], pb[1]) + 0.09, pb[1]], 0.18, 0.18, curb_col);
            }
            for k in 0..8 {
                let sx = ix0 + 1.0 + (k as f64) * ((ix1 - ix0 - 2.0) / 7.0);
                let sz = 0.5 * (iz0 + iz1) + if k % 2 == 0 { -0.55 } else { 0.55 };
                push_shrub(b, rep, sx, lot_y(sx, sz) + 0.16, sz, 0.0, 0.0, ii * 16 + k, 0x5745_4250, 1.25);
            }
        }
    }

    // =========================================================================
    // B. SE STEINER & GEARY SURFACE PARKING LOT (`1875 Geary / 1585 Steiner`)
    //    (Real USGS NAIP: `naip_steiner_geary.png` — fixes Image 6!)
    // =========================================================================
    if let Some((cx, cz, base, gx, gz)) = fit_grade_plane(-137.4, -108.6, 24.4, 56.2, 2.0, 0.10) {
        let py = |lx: f64, lz: f64| base + gx * (lx - cx) + gz * (lz - cz);
        let xs = [-137.4, -132.0, -126.0, -120.0, -114.0, -108.6];
        let zs = [24.4, 26.8, 32.0, 38.5, 44.5, 50.5, 56.2];
        let nx = xs.len() - 1;
        let nz = zs.len() - 1;
        for iz in 0..nz {
            let (z0, z1) = (zs[iz], zs[iz + 1]);
            let zm = 0.5 * (z0 + z1);
            for ix in 0..nx {
                let (x0, x1) = (xs[ix], xs[ix + 1]);
                let xm = 0.5 * (x0 + x1);
                let wp = f.xz(xm, zm);
                if (q.is_building)(wp[0], wp[1]) {
                    continue;
                }
                let (y00, y10, y11, y01) = (py(x0, z0), py(x1, z0), py(x1, z1), py(x0, z1));
                if zm < 26.8 {
                    // Slim curbed bark-mulch landscape strip buffering Geary sidewalk from parking lot
                    f.add_up_quad(&mut b.planter_soil, None, [x0, y00 + 0.10, z0], [x1, y10 + 0.10, z0], [x1, y11 + 0.10, z1], [x0, y01 + 0.10, z1], mulch_col);
                } else {
                    f.add_up_quad(&mut b.parking_asphalt, Some(&mut b.walk_faces), [x0, y00, z0], [x1, y10, z0], [x1, y11, z1], [x0, y01, z1], asph_col);
                }
                let sb = |px: f64, pz: f64, yt: f64| (q.surface_at)(f.xz(px, pz)[0], f.xz(px, pz)[1]).min(yt) - 0.65;
                if iz == 0 {
                    f.add_sloped_beveled_x_strip(&mut b.sf_sidewalk, x0, x1, z0 - 0.16, z0 + 0.04, z0 - 0.16, z0 + 0.04, sb(x0, z0, y00), y00 + 0.12, sb(x1, z0, y10), y10 + 0.12, 0.02, skirt_col, curb_col, false, false, false);
                }
                if ix == 0 && (zm < 31.5 || zm > 38.0) {
                    f.add_sloped_beveled_z_strip(&mut b.sf_sidewalk, x0 - 0.16, x0 + 0.04, sb(x0, z0, y00), y00 + 0.10, sb(x0, z1, y01), y01 + 0.10, z0, z1, 0.02, skirt_col, curb_col, false, false, false);
                }
            }
        }
        // Curb separating Geary mulch strip from parking stalls + dense evergreen shrubs
        f.add_beam(&mut b.sf_sidewalk, [-137.2, py(-137.2, 26.8) + 0.08, 26.8], [-112.5, py(-112.5, 26.8) + 0.08, 26.8], 0.18, 0.18, curb_col);
        for k in 0..14 {
            let sx = -136.0 + (k as f64) * 1.85;
            push_shrub(b, rep, sx, py(sx, 25.6) + 0.11, 25.6, gx, gz, k, 0x5345_504b, 1.05);
        }
        // Crisp white perpendicular parking stall stripes & concrete wheel stops (North & South rows!)
        let mut px = -135.2_f64;
        while px <= -113.5 {
            // North row (`z ∈ [27.0, 32.0]`)
            let y0 = py(px, 27.0) + 0.012;
            let y1 = py(px, 32.0) + 0.012;
            f.add_up_quad(&mut b.parking_paint, None, [px - 0.06, y0, 27.0], [px + 0.06, y0, 27.0], [px + 0.06, y1, 32.0], [px - 0.06, y1, 32.0], paint_w);
            // South row (`z ∈ [39.0, 44.2]`)
            let ys0 = py(px, 39.0) + 0.012;
            let ys1 = py(px, 44.2) + 0.012;
            f.add_up_quad(&mut b.parking_paint, None, [px - 0.06, ys0, 39.0], [px + 0.06, ys0, 39.0], [px + 0.06, ys1, 44.2], [px - 0.06, ys1, 44.2], paint_w);
            if px + 2.7 <= -113.0 {
                let wx = px + 1.35;
                let wn = py(wx, 27.7);
                f.add_box(&mut b.sf_sidewalk, wx - 0.85, wx + 0.85, wn, wn + 0.13, 27.62, 27.80, curb_col, NO_BOTTOM);
                let ws = py(wx, 43.4);
                f.add_box(&mut b.sf_sidewalk, wx - 0.85, wx + 0.85, ws, ws + 0.13, 43.32, 43.50, curb_col, NO_BOTTOM);
            }
            px += 2.70;
        }
    }

    // =========================================================================
    // C. SW STEINER & GEARY — RAYMOND KIMBELL PLAYGROUND (Real USGS NAIP: `naip_steiner_geary.png`)
    //    Flush perimeter concrete park curbs/apron, curved paths (`494952601`), circular rubber
    //    playground plaza, lush continuous `--clump-sward` lawn, dense border shrubs & park fence!
    // =========================================================================
    let sample_g = |lx: f64, lz: f64| -> f64 {
        let wp = f.xz(lx, lz);
        (q.surface_at)(wp[0], wp[1])
    };
    // 1. Continuous flush broom-concrete perimeter park aprons along Geary (`z = 21.8..27.0`) and
    //    Steiner (`x = -157.5..-154.5`) using shared corner station heights (ZERO stair-steps, ZERO gap!).
    let mut kx = -202.0_f64;
    let g_h = |lx: f64, lz: f64| sample_g(lx, lz) + 0.06;
    while kx < -154.6 {
        let kx1 = (kx + 2.5).min(-154.5);
        let (y00, y10, y11, y01) = (g_h(kx, 21.8), g_h(kx1, 21.8), g_h(kx1, 27.0), g_h(kx, 27.0));
        let y_mid = g_h(0.5 * (kx + kx1), 24.4);
        let dh = (y_mid - 0.25 * (y00 + y10 + y11 + y01)).max(0.0);
        f.add_up_quad(&mut b.sf_sidewalk, Some(&mut b.walk_faces), [kx, y00 + dh, 21.8], [kx1, y10 + dh, 21.8], [kx1, y11 + dh, 27.0], [kx, y01 + dh, 27.0], walk_col);
        f.add_sloped_beveled_x_strip(&mut b.sf_sidewalk, kx, kx1, 26.86, 27.14, 26.86, 27.14, y01 - 0.65, y01 + dh + 0.05, y11 - 0.65, y11 + dh + 0.05, 0.02, skirt_col, curb_col, false, false, false);
        kx = kx1;
    }
    let mut kz = 27.0_f64;
    while kz < 74.0 {
        let kz1 = (kz + 2.5).min(74.0);
        let (y00, y10, y11, y01) = (g_h(-157.5, kz), g_h(-154.5, kz), g_h(-154.5, kz1), g_h(-157.5, kz1));
        let y_mid = g_h(-156.0, 0.5 * (kz + kz1));
        let dh = (y_mid - 0.25 * (y00 + y10 + y11 + y01)).max(0.0);
        f.add_up_quad(&mut b.sf_sidewalk, Some(&mut b.walk_faces), [-157.5, y00 + dh, kz], [-154.5, y10 + dh, kz], [-154.5, y11 + dh, kz1], [-157.5, y01 + dh, kz1], walk_col);
        f.add_sloped_beveled_z_strip(&mut b.sf_sidewalk, -157.64, -157.36, y00 - 0.65, y00 + dh + 0.05, y01 - 0.65, y01 + dh + 0.05, kz, kz1, 0.02, skirt_col, curb_col, false, false, false);
        kz = kz1;
    }

    // 2. Smoothly terrain-conformed curved broom-concrete park pathways (`1.0 m` step, ridge-guarded
    //    so grass mounds NEVER clip through!) connecting Steiner & Geary cleanly to the circular plaza rim.
    let (pcx, pcz, prad) = (-176.5_f64, 54.0_f64, 10.5_f64);
    let path_chains: [&[[f64; 2]]; 3] = [
        // East entrance path from Steiner/Geary corner cleanly to East rim of circular plaza (`-166.1, 53.5`)
        &[[-156.8, 26.8], [-162.0, 31.5], [-166.2, 39.0], [-166.1, 46.5], [-166.1, 53.5]],
        // South path leaving circular plaza South rim (`-171.0, 62.9`) to athletic field gate (`-174.6, 74.0`)
        &[[-171.0, 62.9], [-172.6, 68.2], [-174.6, 74.0]],
        // North-West park promenade from plaza North rim (`-179.0, 43.8`) toward Geary West (`-196.0, 27.0`)
        &[[-179.0, 43.8], [-184.5, 37.5], [-190.5, 32.0], [-196.0, 26.8]],
    ];
    let path_half_w = 1.35_f64;
    for chain in path_chains {
        for seg in chain.windows(2) {
            let (a, c) = (seg[0], seg[1]);
            let dx = c[0] - a[0];
            let dz = c[1] - a[1];
            let len = dx.hypot(dz).max(1e-3);
            let nx = -dz / len;
            let nz = dx / len;
            let steps = (len / 1.0).ceil().max(1.0) as usize;
            for s in 0..steps {
                let t0 = s as f64 / steps as f64;
                let t1 = (s + 1) as f64 / steps as f64;
                let p0 = [a[0] + dx * t0, a[1] + dz * t0];
                let p1 = [a[0] + dx * t1, a[1] + dz * t1];
                let q0 = [p0[0] - nx * path_half_w, p0[1] - nz * path_half_w];
                let q1 = [p0[0] + nx * path_half_w, p0[1] + nz * path_half_w];
                let q2 = [p1[0] + nx * path_half_w, p1[1] + nz * path_half_w];
                let q3 = [p1[0] - nx * path_half_w, p1[1] - nz * path_half_w];
                let lift = 0.14;
                let y0 = sample_g(q0[0], q0[1]).max(sample_g(p0[0], p0[1])) + lift;
                let y1 = sample_g(q1[0], q1[1]).max(sample_g(p0[0], p0[1])) + lift;
                let y2 = sample_g(q2[0], q2[1]).max(sample_g(p1[0], p1[1])) + lift;
                let y3 = sample_g(q3[0], q3[1]).max(sample_g(p1[0], p1[1])) + lift;
                f.add_up_quad(
                    &mut b.sf_sidewalk,
                    Some(&mut b.walk_faces),
                    [q0[0], y0, q0[1]],
                    [q1[0], y1, q1[1]],
                    [q2[0], y2, q2[1]],
                    [q3[0], y3, q3[1]],
                    walk_col,
                );
                // Flush buried curb bevels along both path edges so path never floats above sloping lawn
                f.add_beam(&mut b.sf_sidewalk, [q0[0], y0 - 0.08, q0[1]], [q3[0], y3 - 0.08, q3[1]], 0.14, 0.22, curb_col);
                f.add_beam(&mut b.sf_sidewalk, [q1[0], y1 - 0.08, q1[1]], [q2[0], y2 - 0.08, q2[1]], 0.14, 0.22, curb_col);
            }
        }
    }

    // 3. Circular children's playground plaza (`cx = -176.5, cz = 54.0, R = 10.5 m`, `naip_steiner_geary.png`):
    //    Poured EPDM safety rubber surfacing (warm terracotta-tan outer ring + slate-blue inner play zone,
    //    using fine granular rubber texture instead of sidewalk concrete slabs!), concrete ring curb, and
    //    4 timber/steel park benches around the rim!
    let mut play_y = sample_g(pcx, pcz) + 0.16;
    for i in 0..16 {
        let a = TAU * i as f64 / 16.0;
        play_y = play_y.max(sample_g(pcx + prad * a.cos(), pcz + prad * a.sin()) + 0.16);
    }
    let play_outer = srgb_hex(0xa87654); // poured terracotta-tan EPDM safety rubber
    let play_inner = srgb_hex(0x4e6678); // poured slate-blue inner play mat
    let play_segs = 28usize;
    let r_inner = 5.4_f64;
    for i in 0..play_segs {
        let a0 = TAU * i as f64 / play_segs as f64;
        let a1 = TAU * (i + 1) as f64 / play_segs as f64;
        let o0 = [pcx + prad * a0.cos(), pcz + prad * a0.sin()];
        let o1 = [pcx + prad * a1.cos(), pcz + prad * a1.sin()];
        let i0 = [pcx + r_inner * a0.cos(), pcz + r_inner * a0.sin()];
        let i1 = [pcx + r_inner * a1.cos(), pcz + r_inner * a1.sin()];
        // Inner slate-blue EPDM play mat
        f.add_up_quad(&mut b.parking_asphalt, Some(&mut b.walk_faces), [pcx, play_y + 0.008, pcz], [i0[0], play_y + 0.008, i0[1]], [i1[0], play_y + 0.008, i1[1]], [pcx, play_y + 0.008, pcz], play_inner);
        // Outer terracotta-tan EPDM rubber ring
        f.add_up_quad(&mut b.parking_asphalt, Some(&mut b.walk_faces), [i0[0], play_y, i0[1]], [o0[0], play_y, o0[1]], [o1[0], play_y, o1[1]], [i1[0], play_y, i1[1]], play_outer);
        // Concrete ring coping & buried skirt so circular plaza sits grounded on sloping park lawn
        f.add_beam(&mut b.sf_sidewalk, [o0[0], play_y - 0.12, o0[1]], [o1[0], play_y - 0.12, o1[1]], 0.26, 0.42, curb_col);
    }
    // 4 park benches seated around the circular playground curb
    let wood_bench = srgb_hex(0x7c5334);
    for &ang in &[0.55_f64, 2.35, 3.85, 5.40] {
        let bx = pcx + (prad - 0.85) * ang.cos();
        let bz = pcz + (prad - 0.85) * ang.sin();
        f.add_box(&mut b.canopy_steel, bx - 0.72, bx + 0.72, play_y, play_y + 0.42, bz - 0.24, bz + 0.24, srgb_hex(0x222628), NO_BOTTOM);
        f.add_box(&mut b.courtyard_brick, bx - 0.82, bx + 0.82, play_y + 0.40, play_y + 0.48, bz - 0.28, bz + 0.28, wood_bench, ALL);
    }

    // 4. Black park perimeter fence along the south athletic field edge (`z = 74.2 m`) + lush border shrubs
    let fence_col = srgb_hex(0x222628);
    let mut fx = -202.0_f64;
    while fx < -157.5 {
        let fx1 = (fx + 3.0).min(-157.5);
        let y0 = sample_g(fx, 74.2);
        let y1 = sample_g(fx1, 74.2);
        f.add_beam(&mut b.canopy_steel, [fx, y0 + 1.35, 74.2], [fx1, y1 + 1.35, 74.2], 0.05, 0.05, fence_col);
        f.add_beam(&mut b.canopy_steel, [fx, y0 + 0.12, 74.2], [fx1, y1 + 0.12, 74.2], 0.05, 0.05, fence_col);
        f.add_box(&mut b.canopy_steel, fx - 0.03, fx + 0.03, y0, y0 + 1.40, 74.17, 74.23, fence_col, NO_BOTTOM);
        fx = fx1;
    }
    // Dense park border shrubs along Geary (`z = 28.2`) & Steiner (`x = -158.8`) park margins
    for si in 0..36 {
        let (sx, sz) = if si < 18 {
            (-200.0 + (si as f64) * 2.35, 28.2 + if si % 2 == 0 { 0.4 } else { 1.4 })
        } else {
            (-158.8 - if si % 2 == 0 { 0.4 } else { 1.5 }, 30.0 + ((si - 18) as f64) * 2.45)
        };
        push_shrub(b, rep, sx, sample_g(sx, sz) + 0.02, sz, 0.0, 0.0, si, 0x4b49_4d42, 1.30);
    }
}

fn build_corridor_heroes_and_lights(
    f: &LocalFrame,
    p: &BridgeProfile,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    // 1. Backlit NextMuni vertical transit totems (2 on Fillmore Bridge under blue glass canopies,
    //    2 flanking native `eo-props` Muni 38/38R NW & SE Geary shelters).
    for &(side, outer_x) in &[(-1.0_f64, p.west_outer_x), (1.0_f64, p.east_outer_x)] {
        let inward = -side;
        let totem_x = outer_x + inward * 0.85; // West -11.70, East +10.70 (clear of columns & benches)
        let totem_z = -8.2;
        add_nextmuni_totem(f, b, rep, totem_x, p.deck_y_side(side, totem_z), totem_z);
    }
    for &(tx, tz) in &[(-23.5_f64, -23.2_f64), (52.5_f64, 23.2_f64)] {
        let tp = f.xz(tx, tz);
        if !(q.is_carriageway)(tp[0], tp[1]) && !(q.is_building)(tp[0], tp[1]) && !(q.is_ramp)(tp[0], tp[1]) {
            add_nextmuni_totem(f, b, rep, tx, (q.surface_at)(tp[0], tp[1]), tz);
        }
    }

    // 2. L5 Warm 2700K architectural & cultural landmark practical lights:
    //    - SW Corner: The Fillmore Auditorium angled marquee (`1805 Geary`)
    //    - NE Corner: AMC Kabuki 8 red `amc` facade sign & main entrance wash (`1881 Post`)
    //    - NE East: 4 Japantown / Kinokuniya plaza pedestrian lanterns (`1581 Webster`)
    let landmark_washes: [(f64, f64, f64, [f32; 3], f32, f32); 3] = [
        (-11.5, 24.4, 4.4, [1.0, 0.78, 0.48], 420.0, 14.0),  // The Fillmore marquee warm 2700K wash
        (15.0, -24.4, 6.0, [1.0, 0.36, 0.26], 340.0, 13.0),  // AMC Kabuki red `amc` illuminated sign glow
        (28.0, -24.4, 4.2, [1.0, 0.78, 0.48], 290.0, 12.0),  // AMC Kabuki warm 2700K entrance soffit spill
    ];
    for &(lx, lz, lift_h, col, intensity, range_m) in &landmark_washes {
        let wp = f.xz(lx, lz);
        let gy = (q.surface_at)(wp[0], wp[1]);
        b.lights.push(LandmarkLight {
            meshed_lens: false,
            covered_road: false,
            pos: f.pt(lx, gy + lift_h, lz),
            base: f.pt(lx, gy, lz),
            colour_linear: col,
            intensity,
            range_m,
            decay: 2.0,
            angle: 1.35,
            penumbra: 0.60,
            source_lift_m: 0.0,
        });
        rep.l5_lights += 1;
    }

    for &jx in &[76.0_f64, 92.0, 108.0, 124.0] {
        let jz = -24.2;
        let jp = f.xz(jx, jz);
        if !(q.is_carriageway)(jp[0], jp[1]) && !(q.is_building)(jp[0], jp[1]) && !(q.is_ramp)(jp[0], jp[1]) {
            add_japantown_lantern(f, b, rep, jx, (q.surface_at)(jp[0], jp[1]), jz);
        }
    }

    // 3. NW Curved Red-Brick Bus-Bulb Paver Border (Photo 05)
    build_nw_bus_bulb_brick_border(f, q, b);

    // 4. SW Steiner 31-Dock Bay Wheels Station (`-150.55, +38.81`, Raymond Kimbell Playground)
    build_sw_steiner_baywheels_station(f, q, b, rep);

    // 5. Webster Tower & Terrace SE Landscaped Courtyard (Red-Brick Plaza `:brick` + `:grass` Turf Lawn)
    build_webster_tower_se_courtyard(f, q, b, rep);
}

// ---------------------------------------------------------------------------
// Entry points & build-once SHA-256 atomic disk cache
// ---------------------------------------------------------------------------

/// Build all Fillmore-Geary 1:1 architectural detail meshes, walkable bridge decks,
/// barrier faces, GPU-instanced planter shrubs, and practical lights.
/// Returns empty when `--no-fillmore-geary-detail` is set.
pub fn build(ca: &CaStandards, q: &StreetQuery<'_>) -> Result<FillmoreGearyDetail> {
    if !enabled() {
        return Ok(FillmoreGearyDetail::default());
    }
    let t0 = Instant::now();
    let std = FillmoreStandards::load(ca)?;
    let (frame, span_m) = LocalFrame::fillmore_geary();
    let profile = BridgeProfile::compute(&frame, span_m, &std, q);

    let mut batches = Batches::new();
    let mut report = Report::default();

    build_bridge_fascia_and_manholes(&frame, &profile, &std, &mut batches, &mut report);
    build_fascia_lettering(&frame, &profile, &mut batches, &mut report);
    build_blue_glass_canopies(&frame, &profile, &mut batches, &mut report);
    build_underpass_soffit_luminaires(&frame, &profile, q, &mut batches, &mut report);
    build_center_median_and_cobra_lamps(&frame, &profile, &std, q, &mut batches, &mut report);
    build_retaining_wall_details(&frame, &profile, &std, q, &mut batches, &mut report);
    build_corridor_heroes_and_lights(&frame, &profile, q, &mut batches, &mut report);

    let walk_faces = std::mem::take(&mut batches.walk_faces);
    let barrier_faces = std::mem::take(&mut batches.barrier_faces);
    let plants = std::mem::take(&mut batches.plants);
    let lights = std::mem::take(&mut batches.lights);
    let structures = batches.into_structures();

    report.triangles = structures.iter().map(|s| s.mesh.triangles()).sum();
    report.lights = lights.len();
    report.ms = t0.elapsed().as_secs_f64() * 1e3;

    Ok(FillmoreGearyDetail {
        structures,
        lights,
        walk_faces,
        barrier_faces,
        plants,
        report,
    })
}

fn cache_key(cache_tag: &str) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_MAGIC);
    h.update(CACHE_FORMAT.to_le_bytes());
    h.update(SOURCE_SELF);
    h.update(eo_data::groundscale::scale().to_bits().to_le_bytes());
    h.update(eo_data::groundscale::height_scale().to_bits().to_le_bytes());
    h.update(cache_tag.as_bytes());
    h.finalize()[..12].iter().map(|b| format!("{b:02x}")).collect()
}

fn cache_path(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join(CACHE_DIR).join(format!("{key}.eofg"))
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_opt_str(buf: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            buf.push(1);
            write_str(buf, v);
        }
        None => buf.push(0),
    }
}

fn write_f32_slice(buf: &mut Vec<u8>, v: &[f32]) {
    buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn write_u32_slice(buf: &mut Vec<u8>, v: &[u32]) {
    buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.bytes.len(), "truncated fillmore-geary cache");
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        Ok(String::from_utf8(self.take(len)?.to_vec())?)
    }
    fn opt_string(&mut self) -> Result<Option<String>> {
        Ok(if self.u8()? != 0 { Some(self.string()?) } else { None })
    }
    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        let len = self.u32()? as usize;
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(c.try_into()?));
        }
        Ok(out)
    }
    fn u32_vec(&mut self) -> Result<Vec<u32>> {
        let len = self.u32()? as usize;
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for c in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes(c.try_into()?));
        }
        Ok(out)
    }
}

fn encode_detail(d: &FillmoreGearyDetail) -> Vec<u8> {
    let mut buf = Vec::with_capacity(1024 * 1024);
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&CACHE_FORMAT.to_le_bytes());

    let r = &d.report;
    for &u in &[
        r.bridge_sidewalk_decks,
        r.fascia_letters,
        r.blue_glass_panels,
        r.canopy_columns,
        r.trolley_masts,
        r.soffit_luminaires,
        r.median_cobra_lamps,
        r.street_banners,
        r.retaining_fence_posts,
        r.planter_shrubs,
        r.baywheels_docks,
        r.totems,
        r.l5_lights,
        r.triangles,
        r.lights,
    ] {
        buf.extend_from_slice(&(u as u64).to_le_bytes());
    }

    buf.extend_from_slice(&(d.structures.len() as u32).to_le_bytes());
    for s in &d.structures {
        write_str(&mut buf, &s.name);
        buf.push(u8::from(s.cast));
        buf.push(u8::from(s.footway));
        write_opt_str(&mut buf, s.kit.as_deref());
        buf.extend_from_slice(&s.material.roughness.to_le_bytes());
        buf.extend_from_slice(&s.material.metalness.to_le_bytes());
        write_str(&mut buf, &s.material.env_class);
        write_opt_str(&mut buf, s.material.surface.as_deref());
        write_opt_str(&mut buf, s.material.draw.as_deref());
        buf.push(u8::from(s.material.wire));
        let opts_json = s.material.surface_options.as_ref().map(|v| v.to_string());
        write_opt_str(&mut buf, opts_json.as_deref());

        write_str(&mut buf, &s.mesh.name);
        write_f32_slice(&mut buf, &s.mesh.positions);
        write_f32_slice(&mut buf, &s.mesh.normals);
        write_f32_slice(&mut buf, &s.mesh.colors);
        write_u32_slice(&mut buf, &s.mesh.indices);
        write_u32_slice(&mut buf, &s.mesh.marking_quads);
        write_u32_slice(&mut buf, &s.mesh.pavement_quads);
        write_u32_slice(&mut buf, &s.mesh.lens_quads);
        buf.extend_from_slice(&s.mesh.min_y.to_le_bytes());
        buf.extend_from_slice(&s.mesh.max_y.to_le_bytes());
        let tags = s.mesh.tags.as_deref().unwrap_or_default();
        buf.extend_from_slice(&(tags.len() as u32).to_le_bytes());
        buf.extend(tags.iter().map(|&tag| tag as u8));
    }

    buf.extend_from_slice(&(d.lights.len() as u32).to_le_bytes());
    for l in &d.lights {
        buf.push(u8::from(l.meshed_lens));
        buf.push(u8::from(l.covered_road));
        for &v in &l.pos { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &l.base { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &l.colour_linear { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &[l.intensity, l.range_m, l.decay, l.angle, l.penumbra, l.source_lift_m] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    for faces in [&d.walk_faces, &d.barrier_faces] {
        buf.extend_from_slice(&(faces.len() as u32).to_le_bytes());
        for tri in faces {
            for pt in tri {
                for &v in pt { buf.extend_from_slice(&v.to_le_bytes()); }
            }
        }
    }

    buf.extend_from_slice(&(d.plants.len() as u32).to_le_bytes());
    for pl in &d.plants {
        buf.push(pl.kind);
        buf.push(u8::from(pl.is_hedge));
        buf.extend_from_slice(&pl.seed.to_le_bytes());
        for &v in &pl.pos { buf.extend_from_slice(&v.to_le_bytes()); }
        buf.extend_from_slice(&pl.yaw.to_le_bytes());
        for &v in &pl.scale { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &pl.tint { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &pl.grad { buf.extend_from_slice(&v.to_le_bytes()); }
    }

    let digest = Sha256::digest(&buf);
    buf.extend_from_slice(&digest);
    buf
}

fn decode_detail(bytes: &[u8]) -> Result<FillmoreGearyDetail> {
    ensure!(bytes.len() > 44, "fillmore-geary cache too small");
    let (body, tail) = bytes.split_at(bytes.len() - 32);
    ensure!(Sha256::digest(body).as_slice() == tail, "fillmore-geary cache digest mismatch");
    let mut rd = Reader { bytes: body, pos: 0 };
    ensure!(rd.take(8)? == CACHE_MAGIC, "fillmore-geary cache magic mismatch");
    ensure!(rd.u32()? == CACHE_FORMAT, "fillmore-geary cache format mismatch");

    let mut report = Report {
        bridge_sidewalk_decks: rd.u64()? as usize,
        fascia_letters: rd.u64()? as usize,
        blue_glass_panels: rd.u64()? as usize,
        canopy_columns: rd.u64()? as usize,
        trolley_masts: rd.u64()? as usize,
        soffit_luminaires: rd.u64()? as usize,
        median_cobra_lamps: rd.u64()? as usize,
        street_banners: rd.u64()? as usize,
        retaining_fence_posts: rd.u64()? as usize,
        planter_shrubs: rd.u64()? as usize,
        baywheels_docks: rd.u64()? as usize,
        totems: rd.u64()? as usize,
        l5_lights: rd.u64()? as usize,
        triangles: rd.u64()? as usize,
        lights: rd.u64()? as usize,
        cache_hit: true,
        ms: 0.0,
    };

    let n_struct = rd.u32()? as usize;
    let mut structures = Vec::with_capacity(n_struct);
    for _ in 0..n_struct {
        let name = rd.string()?;
        let cast = rd.u8()? != 0;
        let footway = rd.u8()? != 0;
        let kit = rd.opt_string()?;
        let roughness = rd.f64()?;
        let metalness = rd.f64()?;
        let env_class = rd.string()?;
        let surface = rd.opt_string()?;
        let draw = rd.opt_string()?;
        let wire = rd.u8()? != 0;
        let surface_options = match rd.opt_string()? {
            Some(s) => Some(serde_json::from_str(&s)?),
            None => None,
        };
        let mut mesh = Frozen {
            name: rd.string()?,
            positions: rd.f32_vec()?,
            normals: rd.f32_vec()?,
            colors: rd.f32_vec()?,
            indices: rd.u32_vec()?,
            marking_quads: rd.u32_vec()?,
            pavement_quads: rd.u32_vec()?,
            lens_quads: rd.u32_vec()?,
            axes: None,
            dirs: None,
            radii: None,
            min_y: rd.f64()?,
            max_y: rd.f64()?,
            sky: None,
            tags: None,
        };
        let tags = rd.u32()? as usize;
        ensure!(tags == 0 || tags == mesh.vertices(), "invalid glass tag count");
        if tags != 0 {
            mesh.tags = Some(rd.take(tags)?.iter().map(|&tag| tag as i8).collect());
        }
        structures.push(Structure {
            name,
            cast,
            footway,
            kit,
            material: Material { roughness, metalness, env_class, surface, draw, wire, surface_options },
            mesh,
        });
    }

    let n_lights = rd.u32()? as usize;
    let mut lights = Vec::with_capacity(n_lights);
    for _ in 0..n_lights {
        lights.push(LandmarkLight {
            meshed_lens: rd.u8()? != 0,
            covered_road: rd.u8()? != 0,
            pos: [rd.f64()?, rd.f64()?, rd.f64()?],
            base: [rd.f64()?, rd.f64()?, rd.f64()?],
            colour_linear: [rd.f32()?, rd.f32()?, rd.f32()?],
            intensity: rd.f32()?,
            range_m: rd.f32()?,
            decay: rd.f32()?,
            angle: rd.f32()?,
            penumbra: rd.f32()?,
            source_lift_m: rd.f32()?,
        });
    }

    let read_faces = |rd: &mut Reader<'_>| -> Result<Vec<[[f32; 3]; 3]>> {
        let n = rd.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push([
                [rd.f32()?, rd.f32()?, rd.f32()?],
                [rd.f32()?, rd.f32()?, rd.f32()?],
                [rd.f32()?, rd.f32()?, rd.f32()?],
            ]);
        }
        Ok(out)
    };
    let walk_faces = read_faces(&mut rd)?;
    let barrier_faces = read_faces(&mut rd)?;

    let n_plants = rd.u32()? as usize;
    let mut plants = Vec::with_capacity(n_plants);
    for _ in 0..n_plants {
        let kind = rd.u8()?;
        let is_hedge = rd.u8()? != 0;
        let seed = rd.u32()?;
        let pos = [rd.f64()?, rd.f64()?, rd.f64()?];
        let yaw = rd.f32()?;
        let scale = [rd.f32()?, rd.f32()?, rd.f32()?];
        let tint = [rd.f32()?, rd.f32()?, rd.f32()?];
        let grad = [rd.f32()?, rd.f32()?];
        plants.push(CorridorPlant { kind, pos, yaw, scale, tint, grad, seed, is_hedge });
    }
    ensure!(rd.pos == body.len(), "trailing bytes in fillmore-geary cache");
    report.triangles = structures.iter().map(|s| s.mesh.triangles()).sum();
    report.lights = lights.len();

    Ok(FillmoreGearyDetail { structures, lights, walk_faces, barrier_faces, plants, report })
}

fn write_cache_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("eofg.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
    Ok(())
}

/// Build or load Fillmore-Geary detail from the build-once startup disk cache.
/// On a cache hit, `build_query` is never invoked. `--no-fillmore-geary-detail-cache`
/// bypasses reads and refreshes the cache entry.
pub fn build_cached<'a>(
    ca: &CaStandards,
    cache_dir: Option<&Path>,
    cache_tag: &str,
    build_query: impl FnOnce() -> StreetQuery<'a>,
) -> Result<FillmoreGearyDetail> {
    if !enabled() {
        return Ok(FillmoreGearyDetail::default());
    }
    let t0 = Instant::now();
    let key = cache_key(cache_tag);
    let path = cache_dir.map(|d| cache_path(d, &key));
    if cache_enabled()
        && let Some(p) = path.as_deref()
        && let Ok(bytes) = std::fs::read(p)
        && let Ok(mut cached) = decode_detail(&bytes)
    {
        cached.report.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(cached);
    }
    let q = build_query();
    let mut built = build(ca, &q)?;
    built.report.cache_hit = false;
    built.report.ms = t0.elapsed().as_secs_f64() * 1e3;
    if let Some(p) = path.as_deref() {
        let encoded = encode_detail(&built);
        let _ = write_cache_atomic(p, &encoded);
    }
    Ok(built)
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn synthetic_surface(x: f64, z: f64) -> f64 {
        let (frame, _) = LocalFrame::fillmore_geary();
        let dx = x - frame.ox;
        let dz = z - frame.oz;
        let lx = dx * frame.ux + dz * frame.uz;
        let lz = dx * frame.vx + dz * frame.vz;
        // Depressed Geary trench along |lz| < 12.5 m dropping 5.8 m below upper Fillmore grade (38.0 m).
        if lz.abs() < 12.5 {
            let ramp = (lx.abs() / 90.0).clamp(0.0, 1.0);
            32.2 + 5.8 * ramp * ramp
        } else {
            38.0
        }
    }

    #[test]
    fn fillmore_geary_kill_switch_restores_empty_output() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ca = CaStandards::bundled().expect("bundled CaStandards");
        set_enabled(false);
        let q = StreetQuery {
            surface_at: &synthetic_surface,
            bridge_deck_at: None,
            is_carriageway: &|_, _| false,
            is_building: &|_, _| false,
            is_ramp: &|_, _| false,
            marking_lift: 0.015,
            fillmore_half_width: 3.05,
        };
        let off = build(&ca, &q).expect("build off");
        clear_override();
        assert!(off.structures.is_empty());
        assert!(off.lights.is_empty());
        assert!(off.walk_faces.is_empty());
        assert!(off.barrier_faces.is_empty());
        assert_eq!(off.report.triangles, 0);
    }

    #[test]
    fn fillmore_geary_detail_builds_all_architectural_subsystems_pbr_glass_and_cache() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ca = CaStandards::bundled().expect("bundled CaStandards");
        set_enabled(true);
        let q = StreetQuery {
            surface_at: &synthetic_surface,
            bridge_deck_at: Some(&|x, z| {
                // Synthetic Fillmore Bridge `254466689` roadway height (slight W>E cross-slope at North)
                let (frame, _) = LocalFrame::fillmore_geary();
                let dx = x - frame.ox;
                let dz = z - frame.oz;
                let lx = dx * frame.ux + dz * frame.uz;
                let lz = dx * frame.vx + dz * frame.vz;
                Some(36.85 - 0.026 * lz - 0.012 * lx)
            }),
            is_carriageway: &|_, _| false,
            is_building: &|_, _| false,
            is_ramp: &|_, _| false,
            marking_lift: 0.015,
            fillmore_half_width: 3.05,
        };
        let built = build(&ca, &q).expect("build fillmore-geary detail");
        clear_override();

        let r = &built.report;
        assert_eq!(r.bridge_sidewalk_decks, 2, "must build West & East bridge fascia + walk collision");
        assert_eq!(r.fascia_letters, 16, "must build 8 FILLMORE letters on BOTH West & East fascias");
        assert!(r.blue_glass_panels >= 100, "expected 3-tier laminated blue glass wall + roof panels, got {}", r.blue_glass_panels);
        assert_eq!(r.canopy_columns, 20, "expected 10 smooth navy columns per side");
        assert_eq!(r.trolley_masts, 10, "expected 5 tall overhead trolley/accent masts per side");
        assert_eq!(r.soffit_luminaires, 12, "expected 2 rows x 6 recessed soffit underpass luminaires (L2)");
        assert_eq!(r.median_cobra_lamps, 8, "expected 8 fluted double-arm cobra streetlamps along Geary median (L1)");
        assert_eq!(r.street_banners, 16, "expected twin vertical street banners on every median pole (A3)");
        assert!(r.retaining_fence_posts >= 80, "expected dark-green retaining wall picket fence posts, got {}", r.retaining_fence_posts);
        assert!(r.planter_shrubs >= 100, "expected GPU-instanced evergreen shrubs in 0.5m retaining-wall troughs, got {}", r.planter_shrubs);
        assert_eq!(r.baywheels_docks, 31, "expected 31-dock SW Steiner Bay Wheels station");
        assert_eq!(r.totems, 4, "expected 4 backlit NextMuni totems");
        assert!(r.l5_lights >= 10, "expected L5 warm 2700K marquee/AMC/Japantown/totem/kiosk lights, got {}", r.l5_lights);
        assert!(!built.walk_faces.is_empty(), "bridge sidewalks & Webster courtyard plaza must emit walkable faces");
        assert!(!built.barrier_faces.is_empty(), "bridge knee-walls & retaining fences must emit barrier faces");
        assert_eq!(built.plants.len(), r.planter_shrubs, "plants vector must match planter_shrubs report");

        let covered_lights = built.lights.iter().filter(|l| l.covered_road).count();
        assert_eq!(covered_lights, 12, "all 12 underpass soffit luminaires must set covered_road=true");
        // 12 L2 soffit + 10 L3 canopy + 16 L1 twin cobras + L5 (4 totems + 3 marquee/AMC + 4 Japantown lanterns + 1 Bay Wheels kiosk)
        assert_eq!(built.lights.len(), 12 + 10 + 16 + r.l5_lights);

        // Verify 100% finite positions/unit normals, kit=None, 4K CC0 suffixes, glass-pane + laminated_blue tags,
        // zero duplicate `:plaza` bridge pavers, and `:grass` strictly scoped to Webster Tower SE courtyard!
        let mut glass_count = 0usize;
        let mut has_planting = false;
        let mut has_brick = false;
        let mut has_grass = false;
        let (frame, _) = LocalFrame::fillmore_geary();
        for s in &built.structures {
            assert!(!s.name.contains("bridge-pavers"), "duplicate :plaza bridge pavers must be deleted (owned natively by eo-street)");
            assert!(s.mesh.positions.iter().all(|v| v.is_finite()), "non-finite position in {}", s.name);
            assert!(s.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", s.name);
            for n in s.mesh.normals.chunks_exact(3) {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-3, "non-unit normal ({len}) in {}", s.name);
            }
            for tri in s.mesh.indices.chunks_exact(3) {
                let gp = |idx: u32| -> [f64; 3] {
                    let k = idx as usize * 3;
                    [s.mesh.positions[k] as f64, s.mesh.positions[k + 1] as f64, s.mesh.positions[k + 2] as f64]
                };
                let gn = |idx: u32| -> [f64; 3] {
                    let k = idx as usize * 3;
                    [s.mesh.normals[k] as f64, s.mesh.normals[k + 1] as f64, s.mesh.normals[k + 2] as f64]
                };
                let (pa, pb, pc) = (gp(tri[0]), gp(tri[1]), gp(tri[2]));
                let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                let fnrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                let area2 = (fnrm[0] * fnrm[0] + fnrm[1] * fnrm[1] + fnrm[2] * fnrm[2]).sqrt();
                if area2 > 1e-9 {
                    let (na, nb, nc) = (gn(tri[0]), gn(tri[1]), gn(tri[2]));
                    let an = [na[0] + nb[0] + nc[0], na[1] + nb[1] + nc[1], na[2] + nb[2] + nc[2]];
                    let dot = fnrm[0] * an[0] + fnrm[1] * an[1] + fnrm[2] * an[2];
                    assert!(dot > 0.0, "inverted triangle winding in {} (dot={dot:.6})", s.name);
                }
            }
            assert!(s.kit.is_none(), "vertex-colored structure {} must keep kit=None", s.name);

            if s.name.ends_with(":glass") {
                glass_count += 1;
                assert_eq!(s.material.draw.as_deref(), Some("glass-pane"));
                assert!((0.04..=0.15).contains(&s.material.roughness), "glass roughness out of range in {}", s.name);
                assert_eq!(s.material.metalness, 0.0);
                let opts = s.material.surface_options.as_ref().expect("glass surface_options");
                assert_eq!(opts.get("laminated_blue").and_then(|v| v.as_bool()), Some(true));
                assert!(opts.get("opacity").and_then(|v| v.as_f64()).is_some_and(|o| o > 0.2 && o < 0.8));
                for c in s.mesh.colors.chunks_exact(3) {
                    assert!(c[2] > c[0].max(c[1]) * 1.12, "glass vertex color {:?} in {} fails is_lam_blue", c, s.name);
                }
            } else {
                assert!(!s.name.contains("wall-ivy"), "blocky primitive wall-ivy must not be emitted");
                if s.name.ends_with(":planting") {
                    has_planting = true;
                }
                if s.name.ends_with(":brick") {
                    has_brick = true;
                }
                if s.name.ends_with(":grass") {
                    has_grass = true;
                    // Every `:grass` vertex MUST lie strictly inside Webster Tower SE courtyard (`lx ∈ [106, 134], lz ∈ [26, 52]`),
                    // NEVER on Fillmore Bridge, Geary street/trench, or SE service driveways (`lz >= 56.16`)!
                    for pt in s.mesh.positions.chunks_exact(3) {
                        let dx = pt[0] as f64 - frame.ox;
                        let dz = pt[2] as f64 - frame.oz;
                        let lx = dx * frame.ux + dz * frame.uz;
                        let lz = dx * frame.vx + dz * frame.vz;
                        assert!(
                            lx >= 106.0 && lx <= 134.0 && lz >= 26.0 && lz <= 52.0,
                            ":grass vertex at local ({lx:.1}, {lz:.1}) escaped Webster Tower SE courtyard!"
                        );
                    }
                }
                let ok_suffix = s.name.ends_with(":precast")
                    || s.name.ends_with(":concrete")
                    || s.name.ends_with(":asphalt")
                    || s.name.ends_with(":metal")
                    || s.name.ends_with(":steel")
                    || s.name.ends_with(":metallic")
                    || s.name.ends_with(":planting")
                    || s.name.ends_with(":brick")
                    || s.name.ends_with(":grass")
                    || s.name.ends_with(":stucco");
                assert!(ok_suffix, "structure {} missing 4K CC0 structure_class_for suffix", s.name);
            }
        }
        assert_eq!(glass_count, 2, "expected blue-glass-wall and blue-glass-canopy glass-pane structures");
        assert!(has_planting, "expected :planting retaining-wall trough soil mesh");
        assert!(has_brick, "expected :brick NW bus-bulb & Webster Tower courtyard plaza mesh");
        assert!(has_grass, "expected :grass Webster Tower SE courtyard lawn mesh");

        // Verify exact disk cache round-trip & atomic write/read including GPU-instanced plants.
        let tmp_dir = std::env::temp_dir().join(format!("eo-fillmore-geary-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        set_enabled(true);
        let cold = build_cached(&ca, Some(&tmp_dir), "test-tag", || StreetQuery {
            surface_at: &synthetic_surface,
            bridge_deck_at: None,
            is_carriageway: &|_, _| false,
            is_building: &|_, _| false,
            is_ramp: &|_, _| false,
            marking_lift: 0.015,
            fillmore_half_width: 6.90,
        })
        .expect("cold cached build");
        assert!(!cold.report.cache_hit);

        let warm = build_cached(&ca, Some(&tmp_dir), "test-tag", || {
            panic!("build_query must not execute on cache hit");
        })
        .expect("warm cached load");
        clear_override();
        let _ = std::fs::remove_dir_all(&tmp_dir);

        assert!(warm.report.cache_hit);
        assert_eq!(warm.structures.len(), cold.structures.len());
        let mut tagged_pairs = 0;
        for (source, cached) in cold.structures.iter().zip(&warm.structures) {
            assert_eq!(cached.mesh.tags, source.mesh.tags);
            let Some(tags) = cached.mesh.tags.as_ref() else { continue };
            assert_eq!(cached.material.draw.as_deref(), Some("glass-pane"));
            assert_eq!(cached.material.surface_options.as_ref().unwrap()["slabThicknessM"], 0.022);
            assert_eq!(tags.len(), cached.mesh.vertices());
            assert_eq!(tags.len() % 24, 0);
            for (i, faces) in tags.chunks_exact(24).enumerate() {
                // The first corners on the two outer faces have matching
                // local y and z. Recheck their actual post-cook separation.
                let pos = &cached.mesh.positions[72 * i..];
                let width = ((pos[0] - pos[15]).powi(2) + (pos[2] - pos[17]).powi(2)).sqrt();
                if faces[0] == i8::MAX {
                    assert!((width - 0.022).abs() < 0.0002, "wrong registered slab {width}");
                    assert_eq!(&faces[..8], &[i8::MAX; 8]);
                    assert_eq!(&faces[8..], &[0; 16]);
                    tagged_pairs += 1;
                } else {
                    assert!((width - 0.003).abs() < 0.0002, "unregistered panel {width}");
                    assert_eq!(faces, &[0; 24], "engraving is not a windscreen");
                }
            }
        }
        assert!(tagged_pairs > 0);
        assert_eq!(warm.lights.len(), cold.lights.len());
        assert_eq!(warm.walk_faces.len(), cold.walk_faces.len());
        assert_eq!(warm.barrier_faces.len(), cold.barrier_faces.len());
        assert_eq!(warm.plants.len(), cold.plants.len());
        assert_eq!(warm.report.triangles, cold.report.triangles);

        // Verify LandmarkSet::add_fillmore_geary_detail appends structures, lights, plants & promenade surfaces cleanly.
        let mut set = crate::LandmarkSet::default();
        set_enabled(true);
        let rep = set
            .add_fillmore_geary_detail(&ca, None, "set-test", || StreetQuery {
                surface_at: &synthetic_surface,
                bridge_deck_at: None,
                is_carriageway: &|_, _| false,
                is_building: &|_, _| false,
                is_ramp: &|_, _| false,
                marking_lift: 0.015,
                fillmore_half_width: 6.90,
            })
            .expect("add_fillmore_geary_detail")
            .expect("enabled report");
        clear_override();
        assert_eq!(set.structures.len(), cold.structures.len());
        assert_eq!(set.lights.len(), cold.lights.len());
        assert_eq!(set.fillmore_geary_plants.len(), cold.plants.len());
        assert_eq!(set.promenade_surfaces.len(), 1);
        assert_eq!(set.promenade_surfaces[0].name, "Fillmore Street Bridge");
        assert!(rep.triangles > 5_000 && rep.triangles < 140_000, "unexpected triangle budget: {}", rep.triangles);
        eprintln!(
            "Fillmore-Geary detail stats: {} structures, {} tris, {} lights ({} covered_road, {} L5), {} shrubs, {} baywheels docks, {} walk_faces, {} barrier_faces",
            set.structures.len(),
            rep.triangles,
            set.lights.len(),
            covered_lights,
            rep.l5_lights,
            set.fillmore_geary_plants.len(),
            rep.baywheels_docks,
            set.promenade_surfaces[0].walk.len(),
            set.promenade_surfaces[0].barrier.len(),
        );
    }

    #[test]
    fn geary_median_never_enters_fillmore_bridge_or_climbs_to_deck_and_courtyard_clears_terrain() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ca = CaStandards::bundled().expect("bundled CaStandards");
        let (frame, _) = LocalFrame::fillmore_geary();

        // Adversarial surface: mimics `eo-street` returning the elevated Fillmore Bridge deck
        // (`y = 38.4 m`) across `|lx| < 14.5 m`, plus rolling terrain in Webster Tower SE courtyard.
        let bridge_and_hill_surface = |x: f64, z: f64| -> f64 {
            let dx = x - frame.ox;
            let dz = z - frame.oz;
            let lx = dx * frame.ux + dz * frame.uz;
            let lz = dx * frame.vx + dz * frame.vz;
            if lx.abs() < 14.5 && lz.abs() < 13.5 {
                return 38.4; // elevated Fillmore Bridge deck / apron
            }
            if lz.abs() < 12.5 {
                let ramp = (lx.abs() / 90.0).clamp(0.0, 1.0);
                31.7 + 6.0 * ramp * ramp
            } else if (105.0..=135.0).contains(&lx) && (25.0..=53.0).contains(&lz) {
                // Rolling terrain hillocks inside Webster Tower SE courtyard (`0.42 m` undulation)
                38.0 + 0.21 * ((lx - 106.0) * 0.27).sin() + 0.21 * ((lz - 26.0) * 0.31).cos()
            } else {
                38.0
            }
        };

        set_enabled(true);
        let q = StreetQuery {
            surface_at: &bridge_and_hill_surface,
            bridge_deck_at: Some(&|_, _| Some(38.2)),
            is_carriageway: &|x, z| {
                let dx = x - frame.ox;
                let dz = z - frame.oz;
                let lx = dx * frame.ux + dz * frame.uz;
                let lz = dx * frame.vx + dz * frame.vz;
                // NW Geary WB carriageway (`lz ∈ [-20.1, -14.2]`)
                (-46.0..=-14.0).contains(&lx) && (-20.1..=-14.2).contains(&lz)
            },
            is_building: &|_, _| false,
            is_ramp: &|_, _| false,
            marking_lift: 0.015,
            fillmore_half_width: 6.90,
        };
        let built = build(&ca, &q).expect("build adversarial fillmore-geary detail");
        clear_override();

        assert_eq!(CACHE_FORMAT, 5, "CACHE_FORMAT must be bumped to v5");
        assert!(
            built.report.planter_shrubs >= 400,
            "expected >= 3x denser continuous planter shrubs, got {}",
            built.report.planter_shrubs
        );

        let mut checked_median = 0usize;
        let mut checked_shoulder = 0usize;
        let mut checked_courtyard_grass = 0usize;
        let mut checked_nw_brick = 0usize;

        for s in &built.structures {
            for pt in s.mesh.positions.chunks_exact(3) {
                let wx = pt[0] as f64;
                let wy = pt[1] as f64;
                let wz = pt[2] as f64;
                let dx = wx - frame.ox;
                let dz = wz - frame.oz;
                let lx = dx * frame.ux + dz * frame.uz;
                let lz = dx * frame.vx + dz * frame.vz;

                if s.name.contains("median-concrete") {
                    checked_median += 1;
                    assert!(
                        lx.abs() >= 12.2,
                        "median-concrete vertex at local ({lx:.2}, {lz:.2}) entered widened Fillmore Bridge |lx| < 12.2!"
                    );
                    if lx.abs() < 20.0 {
                        assert!(
                            wy <= 34.5,
                            "median-concrete vertex at lx={lx:.2} climbed to y={wy:.2} > 34.5 m (bridge poke-through!)"
                        );
                    }
                } else if s.name.contains("geary-shoulder") {
                    checked_shoulder += 1;
                    assert!(
                        lx.abs() >= 12.2,
                        "geary-shoulder vertex at local ({lx:.2}, {lz:.2}) entered widened Fillmore Bridge |lx| < 12.2!"
                    );
                    if lx.abs() < 20.0 {
                        assert!(
                            wy <= 34.5,
                            "geary-shoulder vertex at lx={lx:.2} climbed to y={wy:.2} > 34.5 m!"
                        );
                    }
                } else if s.name.contains("webster-courtyard-lawn") {
                    checked_courtyard_grass += 1;
                    let ground_y = bridge_and_hill_surface(wx, wz);
                    assert!(
                        wy >= ground_y + 0.14,
                        "Webster courtyard lawn vertex at ({lx:.1}, {lz:.1}) has y={wy:.3} < ground+0.14 ({:.3}) — Z-fighting risk!",
                        ground_y + 0.14
                    );
                } else if s.name.contains("courtyard-brick") && (-46.0..=-15.0).contains(&lx) {
                    checked_nw_brick += 1;
                    // Flush directly behind probed NW curb (`-20.10`), width `0.58 m` -> `lz ∈ [-21.0, -20.15]`
                    assert!(
                        (-21.1..=-20.10).contains(&lz),
                        "NW bus-bulb brick border vertex at ({lx:.2}, {lz:.2}) drifted away from probed curb (-20.1)!"
                    );
                }
            }
        }
        assert!(checked_median > 0, "expected median-concrete vertices");
        assert!(checked_shoulder > 0, "expected geary-shoulder vertices");
        assert!(checked_courtyard_grass > 0, "expected Webster courtyard lawn vertices");
        assert!(checked_nw_brick > 0, "expected NW bus-bulb brick border vertices");
    }
}
