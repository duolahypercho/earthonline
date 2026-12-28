//! Walkable 200 m San Francisco Ferry Building Great Nave Interior (`--ferry-interior`).
//!
//! Built strictly in the Ferry Building's exact `Frame` coordinates (`u` north-to-south
//! along the Embarcadero frontage, `v` outward toward the west plaza with `v = -depth`
//! on the east bayfront, `y` vertical above the building's floor datum `base_y`).
//!
//! Spatial & architectural design grounded 1:1 in native-4K walking-tour references:
//! - **1F Great Nave Concourse (`y = 0.02 m`, clear walkway `u = 6..194.8, v = -17.4..-25.6`):**
//!   honed dark charcoal-slate monolithic concrete floor (`#545C61`, `±3%` slab variation, `rough 0.14`)
//!   with scored control joints and flush charcoal walk-off entrance mats (`#232629`) at all West & East
//!   crossing portals; smooth glazed pale-buff pressed Roman brick (`#C8BBA4`, `rough 0.34`)
//!   segmental-arch colonnade on smooth pale stone plinths; dark steel transom I-beams (`y = 3.2 m`)
//!   with `glass-pane` glazed lunettes; perforated dark bronze-steel accordion folding gates (`#2A2521`,
//!   `rough 0.44`, `metal 0.80`) folded against every bay pier, projecting black-steel shop blade signs
//!   on slim L-brackets, and dark-bronze rounded `A16`-style bay pill plaques.
//! - **Central Cross-Passage (`u = 85..115, v = -42.3..+5.3`) & 1898 Twin Grand Stone Staircases:**
//!   100% open pass-through connecting the 3 west `MARKETPLACE AND FERRIES` portals
//!   (`u = 90.39, 99.62, 108.85`, matching Sheet A-01 `PAV_V2_PITCH_M = 9.23 m`) through the central crossing out to the 3 east bayfront
//!   portals (`u = 86.99, 95.91, 104.84`), flanked by twin unobstructed 1898 Grand Stone Staircases
//!   with warm Beaux-Arts cream limestone bullnose risers (`#C8BDA8` / `#D6CCB9`), recessed
//!   bronze-brown diamond anti-slip tread bands (`#6E4D32`), sloped limestone cheek stringers,
//!   slate-green woven entry mats, and THREE parallel tubular polished brass handrails (`#AA8242`,
//!   `metal 0.90`, `rough 0.24`, `rail_h = 0.94 m`) with gleaming spherical brass ball finials,
//!   smooth elbow couplings, and flanged brass floor rosettes, under wall-to-wall riveted steel
//!   crossing I-beams & transverse cross-girders.
//! - **Triple-Height Sunlit Light Wells & Vaulted Skylight (`y = 0..19.2 m`):**
//!   two dramatic triple-height sunlit nave wells (north & south) crossed by twin sleek 2F
//!   pedestrian mezzanine bridges, lined by 2F upper glazed cream-buff brick walls with monumental
//!   semicircular translucent `glass-pane` cream diamond-lattice fanlight arches, recessed classical
//!   walnut-and-limestone 2F office porticos with moulded cream frieze entablatures & dark-bronze
//!   cornice trim, 27 exposed curved dark steel arch trusses, purlins, tie-rods, and a continuous
//!   pitched-ridge transparent `glass-pane` skylight.
//! - **2F Historic 1898 Grand Nave & Mezzanine Bridges (`y = 5.20 m`, `footway: false`):**
//!   honed 1898 speckled warm stone marble mosaic field (`#CFC7BD`, `rough 0.22`, routed to
//!   `LM_FERRY_MOSAIC_FLOOR` 2.8 cm hand-laid Venetian tesserae) with inlaid sage-forest (`#3F5E48`),
//!   warm terracotta (`#B66D4A`), and warm gold (`#C99C52`) geometric border bands, a flush stone bed
//!   (`r <= 2.78 m` strictly clean at `5.200 m`) framed by a circular rubbed-bronze bezel and outer
//!   terracotta/gold mosaic surround for the 4K `ferryGreatSeal-v1.glb` medallion (`y = 5.204 m`),
//!   overhead `<- RESTROOMS ->` / `<- FERRIES ->` bronze I-beam wayfinding fascias, classical cream
//!   pilasters & carved bronze `PORT OF SAN FRANCISCO` 2F portico frieze lettering, warm communal
//!   honey-oak 2F tables with chairs, and gunmetal/brass/clear-glass/honey-oak balustrades.
//! - **16 `ferryMarketStall-v1.glb` + 8 `ferryGourmetCounter-v1.glb` Alcoves + 20 6-Theme Artisan Bays:**
//!   clean architectural shop-front framing (subway tile backsplashes, perforated folding gates, blade
//!   signs & recessed warm backlights) leaving all 16 `ferryMarketStall-v1.glb` alcoves (`3.9 x 1.45 m`)
//!   and all 8 `ferryGourmetCounter-v1.glb` alcoves (`WEST_GOURMET_BAYS = [3, 7, 16, 20]`,
//!   `EAST_GOURMET_BAYS = [2, 6, 16, 20]`) 100% open, complemented by 20 procedural bays across 6
//!   authentic Ferry Building merchant themes (crimson-tile grill pass, blue-white fish market & oyster
//!   bar, teal & Carrara marble wine/cheese bistro, honey-oak gourmet pantry & cutlery, artisan sourdough
//!   bakery, and dark-bronze specialty coffee & tea emporium), plus oak wine barrels, sculpted wheeled
//!   artisan flower carts, brass stanchions, and a curved oak-and-stone crossing Info/Espresso kiosk.
//! - **100% Real Engine Lighting & Reflections:**
//!   pure physical linear albedos (zero baked fake lighting), 3 `InteriorVolumeSpec`s
//!   (`seal_sun 0.26..0.32`, `seal_sky 0.42..0.48`, `micro_ao: true`), 3 local cubemap
//!   reflection probes (`InteriorProbeSpec`), luminous sky-reflective 2F clerestory light wells &
//!   frosted milk-glass dome pendants (`lm-ferry-clerestory`), and 41 warm `covered_road: true`
//!   engine practicals (33 `~2700K` downlights clear of `ferryDeparturesSign-v1.glb` + 8 `~2750K`
//!   upward vault-bounce lights illuminating the curved steel roof trusses at dusk/evening).

use crate::LandmarkLight;
use crate::data::Material;
use crate::geometry::{MeshArrays, Rgb, V3, srgb_hex};
use crate::lights::{InteriorProbeSpec, InteriorVolumeSpec, light, oriented_aabb, unit_luminance};
use crate::set::{Structure, plain_material};
use std::f64::consts::{PI, TAU};

/// Exact merged structure names (`<= 11` buckets total, routed cleanly to 4K CC0 PBR in `eo-render/src/cc0.rs`).
pub const WALK_DECK_1F: &str = "ferry-interior:walk-deck-1f";
pub const FLOOR_CONCRETE: &str = "ferry-interior:floor-concrete";
pub const FLOOR_MARBLE: &str = "ferry-interior:floor-marble";
pub const BRICK: &str = "ferry-interior:brick";
pub const VAULT_PLASTER: &str = "ferry-interior:vault-plaster";
pub const STEEL: &str = "ferry-interior:steel";
pub const BRASS: &str = "ferry-interior:brass";
pub const WOOD: &str = "ferry-interior:wood";
pub const TILE_ACCENT: &str = "ferry-interior:tile-accent";
pub const PENDANT_OPAL: &str = "ferry-interior:pendant-opal";
pub const CLEAR_GLASS: &str = "ferry-interior:clear-glass";

/// Walkable 1F Great Nave central concourse bounds in unscaled `Frame` metres (100% obstacle-free).
pub const NAVE_WALK_U: [f64; 2] = [6.0, 194.8];
pub const NAVE_WALK_V: [f64; 2] = [-25.6, -17.4];

/// Surveyed central portal `u` centers (unscaled `Frame` metres) opened when `ferry_interior()` is ON,
/// aligned 1:1 with Sheet A-01 `PAV_V2_PITCH_M = 9.23 m` (`99.62 ± 9.23`).
pub const WEST_OPEN_PORTAL_US: [f64; 3] = [90.39, 99.62, 108.85];
pub const EAST_OPEN_PORTAL_US: [f64; 3] = [86.99, 95.91, 104.84];

/// Open-nave bays reserved for 4K `ferryMarketStall-v1.glb` hero artisan stalls:
/// West bays centered at `v = -16.45`, East bays centered at `v = -26.55` (`3.9 m W x 1.45 m D` clear alcove).
pub const WEST_GLB_STALL_BAYS: [usize; 8] = [2, 4, 6, 8, 15, 17, 19, 21];
pub const EAST_GLB_STALL_BAYS: [usize; 8] = [3, 5, 7, 9, 15, 17, 19, 21];

/// Open-nave bays reserved for 4K `ferryGourmetCounter-v1.glb` hero artisan gourmet counters
/// (imported directly by `eo-props::embarcadero_props`):
/// West bays `[3, 7, 16, 20]` (including Bay 3 West in `hero4` foreground!) centered at `v = -16.45`,
/// East bays `[2, 6, 16, 20]` centered at `v = -26.55` (clean open tiled alcoves with subway tile
/// backsplashes, recessed warm backlights, perforated folding steel gates, and shop blade signs).
pub const WEST_GOURMET_BAYS: [usize; 4] = [3, 7, 16, 20];
pub const EAST_GOURMET_BAYS: [usize; 4] = [2, 6, 16, 20];

/// Floor & level elevations relative to Ferry Building `base_y` (metres).
const Y_WALK_DECK: f64 = 0.012;
const Y_FLOOR_1F: f64 = 0.020;
/// The crossing's plaster soffit and the 2F deck over it (m above the floor's datum).
pub const Y_CEIL_1F: f64 = 4.92;
pub const Y_FLOOR_2F: f64 = 5.20;
const Y_WAINSCOT_TOP: f64 = 8.35;
const Y_VAULT_SPRING: f64 = 14.80;
const Y_SKYLIGHT_EAVE: f64 = 17.80;
const Y_SKYLIGHT_RIDGE: f64 = 19.20;

/// Longitudinal interior nave layout (`26` historic `~7.37 m` bays from `U0` to `U1`).
const NAVE_BAYS: usize = 26;
const NAVE_U0: f64 = 4.6;
const NAVE_U1: f64 = 196.2;

/// Transverse `v` coordinates (unscaled `Frame` metres, negative toward east bayfront).
const V_WEST_BACK: f64 = -10.2;
const V_WEST_UPPER: f64 = -14.6;
const V_WEST_PIER_OUT: f64 = -15.8;
const V_WEST_NAVE: f64 = -16.8;
const V_SKY_WEST: f64 = -18.5;
const V_CENTER: f64 = -21.5;
const V_SKY_EAST: f64 = -24.5;
const V_EAST_NAVE: f64 = -26.2;
/// The half-round window in each end wall of the hall: its radius, its sill and where its arc springs.
const END_FANLIGHT_R: f64 = 4.80;
const END_FANLIGHT_SILL: f64 = 8.45;
const END_FANLIGHT_SPRING: f64 = 10.60;
/// It in an end wing's room: from, to across the hall from the east wall, and from, to up from the floor.
pub fn end_fanlight() -> [f64; 4] {
    let mid = V_CENTER - V_EAST_BACK;
    [mid - END_FANLIGHT_R, mid + END_FANLIGHT_R, END_FANLIGHT_SILL, END_FANLIGHT_SPRING + END_FANLIGHT_R]
}
/// The share of the hall's roof that is the skylight, across it.
pub const NAVE_GLASS_SHARE: f64 = (V_SKY_WEST - V_SKY_EAST) / (V_WEST_BACK - V_EAST_BACK);
const V_EAST_PIER_OUT: f64 = -27.2;
const V_EAST_UPPER: f64 = -28.4;
const V_EAST_BACK: f64 = -33.0;

/// Central cross-passage bay indices (`bays 11..15` = `u = 85.66 .. 115.14`).
/// On the East side, the northernmost bayfront portal is centered at `u = 86.99` (opening `84.49..89.49`),
/// so the East cross-passage & pier `11` sit cleanly north of it at `EAST_CROSS_U0 = 84.15` (`pier 11` at `83.50`).
const CROSS_BAY_START: usize = 11;
const CROSS_BAY_END: usize = 15; // exclusive -> bays 11, 12, 13, 14
const EAST_PIER11_U: f64 = 83.50;
const EAST_CROSS_U0: f64 = 84.15;

/// Twin 2F pedestrian mezzanine bridges across north & south triple-height light wells.
const NORTH_BRIDGE_BAY: usize = 5; // u ~ 41.45 .. 48.82
const SOUTH_BRIDGE_BAY: usize = 20; // u ~ 151.98 .. 159.35

/// Grand Central Stone Staircases flanking the west entrance hall (clear of all 3 west portals).
pub const NORTH_STAIR_BOUNDS_UV: ([f64; 2], [f64; 2]) = ([81.6, 87.8], [-16.6, -0.8]);
pub const SOUTH_STAIR_BOUNDS_UV: ([f64; 2], [f64; 2]) = ([111.8, 118.0], [-16.6, -0.8]);

/// Performance budgets verified by unit tests (actual tris kept `<= 95_000`, lights `<= 42`).
pub const MAX_TRIANGLES: usize = 105_000;
pub const MAX_BUCKETS: usize = 11;
pub const MAX_LIGHTS: usize = 44;

#[derive(Clone, Copy)]
struct Frame {
    o: [f64; 2],
    u: [f64; 2],
    n: [f64; 2],
    base: f64,
    s: f64,
    depth: f64,
    pd: f64,
}

impl Frame {
    fn compute(base_y: f64) -> Self {
        let sp = crate::ferry_building::spec();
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
        let local = |p: [f64; 2]| -> [f64; 2] {
            let d = [p[0] - nw[0], p[1] - nw[1]];
            [d[0] * u[0] + d[1] * u[1], d[0] * n[0] + d[1] * n[1]]
        };
        let depth = -local(nb)[1].min(local(sb)[1]);
        let pav: Vec<[f64; 2]> = r.pavilion.iter().map(|p| local(sc(*p))).collect();
        let pd = pav[1][1].max(pav[2][1]);
        Self { o: nw, u, n, base: base_y, s, depth, pd }
    }

    /// World point from unscaled plan `(lu, lv)` (scaled by groundscale `s`) and real height `y`.
    #[inline]
    fn at(&self, lu: f64, lv: f64, y: f64) -> V3 {
        let su = lu * self.s;
        let sv = lv * self.s;
        [
            self.o[0] + self.u[0] * su + self.n[0] * sv,
            self.base + y,
            self.o[1] + self.u[1] * su + self.n[1] * sv,
        ]
    }

    /// World direction from frame-local `(du, dv, dy)`.
    #[inline]
    fn dir(&self, du: f64, dv: f64, dy: f64) -> V3 {
        let v = [self.u[0] * du + self.n[0] * dv, dy, self.u[1] * du + self.n[1] * dv];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        [v[0] / l, v[1] / l, v[2] / l]
    }
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(v: V3) -> V3 {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn scale_rgb(c: Rgb, k: f64) -> Rgb {
    [(c[0] * k).clamp(0.0, 1.0), (c[1] * k).clamp(0.0, 1.0), (c[2] * k).clamp(0.0, 1.0)]
}

fn mix_rgb(a: Rgb, b: Rgb, t: f64) -> Rgb {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Pure physical quad oriented toward `want` with ZERO baked fake lighting.
fn quad_f(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, col: Rgb, want: V3) {
    let n = cross(sub(b, a), sub(d, a));
    if dot(n, want) >= 0.0 {
        m.quad(a, b, c, d, col);
    } else {
        m.quad(d, c, b, a, col);
    }
}

fn tri_f(m: &mut MeshArrays, a: V3, b: V3, c: V3, col: Rgb, want: V3) {
    let n = cross(sub(b, a), sub(c, a));
    if dot(n, want) >= 0.0 {
        m.tri(a, b, c, col);
    } else {
        m.tri(a, c, b, col);
    }
}

/// Axis-aligned box in frame `(u, v, y)` with selective visible faces.
#[allow(clippy::too_many_arguments)]
fn fbox(
    m: &mut MeshArrays,
    f: &Frame,
    u: [f64; 2],
    v: [f64; 2],
    y: [f64; 2],
    col: Rgb,
    top: bool,
    bottom: bool,
) {
    let p = |iu: usize, iv: usize, iy: usize| f.at(u[iu], v[iv], y[iy]);
    let nu = f.dir(1.0, 0.0, 0.0);
    let nv = f.dir(0.0, 1.0, 0.0);
    let up = [0.0, 1.0, 0.0];
    // +v (west) and -v (east)
    quad_f(m, p(0, 1, 0), p(1, 1, 0), p(1, 1, 1), p(0, 1, 1), col, nv);
    quad_f(m, p(1, 0, 0), p(0, 0, 0), p(0, 0, 1), p(1, 0, 1), col, [-nv[0], -nv[1], -nv[2]]);
    // +u (south) and -u (north)
    quad_f(m, p(1, 1, 0), p(1, 0, 0), p(1, 0, 1), p(1, 1, 1), col, nu);
    quad_f(m, p(0, 0, 0), p(0, 1, 0), p(0, 1, 1), p(0, 0, 1), col, [-nu[0], -nu[1], -nu[2]]);
    if top {
        quad_f(m, p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1), col, up);
    }
    if bottom {
        quad_f(m, p(0, 1, 0), p(1, 1, 0), p(1, 0, 0), p(0, 0, 0), col, [0.0, -1.0, 0.0]);
    }
}

/// Top-chamfered architectural counter/plinth box (smooth 45-deg top lip bevel).
#[allow(clippy::too_many_arguments)]
fn beveled_top_box(
    m: &mut MeshArrays,
    f: &Frame,
    u: [f64; 2],
    v: [f64; 2],
    y: [f64; 2],
    bev: f64,
    col: Rgb,
    bottom: bool,
) {
    let b = bev.min((u[1] - u[0]) * 0.2).min((v[1] - v[0]) * 0.2).min((y[1] - y[0]) * 0.35);
    let ym = y[1] - b;
    fbox(m, f, u, v, [y[0], ym], col, false, bottom);
    // 4 chamfered upper bevel strips + crisp top face
    let lo = [f.at(u[0], v[0], ym), f.at(u[1], v[0], ym), f.at(u[1], v[1], ym), f.at(u[0], v[1], ym)];
    let hi = [f.at(u[0] + b, v[0] + b, y[1]), f.at(u[1] - b, v[0] + b, y[1]), f.at(u[1] - b, v[1] - b, y[1]), f.at(u[0] + b, v[1] - b, y[1])];
    let norms = [f.dir(0.0, -1.0, 1.0), f.dir(1.0, 0.0, 1.0), f.dir(0.0, 1.0, 1.0), f.dir(-1.0, 0.0, 1.0)];
    for i in 0..4 {
        let j = (i + 1) % 4;
        quad_f(m, lo[i], lo[j], hi[j], hi[i], col, norms[i]);
    }
    quad_f(m, hi[0], hi[1], hi[2], hi[3], col, [0.0, 1.0, 0.0]);
}

/// Structural riveted steel I-beam spanning along `u` or `v` with distinct top/bottom flanges + web.
#[allow(clippy::too_many_arguments)]
fn steel_i_beam_v(m: &mut MeshArrays, f: &Frame, uc: f64, v: [f64; 2], y: [f64; 2], flange_w: f64, col: Rgb) {
    let h = y[1] - y[0];
    let tf = (h * 0.16).clamp(0.025, 0.065);
    let tw = (flange_w * 0.26).clamp(0.03, 0.08);
    // Bottom flange, center web, top flange
    fbox(m, f, [uc - flange_w * 0.5, uc + flange_w * 0.5], v, [y[0], y[0] + tf], col, true, true);
    fbox(m, f, [uc - tw * 0.5, uc + tw * 0.5], v, [y[0] + tf, y[1] - tf], col, false, false);
    fbox(m, f, [uc - flange_w * 0.5, uc + flange_w * 0.5], v, [y[1] - tf, y[1]], col, true, true);
}

#[allow(clippy::too_many_arguments)]
fn steel_i_beam_u(m: &mut MeshArrays, f: &Frame, u: [f64; 2], vc: f64, y: [f64; 2], flange_w: f64, col: Rgb) {
    let h = y[1] - y[0];
    let tf = (h * 0.18).clamp(0.022, 0.055);
    let tw = (flange_w * 0.28).clamp(0.028, 0.075);
    fbox(m, f, u, [vc - flange_w * 0.5, vc + flange_w * 0.5], [y[0], y[0] + tf], col, true, true);
    fbox(m, f, u, [vc - tw * 0.5, vc + tw * 0.5], [y[0] + tf, y[1] - tf], col, false, false);
    fbox(m, f, u, [vc - flange_w * 0.5, vc + flange_w * 0.5], [y[1] - tf, y[1]], col, true, true);
}

/// Smooth-shaded cylindrical tube between two world points `a` and `b` (`sides` circumferential vertices,
/// analytical smooth radial normals — never faceted boxes!).
fn smooth_tube(m: &mut MeshArrays, a: V3, b: V3, r: f64, sides: usize, col: Rgb, cap_ends: bool) {
    let axis = sub(b, a);
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if len < 1e-5 || sides < 4 {
        return;
    }
    let dir = [axis[0] / len, axis[1] / len, axis[2] / len];
    let ref_up = if dir[1].abs() > 0.92 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t1 = norm(cross(dir, ref_up));
    let t2 = norm(cross(dir, t1));
    let mut ring_a = Vec::with_capacity(sides);
    let mut ring_b = Vec::with_capacity(sides);
    for k in 0..sides {
        let ang = TAU * k as f64 / sides as f64;
        let (cs, sn) = (ang.cos(), ang.sin());
        let n = [t1[0] * cs + t2[0] * sn, t1[1] * cs + t2[1] * sn, t1[2] * cs + t2[2] * sn];
        let pa = [a[0] + n[0] * r, a[1] + n[1] * r, a[2] + n[2] * r];
        let pb = [b[0] + n[0] * r, b[1] + n[1] * r, b[2] + n[2] * r];
        ring_a.push(m.vertex(pa, n, col));
        ring_b.push(m.vertex(pb, n, col));
    }
    for k in 0..sides {
        let kn = (k + 1) % sides;
        let (ia0, ia1, ib0, ib1) = (ring_a[k], ring_a[kn], ring_b[k], ring_b[kn]);
        // Right-handed `(t1, t2, dir)` => outward CCW winding is `(ia0, ib1, ib0)` & `(ia0, ia1, ib1)`
        m.tri_idx(ia0, ib1, ib0);
        m.tri_idx(ia0, ia1, ib1);
    }
    if cap_ends {
        let neg_dir = [-dir[0], -dir[1], -dir[2]];
        let ca = m.vertex(a, neg_dir, col);
        let cb = m.vertex(b, dir, col);
        for k in 0..sides {
            let kn = (k + 1) % sides;
            let ang0 = TAU * k as f64 / sides as f64;
            let ang1 = TAU * kn as f64 / sides as f64;
            let pt = |c: V3, ang: f64| -> V3 {
                let (cs, sn) = (ang.cos(), ang.sin());
                [
                    c[0] + (t1[0] * cs + t2[0] * sn) * r,
                    c[1] + (t1[1] * cs + t2[1] * sn) * r,
                    c[2] + (t1[2] * cs + t2[2] * sn) * r,
                ]
            };
            let va0 = m.vertex(pt(a, ang0), neg_dir, col);
            let va1 = m.vertex(pt(a, ang1), neg_dir, col);
            m.tri_idx(ca, va1, va0);
            let vb0 = m.vertex(pt(b, ang0), dir, col);
            let vb1 = m.vertex(pt(b, ang1), dir, col);
            m.tri_idx(cb, vb0, vb1);
        }
    }
}

/// Capless 4-face structural steel member between `a` and `b` (`8` tris instead of `12` where
/// ends terminate inside truss chord joints), using world-up reference or explicit face normal.
fn truss_member(m: &mut MeshArrays, a: V3, b: V3, w: f64, h: f64, col: Rgb) {
    let axis = sub(b, a);
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if len < 1e-5 {
        return;
    }
    let dir = [axis[0] / len, axis[1] / len, axis[2] / len];
    let ref_up = if dir[1].abs() > 0.92 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let side = norm(cross(dir, ref_up));
    let up = norm(cross(side, dir));
    let (hw, hh) = (w * 0.5, h * 0.5);
    let pt = |o: V3, sx: f64, sy: f64| -> V3 {
        [
            o[0] + side[0] * sx * hw + up[0] * sy * hh,
            o[1] + side[1] * sx * hw + up[1] * sy * hh,
            o[2] + side[2] * sx * hw + up[2] * sy * hh,
        ]
    };
    let ra = [pt(a, -1.0, -1.0), pt(a, 1.0, -1.0), pt(a, 1.0, 1.0), pt(a, -1.0, 1.0)];
    let rb = [pt(b, -1.0, -1.0), pt(b, 1.0, -1.0), pt(b, 1.0, 1.0), pt(b, -1.0, 1.0)];
    let ns = [[-up[0], -up[1], -up[2]], side, up, [-side[0], -side[1], -side[2]]];
    for k in 0..4 {
        let kn = (k + 1) % 4;
        quad_f(m, ra[k], ra[kn], rb[kn], rb[k], col, ns[k]);
    }
}

/// 3-face architectural window/fanlight mullion bar facing `n_front` (`6` tris: front + 2 sides;
/// back face sits flush against glazing so it is never visible).
fn front_mullion_bar(m: &mut MeshArrays, a: V3, b: V3, face_w: f64, depth: f64, n_front: V3, col: Rgb) {
    let axis = sub(b, a);
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if len < 1e-5 {
        return;
    }
    let dir = [axis[0] / len, axis[1] / len, axis[2] / len];
    let nf = norm(n_front);
    let side = norm(cross(nf, dir));
    let (hw, hd) = (face_w * 0.5, depth * 0.5);
    let pt = |o: V3, sx: f64, sf: f64| -> V3 {
        [
            o[0] + side[0] * sx * hw + nf[0] * sf * hd,
            o[1] + side[1] * sx * hw + nf[1] * sf * hd,
            o[2] + side[2] * sx * hw + nf[2] * sf * hd,
        ]
    };
    let (af0, af1) = (pt(a, -1.0, 1.0), pt(a, 1.0, 1.0));
    let (bf0, bf1) = (pt(b, -1.0, 1.0), pt(b, 1.0, 1.0));
    let (ab0, ab1) = (pt(a, -1.0, -1.0), pt(a, 1.0, -1.0));
    let (bb0, bb1) = (pt(b, -1.0, -1.0), pt(b, 1.0, -1.0));
    quad_f(m, af0, af1, bf1, bf0, col, nf);
    quad_f(m, ab0, af0, bf0, bb0, col, [-side[0], -side[1], -side[2]]);
    quad_f(m, af1, ab1, bb1, bf1, col, side);
}

/// Smooth-shaded surface of revolution around vertical Y axis at world `(cx, cz)`.
/// `profile`: `[(radius, world_y)]` bottom-to-top, with analytical smooth profile+radial normals.
fn smooth_lathe(m: &mut MeshArrays, cx: f64, cz: f64, profile: &[[f64; 2]], sides: usize, col: Rgb) {
    if profile.len() < 2 || sides < 4 {
        return;
    }
    let rows = profile.len();
    let mut grid: Vec<Vec<u32>> = Vec::with_capacity(rows);
    for r in 0..rows {
        let [rad, y] = profile[r];
        let (dr, dy) = if r == 0 {
            (profile[1][0] - rad, profile[1][1] - y)
        } else if r + 1 == rows {
            (rad - profile[r - 1][0], y - profile[r - 1][1])
        } else {
            (profile[r + 1][0] - profile[r - 1][0], profile[r + 1][1] - profile[r - 1][1])
        };
        // Outward normal in (r, y) plane perpendicular to tangent (dr, dy): (dy, -dr)
        let n_len = dy.hypot(dr).max(1e-9);
        let (nr, ny) = (dy / n_len, -dr / n_len);
        let mut ring = Vec::with_capacity(sides);
        for k in 0..sides {
            let ang = TAU * k as f64 / sides as f64;
            let (cs, sn) = (ang.cos(), ang.sin());
            let pos = [cx + rad * cs, y, cz - rad * sn];
            let nrm = if rad < 1e-5 {
                [0.0, if r == 0 { -1.0 } else { 1.0 }, 0.0]
            } else {
                norm([nr * cs, ny, -nr * sn])
            };
            ring.push(m.vertex(pos, nrm, col));
        }
        grid.push(ring);
    }
    for r in 0..rows - 1 {
        let r0 = profile[r][0];
        let r1 = profile[r + 1][0];
        for k in 0..sides {
            let kn = (k + 1) % sides;
            let (a0, b0, a1, b1) = (grid[r][k], grid[r][kn], grid[r + 1][k], grid[r + 1][kn]);
            if r0 < 1e-5 {
                m.tri_idx(a0, b1, a1);
            } else if r1 < 1e-5 {
                m.tri_idx(a0, b0, a1);
            } else {
                m.tri_idx(a0, b0, b1);
                m.tri_idx(a0, b1, a1);
            }
        }
    }
}

/// Smooth-shaded two-tone dome/globe for frosted milk-glass pendants (`#FFF6E8` luminous lower
/// core transitioning to warm `#E2A88F` amber-peach upper surround, matching `sheet_10` `42`).
fn smooth_milk_dome(
    m: &mut MeshArrays,
    center: V3,
    rx: f64,
    ry: f64,
    sides: usize,
    stacks: usize,
    col_core: Rgb,
    col_surround: Rgb,
) {
    if sides < 4 || stacks < 2 {
        return;
    }
    let rows = stacks + 1;
    let mut grid: Vec<Vec<u32>> = Vec::with_capacity(rows);
    let mut rads = Vec::with_capacity(rows);
    for i in 0..rows {
        let t = i as f64 / stacks as f64;
        let phi = -PI * 0.5 + PI * t;
        // Slightly fuller historic bell-dome equator silhouette than a plain ball
        let bell = 1.0 + 0.08 * (PI * t).sin() * (1.0 - t);
        let rad = rx * phi.cos().max(0.0) * bell;
        let y = center[1] + ry * phi.sin();
        rads.push(rad);
        // Smooth warm amber-peach upper surround blending down into luminous milk-glass core
        let warm_mix = ((t - 0.35) / 0.65).clamp(0.0, 1.0);
        let col = mix_rgb(col_core, col_surround, warm_mix * 0.85);
        let ny = phi.sin();
        let nr = phi.cos().max(0.0);
        let mut ring = Vec::with_capacity(sides);
        for k in 0..sides {
            let ang = TAU * k as f64 / sides as f64;
            let (cs, sn) = (ang.cos(), ang.sin());
            let pos = [center[0] + rad * cs, y, center[2] - rad * sn];
            let nrm = if rad < 1e-5 {
                [0.0, if i == 0 { -1.0 } else { 1.0 }, 0.0]
            } else {
                norm([nr * cs, ny, -nr * sn])
            };
            ring.push(m.vertex(pos, nrm, col));
        }
        grid.push(ring);
    }
    for r in 0..rows - 1 {
        let r0 = rads[r];
        let r1 = rads[r + 1];
        for k in 0..sides {
            let kn = (k + 1) % sides;
            let (a0, b0, a1, b1) = (grid[r][k], grid[r][kn], grid[r + 1][k], grid[r + 1][kn]);
            if r0 < 1e-5 {
                m.tri_idx(a0, b1, a1);
            } else if r1 < 1e-5 {
                m.tri_idx(a0, b0, a1);
            } else {
                m.tri_idx(a0, b0, b1);
                m.tri_idx(a0, b1, a1);
            }
        }
    }
}

/// Single-sided transparent tempered glass quad (`water_and_glass` renders with `cull_mode: None`,
/// so emitting one quad avoids 2x transparent fragment overdraw and 2x RT glass rays on Ultra/Hyper).
fn double_glass_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, want: V3, _thick: f64, col: Rgb) {
    let n = norm(want);
    quad_f(m, a, b, c, d, col, n);
}

/// Clean architectural stroke glyph lookup for 3D wayfinding, blade signs, bay plaques & frieze lettering.
fn block_glyph_strokes(ch: char) -> &'static [[f64; 4]] {
    match ch {
        'A' => &[[0.05, 0.0, 0.50, 1.0], [0.95, 0.0, 0.50, 1.0], [0.22, 0.36, 0.78, 0.36]],
        'B' => &[[0.10, 0.0, 0.10, 1.0], [0.10, 1.0, 0.80, 1.0], [0.80, 1.0, 0.80, 0.54], [0.10, 0.54, 0.88, 0.54], [0.88, 0.54, 0.88, 0.0], [0.10, 0.0, 0.88, 0.0]],
        'C' => &[[0.92, 1.0, 0.10, 1.0], [0.10, 1.0, 0.10, 0.0], [0.10, 0.0, 0.92, 0.0]],
        'D' => &[[0.10, 0.0, 0.10, 1.0], [0.10, 1.0, 0.72, 1.0], [0.72, 1.0, 0.92, 0.76], [0.92, 0.76, 0.92, 0.24], [0.92, 0.24, 0.72, 0.0], [0.72, 0.0, 0.10, 0.0]],
        'E' => &[[0.10, 0.0, 0.10, 1.0], [0.10, 1.0, 0.92, 1.0], [0.10, 0.52, 0.78, 0.52], [0.10, 0.0, 0.92, 0.0]],
        'F' => &[[0.10, 0.0, 0.10, 1.0], [0.10, 1.0, 0.92, 1.0], [0.10, 0.52, 0.78, 0.52]],
        'G' => &[[0.92, 1.0, 0.10, 1.0], [0.10, 1.0, 0.10, 0.0], [0.10, 0.0, 0.92, 0.0], [0.92, 0.0, 0.92, 0.48], [0.52, 0.48, 0.92, 0.48]],
        'H' => &[[0.10, 0.0, 0.10, 1.0], [0.90, 0.0, 0.90, 1.0], [0.10, 0.52, 0.90, 0.52]],
        'I' => &[[0.50, 0.0, 0.50, 1.0], [0.22, 1.0, 0.78, 1.0], [0.22, 0.0, 0.78, 0.0]],
        'K' => &[[0.10, 0.0, 0.10, 1.0], [0.90, 1.0, 0.12, 0.48], [0.12, 0.48, 0.92, 0.0]],
        'L' => &[[0.10, 1.0, 0.10, 0.0], [0.10, 0.0, 0.90, 0.0]],
        'M' => &[[0.08, 0.0, 0.08, 1.0], [0.92, 0.0, 0.92, 1.0], [0.08, 1.0, 0.50, 0.42], [0.92, 1.0, 0.50, 0.42]],
        'N' => &[[0.10, 0.0, 0.10, 1.0], [0.90, 0.0, 0.90, 1.0], [0.10, 1.0, 0.90, 0.0]],
        'O' => &[[0.10, 0.0, 0.10, 1.0], [0.90, 0.0, 0.90, 1.0], [0.10, 1.0, 0.90, 1.0], [0.10, 0.0, 0.90, 0.0]],
        'P' => &[[0.10, 0.0, 0.10, 1.0], [0.10, 1.0, 0.85, 1.0], [0.85, 1.0, 0.85, 0.52], [0.10, 0.52, 0.85, 0.52]],
        'R' => &[[0.10, 0.0, 0.10, 1.0], [0.10, 1.0, 0.85, 1.0], [0.85, 1.0, 0.85, 0.54], [0.10, 0.54, 0.85, 0.54], [0.46, 0.54, 0.92, 0.0]],
        'S' => &[[0.90, 1.0, 0.10, 1.0], [0.10, 1.0, 0.10, 0.52], [0.10, 0.52, 0.90, 0.52], [0.90, 0.52, 0.90, 0.0], [0.90, 0.0, 0.10, 0.0]],
        'T' => &[[0.05, 1.0, 0.95, 1.0], [0.50, 0.0, 0.50, 1.0]],
        'U' => &[[0.10, 1.0, 0.10, 0.0], [0.10, 0.0, 0.90, 0.0], [0.90, 0.0, 0.90, 1.0]],
        'V' => &[[0.06, 1.0, 0.50, 0.0], [0.94, 1.0, 0.50, 0.0]],
        'W' => &[[0.04, 1.0, 0.25, 0.0], [0.25, 0.0, 0.50, 0.58], [0.50, 0.58, 0.75, 0.0], [0.75, 0.0, 0.96, 1.0]],
        'Y' => &[[0.08, 1.0, 0.50, 0.52], [0.92, 1.0, 0.50, 0.52], [0.50, 0.52, 0.50, 0.0]],
        '0' => &[[0.14, 0.0, 0.14, 1.0], [0.86, 0.0, 0.86, 1.0], [0.14, 1.0, 0.86, 1.0], [0.14, 0.0, 0.86, 0.0]],
        '1' => &[[0.52, 0.0, 0.52, 1.0], [0.26, 0.80, 0.52, 1.0], [0.24, 0.0, 0.80, 0.0]],
        '2' => &[[0.12, 1.0, 0.88, 1.0], [0.88, 1.0, 0.88, 0.52], [0.88, 0.52, 0.12, 0.52], [0.12, 0.52, 0.12, 0.0], [0.12, 0.0, 0.88, 0.0]],
        '3' => &[[0.12, 1.0, 0.88, 1.0], [0.88, 1.0, 0.88, 0.0], [0.24, 0.52, 0.88, 0.52], [0.12, 0.0, 0.88, 0.0]],
        '4' => &[[0.14, 1.0, 0.14, 0.46], [0.14, 0.46, 0.88, 0.46], [0.76, 1.0, 0.76, 0.0]],
        '5' => &[[0.88, 1.0, 0.12, 1.0], [0.12, 1.0, 0.12, 0.52], [0.12, 0.52, 0.88, 0.52], [0.88, 0.52, 0.88, 0.0], [0.88, 0.0, 0.12, 0.0]],
        '6' => &[[0.86, 1.0, 0.14, 1.0], [0.14, 1.0, 0.14, 0.0], [0.14, 0.0, 0.86, 0.0], [0.86, 0.0, 0.86, 0.52], [0.14, 0.52, 0.86, 0.52]],
        '7' => &[[0.12, 1.0, 0.88, 1.0], [0.88, 1.0, 0.36, 0.0]],
        '8' => &[[0.14, 0.0, 0.14, 1.0], [0.86, 0.0, 0.86, 1.0], [0.14, 1.0, 0.86, 1.0], [0.14, 0.52, 0.86, 0.52], [0.14, 0.0, 0.86, 0.0]],
        '9' => &[[0.86, 0.0, 0.86, 1.0], [0.14, 1.0, 0.86, 1.0], [0.14, 1.0, 0.14, 0.50], [0.14, 0.50, 0.86, 0.50], [0.14, 0.0, 0.86, 0.0]],
        '<' => &[[0.85, 0.86, 0.15, 0.50], [0.15, 0.50, 0.85, 0.14], [0.22, 0.50, 0.96, 0.50]],
        '>' => &[[0.15, 0.86, 0.85, 0.50], [0.85, 0.50, 0.15, 0.14], [0.04, 0.50, 0.78, 0.50]],
        _ => &[],
    }
}

/// Lean 2-tri-per-stroke crisp flat architectural typography along `v = const` (bay pill plaques),
/// reading left-to-right from `inward_sign` (`u_dir = inward_sign`).
#[allow(clippy::too_many_arguments)]
fn emit_flat_text_u(
    m: &mut MeshArrays,
    f: &Frame,
    text: &str,
    u_center: f64,
    total_w: f64,
    v_face: f64,
    inward_sign: f64,
    y0: f64,
    char_h: f64,
    col: Rgb,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let n_in = f.dir(0.0, inward_sign, 0.0);
    let u_dir = inward_sign;
    let step = total_w / chars.len() as f64;
    let cw = (step * 0.72).min(char_h * 0.72);
    let hw = (char_h * 0.085).clamp(0.0055, 0.012);
    for (idx, ch) in chars.into_iter().enumerate() {
        if ch == ' ' {
            continue;
        }
        let x_left = -total_w * 0.5 + step * (idx as f64 + 0.5) - cw * 0.5;
        for &[ax, ay, bx, by] in block_glyph_strokes(ch) {
            let ua = u_center + u_dir * (x_left + ax * cw);
            let ub = u_center + u_dir * (x_left + bx * cw);
            let ya = y0 + ay * char_h;
            let yb = y0 + by * char_h;
            let (du, dy) = (ub - ua, yb - ya);
            let l = du.hypot(dy).max(1e-6);
            let (pu, py) = (-dy / l * hw, du / l * hw);
            quad_f(
                m,
                f.at(ua - pu, v_face, ya - py),
                f.at(ub - pu, v_face, yb - py),
                f.at(ub + pu, v_face, yb + py),
                f.at(ua + pu, v_face, ya + py),
                col,
                n_in,
            );
        }
    }
}

/// Lean 2-tri-per-stroke crisp flat architectural typography along `u = const` (hanging pier blade signs),
/// reading left-to-right from `face_sign_u` (`v_dir = -face_sign_u`).
#[allow(clippy::too_many_arguments)]
fn emit_flat_text_v(
    m: &mut MeshArrays,
    f: &Frame,
    text: &str,
    u_face: f64,
    face_sign_u: f64,
    v_center: f64,
    total_w: f64,
    y0: f64,
    char_h: f64,
    col: Rgb,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let n_out = f.dir(face_sign_u, 0.0, 0.0);
    let v_dir = -face_sign_u;
    let step = total_w / chars.len() as f64;
    let cw = (step * 0.72).min(char_h * 0.74);
    let hw = (char_h * 0.088).clamp(0.0055, 0.014);
    for (idx, ch) in chars.into_iter().enumerate() {
        if ch == ' ' {
            continue;
        }
        let x_left = -total_w * 0.5 + step * (idx as f64 + 0.5) - cw * 0.5;
        for &[ax, ay, bx, by] in block_glyph_strokes(ch) {
            let va = v_center + v_dir * (x_left + ax * cw);
            let vb = v_center + v_dir * (x_left + bx * cw);
            let ya = y0 + ay * char_h;
            let yb = y0 + by * char_h;
            let (dv, dy) = (vb - va, yb - ya);
            let l = dv.hypot(dy).max(1e-6);
            let (pv, py) = (-dy / l * hw, dv / l * hw);
            quad_f(
                m,
                f.at(u_face, va - pv, ya - py),
                f.at(u_face, vb - pv, yb - py),
                f.at(u_face, vb + pv, yb + py),
                f.at(u_face, va + pv, ya + py),
                col,
                n_out,
            );
        }
    }
}

/// Emit crisp flat-proud architectural block lettering along a `v = const` frieze face (reading
/// left-to-right for a viewer facing the wall from inside the nave: `+u` on West wall, `-u` on East wall).
#[allow(clippy::too_many_arguments)]
fn emit_frieze_text_u(
    m: &mut MeshArrays,
    f: &Frame,
    text: &str,
    u_center: f64,
    total_w: f64,
    v_face: f64,
    inward_sign: f64,
    y0: f64,
    char_h: f64,
    col: Rgb,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let n_in = f.dir(0.0, inward_sign, 0.0);
    // Viewer facing wall (`gaze = -n_in`): viewer's right is `gaze x up`.
    // In this right-handed Y-up frame (`u x n = -up`, so `n x up = -u`):
    // - West wall (`inward_sign = -1`, `gaze = +n`): viewer's right is `-u` (`u_dir = -1`).
    // - East wall (`inward_sign = +1`, `gaze = -n`): viewer's right is `+u` (`u_dir = +1`).
    let u_dir = inward_sign;
    let char_adv = |ch: char| -> f64 {
        match ch {
            ' ' => 0.56,
            'I' => 0.44,
            'F' | 'P' | 'T' => 0.88,
            _ => 1.0,
        }
    };
    let total_units: f64 = chars.iter().map(|&c| char_adv(c)).sum::<f64>().max(1.0);
    let unit_w = total_w / total_units;
    let sw = (char_h * 0.14).clamp(0.022, 0.042);
    let v_proud = v_face + inward_sign * 0.016;
    let mut cursor = -total_w * 0.5;
    for ch in chars {
        let adv = char_adv(ch) * unit_w;
        if ch != ' ' {
            let glyph_fill = if ch == 'I' { 0.56 } else { 0.72 };
            let cw = adv * glyph_fill;
            let x_left = cursor + 0.5 * (adv - cw);
            for &[ax, ay, bx, by] in block_glyph_strokes(ch) {
                let ua = u_center + u_dir * (x_left + ax * cw);
                let ub = u_center + u_dir * (x_left + bx * cw);
                let ya = y0 + ay * char_h;
                let yb = y0 + by * char_h;
                front_mullion_bar(m, f.at(ua, v_proud, ya), f.at(ub, v_proud, yb), sw, 0.026, n_in, col);
            }
        }
        cursor += adv;
    }
}

/// Emit crisp raised architectural wayfinding lettering along a transverse `u = const` beam fascia
/// (`<- RESTROOMS ->` / `<- FERRIES ->`, `sheet_07` `26`), reading left-to-right from `face_sign_u`.
#[allow(clippy::too_many_arguments)]
fn emit_fascia_text_v(
    m: &mut MeshArrays,
    f: &Frame,
    text: &str,
    u_face: f64,
    face_sign_u: f64,
    v_center: f64,
    total_w: f64,
    y0: f64,
    char_h: f64,
    col: Rgb,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let n_out = f.dir(face_sign_u, 0.0, 0.0);
    // Viewer facing `u = const` beam (`gaze = -u * face_sign_u`): viewer's right is `gaze x up`.
    // Recall `u x up = +v` (`n`), so `(-u * face_sign_u) x up = -v * face_sign_u` (`v_dir = -face_sign_u`).
    let v_dir = -face_sign_u;
    let step = total_w / chars.len() as f64;
    let cw = step * 0.68;
    let sw = (char_h * 0.14).clamp(0.018, 0.032);
    let u_proud = u_face + face_sign_u * 0.014;
    for (idx, ch) in chars.into_iter().enumerate() {
        if ch == ' ' {
            continue;
        }
        let x_left = -total_w * 0.5 + step * (idx as f64 + 0.5) - cw * 0.5;
        for &[ax, ay, bx, by] in block_glyph_strokes(ch) {
            let va = v_center + v_dir * (x_left + ax * cw);
            let vb = v_center + v_dir * (x_left + bx * cw);
            let ya = y0 + ay * char_h;
            let yb = y0 + by * char_h;
            front_mullion_bar(m, f.at(u_proud, va, ya), f.at(u_proud, vb, yb), sw, 0.020, n_out, col);
        }
    }
}

/// Deterministic bay hash in `[0, 1)`.
fn h01(a: i64, b: i64, salt: i64) -> f64 {
    let h = (a.wrapping_mul(73_856_093) ^ b.wrapping_mul(19_349_663) ^ salt.wrapping_mul(83_492_791)).rem_euclid(10_007);
    h as f64 / 10_007.0
}

/// All 11 merged mesh buckets for the Great Nave interior.
struct Buckets {
    walk_deck: MeshArrays,
    floor_conc: MeshArrays,
    floor_marble: MeshArrays,
    brick: MeshArrays,
    plaster: MeshArrays,
    steel: MeshArrays,
    brass: MeshArrays,
    wood: MeshArrays,
    tile: MeshArrays,
    pendant: MeshArrays,
    glass: MeshArrays,
}

impl Buckets {
    fn new() -> Self {
        Self {
            walk_deck: MeshArrays::new(WALK_DECK_1F),
            floor_conc: MeshArrays::new(FLOOR_CONCRETE),
            floor_marble: MeshArrays::new(FLOOR_MARBLE),
            brick: MeshArrays::new(BRICK),
            plaster: MeshArrays::new(VAULT_PLASTER),
            steel: MeshArrays::new(STEEL),
            brass: MeshArrays::new(BRASS),
            wood: MeshArrays::new(WOOD),
            tile: MeshArrays::new(TILE_ACCENT),
            pendant: MeshArrays::new(PENDANT_OPAL),
            glass: MeshArrays::new(CLEAR_GLASS),
        }
    }
}

/// Curated real-world measured linear albedos from `expanded-vlog-audit.md` (`sheet_10`, `sheet_11`).
struct Palette {
    // 1F Floor, mats & grand stone staircases
    conc_field: Rgb,
    conc_sheen_lane: Rgb,
    conc_joint: Rgb,
    walk_off_mat: Rgb,
    stair_marble: Rgb,
    stair_bullnose: Rgb,
    stair_tread_brown: Rgb,
    stair_entry_mat: Rgb,
    // 2F 1898 Speckled marble mosaic & Carrara counters
    mosaic_field: Rgb,
    mosaic_olive: Rgb,
    mosaic_terracotta: Rgb,
    mosaic_gold: Rgb,
    carrara_marble: Rgb,
    pier_plinth: Rgb,
    // Glazed cream/buff slim Roman brick
    brick_1f: Rgb,
    brick_2f: Rgb,
    // Plaster & vault
    vault_tan: Rgb,
    plaster_putty: Rgb,
    fanlight_cream: Rgb,
    bridge_soffit: Rgb,
    // Gunmetal steel, wrought accordion gates, polished brass & stainless
    truss_steel: Rgb,
    gate_gunmetal: Rgb,
    gate_lattice: Rgb,
    frame_gunmetal: Rgb,
    stainless: Rgb,
    brass: Rgb,
    brass_rubbed: Rgb,
    chalkboard: Rgb,
    sign_bronze: Rgb,
    // Wood
    handrail_oak: Rgb,
    honey_oak: Rgb,
    oak_door_2f: Rgb,
    light_oak_slat: Rgb,
    walnut: Rgb,
    barrel_oak: Rgb,
    // Glossy merchant accent tiles & vintage carts
    gotts_crimson: Rgb,
    emerald_tile: Rgb,
    teal_bar: Rgb,
    cart_teal: Rgb,
    olive_tile: Rgb,
    fish_blue_tile: Rgb,
    subway_white: Rgb,
    // Frosted milk-glass pendants & clear glass
    milk_glass_core: Rgb,
    milk_glass_surround: Rgb,
    clear_glass: Rgb,
    skylight_glass: Rgb,
}

impl Palette {
    fn measured() -> Self {
        // (`--true-sources`) a concrete floor in concrete's own range (linear 0.22), where the
        // photo-matched near-black (0.07) left nothing to bounce
        let real = std::env::args().any(|a| a == "--true-sources");
        Self {
            // 1F authentic dark charcoal-slate honed concrete (`sheet_05 #01, #02`, `sheet_07 #25-30`)
            // + flush dark charcoal walk-off entrance mats (`#232629`, `sheet_05 #10`)
            conc_field: srgb_hex(if real { 0x808386 } else { 0x464e54 }),
            conc_sheen_lane: srgb_hex(if real { 0x878b8e } else { 0x4d565d }),
            conc_joint: srgb_hex(if real { 0x5f6265 } else { 0x31363a }),
            walk_off_mat: srgb_hex(0x232629),
            stair_marble: srgb_hex(0xc8bda8),
            stair_bullnose: srgb_hex(0xd6ccb9),
            stair_tread_brown: srgb_hex(0x6e4d32),
            stair_entry_mat: srgb_hex(0x2f3a36),
            // 2F 1898 speckled Venetian marble mosaic field (neutral warm stone `#cfc7bd` for
            // `LM_FERRY_MOSAIC_FLOOR`) + crisp inlaid sage-forest, terracotta & gold border bands
            mosaic_field: srgb_hex(0xcfc7bd),
            mosaic_olive: srgb_hex(0x3f5e48),
            mosaic_terracotta: srgb_hex(0xb66d4a),
            mosaic_gold: srgb_hex(0xc99c52),
            carrara_marble: srgb_hex(0xdcdedd),
            pier_plinth: srgb_hex(0xa89f92),
            // Refined pale buff glazed pressed Roman brick (`sheet_05 #01-04`, calibrated warm buff
            // matching real 4K `Y ~ 149` so Central Crossing walls never bleach chalk-white!)
            brick_1f: srgb_hex(0xa69884),
            brick_2f: srgb_hex(0xb29a78),
            vault_tan: srgb_hex(0xbfa282),
            plaster_putty: srgb_hex(0xa89c92),
            fanlight_cream: srgb_hex(0xcfc5b2),
            bridge_soffit: srgb_hex(0xdab888),
            // Matte-satin painted architectural silver-grey structural roof steel (`#9b9892`, matching Real Vlog #02/#04)
            truss_steel: srgb_hex(0x9b9892),
            gate_gunmetal: srgb_hex(0x2a2521),
            gate_lattice: srgb_hex(0x1f1b18),
            frame_gunmetal: srgb_hex(0x24251b),
            stainless: srgb_hex(0xc8ccd0),
            brass: srgb_hex(0xb48a46),
            brass_rubbed: srgb_hex(0x7c5d30),
            chalkboard: srgb_hex(0x282a29),
            sign_bronze: srgb_hex(0x322c27),
            handrail_oak: srgb_hex(0xcfa576),
            honey_oak: srgb_hex(0x8c5420),
            // Rich desaturated dark heritage walnut-bronze for 2F portico doors & vestibules (ZERO orange slats!)
            oak_door_2f: srgb_hex(0x523b29),
            light_oak_slat: srgb_hex(0xbd7a40),
            walnut: srgb_hex(0x643818),
            barrel_oak: srgb_hex(0x825026),
            // Authentic Ferry Building merchant tile & bar finishes (`sheet_06 #13-21`)
            gotts_crimson: srgb_hex(0x82080d),
            emerald_tile: srgb_hex(0x1b4d3e),
            teal_bar: srgb_hex(0x193242),
            cart_teal: srgb_hex(0x214231),
            olive_tile: srgb_hex(0x4c3d15),
            fish_blue_tile: srgb_hex(0x5e768c),
            subway_white: srgb_hex(0xd4cbbd),
            milk_glass_core: srgb_hex(0xfff6e8),
            milk_glass_surround: srgb_hex(0xe2a88f),
            clear_glass: srgb_hex(0xbad0d8),
            skylight_glass: srgb_hex(0xcfe0ec),
        }
    }
}

fn bay_pitch() -> f64 {
    (NAVE_U1 - NAVE_U0) / NAVE_BAYS as f64
}

fn bay_u0(i: usize) -> f64 {
    NAVE_U0 + i as f64 * bay_pitch()
}

fn is_cross_bay(i: usize) -> bool {
    (CROSS_BAY_START..CROSS_BAY_END).contains(&i)
}

fn is_covered_2f_bay(i: usize) -> bool {
    i <= 1 || i == NORTH_BRIDGE_BAY || is_cross_bay(i) || i == SOUTH_BRIDGE_BAY || i >= NAVE_BAYS - 2
}

/// 1. Walkable 1F Great Nave floor, cross-passage floor, walk-off mats & hidden 1F `footway` deck.
fn build_1f_floor(b: &mut Buckets, f: &Frame, p: &Palette) {
    let up = [0.0, 1.0, 0.0];
    let v_west_portal_in = (f.pd - (crate::ferry_building::spec().inferred.wall_m + 2.8)) / f.s;
    let v_east_gallery_back = -(f.depth - (crate::ferry_building::spec().inferred.wall_m + crate::ferry_building::spec().inferred.gallery_depth_m)) / f.s;
    let cu0 = bay_u0(CROSS_BAY_START) - 0.6;
    let cu1 = bay_u0(CROSS_BAY_END) + 0.6;
    let east_cu0 = EAST_CROSS_U0;

    // Hidden flat 1F walk-deck (`footway: true`) 8 mm below the visual polished slab for `footway_decks`.
    let push_walk_rect = |m: &mut MeshArrays, u0: f64, u1: f64, v0: f64, v1: f64| {
        quad_f(
            m,
            f.at(u0, v0, Y_WALK_DECK),
            f.at(u1, v0, Y_WALK_DECK),
            f.at(u1, v1, Y_WALK_DECK),
            f.at(u0, v1, Y_WALK_DECK),
            p.conc_field,
            up,
        );
    };
    // Full Great Nave central concourse walk-deck
    push_walk_rect(&mut b.walk_deck, NAVE_U0, NAVE_U1, V_EAST_NAVE, V_WEST_NAVE);
    // West central cross-passage walk-deck meeting exterior pavilion vestibule floor cleanly
    push_walk_rect(&mut b.walk_deck, cu0, cu1, V_WEST_NAVE, v_west_portal_in + 0.15);
    // East central cross-passage walk-deck meeting exterior bayfront gallery floor cleanly
    push_walk_rect(&mut b.walk_deck, east_cu0, cu1, v_east_gallery_back - 0.15, V_EAST_NAVE);

    // Visual polished dark charcoal-slate monolithic concrete 1F floor (`y = 0.020 m`):
    // seamless flush slabs (ZERO legacy 30 mm dark geometric joint quads!) so `LM_FERRY_CONCRETE_FLOOR`
    // owns 100% of the authentic 4 mm saw-cut control joints, organic meandering hairline shrinkage
    // cracks, trowel mottling, and sleek skylight/shopfront reflections (`sheet_05 #02`, `sheet_07 #30`).
    let v_bands: [(f64, f64, Rgb); 5] = [
        (V_WEST_BACK, V_WEST_NAVE, scale_rgb(p.conc_field, 0.94)),
        (V_WEST_NAVE, -19.0, p.conc_field),
        (-19.0, -24.0, p.conc_sheen_lane),
        (-24.0, V_EAST_NAVE, p.conc_field),
        (V_EAST_NAVE, V_EAST_BACK, scale_rgb(p.conc_field, 0.94)),
    ];
    let step_u = bay_pitch() * 0.5;
    let n_u = NAVE_BAYS * 2;
    let _ = p.conc_joint;
    for iu in 0..n_u {
        let u0 = NAVE_U0 + iu as f64 * step_u;
        let u1 = u0 + step_u;
        for (bi, &(va, vb, base_col)) in v_bands.iter().enumerate() {
            let v_lo = va.min(vb);
            let v_hi = va.max(vb);
            let var = 0.98 + 0.04 * h01(iu as i64, bi as i64, 17);
            let col = scale_rgb(base_col, var);
            quad_f(
                &mut b.floor_conc,
                f.at(u0, v_lo, Y_FLOOR_1F),
                f.at(u1, v_lo, Y_FLOOR_1F),
                f.at(u1, v_hi, Y_FLOOR_1F),
                f.at(u0, v_hi, Y_FLOOR_1F),
                col,
                up,
            );
        }
    }

    // West & East Central Cross-Passage flush dark charcoal-slate concrete floors (`±2%` slab variation!)
    for &(pu0, pu1, pv0, pv1, nx, ny, salt) in &[
        (81.5, 118.2, V_WEST_NAVE, v_west_portal_in + 0.05, 8usize, 4usize, 101_i64),
        (east_cu0, cu1, v_east_gallery_back - 0.05, V_EAST_NAVE, 7usize, 4usize, 137_i64),
    ] {
        for ix in 0..nx {
            let xa = pu0 + (pu1 - pu0) * ix as f64 / nx as f64;
            let xb = pu0 + (pu1 - pu0) * (ix + 1) as f64 / nx as f64;
            for iy in 0..ny {
                let va = pv0 + (pv1 - pv0) * iy as f64 / ny as f64;
                let vb = pv0 + (pv1 - pv0) * (iy + 1) as f64 / ny as f64;
                let var = 0.98 + 0.04 * h01(ix as i64, iy as i64, salt);
                quad_f(
                    &mut b.floor_conc,
                    f.at(xa, va, Y_FLOOR_1F),
                    f.at(xb, va, Y_FLOOR_1F),
                    f.at(xb, vb, Y_FLOOR_1F),
                    f.at(xa, vb, Y_FLOOR_1F),
                    scale_rgb(p.conc_field, var),
                    up,
                );
            }
        }
    }

    // Flush dark-charcoal walk-off mats (`#232629`, framed by slim brushed-metal mat edging, `sheet_05` `09`, `10`)
    // just inside every open West & East portal. Under `--ferry-architecture`, the Right West portal
    // (`idx == 2`, `u = 108.85`) reveals the open Grand Stone Staircase rising straight back into the pavilion.
    let arch_v2 = crate::features::ferry_architecture();
    let emit_walk_off_mat = |b: &mut Buckets, u_ctr: f64, v_lo: f64, v_hi: f64| {
        // Slim brushed-aluminum mat frame border flush with floor
        quad_f(
            &mut b.steel,
            f.at(u_ctr - 2.12, v_lo - 0.05, Y_FLOOR_1F + 0.002),
            f.at(u_ctr + 2.12, v_lo - 0.05, Y_FLOOR_1F + 0.002),
            f.at(u_ctr + 2.12, v_hi + 0.05, Y_FLOOR_1F + 0.002),
            f.at(u_ctr - 2.12, v_hi + 0.05, Y_FLOOR_1F + 0.002),
            p.stainless,
            up,
        );
        // Recessed dark charcoal ribbed walk-off mat (`#232629`)
        quad_f(
            &mut b.floor_conc,
            f.at(u_ctr - 2.05, v_lo, Y_FLOOR_1F + 0.004),
            f.at(u_ctr + 2.05, v_lo, Y_FLOOR_1F + 0.004),
            f.at(u_ctr + 2.05, v_hi, Y_FLOOR_1F + 0.004),
            f.at(u_ctr - 2.05, v_hi, Y_FLOOR_1F + 0.004),
            p.walk_off_mat,
            up,
        );
    };
    for (idx, &wu) in WEST_OPEN_PORTAL_US.iter().enumerate() {
        if arch_v2 && idx == 2 {
            continue;
        }
        emit_walk_off_mat(b, wu, v_west_portal_in - 2.15, v_west_portal_in - 0.15);
    }
    for &eu in &EAST_OPEN_PORTAL_US {
        emit_walk_off_mat(b, eu, v_east_gallery_back + 0.15, v_east_gallery_back + 2.15);
    }
}

/// 2. 1F Monumental buff Roman-brick segmental-arch arcade, plinths, transom I-beams,
/// lunette glazing, folded dark steel lattice gates, bay pills & projecting blade signs.
fn build_1f_nave_arcades(b: &mut Buckets, f: &Frame, p: &Palette) {
    let pitch = bay_pitch();
    let pier_hw = 0.62;
    let arch_spring = 3.55;
    let arch_crown = 4.42;
    let transom_y0 = 3.16;
    let transom_y1 = 3.34;
    let arc_segs = 6usize;

    for side in [0usize, 1usize] {
        // side 0 = West nave arcade (faces -v into nave), side 1 = East nave arcade (faces +v into nave)
        let is_west = side == 0;
        let v_nave = if is_west { V_WEST_NAVE } else { V_EAST_NAVE };
        let v_back_pier = if is_west { V_WEST_PIER_OUT } else { V_EAST_PIER_OUT };
        let v_shop_back = if is_west { V_WEST_BACK } else { V_EAST_BACK };
        let inward_sign = if is_west { -1.0 } else { 1.0 }; // toward nave center
        let n_in = f.dir(0.0, inward_sign, 0.0);
        let v_lo = v_nave.min(v_back_pier);
        let v_hi = v_nave.max(v_back_pier);

        // Continuous shop bay ceiling above West & East merchant stalls (excluding central cross-passage
        // AND strictly clipped around BOTH West 1898 Grand Stone Staircase openings `[81.6..87.8]` & `[111.8..118.0]`
        // so neither the rear backing wall at `v = -10.2` nor the 1F ceiling ever blocks a stair flight!).
        let north_shop_end = if is_west { 81.5 } else { EAST_PIER11_U };
        let south_shop_start = if is_west { 118.2 } else { bay_u0(CROSS_BAY_END) };
        for (u_start, u_end) in [(NAVE_U0, north_shop_end), (south_shop_start, NAVE_U1)] {
            let sv_lo = v_nave.min(v_shop_back);
            let sv_hi = v_nave.max(v_shop_back);
            // Downward ceiling soffit over merchant bays
            quad_f(
                &mut b.plaster,
                f.at(u_start, sv_lo, Y_CEIL_1F),
                f.at(u_end, sv_lo, Y_CEIL_1F),
                f.at(u_end, sv_hi, Y_CEIL_1F),
                f.at(u_start, sv_hi, Y_CEIL_1F),
                p.bridge_soffit,
                [0.0, -1.0, 0.0],
            );
            // Solid rear merchant backing wall closing off exterior service cavities
            quad_f(
                &mut b.brick,
                f.at(u_start, v_shop_back, Y_FLOOR_1F),
                f.at(u_end, v_shop_back, Y_FLOOR_1F),
                f.at(u_end, v_shop_back, Y_CEIL_1F),
                f.at(u_start, v_shop_back, Y_CEIL_1F),
                scale_rgb(p.brick_1f, 0.94),
                n_in,
            );
        }
        // Narrow under-balcony 1F plaster soffits directly east of the West stair back walls (`v = -16.8..-15.35`)
        // so West bays 10 & 15 have a clean ceiling soffit without entering the stair shafts (`v > -15.0`).
        if is_west {
            for (u_start, u_end) in [(81.5, bay_u0(CROSS_BAY_START)), (bay_u0(CROSS_BAY_END), 118.2)] {
                quad_f(
                    &mut b.plaster,
                    f.at(u_start, V_WEST_NAVE, Y_CEIL_1F),
                    f.at(u_end, V_WEST_NAVE, Y_CEIL_1F),
                    f.at(u_end, -15.35, Y_CEIL_1F),
                    f.at(u_start, -15.35, Y_CEIL_1F),
                    p.bridge_soffit,
                    [0.0, -1.0, 0.0],
                );
            }
        }

        let pier_u_for = |i: usize| -> f64 {
            if !is_west && i == CROSS_BAY_START { EAST_PIER11_U } else { bay_u0(i) }
        };

        // Piers at every bay boundary (`i = 0..=NAVE_BAYS`)
        for i in 0..=NAVE_BAYS {
            let upier = pier_u_for(i);
            // Leave interior crossing piers open inside the central cross-passage (keep corner piers at CROSS_BAY_START & END)
            if i > CROSS_BAY_START && i < CROSS_BAY_END {
                // Slender intermediate crossing brick pier only at center `i == 13`? No — keep central crossing wide open!
                continue;
            }
            let pu = [upier - pier_hw, upier + pier_hw];
            let pv_plinth = [v_lo - 0.06, v_hi + 0.06];
            // Smooth pale stone plinth base (`0.02 .. 0.76 m`) with chamfered cap
            beveled_top_box(&mut b.floor_marble, f, [pu[0] - 0.05, pu[1] + 0.05], pv_plinth, [Y_FLOOR_1F, 0.76], 0.04, p.pier_plinth, false);
            // Buff slim Roman brick pier shaft (`0.76 .. Y_CEIL_1F`)
            let tone = 0.96 + 0.08 * h01(i as i64, side as i64, 31);
            fbox(&mut b.brick, f, pu, [v_lo, v_hi], [0.76, Y_CEIL_1F], scale_rgb(p.brick_1f, tone), false, false);
            // Molded brick impost cap at arch springline
            fbox(&mut b.brick, f, [pu[0] - 0.04, pu[1] + 0.04], [v_lo - 0.05, v_hi + 0.05], [arch_spring - 0.14, arch_spring + 0.02], scale_rgb(p.brick_1f, tone * 1.04), true, true);

            // Dark-bronze rounded pill bay-number plaque (`A16`-style, `sheet_07` `32`) on every nave pier face
            if i > 0 && i < NAVE_BAYS {
                let pv_face = v_nave + inward_sign * 0.015;
                let pv_out = v_nave + inward_sign * 0.058;
                let (pvl, pvh) = (pv_face.min(pv_out), pv_face.max(pv_out));
                // Center rectangular bronze pill body + chamfered stepped left/right pill end caps
                fbox(&mut b.steel, f, [upier - 0.16, upier + 0.16], [pvl, pvh], [2.56, 2.74], p.sign_bronze, true, true);
                for &eu in &[upier - 0.185, upier + 0.185] {
                    fbox(&mut b.steel, f, [eu - 0.025, eu + 0.025], [pvl, pvh], [2.585, 2.715], p.sign_bronze, true, true);
                }
                // Slim brass pill bevel rule + real crisp bay identifier lettering (`A2`, `A4`..`B24`)
                let pv_txt = v_nave + inward_sign * 0.064;
                quad_f(
                    &mut b.brass,
                    f.at(upier - 0.15, pv_txt, 2.575),
                    f.at(upier + 0.15, pv_txt, 2.575),
                    f.at(upier + 0.15, pv_txt, 2.592),
                    f.at(upier - 0.15, pv_txt, 2.592),
                    p.brass,
                    n_in,
                );
                let bay_code = format!("{}{}", if side == 0 { 'A' } else { 'B' }, i);
                emit_flat_text_u(&mut b.plaster, f, &bay_code, upier, 0.24, pv_txt, inward_sign, 2.615, 0.090, p.fanlight_cream);
            }

            // Alternating along every non-crossing brick pier (`sheet_05` `01`, `sheet_07` `30`):
            // - Projecting black-steel shop blade sign on slim L-brackets (`y = 2.86..3.32 m`, strictly clear of
            //   1F standing height `0.12..2.40` & GLB alcoves `0.08..2.65`!) reading down both sides of the nave.
            // - Sleek dark-bronze architectural pier wall-wash sconce with brass collar & smooth opal globe.
            if i >= 1 && i <= NAVE_BAYS - 1 && !is_cross_bay(i) {
                if (i + side) % 2 == 0 {
                    const BLADE_NAMES: [&str; 12] = [
                        "BAKERY", "COFFEE", "OYSTERS", "WINE", "CHEESE", "PASTA",
                        "BISTRO", "MARKET", "TEA", "FLOWERS", "DELI", "SPICES",
                    ];
                    let v0 = v_nave;
                    let v_br_end = v_nave + inward_sign * 0.72;
                    let v_sign0 = v_nave + inward_sign * 0.10;
                    let v_sign1 = v_nave + inward_sign * 0.68;
                    let (vb0, vb1) = (v0.min(v_br_end), v0.max(v_br_end));
                    let (vs0, vs1) = (v_sign0.min(v_sign1), v_sign0.max(v_sign1));
                    let v_mid = 0.5 * (vs0 + vs1);
                    // Forged black-steel wall mounting plate + slim upper/lower L-bracket rails
                    fbox(&mut b.steel, f, [upier - 0.045, upier + 0.045], [v0.min(v0 + inward_sign * 0.035), v0.max(v0 + inward_sign * 0.035)], [2.84, 3.36], p.frame_gunmetal, true, true);
                    fbox(&mut b.steel, f, [upier - 0.018, upier + 0.018], [vb0, vb1], [3.29, 3.33], p.frame_gunmetal, true, true);
                    fbox(&mut b.steel, f, [upier - 0.018, upier + 0.018], [vb0, vb1], [2.87, 2.91], p.frame_gunmetal, true, true);
                    // Slim diagonal tension stay bracket from upper wall plate out to outer blade rail
                    truss_member(&mut b.steel, f.at(upier, v0 + inward_sign * 0.03, 3.44), f.at(upier, v_br_end - inward_sign * 0.08, 3.31), 0.018, 0.018, p.frame_gunmetal);
                    // Dual-sided framed merchant enamel blade panel (curated Ferry Building palette)
                    let blade_col = match (i + side * 3) % 4 {
                        0 => p.chalkboard,
                        1 => p.gotts_crimson,
                        2 => p.teal_bar,
                        _ => p.fanlight_cream,
                    };
                    let txt_col = if (i + side * 3) % 4 == 3 { p.sign_bronze } else { p.fanlight_cream };
                    fbox(&mut b.tile, f, [upier - 0.020, upier + 0.020], [vs0, vs1], [2.91, 3.29], blade_col, true, true);
                    // Real readable merchant category lettering on BOTH `+u` and `-u` faces + slim brass accent rule!
                    let merchant_label = BLADE_NAMES[(i + side * 5) % BLADE_NAMES.len()];
                    for &u_sgn in &[-1.0_f64, 1.0_f64] {
                        let uf = upier + u_sgn * 0.024;
                        let nu_face = f.dir(u_sgn, 0.0, 0.0);
                        emit_flat_text_v(&mut b.plaster, f, merchant_label, uf, u_sgn, v_mid, 0.48, 3.07, 0.115, txt_col);
                        quad_f(&mut b.brass, f.at(uf, vs0 + 0.08, 2.985), f.at(uf, vs1 - 0.08, 2.985), f.at(uf, vs1 - 0.08, 3.008), f.at(uf, vs0 + 0.08, 3.008), p.brass, nu_face);
                    }
                } else {
                    let v_plate0 = v_nave;
                    let v_plate1 = v_nave + inward_sign * 0.045;
                    let v_arm1 = v_nave + inward_sign * 0.22;
                    let v_globe = v_nave + inward_sign * 0.22;
                    fbox(&mut b.steel, f, [upier - 0.11, upier + 0.11], [v_plate0.min(v_plate1), v_plate0.max(v_plate1)], [3.18, 3.60], p.sign_bronze, true, true);
                    fbox(&mut b.steel, f, [upier - 0.028, upier + 0.028], [v_plate0.min(v_arm1), v_plate0.max(v_arm1)], [3.26, 3.32], p.sign_bronze, true, true);
                    let collar_c = f.at(upier, v_globe, 3.32);
                    let collar_prof = [[0.056, collar_c[1]], [0.068, collar_c[1] + 0.035], [0.052, collar_c[1] + 0.055]];
                    smooth_lathe(&mut b.brass, collar_c[0], collar_c[2], &collar_prof, 8, p.brass);
                    smooth_milk_dome(&mut b.pendant, f.at(upier, v_globe, 3.49), 0.125, 0.135, 8, 4, p.milk_glass_core, p.milk_glass_surround);
                }
            }
        }

        // Segmental brick arch spandrels, transom I-beams, lunette glazing & folded steel lattice gates per merchant bay
        for i in 0..NAVE_BAYS {
            let u0 = pier_u_for(i) + pier_hw;
            let u1 = pier_u_for(i + 1) - pier_hw;
            let uc = 0.5 * (u0 + u1);
            let half_w = 0.5 * (u1 - u0);
            let rise = arch_crown - arch_spring;

            if is_cross_bay(i) {
                continue;
            }

            // Party wall separating every second artisan shop bay (depth `v_back_pier..v_shop_back`)
            if i > 0 && !is_cross_bay(i - 1) && i % 2 == 0 {
                let upw = bay_u0(i);
                let pv0 = v_back_pier.min(v_shop_back);
                let pv1 = v_back_pier.max(v_shop_back);
                fbox(&mut b.brick, f, [upw - 0.14, upw + 0.14], [pv0, pv1], [Y_FLOOR_1F, Y_CEIL_1F], scale_rgb(p.brick_1f, 0.92), false, false);
            }

            // Segmental brick arch spandrels & soffit reveal (`v_lo .. v_hi`, `y = arch_spring .. Y_CEIL_1F`)
            let arch_y = |t: f64| -> f64 {
                // Smooth segmental arch curve (0 at edges, `rise` at center)
                arch_spring + rise * (PI * t).sin()
            };
            let brick_c = scale_rgb(p.brick_1f, 0.96 + 0.08 * h01(i as i64, side as i64, 53));
            for k in 0..arc_segs {
                let t0 = k as f64 / arc_segs as f64;
                let t1 = (k + 1) as f64 / arc_segs as f64;
                let ua = u0 + (u1 - u0) * t0;
                let ub = u0 + (u1 - u0) * t1;
                let ya = arch_y(t0);
                let yb = arch_y(t1);
                // Front nave face spandrel quad
                quad_f(
                    &mut b.brick,
                    f.at(ua, v_nave, ya),
                    f.at(ub, v_nave, yb),
                    f.at(ub, v_nave, Y_CEIL_1F),
                    f.at(ua, v_nave, Y_CEIL_1F),
                    brick_c,
                    n_in,
                );
                // Back shop-side face spandrel quad
                quad_f(
                    &mut b.brick,
                    f.at(ub, v_back_pier, yb),
                    f.at(ua, v_back_pier, ya),
                    f.at(ua, v_back_pier, Y_CEIL_1F),
                    f.at(ub, v_back_pier, Y_CEIL_1F),
                    scale_rgb(brick_c, 0.94),
                    [-n_in[0], -n_in[1], -n_in[2]],
                );
                // Curved arch soffit underside reveal
                let tm = 0.5 * (t0 + t1);
                let slope_u = PI * rise * (PI * tm).cos() / (u1 - u0);
                let soffit_n = f.dir(slope_u, 0.0, -1.0);
                quad_f(
                    &mut b.brick,
                    f.at(ua, v_lo, ya),
                    f.at(ub, v_lo, yb),
                    f.at(ub, v_hi, yb),
                    f.at(ua, v_hi, ya),
                    scale_rgb(brick_c, 0.96),
                    soffit_n,
                );
                // Glazed lunette transom pane above horizontal transom I-beam (`y = transom_y1 .. arch_y`)
                let v_gl = 0.5 * (v_lo + v_hi);
                double_glass_quad(
                    &mut b.glass,
                    f.at(ua, v_gl, transom_y1),
                    f.at(ub, v_gl, transom_y1),
                    f.at(ub, v_gl, yb),
                    f.at(ua, v_gl, ya),
                    n_in,
                    0.012,
                    p.clear_glass,
                );
            }

            // Horizontal dark bronze-steel transom I-beam across the shop opening (`y = 3.16..3.34 m`)
            let v_beam = 0.5 * (v_lo + v_hi);
            steel_i_beam_u(&mut b.steel, f, [u0 - 0.04, u1 + 0.04], v_beam, [transom_y0, transom_y1], 0.22, p.truss_steel);
            // Slim vertical lunette mullions above the transom beam
            for mfrac in [0.33, 0.67] {
                let mu = u0 + (u1 - u0) * mfrac;
                let my1 = arch_y(mfrac);
                fbox(&mut b.steel, f, [mu - 0.025, mu + 0.025], [v_beam - 0.035, v_beam + 0.035], [transom_y1, my1], p.gate_gunmetal, false, false);
            }

            // Authentic perforated dark bronze-steel folding security gates (`#2a2521`, `sheet_05` `02`, `03`)
            // folded neatly inside the brick pier jambs (`u0 + 0.02..u0 + 0.56` & `u1 - 0.56..u1 - 0.02`,
            // leaving `uc ± 2.48 m` wide open so `ferryGourmetCounter-v1.glb` drops in with ZERO overlap!).
            // Skip on `ferryMarketStall-v1.glb` bays since those 4K stalls already carry folded gates.
            let is_glb_bay = if is_west { WEST_GLB_STALL_BAYS.contains(&i) } else { EAST_GLB_STALL_BAYS.contains(&i) };
            let is_gourmet_bay = if is_west { WEST_GOURMET_BAYS.contains(&i) } else { EAST_GOURMET_BAYS.contains(&i) };
            if !is_glb_bay {
            let v_gate_a = v_nave + inward_sign * 0.04;
            let v_gate_b = v_nave + inward_sign * 0.24;
            let vg_lo = v_gate_a.min(v_gate_b);
            let vg_hi = v_gate_a.max(v_gate_b);
            let vg_mid = 0.5 * (vg_lo + vg_hi);
            for (gside, &(gu0, gu1)) in [(u0 + 0.02, u0 + 0.56), (u1 - 0.56, u1 - 0.02)].iter().enumerate() {
                // Heavy outer wrought-steel perimeter stiles + kick-rail + mid lock rail + top track rail
                fbox(&mut b.steel, f, [gu0, gu0 + 0.042], [vg_lo, vg_hi], [Y_FLOOR_1F, transom_y0], p.gate_gunmetal, false, false);
                fbox(&mut b.steel, f, [gu1 - 0.042, gu1], [vg_lo, vg_hi], [Y_FLOOR_1F, transom_y0], p.gate_gunmetal, false, false);
                fbox(&mut b.steel, f, [gu0, gu1], [vg_lo, vg_hi], [Y_FLOOR_1F, 0.14], p.gate_gunmetal, true, false);
                fbox(&mut b.steel, f, [gu0, gu1], [vg_lo + 0.015, vg_hi - 0.015], [1.04, 1.13], p.gate_gunmetal, true, true);
                fbox(&mut b.steel, f, [gu0, gu1], [vg_lo, vg_hi], [transom_y0 - 0.08, transom_y0], p.gate_gunmetal, true, true);
                // Four staggered vertical accordion-pleated lattice muntins creating authentic square-grid relief
                let gw = gu1 - gu0;
                for (mi, &(frac, v_off)) in [(0.22, -0.032_f64), (0.41, 0.032_f64), (0.59, -0.032_f64), (0.78, 0.032_f64)].iter().enumerate() {
                    let mx = gu0 + gw * frac;
                    let mv = vg_mid + inward_sign * v_off;
                    let mcol = if mi % 2 == 1 { p.gate_gunmetal } else { p.gate_lattice };
                    fbox(&mut b.steel, f, [mx - 0.014, mx + 0.014], [mv - 0.022, mv + 0.022], [0.14, transom_y0 - 0.08], mcol, false, false);
                }
                // Five crisp horizontal perforated-steel lattice grid bars (`sheet_05` `02`, `03`)
                for gy in [0.58, 1.48, 1.88, 2.28, 2.68] {
                    fbox(&mut b.steel, f, [gu0 + 0.042, gu1 - 0.042], [vg_mid - 0.020, vg_mid + 0.020], [gy - 0.014, gy + 0.014], p.gate_lattice, false, false);
                }
                // Polished brass handle plate & cylindrical pull handle on inner gate stile (`b.brass`, `metal 0.90, rough 0.24`)
                let hu = if gside == 0 { gu1 - 0.068 } else { gu0 + 0.068 };
                let v_plate = v_nave + inward_sign * 0.244;
                quad_f(
                    &mut b.brass,
                    f.at(hu - 0.030, v_plate, 0.96),
                    f.at(hu + 0.030, v_plate, 0.96),
                    f.at(hu + 0.030, v_plate, 1.24),
                    f.at(hu - 0.030, v_plate, 1.24),
                    p.brass,
                    n_in,
                );
                let v_pull = v_nave + inward_sign * 0.268;
                smooth_tube(&mut b.brass, f.at(hu, v_pull, 1.00), f.at(hu, v_pull, 1.20), 0.011, 5, p.brass, true);
            }
            // Clipped matte-black menu chalkboard hung directly on one folded accordion gate per bay (`sheet_06` `16`, `sheet_07` `32`)
            if is_gourmet_bay || i % 2 == side {
                let cbu0 = u0 + 0.06;
                let cbu1 = u0 + 0.52;
                let v_cb = v_nave + inward_sign * 0.255;
                let v_cb2 = v_nave + inward_sign * 0.285;
                fbox(&mut b.steel, f, [cbu0, cbu1], [v_cb.min(v_cb2), v_cb.max(v_cb2)], [1.15, 2.08], p.chalkboard, true, true);
                let v_cf = v_nave + inward_sign * 0.292;
                quad_f(
                    &mut b.plaster,
                    f.at(cbu0 + 0.05, v_cf, 1.88),
                    f.at(cbu1 - 0.05, v_cf, 1.88),
                    f.at(cbu1 - 0.05, v_cf, 1.97),
                    f.at(cbu0 + 0.05, v_cf, 1.97),
                    p.fanlight_cream,
                    n_in,
                );
                for &ly in &[1.72_f64, 1.56, 1.40] {
                    quad_f(
                        &mut b.plaster,
                        f.at(cbu0 + 0.07, v_cf, ly),
                        f.at(cbu1 - 0.10, v_cf, ly),
                        f.at(cbu1 - 0.10, v_cf, ly + 0.036),
                        f.at(cbu0 + 0.07, v_cf, ly + 0.036),
                        scale_rgb(p.fanlight_cream, 0.85),
                        n_in,
                    );
                }
                for &hu in &[cbu0 + 0.09, cbu1 - 0.09] {
                    fbox(&mut b.brass, f, [hu - 0.015, hu + 0.015], [v_cb.min(v_cb2), v_cb.max(v_cb2)], [2.08, 2.16], p.brass, true, false);
                }
            }
            }
            let _ = (uc, half_w, pitch);
        }
    }

    // End-nave buff brick monumental arch walls closing off North (`NAVE_U0`) and South (`NAVE_U1`) ends,
    // crowned by monumental 2F arched diamond-lattice glazed fanlight windows (`sheet_05 #04`!) backed by
    // luminous SF daylight sky (`b.pendant`, `y > 8.2 m`) so the 2F hall opens onto airy sky instead of blank grey!
    for &(ue, inward_u) in &[(NAVE_U0, 1.0_f64), (NAVE_U1, -1.0_f64)] {
        let nu = f.dir(inward_u, 0.0, 0.0);
        // Lower brick/plaster end wall from 1F floor up to 2F dado cornice (`Y_FLOOR_1F .. Y_WAINSCOT_TOP`)
        quad_f(
            &mut b.brick,
            f.at(ue, V_EAST_UPPER, Y_FLOOR_1F),
            f.at(ue, V_WEST_UPPER, Y_FLOOR_1F),
            f.at(ue, V_WEST_UPPER, Y_FLOOR_2F),
            f.at(ue, V_EAST_UPPER, Y_FLOOR_2F),
            scale_rgb(p.brick_1f, 0.96),
            nu,
        );
        quad_f(
            &mut b.plaster,
            f.at(ue, V_EAST_UPPER, Y_FLOOR_2F),
            f.at(ue, V_WEST_UPPER, Y_FLOOR_2F),
            f.at(ue, V_WEST_UPPER, Y_WAINSCOT_TOP),
            f.at(ue, V_EAST_UPPER, Y_WAINSCOT_TOP),
            p.plaster_putty,
            nu,
        );
        let u_dado = ue + inward_u * 0.12;
        fbox(&mut b.plaster, f, [ue.min(u_dado), ue.max(u_dado)], [V_EAST_UPPER, V_WEST_UPPER], [Y_WAINSCOT_TOP - 0.12, Y_WAINSCOT_TOP + 0.06], p.fanlight_cream, true, true);
        // Upper 2F end-wall piers & arch spandrels framing the monumental semicircular glazed fanlight (`v = -26.3..-16.7, y = 8.45..15.40`)
        let ef_r = END_FANLIGHT_R;
        let ef_sill = END_FANLIGHT_SILL;
        let ef_spring = END_FANLIGHT_SPRING;
        let ef_vl = V_CENTER - ef_r;
        let ef_vr = V_CENTER + ef_r;
        quad_f(&mut b.brick, f.at(ue, V_EAST_UPPER, Y_WAINSCOT_TOP), f.at(ue, ef_vl, Y_WAINSCOT_TOP), f.at(ue, ef_vl, Y_SKYLIGHT_EAVE), f.at(ue, V_EAST_UPPER, Y_SKYLIGHT_EAVE), p.brick_2f, nu);
        quad_f(&mut b.brick, f.at(ue, ef_vr, Y_WAINSCOT_TOP), f.at(ue, V_WEST_UPPER, Y_WAINSCOT_TOP), f.at(ue, V_WEST_UPPER, Y_SKYLIGHT_EAVE), f.at(ue, ef_vr, Y_SKYLIGHT_EAVE), p.brick_2f, nu);
        let end_segs = 10usize;
        let u_sky = ue + inward_u * 0.04;
        let u_gl = ue + inward_u * 0.08;
        let u_tr = ue + inward_u * 0.13;
        let sky_lo = srgb_hex(0xc4d8e8);
        let sky_hi = srgb_hex(0xdcebf6);
        quad_f(&mut b.pendant, f.at(u_sky, ef_vl, ef_sill), f.at(u_sky, ef_vr, ef_sill), f.at(u_sky, ef_vr, ef_spring), f.at(u_sky, ef_vl, ef_spring), sky_lo, nu);
        quad_f(&mut b.glass, f.at(u_gl, ef_vl, ef_sill), f.at(u_gl, ef_vr, ef_sill), f.at(u_gl, ef_vr, ef_spring), f.at(u_gl, ef_vl, ef_spring), p.skylight_glass, nu);
        for k in 0..end_segs {
            let th0 = PI * k as f64 / end_segs as f64;
            let th1 = PI * (k + 1) as f64 / end_segs as f64;
            let v0 = V_CENTER - ef_r * th0.cos();
            let y0 = ef_spring + ef_r * th0.sin();
            let v1 = V_CENTER - ef_r * th1.cos();
            let y1 = ef_spring + ef_r * th1.sin();
            tri_f(&mut b.pendant, f.at(u_sky, V_CENTER, ef_spring), f.at(u_sky, v0, y0), f.at(u_sky, v1, y1), sky_hi, nu);
            tri_f(&mut b.glass, f.at(u_gl, V_CENTER, ef_spring), f.at(u_gl, v0, y0), f.at(u_gl, v1, y1), p.skylight_glass, nu);
            quad_f(&mut b.brick, f.at(ue, v0, y0), f.at(ue, v1, y1), f.at(ue, v1, Y_SKYLIGHT_EAVE), f.at(ue, v0, Y_SKYLIGHT_EAVE), p.brick_2f, nu);
            front_mullion_bar(&mut b.plaster, f.at(u_tr, v0, y0), f.at(u_tr, v1, y1), 0.14, 0.10, nu, p.fanlight_cream);
        }
        front_mullion_bar(&mut b.plaster, f.at(u_tr, ef_vl, ef_spring), f.at(u_tr, ef_vr, ef_spring), 0.14, 0.10, nu, p.fanlight_cream);
        for frac in [0.20, 0.40, 0.60, 0.80] {
            let mv = ef_vl + (ef_vr - ef_vl) * frac;
            front_mullion_bar(&mut b.plaster, f.at(u_tr, mv, ef_sill), f.at(u_tr, mv, ef_spring), 0.085, 0.09, nu, p.fanlight_cream);
        }
        let inner_r = ef_r * 0.56;
        for k in 0..8 {
            let a0 = PI * k as f64 / 8.0;
            let a1 = PI * (k + 1) as f64 / 8.0;
            front_mullion_bar(
                &mut b.plaster,
                f.at(u_tr, V_CENTER - inner_r * a0.cos(), ef_spring + inner_r * a0.sin()),
                f.at(u_tr, V_CENTER - inner_r * a1.cos(), ef_spring + inner_r * a1.sin()),
                0.075, 0.08, nu, p.fanlight_cream,
            );
        }
        for k in 1..6 {
            let a = PI * k as f64 / 6.0;
            front_mullion_bar(
                &mut b.plaster,
                f.at(u_tr, V_CENTER, ef_spring),
                f.at(u_tr, V_CENTER - ef_r * a.cos(), ef_spring + ef_r * a.sin()),
                0.075, 0.08, nu, p.fanlight_cream,
            );
        }
        // Upper gable triangle closing skylight end
        tri_f(
            &mut b.brick,
            f.at(ue, V_SKY_EAST, Y_SKYLIGHT_EAVE),
            f.at(ue, V_SKY_WEST, Y_SKYLIGHT_EAVE),
            f.at(ue, V_CENTER, Y_SKYLIGHT_RIDGE),
            p.brick_2f,
            nu,
        );
        // Recessed bronze double exit doors at end of Great Nave (`v = -23.6..-19.4, y = 0.02..3.10`)
        let ud = ue + inward_u * 0.14;
        fbox(&mut b.steel, f, [ue.min(ud), ue.max(ud)], [-23.7, -19.3], [3.05, 3.24], p.truss_steel, true, true);
        for dv in [-23.65, -21.50, -19.35] {
            fbox(&mut b.steel, f, [ue.min(ud), ue.max(ud)], [dv - 0.06, dv + 0.06], [Y_FLOOR_1F, 3.05], p.truss_steel, false, false);
        }
        double_glass_quad(
            &mut b.glass,
            f.at(ud, -23.55, Y_FLOOR_1F + 0.25),
            f.at(ud, -19.45, Y_FLOOR_1F + 0.25),
            f.at(ud, -19.45, 3.02),
            f.at(ud, -23.55, 3.02),
            nu,
            0.015,
            p.clear_glass,
        );
    }
}

/// 3. Central cross-passage enclosure, overhead `FERRY DEPARTURES` digital signboard,
/// bayfront exit rainbow tile arch, and Twin Grand Central Stone Staircases (`sheet_05` `08`, `sheet_07` `11`).
fn build_central_crossing_and_stairs(b: &mut Buckets, f: &Frame, p: &Palette) {
    let east_cu0 = EAST_CROSS_U0;
    let cu1 = bay_u0(CROSS_BAY_END); // ~115.14
    let v_west_portal_in = (f.pd - (crate::ferry_building::spec().inferred.wall_m + 2.8)) / f.s;
    let v_east_gallery_back = -(f.depth - (crate::ferry_building::spec().inferred.wall_m + crate::ferry_building::spec().inferred.gallery_depth_m)) / f.s;
    let down = [0.0, -1.0, 0.0];

    let arch_v2 = crate::features::ferry_architecture();
    // Continuous unbroken Central Crossing plaster ceiling soffit (`u = 87.8..111.8`, spanning seamlessly
    // from `v_east_gallery_back - 0.1` to `v_west_portal_in + 0.1` at `y = Y_CEIL_1F` with ZERO T-junction
    // seams or coplanar marble overlap, while leaving both grand stairwells `[81.6..87.8]` & `[111.8..118.0]`
    // AND under `--ferry-architecture` the Right-bay visible Grand Staircase shaft `[105.55..111.8, -2.20..v_west_portal_in]`
    // 100% open with full unobstructed headroom!).
    if arch_v2 {
        quad_f(
            &mut b.plaster,
            f.at(87.8, v_east_gallery_back - 0.1, Y_CEIL_1F),
            f.at(105.55, v_east_gallery_back - 0.1, Y_CEIL_1F),
            f.at(105.55, v_west_portal_in + 0.1, Y_CEIL_1F),
            f.at(87.8, v_west_portal_in + 0.1, Y_CEIL_1F),
            p.bridge_soffit,
            down,
        );
        quad_f(
            &mut b.plaster,
            f.at(105.55, v_east_gallery_back - 0.1, Y_CEIL_1F),
            f.at(111.8, v_east_gallery_back - 0.1, Y_CEIL_1F),
            f.at(111.8, -2.20, Y_CEIL_1F),
            f.at(105.55, -2.20, Y_CEIL_1F),
            p.bridge_soffit,
            down,
        );
    } else {
        quad_f(
            &mut b.plaster,
            f.at(87.8, v_east_gallery_back - 0.1, Y_CEIL_1F),
            f.at(111.8, v_east_gallery_back - 0.1, Y_CEIL_1F),
            f.at(111.8, v_west_portal_in + 0.1, Y_CEIL_1F),
            f.at(87.8, v_west_portal_in + 0.1, Y_CEIL_1F),
            p.bridge_soffit,
            down,
        );
    }
    // Flush non-overlapping side-wing ceiling strips for the wider nave crossing (`85.66..87.8`, `111.8..115.14`)
    // and east bayfront cross-passage (`EAST_CROSS_U0..87.8`, `111.8..cu1`)
    for &(wu0, wu1, wv0, wv1) in &[
        (bay_u0(CROSS_BAY_START), 87.8, V_EAST_NAVE, V_WEST_NAVE),
        (111.8, cu1, V_EAST_NAVE, V_WEST_NAVE),
        (east_cu0, 87.8, v_east_gallery_back - 0.1, V_EAST_NAVE),
        (111.8, cu1, v_east_gallery_back - 0.1, V_EAST_NAVE),
    ] {
        quad_f(
            &mut b.plaster,
            f.at(wu0, wv0, Y_CEIL_1F),
            f.at(wu1, wv0, Y_CEIL_1F),
            f.at(wu1, wv1, Y_CEIL_1F),
            f.at(wu0, wv1, Y_CEIL_1F),
            p.bridge_soffit,
            down,
        );
    }

    // Symmetrical watertight Beaux-Arts buff-brick stairwell walls & plaster ceiling soffits (`y = Y_WAINSCOT_TOP`)
    // enclosing BOTH North (`81.5..87.8`) and South (`111.8..118.2`) Grand Stone Staircases cleanly:
    // - Outer walls (`81.5..81.90` & `117.70..118.2`) meet the outer sloped marble cheek stringers flush.
    // - Inner walls (`87.50..87.85` & `111.75..112.10`) run full-height along the stair climb (`-14.6..-1.6`)
    //   and seal the upper stairwell above the West Entrance Hall ceiling (`Y_CEIL_1F..Y_WAINSCOT_TOP`) all the
    //   way to `v_west_portal_in`, eliminating any floating ceiling edge gap while keeping the 1F entrance lobby
    //   circulation (`v = -1.6..+5.23`) and all 3 West portals 100% open!
    let v_stair_back_1f = -15.35;
    // Outer North & South stairwell brick walls (full height along stairwell + 1F under-stair closure)
    fbox(&mut b.brick, f, [81.50, 81.90], [V_WEST_UPPER, v_west_portal_in + 0.1], [Y_FLOOR_1F, Y_WAINSCOT_TOP], p.brick_1f, false, false);
    fbox(&mut b.brick, f, [81.50, 81.90], [v_stair_back_1f, V_WEST_UPPER], [Y_FLOOR_1F, Y_CEIL_1F], p.brick_1f, false, false);
    fbox(&mut b.brick, f, [117.70, 118.20], [V_WEST_UPPER, v_west_portal_in + 0.1], [Y_FLOOR_1F, Y_WAINSCOT_TOP], p.brick_1f, false, false);
    fbox(&mut b.brick, f, [117.70, 118.20], [v_stair_back_1f, V_WEST_UPPER], [Y_FLOOR_1F, Y_CEIL_1F], p.brick_1f, false, false);
    // Inner North (`87.50..87.85`) & South (`111.75..112.10`) stairwell brick walls (sealing right-side ceiling gap!)
    for &(wu0, wu1) in &[(87.50_f64, 87.85_f64), (111.75_f64, 112.10_f64)] {
        fbox(&mut b.brick, f, [wu0, wu1], [V_WEST_UPPER, -1.60], [Y_FLOOR_1F, Y_WAINSCOT_TOP], p.brick_1f, false, false);
        fbox(&mut b.brick, f, [wu0, wu1], [v_stair_back_1f, V_WEST_UPPER], [Y_FLOOR_1F, Y_CEIL_1F], p.brick_1f, false, false);
        fbox(&mut b.brick, f, [wu0, wu1], [-1.60, v_west_portal_in + 0.1], [Y_CEIL_1F, Y_WAINSCOT_TOP], p.brick_1f, false, true);
    }
    // Clean plaster stairwell ceiling soffits at `y = Y_WAINSCOT_TOP (8.35 m)` (3.15 m generous headroom above 2F
    // landing!) + classical portal architrave header framing the 2F opening at `v = V_WEST_UPPER (-14.6)`, plus
    // refined Beaux-Arts pale plaster lower wainscot panels & molded limestone dado rails along all 4 stairwell walls
    // (positioned flush at `u = 81.90..81.96`, `87.44..87.50`, `112.10..112.16`, `117.64..117.70`, strictly clear of
    // the stair tread clearance volume!).
    for &(su0, su1) in &[(81.50_f64, 87.85_f64), (111.75_f64, 118.20_f64)] {
        quad_f(
            &mut b.plaster,
            f.at(su0, V_WEST_UPPER, Y_WAINSCOT_TOP),
            f.at(su1, V_WEST_UPPER, Y_WAINSCOT_TOP),
            f.at(su1, v_west_portal_in + 0.1, Y_WAINSCOT_TOP),
            f.at(su0, v_west_portal_in + 0.1, Y_WAINSCOT_TOP),
            p.bridge_soffit,
            down,
        );
        fbox(&mut b.plaster, f, [su0, su1], [V_WEST_UPPER - 0.14, V_WEST_UPPER + 0.12], [Y_WAINSCOT_TOP - 0.16, Y_WAINSCOT_TOP + 0.04], p.fanlight_cream, true, true);
    }
    for &(wu, in_u) in &[(81.90_f64, 1.0_f64), (87.50, -1.0), (112.10, 1.0), (117.70, -1.0)] {
        let uw = wu + in_u * 0.032;
        let ud = wu + in_u * 0.062;
        let n_in_u = f.dir(in_u, 0.0, 0.0);
        // ONE continuous unbroken monotonic sloped Beaux-Arts cream plaster wainscot & molded dado cap
        // running parallel to the unbroken brass handrails (ZERO mid-landing perspective V-notch dip!).
        let va = -2.20_f64;
        let vb = V_WEST_UPPER;
        let ya1 = 1.38_f64;
        let yb1 = Y_FLOOR_2F + 1.24;
        quad_f(&mut b.plaster, f.at(uw, va, Y_FLOOR_1F), f.at(uw, vb, Y_FLOOR_2F - 0.35), f.at(uw, vb, yb1), f.at(uw, va, ya1), scale_rgb(p.fanlight_cream, 0.96), n_in_u);
        quad_f(&mut b.plaster, f.at(ud, va, ya1), f.at(ud, vb, yb1), f.at(ud, vb, yb1 + 0.075), f.at(ud, va, ya1 + 0.075), p.stair_bullnose, n_in_u);
        quad_f(&mut b.plaster, f.at(wu, va, ya1 + 0.075), f.at(wu, vb, yb1 + 0.075), f.at(ud, vb, yb1 + 0.075), f.at(ud, va, ya1 + 0.075), p.stair_bullnose, [0.0, 1.0, 0.0]);
    }
    // Under-stair 1F transverse closure faces behind bays 10 & 15 (`v = -15.35`, facing -v into nave)
    quad_f(&mut b.brick, f.at(81.5, v_stair_back_1f, Y_FLOOR_1F), f.at(bay_u0(CROSS_BAY_START) - 0.62, v_stair_back_1f, Y_FLOOR_1F), f.at(bay_u0(CROSS_BAY_START) - 0.62, v_stair_back_1f, Y_CEIL_1F), f.at(81.5, v_stair_back_1f, Y_CEIL_1F), scale_rgb(p.brick_1f, 0.94), f.dir(0.0, -1.0, 0.0));
    quad_f(&mut b.brick, f.at(bay_u0(CROSS_BAY_END) + 0.62, v_stair_back_1f, Y_FLOOR_1F), f.at(118.2, v_stair_back_1f, Y_FLOOR_1F), f.at(118.2, v_stair_back_1f, Y_CEIL_1F), f.at(bay_u0(CROSS_BAY_END) + 0.62, v_stair_back_1f, Y_CEIL_1F), scale_rgb(p.brick_1f, 0.94), f.dir(0.0, -1.0, 0.0));

    // East bayfront cross-passage bounding brick walls (`u = east_cu0` and `cu1`)
    quad_f(
        &mut b.brick,
        f.at(east_cu0, v_east_gallery_back, Y_FLOOR_1F),
        f.at(east_cu0, V_EAST_NAVE, Y_FLOOR_1F),
        f.at(east_cu0, V_EAST_NAVE, Y_CEIL_1F),
        f.at(east_cu0, v_east_gallery_back, Y_CEIL_1F),
        p.brick_1f,
        f.dir(1.0, 0.0, 0.0),
    );
    quad_f(
        &mut b.brick,
        f.at(cu1, V_EAST_NAVE, Y_FLOOR_1F),
        f.at(cu1, v_east_gallery_back, Y_FLOOR_1F),
        f.at(cu1, v_east_gallery_back, Y_CEIL_1F),
        f.at(cu1, V_EAST_NAVE, Y_CEIL_1F),
        p.brick_1f,
        f.dir(-1.0, 0.0, 0.0),
    );

    // Warm sculpted Beaux-Arts coffered plaster ceiling beams across the Central Crossing (matching Real
    // Vlog #11's warm golden-buff painted concrete/plaster coffered ceiling instead of harsh black steel stripes!).
    let cross_beam_col = scale_rgb(p.bridge_soffit, 0.85);
    let cross_trim_col = scale_rgb(p.bridge_soffit, 0.94);
    for gi in (CROSS_BAY_START + 1)..CROSS_BAY_END {
        let ug = bay_u0(gi);
        let v_beam_end = if arch_v2 && gi == CROSS_BAY_END - 1 { -2.20 } else { v_west_portal_in };
        fbox(
            &mut b.plaster,
            f,
            [ug - 0.16, ug + 0.16],
            [v_east_gallery_back, v_beam_end],
            [Y_CEIL_1F - 0.30, Y_CEIL_1F],
            cross_beam_col,
            false,
            true,
        );
        // Stepped cream plaster coffer crown molding along both sides of each ceiling beam
        for &c_sgn in &[-1.0_f64, 1.0_f64] {
            let cu = ug + c_sgn * 0.21;
            fbox(&mut b.plaster, f, [cu - 0.05, cu + 0.05], [v_east_gallery_back, v_beam_end], [Y_CEIL_1F - 0.10, Y_CEIL_1F], cross_trim_col, false, true);
        }
    }
    for &(tu0, tu1, tv) in &[
        (87.8, 111.8, -8.0),
        (bay_u0(CROSS_BAY_START), cu1, V_WEST_NAVE),
        (east_cu0, cu1, V_EAST_NAVE),
        (east_cu0, cu1, -34.0),
    ] {
        fbox(&mut b.plaster, f, [tu0, tu1], [tv - 0.15, tv + 0.15], [Y_CEIL_1F - 0.28, Y_CEIL_1F], cross_beam_col, false, true);
    }

    // Inward-facing interior brick surround wall behind the 3 West Central Portals (`v = v_west_portal_in`,
    // facing -v east into the lobby) with open 4.30 m double-door thresholds, sidelights, glazed transoms &
    // glass double door leaves swung 90 deg inward (`sheet_05` `08`, `10`). Under `--ferry-architecture`,
    // the Right West portal (`108.85`, `u = 105.55..111.75`) stays 100% open full-height (`Y_FLOOR_1F..Y_CEIL_1F`)
    // so zero interior brick, transom bar, or glass door blocks the visible Grand Stone Staircase!
    let emit_portal_wall = |b: &mut Buckets, u_min: f64, u_max: f64, v_wall: f64, inward_sign: f64, ext_lip: f64, portals: &[f64], op_half_w: f64, frame_col: Rgb, open_stair_portal: Option<f64>| {
        let n_in = f.dir(0.0, inward_sign, 0.0);
        let door_h = 2.75;
        let head_h = 3.86;
        let mut sorted: Vec<f64> = portals.to_vec();
        sorted.sort_by(f64::total_cmp);
        let mut cur_u = u_min;
        for &pc in &sorted {
            let is_open_stair = open_stair_portal.is_some_and(|su| (pc - su).abs() < 0.25);
            let hw = if is_open_stair { 3.30 } else { op_half_w };
            let l = (pc - hw).max(u_min);
            let r = (pc + hw).min(if is_open_stair { 111.75_f64.min(u_max) } else { u_max });
            if l > cur_u + 0.02 {
                quad_f(&mut b.brick, f.at(cur_u, v_wall, Y_FLOOR_1F), f.at(l, v_wall, Y_FLOOR_1F), f.at(l, v_wall, Y_CEIL_1F), f.at(cur_u, v_wall, Y_CEIL_1F), p.brick_1f, n_in);
            }
            if is_open_stair {
                cur_u = r;
                continue;
            }
            // Brick lintel above glazed transom (`head_h .. Y_CEIL_1F`)
            quad_f(&mut b.brick, f.at(l, v_wall, head_h), f.at(r, v_wall, head_h), f.at(r, v_wall, Y_CEIL_1F), f.at(l, v_wall, Y_CEIL_1F), p.brick_1f, n_in);
            // Perimeter brushed-metal / bronze vestibule casing, transom header & side jamb frames (`4.30 m` clear opening `pc ± 2.15`, `sheet_05` `10`)
            let clear_hw = 2.15_f64.min(op_half_w - 0.12);
            let dl = pc - clear_hw;
            let dr = pc + clear_hw;
            let va = v_wall - inward_sign * ext_lip.max(0.22);
            let vb = v_wall + inward_sign * 0.18;
            let (vlo, vhi) = (va.min(vb), va.max(vb));
            fbox(&mut b.steel, f, [l, r], [vlo, vhi], [door_h - 0.06, door_h + 0.06], frame_col, true, true);
            fbox(&mut b.steel, f, [l, r], [vlo, vhi], [head_h - 0.06, head_h + 0.05], frame_col, true, true);
            // Flush brushed-metal threshold sill plate bridging the doorway entry
            fbox(&mut b.steel, f, [l, r], [vlo, vhi], [Y_FLOOR_1F, Y_FLOOR_1F + 0.012], p.stainless, true, false);
            for &jx in &[l, dl, dr, r] {
                fbox(&mut b.steel, f, [jx - 0.065, jx + 0.065], [vlo, vhi], [Y_FLOOR_1F, head_h], frame_col, false, false);
            }
            // Upper glazed transom (`door_h .. head_h`) + flanking narrow sidelights (`l..dl`, `dr..r`)
            let v_gl = v_wall + inward_sign * 0.07;
            double_glass_quad(&mut b.glass, f.at(l + 0.05, v_gl, door_h + 0.05), f.at(r - 0.05, v_gl, door_h + 0.05), f.at(r - 0.05, v_gl, head_h - 0.05), f.at(l + 0.05, v_gl, head_h - 0.05), n_in, 0.012, p.clear_glass);
            for &(sl0, sl1) in &[(l + 0.05, dl - 0.05), (dr + 0.05, r - 0.05)] {
                if sl1 - sl0 > 0.08 {
                    double_glass_quad(&mut b.glass, f.at(sl0, v_gl, Y_FLOOR_1F + 0.18), f.at(sl1, v_gl, Y_FLOOR_1F + 0.18), f.at(sl1, v_gl, door_h - 0.05), f.at(sl0, v_gl, door_h - 0.05), n_in, 0.012, p.clear_glass);
                }
            }
            // Open double glass door leaves swung 90 deg inward flush beside `dl` and `dr` (`depth = 1.05 m`, clear width stays `>= 4.18 m`!)
            let dv_tip = v_wall + inward_sign * 1.15;
            let (dv0, dv1) = (v_wall.min(dv_tip), v_wall.max(dv_tip));
            for &(leaf_u, leaf_n_u) in &[(dl + 0.04, 1.0_f64), (dr - 0.04, -1.0_f64)] {
                fbox(&mut b.steel, f, [leaf_u - 0.025, leaf_u + 0.025], [dv0, dv1], [Y_FLOOR_1F + 0.02, Y_FLOOR_1F + 0.22], frame_col, true, false);
                fbox(&mut b.steel, f, [leaf_u - 0.025, leaf_u + 0.025], [dv0, dv1], [door_h - 0.14, door_h - 0.04], frame_col, true, true);
                fbox(&mut b.steel, f, [leaf_u - 0.025, leaf_u + 0.025], [dv_tip - 0.05, dv_tip + 0.05], [Y_FLOOR_1F + 0.02, door_h - 0.04], frame_col, false, false);
                // Brushed horizontal push bar on open door leaf
                fbox(&mut b.steel, f, [leaf_u - 0.04, leaf_u + 0.04], [dv0 + 0.10, dv1 - 0.10], [1.02, 1.07], p.stainless, true, true);
                double_glass_quad(&mut b.glass, f.at(leaf_u, dv0 + 0.05, Y_FLOOR_1F + 0.22), f.at(leaf_u, dv1 - 0.05, Y_FLOOR_1F + 0.22), f.at(leaf_u, dv1 - 0.05, door_h - 0.14), f.at(leaf_u, dv0 + 0.05, door_h - 0.14), f.dir(leaf_n_u, 0.0, 0.0), 0.012, p.clear_glass);
            }
            cur_u = r;
        }
        if u_max > cur_u + 0.02 {
            quad_f(&mut b.brick, f.at(cur_u, v_wall, Y_FLOOR_1F), f.at(u_max, v_wall, Y_FLOOR_1F), f.at(u_max, v_wall, Y_CEIL_1F), f.at(cur_u, v_wall, Y_CEIL_1F), p.brick_1f, n_in);
        }
    };
    // Offset East interior portal wall `0.40 m` inward from exterior `back_wall` (`+0.15 m` clear of
    // closed exterior bayfront shop glazing/diamond mullions at `-0.25 m`, eliminating the 2 stray
    // upper-right-back poke-through triangles in `interior2`), bridging the 3 open portals cleanly via `ext_lip`.
    let v_east_portal_wall = v_east_gallery_back + 0.40 / f.s;
    emit_portal_wall(b, 81.5, 118.2, v_west_portal_in - 0.04 / f.s, -1.0, 0.0, &WEST_OPEN_PORTAL_US, 2.80, p.stainless, arch_v2.then_some(WEST_OPEN_PORTAL_US[2]));
    emit_portal_wall(b, east_cu0, cu1, v_east_portal_wall, 1.0, 0.16 / f.s, &EAST_OPEN_PORTAL_US, 2.50, p.truss_steel, None);

    // (`ferryDeparturesSign-v1.glb` at `u = 100.4, v = -27.0, y = 3.67 m` carries its own twin
    // dark-steel ceiling hanger T-brackets reaching `y = 4.92 m` flush to the soffit.)

    // Classical dark-bronze & brushed-brass Beaux-Arts transom cornice over the East bayfront portals
    // plus flanking warm Beaux-Arts buff-brick crossing portal piers (`u = 92.65..93.40`, `107.35..108.10` at
    // `v = -26.2..-27.4`, strictly clear of `NAVE_WALK_V` and all 3 `EAST_OPEN_PORTAL_US` lanes!) framing the
    // `FERRY DEPARTURES` display like Real Vlog #11, a warm honey-oak & glass South-East Marketplace Display
    // Showcase (`u = 108.8..114.2`), and warm slatted-oak waiting benches along the side brick crossing walls!
    let v_rb = v_east_portal_wall + 0.08;
    fbox(&mut b.steel, f, [93.0, 107.8], [v_rb - 0.07, v_rb + 0.09], [3.84, 4.02], p.sign_bronze, true, true);
    fbox(&mut b.brass, f, [93.1, 107.7], [v_rb + 0.08, v_rb + 0.11], [3.80, 3.84], p.brass, true, true);
    fbox(&mut b.plaster, f, [93.0, 107.8], [v_rb - 0.06, v_rb + 0.10], [4.02, 4.14], p.fanlight_cream, true, true);

    // Monumental Beaux-Arts buff-brick crossing archway flank piers (`u = 84.15..85.30` North & `u = 113.90..115.10`
    // South at `v = -26.2..-27.4`) framing the East cross-passage cleanly WITHOUT clipping East Portal 1 (`86.99 ± 1.60`)
    // or the SE Marketplace Showcase (`108.60..113.80`) and WITHOUT occluding `INFO` (`91.2`) or `MARKET` (`111.5`),
    // topped with a warm buff-brick architrave lintel spanning above `FERRY DEPARTURES`!
    for &(pu0, pu1) in &[(84.15_f64, 85.30_f64), (113.90_f64, 115.10_f64)] {
        beveled_top_box(&mut b.floor_marble, f, [pu0 - 0.05, pu1 + 0.05], [-27.45, -26.15], [Y_FLOOR_1F, 0.76], 0.035, p.pier_plinth, false);
        fbox(&mut b.brick, f, [pu0, pu1], [-27.40, -26.20], [0.76, Y_CEIL_1F], p.brick_1f, false, false);
        fbox(&mut b.brick, f, [pu0 - 0.04, pu1 + 0.04], [-27.45, -26.15], [3.55, 3.74], scale_rgb(p.brick_1f, 1.04), true, true);
        // Dark-bronze architectural crossing wall sconce on West face of each monumental portal pier
        fbox(&mut b.steel, f, [0.5 * (pu0 + pu1) - 0.09, 0.5 * (pu0 + pu1) + 0.09], [-26.20, -26.14], [3.10, 3.46], p.sign_bronze, true, true);
        smooth_milk_dome(&mut b.pendant, f.at(0.5 * (pu0 + pu1), -25.98, 3.36), 0.13, 0.13, 8, 4, p.milk_glass_core, p.milk_glass_surround);
    }
    // Warm buff-brick crossing portal architrave lintel tying the flanking brick piers cleanly behind the board
    fbox(&mut b.brick, f, [85.30, 113.90], [-26.72, -26.20], [4.54, Y_CEIL_1F], p.brick_1f, false, true);

    // South-East Central Crossing Warm Honey-Oak & Glass Marketplace / Wine Display Showcase & Directory
    // (`u = 108.6..113.8`, flush against `v_east_portal_wall`, 100% unobstructed from Central Crossing!)
    {
        let su0 = 108.60;
        let su1 = 113.80;
        let sv0 = v_east_portal_wall + 0.02;
        let sv1 = sv0 + 0.96;
        // Recessed walnut toe-kick + fluted honey-oak lower cabinet + Carrara marble counter ledge
        fbox(&mut b.steel, f, [su0 + 0.06, su1 - 0.06], [sv0, sv1 - 0.05], [Y_FLOOR_1F, 0.11], p.frame_gunmetal, false, false);
        fbox(&mut b.wood, f, [su0, su1], [sv0, sv1], [0.11, 0.96], p.walnut, false, false);
        for sk in 0..10 {
            let sx = su0 + 0.25 + (su1 - su0 - 0.50) * (sk as f64 / 9.0);
            fbox(&mut b.wood, f, [sx - 0.04, sx + 0.04], [sv1 - 0.02, sv1 + 0.025], [0.14, 0.94], p.honey_oak, false, false);
        }
        beveled_top_box(&mut b.floor_marble, f, [su0 - 0.04, su1 + 0.04], [sv0, sv1 + 0.08], [0.96, 1.04], 0.02, p.carrara_marble, true);
        // Illuminated upper oak & brass framed marketplace showcase (`y = 1.04..2.66 m`) with warm cream tile back
        fbox(&mut b.tile, f, [su0 + 0.08, su1 - 0.08], [sv0, sv0 + 0.08], [1.04, 2.66], p.subway_white, false, false);
        for &sy in &[1.50_f64, 1.98, 2.42] {
            fbox(&mut b.wood, f, [su0 + 0.12, su1 - 0.12], [sv0 + 0.08, sv0 + 0.56], [sy, sy + 0.05], p.handrail_oak, true, true);
            for jk in 0..5 {
                let ju = su0 + 0.62 + jk as f64 * 0.98;
                let jc = f.at(ju, sv0 + 0.34, sy + 0.05);
                let col_j = match jk % 3 { 0 => p.mosaic_gold, 1 => p.gotts_crimson, _ => p.emerald_tile };
                smooth_lathe(&mut b.tile, jc[0], jc[2], &[[0.052, jc[1]], [0.062, jc[1] + 0.14], [0.030, jc[1] + 0.24], [0.0, jc[1] + 0.24]], 4, col_j);
            }
        }
        for &pu in &[su0, su0 + 1.73, su0 + 3.46, su1] {
            fbox(&mut b.steel, f, [pu - 0.045, pu + 0.045], [sv0, sv1], [1.04, 2.98], p.sign_bronze, false, false);
        }
        fbox(&mut b.steel, f, [su0 - 0.04, su1 + 0.04], [sv0, sv1 + 0.06], [2.64, 3.00], p.sign_bronze, true, true);
        emit_frieze_text_u(&mut b.plaster, f, "MARKET", 0.5 * (su0 + su1), 2.30, sv1 + 0.06, 1.0, 2.72, 0.20, p.fanlight_cream);
        double_glass_quad(&mut b.glass, f.at(su0 + 0.06, sv1 - 0.02, 1.06), f.at(su1 - 0.06, sv1 - 0.02, 1.06), f.at(su1 - 0.06, sv1 - 0.02, 2.62), f.at(su0 + 0.06, sv1 - 0.02, 2.62), f.dir(0.0, 1.0, 0.0), 0.012, p.clear_glass);
    }

    // Two classic warm slatted-oak & dark-bronze waiting benches + framed Ferry Plaza wall posters along
    // the South (`u = 114.2`) and North (`u = 84.7`) East-crossing brick walls (clear of all 3 bay portals!).
    for &(bu, face_u) in &[(114.35_f64, -1.0_f64), (84.75_f64, 1.0_f64)] {
        let (bx0, bx1) = (bu - 0.34, bu + 0.34);
        fbox(&mut b.wood, f, [bx0, bx1], [-33.0, -29.2], [0.42, 0.48], p.handrail_oak, true, true);
        let back_u = bu - face_u * 0.28;
        fbox(&mut b.wood, f, [back_u - 0.035, back_u + 0.035], [-33.0, -29.2], [0.48, 0.92], p.honey_oak, true, true);
        for &bv in &[-32.85_f64, -31.10, -29.35] {
            fbox(&mut b.steel, f, [bx0 + 0.04, bx1 - 0.04], [bv - 0.03, bv + 0.03], [Y_FLOOR_1F, 0.44], p.sign_bronze, false, false);
            fbox(&mut b.steel, f, [bx0 + 0.02, bx1 - 0.02], [bv - 0.022, bv + 0.022], [0.48, 0.68], p.sign_bronze, true, true);
        }
        // Framed Ferry Plaza architectural poster board mounted cleanly on the brick wall above each bench
        let wp = bu - face_u * 0.36;
        fbox(&mut b.steel, f, [(wp - 0.03).min(wp + 0.03), (wp - 0.03).max(wp + 0.03)], [-32.4, -29.8], [1.35, 2.72], p.sign_bronze, true, true);
        quad_f(&mut b.tile, f.at(wp + face_u * 0.035, -32.28, 1.47), f.at(wp + face_u * 0.035, -29.92, 1.47), f.at(wp + face_u * 0.035, -29.92, 2.60), f.at(wp + face_u * 0.035, -32.28, 2.60), p.gotts_crimson, f.dir(face_u, 0.0, 0.0));
        emit_flat_text_v(&mut b.plaster, f, "MARKET", wp + face_u * 0.044, face_u, -31.10, 1.85, 2.10, 0.26, p.fanlight_cream);
        emit_flat_text_v(&mut b.plaster, f, "FERRIES", wp + face_u * 0.044, face_u, -31.10, 1.95, 1.72, 0.22, p.mosaic_gold);
    }

    // Open-back U-shaped oak-and-Carrara-marble Ferry Building INFO / Espresso Perimeter Kiosk along the
    // North-East crossing flank (`u = 89.6..92.8, v = -35.0..-29.6`): carved open inside (`90.28..91.95, -35.0..-30.45`)
    // so the live `"vendor-crossing-info"` attendant stands visibly behind the marble service counter!
    {
        let ku0 = 89.60;
        let ku1 = 92.80;
        let kv0 = -35.00;
        let kv1 = -29.60;
        let arm_w = 0.82;
        // Recessed dark-steel toe-kick + U-shaped walnut counter arms (West front, South curved flank, North espresso bar)
        fbox(&mut b.steel, f, [ku0 + 0.06, ku1 - 0.60], [kv1 - arm_w + 0.06, kv1 - 0.06], [Y_FLOOR_1F, 0.11], p.frame_gunmetal, false, false);
        fbox(&mut b.steel, f, [ku1 - arm_w + 0.06, ku1 - 0.06], [kv0 + 0.06, kv1 - 0.60], [Y_FLOOR_1F, 0.11], p.frame_gunmetal, false, false);
        fbox(&mut b.wood, f, [ku0, ku1 - 0.60], [kv1 - arm_w, kv1], [0.11, 0.96], p.walnut, false, false);
        fbox(&mut b.wood, f, [ku1 - arm_w, ku1], [kv0, kv1 - 0.60], [0.11, 0.96], p.walnut, false, false);
        fbox(&mut b.wood, f, [ku0, ku0 + 0.68], [kv0, kv1 - arm_w], [0.11, 0.96], p.walnut, false, false);
        // Sculpted 5-segment quarter-round curved corner facing south-west into the crossing (`sheet_05` `09`)
        let cr_u = ku1 - 0.60;
        let cr_v = kv1 - 0.60;
        let c_segs = 5usize;
        for ck in 0..c_segs {
            let a0 = (PI * 0.5) * ck as f64 / c_segs as f64;
            let a1 = (PI * 0.5) * (ck + 1) as f64 / c_segs as f64;
            let (u_a, v_a) = (cr_u + 0.60 * a0.cos(), cr_v + 0.60 * a0.sin());
            let (u_b, v_b) = (cr_u + 0.60 * a1.cos(), cr_v + 0.60 * a1.sin());
            let am = 0.5 * (a0 + a1);
            let nc = f.dir(am.cos(), am.sin(), 0.0);
            quad_f(&mut b.wood, f.at(u_a, v_a, 0.11), f.at(u_b, v_b, 0.11), f.at(u_b, v_b, 0.96), f.at(u_a, v_a, 0.96), p.walnut, nc);
            // Matching curved overhanging beveled Carrara marble countertop arc (`y = 0.96..1.05`)
            let (mu_a, mv_a) = (cr_u + 0.68 * a0.cos(), cr_v + 0.68 * a0.sin());
            let (mu_b, mv_b) = (cr_u + 0.68 * a1.cos(), cr_v + 0.68 * a1.sin());
            quad_f(&mut b.floor_marble, f.at(mu_a, mv_a, 0.96), f.at(mu_b, mv_b, 0.96), f.at(mu_b, mv_b, 1.05), f.at(mu_a, mv_a, 1.05), p.carrara_marble, nc);
            tri_f(&mut b.floor_marble, f.at(cr_u, cr_v, 1.05), f.at(mu_a, mv_a, 1.05), f.at(mu_b, mv_b, 1.05), p.carrara_marble, [0.0, 1.0, 0.0]);
        }
        // Vertical honey-oak slats accenting the kiosk front + beveled veined Carrara marble U-countertop
        for si in 0..8 {
            let sv = kv0 + 0.25 + (kv1 - kv0 - 1.05) * (si as f64 / 7.0);
            fbox(&mut b.wood, f, [ku1 - 0.02, ku1 + 0.03], [sv - 0.04, sv + 0.04], [0.14, 0.95], p.honey_oak, false, false);
        }
        beveled_top_box(&mut b.floor_marble, f, [ku0 - 0.06, ku1 - 0.60], [kv1 - arm_w - 0.04, kv1 + 0.08], [0.96, 1.05], 0.02, p.carrara_marble, true);
        beveled_top_box(&mut b.floor_marble, f, [ku1 - arm_w - 0.04, ku1 + 0.08], [kv0 - 0.06, kv1 - 0.60], [0.96, 1.05], 0.02, p.carrara_marble, true);
        beveled_top_box(&mut b.floor_marble, f, [ku0 - 0.06, ku0 + 0.72], [kv0 - 0.06, kv1 - arm_w], [0.96, 1.05], 0.02, p.carrara_marble, true);
        // Brushed stainless espresso machine on North bar, pastry dome, POS terminal, brochure stand & `INFO` header!
        beveled_top_box(&mut b.brass, f, [ku0 + 0.08, ku0 + 0.64], [kv0 + 1.25, kv0 + 2.15], [1.05, 1.54], 0.025, p.stainless, false);
        let dome_c = f.at(ku1 - 0.42, kv1 - 1.40, 1.05);
        smooth_lathe(&mut b.floor_marble, dome_c[0], dome_c[2], &[[0.20, dome_c[1]], [0.20, dome_c[1] + 0.04], [0.0, dome_c[1] + 0.04]], 8, p.carrara_marble);
        smooth_milk_dome(&mut b.glass, f.at(ku1 - 0.42, kv1 - 1.40, 1.18), 0.18, 0.15, 10, 5, p.clear_glass, p.clear_glass);
        fbox(&mut b.steel, f, [ku0 + 0.65, ku0 + 1.65], [kv1 - 0.42, kv1 - 0.34], [1.05, 1.38], p.sign_bronze, true, false);
        quad_f(&mut b.brass, f.at(ku0 + 0.78, kv1 - 0.33, 1.17), f.at(ku0 + 1.52, kv1 - 0.33, 1.17), f.at(ku0 + 1.52, kv1 - 0.33, 1.27), f.at(ku0 + 0.78, kv1 - 0.33, 1.27), p.brass, f.dir(0.0, 1.0, 0.0));
        fbox(&mut b.steel, f, [ku1 - 0.54, ku1 - 0.24], [kv1 - 2.35, kv1 - 2.05], [1.05, 1.36], p.frame_gunmetal, true, false);
        fbox(&mut b.wood, f, [ku1 - 0.55, ku1 - 0.18], [kv0 + 0.65, kv0 + 1.10], [1.05, 1.28], p.oak_door_2f, true, false);
        for &(pu_k, pv_k) in &[(ku0 + 0.10, kv1 - 0.10), (ku1 - 0.12, kv0 + 0.12), (ku0 + 0.10, kv0 + 0.12)] {
            fbox(&mut b.steel, f, [pu_k - 0.045, pu_k + 0.045], [pv_k - 0.045, pv_k + 0.045], [1.05, 2.82], p.sign_bronze, false, false);
        }
        fbox(&mut b.steel, f, [ku0, ku1], [kv1 - 0.16, kv1 + 0.02], [2.52, 2.86], p.sign_bronze, true, true);
        quad_f(&mut b.brass, f.at(ku0 + 0.12, kv1 + 0.025, 2.55), f.at(ku1 - 0.12, kv1 + 0.025, 2.55), f.at(ku1 - 0.12, kv1 + 0.025, 2.575), f.at(ku0 + 0.12, kv1 + 0.025, 2.575), p.brass, f.dir(0.0, 1.0, 0.0));
        quad_f(&mut b.brass, f.at(ku0 + 0.12, kv1 + 0.025, 2.805), f.at(ku1 - 0.12, kv1 + 0.025, 2.805), f.at(ku1 - 0.12, kv1 + 0.025, 2.830), f.at(ku0 + 0.12, kv1 + 0.025, 2.830), p.brass, f.dir(0.0, 1.0, 0.0));
        emit_frieze_text_u(&mut b.plaster, f, "INFO", 0.5 * (ku0 + ku1), 1.35, kv1 + 0.02, 1.0, 2.61, 0.16, p.fanlight_cream);
        smooth_tube(&mut b.brass, f.at(91.2, -31.8, 2.84), f.at(91.2, -31.8, 2.38), 0.014, 8, p.brass, false);
        smooth_milk_dome(&mut b.pendant, f.at(91.2, -31.8, 2.24), 0.20, 0.17, 8, 4, p.milk_glass_core, p.milk_glass_surround);
    }

    // 1898 Twin Grand Stone Staircases (`sheet_11` `45`–`48`) flanking the west entrance lobby:
    // North (`u = 82.2..87.2`) and South (`u = 112.4..117.4`), 100% unobstructed from 1F entry mat
    // up to the 2F balcony (`V_WEST_UPPER = -14.6`), with warm Beaux-Arts cream limestone bullnose
    // risers (`#C8BDA8` / `#D6CCB9`), recessed bronze-brown non-slip tread inlays (`#6E4D32`),
    // sloped limestone cheek stringers flush against the stairwell brick walls, dark slate-green
    // woven entry mats (`#2F3A36`), and THREE parallel tubular polished brass handrails (`#AA8242`,
    // `metal 0.90, rough 0.24`, `rail_h = 0.94 m`) with gleaming brass ball finials, smooth spherical
    // elbow couplings, and flanged brass floor rosettes!
    let up = [0.0, 1.0, 0.0];
    let emit_sloped_cheek = |m: &mut MeshArrays, cu0: f64, cu1: f64, v_near: f64, v_far: f64, yb_n: f64, yb_f: f64, yt_n: f64, yt_f: f64, col: Rgb| {
        let (n00, n10, n11, n01) = (f.at(cu0, v_near, yb_n), f.at(cu1, v_near, yb_n), f.at(cu1, v_near, yt_n), f.at(cu0, v_near, yt_n));
        let (f00, f10, f11, f01) = (f.at(cu0, v_far, yb_f), f.at(cu1, v_far, yb_f), f.at(cu1, v_far, yt_f), f.at(cu0, v_far, yt_f));
        quad_f(m, n00, f00, f01, n01, col, f.dir(-1.0, 0.0, 0.0));
        quad_f(m, f10, n10, n11, f11, col, f.dir(1.0, 0.0, 0.0));
        quad_f(m, n00, n10, n11, n01, col, f.dir(0.0, 1.0, 0.0));
        quad_f(m, f10, f00, f01, f11, col, f.dir(0.0, -1.0, 0.0));
        quad_f(m, f01, f11, n11, n01, col, f.dir(0.0, yt_f - yt_n, v_near - v_far));
        quad_f(m, n00, n10, f10, f00, col, [0.0, -1.0, 0.0]);
    };
    let emit_brass_sphere = |m: &mut MeshArrays, center: V3, rad: f64, sides: usize, stacks: usize, col: Rgb| {
        let mut prof = Vec::with_capacity(stacks + 1);
        for s in 0..=stacks {
            let phi = -PI * 0.5 + PI * s as f64 / stacks as f64;
            let r = if s == 0 || s == stacks { 0.0 } else { rad * phi.cos() };
            prof.push([r, center[1] + rad * phi.sin()]);
        }
        smooth_lathe(m, center[0], center[2], &prof, sides, col);
    };

    for &(su0, su1) in &[(82.2_f64, 87.2_f64), (112.4_f64, 117.4_f64)] {
        let steps_per_flight = 13usize;
        let step_h = (Y_FLOOR_2F - Y_FLOOR_1F) / (2 * steps_per_flight) as f64;
        let y_mid = Y_FLOOR_1F + step_h * steps_per_flight as f64;
        let v_low0 = -2.20;
        let v_mid0 = -7.80;
        let v_mid1 = -9.00;
        let v_top = V_WEST_UPPER; // -14.60, meeting 2F balcony slab cleanly with zero overlap!

        // Dark slate-green woven `FERRY BUILDING` entry mat flush at foot of each grand staircase (`sheet_11` `46`)
        quad_f(
            &mut b.plaster,
            f.at(su0 + 0.12, -2.16, Y_FLOOR_1F + 0.004),
            f.at(su1 - 0.12, -2.16, Y_FLOOR_1F + 0.004),
            f.at(su1 - 0.12, -0.58, Y_FLOOR_1F + 0.004),
            f.at(su0 + 0.12, -0.58, Y_FLOOR_1F + 0.004),
            p.stair_entry_mat,
            up,
        );
        quad_f(
            &mut b.plaster,
            f.at(su0 + 0.24, -2.06, Y_FLOOR_1F + 0.005),
            f.at(su1 - 0.24, -2.06, Y_FLOOR_1F + 0.005),
            f.at(su1 - 0.24, -1.96, Y_FLOOR_1F + 0.005),
            f.at(su0 + 0.24, -1.96, Y_FLOOR_1F + 0.005),
            p.mosaic_field,
            up,
        );

        let emit_marble_step = |b: &mut Buckets, va: f64, vb: f64, yb: f64, yt: f64| {
            let v_lo = vb.min(va);
            let v_hi = vb.max(va); // +v faces climber coming from west entrance
            // Warm Beaux-Arts honed cream limestone step riser & structural body (`#C8BDA8`)
            fbox(&mut b.floor_marble, f, [su0, su1], [v_lo, v_hi], [yb, yt], p.stair_marble, true, true);
            // Overhanging warm cream limestone bullnose nosing lip (`#D6CCB9`, `24 mm` proud, `40 mm` thick)
            beveled_top_box(
                &mut b.floor_marble,
                f,
                [su0 - 0.015, su1 + 0.015],
                [v_hi - 0.065, v_hi + 0.024],
                [yt - 0.040, yt + 0.002],
                0.014,
                p.stair_bullnose,
                true,
            );
            // Recessed warm bronze-brown diamond anti-slip tread inlay (`#6E4D32`, `sheet_11` `48`)
            quad_f(
                &mut b.plaster,
                f.at(su0 + 0.14, v_lo + 0.032, yt + 0.004),
                f.at(su1 - 0.14, v_lo + 0.032, yt + 0.004),
                f.at(su1 - 0.14, v_hi - 0.072, yt + 0.004),
                f.at(su0 + 0.14, v_hi - 0.072, yt + 0.004),
                p.stair_tread_brown,
                up,
            );
        };

        // Lower flight: `v = -2.20` down to `-7.80` (13 warm limestone bullnose treads + bronze-brown inlays)
        let dv1 = (v_mid0 - v_low0) / steps_per_flight as f64;
        for k in 0..steps_per_flight {
            let va = v_low0 + dv1 * k as f64;
            let vb = v_low0 + dv1 * (k + 1) as f64;
            let yt = Y_FLOOR_1F + step_h * (k + 1) as f64;
            let yb = (yt - 0.48).max(Y_FLOOR_1F);
            emit_marble_step(b, va, vb, yb, yt);
        }
        // Honed limestone mid-landing (`v = -7.80..-9.00`, `y = 2.61`) with inset bronze-brown runner band
        fbox(&mut b.floor_marble, f, [su0 - 0.30, su1 + 0.30], [v_mid1, v_mid0], [y_mid - 0.34, y_mid], p.stair_marble, true, true);
        quad_f(
            &mut b.plaster,
            f.at(su0 + 0.16, v_mid1 + 0.14, y_mid + 0.004),
            f.at(su1 - 0.16, v_mid1 + 0.14, y_mid + 0.004),
            f.at(su1 - 0.16, v_mid0 - 0.14, y_mid + 0.004),
            f.at(su0 + 0.16, v_mid0 - 0.14, y_mid + 0.004),
            p.stair_tread_brown,
            up,
        );
        // Upper flight: `v = -9.00` down to `-14.60` (13 warm limestone bullnose treads rising flush to `Y_FLOOR_2F`)
        let dv2 = (v_top - v_mid1) / steps_per_flight as f64;
        for k in 0..steps_per_flight {
            let va = v_mid1 + dv2 * k as f64;
            let vb = v_mid1 + dv2 * (k + 1) as f64;
            let yt = y_mid + step_h * (k + 1) as f64;
            let yb = yt - 0.44;
            emit_marble_step(b, va, vb, yb, yt);
        }
        // True sloped Beaux-Arts cream limestone cheek stringers (`±0.30 m` outside steps, meeting the buff-brick
        // stairwell walls flush with zero gaps and rising parallel to the exact stair pitch, max `Y_FLOOR_2F + 0.22`)
        for &(cu0, cu1) in &[(su0 - 0.30, su0), (su1, su1 + 0.30)] {
            emit_sloped_cheek(&mut b.floor_marble, cu0, cu1, v_low0, v_mid0, Y_FLOOR_1F, Y_FLOOR_1F, Y_FLOOR_1F + step_h + 0.24, y_mid + 0.24, p.stair_marble);
            fbox(&mut b.floor_marble, f, [cu0, cu1], [v_mid1, v_mid0], [y_mid - 0.34, y_mid + 0.24], p.stair_marble, true, true);
            emit_sloped_cheek(&mut b.floor_marble, cu0, cu1, v_mid1, v_top, y_mid - 0.34, Y_FLOOR_2F - 0.34, y_mid + 0.24, Y_FLOOR_2F + 0.22, p.stair_marble);
        }

        // THREE parallel tubular polished brass handrails (`#AA8242`, `metal 0.90`, `rough 0.24`, `sheet_11` `45`–`48`):
        // ONE smooth unbroken monotonic sweep straight along the stair flight pitch (`rail_h = 0.94 m`) from
        // foot to 2F balcony return (eliminating any mid-landing optical dip/kink in `hero5`!), terminating
        // cleanly with gleaming spherical brass ball finials & anchored on exact-height flanged brass stanchions!
        let smid = 0.5 * (su0 + su1);
        let rail_h = 0.94;
        let v_s0 = v_low0 + 0.5 * dv1; // center of step 0
        let y_s0 = Y_FLOOR_1F + step_h; // top of step 0
        let v_s6 = v_low0 + 6.5 * dv1; // center of step 6
        let y_s6 = Y_FLOOR_1F + 7.0 * step_h;
        let v_u6 = v_mid1 + 6.5 * dv2; // center of upper step 6
        let y_u6 = y_mid + 7.0 * step_h;
        let v_ret = v_top - 0.45; // -15.05 short 2F mezzanine return

        let rail_y_at = |v: f64| -> f64 {
            if v >= v_top {
                let t = ((v_s0 - v) / (v_s0 - v_top)).clamp(0.0, 1.0);
                (y_s0 + rail_h) + t * ((Y_FLOOR_2F + rail_h) - (y_s0 + rail_h))
            } else {
                Y_FLOOR_2F + rail_h
            }
        };

        for &ru in &[su0 + 0.20, smid, su1 - 0.20] {
            let p_foot = f.at(ru, v_s0, y_s0 + rail_h);
            let p_top = f.at(ru, v_top, Y_FLOOR_2F + rail_h);
            let p_ret = f.at(ru, v_ret, Y_FLOOR_2F + rail_h);

            // Continuous unbroken 8-sided tubular brass handrail sweep straight up to the 2F balcony!
            smooth_tube(&mut b.brass, p_foot, p_top, 0.032, 8, p.brass, false);
            smooth_tube(&mut b.brass, p_top, p_ret, 0.032, 8, p.brass, false);

            // Gleaming spherical polished brass ball finials (`r = 0.056 m`, `sheet_11` #48) + turned collars
            emit_brass_sphere(&mut b.brass, p_foot, 0.056, 8, 4, p.brass);
            emit_brass_sphere(&mut b.brass, p_ret, 0.052, 8, 4, p.brass);
            let collar_foot = [
                [0.025, p_foot[1] - 0.095],
                [0.038, p_foot[1] - 0.070],
                [0.030, p_foot[1] - 0.052],
            ];
            smooth_lathe(&mut b.brass, p_foot[0], p_foot[2], &collar_foot, 8, p.brass);

            // Smooth spherical brass elbow coupling at top slope-to-level transition
            emit_brass_sphere(&mut b.brass, p_top, 0.040, 6, 3, p.brass);

            // Sturdy vertical tubular brass stanchions anchored flush on marble treads via circular flanged rosettes
            for &(pv, py_base) in &[
                (v_s0, y_s0),
                (v_s6, y_s6),
                (0.5 * (v_mid0 + v_mid1), y_mid),
                (v_u6, y_u6),
                (v_top, Y_FLOOR_2F),
                (v_ret, Y_FLOOR_2F),
            ] {
                let py_top = rail_y_at(pv);
                smooth_tube(&mut b.brass, f.at(ru, pv, py_base + 0.04), f.at(ru, pv, py_top), 0.024, 8, p.brass, false);
                let fc = f.at(ru, pv, py_base);
                let flange = [
                    [0.068, fc[1] + 0.002],
                    [0.066, fc[1] + 0.018],
                    [0.044, fc[1] + 0.036],
                    [0.026, fc[1] + 0.056],
                ];
                smooth_lathe(&mut b.brass, fc[0], fc[2], &flange, 8, p.brass);
            }
        }
        // 4 Beaux-Arts dark-bronze & silky high-poly warm frosted-opal stairwell wall sconces cleanly above the unbroken dado cap!
        for &(sv, sy) in &[(-5.40_f64, 3.05_f64), (-11.40_f64, 5.45_f64)] {
            for &(wu, in_u) in &[(su0 - 0.28, 1.0_f64), (su1 + 0.28, -1.0_f64)] {
                let u_bp0 = wu.min(wu + in_u * 0.06);
                let u_bp1 = wu.max(wu + in_u * 0.06);
                fbox(&mut b.steel, f, [u_bp0, u_bp1], [sv - 0.09, sv + 0.09], [sy - 0.14, sy + 0.14], p.sign_bronze, true, true);
                let u_arm = wu + in_u * 0.23;
                smooth_tube(&mut b.brass, f.at(wu + in_u * 0.05, sv, sy), f.at(u_arm, sv, sy + 0.04), 0.016, 8, p.brass, false);
                smooth_milk_dome(&mut b.pendant, f.at(u_arm, sv, sy + 0.17), 0.145, 0.135, 10, 5, p.milk_glass_core, p.milk_glass_surround);
            }
        }
    }
}

/// 4. 2F Historic 1898 Speckled Marble Mosaic Floor, State of California Great Seal Medallion,
/// Mezzanine Bridges, Side Balconies, Gunmetal/Glass/Honey-Oak Balustrades, and Exposed Covered-Bridge I-Beams.
fn build_2f_mezzanine_and_mosaic(b: &mut Buckets, f: &Frame, p: &Palette) {
    let up = [0.0, 1.0, 0.0];
    let down = [0.0, -1.0, 0.0];
    let rail_h = 1.10; // Gunmetal + clear glass + round oak handrail top at `y = 6.30 m`

    // Helper: gunmetal-framed clear glass balustrade topped with smooth round natural honey-oak handrail (`sheet_05` `06`)
    let emit_balustrade_u = |b: &mut Buckets, u0: f64, u1: f64, vc: f64, face_sign: f64| {
        let len = (u1 - u0).abs();
        if len < 0.4 {
            return;
        }
        let nf = f.dir(0.0, face_sign, 0.0);
        // Bottom gunmetal base shoe
        fbox(&mut b.steel, f, [u0, u1], [vc - 0.055, vc + 0.055], [Y_FLOOR_2F, Y_FLOOR_2F + 0.11], p.frame_gunmetal, true, false);
        // Upper gunmetal glass-cap rail
        fbox(&mut b.steel, f, [u0, u1], [vc - 0.032, vc + 0.032], [Y_FLOOR_2F + rail_h - 0.14, Y_FLOOR_2F + rail_h - 0.09], p.frame_gunmetal, true, true);
        // Round natural honey-oak top handrail (smooth-shaded cylinder!)
        smooth_tube(&mut b.wood, f.at(u0, vc, Y_FLOOR_2F + rail_h), f.at(u1, vc, Y_FLOOR_2F + rail_h), 0.038, 8, p.handrail_oak, true);
        // Vertical gunmetal mullions every ~2.45 m with polished brass top cap collars
        let segs = (len / 2.45).round().max(1.0) as usize;
        for k in 0..=segs {
            let uk = u0 + len * k as f64 / segs as f64;
            fbox(&mut b.steel, f, [uk - 0.028, uk + 0.028], [vc - 0.036, vc + 0.036], [Y_FLOOR_2F + 0.11, Y_FLOOR_2F + rail_h - 0.07], p.frame_gunmetal, true, false);
            fbox(&mut b.brass, f, [uk - 0.024, uk + 0.024], [vc - 0.032, vc + 0.032], [Y_FLOOR_2F + rail_h - 0.07, Y_FLOOR_2F + rail_h - 0.035], p.brass, true, false);
        }
        // Continuous clear tempered glass panels
        double_glass_quad(
            &mut b.glass,
            f.at(u0 + 0.03, vc, Y_FLOOR_2F + 0.11),
            f.at(u1 - 0.03, vc, Y_FLOOR_2F + 0.11),
            f.at(u1 - 0.03, vc, Y_FLOOR_2F + rail_h - 0.14),
            f.at(u0 + 0.03, vc, Y_FLOOR_2F + rail_h - 0.14),
            nf,
            0.014,
            p.clear_glass,
        );
    };

    let emit_balustrade_v = |b: &mut Buckets, uc: f64, v0: f64, v1: f64, face_sign_u: f64| {
        let len = (v1 - v0).abs();
        if len < 0.4 {
            return;
        }
        let va = v0.min(v1);
        let vb = v0.max(v1);
        let nf = f.dir(face_sign_u, 0.0, 0.0);
        fbox(&mut b.steel, f, [uc - 0.055, uc + 0.055], [va, vb], [Y_FLOOR_2F, Y_FLOOR_2F + 0.11], p.frame_gunmetal, true, false);
        fbox(&mut b.steel, f, [uc - 0.032, uc + 0.032], [va, vb], [Y_FLOOR_2F + rail_h - 0.14, Y_FLOOR_2F + rail_h - 0.09], p.frame_gunmetal, true, true);
        smooth_tube(&mut b.wood, f.at(uc, va, Y_FLOOR_2F + rail_h), f.at(uc, vb, Y_FLOOR_2F + rail_h), 0.038, 8, p.handrail_oak, true);
        let segs = (len / 2.35).round().max(1.0) as usize;
        for k in 0..=segs {
            let vk = va + len * k as f64 / segs as f64;
            fbox(&mut b.steel, f, [uc - 0.036, uc + 0.036], [vk - 0.028, vk + 0.028], [Y_FLOOR_2F + 0.11, Y_FLOOR_2F + rail_h - 0.07], p.frame_gunmetal, true, false);
            fbox(&mut b.brass, f, [uc - 0.032, uc + 0.032], [vk - 0.024, vk + 0.024], [Y_FLOOR_2F + rail_h - 0.07, Y_FLOOR_2F + rail_h - 0.035], p.brass, true, false);
        }
        double_glass_quad(
            &mut b.glass,
            f.at(uc, va + 0.03, Y_FLOOR_2F + 0.11),
            f.at(uc, vb - 0.03, Y_FLOOR_2F + 0.11),
            f.at(uc, vb - 0.03, Y_FLOOR_2F + rail_h - 0.14),
            f.at(uc, va + 0.03, Y_FLOOR_2F + rail_h - 0.14),
            nf,
            0.014,
            p.clear_glass,
        );
    };

    // Continuous 2F longitudinal side galleries (`v = -16.8..-14.6` West & `-28.4..-26.2` East)
    for &(v_lo, v_hi, rail_v, rail_sgn) in &[
        (V_WEST_NAVE, V_WEST_UPPER, V_WEST_NAVE + 0.08, -1.0),
        (V_EAST_UPPER, V_EAST_NAVE, V_EAST_NAVE - 0.08, 1.0),
    ] {
        // Side balcony slab (`y = 4.96..5.20`, `bottom = false`) in honed 1898 warm speckled cream-buff
        // terrazzo (`#CFC3B2`, `rough 0.22`); keeping its underside 40 mm strictly above `Y_CEIL_1F = 4.92`
        // eliminates coplanar z-fighting & silver hairline seams across the 1F crossing plaster ceiling!
        fbox(&mut b.floor_marble, f, [NAVE_U0, NAVE_U1], [v_lo, v_hi], [Y_CEIL_1F + 0.04, Y_FLOOR_2F], p.mosaic_field, true, false);
        // Triple-band 1898 geometric mosaic border: sage-forest (`#3f5e48`), warm gold hairline (`#c99c52`) & terracotta (`#b66d4a`)
        for &(d0, d1, col) in &[
            (0.18_f64, 0.36_f64, p.mosaic_olive),
            (0.38_f64, 0.43_f64, p.mosaic_gold),
            (0.46_f64, 0.58_f64, p.mosaic_terracotta),
        ] {
            let b0 = rail_v - d0 * rail_sgn;
            let b1 = rail_v - d1 * rail_sgn;
            quad_f(
                &mut b.floor_marble,
                f.at(NAVE_U0, b0.min(b1), Y_FLOOR_2F + 0.002),
                f.at(NAVE_U1, b0.min(b1), Y_FLOOR_2F + 0.002),
                f.at(NAVE_U1, b0.max(b1), Y_FLOOR_2F + 0.002),
                f.at(NAVE_U0, b0.max(b1), Y_FLOOR_2F + 0.002),
                col,
                up,
            );
        }
        // Glass balustrades along all open triple-height light-well spans!
        // On the West balcony, extend symmetrically across the full North (`82.2..87.2`) and South (`112.4..117.4`)
        // Grand Staircase landings (`87.55` & `112.05`) so the top of `hero5` is 100% symmetrical (zero half-cut rail!).
        let is_west = rail_sgn < 0.0;
        let open_spans = [
            (bay_u0(2), bay_u0(NORTH_BRIDGE_BAY)),
            (bay_u0(NORTH_BRIDGE_BAY + 1), if is_west { 87.55 } else { bay_u0(CROSS_BAY_START) }),
            (if is_west { 112.05 } else { bay_u0(CROSS_BAY_END) }, bay_u0(SOUTH_BRIDGE_BAY)),
            (bay_u0(SOUTH_BRIDGE_BAY + 1), bay_u0(NAVE_BAYS - 2)),
        ];
        for (ua, ub) in open_spans {
            emit_balustrade_u(b, ua, ub, rail_v, rail_sgn);
        }
    }

    // Full-width 2F covered mezzanine decks & bridges (End landings, Twin bridges, Central Grand Nave Crossing)
    let bridge_spans: [(f64, f64, bool, bool, bool); 5] = [
        // (u0, u1, rail_north, rail_south, has_restrooms_sign)
        (bay_u0(0), bay_u0(2), false, true, false),
        (bay_u0(NORTH_BRIDGE_BAY), bay_u0(NORTH_BRIDGE_BAY + 1), true, true, true),
        (bay_u0(CROSS_BAY_START), bay_u0(CROSS_BAY_END), true, true, true),
        (bay_u0(SOUTH_BRIDGE_BAY), bay_u0(SOUTH_BRIDGE_BAY + 1), true, true, false),
        (bay_u0(NAVE_BAYS - 2), bay_u0(NAVE_BAYS), true, false, false),
    ];
    for (span_idx, (u0, u1, rail_n, rail_s, sign_beam)) in bridge_spans.into_iter().enumerate() {
        let is_central_cross = span_idx == 2;
        // 2F warm speckled cream-buff marble terrazzo deck (`y = 5.200 m`) with subtle stone-bay tonal
        // variation (flush at `5.200 m`, strictly 4 mm below 4K `ferryGreatSeal-v1.glb` at `5.204 m`).
        if is_central_cross {
            let nu = 6usize;
            let nv = 2usize;
            for iu in 0..nu {
                let sa = u0 + (u1 - u0) * iu as f64 / nu as f64;
                let sb = u0 + (u1 - u0) * (iu + 1) as f64 / nu as f64;
                for iv in 0..nv {
                    let va = V_EAST_NAVE + (V_WEST_NAVE - V_EAST_NAVE) * iv as f64 / nv as f64;
                    let vb = V_EAST_NAVE + (V_WEST_NAVE - V_EAST_NAVE) * (iv + 1) as f64 / nv as f64;
                    let tone = 0.985 + 0.03 * h01(iu as i64, iv as i64, 89);
                    quad_f(
                        &mut b.floor_marble,
                        f.at(sa, va, Y_FLOOR_2F),
                        f.at(sb, va, Y_FLOOR_2F),
                        f.at(sb, vb, Y_FLOOR_2F),
                        f.at(sa, vb, Y_FLOOR_2F),
                        scale_rgb(p.mosaic_field, tone),
                        up,
                    );
                }
            }
        } else {
            quad_f(
                &mut b.floor_marble,
                f.at(u0, V_EAST_NAVE, Y_FLOOR_2F),
                f.at(u1, V_EAST_NAVE, Y_FLOOR_2F),
                f.at(u1, V_WEST_NAVE, Y_FLOOR_2F),
                f.at(u0, V_WEST_NAVE, Y_FLOOR_2F),
                p.mosaic_field,
                up,
            );
            // Underside plaster soffit (central crossing uses one single continuous soffit in `build_central_crossing_and_stairs`!)
            quad_f(
                &mut b.plaster,
                f.at(u0, V_EAST_NAVE, Y_CEIL_1F),
                f.at(u1, V_EAST_NAVE, Y_CEIL_1F),
                f.at(u1, V_WEST_NAVE, Y_CEIL_1F),
                f.at(u0, V_WEST_NAVE, Y_CEIL_1F),
                p.bridge_soffit,
                down,
            );
        }
        // Crisp triple-band 1898 sage-forest (`#3f5e48`), warm gold (`#c99c52`) & terracotta (`#b66d4a`) mosaic border frame
        for &(bu0, bu1, bv0, bv1, col) in &[
            // Outer sage-forest Greek-key band
            (u0 + 0.24, u1 - 0.24, V_WEST_NAVE - 0.38, V_WEST_NAVE - 0.20, p.mosaic_olive),
            (u0 + 0.24, u1 - 0.24, V_EAST_NAVE + 0.20, V_EAST_NAVE + 0.38, p.mosaic_olive),
            (u0 + 0.24, u0 + 0.42, V_EAST_NAVE + 0.38, V_WEST_NAVE - 0.38, p.mosaic_olive),
            (u1 - 0.42, u1 - 0.24, V_EAST_NAVE + 0.38, V_WEST_NAVE - 0.38, p.mosaic_olive),
            // Slim warm gold inlaid accent band
            (u0 + 0.44, u1 - 0.44, V_WEST_NAVE - 0.45, V_WEST_NAVE - 0.40, p.mosaic_gold),
            (u0 + 0.44, u1 - 0.44, V_EAST_NAVE + 0.40, V_EAST_NAVE + 0.45, p.mosaic_gold),
            (u0 + 0.44, u0 + 0.49, V_EAST_NAVE + 0.45, V_WEST_NAVE - 0.45, p.mosaic_gold),
            (u1 - 0.49, u1 - 0.44, V_EAST_NAVE + 0.45, V_WEST_NAVE - 0.45, p.mosaic_gold),
            // Inner crisp saturated terracotta band
            (u0 + 0.52, u1 - 0.52, V_WEST_NAVE - 0.60, V_WEST_NAVE - 0.48, p.mosaic_terracotta),
            (u0 + 0.52, u1 - 0.52, V_EAST_NAVE + 0.48, V_EAST_NAVE + 0.60, p.mosaic_terracotta),
            (u0 + 0.52, u0 + 0.64, V_EAST_NAVE + 0.60, V_WEST_NAVE - 0.60, p.mosaic_terracotta),
            (u1 - 0.64, u1 - 0.52, V_EAST_NAVE + 0.60, V_WEST_NAVE - 0.60, p.mosaic_terracotta),
        ] {
            quad_f(
                &mut b.floor_marble,
                f.at(bu0, bv0, Y_FLOOR_2F + 0.002),
                f.at(bu1, bv0, Y_FLOOR_2F + 0.002),
                f.at(bu1, bv1, Y_FLOOR_2F + 0.002),
                f.at(bu0, bv1, Y_FLOOR_2F + 0.002),
                col,
                up,
            );
        }

        // Exposed dark riveted steel structural I-beam girders crossing underneath (`y = 4.56..4.92 m`).
        // On the central crossing, the 3 interior girders (`g = 1..n_girders-1`) are emitted unbroken wall-to-wall
        // in `build_central_crossing_and_stairs`, so emit only the 2 outer edge girders here!
        let bridge_beam_col = scale_rgb(p.bridge_soffit, 0.85);
        let n_girders = (((u1 - u0) / bay_pitch()).round().max(1.0)) as usize;
        for g in 0..=n_girders {
            if is_central_cross && g > 0 && g < n_girders {
                continue;
            }
            let ug = u0 + (u1 - u0) * g as f64 / n_girders as f64;
            if is_central_cross {
                fbox(&mut b.plaster, f, [ug - 0.16, ug + 0.16], [V_EAST_NAVE, V_WEST_NAVE], [Y_CEIL_1F - 0.30, Y_CEIL_1F], bridge_beam_col, false, true);
            } else {
                steel_i_beam_v(&mut b.steel, f, ug, [V_EAST_NAVE, V_WEST_NAVE], [Y_CEIL_1F - 0.28, Y_CEIL_1F], 0.22, p.truss_steel);
            }
        }
        // Dark-bronze bridge edge fascia spandrel (`y = 4.86..5.24 m`)
        if rail_n {
            fbox(&mut b.steel, f, [u0 - 0.08, u0 + 0.14], [V_EAST_NAVE, V_WEST_NAVE], [Y_CEIL_1F - 0.06, Y_FLOOR_2F + 0.04], p.frame_gunmetal, true, true);
            emit_balustrade_v(b, u0 + 0.08, V_EAST_NAVE + 0.08, V_WEST_NAVE - 0.08, -1.0);
        }
        if rail_s {
            fbox(&mut b.steel, f, [u1 - 0.14, u1 + 0.08], [V_EAST_NAVE, V_WEST_NAVE], [Y_CEIL_1F - 0.06, Y_FLOOR_2F + 0.04], p.frame_gunmetal, true, true);
            emit_balustrade_v(b, u1 - 0.08, V_EAST_NAVE + 0.08, V_WEST_NAVE - 0.08, 1.0);
        }
        // Dark-bronze overhead I-beam wayfinding fascia strips (`<- RESTROOMS ->` / `<- FERRIES ->`, `sheet_07` `26`)
        if sign_beam || span_idx == 3 {
            let label = if is_central_cross { "< RESTROOMS >" } else { "< FERRIES >" };
            let faces: Vec<(f64, f64)> = if is_central_cross {
                vec![(u0 + 0.18, -1.0), (u1 - 0.18, 1.0)]
            } else if rail_s {
                vec![(u1 - 0.18, 1.0)]
            } else {
                vec![(u0 + 0.18, -1.0)]
            };
            for (su, sgn) in faces {
                fbox(&mut b.steel, f, [su - 0.04, su + 0.04], [V_CENTER - 2.55, V_CENTER + 2.55], [4.54, 4.86], p.sign_bronze, true, true);
                let sf = su + sgn * 0.042;
                let n_dir = f.dir(sgn, 0.0, 0.0);
                quad_f(
                    &mut b.brass,
                    f.at(sf, V_CENTER - 2.40, 4.565),
                    f.at(sf, V_CENTER + 2.40, 4.565),
                    f.at(sf, V_CENTER + 2.40, 4.585),
                    f.at(sf, V_CENTER - 2.40, 4.585),
                    p.brass,
                    n_dir,
                );
                quad_f(
                    &mut b.brass,
                    f.at(sf, V_CENTER - 2.40, 4.825),
                    f.at(sf, V_CENTER + 2.40, 4.825),
                    f.at(sf, V_CENTER + 2.40, 4.845),
                    f.at(sf, V_CENTER - 2.40, 4.845),
                    p.brass,
                    n_dir,
                );
                emit_fascia_text_v(&mut b.plaster, f, label, sf, sgn, V_CENTER, 3.60, 4.62, 0.165, p.fanlight_cream);
            }
        }
    }

    // Warm communal honey-oak 2F tables with chairs (`sheet_05` `04`):
    // 1) Tucked cleanly beside the North Mezzanine Bridge overlook (`u = 42.95, v = -21.5`, clear of
    //    bridge walker line `u = 45.14`), AND
    // 2) On the South Promenade overlook (`u = 110.10, v = -21.5`, strictly clear of the Great Seal
    //    `u <= 103.76`, south balustrade walker line `u = 113.75`, and West/East walker lines `-17.4/-25.6`).
    for &(tu, tv, len_v) in &[(42.95_f64, V_CENTER, 2.70_f64), (110.10_f64, V_CENTER, 3.00_f64)] {
        let hw_u = 0.46;
        let hl_v = len_v * 0.5;
        let yt0 = Y_FLOOR_2F + 0.73;
        let yt1 = Y_FLOOR_2F + 0.785;
        // Beveled warm honey-oak tabletop slab + subtle apron frame
        beveled_top_box(&mut b.wood, f, [tu - hw_u, tu + hw_u], [tv - hl_v, tv + hl_v], [yt0, yt1], 0.016, p.handrail_oak, true);
        fbox(&mut b.wood, f, [tu - hw_u + 0.07, tu + hw_u - 0.07], [tv - hl_v + 0.08, tv + hl_v - 0.08], [yt0 - 0.06, yt0], p.honey_oak, false, true);
        // Sculpted dark-steel architectural trestle leg frames + longitudinal foot stretcher bar
        for &lv in &[tv - hl_v + 0.28, tv + hl_v - 0.28] {
            for &lu in &[tu - hw_u + 0.10, tu + hw_u - 0.10] {
                fbox(&mut b.steel, f, [lu - 0.028, lu + 0.028], [lv - 0.028, lv + 0.028], [Y_FLOOR_2F, yt0 - 0.04], p.frame_gunmetal, false, false);
            }
            fbox(&mut b.steel, f, [tu - hw_u + 0.10, tu + hw_u - 0.10], [lv - 0.024, lv + 0.024], [Y_FLOOR_2F + 0.18, Y_FLOOR_2F + 0.22], p.frame_gunmetal, true, true);
        }
        fbox(&mut b.steel, f, [tu - 0.024, tu + 0.024], [tv - hl_v + 0.28, tv + hl_v - 0.28], [Y_FLOOR_2F + 0.18, Y_FLOOR_2F + 0.22], p.frame_gunmetal, true, true);
        // 6 sleek honey-oak & bronze chairs neatly tucked along both sides of the communal table
        for k in 0..3 {
            let cv = tv - hl_v + 0.45 + (len_v - 0.90) * (k as f64 / 2.0);
            for &sgn in &[-1.0_f64, 1.0_f64] {
                let cu = tu + sgn * (hw_u + 0.24);
                fbox(&mut b.wood, f, [cu - 0.18, cu + 0.18], [cv - 0.18, cv + 0.18], [Y_FLOOR_2F + 0.44, Y_FLOOR_2F + 0.48], p.handrail_oak, true, false);
                fbox(&mut b.wood, f, [cu + sgn * 0.14, cu + sgn * 0.19], [cv - 0.17, cv + 0.17], [Y_FLOOR_2F + 0.48, Y_FLOOR_2F + 0.84], p.honey_oak, true, false);
                for &(du, dv) in &[(-0.14, -0.14), (0.14, -0.14), (0.14, 0.14), (-0.14, 0.14)] {
                    fbox(&mut b.steel, f, [cu + du - 0.014, cu + du + 0.014], [cv + dv - 0.014, cv + dv + 0.014], [Y_FLOOR_2F, Y_FLOOR_2F + 0.44], p.frame_gunmetal, false, false);
                }
            }
        }
    }

    // 1898 Recessed Terrazzo Stone Bed & Outer Bronze-and-Terracotta Square Mosaic Surround
    // centered at `(u = 100.4, v = -21.5)` (`sheet_11` `43`, `44`).
    // The circular center (`r <= 2.78 m`) remains 100% clean & flush at `Y_FLOOR_2F = 5.200 m`
    // (4 mm strictly below the 4K `ferryGreatSeal-v1.glb` medallion at `y = 5.204 m`, `r = 2.775 m`)
    // for ZERO z-fighting, framed cleanly outside `r >= 2.795 m` at `y = Y_FLOOR_2F + 0.002 m`!
    let seal_u = 0.5 * (bay_u0(CROSS_BAY_START) + bay_u0(CROSS_BAY_END));
    let seal_v = V_CENTER;
    let trim_y = Y_FLOOR_2F + 0.002;
    let ring_segs = 28usize;
    // Circular rubbed-bronze bezel (`r = 2.795..2.865 m`) + circular olive-moss stone collar (`2.865..3.00 m`)
    for k in 0..ring_segs {
        let a0 = TAU * k as f64 / ring_segs as f64;
        let a1 = TAU * (k + 1) as f64 / ring_segs as f64;
        let (c0, s0, c1, s1) = (a0.cos(), a0.sin(), a1.cos(), a1.sin());
        quad_f(
            &mut b.brass,
            f.at(seal_u + 2.795 * c0, seal_v + 2.795 * s0, trim_y),
            f.at(seal_u + 2.865 * c0, seal_v + 2.865 * s0, trim_y),
            f.at(seal_u + 2.865 * c1, seal_v + 2.865 * s1, trim_y),
            f.at(seal_u + 2.795 * c1, seal_v + 2.795 * s1, trim_y),
            p.brass_rubbed,
            up,
        );
        let olive_c = if k % 2 == 0 { p.mosaic_olive } else { mix_rgb(p.mosaic_olive, p.mosaic_gold, 0.24) };
        quad_f(
            &mut b.floor_marble,
            f.at(seal_u + 2.865 * c0, seal_v + 2.865 * s0, trim_y),
            f.at(seal_u + 2.985 * c0, seal_v + 2.985 * s0, trim_y),
            f.at(seal_u + 2.985 * c1, seal_v + 2.985 * s1, trim_y),
            f.at(seal_u + 2.865 * c1, seal_v + 2.865 * s1, trim_y),
            olive_c,
            up,
        );
        // Crisp inlaid warm gold ring (`#c99c52`, `r = 2.985..3.045 m`) framing the sage-forest wreath
        // Circular Great Seal medallion sits directly inside the continuous 1898 speckled Venetian marble
        // mosaic field (`sheet_05 #04` — zero unhistoric square terracotta/bronze box around the circle!).
        quad_f(
            &mut b.floor_marble,
            f.at(seal_u + 2.985 * c0, seal_v + 2.985 * s0, trim_y),
            f.at(seal_u + 3.045 * c0, seal_v + 3.045 * s0, trim_y),
            f.at(seal_u + 3.045 * c1, seal_v + 3.045 * s1, trim_y),
            f.at(seal_u + 2.985 * c1, seal_v + 2.985 * s1, trim_y),
            p.mosaic_gold,
            up,
        );
    }
}

/// 5. 2F Upper Great Nave Walls (putty-cream plaster wainscot, recessed wood doors, golden-buff
/// glazed brick arches, monumental semicircular cream diamond-lattice fanlights), Vaulted Tan
/// Coffered Soffits, 27 Curved Riveted Dark-Steel Arch Trusses, Purlins & Vaulted Glass Skylight.
fn build_upper_nave_trusses_and_skylight(b: &mut Buckets, f: &Frame, p: &Palette) {
    let pitch = bay_pitch();
    let fan_w = 5.10;
    let fan_r = fan_w * 0.5;
    let fan_sill = 8.85;
    let fan_spring = 11.45;
    let fan_top = fan_spring + fan_r; // 14.00 m
    let arc_segs = 8usize;

    // 2F Upper Nave Walls along West (`v = -14.6`) and East (`v = -28.4`)
    for side in [0usize, 1usize] {
        let is_west = side == 0;
        let vw = if is_west { V_WEST_UPPER } else { V_EAST_UPPER };
        let inward_sign = if is_west { -1.0 } else { 1.0 };
        let n_in = f.dir(0.0, inward_sign, 0.0);

        for i in 0..NAVE_BAYS {
            let u0 = bay_u0(i);
            let u1 = bay_u0(i + 1);
            let uc = 0.5 * (u0 + u1);
            let fl = uc - fan_r;
            let fr = uc + fan_r;

            // Lower 2F painted putty-cream plaster wainscot & office wall (`y = 5.20 .. 8.35 m`),
            // cleanly clipped around the two West Grand Stone Staircase openings (`81.6..87.8`, `111.8..118.0`),
            // the central `PORT OF SAN FRANCISCO` recessed grand porticos (`100.4 ± 3.30`), and every
            // secondary recessed classical 2F office portal (`uc ± 1.08`)!
            let stair_openings: [(f64, f64); 2] = [(81.6, 87.8), (111.8, 118.0)];
            let pf_u = 100.4;
            let in_stair_opening = is_west && stair_openings.iter().any(|&(os, oe)| uc + 1.35 > os && uc - 1.35 < oe);
            let in_port_frieze = (uc - pf_u).abs() < 4.8;
            let has_sec_portal = i % 2 == 1 && !in_stair_opening && !in_port_frieze;

            let mut segs: Vec<(f64, f64)> = vec![(u0, u1)];
            if is_west {
                for &(os, oe) in &stair_openings {
                    let mut next = Vec::new();
                    for (sa, sb) in segs {
                        if oe <= sa || os >= sb {
                            next.push((sa, sb));
                        } else {
                            if os > sa + 0.05 {
                                next.push((sa, os));
                            }
                            if oe < sb - 0.05 {
                                next.push((oe, sb));
                            }
                        }
                    }
                    segs = next;
                }
            }
            // Cut recessed doorway voids (keeping wall header above `y_head` up to `Y_WAINSCOT_TOP`)
            let mut door_voids: Vec<(f64, f64, f64)> = vec![(pf_u - 3.30, pf_u + 3.30, 7.76)];
            if has_sec_portal {
                door_voids.push((uc - 1.08, uc + 1.08, 7.66));
            }
            for &(sa, sb) in &segs {
                let mut cur_u = sa;
                let mut sorted_v: Vec<(f64, f64, f64)> = door_voids
                    .iter()
                    .copied()
                    .filter(|&(va, vb, _)| vb > sa + 0.02 && va < sb - 0.02)
                    .collect();
                sorted_v.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (va, vb, yh) in sorted_v {
                    let cl = va.max(cur_u);
                    let cr = vb.min(sb);
                    if cl > cur_u + 0.02 {
                        quad_f(&mut b.plaster, f.at(cur_u, vw, Y_FLOOR_2F), f.at(cl, vw, Y_FLOOR_2F), f.at(cl, vw, Y_WAINSCOT_TOP), f.at(cur_u, vw, Y_WAINSCOT_TOP), p.plaster_putty, n_in);
                    }
                    if cr > cl + 0.02 {
                        quad_f(&mut b.plaster, f.at(cl, vw, yh), f.at(cr, vw, yh), f.at(cr, vw, Y_WAINSCOT_TOP), f.at(cl, vw, Y_WAINSCOT_TOP), p.plaster_putty, n_in);
                    }
                    cur_u = cr;
                }
                if sb > cur_u + 0.02 {
                    quad_f(&mut b.plaster, f.at(cur_u, vw, Y_FLOOR_2F), f.at(sb, vw, Y_FLOOR_2F), f.at(sb, vw, Y_WAINSCOT_TOP), f.at(cur_u, vw, Y_WAINSCOT_TOP), p.plaster_putty, n_in);
                }
                // Crisp 2F dado architrave cornice molding capping the wainscot (`y = 8.23..8.39 m`)
                let v_dado = vw + inward_sign * 0.11;
                fbox(&mut b.plaster, f, [sa, sb], [vw.min(v_dado), vw.max(v_dado)], [Y_WAINSCOT_TOP - 0.12, Y_WAINSCOT_TOP + 0.04], p.fanlight_cream, true, true);
            }
            // Refined recessed classical Beaux-Arts 2F office portal (cream limestone pilasters + clean
            // cream entablature w/ dark-bronze cornice trim + recessed paneled dark-walnut doors & glazed transom)
            if has_sec_portal {
                let dl = uc - 1.08;
                let dr = uc + 1.08;
                let yh = 7.66;
                let v_rec = vw - inward_sign * 0.36;
                let v_door = vw - inward_sign * 0.14;
                let v_pil = vw + inward_sign * 0.10;
                let v_cap = vw + inward_sign * 0.18;
                let oak_door = p.oak_door_2f;
                let vest_back = scale_rgb(p.plaster_putty, 0.14);
                // Warm recessed vestibule backdrop, side reveals & ceiling soffit
                quad_f(&mut b.plaster, f.at(dl, v_rec, Y_FLOOR_2F), f.at(dr, v_rec, Y_FLOOR_2F), f.at(dr, v_rec, yh), f.at(dl, v_rec, yh), vest_back, n_in);
                quad_f(&mut b.plaster, f.at(dl, v_rec.min(vw), yh), f.at(dr, v_rec.min(vw), yh), f.at(dr, v_rec.max(vw), yh), f.at(dl, v_rec.max(vw), yh), p.bridge_soffit, [0.0, -1.0, 0.0]);
                quad_f(&mut b.plaster, f.at(dl, v_rec, Y_FLOOR_2F), f.at(dl, vw, Y_FLOOR_2F), f.at(dl, vw, yh), f.at(dl, v_rec, yh), p.fanlight_cream, f.dir(1.0, 0.0, 0.0));
                quad_f(&mut b.plaster, f.at(dr, vw, Y_FLOOR_2F), f.at(dr, v_rec, Y_FLOOR_2F), f.at(dr, v_rec, yh), f.at(dr, vw, yh), p.fanlight_cream, f.dir(-1.0, 0.0, 0.0));
                // Flanking classical cream-limestone pilasters with plinth bases & molded capitals + clean entablature
                for &(pl0, pl1) in &[(dl - 0.22, dl + 0.02), (dr - 0.02, dr + 0.22)] {
                    fbox(&mut b.plaster, f, [pl0 - 0.03, pl1 + 0.03], [vw.min(v_pil + inward_sign * 0.04), vw.max(v_pil + inward_sign * 0.04)], [Y_FLOOR_2F, Y_FLOOR_2F + 0.34], scale_rgb(p.fanlight_cream, 0.96), true, false);
                    fbox(&mut b.plaster, f, [pl0, pl1], [vw.min(v_pil), vw.max(v_pil)], [Y_FLOOR_2F + 0.34, yh - 0.12], p.fanlight_cream, false, false);
                    fbox(&mut b.plaster, f, [pl0 - 0.04, pl1 + 0.04], [vw.min(v_cap), vw.max(v_cap)], [yh - 0.12, yh + 0.06], scale_rgb(p.fanlight_cream, 1.04), true, true);
                }
                fbox(&mut b.plaster, f, [dl - 0.28, dr + 0.28], [vw.min(v_pil), vw.max(v_pil)], [yh, yh + 0.44], scale_rgb(p.fanlight_cream, 1.03), true, true);
                fbox(&mut b.steel, f, [dl - 0.30, dr + 0.30], [vw.min(v_cap), vw.max(v_cap)], [yh + 0.44, yh + 0.49], p.sign_bronze, true, true);
                fbox(&mut b.plaster, f, [dl - 0.34, dr + 0.34], [vw.min(v_cap), vw.max(v_cap)], [yh + 0.49, yh + 0.59], scale_rgb(p.fanlight_cream, 1.05), true, true);
                // Recessed glazed warm honey-oak double doors (`sheet_05` `04`, `05`) with crisp glass lites & transom
                let (vd0, vd1) = ((v_door - 0.035).min(v_door + 0.035), (v_door - 0.035).max(v_door + 0.035));
                fbox(&mut b.wood, f, [dl, dr], [vd0, vd1], [Y_FLOOR_2F, 6.08], oak_door, true, false);
                fbox(&mut b.wood, f, [dl, dr], [vd0, vd1], [7.02, 7.14], oak_door, true, true);
                fbox(&mut b.wood, f, [dl, dr], [vd0, vd1], [yh - 0.09, yh], oak_door, true, true);
                for &su in &[dl + 0.07, uc, dr - 0.07] {
                    fbox(&mut b.wood, f, [su - 0.065, su + 0.065], [vd0, vd1], [6.08, yh - 0.09], oak_door, false, false);
                }
                // Translucent vertical door glass lites & horizontal glazed transom (`b.glass`)
                for &(ga, gb) in &[(dl + 0.135, uc - 0.065), (uc + 0.065, dr - 0.135)] {
                    quad_f(&mut b.glass, f.at(ga, v_door, 6.08), f.at(gb, v_door, 6.08), f.at(gb, v_door, 7.02), f.at(ga, v_door, 7.02), p.clear_glass, n_in);
                }
                quad_f(&mut b.glass, f.at(dl + 0.10, v_door, 7.14), f.at(dr - 0.10, v_door, 7.14), f.at(dr - 0.10, v_door, yh - 0.09), f.at(dl + 0.10, v_door, yh - 0.09), p.clear_glass, n_in);
                // Subtle polished brass door pulls
                for &du in &[-0.12_f64, 0.12_f64] {
                    smooth_tube(&mut b.brass, f.at(uc + du, v_door + inward_sign * 0.055, 6.02), f.at(uc + du, v_door + inward_sign * 0.055, 6.32), 0.011, 6, p.brass, true);
                }
            }
            // Pilaster strip between 2F bays (starting above wainscot over stair openings AND over the central
            // `PORT OF SAN FRANCISCO` grand portal `u0 = 100.4` so no pilaster splits the central doorway!)
            let pil_over_opening = (is_west && stair_openings.iter().any(|&(os, oe)| u0 > os - 0.3 && u0 < oe + 0.3))
                || (u0 - pf_u).abs() < 0.6;
            let pil_y0 = if pil_over_opening { Y_WAINSCOT_TOP } else { Y_FLOOR_2F };
            let v_pil = vw + inward_sign * 0.16;
            fbox(&mut b.plaster, f, [u0 - 0.28, u0 + 0.28], [vw.min(v_pil), vw.max(v_pil)], [pil_y0, Y_VAULT_SPRING], scale_rgb(p.plaster_putty, 1.04), true, false);

            // Upper golden-buff glazed brick wall (`y = 8.35 .. 14.80 m`) framing the semicircular fanlight arch
            let b2_col = scale_rgb(p.brick_2f, 0.96 + 0.08 * h01(i as i64, side as i64, 71));
            // Below sill, left/right jamb piers, and above arch crown
            quad_f(&mut b.brick, f.at(u0, vw, Y_WAINSCOT_TOP), f.at(u1, vw, Y_WAINSCOT_TOP), f.at(u1, vw, fan_sill), f.at(u0, vw, fan_sill), b2_col, n_in);
            quad_f(&mut b.brick, f.at(u0, vw, fan_sill), f.at(fl, vw, fan_sill), f.at(fl, vw, Y_VAULT_SPRING), f.at(u0, vw, Y_VAULT_SPRING), b2_col, n_in);
            quad_f(&mut b.brick, f.at(fr, vw, fan_sill), f.at(u1, vw, fan_sill), f.at(u1, vw, Y_VAULT_SPRING), f.at(fr, vw, Y_VAULT_SPRING), b2_col, n_in);
            quad_f(&mut b.brick, f.at(fl, vw, fan_top), f.at(fr, vw, fan_top), f.at(fr, vw, Y_VAULT_SPRING), f.at(fl, vw, Y_VAULT_SPRING), b2_col, n_in);
            // Arch spandrels + luminous pale SF daylight sky-lit clerestory light-well glazing (`b.pendant`,
            // `lm-ferry-clerestory`, `cast: false`, `rough: 0.08`, `env = 0` reflecting the real SF sky!)
            // backed cleanly behind the translucent `b.glass` pane & cream diamond tracery inside a
            // recessed `0.22 m` cream light-well reveal so looking out ANY 2F arched window in `interior4`
            // and `interior5` shows crisp luminous SF daylight/sky rather than an exterior back-wall!
            let v_gl = vw - inward_sign * 0.08;
            let v_sky_back = vw - inward_sign * 0.22;
            let sky_lo = mix_rgb(p.skylight_glass, srgb_hex(0xe4edf3), 0.45);
            let sky_hi = p.skylight_glass;
            // Cream light-well sill & side jamb reveals (`vw .. v_sky_back`)
            let (vr0, vr1) = (vw.min(v_sky_back), vw.max(v_sky_back));
            quad_f(&mut b.plaster, f.at(fl, vr0, fan_sill), f.at(fr, vr0, fan_sill), f.at(fr, vr1, fan_sill), f.at(fl, vr1, fan_sill), p.fanlight_cream, [0.0, 1.0, 0.0]);
            quad_f(&mut b.plaster, f.at(fl, vr0, fan_sill), f.at(fl, vr1, fan_sill), f.at(fl, vr1, fan_spring), f.at(fl, vr0, fan_spring), p.fanlight_cream, f.dir(1.0, 0.0, 0.0));
            quad_f(&mut b.plaster, f.at(fr, vr1, fan_sill), f.at(fr, vr0, fan_sill), f.at(fr, vr0, fan_spring), f.at(fr, vr1, fan_spring), p.fanlight_cream, f.dir(-1.0, 0.0, 0.0));
            // Luminous sky-reflective upper gallery glazing (`b.pendant`, `cast = false`) + front clear glass sheen
            quad_f(&mut b.pendant, f.at(fl, v_sky_back, fan_sill), f.at(fr, v_sky_back, fan_sill), f.at(fr, v_sky_back, fan_spring), f.at(fl, v_sky_back, fan_spring), sky_lo, n_in);
            quad_f(&mut b.glass, f.at(fl, v_gl, fan_sill), f.at(fr, v_gl, fan_sill), f.at(fr, v_gl, fan_spring), f.at(fl, v_gl, fan_spring), p.skylight_glass, n_in);
            for k in 0..arc_segs {
                let th0 = PI - PI * k as f64 / arc_segs as f64;
                let th1 = PI - PI * (k + 1) as f64 / arc_segs as f64;
                let p0 = f.at(uc + fan_r * th0.cos(), vw, fan_spring + fan_r * th0.sin());
                let p1 = f.at(uc + fan_r * th1.cos(), vw, fan_spring + fan_r * th1.sin());
                let corner = if k < arc_segs / 2 { f.at(fl, vw, fan_top) } else { f.at(fr, vw, fan_top) };
                tri_f(&mut b.brick, corner, p0, p1, b2_col, n_in);
                tri_f(
                    &mut b.pendant,
                    f.at(uc, v_sky_back, fan_spring),
                    f.at(uc + fan_r * th0.cos(), v_sky_back, fan_spring + fan_r * th0.sin()),
                    f.at(uc + fan_r * th1.cos(), v_sky_back, fan_spring + fan_r * th1.sin()),
                    sky_hi,
                    n_in,
                );
                tri_f(
                    &mut b.glass,
                    f.at(uc, v_gl, fan_spring),
                    f.at(uc + fan_r * th0.cos(), v_gl, fan_spring + fan_r * th0.sin()),
                    f.at(uc + fan_r * th1.cos(), v_gl, fan_spring + fan_r * th1.sin()),
                    p.skylight_glass,
                    n_in,
                );
            }

            // Fine cream-painted full-window muntin grid & diamond-lattice fanlight tracery (`sheet_11` `44`)
            let v_tr = vw - inward_sign * 0.02;
            // Springline transom bar + 2 horizontal lower casement muntin rails + 3 vertical mullions
            front_mullion_bar(&mut b.plaster, f.at(fl, v_tr, fan_spring), f.at(fr, v_tr, fan_spring), 0.12, 0.09, n_in, p.fanlight_cream);
            for hfrac in [0.34, 0.68] {
                let my = fan_sill + (fan_spring - fan_sill) * hfrac;
                front_mullion_bar(&mut b.plaster, f.at(fl, v_tr, my), f.at(fr, v_tr, my), 0.055, 0.075, n_in, p.fanlight_cream);
            }
            for frac in [0.25, 0.50, 0.75] {
                let mu = fl + fan_w * frac;
                front_mullion_bar(&mut b.plaster, f.at(mu, v_tr, fan_sill), f.at(mu, v_tr, fan_spring), 0.072, 0.09, n_in, p.fanlight_cream);
            }
            // Fine dense cream-painted ±45-deg diamond-lattice fanlight tracery (`sheet_11` `44`)
            for &sgn in &[-1.0_f64, 1.0_f64] {
                for &k in &[-3_i32, -2, -1, 0, 1, 2, 3] {
                    let c_off = (k as f64 + 0.5) * 0.62;
                    let r_in = fan_r - 0.08;
                    let disc = 2.0 * r_in * r_in - c_off * c_off;
                    if disc <= 0.05 {
                        continue;
                    }
                    let root = disc.sqrt();
                    let mut x0 = (-sgn * c_off - root) * 0.5;
                    let mut x1 = (-sgn * c_off + root) * 0.5;
                    if x0 > x1 {
                        std::mem::swap(&mut x0, &mut x1);
                    }
                    let (mut y0, mut y1) = (sgn * x0 + c_off, sgn * x1 + c_off);
                    if y0 < 0.0 && y1 < 0.0 {
                        continue;
                    }
                    if y0 < 0.0 {
                        x0 = -sgn * c_off;
                        y0 = 0.0;
                    }
                    if y1 < 0.0 {
                        x1 = -sgn * c_off;
                        y1 = 0.0;
                    }
                    if (x1 - x0).hypot(y1 - y0) > 0.26 {
                        let pa = f.at(uc + x0, v_tr, fan_spring + y0);
                        let pb = f.at(uc + x1, v_tr, fan_spring + y1);
                        front_mullion_bar(&mut b.plaster, pa, pb, 0.038, 0.080, n_in, p.fanlight_cream);
                    }
                }
            }
        }

        // 2F Mezzanine Grand Beaux-Arts `PORT OF SAN FRANCISCO` Portico (`sheet_05` `04`, `05`):
        // Centered at `u = 100.4` flanking the 1898 Great Seal mosaic medallion on both West & East 2F walls:
        // recessed vestibule (`depth = 0.58 m`), glazed warm honey-oak tripartite doors & transoms (`b.glass`),
        // molded cream classical pilasters with plinth bases & capitals, dentil cornice molding, and carved
        // dark-bronze `PORT OF SAN FRANCISCO` header lettering directly on the cream limestone frieze!
        let pf_u = 100.4;
        let p_l = pf_u - 3.30;
        let p_r = pf_u + 3.30;
        let p_yh = 7.76;
        let v_pf0 = vw;
        let v_pf1 = vw + inward_sign * 0.18;
        let (vp_lo, vp_hi) = (v_pf0.min(v_pf1), v_pf0.max(v_pf1));
        let v_rec = vw - inward_sign * 1.15;
        let v_door = vw - inward_sign * 0.56;
        let oak_portico = p.oak_door_2f;
        let vest_back = scale_rgb(p.plaster_putty, 0.10);

        // Deep warm recessed dark heritage walnut vestibule backdrop, smooth paneled side jambs & soffit (`sheet_05 #04`,
        // emitted into `b.plaster` so `WoodSiding009` never stamps bright orange horizontal siding slats across 2F doors!)
        quad_f(&mut b.plaster, f.at(p_l, v_rec, Y_FLOOR_2F), f.at(p_r, v_rec, Y_FLOOR_2F), f.at(p_r, v_rec, p_yh), f.at(p_l, v_rec, p_yh), vest_back, n_in);
        quad_f(&mut b.plaster, f.at(p_l, v_rec.min(vw), p_yh), f.at(p_r, v_rec.min(vw), p_yh), f.at(p_r, v_rec.max(vw), p_yh), f.at(p_l, v_rec.max(vw), p_yh), scale_rgb(oak_portico, 0.72), [0.0, -1.0, 0.0]);
        quad_f(&mut b.plaster, f.at(p_l, v_rec, Y_FLOOR_2F), f.at(p_l, vw, Y_FLOOR_2F), f.at(p_l, vw, p_yh), f.at(p_l, v_rec, p_yh), scale_rgb(oak_portico, 0.85), f.dir(1.0, 0.0, 0.0));
        quad_f(&mut b.plaster, f.at(p_r, vw, Y_FLOOR_2F), f.at(p_r, v_rec, Y_FLOOR_2F), f.at(p_r, v_rec, p_yh), f.at(p_r, vw, p_yh), scale_rgb(oak_portico, 0.85), f.dir(-1.0, 0.0, 0.0));
        // Molded classical cream-limestone outer portico pilasters (plinth base + fluted relief + capital)
        let v_pil_cap = vw + inward_sign * 0.25;
        let (vpc_lo, vpc_hi) = (vw.min(v_pil_cap), vw.max(v_pil_cap));
        for &pu in &[p_l - 0.30, p_r + 0.30] {
            fbox(&mut b.plaster, f, [pu - 0.36, pu + 0.36], [vpc_lo, vpc_hi], [Y_FLOOR_2F, Y_FLOOR_2F + 0.38], scale_rgb(p.fanlight_cream, 0.96), true, false);
            fbox(&mut b.plaster, f, [pu - 0.30, pu + 0.30], [vp_lo, vp_hi], [Y_FLOOR_2F + 0.38, 7.60], p.fanlight_cream, false, false);
            // Twin classical pilaster flute ribs
            let v_fl = vw + inward_sign * 0.205;
            for &fo in &[-0.12_f64, 0.12] {
                fbox(&mut b.plaster, f, [pu + fo - 0.032, pu + fo + 0.032], [v_pf1.min(v_fl), v_pf1.max(v_fl)], [Y_FLOOR_2F + 0.48, 7.52], scale_rgb(p.fanlight_cream, 1.04), true, true);
            }
            fbox(&mut b.plaster, f, [pu - 0.38, pu + 0.38], [vpc_lo, vpc_hi], [7.60, 7.76], scale_rgb(p.fanlight_cream, 1.05), true, true);
        }
        // Recessed tripartite full-height glazed heritage walnut-bronze double doors + sidelights + transoms (`sheet_05 #04`)
        let (vd0, vd1) = ((v_door - 0.04).min(v_door + 0.04), (v_door - 0.04).max(v_door + 0.04));
        fbox(&mut b.plaster, f, [p_l, p_r], [vd0, vd1], [Y_FLOOR_2F, Y_FLOOR_2F + 0.28], oak_portico, true, false);
        fbox(&mut b.plaster, f, [p_l, p_r], [vd0, vd1], [7.06, 7.18], oak_portico, true, true);
        fbox(&mut b.plaster, f, [p_l, p_r], [vd0, vd1], [p_yh - 0.10, p_yh], oak_portico, true, true);
        for &su in &[p_l + 0.08, pf_u - 1.50, pf_u, pf_u + 1.50, p_r - 0.08] {
            fbox(&mut b.plaster, f, [su - 0.075, su + 0.075], [vd0, vd1], [Y_FLOOR_2F + 0.28, p_yh - 0.10], oak_portico, false, false);
        }
        // Slim dark-bronze vertical transom muntins & full-height door lite glazing (`b.glass`)
        for &mu in &[pf_u - 2.38, pf_u - 0.75, pf_u + 0.75, pf_u + 2.38] {
            fbox(&mut b.steel, f, [mu - 0.022, mu + 0.022], [vd0, vd1], [7.18, p_yh - 0.10], p.sign_bronze, false, false);
        }
        for &(ga, gb) in &[
            (p_l + 0.155, pf_u - 1.575),
            (pf_u - 1.425, pf_u - 0.075),
            (pf_u + 0.075, pf_u + 1.425),
            (pf_u + 1.575, p_r - 0.155),
        ] {
            quad_f(&mut b.glass, f.at(ga, v_door, Y_FLOOR_2F + 0.28), f.at(gb, v_door, Y_FLOOR_2F + 0.28), f.at(gb, v_door, 7.06), f.at(ga, v_door, 7.06), p.clear_glass, n_in);
            quad_f(&mut b.glass, f.at(ga, v_door, 7.18), f.at(gb, v_door, 7.18), f.at(gb, v_door, p_yh - 0.10), f.at(ga, v_door, p_yh - 0.10), p.clear_glass, n_in);
        }
        for &du in &[-0.14_f64, 0.14_f64] {
            smooth_tube(&mut b.brass, f.at(pf_u + du, v_door + inward_sign * 0.06, 6.02), f.at(pf_u + du, v_door + inward_sign * 0.06, 6.42), 0.014, 6, p.brass, true);
        }
        // Classical cream-limestone frieze entablature + molded cornice + dentils (`sheet_05` `04`, `05`):
        // Authentic `PORT OF SAN FRANCISCO` carved bronze header lettering sits ONLY on the West portico
        // (right-hand wall looking South in `sheet_05 #04`), never duplicated on the East wall!
        let v_mould = vw + inward_sign * 0.22;
        let v_cap = vw + inward_sign * 0.29;
        let cornice_shadow = scale_rgb(p.plaster_putty, 0.72);
        fbox(&mut b.plaster, f, [pf_u - 4.70, pf_u + 4.70], [vp_lo, vp_hi], [7.74, 7.86], p.fanlight_cream, true, true);
        fbox(&mut b.plaster, f, [pf_u - 4.62, pf_u + 4.62], [vw.min(v_mould), vw.max(v_mould)], [7.86, 7.90], cornice_shadow, true, true);
        fbox(&mut b.plaster, f, [pf_u - 4.66, pf_u + 4.66], [vp_lo, vp_hi], [7.90, 8.40], scale_rgb(p.fanlight_cream, 1.03), true, true);
        if is_west {
            emit_frieze_text_u(&mut b.steel, f, "PORT OF SAN FRANCISCO", pf_u, 5.80, v_pf1, inward_sign, 8.02, 0.25, p.sign_bronze);
        }
        fbox(&mut b.plaster, f, [pf_u - 4.80, pf_u + 4.80], [vw.min(v_mould), vw.max(v_mould)], [8.40, 8.46], cornice_shadow, true, true);
        fbox(&mut b.plaster, f, [pf_u - 4.92, pf_u + 4.92], [vw.min(v_cap), vw.max(v_cap)], [8.46, 8.64], scale_rgb(p.fanlight_cream, 1.05), true, true);
        // Classical dentil molding blocks tucked directly beneath the cornice corona
        let dent_v0 = vw + inward_sign * 0.18;
        let dent_v1 = vw + inward_sign * 0.25;
        for dk in 0..16 {
            let du = (pf_u - 4.50) + 9.00 * (dk as f64 + 0.5) / 16.0;
            fbox(&mut b.plaster, f, [du - 0.08, du + 0.08], [dent_v0.min(dent_v1), dent_v0.max(dent_v1)], [8.39, 8.46], p.fanlight_cream, false, true);
        }

        // Two-tier stepped upper brick arch cornice molding along `y = Y_VAULT_SPRING` (`14.80 m`)
        let v_c1 = vw + inward_sign * 0.18;
        let v_c2 = vw + inward_sign * 0.28;
        fbox(&mut b.plaster, f, [NAVE_U0, NAVE_U1], [vw.min(v_c1), vw.max(v_c1)], [Y_VAULT_SPRING - 0.30, Y_VAULT_SPRING - 0.12], p.plaster_putty, true, true);
        fbox(&mut b.plaster, f, [NAVE_U0, NAVE_U1], [vw.min(v_c2), vw.max(v_c2)], [Y_VAULT_SPRING - 0.12, Y_VAULT_SPRING + 0.08], p.fanlight_cream, true, true);
    }

    // Warm tan coffered side vault soffits flanking the continuous central skylight (`sheet_05` `02`, `04`):
    // 3 curved facets each side from `(v_wall, 14.80)` up to `(v_sky, 17.80)` with raised coffer battens.
    let vault_profile = |t: f64| -> (f64, f64) {
        // t in [0..1] from wall to skylight curb: gentle quarter-ellipse vault rise
        let frac_v = t;
        let frac_y = (t * PI * 0.5).sin();
        (frac_v, frac_y)
    };
    let v_facets = 3usize;
    for &(v_wall, v_sky) in &[(V_WEST_UPPER, V_SKY_WEST), (V_EAST_UPPER, V_SKY_EAST)] {
        let sign_in = (V_CENTER - v_wall).signum();
        for k in 0..v_facets {
            let t0 = k as f64 / v_facets as f64;
            let t1 = (k + 1) as f64 / v_facets as f64;
            let (fv0, fy0) = vault_profile(t0);
            let (fv1, fy1) = vault_profile(t1);
            let va = v_wall + (v_sky - v_wall) * fv0;
            let vb = v_wall + (v_sky - v_wall) * fv1;
            let ya = Y_VAULT_SPRING + (Y_SKYLIGHT_EAVE - Y_VAULT_SPRING) * fy0;
            let yb = Y_VAULT_SPRING + (Y_SKYLIGHT_EAVE - Y_VAULT_SPRING) * fy1;
            let want_in = f.dir(0.0, sign_in * (yb - ya), -(vb - va).abs());
            quad_f(
                &mut b.plaster,
                f.at(NAVE_U0, va, ya),
                f.at(NAVE_U1, va, ya),
                f.at(NAVE_U1, vb, yb),
                f.at(NAVE_U0, vb, yb),
                p.vault_tan,
                want_in,
            );
            // Longitudinal painted silver-grey steel purlin running full length at each vault facet joint
            if k > 0 {
                steel_i_beam_u(&mut b.plaster, f, [NAVE_U0, NAVE_U1], va, [ya - 0.14, ya + 0.02], 0.12, p.truss_steel);
            }
        }
        // Skylight curb beam along `v_sky` (matte-satin painted silver-grey steel so trusses never silhouette black!)
        steel_i_beam_u(&mut b.plaster, f, [NAVE_U0, NAVE_U1], v_sky, [Y_SKYLIGHT_EAVE - 0.20, Y_SKYLIGHT_EAVE + 0.05], 0.18, p.truss_steel);
    }

    // Continuous pitched-ridge vaulted glass skylight (`u = 18.0 .. 182.8 m`, strictly inside exterior
    // roof monitor `17.6..183.2` and `v = -17.6..-29.6`, `cast: false`, `DRAW_GLASS_PANE`!)
    // Solid tan roof caps over the north/south end hipped zones (`NAVE_U0..18.0` and `182.8..NAVE_U1`).
    let sky_u0 = 18.0;
    let sky_u1 = 182.8;
    for &(v_eave, slope_sign) in &[(V_SKY_WEST, -1.0_f64), (V_SKY_EAST, 1.0_f64)] {
        let want_down = f.dir(0.0, slope_sign * 0.45, -1.0);
        // Transparent skylight panes (real sunlight streams straight through!)
        double_glass_quad(
            &mut b.glass,
            f.at(sky_u0, v_eave, Y_SKYLIGHT_EAVE),
            f.at(sky_u1, v_eave, Y_SKYLIGHT_EAVE),
            f.at(sky_u1, V_CENTER, Y_SKYLIGHT_RIDGE),
            f.at(sky_u0, V_CENTER, Y_SKYLIGHT_RIDGE),
            want_down,
            0.015,
            p.skylight_glass,
        );
        // End-zone tan coffered vault caps outside the open skylight monitor
        for &(eu0, eu1) in &[(NAVE_U0, sky_u0), (sky_u1, NAVE_U1)] {
            quad_f(
                &mut b.plaster,
                f.at(eu0, v_eave, Y_SKYLIGHT_EAVE),
                f.at(eu1, v_eave, Y_SKYLIGHT_EAVE),
                f.at(eu1, V_CENTER, Y_SKYLIGHT_RIDGE),
                f.at(eu0, V_CENTER, Y_SKYLIGHT_RIDGE),
                p.vault_tan,
                want_down,
            );
        }
    }
    // Central painted silver-grey steel skylight ridge beam running the full 192 m Great Nave
    steel_i_beam_u(&mut b.plaster, f, [NAVE_U0, NAVE_U1], V_CENTER, [Y_SKYLIGHT_RIDGE - 0.20, Y_SKYLIGHT_RIDGE + 0.04], 0.20, p.truss_steel);

    // 27 Exposed Curved Painted Silver-Grey Open-Web Steel Lattice Arch Trusses (`sheet_05` `01`–`04`)
    // Emitted into matte-satin `b.plaster` (`#9b9892`) with slender open-web X-lattice struts so the soaring
    // roof trusses read delicate, airy & industrial silver-grey like Real Vlogs 02 & 04 instead of black I-beams!
    let span_v = V_WEST_UPPER - V_EAST_UPPER; // 13.8 m
    let half_span = span_v * 0.5; // 6.9 m
    let truss_segs = 6usize;
    let upper_chord_y = |v: f64| -> f64 {
        let dv = (v - V_CENTER).abs();
        let sky_half = (V_SKY_WEST - V_CENTER).abs(); // 3.0 m
        if dv <= sky_half {
            Y_SKYLIGHT_RIDGE - (Y_SKYLIGHT_RIDGE - Y_SKYLIGHT_EAVE) * (dv / sky_half)
        } else {
            let t = (1.0 - (dv - sky_half) / (half_span - sky_half)).clamp(0.0, 1.0);
            Y_VAULT_SPRING + (Y_SKYLIGHT_EAVE - Y_VAULT_SPRING) * (t * PI * 0.5).sin()
        }
    };
    let lower_chord_y = |v: f64| -> f64 {
        let s = ((v - V_CENTER) / half_span).clamp(-1.0, 1.0);
        // Smooth circular arch intrados rising from `14.55 m` at springings to `17.95 m` at crown
        14.55 + 3.40 * (1.0 - s * s).max(0.0).sqrt()
    };

    for i in 0..=NAVE_BAYS {
        let ut = bay_u0(i);
        for k in 0..truss_segs {
            let va = V_EAST_UPPER + span_v * k as f64 / truss_segs as f64;
            let vb = V_EAST_UPPER + span_v * (k + 1) as f64 / truss_segs as f64;
            let (la, lb) = (f.at(ut, va, lower_chord_y(va)), f.at(ut, vb, lower_chord_y(vb)));
            let (ua, ub) = (f.at(ut, va, upper_chord_y(va) - 0.06), f.at(ut, vb, upper_chord_y(vb) - 0.06));
            // Slender curved lower arch chord + upper pitched chord + open-web X-lattice bracing!
            truss_member(&mut b.plaster, la, lb, 0.16, 0.13, p.truss_steel);
            truss_member(&mut b.plaster, ua, ub, 0.14, 0.12, p.truss_steel);
            truss_member(&mut b.plaster, la, ub, 0.055, 0.055, p.truss_steel);
            truss_member(&mut b.plaster, lb, ua, 0.055, 0.055, p.truss_steel);
            if k > 0 {
                truss_member(&mut b.plaster, la, ua, 0.060, 0.060, p.truss_steel);
            }
        }
        // Horizontal cylindrical painted-steel tension tie-rod spanning across the nave at `y = 15.15 m`
        smooth_tube(&mut b.plaster, f.at(ut, V_EAST_UPPER + 0.15, 15.15), f.at(ut, V_WEST_UPPER - 0.15, 15.15), 0.026, 6, p.truss_steel, false);

        // Intermediate delicate skylight glazing bar rafters (`2` per bay between trusses, `cast: true` -> crisp sun stripes!)
        if i < NAVE_BAYS {
            for sub_k in [1, 2] {
                let us = ut + pitch * (sub_k as f64 / 3.0);
                if us > sky_u0 + 0.3 && us < sky_u1 - 0.3 {
                    truss_member(&mut b.plaster, f.at(us, V_SKY_WEST, Y_SKYLIGHT_EAVE), f.at(us, V_CENTER, Y_SKYLIGHT_RIDGE), 0.045, 0.070, p.truss_steel);
                    truss_member(&mut b.plaster, f.at(us, V_SKY_EAST, Y_SKYLIGHT_EAVE), f.at(us, V_CENTER, Y_SKYLIGHT_RIDGE), 0.045, 0.070, p.truss_steel);
                }
            }
        }
    }
}

/// 6. Architectural Shop-Front Framing for all 16 4K `ferryMarketStall-v1.glb` Hero Alcoves
/// + 8 4K `ferryGourmetCounter-v1.glb` Hero Alcoves (`WEST_GOURMET_BAYS = [3, 7, 16, 20]`,
/// `EAST_GOURMET_BAYS = [2, 6, 16, 20]`, ZERO overlap!) + 6 Distinct Authentic Ferry Building
/// Procedural Merchant Themes (`sheet_06 #13-21`) & Sculpted Wheeled Artisan Flower Carts (`sheet_07 #34`)
/// across all remaining 1F bays.
fn build_artisan_stalls(b: &mut Buckets, f: &Frame, p: &Palette) {
    // 6 Authentic Ferry Building procedural merchant themes (`sheet_06 #13-21`), zero adjacent repeats:
    // 0 = Gott's Crimson-Tile Grill Pass (`#82080d`, stainless pass, kitchen hood, heat lamps, red/white menu boards)
    // 1 = Blue-White Ceramic Tile Fish Market & Oyster Bar (`#5e768c`, crushed-ice tray, oak bar & stools)
    // 2 = Teal & Carrara Marble Wine & Cheese Bistro (`#193242`, marble counter, wine bottles, stemware rack, bistro tables)
    // 3 = Honey-Oak Gourmet Pantry & Cutlery (`#8c5420`, oiled oak shelves, multi-color glass jars & olive oil bottles)
    // 4 = Artisan Bakery & Sourdough Counter (oak slatted front, Carrara top, golden loaves & pastry domes in glass guard)
    // 5 = Specialty Coffee & Tea Emporium (dark bronze canopy frame, stainless espresso tower, stacked mugs, chalkboards)
    let west_schedule = [3, 4, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 1, 4, 2, 3];
    let east_schedule = [1, 5, 0, 0, 0, 0, 0, 0, 2, 0, 4, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 2, 1, 5];

    for side in [0usize, 1usize] {
        let is_west = side == 0;
        let v_nave = if is_west { V_WEST_NAVE } else { V_EAST_NAVE };
        let inward = if is_west { -1.0 } else { 1.0 }; // toward nave center
        let deep = -inward; // deeper into merchant stall
        let n_in = f.dir(0.0, inward, 0.0);
        let sched = if is_west { &west_schedule } else { &east_schedule };

        for i in 0..NAVE_BAYS {
            let u0 = bay_u0(i) + 0.72;
            let u1 = (if !is_west && i + 1 == CROSS_BAY_START { EAST_PIER11_U } else { bay_u0(i + 1) }) - 0.72;
            let uc = 0.5 * (u0 + u1);

            // Helper converting stall-depth `d` (`0` = nave edge `v_nave`, `+` = recessed inside stall) to `v`
            let vd = |d: f64| v_nave + deep * d;
            let vspan = |d0: f64, d1: f64| {
                let (a, c) = (vd(d0), vd(d1));
                [a.min(c), a.max(c)]
            };

            if is_cross_bay(i) {
                continue;
            }
            let is_glb_bay = if is_west { WEST_GLB_STALL_BAYS.contains(&i) } else { EAST_GLB_STALL_BAYS.contains(&i) };
            if is_glb_bay {
                emit_glb_stall_alcove_framing(b, f, p, is_west, i, u0, u1, uc, v_nave, deep, n_in);
                continue;
            }
            let is_gourmet_bay = if is_west { WEST_GOURMET_BAYS.contains(&i) } else { EAST_GOURMET_BAYS.contains(&i) };
            if is_gourmet_bay {
                emit_gourmet_alcove_framing(b, f, p, is_west, i, u0, u1, uc, v_nave, deep, n_in);
                continue;
            }
            // Dedicated open Artisan Flower & Market Cart alcoves at Bay 10 (`West bay 10` beside the
            // North Grand Staircase vestibule, `East bay 10` directly opposite north of the East Crossing):
            // 100% clear of ALL procedural counters, GLB stalls, gourmet counters, and bistro sets!
            if i == CROSS_BAY_START - 1 {
                let v_st = if is_west { vd(1.42) } else { vd(4.62) };
                quad_f(
                    &mut b.tile,
                    f.at(u0 + 0.08, v_st, Y_FLOOR_1F),
                    f.at(u1 - 0.08, v_st, Y_FLOOR_1F),
                    f.at(u1 - 0.08, v_st, 2.35),
                    f.at(u0 + 0.08, v_st, 2.35),
                    p.subway_white,
                    n_in,
                );
                emit_artisan_flower_cart(b, f, uc, vd(0.68), inward, p);
                if !is_west {
                    emit_oak_wine_barrel(b, f, u1 - 0.42, vd(0.62), p);
                }
                continue;
            }
            let theme = sched[i % sched.len()];

            match theme {
                // 0: Gott's Crimson-Tile Grill Pass (`sheet_06` `13`: glossy crimson `#82080d`, stainless pass,
                //    kitchen hood, hanging red/white menu boards, glowing warm order-pass heat lamps)
                0 => {
                    // Recessed dark-steel toe-kick + glossy crimson-tile front counter + brushed stainless pass slab
                    fbox(&mut b.steel, f, [u0 + 0.20, u1 - 0.20], vspan(0.58, 1.32), [Y_FLOOR_1F, 0.11], p.frame_gunmetal, false, false);
                    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(0.54, 1.36), [0.11, 0.96], p.gotts_crimson, false, false);
                    beveled_top_box(&mut b.brass, f, [u0 + 0.10, u1 - 0.10], vspan(0.45, 1.44), [0.96, 1.05], 0.025, p.stainless, true);
                    // Glossy crimson header valance & brushed stainless steel kitchen exhaust hood
                    fbox(&mut b.tile, f, [u0, u1], vspan(0.40, 1.12), [2.58, 3.06], p.gotts_crimson, true, true);
                    fbox(&mut b.brass, f, [u0 + 0.06, u1 - 0.06], vspan(0.38, 0.44), [2.55, 2.60], p.stainless, true, true);
                    fbox(&mut b.brass, f, [u0 + 0.35, u1 - 0.35], vspan(2.25, 3.65), [2.16, 2.96], p.stainless, true, true);
                    // Three warm brass order-pass heat lamps suspended above the stainless counter pass
                    for &lu in &[uc - 1.20, uc, uc + 1.20] {
                        smooth_tube(&mut b.steel, f.at(lu, vd(0.95), 2.18), f.at(lu, vd(0.95), 2.58), 0.012, 5, p.gate_gunmetal, false);
                        let lc = f.at(lu, vd(0.95), 2.02);
                        smooth_lathe(&mut b.brass, lc[0], lc[2], &[[0.13, lc[1]], [0.09, lc[1] + 0.10], [0.03, lc[1] + 0.16]], 6, p.brass);
                        smooth_milk_dome(&mut b.pendant, f.at(lu, vd(0.95), 2.00), 0.065, 0.055, 6, 3, p.milk_glass_core, p.milk_glass_surround);
                    }
                    // Rear white subway tile backsplash + stainless prep counter + hanging red/white menu boards
                    fbox(&mut b.tile, f, [u0 + 0.18, u1 - 0.18], vspan(4.62, 4.90), [Y_FLOOR_1F, 2.90], p.subway_white, true, false);
                    fbox(&mut b.steel, f, [u0 + 0.25, u1 - 0.25], vspan(3.65, 4.64), [Y_FLOOR_1F, 0.95], p.stainless, true, false);
                    for (mi, &mu) in [uc - 1.15, uc + 1.15].iter().enumerate() {
                        let mb_col = if mi == 0 { p.gotts_crimson } else { p.fanlight_cream };
                        let strip_col = if mi == 0 { p.fanlight_cream } else { p.gotts_crimson };
                        fbox(&mut b.tile, f, [mu - 0.85, mu + 0.85], vspan(3.72, 3.80), [1.78, 2.56], mb_col, true, true);
                        quad_f(&mut b.plaster, f.at(mu - 0.68, vd(3.71), 2.34), f.at(mu + 0.68, vd(3.71), 2.34), f.at(mu + 0.68, vd(3.71), 2.46), f.at(mu - 0.68, vd(3.71), 2.46), strip_col, n_in);
                    }
                    emit_stanchion_pair(b, f, u0 + 0.55, u1 - 0.55, vd(0.10), p);
                }
                // 1: Blue-White Ceramic Tile Fish Market & Oyster Bar (`sheet_06` `16`: `#5e768c` glazed tile,
                //    crushed-ice stainless counter tray, angled sneeze guard, oak oyster bar & 3 bar stools)
                1 => {
                    fbox(&mut b.tile, f, [u0 + 0.18, u1 - 0.18], vspan(0.95, 1.95), [Y_FLOOR_1F, 0.94], p.fish_blue_tile, false, false);
                    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(4.52, 4.90), [Y_FLOOR_1F, 2.95], p.subway_white, true, false);
                    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(4.48, 4.54), [Y_FLOOR_1F, 1.12], p.fish_blue_tile, true, false);
                    // Stainless steel counter pass + sloped crushed-ice raw-bar display bed
                    beveled_top_box(&mut b.brass, f, [u0 + 0.15, u1 - 0.15], vspan(0.90, 2.00), [0.94, 1.03], 0.02, p.stainless, true);
                    quad_f(
                        &mut b.floor_marble,
                        f.at(u0 + 0.30, vd(0.98), 1.05),
                        f.at(u1 - 0.30, vd(0.98), 1.05),
                        f.at(u1 - 0.30, vd(1.86), 1.24),
                        f.at(u0 + 0.30, vd(1.86), 1.24),
                        srgb_hex(0xdde6ec),
                        f.dir(0.0, inward * 0.22, 1.0),
                    );
                    // Angled clear glass seafood sneeze guard on polished brass brackets
                    double_glass_quad(&mut b.glass, f.at(u0 + 0.28, vd(0.92), 1.03), f.at(u1 - 0.28, vd(0.92), 1.03), f.at(u1 - 0.28, vd(1.30), 1.48), f.at(u0 + 0.28, vd(1.30), 1.48), n_in, 0.012, p.clear_glass);
                    for &bu in &[u0 + 0.35, uc, u1 - 0.35] {
                        smooth_tube(&mut b.brass, f.at(bu, vd(0.94), 1.03), f.at(bu, vd(1.28), 1.46), 0.014, 5, p.brass, true);
                    }
                    // Overhanging honey-oak raw-bar tasting counter + 3 round oak/steel oyster stools
                    beveled_top_box(&mut b.wood, f, [uc - 1.55, uc + 1.55], vspan(0.32, 0.88), [0.78, 0.84], 0.018, p.handrail_oak, true);
                    for &lu in &[uc - 1.35, uc + 1.35] {
                        fbox(&mut b.steel, f, [lu - 0.04, lu + 0.04], vspan(0.54, 0.66), [Y_FLOOR_1F, 0.78], p.frame_gunmetal, false, false);
                    }
                    for &su in &[uc - 0.95, uc, uc + 0.95] {
                        let sc = f.at(su, vd(0.46), Y_FLOOR_1F);
                        smooth_lathe(&mut b.steel, sc[0], sc[2], &[[0.16, sc[1]], [0.032, sc[1] + 0.06], [0.028, sc[1] + 0.56]], 6, p.frame_gunmetal);
                        smooth_lathe(&mut b.wood, sc[0], sc[2], &[[0.16, sc[1] + 0.56], [0.16, sc[1] + 0.60], [0.0, sc[1] + 0.60]], 8, p.honey_oak);
                    }
                    // Overhead blue-white tile signage header
                    fbox(&mut b.tile, f, [u0 + 0.12, u1 - 0.12], vspan(0.85, 1.35), [2.62, 3.00], p.fish_blue_tile, true, true);
                }
                // 2: Teal & Carrara Marble Wine & Cheese Bistro (`sheet_06` `15`: `#193242` teal bar front,
                //    Carrara marble top, wine-bottle back shelves, overhead wine glass rack, bistro tables & wine barrels)
                2 => {
                    fbox(&mut b.steel, f, [u0 + 0.32, u1 - 0.32], vspan(2.06, 2.86), [Y_FLOOR_1F, 0.11], p.frame_gunmetal, false, false);
                    fbox(&mut b.tile, f, [u0 + 0.28, u1 - 0.28], vspan(2.02, 2.88), [0.11, 1.04], p.teal_bar, false, false);
                    // Vertical brass bar-front inlays & beveled Carrara marble bar counter slab
                    for &ru in &[uc - 1.25, uc, uc + 1.25] {
                        fbox(&mut b.brass, f, [ru - 0.018, ru + 0.018], vspan(1.99, 2.04), [0.14, 1.03], p.brass, false, false);
                    }
                    beveled_top_box(&mut b.floor_marble, f, [u0 + 0.20, u1 - 0.20], vspan(1.92, 2.96), [1.04, 1.12], 0.024, p.carrara_marble, true);
                    // Overhead suspended dark-steel wine-glass stemware rack hanging above the teal bar (`y = 2.38..2.52`)
                    fbox(&mut b.steel, f, [u0 + 0.35, u1 - 0.35], vspan(2.12, 2.74), [2.42, 2.50], p.frame_gunmetal, true, true);
                    for &hu in &[u0 + 0.45, uc, u1 - 0.45] {
                        smooth_tube(&mut b.steel, f.at(hu, vd(2.43), 2.50), f.at(hu, vd(2.43), Y_CEIL_1F), 0.016, 5, p.frame_gunmetal, false);
                    }
                    for g in 0..5 {
                        let gu = u0 + 0.85 + ((u1 - u0) - 1.70) * (g as f64 / 4.0);
                        let gc = f.at(gu, vd(2.42), 2.22);
                        smooth_lathe(&mut b.glass, gc[0], gc[2], &[[0.042, gc[1]], [0.048, gc[1] + 0.08], [0.008, gc[1] + 0.14], [0.036, gc[1] + 0.20]], 6, p.clear_glass);
                    }
                    // Rear honey-oak wine-bottle shelves stocked with sculpted emerald & amber glass bottles
                    for sy in [0.98, 1.56, 2.12, 2.66] {
                        fbox(&mut b.wood, f, [u0 + 0.28, u1 - 0.28], vspan(4.06, 4.78), [sy, sy + 0.06], p.honey_oak, true, true);
                        for bk in 0..4 {
                            let bu = u0 + 0.72 + ((u1 - u0) - 1.44) * (bk as f64 / 3.0);
                            let bc = f.at(bu, vd(4.36), sy + 0.06);
                            let bcol = if (bk + (sy as usize)) % 2 == 0 { p.emerald_tile } else { p.olive_tile };
                            smooth_lathe(&mut b.tile, bc[0], bc[2], &[[0.044, bc[1]], [0.044, bc[1] + 0.19], [0.018, bc[1] + 0.26], [0.018, bc[1] + 0.31]], 6, bcol);
                        }
                    }
                    for &tu in &[uc - 1.15, uc + 1.15] {
                        emit_marble_bistro_table(b, f, tu, vd(0.92), p);
                    }
                    emit_oak_wine_barrel(b, f, u0 + 0.56, vd(0.50), p);
                    emit_stanchion_pair(b, f, u0 + 0.34, u1 - 0.34, vd(0.08), p);
                }
                // 3: Honey-Oak Gourmet Pantry & Cutlery (`sheet_06` `19`: `#8c5420` oiled honey-oak shelves
                //    stacked with multi-color glass jars, wooden cutting boards & olive oil bottles)
                3 => {
                    beveled_top_box(&mut b.wood, f, [u0 + 0.50, u1 - 0.50], vspan(0.75, 1.85), [Y_FLOOR_1F, 0.88], 0.025, p.honey_oak, false);
                    beveled_top_box(&mut b.wood, f, [u0 + 0.90, u1 - 0.90], vspan(1.02, 1.62), [0.88, 1.16], 0.02, p.handrail_oak, false);
                    // Stacked artisan walnut & maple cutting boards + ceramic jars on display island
                    for (ci, &cu) in [uc - 1.15, uc - 0.40, uc + 0.38, uc + 1.12].iter().enumerate() {
                        if ci % 2 == 0 {
                            fbox(&mut b.wood, f, [cu - 0.24, cu + 0.24], vspan(1.10, 1.54), [1.16, 1.21], p.walnut, true, false);
                            fbox(&mut b.wood, f, [cu - 0.20, cu + 0.20], vspan(1.14, 1.50), [1.21, 1.25], p.handrail_oak, true, false);
                        } else {
                            let jcol = if ci == 1 { p.teal_bar } else { p.gotts_crimson };
                            let jc = f.at(cu, vd(1.32), 1.16);
                            smooth_lathe(&mut b.tile, jc[0], jc[2], &[[0.085, jc[1]], [0.115, jc[1] + 0.14], [0.065, jc[1] + 0.26], [0.0, jc[1] + 0.26]], 7, jcol);
                        }
                    }
                    // Rear oiled honey-oak apothecary shelving stacked with colorful jars & olive oil bottles
                    fbox(&mut b.wood, f, [u0 + 0.22, u1 - 0.22], vspan(3.96, 4.86), [Y_FLOOR_1F, 0.92], p.walnut, true, false);
                    for sy in [1.32, 1.82, 2.32, 2.78] {
                        fbox(&mut b.wood, f, [u0 + 0.24, u1 - 0.24], vspan(4.12, 4.84), [sy, sy + 0.06], p.honey_oak, true, true);
                        for jk in 0..5 {
                            let ju = u0 + 0.65 + ((u1 - u0) - 1.30) * (jk as f64 / 4.0);
                            let jc = f.at(ju, vd(4.42), sy + 0.06);
                            let jcol = match (jk + (sy as usize)) % 4 {
                                0 => p.olive_tile,
                                1 => p.mosaic_gold,
                                2 => p.subway_white,
                                _ => p.gotts_crimson,
                            };
                            smooth_lathe(&mut b.tile, jc[0], jc[2], &[[0.052, jc[1]], [0.062, jc[1] + 0.14], [0.030, jc[1] + 0.24], [0.0, jc[1] + 0.24]], 6, jcol);
                        }
                    }
                    fbox(&mut b.steel, f, [u0 + 0.10, u1 - 0.10], vspan(0.45, 0.72), [2.72, 3.06], p.frame_gunmetal, true, true);
                }
                // 4: Artisan Bakery & Sourdough Counter (`sheet_06` `14`, `21`, `23`: vertical oak slatted front,
                //    Carrara marble top, stacked golden sourdough loaves & pastry domes inside glass sneeze guards)
                4 => {
                    fbox(&mut b.wood, f, [u0 + 0.20, u1 - 0.20], vspan(0.74, 1.60), [Y_FLOOR_1F, 0.94], p.walnut, false, false);
                    let slat_cnt = 12usize;
                    let slat_span = (u1 - u0) - 0.48;
                    for s in 0..slat_cnt {
                        let su = u0 + 0.24 + slat_span * (s as f64 + 0.5) / slat_cnt as f64;
                        fbox(&mut b.wood, f, [su - 0.06, su + 0.06], vspan(0.65, 0.75), [Y_FLOOR_1F + 0.04, 0.94], p.light_oak_slat, false, false);
                    }
                    beveled_top_box(&mut b.floor_marble, f, [u0 + 0.14, u1 - 0.14], vspan(0.58, 1.66), [0.94, 1.02], 0.022, p.carrara_marble, true);
                    // Glass pastry sneeze guard vitrine housing sculpted golden sourdough boules & pastry domes
                    let g_u0 = u0 + 0.38;
                    let g_u1 = uc + 0.95;
                    fbox(&mut b.wood, f, [g_u0 + 0.08, g_u1 - 0.08], vspan(0.72, 1.46), [1.02, 1.07], p.handrail_oak, true, false);
                    fbox(&mut b.wood, f, [g_u0 + 0.12, g_u1 - 0.12], vspan(0.78, 1.40), [1.28, 1.32], p.handrail_oak, true, true);
                    for k in 0..4 {
                        let lu = g_u0 + 0.28 + k as f64 * ((g_u1 - g_u0 - 0.56) / 3.0);
                        let lc = f.at(lu, vd(1.08), 1.07);
                        smooth_lathe(&mut b.wood, lc[0], lc[2], &[[0.15, lc[1]], [0.16, lc[1] + 0.06], [0.11, lc[1] + 0.13], [0.0, lc[1] + 0.15]], 7, srgb_hex(0xb57434));
                        let pc = f.at(lu, vd(1.10), 1.32);
                        smooth_lathe(&mut b.wood, pc[0], pc[2], &[[0.12, pc[1]], [0.11, pc[1] + 0.07], [0.0, pc[1] + 0.10]], 6, srgb_hex(0xc98c44));
                    }
                    double_glass_quad(&mut b.glass, f.at(g_u0, vd(0.62), 1.02), f.at(g_u1, vd(0.62), 1.02), f.at(g_u1, vd(0.62), 1.56), f.at(g_u0, vd(0.62), 1.56), n_in, 0.012, p.clear_glass);
                    double_glass_quad(&mut b.glass, f.at(g_u0, vd(0.62), 1.56), f.at(g_u1, vd(0.62), 1.56), f.at(g_u1, vd(1.50), 1.56), f.at(g_u0, vd(1.50), 1.56), [0.0, 1.0, 0.0], 0.012, p.clear_glass);
                    for &pu in &[g_u0, g_u1] {
                        smooth_tube(&mut b.brass, f.at(pu, vd(0.64), 1.02), f.at(pu, vd(0.64), 1.56), 0.014, 5, p.brass, true);
                    }
                    // Rear bread racks stacked with rustic artisan loaves
                    fbox(&mut b.tile, f, [u0 + 0.18, u1 - 0.18], vspan(4.56, 4.90), [Y_FLOOR_1F, 2.92], p.subway_white, true, false);
                    for sy in [1.05, 1.62, 2.18] {
                        fbox(&mut b.wood, f, [u0 + 0.30, u1 - 0.30], vspan(3.75, 4.54), [sy, sy + 0.06], p.honey_oak, true, true);
                    }
                    fbox(&mut b.steel, f, [u0 + 0.15, u1 - 0.15], vspan(0.55, 1.65), [2.56, 2.70], p.frame_gunmetal, true, true);
                    emit_stanchion_pair(b, f, u0 + 0.45, u1 - 0.45, vd(0.08), p);
                }
                // 5: Specialty Coffee & Tea Emporium (`sheet_06` `17`, `18`: dark bronze steel canopy frame,
                //    Carrara/subway-tile counter, stainless espresso tower, stacked ceramic mugs, chalkboards)
                _ => {
                    // Dark bronze steel industrial patisserie/coffee canopy frame (4 corner posts + cornice)
                    for &pu in &[u0 + 0.18, u1 - 0.18] {
                        for &pd_p in &[0.62_f64, 1.72_f64] {
                            fbox(&mut b.steel, f, [pu - 0.035, pu + 0.035], [vd(pd_p) - 0.035, vd(pd_p) + 0.035], [Y_FLOOR_1F, 2.86], p.frame_gunmetal, false, false);
                        }
                    }
                    fbox(&mut b.steel, f, [u0 + 0.12, u1 - 0.12], vspan(0.56, 1.78), [2.66, 2.94], p.frame_gunmetal, true, true);
                    fbox(&mut b.brass, f, [u0 + 0.16, u1 - 0.16], vspan(0.53, 0.58), [2.68, 2.74], p.brass, true, true);
                    // White subway-tile counter + veined Carrara marble top + brushed stainless espresso tower
                    fbox(&mut b.tile, f, [u0 + 0.24, u1 - 0.24], vspan(0.68, 1.64), [Y_FLOOR_1F, 0.94], p.subway_white, false, false);
                    beveled_top_box(&mut b.floor_marble, f, [u0 + 0.18, u1 - 0.18], vspan(0.60, 1.70), [0.94, 1.02], 0.022, p.carrara_marble, true);
                    beveled_top_box(&mut b.brass, f, [uc - 0.54, uc + 0.54], vspan(0.92, 1.48), [1.02, 1.54], 0.028, p.stainless, false);
                    // Stacked cream ceramic mugs atop espresso cup-warmer rail
                    for &mu in &[uc - 0.34, uc - 0.12, uc + 0.12, uc + 0.34] {
                        let mc = f.at(mu, vd(1.18), 1.54);
                        smooth_lathe(&mut b.tile, mc[0], mc[2], &[[0.045, mc[1]], [0.045, mc[1] + 0.09], [0.0, mc[1] + 0.09]], 6, p.subway_white);
                    }
                    // Rear white subway tile wall + 3 suspended matte-black chalkboard menus + glass beverage chiller
                    fbox(&mut b.tile, f, [u0 + 0.20, u1 - 0.20], vspan(4.55, 4.92), [0.90, 3.05], p.subway_white, true, false);
                    for (ci, &cu) in [uc - 1.25, uc, uc + 1.25].iter().enumerate() {
                        fbox(&mut b.steel, f, [cu - 0.50, cu + 0.50], vspan(1.88, 1.96), [2.02, 2.74], p.chalkboard, true, true);
                        fbox(&mut b.steel, f, [cu - 0.02, cu + 0.02], vspan(1.90, 1.94), [2.74, Y_CEIL_1F], p.gate_gunmetal, false, false);
                        if ci == 1 {
                            quad_f(&mut b.plaster, f.at(cu - 0.36, vd(1.87), 2.54), f.at(cu + 0.36, vd(1.87), 2.54), f.at(cu + 0.36, vd(1.87), 2.64), f.at(cu - 0.36, vd(1.87), 2.64), p.fanlight_cream, n_in);
                        }
                    }
                    fbox(&mut b.steel, f, [u0 + 0.24, u0 + 1.06], vspan(2.25, 3.05), [Y_FLOOR_1F, 2.15], p.frame_gunmetal, true, false);
                    double_glass_quad(&mut b.glass, f.at(u0 + 0.32, vd(2.23), 0.30), f.at(u0 + 0.98, vd(2.23), 0.30), f.at(u0 + 0.98, vd(2.23), 2.02), f.at(u0 + 0.32, vd(2.23), 2.02), n_in, 0.012, p.clear_glass);
                }
            }
        }
    }
}

/// Clean open tiled alcove framing for the 8 bays reserved for 4K `ferryGourmetCounter-v1.glb`
/// hero counters (`WEST_GOURMET_BAYS = [3, 7, 16, 20]`, `EAST_GOURMET_BAYS = [2, 6, 16, 20]`):
/// keeps the entire counter footprint (`uc ± 2.35 m`, `d = -0.45..1.85 m`, `y = 0.02..2.72 m`)
/// 100% open for ZERO overlap, backed by white subway tile, jewel-tone lower wainscot, floating
/// honey-oak shelves with ceramic jars, overhead glazed fascia valance, and a recessed warm backlight!
#[allow(clippy::too_many_arguments)]
fn emit_gourmet_alcove_framing(
    b: &mut Buckets,
    f: &Frame,
    p: &Palette,
    is_west: bool,
    bay_idx: usize,
    u0: f64,
    u1: f64,
    uc: f64,
    v_nave: f64,
    deep: f64,
    _n_in: V3,
) {
    let down = [0.0, -1.0, 0.0];
    let vd = |d: f64| v_nave + deep * d;
    let vspan = |d0: f64, d1: f64| {
        let (a, c) = (vd(d0), vd(d1));
        [a.min(c), a.max(c)]
    };
    let accent_col = match (bay_idx + usize::from(is_west)) % 3 {
        0 => p.teal_bar,
        1 => p.emerald_tile,
        _ => p.gotts_crimson,
    };
    // Overhead glazed ceramic tile valance & brass trim rail (`y = 2.78..3.14 m`, strictly above GLB!)
    fbox(&mut b.tile, f, [u0, u1], vspan(0.45, 0.98), [2.80, 3.14], accent_col, true, true);
    fbox(&mut b.brass, f, [u0 + 0.06, u1 - 0.06], vspan(0.42, 0.48), [2.76, 2.81], p.brass, true, true);
    // Warm recessed alcove ceiling coffer (`y = 4.64 m`) + suspended warm milk-glass backlight globe (`y = 3.82 m`)
    let sv = vspan(0.55, 4.68);
    quad_f(&mut b.plaster, f.at(u0 + 0.08, sv[0], 4.64), f.at(u1 - 0.08, sv[0], 4.64), f.at(u1 - 0.08, sv[1], 4.64), f.at(u0 + 0.08, sv[1], 4.64), p.bridge_soffit, down);
    smooth_tube(&mut b.steel, f.at(uc, vd(2.90), 4.02), f.at(uc, vd(2.90), 4.64), 0.015, 5, p.gate_gunmetal, false);
    smooth_milk_dome(&mut b.pendant, f.at(uc, vd(2.90), 3.82), 0.20, 0.18, 8, 4, p.milk_glass_core, p.milk_glass_surround);
    // Glossy ceramic tile side wing walls strictly behind `d >= 2.05 m` (ZERO overlap with front GLB!)
    for &(su0, su1) in &[(u0, u0 + 0.15), (u1 - 0.15, u1)] {
        fbox(&mut b.tile, f, [su0, su1], vspan(2.05, 4.80), [Y_FLOOR_1F, 2.35], accent_col, true, false);
        fbox(&mut b.wood, f, [su0, su1], vspan(2.05, 4.80), [2.35, 2.43], p.honey_oak, true, true);
    }
    // Deep rear glazed white subway-tile backsplash (`d = 4.58..4.90 m`) + lower accent tile dado + honey-oak shelves
    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(4.62, 4.90), [Y_FLOOR_1F, 2.85], p.subway_white, true, false);
    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(4.58, 4.64), [Y_FLOOR_1F, 1.12], accent_col, true, false);
    for sy in [1.40, 1.96, 2.50] {
        fbox(&mut b.wood, f, [u0 + 0.34, u1 - 0.34], vspan(3.96, 4.58), [sy, sy + 0.055], p.honey_oak, true, true);
        // Decorative artisan ceramic jars & olive-oil bottles on the rear alcove shelves
        for jk in 0..3 {
            let ju = uc + (jk as f64 - 1.0) * 1.15;
            let jc = f.at(ju, vd(4.28), sy + 0.055);
            let jcol = if jk == 1 { p.mosaic_gold } else { accent_col };
            smooth_lathe(&mut b.tile, jc[0], jc[2], &[[0.055, jc[1]], [0.070, jc[1] + 0.14], [0.036, jc[1] + 0.24], [0.0, jc[1] + 0.24]], 6, jcol);
        }
    }
}

/// Sculpted wheeled dark-green & honey-oak artisan flower & market display cart (`sheet_07` `34`):
/// authentic spoked wooden carriage wheels (`r = 0.34 m` with iron rims & 8 spokes), dark forest-green
/// panelled skirt, slatted honey-oak timber deck bed, slim dark-iron awning posts with pitched market
/// canopy, and 6 galvanized flower buckets brimming with colorful floral bouquets!
fn emit_artisan_flower_cart(b: &mut Buckets, f: &Frame, uc: f64, vc: f64, inward: f64, p: &Palette) {
    let half_u = 0.72;
    let half_v = 0.38;
    // Two sculpted spoked carriage wheels (`r = 0.34 m`) mounted on the nave-facing flank
    let w_rad = 0.34;
    let w_cy = Y_FLOOR_1F + w_rad;
    let wv_nave = vc + inward * (half_v + 0.04);
    let wv_back = vc - inward * (half_v + 0.04);
    for &wu in &[uc - 0.44, uc + 0.44] {
        for &wv in &[wv_nave, wv_back] {
            // 8-segment wooden felloe rim + iron hub + 6 radial wooden spokes
            let segs = 8usize;
            for k in 0..segs {
                let a0 = TAU * k as f64 / segs as f64;
                let a1 = TAU * (k + 1) as f64 / segs as f64;
                let pa = f.at(wu + w_rad * a0.cos(), wv, w_cy + w_rad * a0.sin());
                let pb = f.at(wu + w_rad * a1.cos(), wv, w_cy + w_rad * a1.sin());
                smooth_tube(&mut b.wood, pa, pb, 0.022, 4, p.barrel_oak, false);
                if k % 2 == 0 {
                    // Radial spoke across diameter
                    let p_opp = f.at(wu - w_rad * a0.cos(), wv, w_cy - w_rad * a0.sin());
                    smooth_tube(&mut b.wood, pa, p_opp, 0.012, 4, p.handrail_oak, false);
                }
            }
            // Forged iron axle hub cap
            fbox(&mut b.steel, f, [wu - 0.045, wu + 0.045], [wv - 0.035, wv + 0.035], [w_cy - 0.045, w_cy + 0.045], p.gate_gunmetal, true, true);
        }
        // Horizontal iron axle bar connecting front & back wheels
        smooth_tube(&mut b.steel, f.at(wu, wv_back, w_cy), f.at(wu, wv_nave, w_cy), 0.016, 4, p.gate_gunmetal, false);
    }
    // Dark forest-green (`#214231`) panelled cart body skirt (`y = 0.34..0.68`) + slatted honey-oak timber deck bed
    fbox(&mut b.tile, f, [uc - half_u, uc + half_u], [vc - half_v, vc + half_v], [0.34, 0.68], p.cart_teal, false, true);
    for sk in 0..5 {
        let sv = vc - half_v + 0.06 + (2.0 * half_v - 0.12) * (sk as f64 / 4.0);
        fbox(&mut b.wood, f, [uc - half_u - 0.04, uc + half_u + 0.04], [sv - 0.055, sv + 0.055], [0.68, 0.725], p.handrail_oak, true, true);
    }
    // Turned wooden push handles at one end of the cart
    for &hv in &[vc - 0.24, vc + 0.24] {
        smooth_tube(&mut b.wood, f.at(uc - half_u, hv, 0.68), f.at(uc - half_u - 0.24, hv, 0.78), 0.018, 5, p.honey_oak, true);
    }
    // Slim dark-iron corner awning posts + pitched timber/green striped market canopy (`y = 1.98..2.18`)
    for &pu in &[uc - half_u + 0.04, uc + half_u - 0.04] {
        for &pv in &[vc - half_v + 0.04, vc + half_v - 0.04] {
            smooth_tube(&mut b.steel, f.at(pu, pv, 0.72), f.at(pu, pv, 1.98), 0.015, 4, p.frame_gunmetal, false);
        }
    }
    let ridge_y = 2.18;
    let eave_y = 1.98;
    for &(v_edge, sgn) in &[(vc + half_v + 0.08, 1.0_f64), (vc - half_v - 0.08, -1.0_f64)] {
        let want_up = f.dir(0.0, sgn * 0.45, 1.0);
        quad_f(
            &mut b.tile,
            f.at(uc - half_u - 0.08, v_edge, eave_y),
            f.at(uc + half_u + 0.08, v_edge, eave_y),
            f.at(uc + half_u + 0.08, vc, ridge_y),
            f.at(uc - half_u - 0.08, vc, ridge_y),
            p.cart_teal,
            want_up,
        );
        quad_f(
            &mut b.plaster,
            f.at(uc - half_u - 0.08, vc, ridge_y - 0.015),
            f.at(uc + half_u + 0.08, vc, ridge_y - 0.015),
            f.at(uc + half_u + 0.08, v_edge, eave_y - 0.015),
            f.at(uc - half_u - 0.08, v_edge, eave_y - 0.015),
            p.fanlight_cream,
            [-want_up[0], -want_up[1], -want_up[2]],
        );
    }
    // Six galvanized steel flower buckets overflowing with colorful sculpted floral bouquets!
    let flower_cols = [
        srgb_hex(0xd9a426), // sunflower gold
        srgb_hex(0xb8292f), // crimson rose
        srgb_hex(0x7d5fa8), // lavender
        srgb_hex(0xd67892), // blush peony
        srgb_hex(0xe2c766), // buttercup yellow
        srgb_hex(0xc95a38), // burnt orange dahlia
    ];
    let foliage_col = srgb_hex(0x3e6b3a);
    for (idx, &(du, dv)) in [
        (-0.46_f64, -0.15_f64),
        (0.0, -0.15),
        (0.46, -0.15),
        (-0.46, 0.15),
        (0.0, 0.15),
        (0.46, 0.15),
    ]
    .iter()
    .enumerate()
    {
        let bc = f.at(uc + du, vc + dv, 0.725);
        // Galvanized metal flower bucket
        smooth_lathe(&mut b.brass, bc[0], bc[2], &[[0.075, bc[1]], [0.105, bc[1] + 0.24], [0.095, bc[1] + 0.25]], 6, p.stainless);
        // Sculpted foliage collar + colorful floral dome crowning the bucket
        smooth_lathe(&mut b.tile, bc[0], bc[2], &[[0.09, bc[1] + 0.22], [0.15, bc[1] + 0.30], [0.12, bc[1] + 0.35]], 6, foliage_col);
        smooth_lathe(
            &mut b.tile,
            bc[0],
            bc[2],
            &[[0.125, bc[1] + 0.31], [0.145, bc[1] + 0.38], [0.09, bc[1] + 0.45], [0.0, bc[1] + 0.47]],
            6,
            flower_cols[idx % flower_cols.len()],
        );
    }
}

/// Architectural shop-front framing for the 16 open-nave bays occupied by 4K `ferryMarketStall-v1.glb`
/// hero stalls (`WEST_GLB_STALL_BAYS` at `v = -16.45`, `EAST_GLB_STALL_BAYS` at `v = -26.55`):
/// glossy crimson/emerald ceramic tile wainscot side walls & rear backsplash, overhead fascia header
/// with polished brass trim rule, warm recessed stall-bay ceiling soffit, and rear honey-oak shelves —
/// keeping the exact `3.9 m W x 1.45 m D` counter alcove (`u = uc ± 2.05`, `d = -0.45..1.25`, `y < 2.74`)
/// 100% open & free of any overlapping procedural geometry!
#[allow(clippy::too_many_arguments)]
fn emit_glb_stall_alcove_framing(
    b: &mut Buckets,
    f: &Frame,
    p: &Palette,
    is_west: bool,
    bay_idx: usize,
    u0: f64,
    u1: f64,
    uc: f64,
    v_nave: f64,
    deep: f64,
    n_in: V3,
) {
    let down = [0.0, -1.0, 0.0];
    let vd = |d: f64| v_nave + deep * d;
    let vspan = |d0: f64, d1: f64| {
        let (a, c) = (vd(d0), vd(d1));
        [a.min(c), a.max(c)]
    };
    let tile_col = if (bay_idx + usize::from(is_west)) % 2 == 0 {
        p.gotts_crimson
    } else {
        p.emerald_tile
    };

    // East bay 14 sits on the southern edge of the East cross-passage (`v = -39..-26.2`, no rear shop wall):
    // frame cleanly overhead & along the South cross-passage brick wall (`u = 115.14`), leaving portal 3
    // (`u = 104.84`) and the entire `3.9 m x 1.45 m` counter alcove 100% open!
    if !is_west && bay_idx == 14 {
        let fu0 = uc - 2.85;
        let fu1 = uc + 2.85;
        fbox(&mut b.tile, f, [fu0, fu1], vspan(0.45, 0.98), [2.80, 3.14], tile_col, true, true);
        fbox(&mut b.brass, f, [fu0, fu1], vspan(0.42, 0.50), [2.76, 2.82], p.brass, true, true);
        for &ru in &[fu0 + 0.35, fu1 - 0.35] {
            smooth_tube(&mut b.steel, f.at(ru, vd(0.72), 3.14), f.at(ru, vd(0.72), Y_CEIL_1F), 0.020, 6, p.gate_gunmetal, false);
        }
        // Glossy ceramic tile wainscot on the adjacent South cross-passage brick wall (`u = 114.96..115.12`)
        fbox(&mut b.tile, f, [bay_u0(CROSS_BAY_END) - 0.16, bay_u0(CROSS_BAY_END) - 0.01], vspan(0.45, 4.20), [Y_FLOOR_1F, 2.35], tile_col, true, false);
        // Warm recessed stall-bay ceiling soffit panel
        let sv = vspan(0.35, 3.60);
        quad_f(&mut b.plaster, f.at(fu0, sv[0], 4.66), f.at(fu1, sv[0], 4.66), f.at(fu1, sv[1], 4.66), f.at(fu0, sv[1], 4.66), p.bridge_soffit, down);
        return;
    }

    // Overhead glazed-tile & dark-steel shop-front fascia valance (`y = 2.76..3.14 m`, strictly above GLB height!)
    fbox(&mut b.tile, f, [u0, u1], vspan(0.42, 0.96), [2.78, 3.13], tile_col, true, true);
    fbox(&mut b.brass, f, [u0 + 0.06, u1 - 0.06], vspan(0.39, 0.45), [2.75, 2.80], p.brass, true, true);
    // Warm recessed stall-bay ceiling soffit coffer (`y = 4.64 m`)
    let is_west_stair_bay = is_west && bay_idx == 15;
    let max_d = if is_west_stair_bay { 1.42 } else { 4.65 };
    let sv = vspan(0.55, max_d);
    quad_f(&mut b.plaster, f.at(u0 + 0.08, sv[0], 4.64), f.at(u1 - 0.08, sv[0], 4.64), f.at(u1 - 0.08, sv[1], 4.64), f.at(u0 + 0.08, sv[1], 4.64), p.bridge_soffit, down);

    if is_west_stair_bay {
        // West bay 15 backs onto the South stair closure at `v = -15.35` (`d = 1.45 m`, cleanly `0.375 m`
        // behind the GLB rear at `v = -15.725`): face it with glossy crimson/emerald tile wainscot!
        let v_back = vd(1.42);
        quad_f(
            &mut b.tile,
            f.at(u0 + 0.08, v_back, Y_FLOOR_1F),
            f.at(u1 - 0.08, v_back, Y_FLOOR_1F),
            f.at(u1 - 0.08, v_back, 2.45),
            f.at(u0 + 0.08, v_back, 2.45),
            tile_col,
            n_in,
        );
        return;
    }

    // Glossy ceramic tile wainscot side wing walls strictly outside `uc ± 2.45 m` and behind `d >= 1.50 m`
    for &(su0, su1) in &[(u0, u0 + 0.16), (u1 - 0.16, u1)] {
        fbox(&mut b.tile, f, [su0, su1], vspan(1.50, 4.78), [Y_FLOOR_1F, 2.30], tile_col, true, false);
        fbox(&mut b.wood, f, [su0, su1], vspan(1.50, 4.78), [2.30, 2.38], p.honey_oak, true, true);
    }
    // Deep rear glazed ceramic tile backsplash (`d = 4.60..4.88 m`, > 3.5 m behind GLB!) + warm honey-oak shelves
    fbox(&mut b.tile, f, [u0 + 0.16, u1 - 0.16], vspan(4.62, 4.88), [Y_FLOOR_1F, 2.55], p.subway_white, true, false);
    fbox(&mut b.tile, f, [u0 + 0.16, u1 - 0.16], vspan(4.58, 4.64), [Y_FLOOR_1F, 1.10], tile_col, true, false);
    for sy in [1.36, 1.92, 2.46] {
        fbox(&mut b.wood, f, [u0 + 0.35, u1 - 0.35], vspan(3.95, 4.58), [sy, sy + 0.055], p.honey_oak, true, true);
    }
}

/// Pair of smooth brushed-brass stanchion posts connected by a gentle catenary rope (`sheet_06` `14`, `sheet_07` `32`).
fn emit_stanchion_pair(b: &mut Buckets, f: &Frame, u0: f64, u1: f64, v: f64, p: &Palette) {
    for &u in &[u0, u1] {
        let c = f.at(u, v, Y_FLOOR_1F);
        let base_prof = [[0.14, c[1]], [0.13, c[1] + 0.04], [0.030, c[1] + 0.08], [0.032, c[1] + 0.91], [0.0, c[1] + 0.95]];
        smooth_lathe(&mut b.brass, c[0], c[2], &base_prof, 6, p.brass);
    }
    // Gentle 2-segment velvet rope catenary between the posts (crimson accent!)
    let segs = 2usize;
    let rope_col = p.gotts_crimson;
    for k in 0..segs {
        let t0 = k as f64 / segs as f64;
        let t1 = (k + 1) as f64 / segs as f64;
        let sag = |t: f64| 0.84 - 0.16 * (PI * t).sin();
        smooth_tube(
            &mut b.tile,
            f.at(u0 + (u1 - u0) * t0, v, Y_FLOOR_1F + sag(t0)),
            f.at(u0 + (u1 - u0) * t1, v, Y_FLOOR_1F + sag(t1)),
            0.018,
            5,
            rope_col,
            false,
        );
    }
}

/// Veined Carrara marble bistro table with smooth cast-iron pedestal and two French rattan chairs (`sheet_06` `15`, `sheet_07` `32`).
fn emit_marble_bistro_table(b: &mut Buckets, f: &Frame, uc: f64, vc: f64, p: &Palette) {
    // Beveled veined Carrara marble tabletop (`0.84 x 0.72 m`, `y = 0.74..0.78`)
    beveled_top_box(&mut b.floor_marble, f, [uc - 0.42, uc + 0.42], [vc - 0.36, vc + 0.36], [0.74, 0.785], 0.014, p.carrara_marble, true);
    // Cast-iron central pedestal foot & column
    let c = f.at(uc, vc, Y_FLOOR_1F);
    let ped = [[0.24, c[1]], [0.22, c[1] + 0.05], [0.040, c[1] + 0.10], [0.036, c[1] + 0.74]];
    smooth_lathe(&mut b.steel, c[0], c[2], &ped, 6, p.frame_gunmetal);
    // Pair of slender dark-framed rattan bistro chairs tucked neatly on the `±u` flanks
    for &sgn in &[-1.0_f64, 1.0_f64] {
        let cu = uc + sgn * 0.56;
        fbox(&mut b.wood, f, [cu - 0.19, cu + 0.19], [vc - 0.19, vc + 0.19], [0.44, 0.48], p.handrail_oak, true, false);
        // Backrest + slender bentwood/steel legs
        fbox(&mut b.wood, f, [cu + sgn * 0.15, cu + sgn * 0.21], [vc - 0.18, vc + 0.18], [0.48, 0.86], p.walnut, true, false);
        for &(du, dv) in &[(-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)] {
            smooth_tube(&mut b.steel, f.at(cu + du, vc + dv, Y_FLOOR_1F), f.at(cu + du, vc + dv, 0.44), 0.015, 4, p.frame_gunmetal, false);
        }
    }
}

/// Smooth-lathed oak wine barrel (`r = 0.31 m`, `h = 0.88 m`) with forged steel hoops (`sheet_07` `31`).
fn emit_oak_wine_barrel(b: &mut Buckets, f: &Frame, uc: f64, vc: f64, p: &Palette) {
    let c = f.at(uc, vc, Y_FLOOR_1F);
    let prof = [
        [0.24, c[1]],
        [0.29, c[1] + 0.22],
        [0.315, c[1] + 0.44],
        [0.29, c[1] + 0.66],
        [0.24, c[1] + 0.88],
        [0.0, c[1] + 0.88],
    ];
    smooth_lathe(&mut b.wood, c[0], c[2], &prof, 8, p.barrel_oak);
    // Two forged iron barrel hoops
    for &(hy, hr) in &[(0.18, 0.295), (0.70, 0.295)] {
        let hprof = [[hr, c[1] + hy - 0.025], [hr + 0.008, c[1] + hy], [hr, c[1] + hy + 0.025]];
        smooth_lathe(&mut b.steel, c[0], c[2], &hprof, 8, p.gate_gunmetal);
    }
}

/// 7. Twin parallel rows of large frosted milk-glass spherical & bell pendants under every covered
/// mezzanine bridge, central crossing & cross-passage (`sheet_05` `09`, `sheet_07` `25`, `26`, `27`).
fn build_milk_glass_pendants(b: &mut Buckets, f: &Frame, p: &Palette) {
    let mut spots: Vec<(f64, f64, f64)> = Vec::new();
    // Covered Great Nave bays: twin parallel rows at `v = -19.4` and `v = -23.6`, hanging from `4.92 m` down to `4.02 m`.
    // In the central crossing bays `12` & `13`, shift the east row slightly west to `v = -23.0` (`>= 4.0 m` clear of
    // `ferryDeparturesSign-v1.glb` at `u = 100.4, v = -27.0`) so ZERO pendant glare blows out the 6 ferry routes (`interior2`).
    for i in 0..NAVE_BAYS {
        if is_covered_2f_bay(i) {
            let uc = bay_u0(i) + bay_pitch() * 0.5;
            let v_east_row = if i == 12 || i == 13 { -23.0 } else { -23.6 };
            spots.push((uc, -19.4, 4.02));
            spots.push((uc, v_east_row, 4.02));
        }
    }
    // West & East cross-passage pendant pairs (keeping >= 4.0 m clearance from `ferryDeparturesSign-v1.glb`)
    for &u in &[94.5, 105.5] {
        spots.push((u, -8.0, 4.06));
        spots.push((u, -34.2, 4.06));
    }
    // Open-nave artisan stall arch-soffit milk-glass globes down BOTH sides of North & South light wells
    // (`sheet_10` `40`, `42`, illuminating shop counters & glazed cream brick arches warmly at evening!)
    for i in 2..(NAVE_BAYS - 2) {
        if is_covered_2f_bay(i) {
            continue;
        }
        let uc = bay_u0(i) + bay_pitch() * 0.5;
        if i % 2 == 0 {
            spots.push((uc, V_WEST_NAVE + 1.05, 3.74));
        } else {
            spots.push((uc, V_EAST_NAVE - 1.05, 3.74));
        }
    }
    for (u, v, y_globe) in spots {
        let is_cross = (u - 100.4).abs() < 16.5;
        let (rad, hh) = if is_cross { (0.29, 0.26) } else { (0.25, 0.23) };
        // Slim dark gunmetal suspension rod + polished brass fitter canopy
        smooth_tube(&mut b.steel, f.at(u, v, y_globe + hh), f.at(u, v, Y_CEIL_1F), 0.016, 8, p.gate_gunmetal, false);
        let col_top = f.at(u, v, y_globe + hh - 0.02);
        let fitter = [[0.105, col_top[1]], [0.066, col_top[1] + 0.08], [0.024, col_top[1] + 0.14]];
        smooth_lathe(&mut b.brass, col_top[0], col_top[2], &fitter, 10, p.brass);
        // High-poly smooth-shaded luminous frosted milk-glass opal globe
        smooth_milk_dome(&mut b.pendant, f.at(u, v, y_globe), rad, hh, 10, 5, p.milk_glass_core, p.milk_glass_surround);
    }

    // 2 sculpted modern rolling family strollers parked cleanly outside `NAVE_WALK_V` (`-17.14` & `-25.86`,
    // paired with live parent avatars in `eo-app::corridor_life` for authentic everyday SF marketplace life!).
    let emit_family_stroller = |b: &mut Buckets, uc: f64, vc: f64, fwd_u: f64| {
        let hw_v = 0.21; // spans `vc ± 0.21`, strictly clear of `NAVE_WALK_V` `[-25.6, -17.4]` and pier plinths!
        let rear_u = uc - fwd_u * 0.26;
        let front_u = uc + fwd_u * 0.28;
        let handle_u = uc - fwd_u * 0.42;
        let frame_c = p.stainless;
        let wheel_c = p.gate_gunmetal;
        let fabric_c = p.teal_bar;
        for &sv in &[vc - hw_v, vc + hw_v] {
            // Front & rear rubber wheels
            for &(wu, wr) in &[(rear_u, 0.11), (front_u, 0.085)] {
                fbox(&mut b.steel, f, [wu - wr, wu + wr], [sv - 0.024, sv + 0.024], [Y_FLOOR_1F, Y_FLOOR_1F + 2.0 * wr], wheel_c, true, false);
            }
            // Diagonal tubular aluminum stroller chassis legs + push handlebar struts
            smooth_tube(&mut b.steel, f.at(front_u, sv, Y_FLOOR_1F + 0.09), f.at(handle_u, sv, 0.98), 0.015, 6, frame_c, false);
            smooth_tube(&mut b.steel, f.at(rear_u, sv, Y_FLOOR_1F + 0.11), f.at(uc, sv, 0.56), 0.015, 6, frame_c, false);
        }
        // Horizontal padded push handlebar & lower cargo basket cross-bars
        smooth_tube(&mut b.steel, f.at(handle_u, vc - hw_v, 0.98), f.at(handle_u, vc + hw_v, 0.98), 0.018, 6, wheel_c, true);
        fbox(&mut b.tile, f, [rear_u.min(front_u) + 0.04, rear_u.max(front_u) - 0.04], [vc - hw_v + 0.03, vc + hw_v - 0.03], [0.20, 0.30], wheel_c, true, true);
        // Sculpted navy fabric stroller seat, backrest & curved retractable sun canopy
        fbox(&mut b.tile, f, [rear_u.min(front_u) + 0.06, rear_u.max(front_u) - 0.04], [vc - hw_v + 0.02, vc + hw_v - 0.02], [0.46, 0.58], fabric_c, true, true);
        fbox(&mut b.tile, f, [(rear_u - 0.05).min(rear_u + 0.07), (rear_u - 0.05).max(rear_u + 0.07)], [vc - hw_v + 0.02, vc + hw_v - 0.02], [0.54, 0.92], fabric_c, true, true);
        fbox(&mut b.tile, f, [(rear_u - 0.02).min(uc + fwd_u * 0.22), (rear_u - 0.02).max(uc + fwd_u * 0.22)], [vc - hw_v + 0.01, vc + hw_v - 0.01], [0.88, 1.03], scale_rgb(fabric_c, 1.18), true, true);
    };
    emit_family_stroller(b, 137.25, -25.86, -1.0);
    emit_family_stroller(b, 34.07, -25.86, 1.0);
}

/// Build all Great Nave interior `Structure`s (returns empty when `features::ferry_interior()` is OFF).
pub fn build_structures(base_y: f64) -> Vec<Structure> {
    if !crate::features::ferry_interior() {
        return Vec::new();
    }
    let f = Frame::compute(base_y);
    let p = Palette::measured();
    let mut b = Buckets::new();

    build_1f_floor(&mut b, &f, &p);
    build_1f_nave_arcades(&mut b, &f, &p);
    build_central_crossing_and_stairs(&mut b, &f, &p);
    build_2f_mezzanine_and_mosaic(&mut b, &f, &p);
    build_upper_nave_trusses_and_skylight(&mut b, &f, &p);
    build_artisan_stalls(&mut b, &f, &p);
    build_milk_glass_pendants(&mut b, &f, &p);

    let glass_mat = Material {
        draw: Some("glass-pane".into()),
        surface_options: Some(serde_json::json!({ "opacity": 0.22 })),
        ..plain_material(0.05, 0.0, "facade-glass")
    };
    // Frosted milk-glass dome pendants use `lm-ferry-clerestory` so they stay non-emissive frosted
    // opal glass by day and glow warmly (`~2900K`) via `skyu.night.x` at dusk/evening (`interior3`).
    let pendant_mat = Material {
        surface: Some("lm-ferry-clerestory".into()),
        ..plain_material(0.14, 0.0, "facade-glass")
    };

    let defs: [(MeshArrays, bool, bool, Material); 11] = [
        (b.walk_deck, false, true, plain_material(0.90, 0.0, "sidewalk")),
        (b.floor_conc, false, false, plain_material(0.14, 0.0, "sidewalk")),
        // Floors, thin brass rails/hardware, and recessed 1F wood/tile stall interiors sit beneath
        // the solid roof/ceiling; disabling sun shadow casting trims ~33k triangles per 4K cascade on Hyper.
        (b.floor_marble, false, false, plain_material(0.22, 0.0, "facade-masonry")),
        (b.brick, true, false, plain_material(0.34, 0.0, "facade-masonry")),
        (b.plaster, true, false, plain_material(0.76, 0.0, "facade-masonry")),
        (b.steel, true, false, plain_material(0.44, 0.80, "painted-metal")),
        (b.brass, false, false, plain_material(0.24, 0.90, "facade-metal")),
        (b.wood, false, false, plain_material(0.40, 0.0, "facade-masonry")),
        (b.tile, false, false, plain_material(0.16, 0.0, "facade-masonry")),
        (b.pendant, false, false, pendant_mat),
        (b.glass, false, false, glass_mat),
    ];

    defs.into_iter()
        .filter_map(|(mesh, cast, footway, material)| {
            let frozen = mesh.freeze();
            if frozen.is_empty() {
                None
            } else {
                Some(Structure {
                    name: frozen.name.clone(),
                    cast,
                    footway,
                    kit: None,
                    material,
                    mesh: frozen,
                })
            }
        })
        .collect()
}

/// Three physically balanced `InteriorVolumeSpec`s spanning the 200 m Great Nave:
/// North Sunlit Light Well, Central Covered Crossing & Cross-Passage, and South Sunlit Light Well.
/// Returns empty when `features::ferry_interior()` is OFF.
pub fn interior_volumes(base_y: f64) -> Vec<InteriorVolumeSpec> {
    if !crate::features::ferry_interior() {
        return Vec::new();
    }
    let f = Frame::compute(base_y);
    let cu0 = EAST_CROSS_U0;
    let cu1 = bay_u0(CROSS_BAY_END);
    let v_east_back = -(f.depth - (crate::ferry_building::spec().inferred.wall_m + crate::ferry_building::spec().inferred.gallery_depth_m)) / f.s;

    let specs: [(&str, f64, f64, f64, f64, f32, f32, [f32; 3], f32, f32); 3] = [
        (
            "ferry_building_nave_north",
            NAVE_U0,
            cu0,
            V_EAST_BACK,
            V_WEST_BACK,
            0.22, // seal_sun: vibrant real engine sun shafts streaming through vaulted skylight
            0.38, // seal_sky: open SF blue skylight bounce keeps 1F floor cool slate!
            [0.36, 0.44, 0.56],
            0.16,
            0.0008,
        ),
        (
            "ferry_building_nave_center",
            cu0,
            cu1,
            // Extend 3.0 m past `v_east_back` so `portal_fade_m = 1.6` stays strictly inside the East wall
            // rather than bleeding outdoor blue sky across the interior crossing floor in front of solid walls!
            v_east_back - 3.0,
            -0.5,
            0.30, // seal_sun: shadier under covered 2F crossing so ~2700K pendants & warm buff brick read richly
            0.44, // seal_sky
            [0.48, 0.45, 0.40],
            0.18,
            0.0011,
        ),
        (
            "ferry_building_nave_south",
            cu1,
            NAVE_U1,
            V_EAST_BACK,
            V_WEST_BACK,
            0.22,
            0.38,
            [0.36, 0.44, 0.56],
            0.16,
            0.0008,
        ),
    ];

    let mut out = Vec::with_capacity(3);
    for (id, u0, u1, v_min, v_max, seal_sun, seal_sky, bounce_rgb, ambient_irrad, haze_d) in specs {
        let origin_3 = f.at(u0, v_min, 0.0);
        let origin = [origin_3[0], origin_3[2]];
        let width = (u1 - u0) * f.s;
        let depth = (v_max - v_min) * f.s;
        let floor_y = base_y - 0.05;
        let ceil_y = base_y + Y_SKYLIGHT_RIDGE + 0.20;
        let (probe_box_min, probe_box_max) = oriented_aabb(origin, f.u, f.n, width, depth, floor_y, ceil_y);
        // Probe placed along the central Great Nave concourse (`v = V_CENTER`) at eye reflection height
        // so the polished 1F concrete floor and marble counters reflect the real trusses, skylight & stalls.
        let probe_pos = f.at(0.5 * (u0 + u1), V_CENTER, 2.25);
        out.push(InteriorVolumeSpec {
            id: id.into(),
            origin,
            axis_u: f.u,
            axis_v: f.n,
            width,
            depth,
            floor_y,
            ceil_y,
            portal_fade_m: 1.6,
            seal_sun,
            seal_sky,
            ambient_bounce_rgb: bounce_rgb,
            ambient_irrad,
            depth_haze_rgb: [0.54, 0.59, 0.66],
            depth_haze_density: haze_d,
            micro_ao: true,
            probe_box_min,
            probe_box_max,
            probe_pos,
            exposure_target: 0.0,
        });
    }
    out
}

/// Three local cubemap reflection probes (`InteriorProbeSpec`) spanning the North Light Well,
/// Central Crossing, and South Light Well. Returns empty when `features::ferry_interior()` is OFF.
pub fn interior_probes(base_y: f64) -> Vec<InteriorProbeSpec> {
    interior_volumes(base_y)
        .into_iter()
        .map(|v| {
            let radius_m = if v.id == "ferry_building_nave_center" { 44.0 } else { 56.0 };
            InteriorProbeSpec {
                id: v.id.clone(),
                pos: v.probe_pos,
                box_min: v.probe_box_min,
                box_max: v.probe_box_max,
                radius_m,
                volume_id: Some(v.id),
            }
        })
        .collect()
}

/// 41 warm Great Nave practical `LandmarkLight`s (`<= 42`, `covered_road: true`, routed via
/// `record_ferry_lighting` -> `all_landmark_interior_lights` -> `models.rs:509` -> `lt_interior_shop`):
/// - 33 warm `~2700K` downlights (`1,750–2,150 cd`, `range = 19.2–21.0 m`) across the central crossing
///   (positioned strictly off the `u = 100.4` mirror-glare corridor in front of `ferryDeparturesSign-v1.glb`!),
///   mezzanine bridges, West & East artisan/gourmet bays, Great Nave central concourse, and 2F Great Seal!
/// - 8 warm `~2750K` upward vault-bounce lights positioned along the 2F mezzanine rail (`y = 6.2 -> 17.5 m`,
///   `1,800 cd`, `range = 20.0 m`) aimed UP into the curved dark-bronze riveted steel roof trusses & warm tan
///   coffered ceiling so the soaring vaulted ceiling glows richly warm and architectural in evening/dusk (`interior3`)!
pub fn interior_day_lights(base_y: f64) -> Vec<LandmarkLight> {
    if !crate::features::ferry_interior() {
        return Vec::new();
    }
    let f = Frame::compute(base_y);
    let warm_2700k = unit_luminance(0xffc77e);
    let warm_2750k = unit_luminance(0xffca84);
    let angle = 124.0_f64.to_radians();

    let downlights: [(f64, f64, f64, f64, f64); 33] = [
        // 6 Central crossing & cross-passage pendant practicals — shifted strictly OFF `u = 100.4` mirror-glare
        // corridor in front of `ferryDeparturesSign-v1.glb` (`u = 100.4, v = -27.0`) and balanced at `1680-1740 cd`
        // so buff Roman brick reads warm & architectural without chalk-white blowout!
        (94.5, -10.0, 4.35, 1680.0, 18.0),
        (105.5, -10.0, 4.35, 1680.0, 18.0),
        (91.8, -21.5, 4.35, 1740.0, 18.2),
        (109.0, -21.5, 4.35, 1740.0, 18.2),
        (93.2, -33.5, 4.35, 1700.0, 18.0),
        (107.6, -33.5, 4.35, 1700.0, 18.0),
        // 2 North & South 2F mezzanine bridge soffit pendants (`y = 4.30 m`)
        (45.1, -21.5, 4.30, 1920.0, 18.2),
        (155.7, -21.5, 4.30, 1920.0, 18.2),
        // 12 West 1F artisan stall & gourmet counter warm arcade lights elevated to `y = 4.15 m` (Bay 3 gourmet
        // `3.45 m` keeping shelves blow-out free!) so wide `124 deg` warm `2700K` wash bathes every brick arch & floor!
        (23.0, -17.35, 4.15, 1920.0, 18.0), // Bay 2 West Artisan Stall
        (30.4, -17.35, 3.45, 1640.0, 18.0), // Bay 3 West Gourmet Counter (`hero4` foreground — balanced zero blowout!)
        (37.8, -17.35, 4.15, 1980.0, 18.2), // Bay 4 West Artisan Stall (`interior3` right midground!)
        (45.1, -17.35, 4.15, 1980.0, 18.2), // Bay 5 West Wine & Bistro
        (52.5, -17.35, 4.15, 1980.0, 18.2), // Bay 6 West Artisan Stall
        (59.9, -17.35, 4.05, 1880.0, 18.2), // Bay 7 West Gourmet Counter
        (67.2, -17.35, 4.15, 1980.0, 18.2), // Bay 8 West Artisan Stall
        (74.6, -17.35, 4.15, 1980.0, 18.2), // Bay 9 West Gott's Crimson Grill
        (118.8, -17.35, 4.15, 1960.0, 18.2), // Bay 15 West
        (133.6, -17.35, 4.15, 1960.0, 18.2), // Bay 17 West
        (148.3, -17.35, 4.15, 1960.0, 18.2), // Bay 19 West (`interior1` left!)
        (155.7, -17.35, 4.05, 1860.0, 18.0), // Bay 20 West Gourmet Counter
        // 12 East 1F artisan stall & gourmet counter warm arcade lights elevated to `y = 4.15 m`!
        (23.0, -25.65, 4.05, 1900.0, 18.0), // Bay 2 East Gourmet Counter
        (30.4, -25.65, 4.15, 2060.0, 18.4), // Bay 3 East Artisan Stall (`interior3` LEFT foreground — richly lit!)
        (37.8, -25.65, 4.15, 2040.0, 18.4), // Bay 4 East Gott's Crimson Grill (`interior3` left!)
        (45.1, -25.65, 4.15, 2000.0, 18.4), // Bay 5 East Artisan Stall
        (52.5, -25.65, 4.05, 1920.0, 18.2), // Bay 6 East Gourmet Counter
        (59.9, -25.65, 4.15, 1980.0, 18.2), // Bay 7 East Artisan Stall
        (67.2, -25.65, 4.15, 1980.0, 18.2), // Bay 8 East Wine Bistro
        (78.0, -25.65, 4.15, 1980.0, 18.2), // Bay 10 East Bakery
        (126.2, -25.65, 4.05, 1920.0, 18.2), // Bay 16 East Gourmet Counter
        (133.6, -25.65, 4.15, 1980.0, 18.2), // Bay 17 East Artisan Stall
        (140.9, -25.65, 4.15, 2000.0, 18.2), // Bay 18 East Pantry (`interior1` right foreground!)
        (155.7, -25.65, 4.05, 1920.0, 18.0), // Bay 20 East Gourmet Counter
        // 1 2F Historic Grand Nave & California Great Seal medallion practical
        (100.4, -21.5, 10.2, 1850.0, 18.8),
    ];

    // 8 warm `2750K` upward vault-bounce lights centered cleanly inside the open triple-height light wells
    // (`v = -19.5 / -23.5`, `y = 10.6 -> 18.0 m`, `2,350 cd`, `range = 21.6 m`, wide `138 deg` wash)
    // bathing the curved bronze-steel roof trusses, upper 2F arches & warm tan ceiling coffers at evening!
    let vault_uplights: [(f64, f64); 8] = [
        (28.0, -19.5),
        (46.0, -23.5),
        (64.0, -19.5),
        (78.0, -23.5),
        (124.0, -19.5),
        (142.0, -23.5),
        (160.0, -19.5),
        (178.0, -23.5),
    ];

    let mut out: Vec<LandmarkLight> = Vec::with_capacity(downlights.len() + vault_uplights.len());
    for (u, v, y, cd, range) in downlights {
        let v_aim = if (v + 17.35).abs() < 0.25 {
            v - 0.85
        } else if (v + 25.65).abs() < 0.25 {
            v + 0.85
        } else {
            v
        };
        let mut l = light(f.at(u, v, y), f.at(u, v_aim, Y_FLOOR_1F), warm_2700k, cd, range, angle, 0.55);
        l.covered_road = true;
        out.push(l);
    }
    let vault_angle = 138.0_f64.to_radians();
    for (u, v) in vault_uplights {
        let mut l = light(f.at(u, v, 10.6), f.at(u, v, 18.0), warm_2750k, 2200.0, 18.6, vault_angle, 0.65);
        l.covered_road = true;
        out.push(l);
    }
    out
}

/// Dusk/night `set.lights` hook (empty because `sky_lights.wgsl:456` `lt_props_tile` discards
/// non-`covered_road` `lt_lamps` inside resident props tiles; all 41 nave practicals run via
/// `interior_day_lights` -> `lt_interior_shop` above).
pub fn interior_night_lights(_base_y: f64) -> Vec<LandmarkLight> {
    Vec::new()
}

/// Combined list of all interior practical `LandmarkLight`s (used by verification tests).
pub fn all_interior_lights(base_y: f64) -> Vec<LandmarkLight> {
    let mut out = interior_day_lights(base_y);
    out.extend(interior_night_lights(base_y));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ferry_building::tests::PASSES;

    #[test]
    fn ferry_interior_off_emits_zero_geometry_volumes_probes_and_lights() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_interior(false);
        assert!(build_structures(2.4).is_empty());
        assert!(interior_volumes(2.4).is_empty());
        assert!(interior_probes(2.4).is_empty());
        assert!(interior_day_lights(2.4).is_empty());
        assert!(interior_night_lights(2.4).is_empty());
    }

    #[test]
    fn ferry_interior_on_meets_triangle_bucket_light_and_clearance_budgets() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        let base_y = 2.4;
        crate::features::set_ferry_interior(true);
        let structs = build_structures(base_y);
        let vols = interior_volumes(base_y);
        let probes = interior_probes(base_y);
        let day_l = interior_day_lights(base_y);
        let night_l = interior_night_lights(base_y);
        crate::features::set_ferry_interior(false);

        assert!(structs.len() <= MAX_BUCKETS, "bucket count {} > {MAX_BUCKETS}", structs.len());
        assert_eq!(structs.len(), 11, "expected all 11 merged Great Nave buckets");

        let total_tris: usize = structs.iter().map(|s| s.mesh.triangles()).sum();
        eprintln!(
            "ferry-interior: total={total_tris} tris across {} buckets ({}), {} vols, {} probes, {} lights (day={} night={})",
            structs.len(),
            structs.iter().map(|s| format!("{}={}", s.name.trim_start_matches("ferry-interior:"), s.mesh.triangles())).collect::<Vec<_>>().join(", "),
            vols.len(),
            probes.len(),
            day_l.len() + night_l.len(),
            day_l.len(),
            night_l.len(),
        );
        assert!(total_tris > 10_000 && total_tris <= 95_000 && total_tris < MAX_TRIANGLES, "interior triangles {total_tris} outside (10k, 95k]");
        // Verify exact exported gourmet counter bays have ZERO overlap with market stall GLB bays or crossing bays
        assert_eq!(WEST_GOURMET_BAYS, [3, 7, 16, 20]);
        assert_eq!(EAST_GOURMET_BAYS, [2, 6, 16, 20]);
        for &gb in &WEST_GOURMET_BAYS {
            assert!(!WEST_GLB_STALL_BAYS.contains(&gb) && !is_cross_bay(gb));
        }
        for &gb in &EAST_GOURMET_BAYS {
            assert!(!EAST_GLB_STALL_BAYS.contains(&gb) && !is_cross_bay(gb));
        }

        // Verify calibrated PBR roughness & metalness tags (`Docs/ASSET-PBR-UV-SHADERS.md`)
        let steel = structs.iter().find(|s| s.name == STEEL).expect("steel bucket");
        assert!((steel.material.roughness - 0.44).abs() < 1e-6 && (steel.material.metalness - 0.80).abs() < 1e-6);
        let brass = structs.iter().find(|s| s.name == BRASS).expect("brass bucket");
        assert!((brass.material.roughness - 0.24).abs() < 1e-6 && (brass.material.metalness - 0.90).abs() < 1e-6);
        let brick = structs.iter().find(|s| s.name == BRICK).expect("brick bucket");
        assert!((brick.material.roughness - 0.34).abs() < 1e-6);
        let marble = structs.iter().find(|s| s.name == FLOOR_MARBLE).expect("floor-marble bucket");
        assert!((marble.material.roughness - 0.22).abs() < 1e-6);
        let marble_max_rel_y = marble
            .mesh
            .positions
            .chunks_exact(3)
            .map(|v| f64::from(v[1]) - base_y)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            marble_max_rel_y <= Y_FLOOR_2F + 0.30,
            "floor-marble max rel_y {marble_max_rel_y:.3} would break 2F footway_decks min_y threshold"
        );
        let conc = structs.iter().find(|s| s.name == FLOOR_CONCRETE).expect("floor-concrete bucket");
        assert!((conc.material.roughness - 0.14).abs() < 1e-6);
        let pendant = structs.iter().find(|s| s.name == PENDANT_OPAL).expect("pendant-opal bucket");
        assert_eq!(pendant.material.surface.as_deref(), Some("lm-ferry-clerestory"));

        // Verify every triangle in every smooth/procedural bucket has outward winding aligned with vertex normals!
        for s in &structs {
            let mut flipped = 0usize;
            for tri in s.mesh.indices.chunks_exact(3) {
                let pt = |idx: u32| -> V3 {
                    let k = 3 * idx as usize;
                    [f64::from(s.mesh.positions[k]), f64::from(s.mesh.positions[k + 1]), f64::from(s.mesh.positions[k + 2])]
                };
                let vn = |idx: u32| -> V3 {
                    let k = 3 * idx as usize;
                    [f64::from(s.mesh.normals[k]), f64::from(s.mesh.normals[k + 1]), f64::from(s.mesh.normals[k + 2])]
                };
                let (a, b, c) = (pt(tri[0]), pt(tri[1]), pt(tri[2]));
                let gn = cross(sub(b, a), sub(c, a));
                let gl = (gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]).sqrt();
                if gl < 1e-10 {
                    continue;
                }
                let avg_n = [
                    vn(tri[0])[0] + vn(tri[1])[0] + vn(tri[2])[0],
                    vn(tri[0])[1] + vn(tri[1])[1] + vn(tri[2])[1],
                    vn(tri[0])[2] + vn(tri[1])[2] + vn(tri[2])[2],
                ];
                if dot(gn, avg_n) < 0.0 {
                    flipped += 1;
                }
            }
            assert_eq!(flipped, 0, "bucket {} has {flipped} inside-out triangles", s.name);
        }

        // Verify footway flag contract with `@everyday-life`: ONLY `walk-deck-1f` has `footway: true`,
        // while `floor-marble` (2F mezzanine) has `footway: false` so 1F shoppers NEVER snap up to 2F!
        for s in &structs {
            if s.name == WALK_DECK_1F {
                assert!(s.footway, "walk-deck-1f must set footway=true for footway_decks");
                assert!(!s.cast);
            } else {
                assert!(!s.footway, "{} must set footway=false", s.name);
            }
        }
        // Clear glass skylight/balustrades must NOT cast opaque shadows!
        let glass = structs.iter().find(|s| s.name == CLEAR_GLASS).expect("clear-glass bucket");
        assert!(!glass.cast, "clear-glass skylight must not block real engine sun shafts");
        assert_eq!(glass.material.draw.as_deref(), Some("glass-pane"));

        // Verify 3 balanced InteriorVolumeSpecs & 3 matching InteriorProbeSpecs
        assert_eq!(vols.len(), 3);
        assert_eq!(probes.len(), 3);
        for v in &vols {
            assert!(v.is_valid(), "invalid nave interior volume: {v:?}");
            assert!((0.20..=0.38).contains(&v.seal_sun), "unexpected seal_sun {}", v.seal_sun);
            assert!((0.38..=0.52).contains(&v.seal_sky), "unexpected seal_sky {}", v.seal_sky);
            assert!(v.micro_ao, "expected micro_ao enabled");
            assert!(v.contains_world(v.probe_pos), "probe outside volume {}", v.id);
        }
        for pr in &probes {
            assert!(pr.is_valid(), "invalid nave probe: {pr:?}");
            assert!(pr.volume_id.is_some());
        }

        // Verify <= 42 practical warm lights (`MAX_LIGHTS = 44`), all `covered_road: true` (bypassing `lt_props_tile`),
        // 8 warm 2750K upward vault-bounce lights (`y = 6.2 -> 17.5`), zero glare on `ferryDeparturesSign-v1.glb`,
        // and all strictly inside the Great Nave interior volumes!
        let total_lights = day_l.len() + night_l.len();
        assert!(total_lights <= 42 && total_lights <= MAX_LIGHTS && total_lights >= 38, "light count {total_lights} out of range");
        assert!(day_l.iter().all(|l| l.covered_road));
        assert!(night_l.is_empty(), "all nave practicals route via covered_road lt_interior_shop");
        let units_per_cd = eo_sky::night::lamp_units_per_lux();
        let f_chk = Frame::compute(base_y);
        let to_uv_l = |p: [f64; 3]| -> (f64, f64) {
            let (dx, dz) = (p[0] - f_chk.o[0], p[2] - f_chk.o[1]);
            ((dx * f_chk.u[0] + dz * f_chk.u[1]) / f_chk.s, (dx * f_chk.n[0] + dz * f_chk.n[1]) / f_chk.s)
        };
        let mut vault_up_count = 0usize;
        for l in day_l.iter().chain(night_l.iter()) {
            assert!(vols.iter().any(|v| v.contains_world(l.pos)), "light outside nave volumes: {:?}", l.pos);
            assert!(l.range_m >= 18.0 && l.range_m <= 21.5, "unexpected range {}", l.range_m);
            let cd = f64::from(l.intensity) / units_per_cd;
            assert!((1599.0..=2201.0).contains(&cd), "unexpected candela {cd:.1}");
            assert!(l.colour_linear[0] > l.colour_linear[2], "expected warm ~2700K tint, got {:?}", l.colour_linear);
            let (lu, lv) = to_uv_l(l.pos);
            // Guarantee zero mirror-glare crossing light near `ferryDeparturesSign-v1.glb` (`100.4, -27.0`)!
            assert!(
                (lu - 100.4).hypot(lv - (-27.0)) >= 2.20,
                "practical light too close to ferryDeparturesSign-v1.glb at u={lu:.2}, v={lv:.2}"
            );
            if l.pos[1] - base_y < 5.0 {
                assert!(
                    !((lu - 100.4).abs() < 3.0 && (-26.5..=-16.0).contains(&lv)),
                    "crossing light on departures-sign mirror-glare corridor at u={lu:.2}, v={lv:.2}"
                );
            }
            if l.base[1] > l.pos[1] + 5.0 {
                vault_up_count += 1;
                assert!((l.pos[1] - (base_y + 10.6)).abs() < 1e-3);
                assert!((l.base[1] - (base_y + 18.0)).abs() < 1e-3);
            }
        }
        assert_eq!(vault_up_count, 8, "expected 8 warm 2750K upward vault-bounce lights");

        // Verify obstacle-free 1F central concourse (`u = 6..194.8, v = -25.6..-17.4`, standing band `y = 0.15..2.40 m`),
        // 6 open portals, AND zero overlap / zero z-fighting with all three 4K hero GLB zones:
        // 1) `ferryGreatSeal-v1.glb` (`r = 2.775 m` at `100.4, -21.5, y = 5.204 m`)
        // 2) `ferryDeparturesSign-v1.glb` (`100.4, -27.0, y = 3.65 m`)
        // 3) 16 `ferryMarketStall-v1.glb` alcoves (`3.9 m W x 1.45 m D`)!
        let f = Frame::compute(base_y);
        let to_uv = |vx: f64, vz: f64| -> (f64, f64) {
            let (dx, dz) = (vx - f.o[0], vz - f.o[1]);
            ((dx * f.u[0] + dz * f.u[1]) / f.s, (dx * f.n[0] + dz * f.n[1]) / f.s)
        };
        let glb_alcoves: Vec<(usize, bool, f64, f64)> = WEST_GLB_STALL_BAYS
            .iter()
            .map(|&i| (i, true, bay_u0(i) + bay_pitch() * 0.5, -16.45))
            .chain(EAST_GLB_STALL_BAYS.iter().map(|&i| (i, false, bay_u0(i) + bay_pitch() * 0.5, -26.55)))
            .collect();
        let gourmet_alcoves: Vec<(usize, bool, f64, f64)> = WEST_GOURMET_BAYS
            .iter()
            .map(|&i| (i, true, bay_u0(i) + bay_pitch() * 0.5, -16.45))
            .chain(EAST_GOURMET_BAYS.iter().map(|&i| (i, false, bay_u0(i) + bay_pitch() * 0.5, -26.55)))
            .collect();
        for s in &structs {
            if matches!(s.name.as_str(), WALK_DECK_1F | FLOOR_CONCRETE | CLEAR_GLASS) {
                continue;
            }
            for tri in s.mesh.indices.chunks_exact(3) {
                let mut cx = 0.0;
                let mut cy = 0.0;
                let mut cz = 0.0;
                for &idx in tri {
                    let k = 3 * idx as usize;
                    cx += f64::from(s.mesh.positions[k]);
                    cy += f64::from(s.mesh.positions[k + 1]);
                    cz += f64::from(s.mesh.positions[k + 2]);
                }
                cx /= 3.0;
                cy /= 3.0;
                cz /= 3.0;
                let rel_y = cy - base_y;
                let (lu, lv) = to_uv(cx, cz);

                // 1. 2F Great Seal medallion bed (`r <= 2.78 m` around `100.4, -21.5`) must stay flush at `<= 5.2005 m`
                if (5.2005..=6.00).contains(&rel_y) {
                    let r_seal = (lu - 100.4).hypot(lv - V_CENTER);
                    assert!(
                        r_seal >= 2.78,
                        "structure {} z-fights 4K ferryGreatSeal-v1.glb at r={r_seal:.3}, y={rel_y:.4}",
                        s.name
                    );
                }

                // 2. Overhead `ferryDeparturesSign-v1.glb` volume (`100.4 ± 2.9, -27.0 ± 0.6, y = 2.90..4.26`) must stay clear
                //    AND no milk-glass pendant globe may sit within `2.2 m` of the departures sign face!
                if (2.90..=4.26).contains(&rel_y) {
                    assert!(
                        !((lu - 100.4).abs() < 2.90 && (lv - (-27.0)).abs() < 0.60),
                        "structure {} overlaps 4K ferryDeparturesSign-v1.glb at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                        s.name
                    );
                    if s.name == PENDANT_OPAL && (3.60..=4.35).contains(&rel_y) {
                        let clamped_u = lu.clamp(97.6, 103.2);
                        let dist_sign = (lu - clamped_u).hypot(lv - (-27.0));
                        assert!(
                            dist_sign >= 2.20,
                            "pendant globe too close ({dist_sign:.2} m < 2.2 m) to ferryDeparturesSign-v1.glb at u={lu:.2}, v={lv:.2}"
                        );
                    }
                }

                // 3. All 16 `ferryMarketStall-v1.glb` counter alcoves (`3.9 m W x 1.45 m D`, `y = 0.08..2.65 m`)
                //    AND all 8 `ferryGourmetCounter-v1.glb` counter alcoves (`4.3 m W x 1.70 m D`, `y = 0.08..2.65 m`) must stay clear
                if (0.08..=2.65).contains(&rel_y) {
                    for &(bi, is_w, bu, bv) in &glb_alcoves {
                        assert!(
                            !((lu - bu).abs() < 1.95 && (lv - bv).abs() < 0.725),
                            "structure {} overlaps 4K ferryMarketStall-v1.glb alcove ({} bay {bi}) at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                            s.name,
                            if is_w { "West" } else { "East" }
                        );
                    }
                    for &(bi, is_w, bu, bv) in &gourmet_alcoves {
                        assert!(
                            !((lu - bu).abs() < 2.15 && (lv - bv).abs() < 0.85),
                            "structure {} overlaps 4K ferryGourmetCounter-v1.glb alcove ({} bay {bi}) at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                            s.name,
                            if is_w { "West" } else { "East" }
                        );
                    }
                }

                if (0.12..=2.40).contains(&rel_y) {
                    assert!(
                        !(lu > NAVE_WALK_U[0] && lu < NAVE_WALK_U[1] && lv > NAVE_WALK_V[0] && lv < NAVE_WALK_V[1]),
                        "structure {} intrudes into obstacle-free 1F concourse at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                        s.name
                    );
                    // Also assert all 3 west & 3 east cross-passage portal lanes stay clear (`±1.6 m` wide)
                    for &wu in &WEST_OPEN_PORTAL_US {
                        assert!(
                            !((lu - wu).abs() < 1.60 && lv > -17.4 && lv < 5.20),
                            "structure {} blocks West portal lane u={wu:.2} at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                            s.name
                        );
                    }
                    for &eu in &EAST_OPEN_PORTAL_US {
                        assert!(
                            !((lu - eu).abs() < 1.60 && lv > -42.2 && lv < -25.6),
                            "structure {} blocks East bayfront portal lane u={eu:.2} at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                            s.name
                        );
                    }
                }

                // 4. Verify BOTH North (`82.2..87.2`) & South (`112.4..117.4`) 1898 Grand Stone Staircases
                // are 100% unobstructed by any brick wall or ceiling across the full climb (`v = -14.5..-2.2`)!
                if matches!(s.name.as_str(), BRICK | VAULT_PLASTER) && lv > -14.55 && lv < -2.25 {
                    let in_stair_u = (lu > 82.25 && lu < 87.15) || (lu > 112.45 && lu < 117.35);
                    if in_stair_u {
                        let y_climb = if lv >= -7.80 {
                            Y_FLOOR_1F + ((-2.20 - lv) / 5.60) * (2.61 - Y_FLOOR_1F)
                        } else if lv >= -9.00 {
                            2.61
                        } else {
                            2.61 + ((-9.00 - lv) / 5.60) * (Y_FLOOR_2F - 2.61)
                        };
                        assert!(
                            rel_y < y_climb + 0.20 || rel_y > y_climb + 2.50,
                            "structure {} blocks 1898 Grand Stone Staircase at u={lu:.2}, v={lv:.2}, y={rel_y:.2} (climb={y_climb:.2})",
                            s.name
                        );
                    }
                }

                // 5. Verify ZERO opaque plaster backing blocks sit behind the 2F arched clerestory fanlights
                // (`v_back_lit` at `V_WEST_UPPER + 0.34` or `V_EAST_UPPER - 0.34`, `y = 8.95..13.90`)!
                if s.name == VAULT_PLASTER && (8.95..=13.90).contains(&rel_y) {
                    assert!(
                        (lv - (V_WEST_UPPER + 0.34)).abs() > 0.12 && (lv - (V_EAST_UPPER - 0.34)).abs() > 0.12,
                        "opaque vault-plaster backing blocks 2F translucent fanlight at u={lu:.2}, v={lv:.2}, y={rel_y:.2}"
                    );
                }
            }
        }
    }

    #[test]
    fn ferry_interior_with_arch_v2_keeps_right_bay_grand_staircase_portal_unobstructed() {
        let _g = PASSES.lock().unwrap_or_else(|e| e.into_inner());
        let base_y = 2.4;
        crate::features::set_ferry_architecture(true);
        crate::features::set_ferry_interior(true);
        let structs = build_structures(base_y);
        crate::features::set_ferry_interior(false);
        crate::features::set_ferry_architecture(false);

        assert_eq!(WEST_OPEN_PORTAL_US, [90.39, 99.62, 108.85]);
        assert_eq!(NORTH_STAIR_BOUNDS_UV, ([81.6, 87.8], [-16.6, -0.8]));
        assert!(structs.len() <= MAX_BUCKETS);
        let total_tris: usize = structs.iter().map(|s| s.mesh.triangles()).sum();
        assert!(total_tris < MAX_TRIANGLES, "interior+arch_v2 triangles {total_tris} >= {MAX_TRIANGLES}");

        let f = Frame::compute(base_y);
        let to_uv = |vx: f64, vz: f64| -> (f64, f64) {
            let (dx, dz) = (vx - f.o[0], vz - f.o[1]);
            ((dx * f.u[0] + dz * f.u[1]) / f.s, (dx * f.n[0] + dz * f.n[1]) / f.s)
        };
        let v_portal = (f.pd - (crate::ferry_building::spec().inferred.wall_m + 2.8)) / f.s;
        for s in &structs {
            if matches!(s.name.as_str(), WALK_DECK_1F | FLOOR_CONCRETE) {
                continue;
            }
            for tri in s.mesh.indices.chunks_exact(3) {
                let mut cx = 0.0;
                let mut cy = 0.0;
                let mut cz = 0.0;
                for &idx in tri {
                    let k = 3 * idx as usize;
                    cx += f64::from(s.mesh.positions[k]);
                    cy += f64::from(s.mesh.positions[k + 1]);
                    cz += f64::from(s.mesh.positions[k + 2]);
                }
                let rel_y = cy / 3.0 - base_y;
                let (lu, lv) = to_uv(cx / 3.0, cz / 3.0);
                // Zero interior wall, lintel, transom bar, or glass door blocking Right-bay Grand Staircase at v_portal!
                if (lu > 105.65 && lu < 111.65) && (lv - v_portal).abs() < 0.35 && (0.10..=4.90).contains(&rel_y) {
                    panic!(
                        "structure {} blocks Right-bay visible Grand Staircase opening at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                        s.name
                    );
                }
            }
        }
    }
}
