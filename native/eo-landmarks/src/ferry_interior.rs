//! Walkable 200 m San Francisco Ferry Building Great Nave Interior (`--ferry-interior`).
//!
//! Built strictly in the Ferry Building's exact `Frame` coordinates (`u` north-to-south
//! along the Embarcadero frontage, `v` outward toward the west plaza with `v = -depth`
//! on the east bayfront, `y` vertical above the building's floor datum `base_y`).
//!
//! Spatial & architectural design grounded 1:1 in native-4K walking-tour references:
//! - **1F Great Nave Concourse (`y = 0.02 m`, clear walkway `u = 6..194.8, v = -17.4..-25.6`):**
//!   glossy dark-slate monolithic concrete floor (`rough 0.14`) with scored control joints and
//!   walk-off portal mats; smooth glazed cream-buff slim Roman brick (`#A28B68`, `rough 0.34`)
//!   segmental-arch colonnade on smooth pale stone plinths; dark steel transom I-beams
//!   (`y = 3.2 m`) with `glass-pane` glazed lunettes; authentic perforated dark-gunmetal
//!   wrought-steel accordion folding gates (`#363433`, `rough 0.44`, `metal 0.80`) with staggered
//!   vertical/horizontal lattice muntins, polished brass handle plates & clipped menu chalkboards.
//! - **Central Cross-Passage (`u = 85..115, v = -42.3..+5.3`) & 1898 Twin Grand Stone Staircases:**
//!   100% open pass-through connecting the 3 west `MARKETPLACE AND FERRIES` portals
//!   (`u = 91.22, 99.62, 108.02`) through the central crossing out to the 3 east bayfront
//!   portals (`u = 86.99, 95.91, 104.84`), flanked by twin 1898 Grand Stone Staircases with
//!   honed cream marble bullnose risers (`#A29494`), recessed chocolate-brown diamond anti-slip
//!   tread bands (`#57432B`), slate-green woven entry mats, and THREE parallel tubular polished
//!   brass handrails (`#AA8242`, `metal 0.90`, `rough 0.24`) on flanged brass floor rosettes,
//!   plus slender steel ceiling suspension rods at `(100.4, -27.0, y = 4.27..4.92 m)` for the
//!   4K `ferryDeparturesSign-v1.glb` illuminated board.
//! - **Triple-Height Sunlit Light Wells & Vaulted Skylight (`y = 0..19.2 m`):**
//!   two dramatic triple-height sunlit nave wells (north & south) crossed by twin sleek 2F
//!   pedestrian mezzanine bridges, lined by 2F upper glazed cream-buff brick walls with monumental
//!   semicircular cream diamond-lattice fanlight arches, `PORT OF SAN FRANCISCO` 2F mezzanine
//!   frieze entablatures, stepped cornice moldings, 27 exposed curved dark steel arch trusses,
//!   purlins, tie-rods, and a continuous pitched-ridge transparent `glass-pane` skylight.
//! - **2F Historic 1898 Grand Nave & Mezzanine Bridges (`y = 5.20 m`, `footway: false`):**
//!   honed 1898 speckled cream-pearl marble terrazzo floor (`#C3BAB8`, `rough 0.22`) with
//!   double-band olive-moss (`#4D5E39`) & burnt-sienna/terracotta (`#96502A`) geometric borders,
//!   a flush terrazzo stone bed (`r <= 2.78 m` strictly clean at `5.200 m`) framed by a circular
//!   rubbed-bronze bezel and outer terracotta square mosaic surround for the 4K
//!   `ferryGreatSeal-v1.glb` medallion (`y = 5.204 m`), and gunmetal/brass/clear-glass/honey-oak
//!   mezzanine balustrades.
//! - **16 4K Hero GLB Alcoves + 24 Curated Specialty Marketplace Stalls:**
//!   clean architectural shop-front framing (crimson/emerald ceramic tile wainscot, overhead
//!   fascia headers & warm soffits) leaving all 16 `ferryMarketStall-v1.glb` alcoves (`3.9 x 1.45 m`)
//!   100% open, complemented by 24 procedural specialty stalls (vintage coastal-teal bagel/coffee
//!   cart, florist stand, Tsar Nicoulai wine bar & marble tables, Acme sourdough bakery & pastry
//!   vitrines, Gott's crimson grill, oak-slatted espresso bar, fish market, creamery & cabinetry).
//! - **100% Real Engine Lighting & Reflections:**
//!   pure physical linear albedos (zero baked fake lighting), 3 `InteriorVolumeSpec`s
//!   (`seal_sun 0.26..0.32`, `seal_sky 0.42..0.48`, `micro_ao: true`), 3 local cubemap
//!   reflection probes (`InteriorProbeSpec`), glowing dusk/evening milk-glass dome pendants
//!   (`#FFF6E8` core / `#E2A88F` surround via `lm-ferry-clerestory`), and 30 warm `~2700K`
//!   `covered_road: true` engine practicals (`1550–1950 cd`, `range 18.5–21.0 m`).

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

/// Surveyed central portal `u` centers (unscaled `Frame` metres) opened when `ferry_interior()` is ON.
pub const WEST_OPEN_PORTAL_US: [f64; 3] = [91.22, 99.62, 108.02];
pub const EAST_OPEN_PORTAL_US: [f64; 3] = [86.99, 95.91, 104.84];

/// Open-nave bays reserved for 4K `ferryMarketStall-v1.glb` hero artisan stalls:
/// West bays centered at `v = -16.45`, East bays centered at `v = -26.55` (`3.9 m W x 1.45 m D` clear alcove).
pub const WEST_GLB_STALL_BAYS: [usize; 8] = [2, 4, 6, 8, 15, 17, 19, 21];
pub const EAST_GLB_STALL_BAYS: [usize; 8] = [3, 5, 7, 9, 14, 16, 18, 20];

/// Floor & level elevations relative to Ferry Building `base_y` (metres).
const Y_WALK_DECK: f64 = 0.012;
const Y_FLOOR_1F: f64 = 0.020;
const Y_CEIL_1F: f64 = 4.92;
const Y_FLOOR_2F: f64 = 5.20;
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

/// Performance budgets verified by unit tests.
pub const MAX_TRIANGLES: usize = 60_000;
pub const MAX_BUCKETS: usize = 11;
pub const MAX_LIGHTS: usize = 32;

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

/// Double-sided transparent tempered glass quad (`thickness` m apart) facing both `want` and `-want`.
fn double_glass_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, want: V3, thick: f64, col: Rgb) {
    let n = norm(want);
    let h = thick * 0.5;
    let off = |p: V3, sgn: f64| [p[0] + n[0] * h * sgn, p[1] + n[1] * h * sgn, p[2] + n[2] * h * sgn];
    quad_f(m, off(a, 1.0), off(b, 1.0), off(c, 1.0), off(d, 1.0), col, n);
    quad_f(m, off(d, -1.0), off(c, -1.0), off(b, -1.0), off(a, -1.0), col, [-n[0], -n[1], -n[2]]);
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
    sign_amber: Rgb,
    // Wood
    handrail_oak: Rgb,
    honey_oak: Rgb,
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
        Self {
            conc_field: srgb_hex(0x5a6369),
            conc_sheen_lane: srgb_hex(0x687279),
            conc_joint: srgb_hex(0x3c4247),
            walk_off_mat: srgb_hex(0x313437),
            stair_marble: srgb_hex(0xa29494),
            stair_bullnose: srgb_hex(0xb4abad),
            stair_tread_brown: srgb_hex(0x57432b),
            stair_entry_mat: srgb_hex(0x2f3a36),
            mosaic_field: srgb_hex(0xc3bab8),
            mosaic_olive: srgb_hex(0x4d5e39),
            mosaic_terracotta: srgb_hex(0x96502a),
            mosaic_gold: srgb_hex(0xb7833b),
            carrara_marble: srgb_hex(0xdcdedd),
            pier_plinth: srgb_hex(0xbab3a8),
            brick_1f: srgb_hex(0xa89272),
            brick_2f: srgb_hex(0xa28b68),
            vault_tan: srgb_hex(0x967359),
            plaster_putty: srgb_hex(0x9f9288),
            fanlight_cream: srgb_hex(0xc7bca6),
            bridge_soffit: srgb_hex(0xd2c6b4),
            truss_steel: srgb_hex(0x443a34),
            gate_gunmetal: srgb_hex(0x363433),
            gate_lattice: srgb_hex(0x282726),
            frame_gunmetal: srgb_hex(0x24251b),
            stainless: srgb_hex(0xc4c8cc),
            brass: srgb_hex(0xaa8242),
            brass_rubbed: srgb_hex(0x7c5d30),
            chalkboard: srgb_hex(0x303231),
            sign_bronze: srgb_hex(0x36302a),
            sign_amber: srgb_hex(0xeaa848),
            handrail_oak: srgb_hex(0xcfa576),
            honey_oak: srgb_hex(0x925a24),
            light_oak_slat: srgb_hex(0xbc753c),
            walnut: srgb_hex(0x663a18),
            barrel_oak: srgb_hex(0x825026),
            gotts_crimson: srgb_hex(0x72001a),
            emerald_tile: srgb_hex(0x1b4d3e),
            teal_bar: srgb_hex(0x1e3445),
            cart_teal: srgb_hex(0x528d91),
            olive_tile: srgb_hex(0x4c3d15),
            fish_blue_tile: srgb_hex(0x707e94),
            subway_white: srgb_hex(0xcfc4b4),
            milk_glass_core: srgb_hex(0xfff6e8),
            milk_glass_surround: srgb_hex(0xe2a88f),
            clear_glass: srgb_hex(0xbad0d8),
            skylight_glass: srgb_hex(0xd2dde4),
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

    // Visual polished dark-slate monolithic concrete 1F floor (`y = 0.020 m`) with subtle scored
    // expansion control joints every half-bay (~3.68 m) and gently burnished center foot-traffic lane.
    let v_bands: [(f64, f64, Rgb); 5] = [
        (V_WEST_BACK, V_WEST_NAVE, scale_rgb(p.conc_field, 0.94)),
        (V_WEST_NAVE, -19.0, p.conc_field),
        (-19.0, -24.0, p.conc_sheen_lane),
        (-24.0, V_EAST_NAVE, p.conc_field),
        (V_EAST_NAVE, V_EAST_BACK, scale_rgb(p.conc_field, 0.94)),
    ];
    let step_u = bay_pitch() * 0.5;
    let n_u = NAVE_BAYS * 2;
    let jw = 0.028;
    for iu in 0..n_u {
        let u0 = NAVE_U0 + iu as f64 * step_u;
        let u1 = u0 + step_u;
        for (bi, &(va, vb, base_col)) in v_bands.iter().enumerate() {
            let v_lo = va.min(vb);
            let v_hi = va.max(vb);
            let var = 0.97 + 0.06 * h01(iu as i64, bi as i64, 17);
            let col = scale_rgb(base_col, var);
            quad_f(
                &mut b.floor_conc,
                f.at(u0 + jw * 0.5, v_lo, Y_FLOOR_1F),
                f.at(u1 - jw * 0.5, v_lo, Y_FLOOR_1F),
                f.at(u1 - jw * 0.5, v_hi, Y_FLOOR_1F),
                f.at(u0 + jw * 0.5, v_hi, Y_FLOOR_1F),
                col,
                up,
            );
        }
        // Thin scored dark concrete control joint line across the central concourse
        if iu > 0 {
            quad_f(
                &mut b.floor_conc,
                f.at(u0 - jw * 0.5, V_EAST_NAVE, Y_FLOOR_1F),
                f.at(u0 + jw * 0.5, V_EAST_NAVE, Y_FLOOR_1F),
                f.at(u0 + jw * 0.5, V_WEST_NAVE, Y_FLOOR_1F),
                f.at(u0 - jw * 0.5, V_WEST_NAVE, Y_FLOOR_1F),
                p.conc_joint,
                up,
            );
        }
    }
    // Longitudinal scored control-joint lines along the concourse edges (`v = -19.0`, `v = -24.0`)
    for vj in [-19.0, -24.0] {
        quad_f(
            &mut b.floor_conc,
            f.at(NAVE_U0, vj - 0.015, Y_FLOOR_1F + 0.001),
            f.at(NAVE_U1, vj - 0.015, Y_FLOOR_1F + 0.001),
            f.at(NAVE_U1, vj + 0.015, Y_FLOOR_1F + 0.001),
            f.at(NAVE_U0, vj + 0.015, Y_FLOOR_1F + 0.001),
            p.conc_joint,
            up,
        );
    }

    // West & East Central Cross-Passage floors (extending to the open portals & stair alcoves)
    quad_f(
        &mut b.floor_conc,
        f.at(81.5, V_WEST_NAVE, Y_FLOOR_1F),
        f.at(118.2, V_WEST_NAVE, Y_FLOOR_1F),
        f.at(118.2, v_west_portal_in + 0.05, Y_FLOOR_1F),
        f.at(81.5, v_west_portal_in + 0.05, Y_FLOOR_1F),
        p.conc_sheen_lane,
        up,
    );
    quad_f(
        &mut b.floor_conc,
        f.at(east_cu0, v_east_gallery_back - 0.05, Y_FLOOR_1F),
        f.at(cu1, v_east_gallery_back - 0.05, Y_FLOOR_1F),
        f.at(cu1, V_EAST_NAVE, Y_FLOOR_1F),
        f.at(east_cu0, V_EAST_NAVE, Y_FLOOR_1F),
        p.conc_sheen_lane,
        up,
    );

    // Flush dark-charcoal walk-off mats just inside every open West & East portal (`sheet_05` `09`, `10`)
    for &wu in &WEST_OPEN_PORTAL_US {
        quad_f(
            &mut b.floor_conc,
            f.at(wu - 2.05, v_west_portal_in - 2.15, Y_FLOOR_1F + 0.003),
            f.at(wu + 2.05, v_west_portal_in - 2.15, Y_FLOOR_1F + 0.003),
            f.at(wu + 2.05, v_west_portal_in - 0.15, Y_FLOOR_1F + 0.003),
            f.at(wu - 2.05, v_west_portal_in - 0.15, Y_FLOOR_1F + 0.003),
            p.walk_off_mat,
            up,
        );
    }
    for &eu in &EAST_OPEN_PORTAL_US {
        quad_f(
            &mut b.floor_conc,
            f.at(eu - 2.05, v_east_gallery_back + 0.15, Y_FLOOR_1F + 0.003),
            f.at(eu + 2.05, v_east_gallery_back + 0.15, Y_FLOOR_1F + 0.003),
            f.at(eu + 2.05, v_east_gallery_back + 2.15, Y_FLOOR_1F + 0.003),
            f.at(eu - 2.05, v_east_gallery_back + 2.15, Y_FLOOR_1F + 0.003),
            p.walk_off_mat,
            up,
        );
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

        // Continuous shop bay ceiling above West & East merchant stalls (excluding central cross-passage)
        let north_shop_end = if is_west { bay_u0(CROSS_BAY_START) } else { EAST_PIER11_U };
        for (u_start, u_end) in [(NAVE_U0, north_shop_end), (bay_u0(CROSS_BAY_END), NAVE_U1)] {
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

            // Dark-bronze rounded pill bay-number plaque (`A16`, `B12`, `sheet_07` `32`) on nave pier face
            if i > 0 && i < NAVE_BAYS && i % 2 == 1 {
                let pv_face = v_nave + inward_sign * 0.02;
                let pv_out = v_nave + inward_sign * 0.065;
                fbox(&mut b.steel, f, [upier - 0.20, upier + 0.20], [pv_face.min(pv_out), pv_face.max(pv_out)], [2.56, 2.74], p.sign_bronze, true, true);
                // Crisp pale-cream plaque numeral bar inset
                let pv_txt = v_nave + inward_sign * 0.072;
                quad_f(
                    &mut b.plaster,
                    f.at(upier - 0.13, pv_txt, 2.61),
                    f.at(upier + 0.13, pv_txt, 2.61),
                    f.at(upier + 0.13, pv_txt, 2.69),
                    f.at(upier - 0.13, pv_txt, 2.69),
                    p.fanlight_cream,
                    n_in,
                );
            }

            // Projecting orthogonal dark-steel merchant blade sign on thin L-bracket (`y = 3.35..3.82 m`, `sheet_07` `30`)
            if i >= 2 && i <= NAVE_BAYS - 2 && i % 3 == 0 && !is_cross_bay(i) {
                let v_root = v_nave;
                let v_tip = v_nave + inward_sign * 0.72;
                let va = v_root.min(v_tip);
                let vb = v_root.max(v_tip);
                // Upper & lower slim steel L-brackets
                fbox(&mut b.steel, f, [upier - 0.02, upier + 0.02], [va, vb], [3.78, 3.82], p.gate_gunmetal, true, true);
                fbox(&mut b.steel, f, [upier - 0.02, upier + 0.02], [va, vb], [3.34, 3.38], p.gate_gunmetal, true, true);
                // Sign panel body (alternating dark bronze and warm cream merchant signage)
                let v_s0 = (v_root + inward_sign * 0.10).min(v_tip - inward_sign * 0.04);
                let v_s1 = (v_root + inward_sign * 0.10).max(v_tip - inward_sign * 0.04);
                let is_dark = (i + side) % 2 == 0;
                let sign_col = if is_dark { p.sign_bronze } else { p.fanlight_cream };
                let title_col = if is_dark { p.fanlight_cream } else { p.sign_bronze };
                fbox(&mut b.steel, f, [upier - 0.018, upier + 0.018], [v_s0, v_s1], [3.38, 3.78], sign_col, true, true);
                // Contrasting merchant title & rule bands on BOTH faces (`sheet_07` `30`) so blade signs never read blank
                let (vt0, vt1) = (v_s0 + 0.07, v_s1 - 0.07);
                for &du_sgn in &[-1.0_f64, 1.0_f64] {
                    let uf = upier + du_sgn * 0.021;
                    let nf = f.dir(du_sgn, 0.0, 0.0);
                    quad_f(&mut b.plaster, f.at(uf, vt0, 3.59), f.at(uf, vt1, 3.59), f.at(uf, vt1, 3.67), f.at(uf, vt0, 3.67), title_col, nf);
                    quad_f(&mut b.plaster, f.at(uf, vt0 + 0.05, 3.49), f.at(uf, vt1 - 0.05, 3.49), f.at(uf, vt1 - 0.05, 3.54), f.at(uf, vt0 + 0.05, 3.54), p.sign_amber, nf);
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

            // Authentic perforated dark-gunmetal wrought-steel accordion folding gates (`#363433`,
            // `rough 0.44`, `metal 0.80`, `sheet_10` `40`) folded cleanly inside both brick pier
            // jambs (`v = -17.04..-25.96`, strictly clear of walkway & 4K GLB counter alcoves!).
            let v_gate_a = v_nave + inward_sign * 0.04;
            let v_gate_b = v_nave + inward_sign * 0.24;
            let vg_lo = v_gate_a.min(v_gate_b);
            let vg_hi = v_gate_a.max(v_gate_b);
            let vg_mid = 0.5 * (vg_lo + vg_hi);
            for (gside, &(gu0, gu1)) in [(u0 + 0.02, u0 + 0.62), (u1 - 0.62, u1 - 0.02)].iter().enumerate() {
                // Heavy outer wrought-steel perimeter stiles + kick-rail + mid lock rail + top track rail
                fbox(&mut b.steel, f, [gu0, gu0 + 0.045], [vg_lo, vg_hi], [Y_FLOOR_1F, transom_y0], p.gate_gunmetal, false, false);
                fbox(&mut b.steel, f, [gu1 - 0.045, gu1], [vg_lo, vg_hi], [Y_FLOOR_1F, transom_y0], p.gate_gunmetal, false, false);
                fbox(&mut b.steel, f, [gu0, gu1], [vg_lo, vg_hi], [Y_FLOOR_1F, 0.14], p.gate_gunmetal, true, false);
                fbox(&mut b.steel, f, [gu0, gu1], [vg_lo + 0.015, vg_hi - 0.015], [1.04, 1.13], p.gate_gunmetal, true, true);
                fbox(&mut b.steel, f, [gu0, gu1], [vg_lo, vg_hi], [transom_y0 - 0.08, transom_y0], p.gate_gunmetal, true, true);
                // Three staggered vertical accordion-pleated lattice muntins creating authentic zigzag fold relief
                let gw = gu1 - gu0;
                for (mi, &(frac, v_off)) in [(0.26, -0.032_f64), (0.50, 0.032_f64), (0.74, -0.032_f64)].iter().enumerate() {
                    let mx = gu0 + gw * frac;
                    let mv = vg_mid + inward_sign * v_off;
                    let mcol = if mi == 1 { p.gate_gunmetal } else { p.gate_lattice };
                    fbox(&mut b.steel, f, [mx - 0.016, mx + 0.016], [mv - 0.024, mv + 0.024], [0.14, transom_y0 - 0.08], mcol, false, false);
                }
                // Four crisp horizontal wrought-steel lattice grid cross-bars (`sheet_10` `40`)
                for gy in [0.60, 1.58, 2.08, 2.58] {
                    fbox(&mut b.steel, f, [gu0 + 0.045, gu1 - 0.045], [vg_mid - 0.022, vg_mid + 0.022], [gy - 0.016, gy + 0.016], p.gate_lattice, false, false);
                }
                // Polished brass handle plate & cylindrical pull handle on inner gate stile (`b.brass`, `metal 0.90, rough 0.24`)
                let hu = if gside == 0 { gu1 - 0.075 } else { gu0 + 0.075 };
                let v_plate = v_nave + inward_sign * 0.244;
                quad_f(
                    &mut b.brass,
                    f.at(hu - 0.032, v_plate, 0.96),
                    f.at(hu + 0.032, v_plate, 0.96),
                    f.at(hu + 0.032, v_plate, 1.24),
                    f.at(hu - 0.032, v_plate, 1.24),
                    p.brass,
                    n_in,
                );
                let v_pull = v_nave + inward_sign * 0.268;
                smooth_tube(&mut b.brass, f.at(hu, v_pull, 1.00), f.at(hu, v_pull, 1.20), 0.011, 5, p.brass, true);
            }
            // Clipped matte-black menu chalkboard hung directly on one folded accordion gate per bay (`sheet_10` `32`, `33`)
            if i % 2 == side {
                let cbu0 = u0 + 0.08;
                let cbu1 = u0 + 0.58;
                let v_cb = v_nave + inward_sign * 0.255;
                let v_cb2 = v_nave + inward_sign * 0.285;
                fbox(&mut b.steel, f, [cbu0, cbu1], [v_cb.min(v_cb2), v_cb.max(v_cb2)], [1.15, 2.08], p.chalkboard, true, true);
                // Crisp chalk title & menu rule stripes + brass top clip hooks
                let v_cf = v_nave + inward_sign * 0.292;
                quad_f(
                    &mut b.plaster,
                    f.at(cbu0 + 0.06, v_cf, 1.88),
                    f.at(cbu1 - 0.06, v_cf, 1.88),
                    f.at(cbu1 - 0.06, v_cf, 1.97),
                    f.at(cbu0 + 0.06, v_cf, 1.97),
                    p.fanlight_cream,
                    n_in,
                );
                quad_f(
                    &mut b.plaster,
                    f.at(cbu0 + 0.08, v_cf, 1.72),
                    f.at(cbu1 - 0.12, v_cf, 1.72),
                    f.at(cbu1 - 0.12, v_cf, 1.76),
                    f.at(cbu0 + 0.08, v_cf, 1.76),
                    scale_rgb(p.fanlight_cream, 0.85),
                    n_in,
                );
                for &hu in &[cbu0 + 0.10, cbu1 - 0.10] {
                    fbox(&mut b.brass, f, [hu - 0.016, hu + 0.016], [v_cb.min(v_cb2), v_cb.max(v_cb2)], [2.08, 2.16], p.brass, true, false);
                }
            }
            let _ = (uc, half_w, pitch);
        }
    }

    // End-nave buff brick monumental arch walls closing off North (`NAVE_U0`) and South (`NAVE_U1`) ends
    for &(ue, inward_u) in &[(NAVE_U0, 1.0_f64), (NAVE_U1, -1.0_f64)] {
        let nu = f.dir(inward_u, 0.0, 0.0);
        // Full height brick end wall from 1F to skylight vault (`v = V_EAST_UPPER .. V_WEST_UPPER`)
        quad_f(
            &mut b.brick,
            f.at(ue, V_EAST_UPPER, Y_FLOOR_1F),
            f.at(ue, V_WEST_UPPER, Y_FLOOR_1F),
            f.at(ue, V_WEST_UPPER, Y_SKYLIGHT_EAVE),
            f.at(ue, V_EAST_UPPER, Y_SKYLIGHT_EAVE),
            scale_rgb(p.brick_1f, 0.96),
            nu,
        );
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

    // West entrance hall ceiling (`u = 81.5..118.2, v = V_WEST_NAVE..v_west_portal_in, y = Y_CEIL_1F`)
    // Left open directly over both grand staircases (`u = 81.6..87.8` and `111.8..118.0`, `v = -16.6..-1.4`)
    // so stair climbers rise seamlessly into the 2F hall with generous headroom!
    quad_f(
        &mut b.plaster,
        f.at(87.8, V_WEST_NAVE, Y_CEIL_1F),
        f.at(111.8, V_WEST_NAVE, Y_CEIL_1F),
        f.at(111.8, v_west_portal_in + 0.1, Y_CEIL_1F),
        f.at(87.8, v_west_portal_in + 0.1, Y_CEIL_1F),
        p.bridge_soffit,
        down,
    );
    // West entrance hall north & south bounding brick walls (`u = 81.5` & `118.2`, flanking the grand staircases).
    // 1F walls stop cleanly at `v = -15.35` (past the top step `-15.0` while leaving West bay `15`'s 4K GLB
    // stall alcove `v = -17.175..-15.725` 100% clear!), with neat under-stair rear closure panels at `v = -15.35`;
    // 2F (`Y_CEIL_1F..Y_WAINSCOT_TOP`) steps back to `V_WEST_UPPER`, keeping the 2F west balcony 100% open.
    let v_stair_back_1f = -15.35;
    quad_f(&mut b.brick, f.at(81.5, v_stair_back_1f, Y_FLOOR_1F), f.at(81.5, v_west_portal_in + 0.1, Y_FLOOR_1F), f.at(81.5, v_west_portal_in + 0.1, Y_CEIL_1F), f.at(81.5, v_stair_back_1f, Y_CEIL_1F), p.brick_1f, f.dir(1.0, 0.0, 0.0));
    quad_f(&mut b.brick, f.at(81.5, V_WEST_UPPER, Y_CEIL_1F), f.at(81.5, v_west_portal_in + 0.1, Y_CEIL_1F), f.at(81.5, v_west_portal_in + 0.1, Y_WAINSCOT_TOP), f.at(81.5, V_WEST_UPPER, Y_WAINSCOT_TOP), p.brick_1f, f.dir(1.0, 0.0, 0.0));
    quad_f(&mut b.brick, f.at(118.2, v_west_portal_in + 0.1, Y_FLOOR_1F), f.at(118.2, v_stair_back_1f, Y_FLOOR_1F), f.at(118.2, v_stair_back_1f, Y_CEIL_1F), f.at(118.2, v_west_portal_in + 0.1, Y_CEIL_1F), p.brick_1f, f.dir(-1.0, 0.0, 0.0));
    quad_f(&mut b.brick, f.at(118.2, v_west_portal_in + 0.1, Y_CEIL_1F), f.at(118.2, V_WEST_UPPER, Y_CEIL_1F), f.at(118.2, V_WEST_UPPER, Y_WAINSCOT_TOP), f.at(118.2, v_west_portal_in + 0.1, Y_WAINSCOT_TOP), p.brick_1f, f.dir(-1.0, 0.0, 0.0));
    // Under-stair 1F transverse closure faces behind bays 10 & 15 (`v = -15.35`, facing -v into nave)
    quad_f(&mut b.brick, f.at(81.5, v_stair_back_1f, Y_FLOOR_1F), f.at(bay_u0(CROSS_BAY_START) - 0.62, v_stair_back_1f, Y_FLOOR_1F), f.at(bay_u0(CROSS_BAY_START) - 0.62, v_stair_back_1f, Y_CEIL_1F), f.at(81.5, v_stair_back_1f, Y_CEIL_1F), scale_rgb(p.brick_1f, 0.94), f.dir(0.0, -1.0, 0.0));
    quad_f(&mut b.brick, f.at(bay_u0(CROSS_BAY_END) + 0.62, v_stair_back_1f, Y_FLOOR_1F), f.at(118.2, v_stair_back_1f, Y_FLOOR_1F), f.at(118.2, v_stair_back_1f, Y_CEIL_1F), f.at(bay_u0(CROSS_BAY_END) + 0.62, v_stair_back_1f, Y_CEIL_1F), scale_rgb(p.brick_1f, 0.94), f.dir(0.0, -1.0, 0.0));
    // Riveted steel ceiling I-beams crossing the west entrance lobby
    for &vu in &[91.22, 99.62, 108.02] {
        steel_i_beam_v(&mut b.steel, f, vu, [V_WEST_NAVE, v_west_portal_in], [Y_CEIL_1F - 0.34, Y_CEIL_1F], 0.28, p.truss_steel);
    }

    // East bayfront cross-passage ceiling & bounding walls (`u = east_cu0..cu1, v = v_east_gallery_back..V_EAST_NAVE`)
    quad_f(
        &mut b.plaster,
        f.at(east_cu0, v_east_gallery_back - 0.1, Y_CEIL_1F),
        f.at(cu1, v_east_gallery_back - 0.1, Y_CEIL_1F),
        f.at(cu1, V_EAST_NAVE, Y_CEIL_1F),
        f.at(east_cu0, V_EAST_NAVE, Y_CEIL_1F),
        p.bridge_soffit,
        down,
    );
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
    for &bu in &[91.5, 100.4, 109.3] {
        steel_i_beam_v(&mut b.steel, f, bu, [v_east_gallery_back, V_EAST_NAVE], [Y_CEIL_1F - 0.34, Y_CEIL_1F], 0.28, p.truss_steel);
    }

    // Inward-facing interior brick surround wall behind the 3 West Central Portals (`v = v_west_portal_in`,
    // facing -v east into the lobby) with open 4.30 m double-door thresholds, sidelights, glazed transoms &
    // glass double door leaves swung 90 deg inward (`sheet_05` `08`, `10`).
    let emit_portal_wall = |b: &mut Buckets, u_min: f64, u_max: f64, v_wall: f64, inward_sign: f64, ext_lip: f64, portals: &[f64], op_half_w: f64, frame_col: Rgb| {
        let n_in = f.dir(0.0, inward_sign, 0.0);
        let door_h = 2.75;
        let head_h = 3.86;
        let mut sorted: Vec<f64> = portals.to_vec();
        sorted.sort_by(f64::total_cmp);
        let mut cur_u = u_min;
        for &pc in &sorted {
            let l = (pc - op_half_w).max(u_min);
            let r = (pc + op_half_w).min(u_max);
            if l > cur_u + 0.02 {
                quad_f(&mut b.brick, f.at(cur_u, v_wall, Y_FLOOR_1F), f.at(l, v_wall, Y_FLOOR_1F), f.at(l, v_wall, Y_CEIL_1F), f.at(cur_u, v_wall, Y_CEIL_1F), p.brick_1f, n_in);
            }
            // Brick lintel above glazed transom (`head_h .. Y_CEIL_1F`)
            quad_f(&mut b.brick, f.at(l, v_wall, head_h), f.at(r, v_wall, head_h), f.at(r, v_wall, Y_CEIL_1F), f.at(l, v_wall, Y_CEIL_1F), p.brick_1f, n_in);
            // Perimeter brushed-metal / bronze transom header & side jamb frames (`4.30 m` clear opening `pc ± 2.15`)
            let clear_hw = 2.15_f64.min(op_half_w - 0.12);
            let dl = pc - clear_hw;
            let dr = pc + clear_hw;
            let va = v_wall - inward_sign * ext_lip;
            let vb = v_wall + inward_sign * 0.14;
            let (vlo, vhi) = (va.min(vb), va.max(vb));
            fbox(&mut b.steel, f, [l, r], [vlo, vhi], [door_h - 0.06, door_h + 0.06], frame_col, true, true);
            fbox(&mut b.steel, f, [l, r], [vlo, vhi], [head_h - 0.06, head_h + 0.04], frame_col, true, true);
            for &jx in &[l, dl, dr, r] {
                fbox(&mut b.steel, f, [jx - 0.055, jx + 0.055], [vlo, vhi], [Y_FLOOR_1F, head_h], frame_col, false, false);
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
    emit_portal_wall(b, 81.5, 118.2, v_west_portal_in - 0.04 / f.s, -1.0, 0.0, &WEST_OPEN_PORTAL_US, 2.80, p.stainless);
    emit_portal_wall(b, east_cu0, cu1, v_east_portal_wall, 1.0, 0.16 / f.s, &EAST_OPEN_PORTAL_US, 2.50, p.truss_steel);

    // Crisp slender dark-steel ceiling suspension rods (`y = 4.27..4.92 m`) at `(100.4, -27.0)`
    // connecting the 1F East cross-passage soffit cleanly down to the 4K `ferryDeparturesSign-v1.glb`
    // illuminated amber-LED departure board (`u = 100.4, v = -27.0, y = 3.65 m`, ZERO procedural box overlap!).
    let dep_v = -27.0;
    for &ru in &[100.4 - 1.45, 100.4 + 1.45] {
        smooth_tube(&mut b.steel, f.at(ru, dep_v, 4.27), f.at(ru, dep_v, Y_CEIL_1F), 0.020, 6, p.gate_gunmetal, false);
        let c_top = f.at(ru, dep_v, Y_CEIL_1F - 0.04);
        let esc = [[0.024, c_top[1]], [0.055, c_top[1] + 0.025], [0.060, c_top[1] + 0.04]];
        smooth_lathe(&mut b.steel, c_top[0], c_top[2], &esc, 6, p.gate_gunmetal);
    }

    // Colorful glazed-tile Ferry Plaza bayfront exit rainbow arch framing (`sheet_05` `09`, `sheet_07` `11`)
    let rainbow_cols = [
        srgb_hex(0xc42d2d),
        srgb_hex(0xd97b29),
        srgb_hex(0xd9b83c),
        srgb_hex(0x3f8c58),
        srgb_hex(0x2e6499),
    ];
    let v_rb = v_east_portal_wall + 0.08;
    for (ci, &col) in rainbow_cols.iter().enumerate() {
        let band_y0 = 3.05 + ci as f64 * 0.24;
        fbox(&mut b.tile, f, [93.2, 107.6], [v_rb - 0.08, v_rb + 0.08], [band_y0, band_y0 + 0.22], col, true, true);
    }

    // 1898 Twin Grand Stone Staircases (`sheet_11` `45`–`48`) flanking the west entrance lobby:
    // North (`u = 82.2..87.2`) and South (`u = 112.4..117.4`), strictly inside `81.8..87.6` and `112.0..117.8`,
    // with honed cream marble bullnose risers (`#A29494` / `#B4ABAD`), recessed chocolate-brown diamond
    // non-slip tread inlays (`#57432B`), dark slate-green woven entry mats (`#2F3A36`), stepped marble
    // cheek stringers, and THREE parallel tubular polished brass handrails (`#AA8242`, `metal 0.90, rough 0.24`)
    // anchored on smooth circular flanged brass floor rosettes!
    let up = [0.0, 1.0, 0.0];
    for &(su0, su1) in &[(82.2_f64, 87.2_f64), (112.4_f64, 117.4_f64)] {
        let steps_per_flight = 13usize;
        let step_h = (Y_FLOOR_2F - Y_FLOOR_1F) / (2 * steps_per_flight) as f64;
        let y_mid = Y_FLOOR_1F + step_h * steps_per_flight as f64;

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
            // Honed veined cream marble step riser & structural body
            fbox(&mut b.floor_marble, f, [su0, su1], [v_lo, v_hi], [yb, yt], p.stair_marble, true, true);
            // Overhanging honed cream marble bullnose nosing lip (`24 mm` proud toward climber, `40 mm` thick)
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
            // Recessed matte chocolate-brown diamond anti-slip tread inlay (`#57432B`, `sheet_11` `45`)
            quad_f(
                &mut b.plaster,
                f.at(su0 + 0.14, v_lo + 0.035, yt + 0.004),
                f.at(su1 - 0.14, v_lo + 0.035, yt + 0.004),
                f.at(su1 - 0.14, v_hi - 0.072, yt + 0.004),
                f.at(su0 + 0.14, v_hi - 0.072, yt + 0.004),
                p.stair_tread_brown,
                up,
            );
        };

        // Lower flight: `v = -2.2` down to `-7.8` (13 marble bullnose treads + brown diamond inlays)
        let dv1 = (-7.8 - (-2.2)) / steps_per_flight as f64;
        for k in 0..steps_per_flight {
            let va = -2.2 + dv1 * k as f64;
            let vb = -2.2 + dv1 * (k + 1) as f64;
            let yt = Y_FLOOR_1F + step_h * (k + 1) as f64;
            let yb = (yt - 0.48).max(Y_FLOOR_1F);
            emit_marble_step(b, va, vb, yb, yt);
        }
        // Honed marble mid-landing (`v = -7.8..-9.4`, `y = 2.61`) with inset chocolate-brown runner band
        fbox(&mut b.floor_marble, f, [su0 - 0.16, su1 + 0.16], [-9.4, -7.8], [y_mid - 0.34, y_mid], p.stair_marble, true, true);
        quad_f(
            &mut b.plaster,
            f.at(su0 + 0.16, -9.26, y_mid + 0.004),
            f.at(su1 - 0.16, -9.26, y_mid + 0.004),
            f.at(su1 - 0.16, -7.94, y_mid + 0.004),
            f.at(su0 + 0.16, -7.94, y_mid + 0.004),
            p.stair_tread_brown,
            up,
        );
        // Upper flight: `v = -9.4` down to `-15.0` (13 marble bullnose treads rising to `y = Y_FLOOR_2F`)
        let dv2 = (-15.0 - (-9.4)) / steps_per_flight as f64;
        for k in 0..steps_per_flight {
            let va = -9.4 + dv2 * k as f64;
            let vb = -9.4 + dv2 * (k + 1) as f64;
            let yt = y_mid + step_h * (k + 1) as f64;
            let yb = yt - 0.44;
            emit_marble_step(b, va, vb, yb, yt);
        }
        // Flanking honed cream marble cheek stringers (`±0.16 m` outside steps, strictly within `81.8..87.6` / `112.0..117.8`)
        for &(cu0, cu1) in &[(su0 - 0.16, su0), (su1, su1 + 0.16)] {
            fbox(&mut b.floor_marble, f, [cu0, cu1], [-7.8, -2.2], [Y_FLOOR_1F, y_mid + 0.14], p.stair_marble, true, false);
            fbox(&mut b.floor_marble, f, [cu0, cu1], [-15.0, -9.4], [y_mid - 0.34, Y_FLOOR_2F + 0.12], p.stair_marble, true, true);
        }
        // Upper stone landing joining the 2F west balcony seamlessly (`v = -16.8..-14.6`)
        fbox(&mut b.floor_marble, f, [su0 - 0.2, su1 + 0.2], [V_WEST_NAVE, -14.6], [Y_FLOOR_2F - 0.28, Y_FLOOR_2F], p.mosaic_field, true, true);

        // THREE parallel tubular polished brass handrails (`#AA8242`, `metal 0.90`, `rough 0.24`, `sheet_11` `45`–`48`):
        // left outer, center divider, and right outer — with curved end returns & circular flanged brass floor rosettes!
        let smid = 0.5 * (su0 + su1);
        for &ru in &[su0 + 0.20, smid, su1 - 0.20] {
            let rail_h = 0.96;
            // Lower sloped tubular brass handrail (`r = 0.032 m`, 8-sided silky smooth specular tube)
            smooth_tube(&mut b.brass, f.at(ru, -1.95, Y_FLOOR_1F + rail_h), f.at(ru, -7.8, y_mid + rail_h), 0.032, 8, p.brass, true);
            // Mid-landing horizontal brass handrail
            smooth_tube(&mut b.brass, f.at(ru, -7.8, y_mid + rail_h), f.at(ru, -9.4, y_mid + rail_h), 0.032, 8, p.brass, true);
            // Upper sloped tubular brass handrail
            smooth_tube(&mut b.brass, f.at(ru, -9.4, y_mid + rail_h), f.at(ru, -15.0, Y_FLOOR_2F + rail_h), 0.032, 8, p.brass, true);
            // Short horizontal brass return onto 2F mezzanine landing (`v = -15.0..-15.45`)
            smooth_tube(&mut b.brass, f.at(ru, -15.0, Y_FLOOR_2F + rail_h), f.at(ru, -15.45, Y_FLOOR_2F + rail_h), 0.032, 8, p.brass, true);
            // Slender vertical tubular brass stanchions anchored on circular flanged brass floor rosettes (`sheet_11` `45`)
            for &(pv, py) in &[
                (-2.05, Y_FLOOR_1F),
                (-4.95, 0.5 * (Y_FLOOR_1F + y_mid)),
                (-7.80, y_mid),
                (-9.40, y_mid),
                (-12.20, 0.5 * (y_mid + Y_FLOOR_2F)),
                (-15.00, Y_FLOOR_2F),
                (-15.45, Y_FLOOR_2F),
            ] {
                smooth_tube(&mut b.brass, f.at(ru, pv, py + 0.04), f.at(ru, pv, py + rail_h), 0.023, 8, p.brass, false);
                let fc = f.at(ru, pv, py);
                let flange = [
                    [0.068, fc[1] + 0.002],
                    [0.066, fc[1] + 0.018],
                    [0.044, fc[1] + 0.036],
                    [0.026, fc[1] + 0.056],
                ];
                smooth_lathe(&mut b.brass, fc[0], fc[2], &flange, 8, p.brass);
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
        // Side balcony slab (`y = 4.92..5.20`) in honed 1898 speckled cream-pearl terrazzo (`#C3BAB8`, `rough 0.22`)
        fbox(&mut b.floor_marble, f, [NAVE_U0, NAVE_U1], [v_lo, v_hi], [Y_CEIL_1F, Y_FLOOR_2F], p.mosaic_field, true, true);
        // Double-band 1898 geometric mosaic border: outer olive-moss (`#4D5E39`) + inner terracotta (`#96502A`, `sheet_11` `44`)
        for &(d0, d1, col) in &[
            (0.18_f64, 0.38_f64, p.mosaic_olive),
            (0.44_f64, 0.56_f64, p.mosaic_terracotta),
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
        let open_spans = [
            (bay_u0(2), bay_u0(NORTH_BRIDGE_BAY)),
            (bay_u0(NORTH_BRIDGE_BAY + 1), bay_u0(CROSS_BAY_START)),
            (bay_u0(CROSS_BAY_END), bay_u0(SOUTH_BRIDGE_BAY)),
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
    for (u0, u1, rail_n, rail_s, sign_beam) in bridge_spans {
        // 2F marble mosaic deck (`y = 5.20`) + cream coffered underside soffit (`y = 4.92`) + dark steel fascia edges
        quad_f(
            &mut b.floor_marble,
            f.at(u0, V_EAST_NAVE, Y_FLOOR_2F),
            f.at(u1, V_EAST_NAVE, Y_FLOOR_2F),
            f.at(u1, V_WEST_NAVE, Y_FLOOR_2F),
            f.at(u0, V_WEST_NAVE, Y_FLOOR_2F),
            p.mosaic_field,
            up,
        );
        quad_f(
            &mut b.plaster,
            f.at(u0, V_EAST_NAVE, Y_CEIL_1F),
            f.at(u1, V_EAST_NAVE, Y_CEIL_1F),
            f.at(u1, V_WEST_NAVE, Y_CEIL_1F),
            f.at(u0, V_WEST_NAVE, Y_CEIL_1F),
            p.bridge_soffit,
            down,
        );
        // Crisp double-band 1898 olive-moss (`#4D5E39`) & terracotta (`#96502A`) mosaic border frame around each 2F deck
        for &(bu0, bu1, bv0, bv1, col) in &[
            // Outer olive-moss Greek-key band
            (u0 + 0.24, u1 - 0.24, V_WEST_NAVE - 0.40, V_WEST_NAVE - 0.20, p.mosaic_olive),
            (u0 + 0.24, u1 - 0.24, V_EAST_NAVE + 0.20, V_EAST_NAVE + 0.40, p.mosaic_olive),
            (u0 + 0.24, u0 + 0.44, V_EAST_NAVE + 0.40, V_WEST_NAVE - 0.40, p.mosaic_olive),
            (u1 - 0.44, u1 - 0.24, V_EAST_NAVE + 0.40, V_WEST_NAVE - 0.40, p.mosaic_olive),
            // Inner burnt-sienna/terracotta accent band
            (u0 + 0.50, u1 - 0.50, V_WEST_NAVE - 0.58, V_WEST_NAVE - 0.46, p.mosaic_terracotta),
            (u0 + 0.50, u1 - 0.50, V_EAST_NAVE + 0.46, V_EAST_NAVE + 0.58, p.mosaic_terracotta),
            (u0 + 0.50, u0 + 0.62, V_EAST_NAVE + 0.58, V_WEST_NAVE - 0.58, p.mosaic_terracotta),
            (u1 - 0.62, u1 - 0.50, V_EAST_NAVE + 0.58, V_WEST_NAVE - 0.58, p.mosaic_terracotta),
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

        // Exposed dark riveted steel structural I-beam girders crossing underneath (`y = 4.56..4.92 m`, `sheet_05` `09`, `sheet_07` `26`)
        let n_girders = (((u1 - u0) / bay_pitch()).round().max(1.0)) as usize;
        for g in 0..=n_girders {
            let ug = u0 + (u1 - u0) * g as f64 / n_girders as f64;
            steel_i_beam_v(&mut b.steel, f, ug, [V_EAST_NAVE, V_WEST_NAVE], [Y_CEIL_1F - 0.36, Y_CEIL_1F], 0.30, p.truss_steel);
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
        // Dark-bronze `RESTROOMS` / `MARKETPLACE` beam fascia strip mounted on exposed girder (`sheet_07` `26`)
        if sign_beam {
            let su = if rail_s { u1 - 0.18 } else { u0 + 0.18 };
            let sgn = if rail_s { 1.0 } else { -1.0 };
            fbox(&mut b.steel, f, [su - 0.04, su + 0.04], [V_CENTER - 2.4, V_CENTER + 2.4], [4.54, 4.84], p.sign_bronze, true, true);
            let sf = su + sgn * 0.045;
            quad_f(
                &mut b.plaster,
                f.at(sf, V_CENTER - 1.55, 4.64),
                f.at(sf, V_CENTER + 1.55, 4.64),
                f.at(sf, V_CENTER + 1.55, 4.74),
                f.at(sf, V_CENTER - 1.55, 4.74),
                p.fanlight_cream,
                f.dir(sgn, 0.0, 0.0),
            );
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
        let olive_c = if k % 2 == 0 { p.mosaic_olive } else { mix_rgb(p.mosaic_olive, p.mosaic_gold, 0.22) };
        quad_f(
            &mut b.floor_marble,
            f.at(seal_u + 2.865 * c0, seal_v + 2.865 * s0, trim_y),
            f.at(seal_u + 3.000 * c0, seal_v + 3.000 * s0, trim_y),
            f.at(seal_u + 3.000 * c1, seal_v + 3.000 * s1, trim_y),
            f.at(seal_u + 2.865 * c1, seal_v + 2.865 * s1, trim_y),
            olive_c,
            up,
        );
    }
    // Outer square bronze hairline (`±3.08..±3.14 m`) & burnt-sienna/terracotta mosaic surround (`±3.14..±3.36 m`)
    for &(r_in, r_out, is_bronze) in &[(3.08_f64, 3.14_f64, true), (3.14_f64, 3.36_f64, false)] {
        let strips = [
            (seal_u - r_out, seal_u + r_out, seal_v + r_in, seal_v + r_out),
            (seal_u - r_out, seal_u + r_out, seal_v - r_out, seal_v - r_in),
            (seal_u - r_out, seal_u - r_in, seal_v - r_in, seal_v + r_in),
            (seal_u + r_in, seal_u + r_out, seal_v - r_in, seal_v + r_in),
        ];
        for (su0, su1, sv0, sv1) in strips {
            if is_bronze {
                quad_f(
                    &mut b.brass,
                    f.at(su0, sv0, trim_y),
                    f.at(su1, sv0, trim_y),
                    f.at(su1, sv1, trim_y),
                    f.at(su0, sv1, trim_y),
                    p.brass_rubbed,
                    up,
                );
            } else {
                quad_f(
                    &mut b.floor_marble,
                    f.at(su0, sv0, trim_y),
                    f.at(su1, sv0, trim_y),
                    f.at(su1, sv1, trim_y),
                    f.at(su0, sv1, trim_y),
                    p.mosaic_terracotta,
                    up,
                );
            }
        }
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
            // cleanly clipped around the two West Grand Stone Staircase openings (`81.8..87.6`, `112.0..117.8`).
            let stair_openings: [(f64, f64); 2] = [(81.8, 87.6), (112.0, 117.8)];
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
            for &(sa, sb) in &segs {
                quad_f(
                    &mut b.plaster,
                    f.at(sa, vw, Y_FLOOR_2F),
                    f.at(sb, vw, Y_FLOOR_2F),
                    f.at(sb, vw, Y_WAINSCOT_TOP),
                    f.at(sa, vw, Y_WAINSCOT_TOP),
                    p.plaster_putty,
                    n_in,
                );
                // Crisp 2F dado architrave cornice molding capping the wainscot (`y = 8.23..8.39 m`)
                let v_dado = vw + inward_sign * 0.11;
                fbox(&mut b.plaster, f, [sa, sb], [vw.min(v_dado), vw.max(v_dado)], [Y_WAINSCOT_TOP - 0.12, Y_WAINSCOT_TOP + 0.04], p.fanlight_cream, true, true);
            }
            // Recessed honey-oak Port of SF 2F office double doors every second uninterrupted bay (`sheet_05` `04`, `05`)
            let in_stair_opening = is_west && stair_openings.iter().any(|&(os, oe)| uc + 1.0 > os && uc - 1.0 < oe);
            let in_port_frieze = (uc - 100.4).abs() < 4.8;
            if i % 2 == 1 && !in_stair_opening && !in_port_frieze {
                let v_dr = vw + inward_sign * 0.05;
                fbox(&mut b.wood, f, [uc - 0.95, uc + 0.95], [vw.min(v_dr), vw.max(v_dr)], [Y_FLOOR_2F, 7.65], p.honey_oak, true, false);
            }
            // Pilaster strip between 2F bays (starting above wainscot if directly over a stair opening)
            let pil_y0 = if is_west && stair_openings.iter().any(|&(os, oe)| u0 > os - 0.3 && u0 < oe + 0.3) {
                Y_WAINSCOT_TOP
            } else {
                Y_FLOOR_2F
            };
            let v_pil = vw + inward_sign * 0.16;
            fbox(&mut b.plaster, f, [u0 - 0.28, u0 + 0.28], [vw.min(v_pil), vw.max(v_pil)], [pil_y0, Y_VAULT_SPRING], scale_rgb(p.plaster_putty, 1.04), true, false);

            // Upper golden-buff glazed brick wall (`y = 8.35 .. 14.80 m`) framing the semicircular fanlight arch
            let b2_col = scale_rgb(p.brick_2f, 0.96 + 0.08 * h01(i as i64, side as i64, 71));
            // Below sill, left/right jamb piers, and above arch crown
            quad_f(&mut b.brick, f.at(u0, vw, Y_WAINSCOT_TOP), f.at(u1, vw, Y_WAINSCOT_TOP), f.at(u1, vw, fan_sill), f.at(u0, vw, fan_sill), b2_col, n_in);
            quad_f(&mut b.brick, f.at(u0, vw, fan_sill), f.at(fl, vw, fan_sill), f.at(fl, vw, Y_VAULT_SPRING), f.at(u0, vw, Y_VAULT_SPRING), b2_col, n_in);
            quad_f(&mut b.brick, f.at(fr, vw, fan_sill), f.at(u1, vw, fan_sill), f.at(u1, vw, Y_VAULT_SPRING), f.at(fr, vw, Y_VAULT_SPRING), b2_col, n_in);
            quad_f(&mut b.brick, f.at(fl, vw, fan_top), f.at(fr, vw, fan_top), f.at(fr, vw, Y_VAULT_SPRING), f.at(fl, vw, Y_VAULT_SPRING), b2_col, n_in);
            // Arch spandrels + glazed fanlight backing (with bright sunlit translucent light-box backing
            // 0.28 m behind glass so 2F diamond fanlights glow brightly with daylight rather than showing dark attic void)
            let v_gl = vw - inward_sign * 0.12;
            let v_back_lit = vw - inward_sign * 0.34;
            let fan_day_col = srgb_hex(0xd2cfc6);
            quad_f(&mut b.plaster, f.at(fl, v_back_lit, fan_sill), f.at(fr, v_back_lit, fan_sill), f.at(fr, v_back_lit, fan_top), f.at(fl, v_back_lit, fan_top), fan_day_col, n_in);
            quad_f(&mut b.glass, f.at(fl, v_gl, fan_sill), f.at(fr, v_gl, fan_sill), f.at(fr, v_gl, fan_spring), f.at(fl, v_gl, fan_spring), p.skylight_glass, n_in);
            for k in 0..arc_segs {
                let th0 = PI - PI * k as f64 / arc_segs as f64;
                let th1 = PI - PI * (k + 1) as f64 / arc_segs as f64;
                let p0 = f.at(uc + fan_r * th0.cos(), vw, fan_spring + fan_r * th0.sin());
                let p1 = f.at(uc + fan_r * th1.cos(), vw, fan_spring + fan_r * th1.sin());
                let corner = if k < arc_segs / 2 { f.at(fl, vw, fan_top) } else { f.at(fr, vw, fan_top) };
                tri_f(&mut b.brick, corner, p0, p1, b2_col, n_in);
                tri_f(
                    &mut b.glass,
                    f.at(uc, v_gl, fan_spring),
                    f.at(uc + fan_r * th0.cos(), v_gl, fan_spring + fan_r * th0.sin()),
                    f.at(uc + fan_r * th1.cos(), v_gl, fan_spring + fan_r * th1.sin()),
                    p.skylight_glass,
                    n_in,
                );
            }

            // Cream painted diamond-lattice fanlight tracery (`sheet_05` `04`, `05`) — lean 3-face bars
            let v_tr = vw - inward_sign * 0.02;
            // Springline transom bar + 3 vertical casement mullions
            front_mullion_bar(&mut b.plaster, f.at(fl, v_tr, fan_spring), f.at(fr, v_tr, fan_spring), 0.14, 0.10, n_in, p.fanlight_cream);
            for frac in [0.25, 0.50, 0.75] {
                let mu = fl + fan_w * frac;
                front_mullion_bar(&mut b.plaster, f.at(mu, v_tr, fan_sill), f.at(mu, v_tr, fan_spring), 0.085, 0.10, n_in, p.fanlight_cream);
            }
            // Intersecting ±45-deg diamond lattice bars inside the semicircular fanlight head
            for &sgn in &[-1.0_f64, 1.0_f64] {
                for &k in &[-1_i32, 0, 1] {
                    let c_off = (k as f64 + 0.5) * 1.12;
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
                    if (x1 - x0).hypot(y1 - y0) > 0.35 {
                        let pa = f.at(uc + x0, v_tr, fan_spring + y0);
                        let pb = f.at(uc + x1, v_tr, fan_spring + y1);
                        front_mullion_bar(&mut b.plaster, pa, pb, 0.06, 0.09, n_in, p.fanlight_cream);
                    }
                }
            }
        }

        // 2F Mezzanine `PORT OF SAN FRANCISCO` Historic Frieze & Grand Portal Surround (`sheet_11` `44`)
        // Centered at `u = 100.4` flanking the 1898 Great Seal mosaic medallion on both West & East 2F walls.
        let pf_u = 100.4;
        let v_pf0 = vw;
        let v_pf1 = vw + inward_sign * 0.18;
        let (vp_lo, vp_hi) = (v_pf0.min(v_pf1), v_pf0.max(v_pf1));
        // Carved plaster portal pilasters flanking the grand walnut/oak office entry (`u = 97.4..103.4`)
        for &pu in &[pf_u - 3.05, pf_u + 3.05] {
            fbox(&mut b.plaster, f, [pu - 0.28, pu + 0.28], [vp_lo, vp_hi], [Y_FLOOR_2F, 7.82], p.fanlight_cream, true, false);
        }
        // Grand walnut-and-oak double entry portal doors + glazed upper door lights + polished brass pulls
        let v_dp = vw + inward_sign * 0.07;
        fbox(&mut b.wood, f, [pf_u - 2.77, pf_u + 2.77], [vw.min(v_dp), vw.max(v_dp)], [Y_FLOOR_2F, 7.72], p.walnut, true, false);
        fbox(&mut b.wood, f, [pf_u - 1.40, pf_u + 1.40], [vw.min(v_dp), vw.max(v_dp)], [Y_FLOOR_2F + 0.05, 7.56], p.honey_oak, true, false);
        let v_dgl = vw + inward_sign * 0.085;
        double_glass_quad(&mut b.glass, f.at(pf_u - 1.24, v_dgl, 6.28), f.at(pf_u + 1.24, v_dgl, 6.28), f.at(pf_u + 1.24, v_dgl, 7.42), f.at(pf_u - 1.24, v_dgl, 7.42), n_in, 0.012, p.clear_glass);
        for &du in &[-0.14_f64, 0.14_f64] {
            smooth_tube(&mut b.brass, f.at(pf_u + du, vw + inward_sign * 0.11, 6.08), f.at(pf_u + du, vw + inward_sign * 0.11, 6.46), 0.014, 6, p.brass, true);
        }
        // Projecting carved entablature & `PORT OF SAN FRANCISCO` bronze-and-brass frieze tablet (`y = 7.78..8.56 m`)
        fbox(&mut b.plaster, f, [pf_u - 4.70, pf_u + 4.70], [vp_lo, vp_hi], [7.78, 8.46], p.fanlight_cream, true, true);
        let v_cap = vw + inward_sign * 0.25;
        fbox(&mut b.plaster, f, [pf_u - 4.86, pf_u + 4.86], [vw.min(v_cap), vw.max(v_cap)], [8.46, 8.62], scale_rgb(p.fanlight_cream, 1.04), true, true);
        // Dark-bronze recessed frieze plaque + gleaming brass `PORT OF SAN FRANCISCO` inscription bar & rules
        let v_frz = vw + inward_sign * 0.195;
        quad_f(&mut b.steel, f.at(pf_u - 4.25, v_frz, 7.90), f.at(pf_u + 4.25, v_frz, 7.90), f.at(pf_u + 4.25, v_frz, 8.34), f.at(pf_u - 4.25, v_frz, 8.34), p.sign_bronze, n_in);
        let v_txt = vw + inward_sign * 0.205;
        for &ry in &[7.95, 8.27] {
            quad_f(&mut b.brass, f.at(pf_u - 4.05, v_txt, ry), f.at(pf_u + 4.05, v_txt, ry), f.at(pf_u + 4.05, v_txt, ry + 0.028), f.at(pf_u - 4.05, v_txt, ry + 0.028), p.brass, n_in);
        }
        // Segmented brass letter-block relief suggesting `PORT  OF  SAN  FRANCISCO` across the frieze center
        for &(lu0, lu1) in &[(-3.60, -2.55), (-2.25, -1.75), (-1.45, -0.55), (-0.25, 3.60)] {
            quad_f(&mut b.brass, f.at(pf_u + lu0, v_txt, 8.05), f.at(pf_u + lu1, v_txt, 8.05), f.at(pf_u + lu1, v_txt, 8.19), f.at(pf_u + lu0, v_txt, 8.19), p.brass, n_in);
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
            // Longitudinal dark-steel purlin running full length at each vault facet joint
            if k > 0 {
                steel_i_beam_u(&mut b.steel, f, [NAVE_U0, NAVE_U1], va, [ya - 0.16, ya + 0.02], 0.14, p.truss_steel);
            }
        }
        // Skylight curb beam along `v_sky`
        steel_i_beam_u(&mut b.steel, f, [NAVE_U0, NAVE_U1], v_sky, [Y_SKYLIGHT_EAVE - 0.22, Y_SKYLIGHT_EAVE + 0.06], 0.22, p.truss_steel);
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
    // Central dark-steel skylight ridge beam running the full 192 m Great Nave
    steel_i_beam_u(&mut b.steel, f, [NAVE_U0, NAVE_U1], V_CENTER, [Y_SKYLIGHT_RIDGE - 0.24, Y_SKYLIGHT_RIDGE + 0.04], 0.24, p.truss_steel);

    // 27 Exposed Curved Dark Bronze-Charcoal Riveted Steel Arch Trusses (`sheet_05` `01`–`04`)
    // Spaced every `7.37 m` bay across the full `13.8 m` span (`V_EAST_UPPER .. V_WEST_UPPER`)!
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
            // Bold curved lower arch chord + upper pitched chord
            truss_member(&mut b.steel, la, lb, 0.22, 0.16, p.truss_steel);
            truss_member(&mut b.steel, ua, ub, 0.18, 0.14, p.truss_steel);
            // Triangular Pratt/Warren web strut between lower & upper chords
            truss_member(&mut b.steel, la, ub, 0.075, 0.075, p.truss_steel);
            if k > 0 {
                truss_member(&mut b.steel, la, ua, 0.075, 0.075, p.truss_steel);
            }
        }
        // Horizontal cylindrical steel tension tie-rod spanning across the nave at `y = 15.15 m`
        smooth_tube(&mut b.steel, f.at(ut, V_EAST_UPPER + 0.15, 15.15), f.at(ut, V_WEST_UPPER - 0.15, 15.15), 0.028, 6, p.truss_steel, false);

        // Intermediate delicate skylight glazing bar rafters (`2` per bay between trusses, `cast: true` -> crisp sun stripes!)
        if i < NAVE_BAYS {
            for sub_k in [1, 2] {
                let us = ut + pitch * (sub_k as f64 / 3.0);
                if us > sky_u0 + 0.3 && us < sky_u1 - 0.3 {
                    truss_member(&mut b.steel, f.at(us, V_SKY_WEST, Y_SKYLIGHT_EAVE), f.at(us, V_CENTER, Y_SKYLIGHT_RIDGE), 0.05, 0.08, p.truss_steel);
                    truss_member(&mut b.steel, f.at(us, V_SKY_EAST, Y_SKYLIGHT_EAVE), f.at(us, V_CENTER, Y_SKYLIGHT_RIDGE), 0.05, 0.08, p.truss_steel);
                }
            }
        }
    }
}

/// 6. Architectural Shop-Front Framing for all 16 4K `ferryMarketStall-v1.glb` Hero Alcoves
/// (leaving each `3.9 m W x 1.45 m D` counter alcove 100% open with ZERO overlap!) + Rich Curated
/// Procedural Specialty Stalls (vintage teal bagel/coffee cart, florist stand, Tsar Nicoulai wine
/// bar, Acme bakery shelves, Gott's crimson grill, oak-slatted espresso bar, fish market, creamery,
/// and Heath Ceramics cabinetry) across all 24 remaining non-GLB bays (`sheet_10` `29`–`42`, `58`).
fn build_artisan_stalls(b: &mut Buckets, f: &Frame, p: &Palette) {
    // Non-repeating specialty archetype schedule for non-GLB bays:
    // 0 = Gott's Crimson Grill, 1 = Artisan Bakery & Glass Pastry Vitrine,
    // 2 = Tsar Nicoulai Deep-Teal Wine Bar & Marble Bistro Tables, 3 = Oak-Slatted Espresso Bar,
    // 4 = SF Fish Market Blue-White Tile, 5 = White Subway-Tile Creamery & Chalkboards,
    // 6 = Bernal Cutlery / Heath Ceramics Honey-Oak Cabinetry, 7 = Olive-Tile Grocer + Florist Cart / Barrels,
    // 8 = Vintage Coastal-Teal Wood-Fired Bagel & Coffee Cart (`sheet_10` `58`).
    let west_schedule = [6, 1, 3, 8, 7, 2, 1, 7, 0, 0, 3, 0, 0, 0, 0, 1, 8, 7, 3, 5, 5, 1, 6, 1, 7, 3];
    let east_schedule = [4, 5, 1, 6, 0, 3, 2, 7, 8, 4, 4, 0, 0, 0, 0, 7, 3, 1, 6, 3, 7, 8, 6, 2, 4, 6];

    for side in [0usize, 1usize] {
        let is_west = side == 0;
        let v_nave = if is_west { V_WEST_NAVE } else { V_EAST_NAVE };
        let inward = if is_west { -1.0 } else { 1.0 }; // toward nave center
        let deep = -inward; // deeper into merchant stall
        let n_in = f.dir(0.0, inward, 0.0);
        let sched = if is_west { &west_schedule } else { &east_schedule };

        for i in 1..(NAVE_BAYS - 1) {
            let u0 = bay_u0(i) + 0.72;
            let u1 = (if !is_west && i + 1 == CROSS_BAY_START { EAST_PIER11_U } else { bay_u0(i + 1) }) - 0.72;
            let uc = 0.5 * (u0 + u1);

            // Helper converting stall-depth `d` (`0` = nave edge `v_nave`, `+` = recessed inside stall) to `v`
            let vd = |d: f64| v_nave + deep * d;
            let vspan = |d0: f64, d1: f64| {
                let (a, c) = (vd(d0), vd(d1));
                [a.min(c), a.max(c)]
            };

            let is_glb_bay = if is_west { WEST_GLB_STALL_BAYS.contains(&i) } else { EAST_GLB_STALL_BAYS.contains(&i) };
            if is_glb_bay {
                emit_glb_stall_alcove_framing(b, f, p, is_west, i, u0, u1, uc, v_nave, deep, n_in);
                continue;
            }

            if is_cross_bay(i) {
                continue;
            }
            // Keep the narrow bay right beside the North west staircase open as stair vestibule access.
            if is_west && i == CROSS_BAY_START - 1 {
                continue;
            }
            let archetype = sched[i % sched.len()];

            match archetype {
                // 0: Gott's Roadside Crimson Grill & Brushed Stainless Pass (`sheet_10` `42`)
                0 => {
                    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(0.55, 1.35), [Y_FLOOR_1F, 0.96], p.gotts_crimson, false, false);
                    beveled_top_box(&mut b.brass, f, [u0 + 0.10, u1 - 0.10], vspan(0.45, 1.42), [0.96, 1.05], 0.025, p.stainless, true);
                    fbox(&mut b.tile, f, [u0, u1], vspan(0.40, 1.10), [2.58, 3.05], p.gotts_crimson, true, true);
                    fbox(&mut b.brass, f, [u0 + 0.35, u1 - 0.35], vspan(2.20, 3.60), [2.15, 2.95], p.stainless, true, true);
                    fbox(&mut b.steel, f, [u0 + 0.25, u1 - 0.25], vspan(3.60, 4.70), [Y_FLOOR_1F, 0.95], p.stainless, true, false);
                    fbox(&mut b.steel, f, [u0 + 0.65, u1 - 0.65], vspan(4.55, 4.70), [1.75, 2.55], p.chalkboard, true, true);
                    emit_stanchion_pair(b, f, u0 + 0.55, u1 - 0.55, vd(0.10), p);
                }
                // 1: Artisan Bakery & Patisserie (`sheet_10` `29`–`31`)
                1 => {
                    fbox(&mut b.wood, f, [u0 + 0.20, u1 - 0.20], vspan(0.65, 1.55), [Y_FLOOR_1F, 0.92], p.honey_oak, false, false);
                    beveled_top_box(&mut b.floor_marble, f, [u0 + 0.14, u1 - 0.14], vspan(0.56, 1.62), [0.92, 1.00], 0.022, p.carrara_marble, true);
                    let g_u0 = u0 + 0.45;
                    let g_u1 = uc + 0.85;
                    fbox(&mut b.wood, f, [g_u0 + 0.08, g_u1 - 0.08], vspan(0.70, 1.44), [1.02, 1.07], p.handrail_oak, true, false);
                    fbox(&mut b.wood, f, [g_u0 + 0.12, g_u1 - 0.12], vspan(0.76, 1.38), [1.26, 1.30], p.handrail_oak, true, true);
                    // Rustic artisan sourdough loaves (`#7B4D31`, `sheet_10` `29`)
                    for k in 0..4 {
                        let lu = g_u0 + 0.24 + k as f64 * ((g_u1 - g_u0 - 0.48) / 3.0);
                        fbox(&mut b.wood, f, [lu - 0.14, lu + 0.14], vspan(0.84, 1.24), [1.07, 1.18], srgb_hex(0x7b4d31), true, false);
                    }
                    double_glass_quad(&mut b.glass, f.at(g_u0, vd(0.62), 1.00), f.at(g_u1, vd(0.62), 1.00), f.at(g_u1, vd(0.62), 1.52), f.at(g_u0, vd(0.62), 1.52), n_in, 0.012, p.clear_glass);
                    double_glass_quad(&mut b.glass, f.at(g_u0, vd(0.62), 1.52), f.at(g_u1, vd(0.62), 1.52), f.at(g_u1, vd(1.48), 1.52), f.at(g_u0, vd(1.48), 1.52), [0.0, 1.0, 0.0], 0.012, p.clear_glass);
                    fbox(&mut b.steel, f, [u0 + 0.15, u1 - 0.15], vspan(0.55, 1.65), [2.52, 2.66], p.frame_gunmetal, true, true);
                    for sy in [1.05, 1.62, 2.18] {
                        fbox(&mut b.wood, f, [u0 + 0.30, u1 - 0.30], vspan(3.70, 4.45), [sy, sy + 0.06], p.honey_oak, true, true);
                    }
                    emit_stanchion_pair(b, f, u0 + 0.45, u1 - 0.45, vd(0.08), p);
                }
                // 2: Tsar Nicoulai Bistro & Wine Bar + Veined Marble Bistro Tables (`sheet_10` `36`)
                2 => {
                    fbox(&mut b.tile, f, [u0 + 0.30, u1 - 0.30], vspan(2.05, 2.85), [Y_FLOOR_1F, 1.04], p.teal_bar, false, false);
                    beveled_top_box(&mut b.floor_marble, f, [u0 + 0.22, u1 - 0.22], vspan(1.94, 2.94), [1.04, 1.12], 0.025, p.carrara_marble, true);
                    for sy in [0.98, 1.58, 2.15, 2.68] {
                        fbox(&mut b.wood, f, [u0 + 0.30, u1 - 0.30], vspan(4.05, 4.75), [sy, sy + 0.06], p.honey_oak, true, true);
                    }
                    for &tu in &[uc - 1.15, uc + 1.15] {
                        emit_marble_bistro_table(b, f, tu, vd(0.90), p);
                    }
                    emit_stanchion_pair(b, f, u0 + 0.30, u1 - 0.30, vd(0.06), p);
                }
                // 3: Vertical Light-Oak Slatted Espresso & Tea Bar (`sheet_10` `34`)
                3 => {
                    fbox(&mut b.wood, f, [u0 + 0.25, u1 - 0.25], vspan(0.75, 1.65), [Y_FLOOR_1F, 0.96], p.walnut, false, false);
                    let slat_cnt = 10usize;
                    let slat_span = (u1 - u0) - 0.50;
                    for s in 0..slat_cnt {
                        let su = u0 + 0.25 + slat_span * (s as f64 + 0.5) / slat_cnt as f64;
                        fbox(&mut b.wood, f, [su - 0.07, su + 0.07], vspan(0.66, 0.76), [Y_FLOOR_1F + 0.04, 0.96], p.light_oak_slat, false, false);
                    }
                    beveled_top_box(&mut b.wood, f, [u0 + 0.20, u1 - 0.20], vspan(0.62, 1.70), [0.96, 1.03], 0.02, p.handrail_oak, true);
                    beveled_top_box(&mut b.brass, f, [uc - 0.52, uc + 0.52], vspan(0.95, 1.48), [1.03, 1.54], 0.03, p.stainless, false);
                    fbox(&mut b.tile, f, [u0 + 0.20, u1 - 0.20], vspan(4.55, 4.90), [0.95, 2.95], p.subway_white, true, false);
                    fbox(&mut b.wood, f, [u0 + 0.45, u1 - 0.45], vspan(3.95, 4.55), [1.75, 1.82], p.light_oak_slat, true, true);
                }
                // 4: SF Fish Market Blue-White Ceramic Tile & Oyster Counter (`sheet_10` `37`)
                4 => {
                    fbox(&mut b.tile, f, [u0 + 0.20, u1 - 0.20], vspan(0.85, 1.80), [Y_FLOOR_1F, 0.94], p.fish_blue_tile, false, false);
                    fbox(&mut b.tile, f, [u0 + 0.15, u1 - 0.15], vspan(4.50, 4.90), [0.95, 2.90], p.subway_white, true, false);
                    beveled_top_box(&mut b.brass, f, [u0 + 0.18, u1 - 0.18], vspan(0.80, 1.85), [0.94, 1.04], 0.02, p.stainless, true);
                    double_glass_quad(&mut b.glass, f.at(u0 + 0.30, vd(0.82), 1.04), f.at(u1 - 0.30, vd(0.82), 1.04), f.at(u1 - 0.30, vd(1.18), 1.48), f.at(u0 + 0.30, vd(1.18), 1.48), n_in, 0.012, p.clear_glass);
                    beveled_top_box(&mut b.wood, f, [uc - 1.35, uc + 1.35], vspan(0.24, 0.72), [0.76, 0.82], 0.018, p.handrail_oak, true);
                    for &lu in &[uc - 1.1, uc + 1.1] {
                        fbox(&mut b.steel, f, [lu - 0.04, lu + 0.04], vspan(0.42, 0.54), [Y_FLOOR_1F, 0.76], p.frame_gunmetal, false, false);
                    }
                }
                // 5: White Subway-Tile Creamery & Hanging Chalkboards (`sheet_10` `33`)
                5 => {
                    fbox(&mut b.tile, f, [u0 + 0.25, u1 - 0.25], vspan(0.70, 1.60), [Y_FLOOR_1F, 0.94], p.subway_white, false, false);
                    beveled_top_box(&mut b.floor_marble, f, [u0 + 0.18, u1 - 0.18], vspan(0.62, 1.66), [0.94, 1.02], 0.022, p.carrara_marble, true);
                    fbox(&mut b.tile, f, [u0 + 0.20, u1 - 0.20], vspan(4.55, 4.92), [0.90, 3.05], p.subway_white, true, false);
                    for (ci, &cu) in [uc - 1.25, uc, uc + 1.25].iter().enumerate() {
                        fbox(&mut b.steel, f, [cu - 0.52, cu + 0.52], vspan(1.80, 1.88), [2.05, 2.78], p.chalkboard, true, true);
                        fbox(&mut b.steel, f, [cu - 0.02, cu + 0.02], vspan(1.82, 1.86), [2.78, Y_CEIL_1F], p.gate_gunmetal, false, false);
                        if ci == 1 {
                            quad_f(&mut b.plaster, f.at(cu - 0.36, vd(1.79), 2.58), f.at(cu + 0.36, vd(1.79), 2.58), f.at(cu + 0.36, vd(1.79), 2.68), f.at(cu - 0.36, vd(1.79), 2.68), p.fanlight_cream, n_in);
                        }
                    }
                    fbox(&mut b.steel, f, [u0 + 0.22, u0 + 1.08], vspan(2.20, 3.05), [Y_FLOOR_1F, 2.15], p.frame_gunmetal, true, false);
                    double_glass_quad(&mut b.glass, f.at(u0 + 0.30, vd(2.18), 0.30), f.at(u0 + 1.00, vd(2.18), 0.30), f.at(u0 + 1.00, vd(2.18), 2.02), f.at(u0 + 0.30, vd(2.18), 2.02), n_in, 0.012, p.clear_glass);
                }
                // 6: Bernal Cutlery / Heath Ceramics Warm Honey-Oak Cabinetry (`sheet_10` `39`)
                6 => {
                    beveled_top_box(&mut b.wood, f, [u0 + 0.55, u1 - 0.55], vspan(0.75, 1.85), [Y_FLOOR_1F, 0.88], 0.025, p.honey_oak, false);
                    beveled_top_box(&mut b.wood, f, [u0 + 0.95, u1 - 0.95], vspan(1.05, 1.65), [0.88, 1.18], 0.02, p.handrail_oak, false);
                    fbox(&mut b.wood, f, [u0 + 0.25, u1 - 0.25], vspan(3.95, 4.85), [Y_FLOOR_1F, 0.92], p.walnut, true, false);
                    for sy in [1.35, 1.85, 2.35, 2.80] {
                        fbox(&mut b.wood, f, [u0 + 0.28, u1 - 0.28], vspan(4.15, 4.80), [sy, sy + 0.06], p.honey_oak, true, true);
                    }
                    fbox(&mut b.steel, f, [u0 + 0.10, u1 - 0.10], vspan(0.45, 0.72), [2.72, 3.08], p.frame_gunmetal, true, true);
                    for (vi, &vu) in [uc - 0.9, uc, uc + 0.9].iter().enumerate() {
                        let vc = if vi == 1 { p.teal_bar } else { p.subway_white };
                        let ctr = f.at(vu, vd(1.35), 1.18);
                        let prof = [[0.09, ctr[1]], [0.13, ctr[1] + 0.14], [0.08, ctr[1] + 0.26], [0.0, ctr[1] + 0.26]];
                        smooth_lathe(&mut b.tile, ctr[0], ctr[2], &prof, 8, vc);
                    }
                }
                // 7: Olive-Tile Specialty Grocer + Oak Wine Barrels & Wheeled Florist Stand
                7 => {
                    fbox(&mut b.tile, f, [u0 + 0.25, u1 - 0.25], vspan(1.10, 2.00), [Y_FLOOR_1F, 0.94], p.olive_tile, false, false);
                    beveled_top_box(&mut b.wood, f, [u0 + 0.18, u1 - 0.18], vspan(1.02, 2.08), [0.94, 1.02], 0.022, p.honey_oak, true);
                    for (ci, &sy) in [0.95, 1.55, 2.15].iter().enumerate() {
                        fbox(&mut b.wood, f, [u0 + 0.35, u1 - 0.35], vspan(3.80, 4.65), [sy, sy + 0.42], if ci % 2 == 0 { p.honey_oak } else { p.light_oak_slat }, true, true);
                    }
                    if i % 2 == 0 {
                        for &bu in &[u0 + 0.65, u1 - 0.65] {
                            emit_oak_wine_barrel(b, f, bu, vd(0.55), p);
                        }
                    } else {
                        emit_flower_cart(b, f, uc, vd(0.60), p);
                    }
                }
                // 8: Vintage Coastal-Teal Wood-Fired Bagel & Coffee Truck Cart (`sheet_10` `58`)
                _ => {
                    emit_vintage_teal_cart(b, f, uc, vd(0.95), n_in, p);
                    // Tall handwritten black menu chalkboard easel flanking the teal cart
                    fbox(&mut b.steel, f, [u0 + 0.26, u0 + 1.08], vspan(0.45, 0.56), [0.35, 1.98], p.chalkboard, true, true);
                    let v_cf = vd(0.44);
                    quad_f(&mut b.plaster, f.at(u0 + 0.36, v_cf, 1.74), f.at(u0 + 0.98, v_cf, 1.74), f.at(u0 + 0.98, v_cf, 1.84), f.at(u0 + 0.36, v_cf, 1.84), p.fanlight_cream, n_in);
                    // Flanking oak wine barrel & rear glossy emerald-tile backsplash + shelves
                    emit_oak_wine_barrel(b, f, u1 - 0.58, vd(0.55), p);
                    fbox(&mut b.tile, f, [u0 + 0.20, u1 - 0.20], vspan(4.55, 4.90), [0.02, 2.40], p.emerald_tile, true, false);
                    for sy in [1.15, 1.78, 2.38] {
                        fbox(&mut b.wood, f, [u0 + 0.35, u1 - 0.35], vspan(3.90, 4.55), [sy, sy + 0.06], p.honey_oak, true, true);
                    }
                }
            }
        }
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

/// Vintage coastal-teal wood-fired bagel & coffee truck cart (`sheet_10` `58`) tucked cleanly
/// inside non-GLB bays (`d = 0.45..1.45 m`, zero concourse protrusion).
fn emit_vintage_teal_cart(b: &mut Buckets, f: &Frame, uc: f64, vc: f64, n_in: V3, p: &Palette) {
    // Glossy coastal-teal lower cart chassis & raised driver cab silhouette on one flank
    beveled_top_box(&mut b.tile, f, [uc - 1.15, uc + 0.48], [vc - 0.42, vc + 0.42], [0.42, 0.96], 0.03, p.cart_teal, true);
    beveled_top_box(&mut b.tile, f, [uc + 0.48, uc + 1.18], [vc - 0.44, vc + 0.44], [0.42, 1.88], 0.06, p.cart_teal, true);
    // Warm honey-oak serving counter slab & overhead dark-steel canopy frame
    beveled_top_box(&mut b.wood, f, [uc - 1.22, uc + 0.50], [vc - 0.48, vc + 0.48], [0.96, 1.04], 0.02, p.honey_oak, true);
    for &du in &[-1.12_f64, 0.42_f64] {
        smooth_tube(&mut b.steel, f.at(uc + du, vc - 0.38, 1.04), f.at(uc + du, vc - 0.38, 2.08), 0.022, 5, p.frame_gunmetal, false);
        smooth_tube(&mut b.steel, f.at(uc + du, vc + 0.38, 1.04), f.at(uc + du, vc + 0.38, 2.08), 0.022, 5, p.frame_gunmetal, false);
    }
    fbox(&mut b.steel, f, [uc - 1.24, uc + 1.22], [vc - 0.50, vc + 0.50], [2.04, 2.16], p.frame_gunmetal, true, true);
    // Glass cab windshield & display sneeze guard
    double_glass_quad(&mut b.glass, f.at(uc - 1.02, vc - 0.36, 1.04), f.at(uc + 0.32, vc - 0.36, 1.04), f.at(uc + 0.32, vc - 0.36, 1.54), f.at(uc - 1.02, vc - 0.36, 1.54), n_in, 0.012, p.clear_glass);
    // Twin dark-steel cart wheels under chassis
    for &wu in &[uc - 0.72, uc + 0.78] {
        fbox(&mut b.steel, f, [wu - 0.24, wu + 0.24], [vc - 0.48, vc - 0.34], [Y_FLOOR_1F, 0.46], p.gate_gunmetal, true, false);
        fbox(&mut b.steel, f, [wu - 0.24, wu + 0.24], [vc + 0.34, vc + 0.48], [Y_FLOOR_1F, 0.46], p.gate_gunmetal, true, false);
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

/// Wheeled artisan wooden flower cart tucked cleanly inside a sunlit bay alcove (`sheet_07` `34`).
fn emit_flower_cart(b: &mut Buckets, f: &Frame, uc: f64, vc: f64, p: &Palette) {
    // Timber cart bed & side panels (`1.60 x 0.76 m`, `y = 0.48..0.88`)
    beveled_top_box(&mut b.wood, f, [uc - 0.80, uc + 0.80], [vc - 0.36, vc + 0.36], [0.48, 0.86], 0.02, p.barrel_oak, true);
    // Four slender corner canopy posts + pitched timber/cloth market canopy roof (`y = 2.05..2.35`)
    for &(du, dv) in &[(-0.74, -0.32), (0.74, -0.32), (0.74, 0.32), (-0.74, 0.32)] {
        smooth_tube(&mut b.wood, f.at(uc + du, vc + dv, 0.84), f.at(uc + du, vc + dv, 2.08), 0.024, 5, p.honey_oak, false);
    }
    fbox(&mut b.tile, f, [uc - 0.90, uc + 0.90], [vc - 0.48, vc + 0.48], [2.06, 2.18], p.subway_white, true, true);
    // Twin spoke wheels on front/rear sides
    for &dv in &[-0.38_f64, 0.38_f64] {
        let rim_c = f.at(uc, vc + dv, 0.38);
        let segs = 8usize;
        for k in 0..segs {
            let a0 = TAU * k as f64 / segs as f64;
            let a1 = TAU * (k + 1) as f64 / segs as f64;
            let p0 = f.at(uc + 0.34 * a0.cos(), vc + dv, 0.38 + 0.34 * a0.sin());
            let p1 = f.at(uc + 0.34 * a1.cos(), vc + dv, 0.38 + 0.34 * a1.sin());
            truss_member(&mut b.wood, p0, p1, 0.032, 0.035, p.walnut);
            if k % 2 == 0 {
                truss_member(&mut b.wood, rim_c, p0, 0.022, 0.022, p.walnut);
            }
        }
    }
    // Colorful floral bouquet clusters in galvanized buckets atop cart
    let blooms = [srgb_hex(0xc84256), srgb_hex(0xe2b640), srgb_hex(0x4c8248), srgb_hex(0x8a5ca8)];
    for (bi, &bc) in blooms.iter().enumerate() {
        let bu = uc - 0.54 + bi as f64 * 0.36;
        let ctr = f.at(bu, vc, 0.86);
        let pot = [[0.09, ctr[1]], [0.12, ctr[1] + 0.22], [0.16, ctr[1] + 0.34], [0.0, ctr[1] + 0.42]];
        smooth_lathe(&mut b.tile, ctr[0], ctr[2], &pot, 6, bc);
    }
}

/// 7. Twin parallel rows of large frosted milk-glass spherical & bell pendants under every covered
/// mezzanine bridge, central crossing & cross-passage (`sheet_05` `09`, `sheet_07` `25`, `26`, `27`).
fn build_milk_glass_pendants(b: &mut Buckets, f: &Frame, p: &Palette) {
    let mut spots: Vec<(f64, f64, f64)> = Vec::new();
    // Covered Great Nave bays: twin parallel rows at `v = -19.4` and `v = -23.6`, hanging from `4.92 m` down to `4.05 m`
    for i in 0..NAVE_BAYS {
        if is_covered_2f_bay(i) {
            let uc = bay_u0(i) + bay_pitch() * 0.5;
            spots.push((uc, -19.4, 4.02));
            spots.push((uc, -23.6, 4.02));
        }
    }
    // West & East cross-passage pendant pairs
    for &u in &[94.5, 105.5] {
        spots.push((u, -8.0, 4.06));
        spots.push((u, -34.0, 4.06));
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
        // Slim dark gunmetal suspension rod + polished brass fitter canopy
        smooth_tube(&mut b.steel, f.at(u, v, y_globe + 0.22), f.at(u, v, Y_CEIL_1F), 0.016, 6, p.gate_gunmetal, false);
        let col_top = f.at(u, v, y_globe + 0.20);
        let fitter = [[0.095, col_top[1]], [0.062, col_top[1] + 0.08], [0.022, col_top[1] + 0.13]];
        smooth_lathe(&mut b.brass, col_top[0], col_top[2], &fitter, 8, p.brass);
        // Smooth-shaded frosted milk-glass dome pendant (`#FFF6E8` luminous core / `#E2A88F` warm surround)
        smooth_milk_dome(&mut b.pendant, f.at(u, v, y_globe), 0.25, 0.23, 8, 5, p.milk_glass_core, p.milk_glass_surround);
    }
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
        (b.floor_marble, true, false, plain_material(0.22, 0.0, "facade-masonry")),
        (b.brick, true, false, plain_material(0.34, 0.0, "facade-masonry")),
        (b.plaster, true, false, plain_material(0.76, 0.0, "facade-masonry")),
        (b.steel, true, false, plain_material(0.44, 0.80, "painted-metal")),
        (b.brass, true, false, plain_material(0.24, 0.90, "facade-metal")),
        (b.wood, true, false, plain_material(0.40, 0.0, "facade-masonry")),
        (b.tile, true, false, plain_material(0.16, 0.0, "facade-masonry")),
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
            0.26, // seal_sun: vibrant real engine sun shafts streaming through vaulted skylight
            0.42, // seal_sky: cool sunlit hall fill
            [0.62, 0.52, 0.40],
            0.27,
            0.0014,
        ),
        (
            "ferry_building_nave_center",
            cu0,
            cu1,
            v_east_back,
            -0.5,
            0.32, // seal_sun: slightly shadier under central 2F crossing so ~2700K pendants read richly
            0.48, // seal_sky
            [0.64, 0.52, 0.38],
            0.25,
            0.0016,
        ),
        (
            "ferry_building_nave_south",
            cu1,
            NAVE_U1,
            V_EAST_BACK,
            V_WEST_BACK,
            0.26,
            0.42,
            [0.62, 0.52, 0.40],
            0.27,
            0.0014,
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
            depth_haze_rgb: [0.66, 0.61, 0.54],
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

/// 30 warm `~2700K` Great Nave practical `LandmarkLight`s (`covered_road: true`, routed via
/// `record_ferry_lighting` -> `all_landmark_interior_lights` -> `models.rs:476` -> `lt_interior_shop`).
///
/// NOTE: `sky_lights.wgsl:456` (`if (lt_props_tile(l.pos)) { return; }`) discards `covered_road: false`
/// `set.lights` inside resident props tiles (including the Ferry Building), so ALL 30 nave practicals
/// MUST use `covered_road = true` to bypass `lt_props_tile`. In daytime sun (~80k lux) `lt_interior_shop`
/// adds only subtle authentic warmth inside shaded arches/bridges; at evening (`interior3`, 20:00) all
/// 30 wide-lobe `1550–1950 cd` (`range 18.5–21.0 m`) practicals illuminate the entire 200 m Great Nave,
/// artisan stall counters, glazed cream Roman brick piers, and 2F mosaic (`sheet_10` `42`, `30 <= 32`).
pub fn interior_day_lights(base_y: f64) -> Vec<LandmarkLight> {
    if !crate::features::ferry_interior() {
        return Vec::new();
    }
    let f = Frame::compute(base_y);
    let warm_2700k = unit_luminance(0xffc77e);
    let angle = 98.0_f64.to_radians();

    let placements: [(f64, f64, f64, f64, f64); 30] = [
        // 4 Central crossing & east cross-passage covered mezzanine pendants (`u = 90..111`)
        (90.0, -20.0, 3.90, 1680.0, 19.2),
        (100.4, -23.0, 3.90, 1860.0, 20.0),
        (110.8, -20.0, 3.90, 1680.0, 19.2),
        (100.4, -34.0, 3.94, 1620.0, 19.0),
        // 2 North & South 2F mezzanine bridge soffit pendants
        (45.1, -21.5, 3.90, 1680.0, 19.2),
        (155.7, -21.5, 3.90, 1680.0, 19.2),
        // 6 Staggered West artisan stall arch-soffit washes (`v = -16.1`, North & South light wells)
        (18.0, -16.1, 3.55, 1580.0, 18.5),
        (36.0, -16.1, 3.55, 1720.0, 19.0),
        (58.0, -16.1, 3.55, 1820.0, 19.5),
        (76.0, -16.1, 3.55, 1780.0, 19.5),
        (128.0, -16.1, 3.55, 1820.0, 19.5),
        (164.0, -16.1, 3.55, 1680.0, 19.0),
        // 6 Staggered East artisan stall arch-soffit washes (`v = -26.9`, North & South light wells)
        (26.0, -26.9, 3.55, 1640.0, 18.8),
        (50.0, -26.9, 3.55, 1780.0, 19.5),
        (70.0, -26.9, 3.55, 1820.0, 19.5),
        (136.0, -26.9, 3.55, 1820.0, 19.5),
        (152.0, -26.9, 3.55, 1720.0, 19.0),
        (178.0, -26.9, 3.55, 1580.0, 18.5),
        // 10 Continuous ~16 m Great Nave central concourse warm practicals (rich evening glow!)
        (12.0, -21.5, 4.10, 1650.0, 19.5),
        (26.0, -21.5, 4.35, 1860.0, 20.5),
        (42.0, -21.5, 4.15, 1820.0, 20.0),
        (58.0, -21.5, 4.35, 1950.0, 21.0),
        (74.0, -21.5, 4.35, 1920.0, 20.8),
        (126.0, -21.5, 4.35, 1920.0, 20.8),
        (142.0, -21.5, 4.35, 1950.0, 21.0),
        (158.0, -21.5, 4.15, 1820.0, 20.0),
        (174.0, -21.5, 4.35, 1860.0, 20.5),
        (188.0, -21.5, 4.10, 1650.0, 19.5),
        // 2F Historic Grand Nave & California Great Seal medallion practical
        (100.4, -21.5, 10.2, 1880.0, 21.0),
        // West entrance lobby & twin grand marble staircase pendant practical
        (100.4, -7.5, 3.96, 1680.0, 19.5),
    ];

    placements
        .into_iter()
        .map(|(u, v, y, cd, range)| {
            let mut l = light(f.at(u, v, y), f.at(u, v, Y_FLOOR_1F), warm_2700k, cd, range, angle, 0.50);
            l.covered_road = true;
            l
        })
        .collect()
}

/// Dusk/night `set.lights` hook (empty because `sky_lights.wgsl:456` `lt_props_tile` discards
/// non-`covered_road` `lt_lamps` inside resident props tiles; all 30 nave practicals run via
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
        assert!(total_tris > 10_000 && total_tris < MAX_TRIANGLES, "interior triangles {total_tris} outside (10k, {MAX_TRIANGLES})");

        // Verify calibrated PBR roughness & metalness tags (`Docs/ASSET-PBR-UV-SHADERS.md`)
        let steel = structs.iter().find(|s| s.name == STEEL).expect("steel bucket");
        assert!((steel.material.roughness - 0.44).abs() < 1e-6 && (steel.material.metalness - 0.80).abs() < 1e-6);
        let brass = structs.iter().find(|s| s.name == BRASS).expect("brass bucket");
        assert!((brass.material.roughness - 0.24).abs() < 1e-6 && (brass.material.metalness - 0.90).abs() < 1e-6);
        let brick = structs.iter().find(|s| s.name == BRICK).expect("brick bucket");
        assert!((brick.material.roughness - 0.34).abs() < 1e-6);
        let marble = structs.iter().find(|s| s.name == FLOOR_MARBLE).expect("floor-marble bucket");
        assert!((marble.material.roughness - 0.22).abs() < 1e-6);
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

        // Verify <= 32 practical warm lights, all `covered_road: true` (bypassing `lt_props_tile`)
        // and all strictly inside the Great Nave interior volumes!
        let total_lights = day_l.len() + night_l.len();
        assert!(total_lights <= MAX_LIGHTS && total_lights >= 24, "light count {total_lights} out of range");
        assert!(day_l.iter().all(|l| l.covered_road));
        assert!(night_l.is_empty(), "all nave practicals route via covered_road lt_interior_shop");
        let units_per_cd = eo_sky::night::lamp_units_per_lux();
        for l in day_l.iter().chain(night_l.iter()) {
            assert!(vols.iter().any(|v| v.contains_world(l.pos)), "light outside nave volumes: {:?}", l.pos);
            assert!(l.range_m >= 18.0 && l.range_m <= 21.5, "unexpected range {}", l.range_m);
            let cd = f64::from(l.intensity) / units_per_cd;
            assert!((1549.0..=1951.0).contains(&cd), "unexpected candela {cd:.1}");
            assert!(l.colour_linear[0] > l.colour_linear[2], "expected warm ~2700K tint, got {:?}", l.colour_linear);
        }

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
                if (2.90..=4.26).contains(&rel_y) {
                    assert!(
                        !((lu - 100.4).abs() < 2.90 && (lv - (-27.0)).abs() < 0.60),
                        "structure {} overlaps 4K ferryDeparturesSign-v1.glb at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
                        s.name
                    );
                }

                // 3. All 16 `ferryMarketStall-v1.glb` counter alcoves (`3.9 m W x 1.45 m D`, `y = 0.08..2.65 m`) must stay clear
                if (0.08..=2.65).contains(&rel_y) {
                    for &(bi, is_w, bu, bv) in &glb_alcoves {
                        assert!(
                            !((lu - bu).abs() < 1.95 && (lv - bv).abs() < 0.725),
                            "structure {} overlaps 4K ferryMarketStall-v1.glb alcove ({} bay {bi}) at u={lu:.2}, v={lv:.2}, y={rel_y:.2}",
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
            }
        }
    }
}
