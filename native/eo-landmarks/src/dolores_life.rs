//! Mission Dolores Park lived-in park life: terrain-conforming woven picnic
//! blankets, compact pop-up sun-shade tents, grounded backpacks, canvas totes,
//! folded jackets, coolers, water bottles, and commuter bicycles.
//!
//! Every horizontal coordinate is stored in the city's 1:1 surveyed projection
//! (`x` east, `z` south, metres from 37.778 N, 122.4194 W) and scaled onto the
//! runtime ground plan via `eo_data::groundscale::plan`, matching
//! `dolores_park.rs`. Vertical and prop dimensions remain true 1:1 metres.
//!
//! Every picnic blanket is emitted as an opaque `ObjectKind::Landmark` mesh
//! draped directly over `ground(x, z)` with a tucked ground-hugging hem skirt
//! so `eo-render`'s `lawn_blades.rs` automatically suppresses 3D grass blades
//! poking through the cloth while allowing lush blades to frame the edges.
//!
//! Kill switch: `--no-dolores-life` disables all park-life static props (and
//! the paired rigged park visitors in `eo-app`), cleanly restoring prior output.

use crate::data::Material;
use crate::geometry::{MeshArrays, Rgb, V3, shade, srgb_hex};
use crate::set::{Structure, plain_material};
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Command-line kill switch (`eo-app --no-dolores-life`) restoring prior output.
pub const SWITCH: &str = "--no-dolores-life";

// 0 = read CLI args, 1 = forced off, 2 = forced on (for deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

pub fn set_enabled(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn clear_override() {
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether Mission Dolores Park life props & visitors are enabled
/// (`--no-dolores-life` turns them off).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| !std::env::args().any(|a| a == SWITCH))
        }
    }
}

/// Result of building Mission Dolores Park's lived-in picnic blankets and props.
#[derive(Clone, Debug, Default)]
pub struct DoloresLife {
    pub structures: Vec<Structure>,
    pub triangles: usize,
}

/// Surveyed location and styling for one sunlit Mission Dolores Park picnic cluster.
/// Shared with `eo-app`'s `dolores_visitors` so rigged visitors sit and chat at
/// the exact draped blanket coordinates.
#[derive(Clone, Copy, Debug)]
pub struct BlanketSite {
    /// Surveyed 1:1 centre `(sx, sz)` metres (scaled via `eo_data::groundscale::plan`).
    pub raw: [f64; 2],
    /// Blanket long-axis yaw in radians (from +X toward +Z).
    pub yaw: f64,
    /// Half-width (along long axis) and half-depth (across short axis) in 1:1 metres.
    pub hw: f64,
    pub hd: f64,
    /// Woven fabric pattern & muted palette index (`0..=6`).
    pub style: u8,
    /// Companion pop-up sun-shade (`0` = none, `1` = charcoal/burnt-orange dome, `2` = compact terracotta dome).
    pub shade: u8,
    /// Companion commuter bicycles (`0` = none, `1` = two bicycles resting on grass nearby).
    pub bikes: u8,
    /// Deterministic prop-dressing seed.
    pub seed: u32,
}

/// 23 audited open-lawn sunlit picnic clusters across Mission Dolores Park.
///
/// Verified against all 6 camera sightlines, all 67 OSM walkways (`>= 8.9 m`
/// clearance), all 251 curated park trees/palms/shrubs (`>= 4.2 m` clearance),
/// Helen Diller Playground, sports courts, and camera near-planes (`>= 11.1 m`).
#[rustfmt::skip]
pub const BLANKET_SITES: &[BlanketSite] = &[
    // Zone A: South hillside foreground sunlit cluster (`dolores-hero-ne` x=45%, y=85%, behind `macro-detail`)
    BlanketSite { raw: [-680.5, 2164.5], yaw:  0.32, hw: 1.16, hd: 0.86, style: 0, shade: 0, bikes: 0, seed: 101 },

    // Zone B: Sweeping sunlit SW hillside bowl (`dolores-lawn-close` matching real May hillside picnic clusters)
    BlanketSite { raw: [-731.5, 2160.5], yaw: -0.45, hw: 1.18, hd: 0.88, style: 4, shade: 0, bikes: 0, seed: 201 },
    BlanketSite { raw: [-727.5, 2156.5], yaw:  0.62, hw: 1.24, hd: 0.92, style: 1, shade: 0, bikes: 0, seed: 202 },
    BlanketSite { raw: [-725.2, 2162.2], yaw:  0.18, hw: 1.26, hd: 0.94, style: 0, shade: 0, bikes: 0, seed: 203 },
    BlanketSite { raw: [-719.0, 2159.5], yaw: -0.28, hw: 1.18, hd: 0.88, style: 2, shade: 1, bikes: 0, seed: 204 },
    BlanketSite { raw: [-717.5, 2165.0], yaw:  0.54, hw: 1.12, hd: 0.84, style: 3, shade: 0, bikes: 0, seed: 205 },
    BlanketSite { raw: [-729.0, 2147.5], yaw: -0.18, hw: 1.24, hd: 0.92, style: 5, shade: 0, bikes: 1, seed: 206 },
    BlanketSite { raw: [-721.5, 2150.5], yaw:  0.41, hw: 1.20, hd: 0.90, style: 0, shade: 0, bikes: 0, seed: 207 },
    BlanketSite { raw: [-713.5, 2152.0], yaw: -0.52, hw: 1.16, hd: 0.86, style: 4, shade: 0, bikes: 0, seed: 208 },
    BlanketSite { raw: [-723.0, 2138.0], yaw:  0.24, hw: 1.18, hd: 0.88, style: 3, shade: 0, bikes: 0, seed: 209 },
    BlanketSite { raw: [-714.5, 2140.5], yaw: -0.35, hw: 1.18, hd: 0.88, style: 1, shade: 0, bikes: 0, seed: 210 },
    BlanketSite { raw: [-711.0, 2128.0], yaw:  0.12, hw: 1.10, hd: 0.82, style: 2, shade: 2, bikes: 0, seed: 211 },
    BlanketSite { raw: [-703.5, 2144.0], yaw:  0.68, hw: 1.16, hd: 0.86, style: 5, shade: 0, bikes: 0, seed: 212 },
    BlanketSite { raw: [-709.0, 2116.5], yaw: -0.22, hw: 1.14, hd: 0.86, style: 0, shade: 0, bikes: 0, seed: 213 },

    // Zone D: Clipped lower north lawn in front of Mission High School (`dolores-mission-high`)
    BlanketSite { raw: [-698.5, 1938.0], yaw:  0.25, hw: 1.18, hd: 0.84, style: 4, shade: 0, bikes: 0, seed: 301 },
    BlanketSite { raw: [-695.0, 1928.0], yaw: -0.18, hw: 1.08, hd: 0.78, style: 6, shade: 0, bikes: 0, seed: 302 },
    BlanketSite { raw: [-692.4, 1937.2], yaw:  0.42, hw: 1.06, hd: 0.74, style: 2, shade: 0, bikes: 0, seed: 303 },
    BlanketSite { raw: [-685.5, 1925.0], yaw: -0.34, hw: 1.14, hd: 0.84, style: 5, shade: 0, bikes: 0, seed: 304 },
    BlanketSite { raw: [-687.5, 1938.5], yaw:  0.74, hw: 1.02, hd: 0.68, style: 6, shade: 0, bikes: 0, seed: 305 },

    // Zone E: Mid-hill & central bowl lawns (background depth for `hero-ne`, `overview-sw`, `macro-detail`)
    BlanketSite { raw: [-677.0, 2088.0], yaw:  0.30, hw: 1.18, hd: 0.88, style: 1, shade: 0, bikes: 0, seed: 401 },
    BlanketSite { raw: [-666.0, 2082.0], yaw: -0.42, hw: 1.14, hd: 0.86, style: 3, shade: 0, bikes: 0, seed: 402 },
    BlanketSite { raw: [-695.0, 2065.0], yaw:  0.55, hw: 1.20, hd: 0.88, style: 0, shade: 0, bikes: 0, seed: 403 },
    BlanketSite { raw: [-668.0, 2048.0], yaw: -0.15, hw: 1.16, hd: 0.86, style: 2, shade: 0, bikes: 0, seed: 404 },
];

// ---------------------------------------------------------------------------
// Math, slope-frame & deterministic hash helpers
// ---------------------------------------------------------------------------

/// The plan the blankets' gear was laid out (and its clearance from the lounging
/// visitors verified, eo-app `dolores_visitors`) on: a tent's or bicycle's offset
/// from its blanket is a physical distance, so it keeps those metres at any plan.
pub const GEAR_LAYOUT_PLAN: f64 = 1.25;

/// A blanket's piece of gear `offset` (raw units as authored on `GEAR_LAYOUT_PLAN`)
/// from its site: the raw point whose `plan` stands that many physical metres away.
pub fn gear_raw(site: [f64; 2], offset: [f64; 2]) -> [f64; 2] {
    let k = GEAR_LAYOUT_PLAN / eo_data::groundscale::scale();
    [site[0] + offset[0] * k, site[1] + offset[1] * k]
}

#[inline]
fn plan(raw: [f64; 2]) -> [f64; 2] {
    eo_data::groundscale::plan(raw)
}

#[inline]
fn hash01(seed: u32, salt: u32) -> f64 {
    let mut x = seed.wrapping_mul(0x9e37_79b9).wrapping_add(salt.wrapping_mul(0x85eb_ca6b));
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f64) / (u32::MAX as f64)
}

#[inline]
fn lerp_rgb(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: V3) -> V3 {
    let l = dot3(a, a).sqrt();
    if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
}

/// Orthonormal terrain-tangent frame `(origin, right, up, fwd)` at world `(wx, wz)`
/// rotated by `yaw` (angle from +X toward +Z), so props sit flush on sloped hillsides
/// with zero uphill sinking or downhill floating.
#[derive(Clone, Copy)]
struct SlopeFrame {
    origin: V3,
    right: V3,
    up: V3,
    fwd: V3,
}

impl SlopeFrame {
    fn at(wx: f64, wz: f64, yaw: f64, lift: f64, ground: &dyn Fn(f64, f64) -> f64) -> Self {
        let eps = 0.35;
        let yc = ground(wx, wz);
        let dx = (ground(wx + eps, wz) - ground(wx - eps, wz)) / (2.0 * eps);
        let dz = (ground(wx, wz + eps) - ground(wx, wz - eps)) / (2.0 * eps);
        let up = norm3([-dx, 1.0, -dz]);
        let raw_right = [yaw.cos(), 0.0, yaw.sin()];
        // Project raw_right onto the terrain tangent plane.
        let r_proj = sub3(raw_right, scale3(up, dot3(raw_right, up)));
        let right = norm3(r_proj);
        // Right-handed: right x up = -fwd? Check: [1,0,0] x [0,1,0] = [0,0,1].
        let fwd = norm3(cross3(right, up));
        Self { origin: [wx, yc + lift, wz], right, up, fwd }
    }

    #[inline]
    fn pt(&self, lx: f64, ly: f64, lz: f64) -> V3 {
        [
            self.origin[0] + self.right[0] * lx + self.up[0] * ly + self.fwd[0] * lz,
            self.origin[1] + self.right[1] * lx + self.up[1] * ly + self.fwd[1] * lz,
            self.origin[2] + self.right[2] * lx + self.up[2] * ly + self.fwd[2] * lz,
        ]
    }
}

/// Emit an oriented box in a `SlopeFrame` (bottom at `y0`, top at `y1`,
/// half-extents `(hx, hz)`, optional top taper factor `top_scale`).
#[allow(clippy::too_many_arguments)]
fn sloped_box(
    m: &mut MeshArrays,
    f: &SlopeFrame,
    cx: f64,
    cz: f64,
    y0: f64,
    y1: f64,
    hx: f64,
    hz: f64,
    top_scale: f64,
    col: Rgb,
    top_col: Rgb,
    bottom: bool,
) {
    let b = [
        f.pt(cx - hx, y0, cz - hz),
        f.pt(cx + hx, y0, cz - hz),
        f.pt(cx + hx, y0, cz + hz),
        f.pt(cx - hx, y0, cz + hz),
    ];
    let (thx, thz) = (hx * top_scale, hz * top_scale);
    let t = [
        f.pt(cx - thx, y1, cz - thz),
        f.pt(cx + thx, y1, cz - thz),
        f.pt(cx + thx, y1, cz + thz),
        f.pt(cx - thx, y1, cz + thz),
    ];
    // Outward winding: b[0]->b[1]->b[2]->b[3] is CW from +Y in (+X,+Z) frame,
    // so side faces are (b[j], b[i], t[i], t[j]) for outward normals.
    for i in 0..4 {
        let j = (i + 1) % 4;
        let side_shade = match i {
            0 => 0.94,
            1 => 0.98,
            2 => 0.88,
            _ => 0.92,
        };
        m.quad(b[j], b[i], t[i], t[j], shade(col, side_shade));
    }
    // Top face (+up normal): t[0] -> t[3] -> t[2] -> t[1]
    m.quad(t[0], t[3], t[2], t[1], top_col);
    if bottom {
        m.quad(b[0], b[1], b[2], b[3], shade(col, 0.72));
    }
}

/// Emit a sloped multi-ring cylinder/frustum aligned to `SlopeFrame::up`
/// (profile slice of `(radius, y)` pairs).
fn sloped_lathe(
    m: &mut MeshArrays,
    f: &SlopeFrame,
    cx: f64,
    cz: f64,
    profile: &[(f64, f64)],
    sides: usize,
    col: Rgb,
    cap_top: bool,
) {
    if profile.len() < 2 || sides < 3 {
        return;
    }
    let ring = |r: f64, y: f64| -> Vec<V3> {
        (0..sides)
            .map(|k| {
                let a = TAU * (k as f64) / (sides as f64);
                f.pt(cx + a.cos() * r, y, cz + a.sin() * r)
            })
            .collect()
    };
    let mut prev = ring(profile[0].0, profile[0].1);
    for &(r, y) in &profile[1..] {
        let cur = ring(r, y);
        for k in 0..sides {
            let kn = (k + 1) % sides;
            let s = 0.90 + 0.12 * (TAU * k as f64 / sides as f64).cos();
            m.quad(prev[kn], prev[k], cur[k], cur[kn], shade(col, s));
        }
        prev = cur;
    }
    if cap_top {
        let top_y = profile.last().unwrap().1;
        let top_c = f.pt(cx, top_y, cz);
        let n = f.up;
        let ic = m.vertex(top_c, n, shade(col, 1.04));
        for k in 0..sides {
            let kn = (k + 1) % sides;
            let ia = m.vertex(prev[kn], n, col);
            let ib = m.vertex(prev[k], n, col);
            m.tri_idx(ic, ia, ib);
        }
    }
}

/// Emit a slender 3D round tube between arbitrary 3D world endpoints `p0` and `p1`.
fn tube(m: &mut MeshArrays, p0: V3, p1: V3, r: f64, sides: usize, col: Rgb) {
    let axis = sub3(p1, p0);
    let len = dot3(axis, axis).sqrt();
    if len < 1e-5 || sides < 3 {
        return;
    }
    let dir = scale3(axis, 1.0 / len);
    let ref_up = if dir[1].abs() > 0.92 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = norm3(cross3(dir, ref_up));
    let v = norm3(cross3(dir, u));
    let mk_ring = |c: V3| -> Vec<V3> {
        (0..sides)
            .map(|k| {
                let a = TAU * (k as f64) / (sides as f64);
                add3(c, add3(scale3(u, a.cos() * r), scale3(v, a.sin() * r)))
            })
            .collect()
    };
    let r0 = mk_ring(p0);
    let r1 = mk_ring(p1);
    for k in 0..sides {
        let kn = (k + 1) % sides;
        let s = 0.90 + 0.12 * (TAU * k as f64 / sides as f64).cos();
        m.quad(r0[k], r0[kn], r1[kn], r1[k], shade(col, s));
    }
}

/// Emit a 3D torus ring (bicycle tire or wheel rim) centred at `center` in plane spanned
/// by orthonormal axes `(ax_u, ax_v)` with normal `ax_n`.
#[allow(clippy::too_many_arguments)]
fn torus_ring(
    m: &mut MeshArrays,
    center: V3,
    ax_u: V3,
    ax_v: V3,
    ax_n: V3,
    major_r: f64,
    minor_r: f64,
    major_segs: usize,
    minor_segs: usize,
    col: Rgb,
) {
    let mut rings: Vec<Vec<V3>> = Vec::with_capacity(major_segs);
    for i in 0..major_segs {
        let phi = TAU * (i as f64) / (major_segs as f64);
        let radial = add3(scale3(ax_u, phi.cos()), scale3(ax_v, phi.sin()));
        let rc = add3(center, scale3(radial, major_r));
        let mut ring = Vec::with_capacity(minor_segs);
        for j in 0..minor_segs {
            let th = TAU * (j as f64) / (minor_segs as f64);
            let off = add3(scale3(radial, th.cos() * minor_r), scale3(ax_n, th.sin() * minor_r));
            ring.push(add3(rc, off));
        }
        rings.push(ring);
    }
    for i in 0..major_segs {
        let inx = (i + 1) % major_segs;
        for j in 0..minor_segs {
            let jnx = (j + 1) % minor_segs;
            let s = 0.88 + 0.14 * (TAU * j as f64 / minor_segs as f64).sin();
            m.quad(rings[i][j], rings[inx][j], rings[inx][jnx], rings[i][jnx], shade(col, s));
        }
    }
}

// ---------------------------------------------------------------------------
// Part 1: Terrain-Conforming Woven Picnic Blankets
// ---------------------------------------------------------------------------

/// Authentic desaturated San Francisco woven cotton/wool plaid, tartan, serape,
/// and striped towel patterns evaluated in local cloth UV `(u, v) in [0, 1]^2`.
fn woven_blanket_color(style: u8, u: f64, v: f64, seed: u32) -> Rgb {
    // Soft woven fringe / stitched hem border near u=0 or u=1
    let hem_u = u < 0.055 || u > 0.945;
    let hem_v = v < 0.045 || v > 0.955;

    let base = match style % 7 {
        0 => {
            // Coastal Navy & Warm Cream Plaid
            let navy = srgb_hex(0x2b3d52);
            let slate = srgb_hex(0x4c6278);
            let cream = srgb_hex(0xd4cec0);
            let rust = srgb_hex(0x84473a);
            let su = ((u * 5.0).fract() - 0.5).abs();
            let sv = ((v * 4.0).fract() - 0.5).abs();
            let band_u = su < 0.14;
            let band_v = sv < 0.15;
            let accent = (su - 0.32).abs() < 0.04 || (sv - 0.34).abs() < 0.04;
            if hem_u {
                lerp_rgb(cream, navy, 0.25)
            } else if accent {
                lerp_rgb(navy, rust, 0.65)
            } else if band_u && band_v {
                cream
            } else if band_u || band_v {
                lerp_rgb(slate, cream, 0.55)
            } else {
                navy
            }
        }
        1 => {
            // Burgundy, Ochre & Oatmeal Tartan
            let wine = srgb_hex(0x6d3030);
            let ochre = srgb_hex(0xb58d50);
            let oat = srgb_hex(0xcfc6b6);
            let charcoal = srgb_hex(0x3a4048);
            let su = ((u * 4.5).fract() - 0.5).abs();
            let sv = ((v * 3.5).fract() - 0.5).abs();
            if hem_u {
                oat
            } else if su < 0.09 || sv < 0.10 {
                lerp_rgb(wine, ochre, 0.72)
            } else if (su - 0.28).abs() < 0.09 && (sv - 0.28).abs() < 0.09 {
                charcoal
            } else if (su - 0.28).abs() < 0.09 || (sv - 0.28).abs() < 0.09 {
                lerp_rgb(wine, oat, 0.48)
            } else {
                wine
            }
        }
        2 => {
            // Eucalyptus Sage, Charcoal & Linen Woven Stripe
            let sage = srgb_hex(0x526556);
            let charcoal = srgb_hex(0x3a4042);
            let linen = srgb_hex(0xd5d0c3);
            let band = ((u * 7.0).floor() as i32).rem_euclid(4);
            let c = match band {
                0 => sage,
                1 => linen,
                2 => lerp_rgb(sage, charcoal, 0.55),
                _ => lerp_rgb(linen, sage, 0.30),
            };
            if hem_v { lerp_rgb(c, charcoal, 0.32) } else { c }
        }
        3 => {
            // Terracotta, Warm Sand & Faded Indigo Mexican Blanket
            let terra = srgb_hex(0x9a523e);
            let sand = srgb_hex(0xd1c3ad);
            let indigo = srgb_hex(0x344658);
            let gold = srgb_hex(0xa8874b);
            let stripe = (u * 9.0).fract();
            let c = if stripe < 0.34 {
                terra
            } else if stripe < 0.52 {
                sand
            } else if stripe < 0.72 {
                indigo
            } else if stripe < 0.84 {
                gold
            } else {
                sand
            };
            let cross = ((v * 8.0).fract() - 0.5).abs() < 0.08;
            if cross { lerp_rgb(c, sand, 0.28) } else { c }
        }
        4 => {
            // Washed Chambray Blue & Natural Cotton Check
            let chambray = srgb_hex(0x546c83);
            let deep = srgb_hex(0x3b4f62);
            let cotton = srgb_hex(0xd7d3c8);
            let iu = ((u * 8.0).floor() as i32) & 1;
            let iv = ((v * 6.0).floor() as i32) & 1;
            if hem_u || hem_v {
                lerp_rgb(cotton, chambray, 0.28)
            } else if iu == 0 && iv == 0 {
                cotton
            } else if iu == 1 && iv == 1 {
                deep
            } else {
                chambray
            }
        }
        5 => {
            // Ochre Gold, Pine Green & Cream Wool Throw
            let ochre = srgb_hex(0xa48347);
            let pine = srgb_hex(0x354c3c);
            let cream = srgb_hex(0xd5cfc0);
            let su = ((u * 4.0).fract() - 0.5).abs();
            let sv = ((v * 3.0).fract() - 0.5).abs();
            if hem_u {
                cream
            } else if su < 0.13 && sv < 0.14 {
                ochre
            } else if su < 0.13 || sv < 0.14 {
                lerp_rgb(pine, cream, 0.52)
            } else {
                pine
            }
        }
        _ => {
            // Sun-Faded Coral, Slate & Cream Striped Beach Towel (Mission High lower lawn)
            let coral = srgb_hex(0xa35c53);
            let cream = srgb_hex(0xd6d2c7);
            let slate = srgb_hex(0x5a6e7e);
            let stripe = (v * 6.0).fract();
            if hem_u {
                cream
            } else if stripe < 0.42 {
                coral
            } else if stripe < 0.72 {
                cream
            } else {
                slate
            }
        }
    };

    // Subtle fabric thread/warp-weft organic tonal variation (~±4%)
    let iu = (u * 31.0).round() as u32;
    let iv = (v * 23.0).round() as u32;
    let weave = 0.96 + 0.08 * hash01(seed ^ (iu.wrapping_mul(73)), iv.wrapping_mul(131));
    shade(base, weave)
}

/// Drape one subdivided woven picnic blanket directly onto `ground(x, z)` with
/// organic ripples, subtle upturned corner variation, rolled ground-hugging hem
/// skirt (zero floating edges!), and a dark soft contact shadow rim beneath.
fn emit_picnic_blanket(mesh: &mut MeshArrays, site: &BlanketSite, ground: &dyn Fn(f64, f64) -> f64) {
    let c = plan(site.raw);
    let (cy, sy) = (site.yaw.cos(), site.yaw.sin());
    let local_xz = |lx: f64, lz: f64| -> [f64; 2] {
        [c[0] + lx * cy - lz * sy, c[1] + lx * sy + lz * cy]
    };

    const NU: usize = 16;
    const NV: usize = 12;
    let phase1 = hash01(site.seed, 11) * TAU;
    let phase2 = hash01(site.seed, 17) * TAU;
    let curl_corner = (site.seed % 4) as usize;

    // 1. Sample 17 x 13 draped terrain vertices with organic cloth ripples
    let mut pos = vec![vec![[0.0_f64; 3]; NU + 1]; NV + 1];
    let mut col = vec![vec![[0.0_f64; 3]; NU + 1]; NV + 1];

    for j in 0..=NV {
        let v = j as f64 / NV as f64;
        let dv = v * 2.0 - 1.0; // -1..1
        for i in 0..=NU {
            let u = i as f64 / NU as f64;
            let du = u * 2.0 - 1.0; // -1..1

            // Slight organic cloth edge waviness (±2.5 cm) so rectangles never look CAD-stiff
            let edge_wobble_x = 0.024 * (v * PI * 3.0 + phase1).sin() * du.abs();
            let edge_wobble_z = 0.022 * (u * PI * 3.0 + phase2).cos() * dv.abs();
            let lx = du * site.hw + edge_wobble_x;
            let lz = dv * site.hd + edge_wobble_z;
            let p = local_xz(lx, lz);
            let gy = ground(p[0], p[1]);

            // Organic cloth ripples + slight sit-indentation + gentle upturned corner
            let r2 = (du * du + dv * dv).min(1.5);
            let ripple = 0.0085 * (du * 5.2 + dv * 3.1 + phase1).sin()
                + 0.0055 * (du * 2.7 - dv * 6.4 + phase2).cos();
            let sit_dip = -0.008 * (-r2 * 3.0).exp();

            // Corner curl on one organic corner
            let corner_hit = match curl_corner {
                0 => (u < 0.22 && v < 0.22).then_some((1.0 - u / 0.22) * (1.0 - v / 0.22)),
                1 => (u > 0.78 && v < 0.22).then_some(((u - 0.78) / 0.22) * (1.0 - v / 0.22)),
                2 => (u > 0.78 && v > 0.78).then_some(((u - 0.78) / 0.22) * ((v - 0.78) / 0.22)),
                _ => (u < 0.22 && v > 0.78).then_some((1.0 - u / 0.22) * ((v - 0.78) / 0.22)),
            }
            .unwrap_or(0.0);
            let curl_lift = 0.018 * corner_hit * corner_hit;

            // Perimeter gently presses down toward the grass blades (soft edge seating)
            let edge_dist = du.abs().max(dv.abs());
            let edge_drop = if edge_dist > 0.88 {
                ((edge_dist - 0.88) / 0.12) * 0.012
            } else {
                0.0
            };

            let cloth_y = gy + 0.042 + ripple + sit_dip + curl_lift - edge_drop;
            pos[j][i] = [p[0], cloth_y, p[1]];

            // Subtle AO darkening inside ripple troughs and near the pressed perimeter hem
            let fold_ao = (0.94 + ripple * 4.5 - edge_drop * 6.5).clamp(0.82, 1.05);
            col[j][i] = shade(woven_blanket_color(site.style, u, v, site.seed), fold_ao);
        }
    }

    // 2. Compute smooth per-vertex cloth normals from neighboring draped grid points
    let mut vid = vec![vec![0u32; NU + 1]; NV + 1];
    for j in 0..=NV {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(NV);
        for i in 0..=NU {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(NU);
            let du = sub3(pos[j][ip], pos[j][im]);
            let dv = sub3(pos[jp][i], pos[jm][i]);
            let mut n = norm3(cross3(dv, du));
            if n[1] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            vid[j][i] = mesh.vertex(pos[j][i], n, col[j][i]);
        }
    }

    // Emit top cloth surface triangles (upward winding)
    for j in 0..NV {
        for i in 0..NU {
            let a = vid[j][i];
            let b = vid[j][i + 1];
            let c_idx = vid[j + 1][i + 1];
            let d = vid[j + 1][i];
            // Check winding against +Y
            let e1 = sub3(pos[j + 1][i], pos[j][i]);
            let e2 = sub3(pos[j][i + 1], pos[j][i]);
            if cross3(e1, e2)[1] >= 0.0 {
                mesh.tri_idx(a, d, c_idx);
                mesh.tri_idx(a, c_idx, b);
            } else {
                mesh.tri_idx(a, b, c_idx);
                mesh.tri_idx(a, c_idx, d);
            }
        }
    }

    // 3. Tucked ground-hugging cloth hem skirt + soft dark grass-contact shadow rim
    // Walks the perimeter CCW so the blanket never reveals an air gap on steep slopes.
    let mut ring_top: Vec<(V3, Rgb)> = Vec::with_capacity(2 * (NU + NV));
    for i in 0..NU {
        ring_top.push((pos[0][i], col[0][i]));
    }
    for j in 0..NV {
        ring_top.push((pos[j][NU], col[j][NU]));
    }
    for i in (1..=NU).rev() {
        ring_top.push((pos[NV][i], col[NV][i]));
    }
    for j in (1..=NV).rev() {
        ring_top.push((pos[j][0], col[j][0]));
    }

    let shadow_col = srgb_hex(0x2d3f22); // subtle soft shaded turf rim kissing blanket edges
    let n_ring = ring_top.len();
    for k in 0..n_ring {
        let (pa, ca) = ring_top[k];
        let (pb, cb) = ring_top[(k + 1) % n_ring];
        let ga = ground(pa[0], pa[2]);
        let gb = ground(pb[0], pb[2]);
        // Vertical tucked cloth hem plunging slightly below ground so slope curvature never shows a gap
        let hem_a = [pa[0], ga - 0.025, pa[2]];
        let hem_b = [pb[0], gb - 0.025, pb[2]];
        let hem_col = shade(lerp_rgb(ca, cb, 0.5), 0.70);
        mesh.quad(pa, pb, hem_b, hem_a, hem_col);

        // Narrow 4.5 cm soft ground-contact turf shadow rim under cloth edge
        let dir_a = norm3([pa[0] - c[0], 0.0, pa[2] - c[1]]);
        let dir_b = norm3([pb[0] - c[0], 0.0, pb[2] - c[1]]);
        let oa = [pa[0] + dir_a[0] * 0.045, 0.0, pa[2] + dir_a[2] * 0.045];
        let ob = [pb[0] + dir_b[0] * 0.045, 0.0, pb[2] + dir_b[2] * 0.045];
        let sa = [oa[0], ground(oa[0], oa[2]) + 0.008, oa[2]];
        let sb = [ob[0], ground(ob[0], ob[2]) + 0.008, ob[2]];
        let ia = [pa[0], ga + 0.014, pa[2]];
        let ib = [pb[0], gb + 0.014, pb[2]];
        let e1 = sub3(sb, ia);
        let e2 = sub3(sa, ia);
        if cross3(e1, e2)[1] >= 0.0 {
            mesh.quad_n(ia, ib, sb, sa, shadow_col, [0.0, 1.0, 0.0]);
        } else {
            mesh.quad_n(ia, sa, sb, ib, shadow_col, [0.0, 1.0, 0.0]);
        }
    }
}

// ---------------------------------------------------------------------------
// Part 2: Compact Half-Dome Pop-Up Park Sun-Shade Tents
// ---------------------------------------------------------------------------

/// Emit an open-front arched half-dome park sun-shade tent conforming directly
/// to the sloped hillside (matching real Dolores Park beach/park shades).
/// `variant == 1`: charcoal-slate canopy with burnt-orange arch trim (`02-may-2025.jpg`).
/// `variant == 2`: compact sun-faded terracotta/coral shade with warm sand trim.
fn emit_sun_shade_tent(
    tents: &mut MeshArrays,
    metal: &mut MeshArrays,
    raw_pos: [f64; 2],
    yaw: f64,
    variant: u8,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let c = plan(raw_pos);
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let local_xz = |lx: f64, lz: f64| -> [f64; 2] {
        [c[0] + lx * cy - lz * sy, c[1] + lx * sy + lz * cy]
    };

    let (hw, hd, peak_h, shell_col, trim_col, floor_col) = if variant == 1 {
        (
            1.04_f64,
            0.70_f64,
            1.16_f64,
            srgb_hex(0x52575e), // weathered matte charcoal-slate ripstop nylon
            srgb_hex(0xc96b2e), // signature warm burnt-orange arch pole sleeve & trim
            srgb_hex(0x3a3e44), // dark charcoal groundsheet apron
        )
    } else {
        (
            0.80_f64,
            0.58_f64,
            0.96_f64,
            srgb_hex(0xb3553b), // sun-faded burnt coral/terracotta dome
            srgb_hex(0xc4bbb0), // warm stone-sand trim
            srgb_hex(0x45413d),
        )
    };
    let inner_col = shade(shell_col, 0.34); // deeply shaded tent interior
    let pole_col = srgb_hex(0x282b2f);

    // 1. Curved open-front half-dome canopy shell (14 arches around back x 8 vertical rings)
    // Open front faces local +Z; closed rounded back spans theta in [0..PI] (local -Z..0..+X/-X).
    // Local u along arch angle in [-PI/2 .. +PI/2] (left to right), v from front arch (0) to back base (1).
    const NA: usize = 14;
    const NB: usize = 7;

    let dome_pt = |a_idx: usize, b_idx: usize, inset: f64| -> V3 {
        let u = a_idx as f64 / NA as f64; // 0..1 across left->top->right arch
        let v = b_idx as f64 / NB as f64; // 0 = front arch opening, 1 = rear ground edge
        let alpha = u * PI; // 0 (right base) -> PI/2 (crown) -> PI (left base)
        let arch_r = (1.0 - inset).max(0.1);
        // Depth back from front opening (-Z is back of shade)
        let cos_b = (v * PI * 0.5).cos();
        let sin_b = (v * PI * 0.5).sin();
        let lx = alpha.cos() * hw * arch_r * (0.25 + 0.75 * cos_b.powf(0.55));
        // Rear curves smoothly down to the ground at lz = -hd * 1.35
        let lz = -sin_b * hd * (1.28 - 0.12 * alpha.sin());
        let h_arch = alpha.sin().powf(0.82) * peak_h * cos_b.powf(0.75) * arch_r;
        let p = local_xz(lx, lz);
        let gy = ground(p[0], p[1]);
        // At base edge (u==0, u==1, or v==1), bury slightly below terrain so zero gap on slopes
        let y = if a_idx == 0 || a_idx == NA || b_idx == NB {
            gy - 0.06
        } else {
            gy + 0.03 + h_arch
        };
        [p[0], y, p[1]]
    };

    let mut outer = vec![vec![[0.0; 3]; NA + 1]; NB + 1];
    let mut inner = vec![vec![[0.0; 3]; NA + 1]; NB + 1];
    for j in 0..=NB {
        for i in 0..=NA {
            outer[j][i] = dome_pt(i, j, 0.0);
            inner[j][i] = dome_pt(i, j, 0.03);
        }
    }

    for j in 0..NB {
        let is_front_trim = j == 0 || (variant == 1 && j == 1);
        let v_frac = (j as f64 + 0.5) / NB as f64;
        for i in 0..NA {
            let p00 = outer[j][i];
            let p10 = outer[j][i + 1];
            let p11 = outer[j + 1][i + 1];
            let p01 = outer[j + 1][i];
            // Subtle sunlit crown to grounded-base shading gradient
            let base_s = 0.88 + 0.16 * ((i as f64 + 0.5) / NA as f64 * PI).sin() * (1.0 - 0.30 * v_frac);
            let col = if is_front_trim {
                shade(trim_col, if j == 0 { 1.04 } else { 0.96 })
            } else {
                shade(shell_col, base_s)
            };
            tents.quad(p00, p10, p11, p01, col);
            // Dark recessed interior wall visible inside the open mouth of the tent
            let q00 = inner[j][i];
            let q10 = inner[j][i + 1];
            let q11 = inner[j + 1][i + 1];
            let q01 = inner[j + 1][i];
            tents.quad(q00, q01, q11, q10, shade(inner_col, 0.75 + 0.30 * (1.0 - v_frac)));
        }
    }

    // 2. Slender curved fiberglass front arch pole + rear spine pole
    for i in 0..NA {
        tube(metal, outer[0][i], outer[0][i + 1], 0.016, 5, pole_col);
    }
    let mid_a = NA / 2;
    for j in 0..NB {
        tube(metal, outer[j][mid_a], outer[j + 1][mid_a], 0.013, 5, pole_col);
    }

    // 3. Terrain-conforming dark groundsheet floor + front apron extending 0.65 m forward
    const NFU: usize = 6;
    const NFV: usize = 6;
    let mut fgrid = vec![vec![[0.0; 3]; NFU + 1]; NFV + 1];
    for j in 0..=NFV {
        let vf = j as f64 / NFV as f64;
        let lz = -hd * 1.15 + vf * (hd * 1.15 + 0.68);
        let half_w = hw * if lz < 0.0 { (1.0 - (lz / (-hd * 1.25)).powi(2)).max(0.15).sqrt() } else { 0.94 };
        for i in 0..=NFU {
            let uf = (i as f64 / NFU as f64) * 2.0 - 1.0;
            let p = local_xz(uf * half_w, lz);
            fgrid[j][i] = [p[0], ground(p[0], p[1]) + 0.036, p[1]];
        }
    }
    for j in 0..NFV {
        for i in 0..NFU {
            let a = fgrid[j][i];
            let b = fgrid[j][i + 1];
            let c_p = fgrid[j + 1][i + 1];
            let d = fgrid[j + 1][i];
            let shade_k = if j < 3 { 0.55 } else { 0.92 }; // dark inside tent, sunlit apron outside
            let col = shade(floor_col, shade_k);
            if cross3(sub3(d, a), sub3(b, a))[1] >= 0.0 {
                tents.quad_n(a, d, c_p, b, col, [0.0, 1.0, 0.0]);
            } else {
                tents.quad_n(a, b, c_p, d, col, [0.0, 1.0, 0.0]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Part 3: Grounded Backpacks, Totes, Coolers, Folded Jackets, Thermoses, Hats
// ---------------------------------------------------------------------------

/// Emit a relaxed soft-beveled daypack/backpack lying low on its back on a blanket
/// or grass (`~0.35 m` long x `0.25 m` wide x `0.15 m` tall — zero tall vertical tombstones!).
fn emit_backpack(gear: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64, col: Rgb, accent: Rgb) {
    // Low pillowy multi-tier body lying flat on the blanket/slope
    sloped_box(gear, f, lx, lz, 0.0, 0.065, 0.175, 0.125, 0.94, shade(col, 0.78), shade(col, 0.92), false);
    sloped_box(gear, f, lx, lz - 0.005, 0.065, 0.128, 0.162, 0.114, 0.76, col, shade(col, 1.04), false);
    sloped_box(gear, f, lx, lz - 0.010, 0.128, 0.152, 0.118, 0.080, 0.58, shade(col, 1.02), shade(col, 1.06), false);
    // Low zippered front pocket mound near the lower half of the lying pack
    sloped_box(gear, f, lx + 0.065, lz, 0.085, 0.145, 0.075, 0.090, 0.72, accent, shade(accent, 1.06), false);
    // Soft relaxed straps splayed flat onto the cloth beside the pack
    for sz in [-0.072_f64, 0.072] {
        sloped_box(gear, f, lx - 0.18, lz + sz, 0.0, 0.016, 0.055, 0.022, 0.90, shade(col, 0.68), shade(col, 0.72), false);
    }
}

/// Emit a relaxed slouching unbleached canvas market tote bag (`~0.20 m` tall, soft
/// folded profile rather than a stiff tall box).
fn emit_canvas_tote(gear: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64, strap_col: Rgb) {
    let canvas = srgb_hex(0xc9c0ad);
    let inner = srgb_hex(0x524c42);
    sloped_box(gear, f, lx, lz, 0.0, 0.10, 0.145, 0.085, 1.04, shade(canvas, 0.90), canvas, false);
    sloped_box(gear, f, lx + 0.012, lz, 0.10, 0.195, 0.148, 0.072, 0.86, canvas, inner, false);
    // Low softly draped fabric handles resting over the top rim
    for sz in [-0.058_f64, 0.058] {
        sloped_box(gear, f, lx + 0.012, lz + sz, 0.185, 0.228, 0.062, 0.011, 0.82, strap_col, shade(strap_col, 1.04), false);
    }
}

/// Emit a compact soft-sided insulated lunch cooler (`~0.22 m` tall) with muted lid.
fn emit_cooler(gear: &mut MeshArrays, metal: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64, body_col: Rgb) {
    let lid = srgb_hex(0xcfcac0);
    let handle_col = srgb_hex(0x363a3e);
    sloped_box(gear, f, lx, lz, 0.0, 0.175, 0.165, 0.108, 0.97, body_col, shade(body_col, 0.92), false);
    sloped_box(gear, f, lx, lz, 0.175, 0.215, 0.162, 0.106, 0.90, lid, shade(lid, 1.03), false);
    let p0 = f.pt(lx - 0.14, 0.17, lz + 0.115);
    let p1 = f.pt(lx + 0.14, 0.17, lz + 0.115);
    tube(metal, p0, p1, 0.010, 5, handle_col);
}

/// Emit a soft organically folded jacket/fleece resting on a blanket corner.
fn emit_folded_jacket(gear: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64, col: Rgb) {
    sloped_box(gear, f, lx, lz, 0.0, 0.055, 0.18, 0.14, 0.84, shade(col, 0.88), col, false);
    sloped_box(gear, f, lx + 0.025, lz - 0.015, 0.048, 0.095, 0.125, 0.10, 0.70, col, shade(col, 1.05), false);
    sloped_box(gear, f, lx - 0.14, lz + 0.05, 0.0, 0.036, 0.095, 0.055, 0.76, shade(col, 0.92), shade(col, 0.98), false);
}

/// Emit a compact insulated stainless-steel water bottle / coffee thermos (`17 cm` tall).
fn emit_thermos(metal: &mut MeshArrays, rubber: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64, body_col: Rgb) {
    sloped_lathe(
        metal,
        f,
        lx,
        lz,
        &[(0.032, 0.0), (0.033, 0.125), (0.026, 0.148), (0.023, 0.158)],
        7,
        body_col,
        false,
    );
    sloped_lathe(
        rubber,
        f,
        lx,
        lz,
        &[(0.024, 0.156), (0.024, 0.178), (0.020, 0.183)],
        7,
        srgb_hex(0x26292d),
        true,
    );
}

/// Emit a woven straw sunhat with dark ribbon resting on a sunlit blanket.
fn emit_sunhat(gear: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64) {
    let straw = srgb_hex(0xc6b082);
    let ribbon = srgb_hex(0x322a23);
    sloped_lathe(gear, f, lx, lz, &[(0.195, 0.008), (0.110, 0.028)], 10, straw, false);
    sloped_lathe(gear, f, lx, lz, &[(0.106, 0.026), (0.102, 0.056)], 10, ribbon, false);
    sloped_lathe(gear, f, lx, lz, &[(0.100, 0.054), (0.090, 0.105), (0.065, 0.118)], 10, shade(straw, 1.04), true);
}

/// Emit a small open paperback book resting on a lounging blanket.
fn emit_open_book(gear: &mut MeshArrays, f: &SlopeFrame, lx: f64, lz: f64, cover_col: Rgb) {
    let page = srgb_hex(0xdfd9c8);
    // Cover flat on blanket
    sloped_box(gear, f, lx, lz, 0.0, 0.012, 0.135, 0.095, 1.0, cover_col, cover_col, false);
    // Left & right slightly cupped pages
    sloped_box(gear, f, lx - 0.062, lz, 0.012, 0.028, 0.062, 0.088, 0.96, shade(page, 0.94), page, false);
    sloped_box(gear, f, lx + 0.062, lz, 0.012, 0.028, 0.062, 0.088, 0.96, shade(page, 0.94), shade(page, 0.98), false);
}

/// Dress one picnic blanket cluster with natural, varied lived-in SF gear.
fn dress_blanket_props(
    gear: &mut MeshArrays,
    metal: &mut MeshArrays,
    rubber: &mut MeshArrays,
    beach: bool,
    site: &BlanketSite,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let c = plan(site.raw);
    let (cy, sy) = (site.yaw.cos(), site.yaw.sin());
    let local_xz = |lx: f64, lz: f64| -> [f64; 2] {
        [c[0] + lx * cy - lz * sy, c[1] + lx * sy + lz * cy]
    };

    let pack_colors = [
        (srgb_hex(0x2c3035), srgb_hex(0x434952)), // charcoal slate
        (srgb_hex(0x48523d), srgb_hex(0x636e53)), // olive drab
        (srgb_hex(0x2c3c4f), srgb_hex(0x5b4236)), // navy + leather trim
        (srgb_hex(0x783c32), srgb_hex(0x472d28)), // muted rust
        (srgb_hex(0x8e7f67), srgb_hex(0x4a443b)), // waxed canvas tan
    ];
    let jacket_colors = [
        srgb_hex(0x3a4756), // washed denim
        srgb_hex(0x4f3534), // dark burgundy hoodie
        srgb_hex(0x5a5f59), // heather grey fleece
        srgb_hex(0x9a7846), // mustard jacket
    ];
    let bottle_colors = [
        srgb_hex(0xa8b0b5), // brushed steel
        srgb_hex(0x3e5668), // matte slate blue
        srgb_hex(0x4f6452), // matte sage
        srgb_hex(0x9b5442), // matte terracotta
    ];

    let s = site.seed;

    // 1. Primary low-lying backpack resting on one outer corner of every blanket
    let bp_side = if s % 2 == 0 { -1.0 } else { 1.0 };
    let bp_xz = local_xz(bp_side * (site.hw * 0.72), -site.hd * 0.56);
    let bp_yaw = site.yaw + (hash01(s, 3) - 0.5) * 1.4;
    let bp_f = SlopeFrame::at(bp_xz[0], bp_xz[1], bp_yaw, 0.040, ground);
    let (pc, pa) = pack_colors[(s as usize) % pack_colors.len()];
    emit_backpack(gear, &bp_f, 0.0, 0.0, pc, pa);

    // 2. Soft canvas tote bag on ~50% of clusters (sparingly so blankets stay uncluttered)
    if hash01(s, 5) < 0.52 {
        let t_xz = local_xz(-bp_side * (site.hw * 0.68), site.hd * 0.48);
        let t_yaw = site.yaw + 0.8 + hash01(s, 7) * 1.2;
        let t_f = SlopeFrame::at(t_xz[0], t_xz[1], t_yaw, 0.040, ground);
        let strap = pack_colors[((s as usize) + 2) % pack_colors.len()].0;
        emit_canvas_tote(gear, &t_f, 0.0, 0.0, strap);
    }

    // 3. Soft folded jacket / sweater resting on blanket corner (~65% of clusters)
    if hash01(s, 9) < 0.65 {
        let j_xz = local_xz(bp_side * (site.hw * 0.44), site.hd * 0.58);
        let j_yaw = site.yaw + hash01(s, 13) * TAU;
        let j_f = SlopeFrame::at(j_xz[0], j_xz[1], j_yaw, 0.040, ground);
        emit_folded_jacket(gear, &j_f, 0.0, 0.0, jacket_colors[(s as usize) % jacket_colors.len()]);
    }

    // At the beach, keep the left and right edges clear for companions.
    if matches!(s, 203 | 204 | 206 | 210) || (beach && hash01(s, 27) < 0.37) {
        let k_xz = if beach {
            local_xz(-bp_side * 0.76, site.hd + 0.37)
        } else {
            local_xz(-bp_side * (site.hw + 0.30), -site.hd * 0.25)
        };
        let k_yaw = site.yaw + (hash01(s, 19) - 0.5) * 0.6;
        let k_f = SlopeFrame::at(k_xz[0], k_xz[1], k_yaw, 0.010, ground);
        let cooler_col = if s % 2 == 0 { srgb_hex(0x4c686a) } else { srgb_hex(0x525b63) };
        emit_cooler(gear, metal, &k_f, 0.0, 0.0, cooler_col);
    }

    // 5. Single insulated water bottle / thermos on ~65% of blankets
    if hash01(s, 23) < 0.68 {
        let b1_xz = local_xz(bp_side * (site.hw * 0.34), -site.hd * 0.34);
        let b1_f = SlopeFrame::at(b1_xz[0], b1_xz[1], site.yaw, 0.040, ground);
        emit_thermos(metal, rubber, &b1_f, 0.0, 0.0, bottle_colors[(s as usize) % bottle_colors.len()]);
    }

    // 6. Sunhat & open book on sunny lounging blankets (especially lower Mission High lawn & mid-slope)
    if site.style == 6 || s == 201 || s == 205 || s == 301 || s == 303 {
        let h_xz = local_xz(-bp_side * (site.hw * 0.34), -site.hd * 0.42);
        let h_f = SlopeFrame::at(h_xz[0], h_xz[1], site.yaw, 0.040, ground);
        emit_sunhat(gear, &h_f, 0.0, 0.0);
    }
    if s == 302 || s == 303 || s == 305 || s == 207 || s == 101 {
        let bk_xz = local_xz(0.06 * bp_side, 0.24);
        let bk_f = SlopeFrame::at(bk_xz[0], bk_xz[1], site.yaw + 0.35, 0.041, ground);
        emit_open_book(gear, &bk_f, 0.0, 0.0, srgb_hex(0x465b6c));
    }
}

// ---------------------------------------------------------------------------
// Part 4: Commuter Road/Hybrid Bicycles (Laid on Grass & Parked Upright)
// ---------------------------------------------------------------------------

/// Emit a realistic diamond-frame commuter bicycle (~1.72 m long, 0.68 m wheels).
/// When `laid_down` is true, the bicycle rests flat on its side conforming to
/// the sloped hillside grass (just like `02-may-2025.jpg` left edge); when false,
/// it stands upright with a subtle 8-degree kickstand lean.
fn emit_bicycle(
    metal: &mut MeshArrays,
    rubber: &mut MeshArrays,
    raw_pos: [f64; 2],
    yaw: f64,
    frame_col: Rgb,
    laid_down: bool,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let c = plan(raw_pos);
    let sf = SlopeFrame::at(c[0], c[1], yaw, if laid_down { 0.08 } else { 0.0 }, ground);

    // Map canonical upright bike local coords (bx along length, by height above ground, bz lateral)
    // into world space: either upright with subtle kickstand tilt, or laid gently flat on grass.
    let tilt = if laid_down { 81.0_f64.to_radians() } else { 8.0_f64.to_radians() };
    let (ct, st) = (tilt.cos(), tilt.sin());
    let bp = |bx: f64, by: f64, bz: f64| -> V3 {
        let ry = by * ct - bz * st;
        let rz = by * st + bz * ct;
        sf.pt(bx, ry.max(-0.02), rz)
    };
    let bdir = |dx: f64, dy: f64, dz: f64| -> V3 {
        let ry = dy * ct - dz * st;
        let rz = dy * st + dz * ct;
        norm3(add3(add3(scale3(sf.right, dx), scale3(sf.up, ry)), scale3(sf.fwd, rz)))
    };

    let wheel_r = 0.34;
    let rim_r = 0.312;
    let rear_x = -0.52;
    let front_x = 0.52;
    let hub_y = wheel_r;

    let alloy = srgb_hex(0xb2b8bd);
    let spoke_col = srgb_hex(0x9aa0a6);
    let tire_col = srgb_hex(0x1f2124);
    let dark_trim = srgb_hex(0x282b2f);

    let ax_u = bdir(1.0, 0.0, 0.0);
    let ax_v = bdir(0.0, 1.0, 0.0);
    let ax_n = bdir(0.0, 0.0, 1.0);

    // 1. Front & rear spoked wheels (tires, alloy rims, hubs, 8 spoke rays each)
    for wx in [rear_x, front_x] {
        let hub = bp(wx, hub_y, 0.0);
        torus_ring(rubber, hub, ax_u, ax_v, ax_n, wheel_r - 0.018, 0.022, 16, 6, tire_col);
        torus_ring(metal, hub, ax_u, ax_v, ax_n, rim_r, 0.011, 16, 5, alloy);
        tube(metal, bp(wx, hub_y, -0.048), bp(wx, hub_y, 0.048), 0.018, 6, alloy);
        for k in 0..8 {
            let ang = TAU * (k as f64) / 8.0;
            let rim_pt = bp(wx + ang.cos() * rim_r, hub_y + ang.sin() * rim_r, 0.0);
            tube(metal, hub, rim_pt, 0.0045, 4, spoke_col);
        }
    }

    // 2. Classic steel diamond frame
    let bb = bp(-0.07, 0.29, 0.0); // bottom bracket
    let seat_cluster = bp(-0.22, 0.80, 0.0);
    let head_top = bp(0.36, 0.84, 0.0);
    let head_bot = bp(0.39, 0.70, 0.0);
    let fork_crown = bp(0.41, 0.67, 0.0);
    let stem_top = bp(0.34, 0.96, 0.0);
    let bar_center = bp(0.42, 0.96, 0.0);
    let seat_top = bp(-0.26, 0.95, 0.0);

    tube(metal, bb, seat_cluster, 0.018, 6, frame_col); // seat tube
    tube(metal, bb, head_bot, 0.019, 6, frame_col); // down tube
    tube(metal, seat_cluster, head_top, 0.017, 6, frame_col); // top tube
    tube(metal, head_bot, head_top, 0.021, 6, frame_col); // head tube
    // Paired chainstays, seatstays, and front fork blades
    for side in [-0.045_f64, 0.045] {
        let rear_drop = bp(rear_x, hub_y, side);
        let front_drop = bp(front_x, hub_y, side);
        tube(metal, bb, rear_drop, 0.011, 5, frame_col);
        tube(metal, seat_cluster, rear_drop, 0.010, 5, frame_col);
        tube(metal, fork_crown, front_drop, 0.013, 5, frame_col);
    }
    // Seatpost, stem, alloy handlebars, and crank chainring
    tube(metal, seat_cluster, seat_top, 0.014, 6, alloy);
    tube(metal, head_top, stem_top, 0.015, 6, alloy);
    tube(metal, stem_top, bar_center, 0.014, 6, alloy);
    let bar_l = bp(0.40, 0.96, -0.24);
    let bar_r = bp(0.40, 0.96, 0.24);
    tube(metal, bar_l, bar_r, 0.013, 6, alloy);
    // Dark rubber grips at ends of handlebars
    tube(rubber, bp(0.40, 0.96, -0.25), bp(0.40, 0.96, -0.15), 0.017, 6, dark_trim);
    tube(rubber, bp(0.40, 0.96, 0.15), bp(0.40, 0.96, 0.25), 0.017, 6, dark_trim);
    // Chainring & crank arms
    torus_ring(metal, bp(-0.07, 0.29, 0.042), ax_u, ax_v, ax_n, 0.092, 0.008, 12, 4, alloy);
    tube(metal, bb, bp(-0.07, 0.14, 0.065), 0.011, 5, alloy);
    tube(rubber, bp(-0.07, 0.14, 0.065), bp(-0.07, 0.14, 0.145), 0.015, 4, dark_trim);
    // Saddle (slender sculpted leather/rubber seat)
    tube(rubber, bp(-0.37, 0.97, 0.0), bp(-0.14, 0.96, 0.0), 0.036, 6, dark_trim);
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Build all Mission Dolores Park lived-in picnic blankets, pop-up sun-shades,
/// backpacks, totes, coolers, jackets, thermoses, and commuter bicycles on
/// `ground`. Returns an empty `DoloresLife` when `--no-dolores-life` is set.
pub fn build(ground: &dyn Fn(f64, f64) -> f64) -> DoloresLife {
    if !enabled() {
        return DoloresLife::default();
    }

    build_sites(BLANKET_SITES, ground, true)
}

/// Reuse the draped cloth, shade and gear on a short stretch of sand.
/// Each stretch has its own bounds, independent of the park's visibility.
pub fn beach_picnics(sites: &[BlanketSite], ground: &dyn Fn(f64, f64) -> f64) -> Vec<Structure> {
    let mut structures = build_sites(sites, ground, false).structures;
    for s in &mut structures {
        s.name = s.name.replace("dolores-life:", "beach-life:");
    }
    structures
}

fn build_sites(sites: &[BlanketSite], ground: &dyn Fn(f64, f64) -> f64, park: bool) -> DoloresLife {
    let mut blankets = MeshArrays::new("dolores-life:blankets");
    let mut tents = MeshArrays::new("dolores-life:tents");
    let mut gear = MeshArrays::new("dolores-life:gear");
    let mut metal = MeshArrays::new("dolores-life:metal");
    let mut rubber = MeshArrays::new("dolores-life:rubber");

    for site in sites {
        emit_picnic_blanket(&mut blankets, site, ground);
        dress_blanket_props(&mut gear, &mut metal, &mut rubber, !park, site, ground);

        if site.shade != 0 {
            let (ox, oz, tent_yaw) = if !park {
                // Keep the arch outside the cloth, its open (+Z) side facing the water.
                let r = (site.hw + 1.11) / GEAR_LAYOUT_PLAN;
                (site.yaw.cos() * r, site.yaw.sin() * r, site.yaw + PI)
            } else if site.shade == 1 {
                (1.65, -0.75, 0.92) // B3-sw-tent-dome: charcoal + burnt-orange arch angled gracefully toward view
            } else {
                (1.30, -0.55, 0.55) // B9-sw-tent-small: compact downslope terracotta shade
            };
            emit_sun_shade_tent(&mut tents, &mut metal, gear_raw(site.raw, [ox, oz]), tent_yaw, site.shade, ground);
        }

        if site.bikes == 1 {
            // Two commuter bicycles resting gently on the sunlit hillside grass beside B4-sw-mid-left
            emit_bicycle(
                &mut metal,
                &mut rubber,
                gear_raw(site.raw, [-2.45, 0.85]),
                0.55,
                srgb_hex(0x2f5a5c), // muted SF sea-teal steel road bike
                true,
                ground,
            );
            emit_bicycle(
                &mut metal,
                &mut rubber,
                gear_raw(site.raw, [-2.15, 2.35]),
                1.08,
                srgb_hex(0x9fa6ab), // brushed silver alloy commuter
                true,
                ground,
            );
        }
    }

    if park {
        // The upright commuter bicycle next to the playground west-rim walkway.
        emit_bicycle(&mut metal, &mut rubber, [-689.2, 2124.5], -1.22, srgb_hex(0x6e2c2a), false, ground);
    }

    let mut structures = Vec::new();
    let mut push = |name: &str, cast: bool, mat: Material, m: MeshArrays| {
        let f = m.freeze();
        if !f.is_empty() {
            structures.push(Structure { cast, footway: false, kit: None, name: name.into(), material: mat, mesh: f });
        }
    };

    // Opaque matte woven cloth blankets (`cast: false` prevents thin-sheet slope shadow acne;
    // opaque `ObjectKind::Landmark` automatically masks 3D lawn blades beneath each blanket).
    push("dolores-life:blankets", false, plain_material(0.94, 0.0, "facade-painted"), blankets);
    // Compact arched ripstop-nylon park sun-shades (shadow-casting).
    push("dolores-life:tents", true, plain_material(0.68, 0.0, "facade-painted"), tents);
    // Backpacks, canvas totes, coolers, folded jackets, sunhats & books (shadow-casting).
    push("dolores-life:gear", true, plain_material(0.84, 0.0, "facade-painted"), gear);
    // Commuter bicycle frames/rims, tent poles, insulated steel bottles (shadow-casting).
    push("dolores-life:metal", true, plain_material(0.36, 0.62, "painted-metal"), metal);
    // Bicycle tires, saddles, grips & bottle caps (shadow-casting).
    push("dolores-life:rubber", true, plain_material(0.88, 0.0, "asphalt"), rubber);

    let triangles = structures.iter().map(|s| s.mesh.triangles()).sum();
    DoloresLife { structures, triangles }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn synthetic_slope(x: f64, z: f64) -> f64 {
        let s = eo_data::groundscale::scale();
        let (sx, sz) = (x / s, z / s);
        16.0 + ((sz - 1845.0) / 345.0).clamp(0.0, 1.0) * 24.0 + ((-590.0 - sx) / 190.0).clamp(0.0, 1.0) * 4.5
    }

    #[test]
    fn builds_valid_park_life_and_respects_kill_switch() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let dl = build(&synthetic_slope);
        assert_eq!(dl.structures.len(), 5, "expected 5 park-life material groups");
        assert!(dl.triangles > 8_000 && dl.triangles < 60_000, "unexpected triangle budget: {}", dl.triangles);

        let blankets = dl.structures.iter().find(|s| s.name == "dolores-life:blankets").expect("blankets");
        assert!(!blankets.cast, "thin draped blankets must not self-shadow-acne");
        assert!(!blankets.footway);

        for st in &dl.structures {
            assert!(st.mesh.positions.iter().all(|v| v.is_finite()), "non-finite pos in {}", st.name);
            assert!(st.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", st.name);
            assert!(st.mesh.colors.iter().all(|v| v.is_finite()), "non-finite color in {}", st.name);
        }

        // Kill switch restores empty output cleanly
        set_enabled(false);
        let off = build(&synthetic_slope);
        assert!(off.structures.is_empty());
        assert_eq!(off.triangles, 0);
        clear_override();
    }

    #[test]
    fn blankets_stay_clear_of_hardscape_and_hug_terrain() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        for (i, site) in BLANKET_SITES.iter().enumerate() {
            let p = plan(site.raw);
            assert!(
                crate::dolores_park::is_dolores_park(p[0], p[1]),
                "blanket {i} at {:?} outside Dolores Park",
                site.raw
            );
            assert!(
                !crate::dolores_park::is_hardscape(p[0], p[1]),
                "blanket {i} at {:?} overlaps hardscape",
                site.raw
            );
            for (j, other) in BLANKET_SITES.iter().enumerate().skip(i + 1) {
                let d = (site.raw[0] - other.raw[0]).hypot(site.raw[1] - other.raw[1]);
                assert!(d >= 4.5, "blankets {i} and {j} too close: {d:.2} m");
            }
        }

        let dl = build(&synthetic_slope);
        let blankets = dl.structures.iter().find(|s| s.name == "dolores-life:blankets").expect("blankets");
        for pos in blankets.mesh.positions.chunks_exact(3) {
            let gy = synthetic_slope(pos[0] as f64, pos[2] as f64);
            let dy = pos[1] as f64 - gy;
            assert!(
                (-0.06..=0.10).contains(&dy),
                "blanket vertex at ({:.1},{:.1}) strayed from terrain by {dy:.3} m",
                pos[0],
                pos[2]
            );
        }
        clear_override();
    }
}
