//! Universal GPU-instanced procedural 3D botanical archetypes for switchback
//! streetscape terraces (`--switchback-streets`, Step 3):
//!
//! - `HEDGE_BOXWOOD_SEG` (0): dense trimmed dark-green evergreen boxwood border hedge
//!   segment (`0.92 m` along local `+Z`, `0.44 m` wide, `0.52 m` tall, rooted `-0.14 m`),
//!   layered with an organic shadowed inner evergreen core + dense sculpted 3D boxwood
//!   leaf rosettes so close-ups read as lush small clipped foliage and mid-distances read
//!   as crisp continuous dark-green curved border ribbons.
//! - `HEDGE_BOXWOOD_CORNER` (1): rounded boxwood end-cap / tight-curve cushion (`r = 0.25 m`).
//! - `HYDRANGEA_ROSE` (2): lush multi-stemmed hydrangea bush with broad V-folded green
//!   leaves & multi-floret mophead umbels in naturalistic dusty rose & antique pink.
//! - `HYDRANGEA_LAVENDER` (3): muted lavender-blue & periwinkle hydrangea bush.
//! - `HYDRANGEA_CREAM` (4): warm antique cream-white & soft blush hydrangea bush.
//! - `HYDRANGEA_MAUVE` (5): tall full antique blush-mauve & dusty rose-plum hydrangea bush.
//! - `HILLSIDE_EVERGREEN_SHRUB` (6): informal layered California coastal/hillside evergreen shrub.
//! - `HILLSIDE_PERENNIAL_BUSH` (7): hardy Mediterranean rosemary/lavender/sage hillside bush
//!   with slender muted lavender-blue & cream flower spikes.
//!
//! Cooked into `PropLibrary` ONLY when `LibExtras::switchback_plants` is enabled (0 meshes
//! and identical cache hash when `--switchback-streets` is off). Uses 8 × 2 = 16 opaque
//! meshes total (100% TBDR discard-free, zero alpha-test overdraw, GPU-sheared to the exact
//! welded terrace slope via `pr_veg_grad`).

use super::{Builder, Out, SWITCHBACK_PLANT_BASE, push_mat, tube, vegetation_models};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

pub const HEDGE_BOXWOOD_SEG: u32 = 0;
pub const HEDGE_BOXWOOD_CORNER: u32 = 1;
pub const HYDRANGEA_ROSE: u32 = 2;
pub const HYDRANGEA_LAVENDER: u32 = 3;
pub const HYDRANGEA_CREAM: u32 = 4;
pub const HYDRANGEA_MAUVE: u32 = 5;
pub const HILLSIDE_EVERGREEN_SHRUB: u32 = 6;
pub const HILLSIDE_PERENNIAL_BUSH: u32 = 7;

/// Total switchback botanical model slots (`SWITCHBACK_PLANT_BASE ..`).
pub const COUNT: u32 = 8;

/// LOD distances (m): near full leaf/floret detail -> mid reduced detail -> visible to 260 m
/// so entire hillside switchback blocks stay lushly planted from bottom to crest.
const HEDGE_LOD: [f32; 4] = [24.0, 260.0, 260.0, 260.0];
const BUSH_LOD: [f32; 4] = [28.0, 260.0, 260.0, 260.0];

/// Sun shadow cascades cast into (cascades 0 & 1 for grounded terrace contact shadows).
const CAST_CASCADES: u32 = 2;

const GOLDEN_ANGLE: f32 = 2.399_963_2;

struct SwitchbackMats {
    /// Lush leaves taking `P_MEADOW_LIVE` per-instance tint + `P_BLADE_PBR` midrib/translucency.
    leaf: u32,
    /// Matte shadowed inner foliage core taking `P_MEADOW_LIVE` per-instance tint (no specular).
    core: u32,
    /// Hydrangea / perennial flower petals keeping true vertex botanical hues (`P_MEADOW`).
    flower: u32,
    /// Matte woody stems & canes (`P_MEADOW`).
    stem: u32,
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = self.0;
        (((x >> 18) ^ x) >> 27) as u32
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    fn sym(&mut self, amp: f32) -> f32 {
        (self.f32() * 2.0 - 1.0) * amp
    }
}

#[inline]
fn mix_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| (a[i] as f32 * (1.0 - t) + b[i] as f32 * t).round() as u8)
}

#[inline]
fn shade_rgb(c: [u8; 3], k: f32) -> [u8; 3] {
    std::array::from_fn(|i| (c[i] as f32 * k).clamp(0.0, 255.0).round() as u8)
}

#[inline]
fn vary_rgb(c: [u8; 3], rng: &mut Rng, val_amp: f32, warm_amp: f32) -> [u8; 3] {
    let k = 1.0 + rng.sym(val_amp);
    let w = rng.sym(warm_amp);
    [
        (c[0] as f32 * k * (1.0 + w)).clamp(0.0, 255.0).round() as u8,
        (c[1] as f32 * k).clamp(0.0, 255.0).round() as u8,
        (c[2] as f32 * k * (1.0 - w)).clamp(0.0, 255.0).round() as u8,
    ]
}

#[inline]
fn push_vert(
    b: &mut Builder,
    m: u32,
    p: Vec3,
    n: Vec3,
    uv: [f32; 2],
    col: [u8; 3],
    sway: f32,
) -> u32 {
    let id = b.vert(p.to_array(), n.normalize_or_zero().to_array(), uv, col, m);
    b.v[id as usize].pad = sway.max(0.0).to_bits();
    id
}

/// Sculpted 5-vertex, 4-triangle V-folded ovate-acuminate leaf blade with graceful arch,
/// central midrib (`uv.x = 0.5`), and smooth base-to-tip botanical shading.
#[allow(clippy::too_many_arguments)]
fn broad_leaf(
    b: &mut Builder,
    m: u32,
    base: Vec3,
    dir: Vec3,
    up_hint: Vec3,
    len: f32,
    half_wid: f32,
    arch: f32,
    droop: f32,
    fold: f32,
    c_base: [u8; 3],
    c_mid: [u8; 3],
    c_tip: [u8; 3],
    sway_b: f32,
    sway_t: f32,
) {
    let fwd = dir.normalize_or_zero();
    if fwd.length_squared() < 1e-6 {
        return;
    }
    let up0 = (up_hint - fwd * up_hint.dot(fwd)).normalize_or_zero();
    let up = if up0.length_squared() < 1e-6 {
        let alt = if fwd.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        (alt - fwd * alt.dot(fwd)).normalize()
    } else {
        up0
    };
    let side = fwd.cross(up).normalize_or_zero();

    let p_mid = base + fwd * (len * 0.46) + up * (len * arch);
    let p_tip = base + fwd * len + up * (len * (arch - droop));
    let fold_y = half_wid * fold;

    let p_l = p_mid - side * half_wid + up * fold_y;
    let p_r = p_mid + side * half_wid + up * fold_y;

    let n_base = (up * 0.85 + fwd * 0.15).normalize();
    let n_mid = up;
    let n_l = (up + side * 0.34).normalize();
    let n_r = (up - side * 0.34).normalize();
    let n_tip = (up * 0.72 + fwd * 0.42).normalize();

    let v0 = push_vert(b, m, base, n_base, [0.5, 0.0], c_base, sway_b);
    let vm = push_vert(b, m, p_mid, n_mid, [0.5, 0.48], c_mid, 0.5 * (sway_b + sway_t));
    let vl = push_vert(b, m, p_l, n_l, [0.0, 0.48], c_mid, 0.55 * sway_t + 0.45 * sway_b);
    let vr = push_vert(b, m, p_r, n_r, [1.0, 0.48], c_mid, 0.55 * sway_t + 0.45 * sway_b);
    let vt = push_vert(b, m, p_tip, n_tip, [0.5, 1.0], c_tip, sway_t);

    b.tri(false, v0, vl, vm);
    b.tri(false, v0, vm, vr);
    b.tri(false, vm, vl, vt);
    b.tri(false, vm, vt, vr);
}

/// Compact 4-vertex, 2-triangle diamond-ovate small leaf (for dense boxwood hedges, evergreen
/// shrubs, rosemary foliage, and hydrangea sepals/florets).
#[allow(clippy::too_many_arguments)]
fn diamond_leaf(
    b: &mut Builder,
    m: u32,
    base: Vec3,
    dir: Vec3,
    up_hint: Vec3,
    len: f32,
    half_wid: f32,
    cup: f32,
    c_base: [u8; 3],
    c_tip: [u8; 3],
    sway: f32,
) {
    let fwd = dir.normalize_or_zero();
    if fwd.length_squared() < 1e-6 {
        return;
    }
    let up0 = (up_hint - fwd * up_hint.dot(fwd)).normalize_or_zero();
    let up = if up0.length_squared() < 1e-6 {
        let alt = if fwd.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        (alt - fwd * alt.dot(fwd)).normalize()
    } else {
        up0
    };
    let side = fwd.cross(up).normalize_or_zero();

    let mid = base + fwd * (len * 0.46) + up * (len * cup);
    let tip = base + fwd * len + up * (len * cup * 0.35);
    let c_mid = mix_rgb(c_base, c_tip, 0.58);

    let v0 = push_vert(b, m, base, up, [0.5, 0.0], c_base, sway * 0.4);
    let vl = push_vert(
        b,
        m,
        mid - side * half_wid,
        (up + side * 0.28).normalize(),
        [0.0, 0.48],
        c_mid,
        sway * 0.8,
    );
    let vr = push_vert(
        b,
        m,
        mid + side * half_wid,
        (up - side * 0.28).normalize(),
        [1.0, 0.48],
        c_mid,
        sway * 0.8,
    );
    let vt = push_vert(b, m, tip, (up * 0.8 + fwd * 0.25).normalize(), [0.5, 1.0], c_tip, sway);

    b.tri(false, v0, vl, vt);
    b.tri(false, v0, vt, vr);
}

/// Perturbed organic rounded pillow-sphere cushion (used for deeply shadowed interior
/// foliage cores and mophead calyx hearts so zero gaps ever open between leaves/florets).
#[allow(clippy::too_many_arguments)]
fn organic_ellipsoid(
    b: &mut Builder,
    m: u32,
    center: Vec3,
    radii: Vec3,
    rings: u32,
    segs: u32,
    jitter: f32,
    c_bot: [u8; 3],
    c_top: [u8; 3],
    seed: u32,
) {
    let base = b.v.len() as u32;
    let row = segs + 1;
    let s_f = seed as f32 * 1.37;
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = -0.5 * PI + PI * v;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = TAU * u;
            let (st, ct) = theta.sin_cos();
            let dir = Vec3::new(cp * ct, sp, cp * st);
            let wob = 1.0
                + jitter
                    * ((theta * 3.0 + s_f).sin() * 0.55
                        + (phi * 4.0 + s_f * 1.7).cos() * 0.45);
            let p = center + dir * radii * wob;
            let n = Vec3::new(
                dir.x / radii.x.max(0.01),
                dir.y / radii.y.max(0.01),
                dir.z / radii.z.max(0.01),
            )
            .normalize_or_zero();
            let col = mix_rgb(c_bot, c_top, (v * 0.92 + 0.08 * wob).clamp(0.0, 1.0));
            push_vert(b, m, p, n, [u, v], col, 0.0);
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let a = base + r * row + s;
            let c = a + row;
            b.tri(false, a, a + 1, c + 1);
            b.tri(false, a, c + 1, c);
        }
    }
}

/// Perturbed organic clipped-hedge pillow core (`[-hx, +hx] x [y0, y1] x [-hz, +hz]`) with
/// softly beveled top shoulders and natural hand-sheared organic ripple (NEVER a flat box!).
#[allow(clippy::too_many_arguments)]
fn hedge_pillow_core(
    b: &mut Builder,
    m: u32,
    hx: f32,
    y0: f32,
    y1: f32,
    hz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    seed: u32,
) {
    let s_f = seed as f32 * 0.91;
    let c_bot = [16u8, 34, 15];
    let c_mid = [24u8, 49, 21];
    let c_top = [33u8, 63, 27];

    // Map cube-surface coordinates `u, v, w in [-1, 1]` onto a softly rounded, organically
    // rippled boxwood hedge pillow with slightly tapered upper shoulders.
    let eval_pt = |cx: f32, cy: f32, cz: f32| -> (Vec3, Vec3, [u8; 3]) {
        let h_t = ((cy + 1.0) * 0.5).clamp(0.0, 1.0);
        // Gentle bevel along top shoulders so the hedge reads hand-trimmed, not razor-sharp.
        let top_bevel = if h_t > 0.72 {
            1.0 - 0.14 * ((h_t - 0.72) / 0.28).powi(2)
        } else {
            1.0
        };
        let end_bevel = 1.0 - 0.07 * (cz * cz).powi(2);
        let ripple = 1.0
            + 0.055 * (cz * 5.2 + s_f).sin() * (cy * 3.1 + 0.7).cos()
            + 0.035 * (cx * 4.3 - cz * 7.1 + s_f * 1.9).cos();

        let px = cx * hx * top_bevel * end_bevel * ripple;
        let py = y0 + (y1 - y0) * h_t + 0.018 * h_t * (cz * 6.0 + cx * 3.5 + s_f).sin();
        let pz = cz * hz * (0.97 + 0.03 * ripple);
        let n = Vec3::new(cx / hx.max(0.05), cy * 0.65 / (y1 - y0).max(0.1), cz / hz.max(0.05))
            .normalize_or_zero();
        let col = if h_t < 0.45 {
            mix_rgb(c_bot, c_mid, h_t / 0.45)
        } else {
            mix_rgb(c_mid, c_top, (h_t - 0.45) / 0.55)
        };
        (Vec3::new(px, py, pz), n, col)
    };

    let emit_face = |b: &mut Builder,
                     nu: u32,
                     nv: u32,
                     map: &dyn Fn(f32, f32) -> (f32, f32, f32),
                     flip: bool| {
        let base = b.v.len() as u32;
        let row = nu + 1;
        for iv in 0..=nv {
            let fv = iv as f32 / nv as f32;
            let sv = fv * 2.0 - 1.0;
            for iu in 0..=nu {
                let fu = iu as f32 / nu as f32;
                let su = fu * 2.0 - 1.0;
                let (cx, cy, cz) = map(su, sv);
                let (p, n, col) = eval_pt(cx, cy, cz);
                push_vert(b, m, p, n, [fu, fv], col, 0.0);
            }
        }
        for iv in 0..nv {
            for iu in 0..nu {
                let a = base + iv * row + iu;
                let c = a + row;
                if flip {
                    b.tri(false, a, c + 1, a + 1);
                    b.tri(false, a, c, c + 1);
                } else {
                    b.tri(false, a, a + 1, c + 1);
                    b.tri(false, a, c + 1, c);
                }
            }
        }
    };

    // +X, -X long trimmed sides
    emit_face(b, nz, ny, &|su, sv| (1.0, sv, su), true);
    emit_face(b, nz, ny, &|su, sv| (-1.0, sv, su), false);
    // +Y trimmed top
    emit_face(b, nx, nz, &|su, sv| (su, 1.0, sv), true);
    // +Z, -Z ends
    emit_face(b, nx, ny, &|su, sv| (su, sv, 1.0), false);
    emit_face(b, nx, ny, &|su, sv| (su, sv, -1.0), true);
}

/// Emit a 3-leaf boxwood shoot rosette anchored at `pt`, oriented along outward normal `out_n`.
fn boxwood_rosette(
    b: &mut Builder,
    m: u32,
    pt: Vec3,
    out_n: Vec3,
    leaf_len: f32,
    leaf_w: f32,
    leaves_per_rosette: u32,
    rng: &mut Rng,
    h_frac: f32,
) {
    let any = if out_n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t0 = out_n.cross(any).normalize();
    let t1 = out_n.cross(t0).normalize();
    let az0 = rng.range(0.0, TAU);
    let sway = (0.045 * h_frac).max(0.0);

    // Rich deep-to-mid boxwood evergreen palette (cool deep interior -> sunlit olive-emerald tips).
    let base_palette = [
        ([24u8, 49, 20], [42u8, 76, 30]),
        ([28u8, 55, 22], [48u8, 84, 34]),
        ([21u8, 44, 18], [38u8, 69, 27]),
        ([32u8, 60, 24], [58u8, 94, 39]), // fresh young shoot highlight
    ];
    let pal_idx = (rng.next_u32() % 4) as usize;
    let (cb0, ct0) = base_palette[pal_idx];
    let exp = 0.72 + 0.34 * h_frac;

    for k in 0..leaves_per_rosette {
        let a = az0 + k as f32 * (TAU / leaves_per_rosette as f32) + rng.sym(0.32);
        let tan = t0 * a.cos() + t1 * a.sin();
        let flare = rng.range(0.28, 0.62);
        let dir = (tan * 0.82 + out_n * flare).normalize();
        let up = (out_n * 0.78 + Vec3::Y * 0.28 + tan * 0.14).normalize();
        let l = leaf_len * rng.range(0.84, 1.20);
        let w = leaf_w * rng.range(0.85, 1.18);
        let c_base = shade_rgb(vary_rgb(cb0, rng, 0.10, 0.05), exp);
        let c_tip = shade_rgb(vary_rgb(ct0, rng, 0.12, 0.06), exp);
        let root = pt - dir * (l * 0.22);
        diamond_leaf(b, m, root, dir, up, l, w * 0.5, 0.14, c_base, c_tip, sway);
    }
}

/// Archetype 0: Continuous trimmed dark-green evergreen boxwood border hedge segment
/// (`0.92 m` along Z, `0.44 m` wide across X, `0.52 m` tall, rooted `-0.14 m`).
fn build_boxwood_hedge_seg(b: &mut Builder, mats: &SwitchbackMats, lod: usize) {
    let mut rng = Rng::new(0xB0C5_0001 + lod as u64 * 131);
    let hx = 0.205;
    let hz = 0.455;
    let y0 = -0.14;
    let y1 = 0.50;

    // 1. Organic shadowed dark-green interior pillow core.
    let (nx, ny, nz) = if lod == 0 { (4, 4, 6) } else { (2, 2, 3) };
    hedge_pillow_core(b, mats.core, hx, y0, y1, hz, nx, ny, nz, 17);

    // 2. Dense sculpted boxwood leaf rosettes carpeting top, both long sides, and shoulders.
    let leaf_scale = if lod == 0 { 1.12 } else { 1.62 };
    let leaves_per = 2;

    // Top trimmed crown (`y ~ 0.48..0.52 m`)
    let n_top = if lod == 0 { 48 } else { 20 };
    for k in 0..n_top {
        let fz = ((k as f32 + 0.5) / n_top as f32) * 2.0 - 1.0;
        let fx = (((k * 37 + 13) % 23) as f32 / 22.0) * 2.0 - 1.0;
        let x = fx * hx * 0.96 + rng.sym(0.025);
        let z = fz * hz * 0.98 + rng.sym(0.03);
        let bevel = 1.0 - 0.10 * (fx * fx);
        let y = y1 * bevel + rng.sym(0.024);
        let out_n = Vec3::new(fx * 0.35, 0.94, fz * 0.12).normalize();
        boxwood_rosette(
            b,
            mats.leaf,
            Vec3::new(x, y, z),
            out_n,
            0.088 * leaf_scale,
            0.056 * leaf_scale,
            leaves_per,
            &mut rng,
            0.95,
        );
    }

    // Both long trimmed side walls (`x = ±hx`)
    let n_side = if lod == 0 { 36 } else { 14 };
    for side in [-1.0f32, 1.0] {
        for k in 0..n_side {
            let fz = ((k as f32 + 0.5) / n_side as f32) * 2.0 - 1.0;
            let fy = ((k * 19 + 5) % 17) as f32 / 16.0;
            let y = -0.05 + (y1 - 0.02) * fy + rng.sym(0.025);
            let z = fz * hz * 0.98 + rng.sym(0.03);
            let x = side * (hx * (1.0 - 0.10 * fy * fy) + rng.range(-0.008, 0.022));
            let out_n = Vec3::new(side * 0.88, 0.25 + 0.30 * fy, rng.sym(0.15)).normalize();
            boxwood_rosette(
                b,
                mats.leaf,
                Vec3::new(x, y, z),
                out_n,
                0.086 * leaf_scale,
                0.054 * leaf_scale,
                leaves_per,
                &mut rng,
                0.30 + 0.65 * fy,
            );
        }
    }

    // End faces (`z = ±hz`) so tight bends / segment overlaps look leafy from every angle.
    let n_end = if lod == 0 { 8 } else { 4 };
    for end_s in [-1.0f32, 1.0] {
        for k in 0..n_end {
            let fx = (((k * 11 + 3) % 9) as f32 / 8.0) * 2.0 - 1.0;
            let fy = ((k as f32 + 0.5) / n_end as f32).clamp(0.05, 0.98);
            let x = fx * hx * 0.85;
            let y = -0.02 + y1 * fy;
            let z = end_s * (hz + rng.range(-0.01, 0.018));
            let out_n = Vec3::new(fx * 0.25, 0.30 * fy, end_s * 0.90).normalize();
            boxwood_rosette(
                b,
                mats.leaf,
                Vec3::new(x, y, z),
                out_n,
                0.084 * leaf_scale,
                0.052 * leaf_scale,
                leaves_per,
                &mut rng,
                0.35 + 0.60 * fy,
            );
        }
    }
}

/// Archetype 1: Rounded trimmed boxwood corner / end-cap cushion (`r = 0.24 m`, `h = 0.50 m`).
fn build_boxwood_corner(b: &mut Builder, mats: &SwitchbackMats, lod: usize) {
    let mut rng = Rng::new(0xB0C5_0002 + lod as u64 * 173);
    let r = 0.235;
    let h = 0.50;
    let rings = if lod == 0 { 6 } else { 4 };
    let segs = if lod == 0 { 10 } else { 6 };
    organic_ellipsoid(
        b,
        mats.core,
        Vec3::new(0.0, 0.18, 0.0),
        Vec3::new(r, 0.32, r),
        rings,
        segs,
        0.06,
        [16, 34, 15],
        [33, 63, 27],
        29,
    );

    let n_ros = if lod == 0 { 56 } else { 22 };
    let leaf_scale = if lod == 0 { 1.12 } else { 1.60 };
    let leaves_per = 2;
    for k in 0..n_ros {
        let f = (k as f32 + 0.5) / n_ros as f32;
        let phi = (-0.22 + 1.18 * f) * (0.5 * PI);
        let theta = k as f32 * GOLDEN_ANGLE + rng.sym(0.18);
        let (sp, cp) = phi.sin_cos();
        let dir = Vec3::new(cp * theta.cos(), sp, cp * theta.sin());
        let pt = Vec3::new(
            dir.x * (r + rng.range(-0.01, 0.025)),
            (0.18 + dir.y * 0.32 + rng.sym(0.02)).clamp(-0.08, h + 0.02),
            dir.z * (r + rng.range(-0.01, 0.025)),
        );
        let h_frac = ((pt.y + 0.08) / (h + 0.08)).clamp(0.0, 1.0);
        boxwood_rosette(
            b,
            mats.leaf,
            pt,
            (dir + Vec3::Y * 0.25).normalize(),
            0.086 * leaf_scale,
            0.054 * leaf_scale,
            leaves_per,
            &mut rng,
            h_frac,
        );
    }
}

/// Botanical hydrangea blossom color palette (naturalistic muted San Francisco shades, NEVER neon).
#[derive(Clone, Copy)]
struct HydrangeaPalette {
    seed: u64,
    height_m: f32,
    radius_m: f32,
    umbel_count_near: usize,
    umbel_count_far: usize,
    bloom_deep: [u8; 3],
    bloom_mid: [u8; 3],
    bloom_lit: [u8; 3],
    bloom_accent: [u8; 3],
    leaf_dark: [u8; 3],
    leaf_mid: [u8; 3],
    leaf_tip: [u8; 3],
}

/// Emit one multi-floret hydrangea mophead blossom dome (`diameter ~ 0.14–0.22 m`) built
/// from a shadowed calyx heart + Fibonacci hemisphere of sculpted 4-sepaled cross florets.
#[allow(clippy::too_many_arguments)]
fn hydrangea_mophead(
    b: &mut Builder,
    mats: &SwitchbackMats,
    center: Vec3,
    out_n: Vec3,
    radius: f32,
    pal: &HydrangeaPalette,
    lod: usize,
    rng: &mut Rng,
) {
    let up = (out_n * 0.65 + Vec3::Y * 0.35).normalize();
    let any = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t0 = up.cross(any).normalize();
    let t1 = up.cross(t0).normalize();

    // 1. Compact inner blossom heart so florets never show gaps between petals from afar.
    let heart_r = radius * 0.74;
    let rings = if lod == 0 { 3 } else { 2 };
    let segs = if lod == 0 { 6 } else { 5 };
    organic_ellipsoid(
        b,
        mats.flower,
        center - up * (radius * 0.12),
        Vec3::new(heart_r, heart_r * 0.78, heart_r),
        rings,
        segs,
        0.10,
        shade_rgb(pal.bloom_deep, 0.72),
        pal.bloom_mid,
        rng.next_u32(),
    );

    // 2. Sculpted 4-sepaled hydrangea florets packed across the upper & side hemisphere.
    //    Each floret uses two crossed full-span broad rhombuses (4 tris vs 8 tris) so close-ups
    //    show crisp 4-petaled star florets while keeping frame cost razor-low.
    let n_florets = if lod == 0 { 12 } else { 5 };
    let petal_span = radius * if lod == 0 { 0.88 } else { 1.24 };
    let petal_w = petal_span * 0.44;
    let sway = (0.09 * center.y.max(0.0)).min(0.12);

    // Occasional umbels carry a gentle aged antique-blush / accent cast for natural tapestry variety.
    let accent_head = rng.f32() < 0.24;

    for k in 0..n_florets {
        let f = (k as f32 + 0.5) / n_florets as f32;
        // Hemisphere elevation from -15 deg (rim) up to +82 deg (crown)
        let sin_el = -0.22 + 1.18 * f;
        let cos_el = (1.0 - sin_el * sin_el).max(0.04).sqrt();
        let az = k as f32 * GOLDEN_ANGLE + rng.sym(0.22);
        let local_n = (t0 * (cos_el * az.cos()) + t1 * (cos_el * az.sin()) + up * sin_el).normalize();
        let fl_center = center + local_n * (radius * rng.range(0.76, 1.04));

        // 2 crossed full-span broad petals per floret (reads as lush 4-sepaled hydrangea floret)
        let fl_any = if local_n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let ft0 = local_n.cross(fl_any).normalize();
        let ft1 = local_n.cross(ft0).normalize();
        let rot_a = rng.range(0.0, TAU);
        let (sa, ca) = rot_a.sin_cos();
        let d_a = (ft0 * ca + ft1 * sa).normalize();
        let d_b = (-ft0 * sa + ft1 * ca).normalize();

        let (c_base, c_tip) = if accent_head || rng.f32() < 0.18 {
            (
                vary_rgb(pal.bloom_deep, rng, 0.08, 0.05),
                vary_rgb(pal.bloom_accent, rng, 0.09, 0.06),
            )
        } else {
            let sun = (0.35 + 0.65 * sin_el.clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let mid = mix_rgb(pal.bloom_deep, pal.bloom_mid, sun);
            let lit = mix_rgb(pal.bloom_mid, pal.bloom_lit, sun);
            (
                vary_rgb(mid, rng, 0.08, 0.04),
                vary_rgb(lit, rng, 0.09, 0.05),
            )
        };

        let p_span = petal_span * rng.range(0.86, 1.18);
        let p_w = petal_w * rng.range(0.86, 1.16);
        for d_dir in [d_a, d_b] {
            diamond_leaf(
                b,
                mats.flower,
                fl_center - d_dir * (p_span * 0.50),
                d_dir,
                local_n,
                p_span,
                p_w * 0.5,
                0.08,
                c_base,
                c_tip,
                sway,
            );
        }
    }
}

/// Build one lush multi-stemmed flowering hydrangea garden bush (Archetypes 2–5).
fn build_hydrangea_bush(b: &mut Builder, mats: &SwitchbackMats, pal: &HydrangeaPalette, lod: usize) {
    let mut rng = Rng::new(pal.seed + lod as u64 * 997);
    let h = pal.height_m;
    let r = pal.radius_m;
    let bark = [74u8, 62, 50];

    // 1. Multi-stemmed woody canes rising from `-0.14 m` into asymmetric outer crown lobes.
    let n_stems = if lod == 0 { 8 } else { 4 };
    let mut lobes: Vec<(Vec3, f32)> = Vec::with_capacity(n_stems + 2);
    for s in 0..n_stems {
        let a = s as f32 * (TAU / n_stems as f32) + rng.sym(0.32);
        let r0 = rng.range(0.04, 0.12);
        let r1 = r * rng.range(0.38, 0.72);
        let y1 = h * rng.range(0.42, 0.76);
        let p0 = Vec3::new(a.cos() * r0, -0.14, a.sin() * r0);
        let p1 = Vec3::new(a.cos() * r1, y1, a.sin() * r1);
        if lod == 0 {
            let pm = p0.lerp(p1, 0.52) + Vec3::new(a.cos() * 0.06, -0.03, a.sin() * 0.06);
            tube(b, mats.stem, p0.to_array(), pm.to_array(), 0.015, 4, bark);
            tube(b, mats.stem, pm.to_array(), p1.to_array(), 0.010, 3, bark);
        }
        lobes.push((p1, r * rng.range(0.36, 0.48)));
    }
    lobes.push((Vec3::new(0.0, h * 0.74, 0.0), r * 0.46));

    // 2. Deeply shadowed basal foliage core so uphill views never reveal empty soil gaps.
    let core_rings = if lod == 0 { 5 } else { 3 };
    let core_segs = if lod == 0 { 8 } else { 6 };
    organic_ellipsoid(
        b,
        mats.core,
        Vec3::new(0.0, h * 0.25, 0.0),
        Vec3::new(r * 0.72, h * 0.36, r * 0.72),
        core_rings,
        core_segs,
        0.12,
        shade_rgb(pal.leaf_dark, 0.65),
        pal.leaf_dark,
        (pal.seed & 0xffff) as u32,
    );

    // 3. Broad, glossy, V-folded ovate-acuminate hydrangea foliage dome (`-0.08..h*0.84 m`).
    let n_leaves = if lod == 0 { 58 } else { 24 };
    let leaf_scale = if lod == 0 { 1.12 } else { 1.56 };
    for k in 0..n_leaves {
        let f = (k as f32 + 0.5) / n_leaves as f32;
        let az = k as f32 * GOLDEN_ANGLE + rng.sym(0.24);
        // Low perimeter skirt leaves hug down to `-0.08 m` so 27% slopes never expose bare air!
        let (pt, out_d) = if k % 5 == 0 {
            let rr = r * rng.range(0.55, 0.88);
            let y = rng.range(-0.06, h * 0.26);
            let p = Vec3::new(az.cos() * rr, y, az.sin() * rr);
            (p, Vec3::new(az.cos(), rng.range(0.08, 0.35), az.sin()).normalize())
        } else {
            let (lc, lr) = lobes[k % lobes.len()];
            let sin_el = rng.range(-0.15, 0.82);
            let cos_el = (1.0 - sin_el * sin_el).max(0.05).sqrt();
            let d = Vec3::new(cos_el * az.cos(), sin_el, cos_el * az.sin());
            let p = lc + d * (lr * rng.range(0.45, 0.92));
            let p = Vec3::new(p.x, p.y.clamp(-0.04, h * 0.84), p.z);
            let od = (p - Vec3::new(0.0, h * 0.24, 0.0)).normalize_or_zero();
            (p, (od * 0.75 + Vec3::Y * 0.25).normalize())
        };

        let h_frac = ((pt.y + 0.08) / (h + 0.08)).clamp(0.0, 1.0);
        let leaf_len = rng.range(0.15, 0.23) * leaf_scale * (0.85 + 0.25 * (1.0 - f * 0.4));
        let leaf_hw = leaf_len * rng.range(0.38, 0.48);
        let dir = (out_d * 0.86 + Vec3::new(rng.sym(0.22), rng.range(-0.10, 0.28), rng.sym(0.22))).normalize();
        let up = (Vec3::Y * 0.82 + out_d * 0.35).normalize();

        let exp = 0.74 + 0.34 * h_frac;
        let c_b = shade_rgb(vary_rgb(pal.leaf_dark, &mut rng, 0.08, 0.04), exp);
        let c_m = shade_rgb(vary_rgb(pal.leaf_mid, &mut rng, 0.10, 0.05), exp);
        let c_t = shade_rgb(vary_rgb(pal.leaf_tip, &mut rng, 0.11, 0.06), exp);
        let sway = 0.08 * h_frac;

        broad_leaf(
            b,
            mats.leaf,
            pt - dir * (leaf_len * 0.20),
            dir,
            up,
            leaf_len,
            leaf_hw,
            0.22,
            0.34,
            0.24,
            c_b,
            c_m,
            c_t,
            sway * 0.4,
            sway,
        );
    }

    // 4. Lush crowning mophead hydrangea blossom heads framed by upper leaves!
    // (`--bed-variety`) the plant is grown larger there, so its heads are made smaller to come out
    // 15-20 cm across, and more of them to keep the mound covered
    let tended = eo_props::bed_variety::on();
    let n_umbels = if lod == 0 {
        pal.umbel_count_near
    } else {
        pal.umbel_count_far
    };
    let n_umbels = if tended { n_umbels * 3 / 2 } else { n_umbels };
    for k in 0..n_umbels {
        let f = (k as f32 + 0.5) / n_umbels as f32;
        let az = k as f32 * GOLDEN_ANGLE + rng.sym(0.28);
        // Distribute across upper crown dome and forward-facing mid slopes (like real Lombard beds!)
        let ring_r = r * (0.14 + 0.76 * f.sqrt()) * rng.range(0.84, 1.06);
        let dome_y = h * (0.94 - 0.42 * f) + rng.sym(0.06);
        let pos = Vec3::new(az.cos() * ring_r, dome_y.clamp(h * 0.34, h * 1.04), az.sin() * ring_r);
        let out_n = (pos - Vec3::new(0.0, h * 0.25, 0.0)).normalize_or_zero();
        let umbel_r = rng.range(0.088, 0.126) * if lod == 0 { 1.0 } else { 1.16 } * if tended { 0.7 } else { 1.0 };

        // 2 crisp framing sepal-leaves tucked directly beneath each blossom cluster.
        let frame_leaves = if lod == 0 { 2 } else { 1 };
        for fl in 0..frame_leaves {
            let fa = az + (fl as f32 - 1.0) * 1.15 + rng.sym(0.25);
            let fdir = Vec3::new(fa.cos(), rng.range(0.05, 0.32), fa.sin()).normalize();
            let fbase = pos - Vec3::Y * (umbel_r * 0.65) - fdir * 0.02;
            broad_leaf(
                b,
                mats.leaf,
                fbase,
                fdir,
                Vec3::Y,
                0.15 * leaf_scale,
                0.068 * leaf_scale,
                0.16,
                0.26,
                0.22,
                pal.leaf_dark,
                pal.leaf_mid,
                pal.leaf_tip,
                0.03,
                0.07,
            );
        }

        hydrangea_mophead(b, mats, pos, out_n, umbel_r, pal, lod, &mut rng);
    }
}

/// Archetype 6: Informal layered California coastal/hillside evergreen shrub
/// (for open-hillside concrete switchbacks like Vermont St & non-blooming greenery breaks).
fn build_hillside_evergreen_shrub(b: &mut Builder, mats: &SwitchbackMats, lod: usize) {
    let mut rng = Rng::new(0x5B10_0006 + lod as u64 * 251);
    let h = 0.84;
    let r = 0.56;
    let bark = [78u8, 67, 54];

    let lobe_specs: [(Vec3, Vec3); 5] = [
        (Vec3::new(0.0, 0.34, 0.0), Vec3::new(0.36, 0.34, 0.36)),
        (Vec3::new(0.26, 0.28, 0.16), Vec3::new(0.30, 0.28, 0.28)),
        (Vec3::new(-0.24, 0.32, 0.18), Vec3::new(0.28, 0.30, 0.28)),
        (Vec3::new(0.10, 0.24, -0.26), Vec3::new(0.29, 0.26, 0.27)),
        (Vec3::new(-0.18, 0.44, -0.14), Vec3::new(0.27, 0.28, 0.26)),
    ];

    if lod == 0 {
        for (i, &(lc, _)) in lobe_specs.iter().enumerate() {
            let p0 = Vec3::new(lc.x * 0.22, -0.14, lc.z * 0.22);
            tube(b, mats.stem, p0.to_array(), lc.to_array(), 0.018, 4, bark);
            if i == 0 {
                tube(
                    b,
                    mats.stem,
                    Vec3::new(0.0, -0.14, 0.0).to_array(),
                    Vec3::new(0.04, 0.52, -0.03).to_array(),
                    0.020,
                    4,
                    bark,
                );
            }
        }
    }

    let rings = if lod == 0 { 4 } else { 3 };
    let segs = if lod == 0 { 7 } else { 5 };
    for (i, &(lc, lr)) in lobe_specs.iter().enumerate() {
        organic_ellipsoid(
            b,
            mats.core,
            lc,
            lr * 0.88,
            rings,
            segs,
            0.14,
            [20, 42, 18],
            [36, 66, 29],
            60 + i as u32 * 13,
        );
    }

    let n_sprays = if lod == 0 { 92 } else { 36 };
    let leaf_scale = if lod == 0 { 1.10 } else { 1.58 };
    for k in 0..n_sprays {
        let (lc, lr) = lobe_specs[k % lobe_specs.len()];
        let f = (k as f32 + 0.5) / n_sprays as f32;
        let az = k as f32 * GOLDEN_ANGLE + rng.sym(0.30);
        let sin_el = rng.range(-0.35, 0.92);
        let cos_el = (1.0 - sin_el * sin_el).max(0.05).sqrt();
        let d = Vec3::new(cos_el * az.cos(), sin_el, cos_el * az.sin());
        let pt = lc + d * (lr * rng.range(0.74, 1.06));
        let pt = Vec3::new(pt.x, pt.y.clamp(-0.08, h), pt.z);
        let out_n = (d * 0.72 + Vec3::Y * 0.32).normalize();
        let h_frac = ((pt.y + 0.08) / (h + 0.08)).clamp(0.0, 1.0);
        let exp = 0.74 + 0.34 * h_frac;

        let leaves_in = if lod == 0 { 2 } else { 1 };
        for j in 0..leaves_in {
            let ja = az + j as f32 * 1.45 + rng.sym(0.45);
            let ldir = (Vec3::new(ja.cos() * 0.75, rng.range(0.05, 0.58), ja.sin() * 0.75)
                + out_n * 0.35)
                .normalize();
            let c_b = shade_rgb(vary_rgb([26, 54, 24], &mut rng, 0.10, 0.05), exp);
            let c_m = shade_rgb(vary_rgb([46, 82, 36], &mut rng, 0.12, 0.06), exp);
            let c_t = shade_rgb(vary_rgb([66, 100, 47], &mut rng, 0.12, 0.07), exp);
            let len = rng.range(0.11, 0.17) * leaf_scale * (0.9 + 0.15 * f);
            broad_leaf(
                b,
                mats.leaf,
                pt - ldir * (len * 0.25),
                ldir,
                out_n,
                len,
                len * 0.34,
                0.18,
                0.26,
                0.20,
                c_b,
                c_m,
                c_t,
                0.02 * h_frac,
                0.07 * h_frac,
            );
        }
    }
    let _ = r;
}

/// Archetype 7: Hardy Mediterranean hillside flowering perennial bush (rosemary / lavender /
/// coastal sage mound with silvery sage-green sprays and muted lavender-blue & cream flower spikes).
fn build_hillside_perennial_bush(b: &mut Builder, mats: &SwitchbackMats, lod: usize) {
    let mut rng = Rng::new(0x5B10_0007 + lod as u64 * 313);
    let h = 0.72;
    let r = 0.50;

    // 1. Low shadowed sage-green cushion base rooted cleanly into hillside soil (`-0.12 m`).
    organic_ellipsoid(
        b,
        mats.core,
        Vec3::new(0.0, 0.18, 0.0),
        Vec3::new(r * 0.78, 0.26, r * 0.78),
        if lod == 0 { 4 } else { 3 },
        if lod == 0 { 8 } else { 5 },
        0.13,
        [36, 54, 35],
        [56, 78, 52],
        77,
    );

    // 2. Arching silvery sage-green lance foliage sprays.
    let n_fol = if lod == 0 { 88 } else { 36 };
    let leaf_scale = if lod == 0 { 1.08 } else { 1.56 };
    for k in 0..n_fol {
        let f = (k as f32 + 0.5) / n_fol as f32;
        let az = k as f32 * GOLDEN_ANGLE + rng.sym(0.25);
        let rr = r * (0.12 + 0.78 * f.sqrt()) * rng.range(0.82, 1.08);
        let y = (0.04 + 0.34 * (1.0 - f * 0.65) + rng.sym(0.04)).max(-0.06);
        let root = Vec3::new(az.cos() * rr * 0.65, y - 0.04, az.sin() * rr * 0.65);
        let elev = rng.range(0.22, 0.92) * (1.15 - 0.55 * f);
        let dir = Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos()).normalize();
        let len = rng.range(0.14, 0.24) * leaf_scale;
        let exp = 0.80 + 0.26 * (1.0 - f * 0.5);
        let c_b = shade_rgb(vary_rgb([46, 68, 45], &mut rng, 0.09, 0.05), exp);
        let c_m = shade_rgb(vary_rgb([68, 92, 63], &mut rng, 0.11, 0.06), exp);
        let c_t = shade_rgb(vary_rgb([88, 112, 82], &mut rng, 0.11, 0.07), exp);
        broad_leaf(
            b,
            mats.leaf,
            root,
            dir,
            Vec3::Y,
            len,
            len * 0.18,
            0.16,
            0.30,
            0.18,
            c_b,
            c_m,
            c_t,
            0.02,
            0.09,
        );
    }

    // 3. Slender upright muted lavender-blue & warm cream flower spikes rising above the mound.
    let n_spikes = if lod == 0 { 22 } else { 10 };
    for k in 0..n_spikes {
        let f = (k as f32 + 0.5) / n_spikes as f32;
        let az = k as f32 * GOLDEN_ANGLE + rng.sym(0.32);
        let rr = r * (0.14 + 0.68 * f.sqrt());
        let base = Vec3::new(az.cos() * rr, 0.22 + 0.16 * (1.0 - f), az.sin() * rr);
        let lean = Vec3::new(az.cos(), 0.0, az.sin()) * rng.range(0.06, 0.16);
        let spike_h = rng.range(0.22, 0.36);
        let tip = (base + Vec3::Y * spike_h + lean).min(Vec3::splat(h + 0.06));
        let stalk_dir = (tip - base).normalize();
        if lod == 0 {
            tube(
                b,
                mats.stem,
                base.to_array(),
                tip.to_array(),
                0.0045,
                3,
                [86, 98, 72],
            );
        }
        let is_cream = k % 5 == 0;
        let whorls = if lod == 0 { 5 } else { 3 };
        for w in 0..whorls {
            let t = 0.42 + 0.56 * (w as f32 / (whorls - 1).max(1) as f32);
            let wp = base.lerp(tip, t);
            let buds = if lod == 0 { 3 } else { 2 };
            for j in 0..buds {
                let ba = az + (w * 3 + j) as f32 * 2.1 + rng.sym(0.3);
                let bdir = (Vec3::new(ba.cos() * 0.72, 0.68, ba.sin() * 0.72) + stalk_dir * 0.25)
                    .normalize();
                let (c0, c1) = if is_cream {
                    (
                        vary_rgb([168, 162, 146], &mut rng, 0.07, 0.04),
                        vary_rgb([208, 202, 186], &mut rng, 0.08, 0.05),
                    )
                } else {
                    (
                        vary_rgb([96, 90, 142], &mut rng, 0.09, 0.05),
                        vary_rgb([146, 138, 188], &mut rng, 0.10, 0.06),
                    )
                };
                let blen = rng.range(0.038, 0.058) * if lod == 0 { 1.0 } else { 1.45 };
                diamond_leaf(
                    b,
                    mats.flower,
                    wp,
                    bdir,
                    Vec3::Y,
                    blen,
                    blen * 0.52,
                    0.12,
                    c0,
                    c1,
                    0.10,
                );
            }
        }
    }
}

const HYDRANGEA_PALETTES: [HydrangeaPalette; 4] = [
    // HYDRANGEA_ROSE: classic San Francisco sun-washed soft pink & blush rose
    HydrangeaPalette {
        seed: 0x5B10_0002,
        height_m: 0.84,
        radius_m: 0.56,
        umbel_count_near: 14,
        umbel_count_far: 7,
        bloom_deep: [148, 88, 100],
        bloom_mid: [192, 128, 140],
        bloom_lit: [224, 168, 178],
        bloom_accent: [176, 154, 146],
        leaf_dark: [24, 52, 20],
        leaf_mid: [44, 84, 32],
        leaf_tip: [66, 108, 44],
    },
    // HYDRANGEA_LAVENDER: classic Lombard soft sky-periwinkle blue & lavender
    HydrangeaPalette {
        seed: 0x5B10_0003,
        height_m: 0.88,
        radius_m: 0.58,
        umbel_count_near: 15,
        umbel_count_far: 8,
        bloom_deep: [96, 114, 166],
        bloom_mid: [138, 158, 206],
        bloom_lit: [178, 194, 232],
        bloom_accent: [164, 154, 198],
        leaf_dark: [22, 50, 20],
        leaf_mid: [42, 82, 31],
        leaf_tip: [62, 104, 42],
    },
    // HYDRANGEA_CREAM: bright antique white-cream & delicate ivory hydrangea
    HydrangeaPalette {
        seed: 0x5B10_0004,
        height_m: 0.80,
        radius_m: 0.54,
        umbel_count_near: 13,
        umbel_count_far: 7,
        bloom_deep: [174, 172, 160],
        bloom_mid: [214, 212, 202],
        bloom_lit: [238, 236, 228],
        bloom_accent: [218, 198, 202],
        leaf_dark: [22, 48, 19],
        leaf_mid: [40, 78, 30],
        leaf_tip: [60, 100, 40],
    },
    // HYDRANGEA_MAUVE: tall pastel lilac-mauve & soft dusty pink-violet
    HydrangeaPalette {
        seed: 0x5B10_0005,
        height_m: 0.94,
        radius_m: 0.60,
        umbel_count_near: 15,
        umbel_count_far: 8,
        bloom_deep: [128, 84, 102],
        bloom_mid: [168, 118, 138],
        bloom_lit: [202, 152, 172],
        bloom_accent: [158, 130, 164],
        leaf_dark: [25, 53, 21],
        leaf_mid: [46, 86, 33],
        leaf_tip: [68, 108, 44],
    },
];

/// Cook all 8 switchback botanical archetypes (16 opaque meshes total) into `PropLibrary`.
/// Called ONLY when `LibExtras::switchback_plants` is true (`--switchback-streets`).
pub(crate) fn cook(out: &mut Out) {
    let pbr = if eo_landmarks::vegetation::grass2().blade_shading {
        vegetation_models::P_BLADE_PBR
    } else {
        0
    };
    let white = [255u8; 3];
    let mats = SwitchbackMats {
        leaf: push_mat(
            out.materials,
            white,
            0.58,
            0.0,
            vegetation_models::P_MEADOW | vegetation_models::P_MEADOW_LIVE | pbr,
            0,
        ),
        core: push_mat(
            out.materials,
            white,
            0.88,
            0.0,
            vegetation_models::P_MEADOW | vegetation_models::P_MEADOW_LIVE,
            0,
        ),
        flower: push_mat(out.materials, white, 0.66, 0.0, vegetation_models::P_MEADOW, 0),
        stem: push_mat(out.materials, white, 0.86, 0.0, vegetation_models::P_MEADOW, 0),
    };

    let mut total_meshes = 0u32;
    let mut register = |out: &mut Out,
                        slot: u32,
                        lod: [f32; 4],
                        build_fn: &dyn Fn(&mut Builder, usize)| {
        build_fn(&mut out.b, 0);
        let m0 = out.finish();
        build_fn(&mut out.b, 1);
        let m1 = out.finish();
        total_meshes += 2;
        out.set(SWITCHBACK_PLANT_BASE + slot, [m0, m1, m1], lod, CAST_CASCADES, 0.08);
    };

    register(out, HEDGE_BOXWOOD_SEG, HEDGE_LOD, &|b, l| {
        build_boxwood_hedge_seg(b, &mats, l);
    });
    register(out, HEDGE_BOXWOOD_CORNER, HEDGE_LOD, &|b, l| {
        build_boxwood_corner(b, &mats, l);
    });
    for (idx, pal) in HYDRANGEA_PALETTES.iter().enumerate() {
        register(out, HYDRANGEA_ROSE + idx as u32, BUSH_LOD, &|b, l| {
            build_hydrangea_bush(b, &mats, pal, l);
        });
    }
    register(out, HILLSIDE_EVERGREEN_SHRUB, BUSH_LOD, &|b, l| {
        build_hillside_evergreen_shrub(b, &mats, l);
    });
    register(out, HILLSIDE_PERENNIAL_BUSH, BUSH_LOD, &|b, l| {
        build_hillside_perennial_bush(b, &mats, l);
    });

    out.sources.push(format!(
        "switchback terrace botanicals (--switchback-streets): {COUNT} archetypes ({total_meshes} opaque meshes) — boxwood hedges, 4 hydrangea cultivars, hillside evergreen & perennial shrubs"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_mats() -> SwitchbackMats {
        SwitchbackMats {
            leaf: 0,
            core: 1,
            flower: 2,
            stem: 3,
        }
    }

    #[test]
    fn all_eight_archetypes_have_finite_rooted_geometry_and_lighter_far_lod() {
        let mats = dummy_mats();
        let builders: Vec<(&str, Box<dyn Fn(&mut Builder, usize)>)> = vec![
            ("boxwood_seg", Box::new(|b, l| build_boxwood_hedge_seg(b, &mats, l))),
            ("boxwood_corner", Box::new(|b, l| build_boxwood_corner(b, &mats, l))),
            ("hydrangea_rose", Box::new(|b, l| build_hydrangea_bush(b, &mats, &HYDRANGEA_PALETTES[0], l))),
            ("hydrangea_lavender", Box::new(|b, l| build_hydrangea_bush(b, &mats, &HYDRANGEA_PALETTES[1], l))),
            ("hydrangea_cream", Box::new(|b, l| build_hydrangea_bush(b, &mats, &HYDRANGEA_PALETTES[2], l))),
            ("hydrangea_mauve", Box::new(|b, l| build_hydrangea_bush(b, &mats, &HYDRANGEA_PALETTES[3], l))),
            ("hillside_evergreen", Box::new(|b, l| build_hillside_evergreen_shrub(b, &mats, l))),
            ("hillside_perennial", Box::new(|b, l| build_hillside_perennial_bush(b, &mats, l))),
        ];
        assert_eq!(builders.len(), COUNT as usize);

        for (name, build_fn) in builders {
            let mut near = Builder::default();
            let mut far = Builder::default();
            build_fn(&mut near, 0);
            build_fn(&mut far, 1);

            assert!(near.cut.is_empty() && far.cut.is_empty(), "{name}: 100% opaque discard-free");
            let near_tris = near.opaque.len() / 3;
            let far_tris = far.opaque.len() / 3;
            eprintln!("switchback_plant {name}: near={near_tris} tris ({} verts), far={far_tris} tris ({} verts)", near.v.len(), far.v.len());
            assert!(near_tris >= 200 && near_tris <= 4500, "{name}: near tris={near_tris}");
            assert!(far_tris >= 80 && far_tris < near_tris, "{name}: far tris={far_tris} must be lighter than near={near_tris}");

            let mut min_y = f32::MAX;
            let mut max_y = f32::MIN;
            for v in &near.v {
                assert!(v.pos.iter().all(|c| c.is_finite()), "{name}: finite pos");
                min_y = min_y.min(v.pos[1]);
                max_y = max_y.max(v.pos[1]);
            }
            assert!(min_y <= -0.05, "{name}: must root cleanly into soil, min_y={min_y}");
            assert!(max_y >= 0.45 && max_y <= 1.25, "{name}: realistic shrub/hedge height, max_y={max_y}");
            assert!(near.opaque.iter().all(|&i| (i as usize) < near.v.len()), "{name}: valid indices");
        }
    }

    #[test]
    fn model_ids_and_shader_constants_stay_aligned() {
        use crate::props_lib2::{FERRY_BISTRO_SET, GRANT_LAMP, RENDER_MODEL_COUNT, SWITCHBACK_PLANT_BASE};
        assert_eq!(SWITCHBACK_PLANT_BASE + COUNT, GRANT_LAMP);
        assert_eq!(FERRY_BISTRO_SET as usize + 1, RENDER_MODEL_COUNT);
        let types = crate::props::pr_types_src();
        assert!(types.contains(&format!("const PR_SB_PLANT_BASE: u32 = {}u;", crate::props_lib2::SWITCHBACK_PLANT_BASE)));
        assert!(types.contains(&format!("const PR_SB_PLANT_END: u32 = {}u;", crate::props_lib2::SWITCHBACK_PLANT_BASE + COUNT)));
    }
}
