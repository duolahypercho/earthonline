//! Small verge flora, woodland groundcover, fallen mossy logs, and classic
//! Golden Gate Park pathside furniture (benches, Victorian lampposts, bollards).
//!
//! The near-plant detail pass (`eo_landmarks::vegetation::PlantDetail`, each
//! part with its `--no-` switch) changes three of them: `--ivy-albedo` the
//! woodland ivy's leaf colours, `--verge-bark` the roots' and the fallen log's
//! wood (the vegetation atlas's scanned bark on tapered limbs), and
//! `--bank-casters` the roots' sun shadow. Off, each draws as before
//! (`verge_life_before.rs` keeps the old builders for the tests). The wood is drawn by the
//! one procedural-wood path (props_lib2/wood.rs): `--verge-bark`'s mapping
//! ([`Bark::verge`]: the Monterey cypress's tint, a whole tile round every limb) or, with
//! `--plant-bark` (opt-in), the root's and the log's own bark classes ([`Bark::of`]).
use super::*;
use eo_landmarks::park_verge_life::{FORMS, Form};
use eo_landmarks::vegetation::PlantDetail;
use crate::props_lib2::wood::{BARK_PERIOD_M, BARK_TILE_U_M, Bark, BarkClass, HEARTWOOD, LimbEnd, limb};

#[cfg(test)]
#[path = "verge_life_before.rs"]
mod before;

fn radial(angle: f32) -> (Vec3, Vec3) {
    let (s, c) = angle.sin_cos();
    (Vec3::new(c, 0., s), Vec3::new(-s, 0., c))
}

fn stem(b: &mut Builder, m: u32, p: Vec3, q: Vec3, r: f32, c: [u8; 3]) {
    tube(b, m, p.to_array(), q.to_array(), r, 4, c);
}

fn disc(b: &mut Builder, m: u32, p: Vec3, radius: f32, color: [u8; 3], sides: u32) {
    let centre = point(b, m, p + Vec3::Y * (radius * 0.26), Vec3::Y, color);
    let mut ring = Vec::new();
    for i in 0..sides {
        let d = radial(TAU * i as f32 / sides as f32).0;
        ring.push(point(b, m, p + d * radius, Vec3::Y + d * 0.35, color));
    }
    for i in 0..ring.len() {
        b.tri(false, centre, ring[(i + 1) % ring.len()], ring[i]);
    }
}

fn grass(b: &mut Builder, m: u32, near: bool) {
    let start = b.v.len();
    for i in 0..if near { 15 } else { 7 } {
        let (d, s) = radial(2.40 * i as f32);
        let root = d * (0.095 * (i as f32 / 15.).sqrt());
        for j in 0..if near { 5 } else { 3 } {
            let (lean, _) = radial(3.7 * j as f32 + i as f32);
            let h = 0.028 + 0.068 * ((i * 7 + j * 3) % 13) as f32 / 12.;
            let face = if (i + j) % 6 == 0 {
                [152, 134, 76]
            } else if (i + j) % 3 == 0 {
                [76, 108, 48]
            } else {
                [92, 120, 58]
            };
            blade(
                b,
                m,
                root,
                lean * (0.12 - h) + Vec3::Y * h,
                s * 0.0026,
                Vec3::Y * 0.010,
                [42, 58, 30],
                face,
            );
        }
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.45).min(0.14).to_bits();
    }
}

fn daisy(b: &mut Builder, m_leaf: u32, m_petal: u32, near: bool) {
    let start = b.v.len();
    for i in 0..if near { 5 } else { 3 } {
        let (d, s) = radial(i as f32 * 2.4);
        let root = d * (0.095 * (i as f32 / 5.).sqrt());
        for j in 0..if near { 7 } else { 4 } {
            let (leaf, edge) = radial(j as f32 * 2.4 + i as f32);
            blade(
                b,
                m_leaf,
                root,
                leaf * 0.043 + Vec3::Y * 0.013,
                edge * 0.008,
                Vec3::Y * 0.003,
                [34, 54, 28],
                [66, 98, 48],
            );
        }
        let head = root + d * 0.011 + Vec3::Y * (0.041 + 0.012 * i as f32);
        stem(b, m_leaf, root, head, 0.0014, [76, 98, 48]);
        let pink = if i % 3 == 0 {
            [228, 194, 188]
        } else {
            [242, 236, 218]
        };
        if near {
            for j in 0..18 {
                let (ray, edge) = radial(TAU * j as f32 / 18. + i as f32);
                let l = 0.0085 + 0.002 * (j % 3) as f32;
                blade(
                    b,
                    m_petal,
                    head + ray * 0.0025,
                    ray * l + Vec3::Y * (0.0015 * (j % 2) as f32) + s * 0.0004,
                    edge * 0.0019,
                    Vec3::Y * 0.0008,
                    [196, 180, 134],
                    pink,
                );
            }
        } else {
            disc(b, m_petal, head, 0.013, pink, 9);
        }
        disc(b, m_petal, head + Vec3::Y * 0.003, 0.0048, [224, 174, 48], 9);
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.35).min(0.10).to_bits();
    }
}

fn plantain(b: &mut Builder, m: u32, near: bool) {
    let start = b.v.len();
    for i in 0..if near { 9 } else { 6 } {
        let (d, s) = radial(i as f32 * 2.40);
        let axis =
            d * (0.047 + 0.022 * (i % 3) as f32) + Vec3::Y * (0.013 + 0.006 * (i % 4) as f32);
        let root = Vec3::Y * 0.002;
        if near {
            oval(
                b,
                m,
                root,
                axis,
                s * 0.020,
                Vec3::Y,
                [[38, 60, 30], [78, 102, 50]],
                false,
            );
            for k in [-1., 0., 1.] {
                let mid = root + axis * 0.48 + s * (0.008 * k) + Vec3::Y * 0.003;
                stem(b, m, root, mid, 0.00065, [108, 122, 68]);
                stem(b, m, mid, root + axis * 0.96, 0.00053, [98, 114, 64]);
            }
        } else {
            blade(
                b,
                m,
                root,
                axis,
                s * 0.022,
                Vec3::Y * 0.004,
                [38, 58, 30],
                [76, 100, 50],
            );
        }
    }
    for i in 0..2 {
        let tip = Vec3::new(
            0.018 - 0.03 * i as f32,
            0.091 + 0.037 * i as f32,
            0.007 * i as f32,
        );
        stem(b, m, Vec3::ZERO, tip * 0.64, 0.0015, [72, 92, 46]);
        stem(b, m, tip * 0.64, tip, 0.0029, [106, 102, 58]);
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.25).min(0.08).to_bits();
    }
}

fn clover(b: &mut Builder, m_leaf: u32, m_petal: u32, near: bool) {
    let start = b.v.len();
    for i in 0..if near { 16 } else { 8 } {
        let (d, _) = radial(i as f32 * 2.4);
        let base = d * (0.14 * (i as f32 / 16.).sqrt());
        let leaf = base + d * 0.016 + Vec3::Y * (0.022 + 0.009 * (i % 3) as f32);
        stem(b, m_leaf, base, leaf, 0.0011, [68, 90, 44]);
        for j in 0..3 {
            let (ray, edge) = radial(i as f32 + j as f32 * TAU / 3.);
            let axis = ray * 0.017 + Vec3::Y * 0.006;
            blade(
                b,
                m_leaf,
                leaf,
                axis,
                edge * 0.0075,
                Vec3::Y * 0.002,
                [32, 62, 32],
                [74, 110, 56],
            );
            if near {
                let p = leaf + axis * 0.54 + Vec3::Y * 0.002;
                for sign in [-1., 1.] {
                    blade(
                        b,
                        m_leaf,
                        p,
                        axis * 0.16 + edge * 0.0045 * sign,
                        edge * 0.0009,
                        Vec3::Y * 0.0003,
                        [134, 152, 102],
                        [144, 158, 108],
                    );
                }
            }
        }
        if i % 5 == 1 {
            let crown = leaf + Vec3::Y * 0.030;
            stem(b, m_leaf, base, crown, 0.0014, [78, 102, 52]);
            ball(
                b,
                m_petal,
                crown,
                Vec3::new(0.0085, 0.0065, 0.0085),
                0.,
                3,
                [224, 218, 192],
                [130, 126, 89],
            );
            if near {
                for k in 0..9 {
                    let (ray, edge) = radial(k as f32 * 2.4);
                    blade(
                        b,
                        m_petal,
                        crown + ray * 0.004,
                        ray * 0.005 + Vec3::Y * (0.007 + 0.002 * (k % 3) as f32),
                        edge * 0.0025,
                        Vec3::Y * 0.001,
                        [166, 160, 130],
                        [236, 230, 208],
                    );
                }
            }
        }
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.32).min(0.09).to_bits();
    }
}

/// Soft, low-profile overlapping feathery Golden Gate Park grass-and-clover turf mat
/// (~3.4 m feathered disc) with uniformly woven arching blades and low cushion fronds
/// (no isolated starburst spikes) and lower triangle budget than Phase 3.
fn lawn_sward(b: &mut Builder, m_leaf: u32, m_petal: u32, lod: u32) {
    let start = b.v.len();
    let max_r = 1.72f32;
    let hash_u = |a: usize, c: usize, salt: u32| -> f32 {
        eo_landmarks::vegetation::hash(a as i64, c as i64, salt) as f32
    };

    // Layer A: Gracefully curved 2-triangle hero arching grass blades (LOD0 only).
    // Low mowed profile arching outward across the turf with terrain-matched sunlit roots.
    if lod == 0 {
        for hi in 0..72usize {
            let frac = (hi as f32 + 0.5) / 72.0;
            let rad = max_r * 0.92 * frac.sqrt() * (0.88 + 0.18 * hash_u(hi, 1, 7051));
            let pos_ang = hi as f32 * 2.399963 + 0.42 * hash_u(hi, 2, 7052);
            let cx = pos_ang.cos() * rad;
            let cz = pos_ang.sin() * rad;
            let rim = (rad / max_r).clamp(0.0, 1.0);
            let rim_h = 1.0 - 0.46 * rim * rim;

            let (dir, side) = radial(hash_u(hi, 3, 7053) * TAU);
            let root = Vec3::new(cx, -0.006, cz);
            let h = (0.032 + 0.028 * hash_u(hi, 4, 7054)) * rim_h;
            let reach = (0.056 + 0.050 * hash_u(hi, 5, 7055)) * (0.80 + 0.24 * rim_h);
            let hw = 0.0082 + 0.0042 * hash_u(hi, 6, 7056);
            let mid = root + dir * (reach * 0.54) + Vec3::Y * (h * 0.84);
            let tip = root + dir * reach + Vec3::Y * (h * 0.86);

            let n_up = (Vec3::Y * 0.96 + dir * 0.16).normalize();
            let tone = 0.92 + 0.18 * hash_u(hi, 8, 7058);
            let warm = hash_u(hi, 9, 7059);
            let tint = [tone * (0.96 + 0.10 * warm), tone, tone * (1.03 - 0.08 * warm)];
            let c_root = scale_rgb([84, 108, 50], tint);
            let c_mid = scale_rgb([112, 138, 62], tint);
            let c_tip = scale_rgb([142, 166, 76], tint);

            // Asymmetric 4-vertex curved blade (2 tris): root-L, root-R, mid-arch, drooping tip.
            let i0 = point_uv(b, m_leaf, root - side * hw, n_up, [0.0, 0.0], c_root);
            let i1 = point_uv(b, m_leaf, root + side * hw, n_up, [1.0, 0.0], c_root);
            let i2 = point_uv(b, m_leaf, mid + side * (hw * 0.36), n_up, [0.65, 0.58], c_mid);
            let i3 = point_uv(b, m_leaf, tip, n_up, [0.5, 1.0], c_tip);
            b.tri(false, i0, i1, i2);
            b.tri(false, i0, i2, i3);
        }
    }

    // Layer B: Dense interlocking 3-blade feathery grass mini-sprays weaving a continuous velvet sward.
    // 220 sprays * 3 crossing blades = 660 blades at LOD0 (3.5x higher density at lower GPU cost!).
    let (spray_count, per_spray, width_gain) = match lod {
        0 => (220usize, 3usize, 1.0f32),
        1 => (64, 2, 1.52),
        _ => (23, 2, 2.20),
    };
    for si in 0..spray_count {
        let frac = (si as f32 + 0.45) / spray_count as f32;
        let rad = max_r * frac.sqrt() * (0.90 + 0.15 * hash_u(si, 1, 7101));
        let pos_ang = si as f32 * 2.399963 + 0.30 * hash_u(si, 2, 7102);
        let sx = pos_ang.cos() * rad;
        let sz = pos_ang.sin() * rad;
        let rim = (rad / max_r).clamp(0.0, 1.0);
        // Smooth quadratic height taper toward disc rim so overlapping mats weave seamlessly.
        let rim_h = 1.0 - 0.50 * rim * rim;

        let species = hash_u(si, 7, 7115);
        let tone = 0.90 + 0.22 * hash_u(si, 8, 7103);
        let warm = hash_u(si, 9, 7104);
        let tint = [
            tone * (0.95 + 0.11 * warm),
            tone,
            tone * (1.03 - 0.08 * warm),
        ];
        // Calibrated 1:1 to sunlit Golden Gate Park turf albedo so roots never read as dark speckles.
        let (c_root, c_tip) = if species < 0.10 {
            // Subtle sun-cured golden-olive meadow blade.
            (scale_rgb([98, 110, 56], tint), scale_rgb([154, 158, 82], tint))
        } else if species < 0.26 {
            // Fresh coastal ryegrass / fescue blade.
            (scale_rgb([72, 100, 46], tint), scale_rgb([124, 152, 68], tint))
        } else {
            // Lush sunlit cool-season park turf with soft root-to-tip warmth.
            (scale_rgb([84, 108, 50], tint), scale_rgb([138, 162, 74], tint))
        };

        let base_yaw = hash_u(si, 3, 7110) * TAU;
        for bi in 0..per_spray {
            let salt = 7120 + (bi as u32) * 17;
            let b_ang = base_yaw + (bi as f32) * (TAU / per_spray as f32) + (hash_u(si, bi + 10, salt) - 0.5) * 0.72;
            let (dir, side) = radial(b_ang);
            let jitter_r = 0.010 + 0.032 * hash_u(si, bi + 20, salt + 1);
            let root = Vec3::new(sx + dir.x * jitter_r, -0.006, sz + dir.z * jitter_r);
            // Low mowed turf profile (2.4..5.4 cm tall) fanning sideways (5.0..10.5 cm reach).
            let h = (0.024 + 0.030 * hash_u(si, bi + 30, salt + 2)) * rim_h;
            let reach = (0.050 + 0.056 * hash_u(si, bi + 40, salt + 3)) * (0.78 + 0.26 * rim_h);
            let hw = (0.0076 + 0.0052 * hash_u(si, bi + 50, salt + 4)) * width_gain;
            let tip = root + dir * reach + Vec3::Y * h;
            let n_up = (Vec3::Y * 0.96 + dir * 0.16).normalize();

            let i0 = point_uv(b, m_leaf, root - side * hw, n_up, [0.0, 0.0], c_root);
            let i1 = point_uv(b, m_leaf, root + side * hw, n_up, [1.0, 0.0], c_root);
            let i2 = point_uv(b, m_leaf, tip, n_up, [0.5, 1.0], c_tip);
            b.tri(false, i0, i1, i2);
        }
    }

    // Layer C: Delicate 1:1 white-clover trifoliates & occasional tiny English lawn daisies at LOD0.
    if lod == 0 {
        for ci in 0..10usize {
            let frac = (ci as f32 + 0.5) / 10.0;
            let rad = max_r * 0.76 * frac.sqrt();
            let ang = ci as f32 * 2.399963 + 0.75;
            let clover_pos = Vec3::new(ang.cos() * rad, 0.018, ang.sin() * rad);
            for j in 0..3 {
                let (ray, edge) = radial(ang + j as f32 * TAU / 3.0);
                blade(
                    b,
                    m_leaf,
                    clover_pos,
                    ray * 0.016 + Vec3::Y * 0.005,
                    edge * 0.0072,
                    Vec3::Y * 0.002,
                    [74, 106, 48],
                    [112, 144, 66],
                );
            }
            if ci == 1 || ci == 6 {
                let head = clover_pos + Vec3::Y * 0.020;
                for k in 0..6 {
                    let (ray, edge) = radial(k as f32 * (TAU / 6.0));
                    blade(
                        b,
                        m_petal,
                        head + ray * 0.003,
                        ray * 0.009 + Vec3::Y * 0.002,
                        edge * 0.0024,
                        Vec3::Y * 0.001,
                        [224, 222, 210],
                        [246, 244, 234],
                    );
                }
                ball(
                    b,
                    m_petal,
                    head + Vec3::Y * 0.001,
                    Vec3::new(0.0038, 0.0024, 0.0038),
                    0.0,
                    2,
                    [214, 180, 44],
                    [170, 136, 32],
                );
            }
        }
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.50).min(0.09).to_bits();
    }
}

/// Wind-drifted Golden Gate Park fallen Blue Gum eucalyptus leaves (curved sickle blades),
/// curled bark ribbons, and fine woody twigs resting along shaded path shoulders and
/// Conservatory step/promenade margins (~1.15 m irregular scatter, zero wind sway).
fn leaf_litter(b: &mut Builder, m_bark: u32, m_leaf: u32, near: bool) {
    let hash_u = |a: usize, c: usize, salt: u32| -> f32 {
        eo_landmarks::vegetation::hash(a as i64, c as i64, salt) as f32
    };
    // 1. Authentic SF Blue Gum (*Eucalyptus globulus*) sickle-shaped dried leaves (10.5..19.5 cm).
    let leaves = if near { 20usize } else { 8usize };
    let leaf_palette: [([u8; 3], [u8; 3]); 4] = [
        ([146, 132, 98], [186, 170, 128]), // sun-bleached parchment / silvery-tan eucalyptus
        ([140, 106, 56], [178, 138, 72]),  // golden eucalyptus ochre-straw
        ([118, 72, 42], [154, 96, 56]),    // warm russet-cinnamon
        ([96, 98, 62], [134, 132, 84]),    // weathered sage-olive dried leaf
    ];
    for k in 0..leaves {
        let frac = (k as f32 + 0.35) / leaves as f32;
        let rad = 0.52 * frac.sqrt() * (0.72 + 0.46 * hash_u(k, 1, 7801));
        let ang = k as f32 * 2.399963 + 0.6 * hash_u(k, 2, 7802);
        // Flush on path-verge soil (7..14 mm) with natural dry-leaf arch.
        let base = Vec3::new(
            ang.cos() * rad,
            0.007 + 0.007 * hash_u(k, 3, 7803),
            ang.sin() * rad,
        );
        let yaw = hash_u(k, 4, 7804) * TAU;
        let (dir, side) = radial(yaw);
        let len = (0.095 + 0.085 * hash_u(k, 5, 7805)) * if near { 1.0 } else { 1.25 };
        let hw = (0.012 + 0.0065 * hash_u(k, 6, 7806)) * if near { 1.0 } else { 1.35 };
        // Characteristic eucalyptus crescent hook to one side + crisp dry-leaf arch.
        let hook = if k % 2 == 0 { 1.0 } else { -1.0 } * len * (0.20 + 0.16 * hash_u(k, 7, 7807));
        let curl = 0.008 + 0.012 * hash_u(k, 8, 7808);
        let (c_base, c_tip) = leaf_palette[k % leaf_palette.len()];
        let n_up = (Vec3::Y * 0.92 + side * (0.22 * hook.signum())).normalize();
        let p0 = base;
        let p_mid = base + dir * (len * 0.48) + side * (hook * 0.45) + Vec3::Y * curl;
        let p_tip = base + dir * len + side * hook + Vec3::Y * (curl * 0.25);
        let i0 = point_uv(b, m_leaf, p0 - side * (hw * 0.42), n_up, [0.2, 0.0], c_base);
        let i1 = point_uv(b, m_leaf, p0 + side * (hw * 0.42), n_up, [0.8, 0.0], c_base);
        if near {
            let i2 = point_uv(b, m_leaf, p_mid - side * hw, n_up, [0.05, 0.5], c_tip);
            let i3 = point_uv(b, m_leaf, p_mid + side * hw, n_up, [0.95, 0.5], c_tip);
            let i4 = point_uv(b, m_leaf, p_tip, n_up, [0.5, 1.0], c_tip);
            b.tri(false, i0, i1, i2);
            b.tri(false, i1, i3, i2);
            b.tri(false, i2, i3, i4);
        } else {
            let i2 = point_uv(b, m_leaf, p_tip, n_up, [0.5, 1.0], c_tip);
            b.tri(false, i0, i1, i2);
        }
    }

    // 2. Curled sloughed eucalyptus / redwood bark ribbons resting flush along the curb & dirt shoulder.
    let strips = if near { 5usize } else { 2usize };
    for k in 0..strips {
        let ang = k as f32 * 1.95 + 0.4;
        let rad = 0.14 + 0.30 * hash_u(k, 21, 7820);
        let base = Vec3::new(ang.cos() * rad, 0.004, ang.sin() * rad);
        let (dir, side) = radial(hash_u(k, 22, 7821) * TAU);
        let len = 0.095 + 0.095 * hash_u(k, 23, 7822);
        let hw = 0.013 + 0.009 * hash_u(k, 24, 7823);
        let arch = 0.012 + 0.012 * hash_u(k, 25, 7824);
        let c_dark = if k % 2 == 0 { [112, 98, 80] } else { [104, 68, 46] };
        let c_lit = if k % 2 == 0 { [158, 142, 118] } else { [146, 98, 66] };
        let n_up = (Vec3::Y * 0.90 + dir * 0.18).normalize();
        let p0 = base;
        let p1 = base + dir * (len * 0.52) + Vec3::Y * arch;
        let p2 = base + dir * len + Vec3::Y * 0.004;
        let i0 = point_uv(b, m_bark, p0 - side * hw, n_up, [0.0, 0.0], c_dark);
        let i1 = point_uv(b, m_bark, p0 + side * hw, n_up, [1.0, 0.0], c_dark);
        let i2 = point_uv(b, m_bark, p1 - side * (hw * 0.9), n_up, [0.0, 0.5], c_lit);
        let i3 = point_uv(b, m_bark, p1 + side * (hw * 0.9), n_up, [1.0, 0.5], c_lit);
        let i4 = point_uv(b, m_bark, p2 - side * (hw * 0.65), n_up, [0.0, 1.0], c_dark);
        let i5 = point_uv(b, m_bark, p2 + side * (hw * 0.65), n_up, [1.0, 1.0], c_dark);
        b.tri(false, i0, i1, i2);
        b.tri(false, i1, i3, i2);
        b.tri(false, i2, i3, i4);
        b.tri(false, i3, i5, i4);
    }

    // 3. Fine weathered woody twigs.
    let twigs = if near { 4usize } else { 1usize };
    for k in 0..twigs {
        let ang = k as f32 * 2.25 + 1.3;
        let rad = 0.12 + 0.30 * hash_u(k, 31, 7830);
        let p0 = Vec3::new(ang.cos() * rad, 0.006, ang.sin() * rad);
        let (dir, side) = radial(hash_u(k, 32, 7831) * TAU);
        let len = 0.13 + 0.12 * hash_u(k, 33, 7832);
        let p1 = p0 + dir * (len * 0.55) + side * (0.015 * if k % 2 == 0 { 1.0 } else { -1.0 }) + Vec3::Y * 0.007;
        let p2 = p0 + dir * len + Vec3::Y * 0.004;
        let col = if k % 2 == 0 { [98, 82, 62] } else { [122, 104, 80] };
        tube(b, m_bark, p0.to_array(), p1.to_array(), 0.0040, 3, col);
        tube(b, m_bark, p1.to_array(), p2.to_array(), 0.0026, 3, col);
        if near && k < 2 {
            let fork = p1 + (dir * 0.55 + side * 0.65).normalize() * (len * 0.38) + Vec3::Y * 0.005;
            tube(b, m_bark, p1.to_array(), fork.to_array(), 0.0022, 3, col);
        }
    }
}

/// Compact curved 6-triangle ivy / sorrel leaf with central crease, upturned
/// lobes, dipping tip, and blade UVs for micro-vein shading without heavy vertex cost.
fn ivy_leaf(
    b: &mut Builder,
    mat: u32,
    base: Vec3,
    dir: Vec3,
    side: Vec3,
    len: f32,
    hw: f32,
    lift: f32,
    root_c: [u8; 3],
    mid_c: [u8; 3],
    tip_c: [u8; 3],
) {
    let up = Vec3::Y;
    let p0 = base;
    let p_m = base + dir * (len * 0.48) + up * (lift * 0.85);
    let p_l = base + dir * (len * 0.38) - side * hw + up * (lift * 1.15);
    let p_r = base + dir * (len * 0.38) + side * hw + up * (lift * 1.15);
    let p_tl = base + dir * (len * 0.76) - side * (hw * 0.56) + up * (lift * 0.65);
    let p_tr = base + dir * (len * 0.76) + side * (hw * 0.56) + up * (lift * 0.65);
    let p_tip = base + dir * len + up * (lift * 0.15);
    let n_l = (up * 0.90 - side * 0.24 + dir * 0.14).normalize();
    let n_r = (up * 0.90 + side * 0.24 + dir * 0.14).normalize();
    let n_m = (up * 0.95 + dir * 0.20).normalize();
    let base_i = b.v.len() as u32;
    point_uv(b, mat, p0, n_m, [0.5, 0.0], root_c);
    point_uv(b, mat, p_l, n_l, [0.04, 0.40], mid_c);
    point_uv(b, mat, p_m, n_m, [0.5, 0.48], mid_c);
    point_uv(b, mat, p_r, n_r, [0.96, 0.40], mid_c);
    point_uv(b, mat, p_tl, n_l, [0.18, 0.78], tip_c);
    point_uv(b, mat, p_tr, n_r, [0.82, 0.78], tip_c);
    point_uv(b, mat, p_tip, n_m, [0.5, 1.0], tip_c);
    for tri in [
        [0, 1, 2],
        [0, 2, 3],
        [1, 4, 2],
        [2, 5, 3],
        [4, 6, 2],
        [2, 6, 5],
    ] {
        b.tri(false, base_i + tri[0], base_i + tri[1], base_i + tri[2]);
    }
}

// ---------------------------------------------------------------- `--ivy-albedo`

/// The ivy row's leaf colours, linear: eo-props `data/sf-ground-plants-v1.json`,
/// species `ivy`, `leaf_srgb` [52, 74, 44], [60, 84, 50], [74, 98, 58]. The
/// colours' source is the row's own cited sources (its `sources`: Wikipedia,
/// Hedera canariensis, "glossy dark green"), a description, not a measurement.
fn ivy_leaf_lin() -> Vec<[f32; 3]> {
    use eo_props::ground_plants::species;
    let row = &species::table()[species::index("ivy").expect("the ground-plants table's ivy row")];
    row.leaf_srgb.iter().map(|&c| species::lin3(c)).collect()
}

/// eo-props ground_plants/generator.rs `vary`: a colour's value times `1 + v`, its red
/// times `1 + h` and its blue `1 - h`.
fn vary(c: [f32; 3], v: f32, h: f32) -> [f32; 3] {
    let k = 1.0 + v;
    [c[0] * k * (1.0 + h), c[1] * k, c[2] * k * (1.0 - h)]
}

/// A draw in `-a..a` for runner `runner` (its leaf `leaf`, or the runner itself with
/// `None`), the same near and far: a hash of the three (vegetation_models.rs `hash3`'s
/// mixing, written here so the library's key, which hashes this file, covers it).
fn ivy_sym(runner: usize, leaf: Option<usize>, salt: u32, a: f32) -> f32 {
    let leaf = leaf.map_or(u32::MAX, |l| l as u32);
    let mut h = (runner as u32).wrapping_mul(0x8da6_b343) ^ leaf.wrapping_mul(0xd816_3841) ^ salt.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    a * (2.0 * (h & 0xff_ffff) as f32 / 16_777_215.0 - 1.0)
}

/// A runner's colour (linear) by the table's wall-ivy rule (eo-props ground_plants/generator.rs
/// `vine`: one colour for the plant, `base = leaf_colour(sp, r)`, a row colour with its value
/// 1 +/- 0.12 and its red against blue +/- 0.05). INFERRED, this model's choices and not the
/// vine's: each runner counts as a plant, and the runners take the row's colours in turn
/// where the vine picks one at random, because this mat is one mesh drawn at every patch and
/// so every patch shows all three. (The vine's brighter young leaves at a runner's tip and
/// its regional dry share are not drawn.)
fn ivy_runner_colour(row: &[[f32; 3]], runner: usize) -> [f32; 3] {
    vary(row[runner % row.len()], ivy_sym(runner, None, 1, 0.12), ivy_sym(runner, None, 2, 0.05))
}

/// A leaf's colour (linear) on a runner of colour `base`, by the same rule (generator.rs
/// `vine`: each leaf `leaf_c(sp, r, base, 0.14, 0.05)`, its value 1 +/- 0.14 and its red
/// against blue +/- 0.05 round its plant's).
fn ivy_leaf_colour(base: [f32; 3], runner: usize, leaf: usize) -> [f32; 3] {
    vary(base, ivy_sym(runner, Some(leaf), 3, 0.14), ivy_sym(runner, Some(leaf), 4, 0.05))
}

// ---------------------------------------------------------------- `--verge-bark`, `--plant-bark`

/// A limb in the verge's bark: [`limb`] with no wind weights (the roots and the log lie still).
fn bark_limb(b: &mut Builder, bark: &Bark, pts: &[Vec3], radii: &[f32], sides: u32, end: LimbEnd) {
    limb(b, bark, pts, radii, sides, end, None);
}

/// Lush natural-scale San Francisco coastal English ivy & redwood sorrel woodland
/// groundcover mat (~2.1 m irregular diameter) with glossy dark coastal ivy leaves,
/// trailing woody vines, and delicate understory sword-fern tufts.
/// (`--ivy-albedo`, `detail.ivy_albedo`) the leaves in the ground-plants table's ivy
/// colours ([`ivy_leaf_lin`]) by its wall ivy's rule: a colour per runner
/// ([`ivy_runner_colour`]), each leaf varied round it ([`ivy_leaf_colour`]); off, the
/// near-black hand-set greens. The runners' wood and the fernlets keep their colours.
fn woodland_ivy(b: &mut Builder, m_leaf: u32, m_wood: u32, near: bool, detail: PlantDetail) {
    let ivy = detail.ivy_albedo.then(ivy_leaf_lin);
    let start = b.v.len();
    let runners = if near { 7 } else { 5 };
    for r_idx in 0..runners {
        let runner_c = ivy.as_deref().map(|row| ivy_runner_colour(row, r_idx));
        let a0 = r_idx as f32 * 2.39996 + 0.35;
        let (dir, side) = radial(a0);
        let reach = 0.64 + 0.42 * (0.5 + 0.5 * (r_idx as f32 * 2.13).sin());
        let p0 = dir * 0.08 + Vec3::Y * 0.018;
        let p1 = dir * (reach * 0.52) + side * (0.13 * (r_idx as f32 * 1.7).sin()) + Vec3::Y * 0.044;
        let p2 = dir * reach + side * (0.18 * (r_idx as f32 * 2.3).cos()) + Vec3::Y * 0.020;
        if near {
            tube(b, m_wood, p0.to_array(), p1.to_array(), 0.0065, 3, [54, 48, 34]);
            tube(b, m_wood, p1.to_array(), p2.to_array(), 0.0042, 3, [62, 56, 38]);
        }
        let leaves = if near { 9 } else { 5 };
        for k in 0..leaves {
            let t = (k as f32 + 0.18) / leaves as f32;
            let anchor = if t < 0.5 {
                p0.lerp(p1, t * 2.0)
            } else {
                p1.lerp(p2, (t - 0.5) * 2.0)
            };
            let spread_a = a0 + (if k % 2 == 0 { 0.85 } else { -0.85 }) + 0.35 * (k as f32 * 1.9).sin();
            let (ldir, lside) = radial(spread_a);
            let petiole = anchor + Vec3::Y * (0.024 + 0.062 * (1.0 - 0.42 * t) * (0.6 + 0.4 * (k as f32 * 2.7).cos().abs()));
            // Real SF coastal English ivy leaf blade length: 7.5-12 cm.
            let len = (0.075 + 0.044 * (0.5 + 0.5 * (k as f32 * 3.1 + r_idx as f32).sin()))
                * if near { 1.0 } else { 1.32 };
            let hw = len * 0.56;
            let (root_c, mid_c, tip_c) = if let Some(base) = runner_c {
                // The leaf's colour round its runner's ([`ivy_leaf_colour`]); its base 0.85 of
                // it and the rest the colour. The vine's leaf fan is 0.85 of the colour at its
                // centre, a quarter radius from the petiole, and the colour at its rim
                // (generator.rs `vine`: `g.fan(.., mul(c, 0.85), c, ..)`); this leaf has no
                // centre vertex, so its base, the nearest to the fan's, takes the 0.85 (INFERRED).
                let c = ivy_leaf_colour(base, r_idx, k);
                let srgb = |c: [f32; 3]| c.map(crate::props_lib2::to_srgb8);
                (srgb(c.map(|x| x * 0.85)), srgb(c), srgb(c))
            } else {
                let shade = 0.68 + 0.36 * (0.5 + 0.5 * ((r_idx * 7 + k * 3) as f32 * 1.37).sin());
                let root_c = scale_rgb([14, 34, 16], [shade, shade, shade]);
                let mid_c = scale_rgb([22, 52, 22], [shade, shade, shade]);
                let tip_c = if (r_idx + k) % 4 == 0 {
                    scale_rgb([44, 78, 30], [shade, shade, shade])
                } else {
                    scale_rgb([30, 62, 24], [shade, shade, shade])
                };
                (root_c, mid_c, tip_c)
            };
            if near {
                let lift = 0.020 + 0.018 * (k % 3) as f32;
                ivy_leaf(b, m_leaf, petiole, ldir, lside, len, hw, lift, root_c, mid_c, tip_c);
            } else {
                blade(
                    b,
                    m_leaf,
                    petiole,
                    ldir * len + Vec3::Y * 0.020,
                    lside * hw,
                    Vec3::Y * 0.014,
                    root_c,
                    tip_c,
                );
            }
        }
    }
    // Layered woodland fernlets & mossy groundcover fronds woven through the ivy carpet.
    for k in 0..if near { 11 } else { 6 } {
        let (d, s) = radial(k as f32 * 2.40 + 0.9);
        let r = 0.06 + 0.48 * (k as f32 / 11.0).sqrt();
        let len = (0.18 + 0.12 * (k % 3) as f32 * 0.5) * if near { 1.0 } else { 1.25 };
        blade(
            b,
            m_leaf,
            d * r + Vec3::Y * 0.012,
            d * len + Vec3::Y * (0.075 + 0.048 * (k % 2) as f32),
            s * if near { 0.052 } else { 0.076 },
            Vec3::Y * 0.016,
            [18, 42, 18],
            if k % 3 == 0 { [54, 92, 34] } else { [40, 76, 30] },
        );
    }
    for v in &mut b.v[start..] {
        v.pad = ((v.pos[1] - 0.02).max(0.0) * 0.22).min(0.05).to_bits();
    }
}

/// Weathered mossy fallen eucalyptus / Monterey cypress woodland log (~2.25 m long)
/// with flared butt root knot, broken forked side limb, peeling silver-tan bark strips,
/// plush olive moss pillows, and small woodland sword-fern shoots tucked beside it.
/// (`--verge-bark`, `detail.verge_bark` with `atlas`) the wood in the atlas bark: the
/// spine ([`log_spine_bark`]), the forked limb and stub tapered ([`bark_limb`], broken
/// heartwood ends), the sloughed strips; the end caps stay flat heartwood (`m_bark`).
fn fallen_log(b: &mut Builder, m_bark: u32, m_moss: u32, near: bool, detail: PlantDetail, atlas: Option<&Bark>) {
    let atlas = atlas.filter(|_| detail.verge_bark);
    let segs = if near { 11usize } else { 5usize };
    let sides = if near { 12usize } else { 7usize };
    let first = b.v.len() as u32;
    let spine = |t: f32| {
        let z = -1.12 + 2.25 * t;
        let x = 0.095 * (PI * t * 1.15).sin();
        let butt_flare = 0.038 * (1.0 - (t / 0.22).clamp(0.0, 1.0)).powi(2);
        let r = (0.118 * (1.0 - 0.26 * t) + butt_flare) * (1.0 + 0.08 * (t * 11.0).sin());
        let y = r * 0.64 - 0.036;
        (Vec3::new(x, y, z), r)
    };
    if let Some(a) = atlas {
        log_spine_bark(b, a, m_bark, &spine, sides as u32, near);
    } else {
        log_spine(b, m_bark, &spine, segs, sides, first);
    }
    // Broken forked weathered eucalyptus side limb & smaller stub branching off the main trunk.
    let (fork_c, fork_r) = spine(0.56);
    let fork_mid = fork_c + Vec3::new(0.28, 0.08, 0.24);
    let fork_tip = fork_c + Vec3::new(0.54, 0.02, 0.44);
    if let Some(a) = atlas {
        // one limb tapering from the first piece's radius to the second's, its end broken
        let radii = [fork_r * 0.56, fork_r * 0.34, fork_r * 0.34];
        bark_limb(b, a, &[fork_c, fork_mid, fork_tip], &radii, if near { 7 } else { 5 }, LimbEnd::Broken(m_bark));
    } else {
        tube(b, m_bark, fork_c.to_array(), fork_mid.to_array(), fork_r * 0.56, if near { 7 } else { 4 }, [126, 112, 92]);
        tube(b, m_bark, fork_mid.to_array(), fork_tip.to_array(), fork_r * 0.34, if near { 6 } else { 4 }, [144, 126, 100]);
    }
    if near {
        let (stub_c, stub_r) = spine(0.28);
        let stub_end = stub_c + Vec3::new(-0.22, 0.14, 0.12);
        if let Some(a) = atlas {
            bark_limb(b, a, &[stub_c, stub_end], &[stub_r * 0.42; 2], 6, LimbEnd::Broken(m_bark));
        } else {
            tube(b, m_bark, stub_c.to_array(), stub_end.to_array(), stub_r * 0.42, 6, [118, 102, 82]);
        }
    }
    // Plush moss cushions hugging top of log + peeled bark strips & ferns beside base.
    for k in 0..if near { 5 } else { 2 } {
        let t = 0.16 + 0.17 * k as f32;
        let (c, r) = spine(t);
        ball(
            b,
            m_moss,
            c + Vec3::new(0.025 * (k as f32 - 2.0), r * 0.72, 0.0),
            Vec3::new(r * 0.88, r * 0.38, 0.22 + 0.05 * (k % 2) as f32),
            0.0,
            if near { 4 } else { 3 },
            [68, 102, 36],
            [30, 58, 22],
        );
    }
    if near {
        // Curled sloughed eucalyptus bark strips resting alongside the log.
        for k in 0..4 {
            let side_s = if k % 2 == 0 { 1.0 } else { -1.0 };
            let (c, r) = spine(0.20 + 0.21 * k as f32);
            let root = Vec3::new(c.x + side_s * (r + 0.065), 0.012, c.z);
            let (axis, across) = (Vec3::new(side_s * 0.10, 0.028, 0.28 - 0.03 * k as f32), Vec3::new(0.038, 0.012, 0.0));
            let from = b.v.len();
            blade(b, m_bark, root, axis, across, Vec3::Y * 0.018, [86, 54, 40], [134, 102, 78]);
            if let Some(a) = atlas {
                // the strip's own size in the cell: its width across the tiles, its length
                // along the period (blade UVs: u 0..1 across, v 0..1 along)
                let (wide, long) = (2.0 * across.length() / BARK_TILE_U_M, axis.length() / BARK_PERIOD_M);
                let uv: Vec<[f32; 2]> = b.v[from..].iter().map(|v| v.uv.map(|c| c as f32 / 65535.0)).collect();
                a.paint(b, from, |j, _| [uv[j][0] * wide, uv[j][1] * long]);
            }
        }
        // Small woodland sword-fern fronds emerging from the damp hollow beside the log.
        for k in 0..7 {
            let (c, r) = spine(0.14 + 0.12 * k as f32);
            let side_s = if k % 2 == 0 { -1.0 } else { 1.0 };
            let dir = Vec3::new(side_s * 0.82, 0.0, 0.55 * ((k as f32 - 3.0) * 0.35)).normalize();
            let across = Vec3::new(-dir.z, 0.0, dir.x);
            blade(
                b,
                m_moss,
                Vec3::new(c.x + side_s * (r * 0.85), 0.008, c.z),
                dir * (0.28 + 0.08 * (k % 2) as f32) + Vec3::Y * (0.20 + 0.06 * (k % 3) as f32),
                across * 0.054,
                Vec3::Y * 0.020,
                [24, 54, 20],
                [56, 102, 36],
            );
        }
    }
}

/// (`--verge-bark`) The log's spine in the atlas bark: whole tiles round (by its mean
/// radius), a seam column, and its 2.25 m in whole periods of the bark (five), the rings
/// at every period (near: and half way) and a pair at each period's end (the bark's v
/// wraps there, as eo-props arbor/mesh.rs `tube` splits a ring). The scan carries the
/// bark's own light and dark, so the vertex colour is the tint alone (its moss the
/// cushions'). The end caps are the flat heartwood of [`log_spine`] on `m_flat`.
fn log_spine_bark(b: &mut Builder, a: &Bark, m_flat: u32, spine: &dyn Fn(f32) -> (Vec3, f32), sides: u32, near: bool) {
    let ring_at = |t: f32, ang: f32| {
        let (c, r_base) = spine(t);
        let (sn, cs) = ang.sin_cos();
        let flute = 1.0 + 0.095 * (ang * 5.0 + t * 4.5).sin() + 0.05 * (ang * 9.0 - t * 6.0).cos();
        let r = r_base * flute;
        c + Vec3::new(cs * r, sn * r * 0.92, 0.0)
    };
    let periods = (2.25 / BARK_PERIOD_M).round() as u32;
    let per_period = if near { 2 } else { 1 };
    let segs = periods * per_period;
    // (t, v) of each ring
    let mut rows: Vec<(f32, f32)> = Vec::new();
    for s in 0..=segs {
        let t = s as f32 / segs as f32;
        if s > 0 && s % per_period == 0 {
            rows.push((t, 1.0));
            if s < segs {
                rows.push((t, 0.0));
            }
        } else {
            rows.push((t, (s % per_period) as f32 / per_period as f32));
        }
    }
    let mean_r = (0..=segs).map(|s| spine(s as f32 / segs as f32).1).sum::<f32>() / (segs + 1) as f32;
    let tiles = a.tiles_round(mean_r);
    let first = b.v.len() as u32;
    let e = 1e-3;
    for &(t, v) in &rows {
        for k in 0..=sides {
            let ang = TAU * (k % sides) as f32 / sides as f32;
            let p = ring_at(t, ang);
            let dk = ring_at(t, ang + e) - ring_at(t, ang - e);
            let dt = ring_at((t + e).min(1.0), ang) - ring_at((t - e).max(0.0), ang);
            let n = dk.cross(dt).normalize_or_zero();
            b.vert(p.to_array(), n.to_array(), a.uv(tiles * k as f32 / sides as f32, v), a.colour(p.y), a.m);
        }
    }
    let per = sides + 1;
    for j in 0..rows.len() as u32 - 1 {
        if rows[j as usize].1 == 1.0 && rows[j as usize + 1].1 == 0.0 {
            continue;
        }
        for k in 0..sides {
            let i = first + j * per + k;
            b.tri(false, i, i + 1, i + per + 1);
            b.tri(false, i, i + per + 1, i + per);
        }
    }
    // Weathered pale heartwood broken end-caps (flat, as before).
    for (t, normal_z) in [(0.0f32, -1.0f32), (1.0, 1.0)] {
        let (center, _) = spine(t);
        let n = Vec3::new(0.0, 0.08, normal_z).normalize();
        let ctr = point(b, m_flat, center + Vec3::Z * (normal_z * 0.035), n, HEARTWOOD.0);
        let ring_start = b.v.len() as u32;
        for k in 0..sides {
            point(b, m_flat, ring_at(t, TAU * k as f32 / sides as f32), n, HEARTWOOD.1);
        }
        for k in 0..sides {
            let (i, c) = (ring_start + k, ring_start + (k + 1) % sides);
            if normal_z > 0.0 {
                b.tri(false, ctr, i, c);
            } else {
                b.tri(false, ctr, c, i);
            }
        }
    }
}

/// The log's spine and end caps as drawn before the near-plant detail pass: flat
/// silver-brown bark, mossy olive on top, on the flat `m_bark`.
fn log_spine(b: &mut Builder, m_bark: u32, spine: &dyn Fn(f32) -> (Vec3, f32), segs: usize, sides: usize, first: u32) {
    let mut ring_pts: Vec<Vec<(Vec3, [u8; 3])>> = Vec::with_capacity(segs + 1);
    for s in 0..=segs {
        let t = s as f32 / segs as f32;
        let (c, r_base) = spine(t);
        let mut row = Vec::with_capacity(sides);
        for k in 0..sides {
            let a = TAU * k as f32 / sides as f32;
            let (sn, cs) = a.sin_cos();
            let flute = 1.0 + 0.095 * (a * 5.0 + t * 4.5).sin() + 0.05 * (a * 9.0 - t * 6.0).cos();
            let r = r_base * flute;
            let p = c + Vec3::new(cs * r, sn * r * 0.92, 0.0);
            // Weathered coastal silver-brown eucalyptus/cypress bark, mossy olive on top.
            let moss_patch = (0.5 + 0.5 * (t * 7.4 + a * 1.7).sin()) * ((sn - 0.12) / 0.68).clamp(0.0, 1.0);
            let bark = mix_rgb([96, 82, 68], [156, 136, 112], 0.5 + 0.5 * (a * 6.0 + t * 9.0).cos());
            let bark = if sn < -0.25 {
                scale_rgb(bark, [0.70, 0.70, 0.70])
            } else {
                bark
            };
            let moss_c = mix_rgb([46, 82, 32], [86, 118, 44], 0.5 + 0.5 * (t * 15.0 + cs * 4.0).sin());
            let col = mix_rgb(bark, moss_c, (moss_patch * 0.84).clamp(0.0, 1.0));
            row.push((p, col));
        }
        ring_pts.push(row);
    }
    for s in 0..=segs {
        let s0 = s.saturating_sub(1);
        let s1 = (s + 1).min(segs);
        for k in 0..sides {
            let k0 = (k + sides - 1) % sides;
            let k1 = (k + 1) % sides;
            let (p, col) = ring_pts[s][k];
            let dt = ring_pts[s1][k].0 - ring_pts[s0][k].0;
            let dk = ring_pts[s][k1].0 - ring_pts[s][k0].0;
            let n = dk.cross(dt).normalize_or_zero();
            point_uv(b, m_bark, p, n, [k as f32 / sides as f32, s as f32 / segs as f32], col);
        }
    }
    let su = sides as u32;
    for s in 0..segs as u32 {
        for k in 0..su {
            let a = first + s * su + k;
            let c = first + s * su + (k + 1) % su;
            b.tri(false, a, c, a + su);
            b.tri(false, c, c + su, a + su);
        }
    }
    // Weathered pale heartwood broken end-caps.
    for (end_idx, normal_z) in [(0usize, -1.0f32), (segs, 1.0f32)] {
        let (center, _) = spine(if end_idx == 0 { 0.0 } else { 1.0 });
        let n = Vec3::new(0.0, 0.08, normal_z).normalize();
        let ctr = point(b, m_bark, center + Vec3::Z * (normal_z * 0.035), n, [142, 118, 86]);
        let ring_start = b.v.len() as u32;
        for k in 0..sides {
            let (p, _) = ring_pts[end_idx][k];
            point(b, m_bark, p, n, [104, 84, 62]);
        }
        for k in 0..su {
            let a = ring_start + k;
            let c = ring_start + (k + 1) % su;
            if normal_z > 0.0 {
                b.tri(false, ctr, a, c);
            } else {
                b.tri(false, ctr, c, a);
            }
        }
    }
}

/// Gnarled mossy eucalyptus / Monterey cypress surface root flare & exposed woodland
/// root knees (~1.6 m diameter) plunging deeply into slope soil (`y = -0.14 m`) with
/// velvety moss blankets, sloughed bark ribbons, and tucked woodland sword-fern shoots.
/// (`--verge-bark`, `detail.verge_bark` with `atlas`) the wood in the atlas bark: each
/// root one tapered limb (0.064, 0.044, 0.026 m at its knees, no steps or knee caps,
/// 5 sides far), each rootlet closing to a point in the soil, the boss's rows one period
/// from crown to foot and whole tiles round it (6 facets far).
fn mossy_roots(b: &mut Builder, m_bark: u32, m_moss: u32, near: bool, detail: PlantDetail, atlas: Option<&Bark>) {
    let atlas = atlas.filter(|_| detail.verge_bark);
    let start = b.v.len();
    let roots = if near { 5usize } else { 3usize };
    let sides = if near { 7u32 } else { 4u32 };
    // Central gnarled root boss sunk cleanly below y=0 for steep hillsides.
    let (boss_at, boss_r) = (Vec3::new(0.0, 0.03, 0.0), Vec3::new(0.20, 0.11, 0.19));
    if let Some(a) = atlas {
        let detail_b = if near { 4u32 } else { 3 };
        let (from, stride) = (b.v.len(), 2 * detail_b + 1);
        ball(b, a.m, boss_at, boss_r, 0.0, detail_b, [255; 3], [255; 3]);
        let tiles = a.tiles_round(0.5 * (boss_r.x + boss_r.z));
        a.paint(b, from, |j, _| {
            let (row, col) = (j as u32 / stride, j as u32 % stride);
            [tiles * col as f32 / (2 * detail_b) as f32, row as f32 / detail_b as f32]
        });
    } else {
        ball(b, m_bark, boss_at, boss_r, 0.0, if near { 4 } else { 2 }, [114, 96, 76], [72, 60, 48]);
    }
    for k in 0..roots {
        let (dir, side, knees) = root_knees(k, roots);
        let [p0, p1, p2, p3] = knees;
        let bark_hi = if k % 2 == 0 { [134, 118, 96] } else { [112, 96, 76] };
        let bark_lo = [84, 70, 56];
        if let Some(a) = atlas {
            root_limb(b, a, &knees, near);
        } else {
            tube(b, m_bark, p0.to_array(), p1.to_array(), 0.064, sides, bark_hi);
            tube(b, m_bark, p1.to_array(), p2.to_array(), 0.044, sides, bark_hi);
            tube(b, m_bark, p2.to_array(), p3.to_array(), 0.026, sides.max(4) - 1, bark_lo);
        }

        // Velvety olive-emerald moss pillows clinging to the damp upper crest of each root knee.
        ball(
            b,
            m_moss,
            p1 + Vec3::Y * 0.036,
            Vec3::new(0.085, 0.036, 0.095),
            0.0,
            if near { 3 } else { 2 },
            [64, 98, 34],
            [28, 56, 20],
        );
        if near {
            // Secondary gnarled rootlet branching into the soil.
            let sub_end = p1 + (dir * 0.55 + side * (0.75 * if k % 2 == 0 { 1.0 } else { -1.0 })).normalize() * 0.34 - Vec3::Y * 0.12;
            if let Some(a) = atlas {
                bark_limb(b, a, &[p1, sub_end], &[0.024, 0.024], 5, LimbEnd::Point);
            } else {
                tube(b, m_bark, p1.to_array(), sub_end.to_array(), 0.024, 4, bark_lo);
            }
        }
    }
    // Delicate sword-fern shoots & damp moss fronds sprouting from the crevices between roots.
    let fronds = if near { 8usize } else { 4usize };
    for k in 0..fronds {
        let a = k as f32 * 2.39996 + 0.55;
        let (d, s) = radial(a);
        let root = d * (0.12 + 0.24 * ((k as f32 + 0.3) / fronds as f32).sqrt()) + Vec3::Y * 0.02;
        let len = (0.24 + 0.14 * (k % 3) as f32 * 0.5) * if near { 1.0 } else { 1.25 };
        let h = 0.16 + 0.10 * (k % 2) as f32;
        blade(
            b,
            m_moss,
            root,
            d * len + Vec3::Y * h,
            s * if near { 0.046 } else { 0.068 },
            Vec3::Y * 0.018,
            [22, 50, 20],
            if k % 3 == 0 { [60, 106, 36] } else { [44, 84, 30] },
        );
    }
    // Only the fern frond tips sway slightly; woody roots stay strictly anchored.
    for v in &mut b.v[start..] {
        if v.material == m_moss && v.pos[1] > 0.10 {
            v.pad = ((v.pos[1] - 0.10) * 0.18).min(0.04).to_bits();
        }
    }
}

/// Root `k` of the flare's `roots`: its direction out, its side, and its knees p0..p3 (the
/// pipes' ends drawn before; p3 0.14 m into the soil).
fn root_knees(k: usize, roots: usize) -> (Vec3, Vec3, [Vec3; 4]) {
    let a0 = k as f32 * (TAU / roots as f32) + 0.38 * (k as f32 * 1.91).sin();
    let (dir, side) = radial(a0);
    let reach = 0.58 + 0.32 * (0.5 + 0.5 * (k as f32 * 2.37).cos());
    let knee_h = 0.075 + 0.068 * (0.5 + 0.5 * (k as f32 * 1.73).sin());
    let bend = (0.14 * if k % 2 == 0 { 1.0 } else { -1.0 }) * reach;
    let p0 = dir * 0.08 + Vec3::Y * 0.04;
    let p1 = dir * (reach * 0.38) + side * (bend * 0.45) + Vec3::Y * knee_h;
    let p2 = dir * (reach * 0.74) + side * bend + Vec3::Y * (knee_h * 0.32);
    let p3 = dir * reach + side * (bend * 1.15) - Vec3::Y * 0.14;
    (dir, side, [p0, p1, p2, p3])
}

/// A root's radius at its knees: the pipes' drawn before (0.064, 0.044 and 0.026 m), the
/// last two the thin pipe's ends.
const ROOT_RADII: [f32; 4] = [0.064, 0.044, 0.026, 0.026];

/// (`--verge-bark`) A root through its `knees` as one tapered limb in the atlas bark (7 sides
/// near, 5 far), open at its end in the soil.
fn root_limb(b: &mut Builder, a: &Bark, knees: &[Vec3; 4], near: bool) {
    bark_limb(b, a, knees, &ROOT_RADII, if near { 7 } else { 5 }, LimbEnd::Open);
}

fn rotated_box(
    b: &mut Builder,
    m: u32,
    center: Vec3,
    half: Vec3,
    rot_x: f32,
    top_col: [u8; 3],
    bot_col: [u8; 3],
) {
    let (sx, cx) = rot_x.sin_cos();
    let xf = |p: Vec3| Vec3::new(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx) + center;
    let xn = |n: Vec3| Vec3::new(n.x, n.y * cx - n.z * sx, n.y * sx + n.z * cx).normalize();
    let faces = [
        (Vec3::Y, [Vec3::new(-1., 1., -1.), Vec3::new(1., 1., -1.), Vec3::new(1., 1., 1.), Vec3::new(-1., 1., 1.)], top_col),
        (-Vec3::Y, [Vec3::new(-1., -1., 1.), Vec3::new(1., -1., 1.), Vec3::new(1., -1., -1.), Vec3::new(-1., -1., -1.)], bot_col),
        (Vec3::Z, [Vec3::new(-1., -1., 1.), Vec3::new(-1., 1., 1.), Vec3::new(1., 1., 1.), Vec3::new(1., -1., 1.)], mix_rgb(bot_col, top_col, 0.65)),
        (-Vec3::Z, [Vec3::new(1., -1., -1.), Vec3::new(1., 1., -1.), Vec3::new(-1., 1., -1.), Vec3::new(-1., -1., -1.)], mix_rgb(bot_col, top_col, 0.45)),
        (Vec3::X, [Vec3::new(1., -1., 1.), Vec3::new(1., 1., 1.), Vec3::new(1., 1., -1.), Vec3::new(1., -1., -1.)], mix_rgb(bot_col, top_col, 0.55)),
        (-Vec3::X, [Vec3::new(-1., -1., -1.), Vec3::new(-1., 1., -1.), Vec3::new(-1., 1., 1.), Vec3::new(-1., -1., 1.)], mix_rgb(bot_col, top_col, 0.55)),
    ];
    for (n, corners, col) in faces {
        let wn = xn(n);
        let ids: [u32; 4] = std::array::from_fn(|i| {
            let p = xf(corners[i] * half);
            point_uv(b, m, p, wn, [corners[i].x * 0.5 + 0.5, corners[i].z * 0.5 + 0.5], col)
        });
        b.tri(false, ids[0], ids[1], ids[2]);
        b.tri(false, ids[0], ids[2], ids[3]);
    }
}

/// Iconic San Francisco Golden Gate Park bench: 1.84 m wide weathered redwood/cedar
/// timber slats mounted on 3 dark cast-iron scrollwork frames with curved armrests.
/// Local +Z faces the path. Legs extend -0.08 m underground so they never float.
fn park_bench(b: &mut Builder, m_iron: u32, m_wood: u32, near: bool) {
    let iron_dark = [28, 38, 33];
    let iron_hi = [44, 58, 50];
    let segs = if near { 6u32 } else { 4u32 };

    // 3 cast-iron bench frames (left, center brace, right).
    for (idx, x) in [-0.80f32, 0.0, 0.80].into_iter().enumerate() {
        let outer = idx != 1;
        // Front leg with slight forward flare, buried -0.08 m into turf.
        let fl_bot = Vec3::new(x, -0.08, 0.25);
        let fl_mid = Vec3::new(x, 0.22, 0.22);
        let fl_top = Vec3::new(x, 0.43, 0.20);
        tube(b, m_iron, fl_bot.to_array(), fl_mid.to_array(), 0.020, segs, iron_dark);
        tube(b, m_iron, fl_mid.to_array(), fl_top.to_array(), 0.018, segs, iron_hi);

        // Rear leg + continuous reclined backrest spine.
        let rl_bot = Vec3::new(x, -0.08, -0.25);
        let rl_seat = Vec3::new(x, 0.41, -0.17);
        let rl_mid = Vec3::new(x, 0.62, -0.24);
        let rl_top = Vec3::new(x, 0.84, -0.32);
        tube(b, m_iron, rl_bot.to_array(), rl_seat.to_array(), 0.020, segs, iron_dark);
        tube(b, m_iron, rl_seat.to_array(), rl_mid.to_array(), 0.017, segs, iron_hi);
        tube(b, m_iron, rl_mid.to_array(), rl_top.to_array(), 0.015, segs, iron_hi);

        // Contoured seat support rail & arched lower stretcher.
        let s_mid = Vec3::new(x, 0.405, 0.02);
        tube(b, m_iron, fl_top.to_array(), s_mid.to_array(), 0.016, segs, iron_hi);
        tube(b, m_iron, s_mid.to_array(), rl_seat.to_array(), 0.016, segs, iron_hi);
        let arch = Vec3::new(x, 0.28, 0.0);
        tube(b, m_iron, fl_mid.to_array(), arch.to_array(), 0.013, segs, iron_dark);
        tube(b, m_iron, arch.to_array(), Vec3::new(x, 0.22, -0.21).to_array(), 0.013, segs, iron_dark);

        // Curved cast-iron armrest & Victorian scrollwork ring infill on outer frames.
        if outer {
            let arm_front = Vec3::new(x, 0.59, 0.21);
            let arm_scroll = Vec3::new(x, 0.56, 0.25);
            let arm_back = Vec3::new(x, 0.60, -0.22);
            tube(b, m_iron, fl_top.to_array(), arm_front.to_array(), 0.015, segs, iron_hi);
            tube(b, m_iron, arm_front.to_array(), arm_back.to_array(), 0.016, segs, iron_hi);
            tube(b, m_iron, arm_front.to_array(), arm_scroll.to_array(), 0.014, segs, iron_hi);
            if near {
                // Decorative scrollwork rings inside the cast-iron side frame.
                torus(b, m_iron, 0.082, 0.0095, 14, 6, iron_hi, [x, 0.50, 0.01], Some('x'));
                torus(b, m_iron, 0.062, 0.009, 12, 6, iron_dark, [x, 0.29, 0.02], Some('x'));
                // Foot pads anchoring both legs.
                cyl(b, m_iron, 0.032, 0.036, 0.024, 8, iron_dark, [x, 0.005, 0.245], None);
                cyl(b, m_iron, 0.032, 0.036, 0.024, 8, iron_dark, [x, 0.005, -0.245], None);
            }
        }
    }
    // Diagonal under-seat cast-iron cross-bracing between frames.
    if near {
        tube(b, m_iron, [-0.80, 0.22, -0.21], [0.0, 0.40, 0.02], 0.009, 4, iron_dark);
        tube(b, m_iron, [0.80, 0.22, -0.21], [0.0, 0.40, 0.02], 0.009, 4, iron_dark);
    }

    // 4 contoured weathered redwood/cedar seat slats (including rolled front slat).
    let seat_slats: [(f32, f32, f32, [u8; 3]); 4] = [
        (0.422, 0.215, 0.28, [132, 86, 54]),  // bullnose front lip
        (0.434, 0.125, -0.05, [142, 95, 60]), // front seat
        (0.428, 0.025, -0.10, [126, 82, 52]), // mid seat
        (0.422, -0.075, -0.12, [136, 90, 56]), // rear seat
    ];
    for (y, z, rx, col) in seat_slats {
        rotated_box(
            b,
            m_wood,
            Vec3::new(0.0, y, z),
            Vec3::new(0.92, 0.015, 0.039),
            rx,
            col,
            scale_rgb(col, [0.58, 0.56, 0.54]),
        );
        if near {
            for x in [-0.80f32, 0.0, 0.80] {
                ball(b, m_iron, Vec3::new(x, y + 0.016, z), Vec3::new(0.008, 0.004, 0.008), 0.0, 3, iron_hi, iron_dark);
            }
        }
    }

    // 4 gently reclined backrest timber slats with daylight gaps.
    let back_slats: [(f32, f32, f32, [u8; 3]); 4] = [
        (0.515, -0.190, 1.24, [128, 84, 52]),
        (0.612, -0.224, 1.24, [140, 93, 58]),
        (0.710, -0.258, 1.24, [132, 88, 55]),
        (0.808, -0.292, 1.22, [144, 98, 62]),
    ];
    for (y, z, rx, col) in back_slats {
        rotated_box(
            b,
            m_wood,
            Vec3::new(0.0, y, z),
            Vec3::new(0.92, 0.015, 0.039),
            rx,
            col,
            scale_rgb(col, [0.62, 0.60, 0.58]),
        );
        if near {
            for x in [-0.80f32, 0.0, 0.80] {
                ball(b, m_iron, Vec3::new(x, y, z + 0.016), Vec3::new(0.008, 0.008, 0.004), 0.0, 3, iron_hi, iron_dark);
            }
        }
    }
}

/// Classic dark-green fluted cast-iron Golden Gate Park Victorian lamppost (~3.65 m tall)
/// with stepped octagonal plinth, ladder-rest crossbar, and 6-sided glazed lantern cage.
fn park_lamp(b: &mut Builder, m_green: u32, m_glass: u32, near: bool) {
    let green_dark = [22, 46, 34];
    let green_mid = [32, 62, 44];
    let green_hi = [44, 78, 56];
    let sides = if near { 10u32 } else { 6u32 };

    // Stepped cast-iron pedestal plinth extending -0.14 m underground.
    let plinth: [[f32; 2]; 11] = [
        [0.195, -0.14],
        [0.195, 0.06],
        [0.175, 0.10],
        [0.160, 0.14],
        [0.155, 0.44],
        [0.170, 0.48],
        [0.135, 0.56],
        [0.118, 0.64],
        [0.102, 0.78],
        [0.095, 0.86],
        [0.088, 0.90],
    ];
    lathe(b, m_green, &plinth, if near { 8 } else { 6 }, green_dark, [0.0; 3]);

    // Tapered fluted cast-iron shaft with decorative collar rings & flared capital.
    let shaft: [[f32; 2]; 9] = [
        [0.088, 0.88],
        [0.082, 1.55],
        [0.092, 1.59],
        [0.076, 1.64],
        [0.058, 2.74],
        [0.076, 2.80],
        [0.064, 2.86],
        [0.104, 2.95],
        [0.090, 2.99],
    ];
    lathe(b, m_green, &shaft, sides, green_mid, [0.0; 3]);

    // Classic Victorian ladder-rest crossbar beneath the lantern capital.
    tube(b, m_green, [-0.23, 2.74, 0.0], [0.23, 2.74, 0.0], 0.011, 5, green_hi);
    for sign in [-1.0f32, 1.0] {
        ball(b, m_green, Vec3::new(sign * 0.24, 2.74, 0.0), Vec3::splat(0.020), 0.0, 3, green_hi, green_dark);
    }

    // 6-sided flared Victorian lantern glass panes & dark-green corner cage ribs.
    let y_bot = 2.98f32;
    let y_top = 3.40f32;
    let r_bot = 0.105f32;
    let r_top = 0.175f32;
    let glass_profile: [[f32; 2]; 3] = [[r_bot * 0.94, y_bot + 0.01], [r_top * 0.94, y_top - 0.01], [0.05, y_top]];
    lathe(b, m_glass, &glass_profile, 6, [214, 222, 214], [0.0; 3]);
    // Inner brass lamp socket & bulb silhouette inside the lantern.
    if near {
        cyl(b, m_green, 0.022, 0.028, 0.14, 6, [120, 102, 60], [0.0, y_bot + 0.09, 0.0], None);
        ball(b, m_glass, Vec3::new(0.0, y_bot + 0.19, 0.0), Vec3::new(0.032, 0.044, 0.032), 0.0, 4, [246, 240, 214], [220, 212, 186]);
    }
    for k in 0..6u32 {
        let a = TAU * k as f32 / 6.0;
        let (sn, cs) = a.sin_cos();
        let a_next = TAU * (k + 1) as f32 / 6.0;
        let (sn2, cs2) = a_next.sin_cos();
        let p0 = [cs * r_bot, y_bot, sn * r_bot];
        let p1 = [cs * r_top, y_top, sn * r_top];
        let q1 = [cs2 * r_top, y_top, sn2 * r_top];
        tube(b, m_green, p0, p1, 0.0085, 4, green_dark);
        tube(b, m_green, p1, q1, 0.010, 4, green_hi);
    }

    // Tiered hexagonal cupola roof, ventilator dome, and finial spire.
    let roof: [[f32; 2]; 7] = [
        [r_top + 0.022, y_top],
        [r_top * 0.72, y_top + 0.10],
        [0.068, y_top + 0.16],
        [0.082, y_top + 0.19],
        [0.048, y_top + 0.24],
        [0.018, y_top + 0.30],
        [0.004, y_top + 0.36],
    ];
    lathe(b, m_green, &roof, 6, green_mid, [0.0; 3]);
}

/// Classic dark-green fluted cast-iron Golden Gate Park bollard (~0.92 m tall)
/// with flared plinth, collar bead rings, and domed cap finial.
fn park_bollard(b: &mut Builder, m_green: u32, near: bool) {
    let green_dark = [24, 50, 36];
    let green_mid = [34, 66, 46];
    let sides = if near { 12u32 } else { 7u32 };
    let base_profile: [[f32; 2]; 5] = [
        [0.128, -0.10],
        [0.128, 0.08],
        [0.114, 0.13],
        [0.118, 0.16],
        [0.095, 0.19],
    ];
    lathe(b, m_green, &base_profile, sides, green_dark, [0.0; 3]);
    let body_profile: [[f32; 2]; 10] = [
        [0.094, 0.18],
        [0.076, 0.71],
        [0.086, 0.735],
        [0.074, 0.76],
        [0.084, 0.785],
        [0.072, 0.805],
        [0.076, 0.84],
        [0.056, 0.88],
        [0.024, 0.91],
        [0.004, 0.925],
    ];
    lathe(b, m_green, &body_profile, sides, green_mid, [0.0; 3]);
}

fn paper(b: &mut Builder, m: u32) {
    // Three creased panels, one corner curling up from the turf.
    let rows = [
        [
            [-0.064, 0.002, -0.032],
            [-0.054, 0.015, 0.009],
            [-0.040, 0.006, 0.038],
        ],
        [
            [0.002, 0.011, -0.036],
            [0.009, 0.026, 0.002],
            [0.021, 0.004, 0.033],
        ],
        [
            [0.054, 0.003, -0.047],
            [0.041, 0.002, -0.002],
            [0.063, 0.016, 0.025],
        ],
    ];
    for i in 0..2 {
        for j in 0..2 {
            let [a, c, d, e] = [
                rows[i][j],
                rows[i][j + 1],
                rows[i + 1][j + 1],
                rows[i + 1][j],
            ]
            .map(Vec3::from_array);
            for tri in [[a, c, d], [a, d, e]] {
                let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
                let ids = tri.map(|p| {
                    point(
                        b,
                        m,
                        p,
                        normal,
                        if j == 0 {
                            [166, 150, 119]
                        } else {
                            [190, 179, 151]
                        },
                    )
                });
                b.tri(false, ids[0], ids[1], ids[2]);
            }
        }
    }
}

fn cup(b: &mut Builder, m: u32, near: bool) {
    // Tapered unprinted kraft cup resting on its side. Return down the
    // interior wall to a recessed floor so the opening remains hollow.
    let profile = [
        (-0.048, 0.028, [111, 84, 59]),
        (-0.044, 0.029, [158, 125, 87]),
        (0.044, 0.040, [179, 145, 98]),
        (0.047, 0.041, [203, 185, 150]),
        (0.049, 0.039, [198, 179, 142]),
        (0.044, 0.037, [153, 136, 104]),
        (-0.041, 0.025, [110, 92, 68]),
        (-0.041, 0.0, [103, 87, 62]),
    ];
    let count = if near { 18 } else { 10 };
    let start = b.v.len() as u32;
    for (j, (z, r, c)) in profile.into_iter().enumerate() {
        for k in 0..count {
            let (sn, cs) = (TAU * k as f32 / count as f32).sin_cos();
            let n = Vec3::new(cs, sn, -0.13) * if j < 4 { 1. } else { -1. };
            point(
                b,
                m,
                Vec3::new(cs * r, 0.028 + 0.13 * (z + 0.048) + sn * r, z),
                n,
                c,
            );
        }
    }
    for j in 0..profile.len() as u32 - 1 {
        for k in 0..count {
            let a = start + j * count + k;
            let c = start + j * count + (k + 1) % count;
            b.tri(false, a, c, a + count);
            b.tri(false, c, c + count, a + count);
        }
    }
    let base = point(b, m, Vec3::new(0., 0.028, -0.048), -Vec3::Z, [124, 100, 72]);
    for k in 0..count {
        b.tri(false, base, start + (k + 1) % count, start + k);
    }
}

fn blackbird(b: &mut Builder, m: u32, hen: bool, near: bool) {
    let back = if hen { [91, 80, 67] } else { [45, 54, 54] };
    let belly = if hen { [116, 100, 81] } else { [47, 44, 49] };
    let neck = if hen { [101, 86, 74] } else { [57, 53, 68] };
    let detail = if near { 7 } else { 4 };
    for side in [-1., 1.] {
        let foot = Vec3::new(0.012 * side, 0.003, 0.004);
        stem(
            b,
            m,
            foot,
            Vec3::new(0.014 * side, 0.040, 0.),
            0.002,
            [55, 48, 44],
        );
        if near {
            for (dx, dz) in [(-0.006, 0.014), (0., 0.021), (0.007, 0.012), (0., -0.011)] {
                stem(
                    b,
                    m,
                    foot,
                    foot + Vec3::new(dx, -0.0015, dz),
                    0.0012,
                    [60, 50, 44],
                );
            }
        }
    }
    let moving = b.v.len();
    ball(
        b,
        m,
        Vec3::new(0., 0.060, 0.),
        Vec3::new(0.029, 0.032, 0.061),
        -0.27,
        detail,
        back,
        belly,
    );
    let tail = Vec3::new(0., 0.058, -0.039);
    for f in -2..=2 {
        blade(
            b,
            m,
            tail,
            Vec3::new(0.006 * f as f32, 0.004, -0.087 + 0.002 * f32::abs(f as f32)),
            Vec3::X * 0.006,
            Vec3::Y * 0.001,
            back,
            [54, 49, 47],
        );
    }
    for side in [-1., 1.] {
        ball(
            b,
            m,
            Vec3::new(0.021 * side, 0.064, -0.015),
            Vec3::new(0.011, 0.020, 0.050),
            -0.32,
            detail,
            back,
            belly,
        );
        if near {
            for j in 0..4 {
                let p = Vec3::new(
                    0.026 * side,
                    0.076 - j as f32 * 0.005,
                    0.002 - j as f32 * 0.004,
                );
                blade(
                    b,
                    m,
                    p,
                    Vec3::new(0.004 * side, -0.009, -0.059),
                    Vec3::Y * 0.002,
                    Vec3::X * side * 0.001,
                    back,
                    belly,
                );
            }
        }
    }
    ball(
        b,
        m,
        Vec3::new(0., 0.092, 0.045),
        Vec3::new(0.022, 0.024, 0.026),
        -0.12,
        detail,
        neck,
        belly,
    );
    let bill = Vec3::new(0., 0.091, 0.064);
    let tip = point(
        b,
        m,
        bill + Vec3::new(0., -0.002, 0.028),
        Vec3::Z,
        [47, 44, 41],
    );
    let ring = [
        Vec3::Y * 0.006,
        Vec3::X * 0.005,
        -Vec3::Y * 0.004,
        -Vec3::X * 0.005,
    ]
    .map(|v| point(b, m, bill + v, v, [59, 55, 51]));
    for k in 0..4 {
        b.tri(false, ring[k], tip, ring[(k + 1) % 4]);
    }
    if near {
        for side in [-1., 1.] {
            let eye = Vec3::new(side * 0.0195, 0.097, 0.055);
            ball(
                b,
                m,
                eye,
                Vec3::splat(0.0035),
                0.,
                4,
                if hen { [58, 49, 44] } else { [190, 181, 136] },
                [109, 99, 76],
            );
            ball(
                b,
                m,
                eye + Vec3::X * side * 0.0028,
                Vec3::splat(0.0017),
                0.,
                3,
                [28, 27, 25],
                [28, 27, 25],
            );
        }
    }
    for v in &mut b.v[moving..] {
        v.pad = 1.0f32.to_bits();
    }
}

/// The verge-life models. `m_atlas_bark`: the library's vegetation-atlas bark material
/// (props_lib.rs `m_bark`, flags 0 when the atlas did not load); `bark_cell`: the atlas's
/// bark cell (props-js `vegetationAtlas.bark`); `detail`: the near-plant detail pass
/// (callers: `eo_landmarks::vegetation::plant_detail()`).
pub(super) fn cook(out: &mut Out, material: u32, m_atlas_bark: u32, bark_cell: &serde_json::Value, detail: PlantDetail) {
    let m_leaf = push_mat(out.materials, [255; 3], 0.58, 0.0, 0, 0);
    let m_petal = push_mat(out.materials, [255; 3], 0.58, 0.0, 0, 0);
    let m_bark = push_mat(out.materials, [255; 3], 0.90, 0.0, 0, 0);
    let m_wood = push_mat(out.materials, [255; 3], 0.74, 0.0, 0, 0);
    let m_iron = push_mat(out.materials, [255; 3], 0.38, 0.78, 0, 0);
    let m_park_green = push_mat(out.materials, [255; 3], 0.34, 0.44, 0, 0);
    let m_glass = push_mat(out.materials, [255; 3], 0.14, 0.05, 0, 0);
    // (`--verge-bark`) the atlas bark only while it is textured: without the atlas the wood
    // keeps its flat colours on `m_bark`, as drawn before (a tint over no scan is pale).
    let textured = out.materials.get(m_atlas_bark as usize).is_some_and(|m| m.flags & crate::props_lib::P_TEX != 0);
    let atlas = Bark::verge(m_atlas_bark, bark_cell).filter(|_| textured);
    // (`--plant-bark`) the log in the fallen cypress's class and the roots in theirs, with the
    // metre mapping; off, both keep `--verge-bark`'s cypress tint.
    let class = |c: BarkClass| atlas.map(|a| if detail.plant_bark { a.of(c) } else { a });
    let (log_bark, root_bark) = (class(BarkClass::CypressLog), class(BarkClass::Root));

    for form in FORMS {
        if form == Form::LawnSward {
            let levels = std::array::from_fn(|lod| {
                lawn_sward(&mut out.b, m_leaf, m_petal, lod as u32);
                out.finish()
            });
            out.set(
                crate::props_lib2::VERGE_LIFE_BASE + form as u32,
                levels,
                [7., 16., 0., 28.],
                0,
                0.08,
            );
            continue;
        }
        let mut mesh = |near| {
            let b = &mut out.b;
            match form {
                Form::BentGrass => grass(b, m_leaf, near),
                Form::Daisy => daisy(b, m_leaf, m_petal, near),
                Form::Clover => clover(b, m_leaf, m_petal, near),
                Form::Plantain => plantain(b, m_leaf, near),
                Form::Cup => cup(b, material, near),
                Form::Paper => paper(b, material),
                Form::LawnSward => unreachable!(),
                Form::WoodlandIvy => woodland_ivy(b, m_leaf, m_bark, near, detail),
                Form::FallenLog => fallen_log(b, m_bark, m_leaf, near, detail, log_bark.as_ref()),
                Form::LeafLitter => leaf_litter(b, m_bark, m_bark, near),
                Form::MossyRoots => mossy_roots(b, m_bark, m_leaf, near, detail, root_bark.as_ref()),
                Form::Cock | Form::Hen => blackbird(b, material, form == Form::Hen, near),
                Form::ParkBench => park_bench(b, m_iron, m_wood, near),
                Form::ParkLamp => park_lamp(b, m_park_green, m_glass, near),
                Form::ParkBollard => park_bollard(b, m_park_green, near),
            }
            out.finish()
        };
        let close = mesh(true);
        let far = if matches!(form, Form::Paper) {
            close
        } else {
            mesh(false)
        };
        let (range, cast, pad) = match form {
            Form::Cock | Form::Hen => ([5., 16., 0., 44.], 1, 0.13),
            Form::WoodlandIvy => ([7., 18., 0., 36.], 0, 0.12),
            Form::FallenLog => ([14., 36., 0., 85.], 1, 0.12),
            Form::LeafLitter => ([6.0, 14., 0., 26.], 0, 0.05),
            // (`--bank-casters`) the root flares cast into the near sun cascade, so the soil
            // under their knees is shaded; the ivy and litter stay out (a few cm high).
            Form::MossyRoots => ([10., 28., 0., 62.], u32::from(detail.bank_casters), 0.10),
            Form::ParkBench => ([16., 48., 0., 145.], 1, 0.10),
            Form::ParkLamp => ([22., 65., 0., 180.], 2, 0.10),
            Form::ParkBollard => ([14., 40., 0., 115.], 1, 0.08),
            f if f.is_plant() => ([3.2, 8.5, 0., 20.], 0, 0.045),
            _ => ([4., 11., 0., 27.], 1, 0.045),
        };
        out.set(
            crate::props_lib2::VERGE_LIFE_BASE + form as u32,
            [close, far, far],
            range,
            cast,
            pad,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props_lib::PropVertex;

    /// The atlas bark material in the tests (0 and 1 are the builders' flat ones).
    const TEST_BARK: u32 = 9;

    /// The atlas's bark cell as the library passes it (props-js `vegetationAtlas.bark`).
    fn bark_cell() -> &'static serde_json::Value {
        static CELL: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        CELL.get_or_init(|| eo_props::JsProps::load().expect("props-js").consts["vegetationAtlas"]["bark"].clone())
    }

    fn test_atlas() -> Bark {
        Bark::verge(TEST_BARK, bark_cell()).expect("props-js's bark cell and the cypress's tint")
    }

    /// A builder's whole output as bytes (vertices bit for bit, then both index lists).
    fn bytes(b: &Builder) -> Vec<u8> {
        let mut out = bytemuck::cast_slice::<_, u8>(&b.v).to_vec();
        out.extend_from_slice(bytemuck::cast_slice(&b.opaque));
        out.extend_from_slice(bytemuck::cast_slice(&b.cut));
        out
    }

    fn tris(b: &Builder) -> usize {
        (b.opaque.len() + b.cut.len()) / 3
    }

    /// `base` and every detail set with one part flipped from it.
    fn one_off(base: PlantDetail) -> Vec<PlantDetail> {
        let mut v = vec![base];
        for k in 0..5 {
            let mut d = base;
            match k {
                0 => d.fern_pinnae = !d.fern_pinnae,
                1 => d.ivy_albedo = !d.ivy_albedo,
                2 => d.verge_bark = !d.verge_bark,
                3 => d.bank_casters = !d.bank_casters,
                _ => d.shrub_leaves = !d.shrub_leaves,
            }
            v.push(d);
        }
        v
    }

    #[test]
    fn verge_detail_off_draws_the_old_wood_and_ivy() {
        let atlas = test_atlas();
        let mut on = [0usize; 3];
        for detail in one_off(PlantDetail::NONE).into_iter().chain(one_off(PlantDetail::ALL)) {
            for near in [true, false] {
                let (mut new, mut old) = (Builder::default(), Builder::default());
                woodland_ivy(&mut new, 0, 1, near, detail);
                before::woodland_ivy(&mut old, 0, 1, near);
                assert_eq!(bytes(&new) == bytes(&old), !detail.ivy_albedo, "ivy {detail:?} near {near}");
                on[0] += detail.ivy_albedo as usize;

                let (mut new, mut old) = (Builder::default(), Builder::default());
                fallen_log(&mut new, 0, 1, near, detail, Some(&atlas));
                before::fallen_log(&mut old, 0, 1, near);
                assert_eq!(bytes(&new) == bytes(&old), !detail.verge_bark, "log {detail:?} near {near}");
                on[1] += detail.verge_bark as usize;

                let (mut new, mut old) = (Builder::default(), Builder::default());
                mossy_roots(&mut new, 0, 1, near, detail, Some(&atlas));
                before::mossy_roots(&mut old, 0, 1, near);
                assert_eq!(bytes(&new) == bytes(&old), !detail.verge_bark, "roots {detail:?} near {near}");
                on[2] += detail.verge_bark as usize;

                // without the atlas (it did not load) the wood is the old wood whatever the switch
                let mut flat = Builder::default();
                mossy_roots(&mut flat, 0, 1, near, detail, None);
                assert_eq!(bytes(&flat), bytes(&old));
                let (mut flat, mut old) = (Builder::default(), Builder::default());
                fallen_log(&mut flat, 0, 1, near, detail, None);
                before::fallen_log(&mut old, 0, 1, near);
                assert_eq!(bytes(&flat), bytes(&old));
            }
        }
        assert!(on.iter().all(|&n| n > 0));
    }

    #[test]
    fn verge_bark_samples_only_the_bark_cell() {
        let atlas = test_atlas();
        // the cell the street tree maps (props_lib.rs: props-js `vegetationAtlas.bark`, v0 0.004,
        // v1 0.246, rows flipped, four tiles), which the library's key hashes
        let want = [0.0, 1.0 - 0.246, 1.0, 1.0 - 0.004];
        assert!(atlas.cell.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{:?}", atlas.cell);
        assert_eq!(atlas.tiles, 4.0);
        // the park trees' bark (the ez-tree export's cell, props_lib2.rs `tree_mesh_bark`) is
        // the same cell, so the verge's wood and the trees beside it sample one scan
        let ez = eo_props::eztree::EzData::get().expect("the ez-tree export").bark;
        let ez = [ez.u0 as f32, 1.0 - ez.v1 as f32, ez.u1 as f32, 1.0 - ez.v0 as f32];
        assert!(atlas.cell.iter().zip(ez).all(|(a, b)| (a - b).abs() < 1e-6), "{ez:?}");
        // no cell, no atlas bark (the wood then draws as before)
        assert!(Bark::verge(TEST_BARK, &serde_json::Value::Null).is_none());
        let q = 1.0 / 65535.0;
        for near in [true, false] {
            let mut roots = Builder::default();
            mossy_roots(&mut roots, 0, 1, near, PlantDetail::ALL, Some(&atlas));
            let mut log = Builder::default();
            fallen_log(&mut log, 0, 1, near, PlantDetail::ALL, Some(&atlas));
            for (name, b) in [("roots", &roots), ("log", &log)] {
                let bark: Vec<&PropVertex> = b.v.iter().filter(|v| v.material == TEST_BARK).collect();
                assert!(bark.len() > 60, "{name} near {near}: {} bark vertices", bark.len());
                for v in &bark {
                    let [u, t] = v.uv.map(|c| c as f32 / 65535.0);
                    assert!(u >= atlas.cell[0] - q && u <= atlas.cell[2] + q, "{name} near {near}: u {u}");
                    assert!(t >= atlas.cell[1] - q && t <= atlas.cell[3] + q, "{name} near {near}: v {t}");
                }
                // no triangle joins the scan to a flat material (the broken ends are whole faces)
                for t in b.opaque.chunks_exact(3).chain(b.cut.chunks_exact(3)) {
                    let k = t.iter().filter(|&&i| b.v[i as usize].material == TEST_BARK).count();
                    assert!(k == 0 || k == 3, "{name} near {near}: a triangle mixes materials");
                }
                // the wood's flat material is only the broken heartwood (none on the roots)
                let flat = b.v.iter().filter(|v| v.material == 0).count();
                let heartwood = b.v.iter().filter(|v| v.material == 0 && (v.color[..3] == HEARTWOOD.0 || v.color[..3] == HEARTWOOD.1)).count();
                assert_eq!(flat, heartwood, "{name} near {near}");
                if name == "roots" {
                    assert_eq!(flat, 0);
                }
            }
        }
    }

    /// The bands of a limb drawn alone (rings of `sides + 1` vertices): none folds, every
    /// vertex moving on along the limb from one ring to the next (a wrap pair, two rings at
    /// one place, has no band).
    fn assert_no_fold(b: &Builder, sides: usize, what: &str) {
        let per = sides + 1;
        assert_eq!(b.v.len() % per, 0, "{what}: whole rings");
        let rings: Vec<&[PropVertex]> = b.v.chunks_exact(per).collect();
        let centre = |r: &[PropVertex]| r[..sides].iter().fold(Vec3::ZERO, |a, v| a + Vec3::from(v.pos)) / sides as f32;
        for (j, w) in rings.windows(2).enumerate() {
            let axis = centre(w[1]) - centre(w[0]);
            if axis.length() < 1e-6 {
                continue;
            }
            for k in 0..per {
                let step = Vec3::from(w[1][k].pos) - Vec3::from(w[0][k].pos);
                assert!(step.dot(axis) > 0.0, "{what}: band {j} folds at column {k} ({step:?} against {axis:?})");
            }
        }
    }

    #[test]
    fn bark_limb_period_ring_by_a_knee_does_not_fold() {
        let atlas = test_atlas();
        // a 0.45 m period ending 2 mm before a 41.5 degree knee, on a 3 cm limb
        let pts = [Vec3::ZERO, Vec3::new(0.452, 0.0, 0.0), Vec3::new(0.452, 0.0, 0.40)];
        let mut b = Builder::default();
        bark_limb(&mut b, &atlas, &pts, &[0.03; 3], 6, LimbEnd::Open);
        assert_no_fold(&b, 6, "knee");
    }

    /// The roots `mossy_roots` draws (each one [`root_limb`] through its [`root_knees`], found
    /// in its mesh vertex for vertex): every ring's radius about its centre falls from 0.064 m
    /// to 0.026 m with no step, the seam column closes, and no band folds.
    #[test]
    fn verge_bark_limbs_taper_without_steps() {
        let atlas = test_atlas();
        for near in [true, false] {
            let mut roots = Builder::default();
            mossy_roots(&mut roots, 0, 1, near, PlantDetail::ALL, Some(&atlas));
            let all = bytemuck::cast_slice::<_, u8>(&roots.v);
            let n_roots = if near { 5 } else { 3 };
            let sides = if near { 7 } else { 5 };
            for k in 0..n_roots {
                let (_, _, knees) = root_knees(k, n_roots);
                let mut b = Builder::default();
                root_limb(&mut b, &atlas, &knees, near);
                let limb = bytemuck::cast_slice::<_, u8>(&b.v);
                let size = std::mem::size_of::<PropVertex>();
                assert!(
                    (0..=all.len() - limb.len()).step_by(size).any(|o| &all[o..o + limb.len()] == limb),
                    "root {k} near {near}: the limb is not the one mossy_roots draws"
                );
                // every ring (the sides and the seam column): its radius about its centre
                let mut radii = vec![];
                for ring in b.v.chunks_exact(sides + 1) {
                    let c = ring[..sides].iter().fold(Vec3::ZERO, |a, v| a + Vec3::from(v.pos)) / sides as f32;
                    radii.push(Vec3::from(ring[0].pos).distance(c));
                    assert_eq!(ring[0].pos, ring[sides].pos, "root {k} near {near}: the seam column");
                }
                assert!(radii.len() >= 4);
                let (first, last) = (radii[0], radii[radii.len() - 1]);
                assert!((first - ROOT_RADII[0]).abs() < 1e-3 && (last - ROOT_RADII[3]).abs() < 1e-3, "root {k} near {near}: {radii:?}");
                for w in radii.windows(2) {
                    assert!(w[1] <= w[0] + 1e-4, "root {k} near {near}: the radius only falls along a root: {radii:?}");
                }
                assert_no_fold(&b, sides, &format!("root {k} near {near}"));
            }
        }
    }

    #[test]
    fn bark_limb_with_coincident_points_stays_finite() {
        let atlas = test_atlas();
        let (a, c) = (Vec3::new(0.1, 0.05, 0.0), Vec3::new(0.4, 0.1, 0.2));
        // a repeated first point, a repeated last, a limb doubling back on itself, one point
        // twice and nothing else
        for pts in [vec![a, a, c], vec![a, c, c], vec![a, c, a], vec![a, a]] {
            let mut b = Builder::default();
            bark_limb(&mut b, &atlas, &pts, &vec![0.03; pts.len()], 5, LimbEnd::Point);
            assert!(!b.v.is_empty());
            assert!(b.v.iter().all(|v| v.pos.iter().all(|x| x.is_finite())), "{pts:?}: a vertex is not finite");
        }
    }

    /// The roots' and log's triangles per level, before and with `--verge-bark` (run with
    /// `--nocapture` for the table). Near, the tapered limbs cost what the capped pipes did
    /// (roots 560 -> 569, log 629 -> 615); far, the roots rise 147 -> 194 (5 sides where the
    /// pipes had 4 and 3, a 6-facet boss for the 4-facet one, a band per bark period) and
    /// the log 156 -> 167. The 1.4x cap is a regression cap set after measuring this change
    /// (+32 % on the far roots), not a budget from an existing limit.
    #[test]
    fn verge_bark_triangles_per_level() {
        let atlas = test_atlas();
        for near in [true, false] {
            let (mut r_old, mut r_new, mut l_old, mut l_new) = (Builder::default(), Builder::default(), Builder::default(), Builder::default());
            before::mossy_roots(&mut r_old, 0, 1, near);
            mossy_roots(&mut r_new, 0, 1, near, PlantDetail::ALL, Some(&atlas));
            before::fallen_log(&mut l_old, 0, 1, near);
            fallen_log(&mut l_new, 0, 1, near, PlantDetail::ALL, Some(&atlas));
            let level = if near { "near" } else { "far" };
            println!("mossy roots {level}: {} -> {} tris; fallen log {level}: {} -> {} tris", tris(&r_old), tris(&r_new), tris(&l_old), tris(&l_new));
            assert!(tris(&r_new) * 5 <= tris(&r_old) * 7, "roots {level}");
            assert!(tris(&l_new) * 5 <= tris(&l_old) * 7, "log {level}");
        }
    }

    /// The wall ivy's rule (generator.rs `vine`): a runner's colour is a row colour within
    /// 1 +/- 0.12 in value and +/- 0.05 red against blue, its leaves within 1 +/- 0.14 and
    /// +/- 0.05 of it; the mat's runners show all three row colours, the same near and far;
    /// and the mesh's leaves are those colours.
    #[test]
    fn ivy_albedo_leaves_follow_the_wall_ivy_rule() {
        let row = ivy_leaf_lin();
        let within = |c: [f32; 3], of: [f32; 3], v: f32, h: f32| {
            let k = c[1] / of[1];
            let (w_r, w_b) = (c[0] / (of[0] * k) - 1.0, 1.0 - c[2] / (of[2] * k));
            (1.0 - v - 1e-5..=1.0 + v + 1e-5).contains(&k) && w_r.abs() <= h + 1e-5 && (w_r - w_b).abs() < 1e-4
        };
        let mut picked = [false; 3];
        for runner in 0..7 {
            let base = ivy_runner_colour(&row, runner);
            picked[runner % 3] = true;
            assert!(within(base, row[runner % 3], 0.12, 0.05), "runner {runner}: {base:?} off its row colour");
            for leaf in 0..9 {
                let c = ivy_leaf_colour(base, runner, leaf);
                assert!(within(c, base, 0.14, 0.05), "runner {runner} leaf {leaf}: {c:?} off its runner's {base:?}");
            }
        }
        assert_eq!(picked, [true; 3]);
        // the mesh's near leaves: the colours of their runners' leaves (the mid vertex of each
        // 7-vertex leaf, the base 0.85 of it), 9 a runner after its 2 wood tubes
        let mut b = Builder::default();
        woodland_ivy(&mut b, 0, 1, true, PlantDetail::ALL);
        let leaves: Vec<&PropVertex> = b.v.iter().filter(|v| v.material == 0).collect();
        for runner in 0..7 {
            for leaf in 0..9 {
                let c = ivy_leaf_colour(ivy_runner_colour(&row, runner), runner, leaf);
                let v = &leaves[(runner * 9 + leaf) * 7..][..7];
                assert_eq!(v[2].color[..3], c.map(crate::props_lib2::to_srgb8), "runner {runner} leaf {leaf}");
                assert_eq!(v[0].color[..3], c.map(|x| crate::props_lib2::to_srgb8(x * 0.85)), "runner {runner} leaf {leaf}");
            }
        }
    }

    #[test]
    fn ivy_albedo_leaves_take_the_table_row() {
        let row = ivy_leaf_lin();
        let lo: [f32; 3] = std::array::from_fn(|i| row.iter().map(|c| c[i]).fold(f32::MAX, f32::min));
        let hi: [f32; 3] = std::array::from_fn(|i| row.iter().map(|c| c[i]).fold(f32::MIN, f32::max));
        // the leaves' area-weighted mean (linear): the m_leaf triangles before the fernlets
        // (11 near, 6 far blades of 5 vertices, last)
        let mean = |detail: PlantDetail, near: bool| {
            let mut b = Builder::default();
            woodland_ivy(&mut b, 0, 1, near, detail);
            let leaves = b.v.len() - 5 * if near { 11 } else { 6 };
            let (mut sum, mut area) = ([0.0f32; 3], 0.0f32);
            for t in b.opaque.chunks_exact(3) {
                if t.iter().any(|&i| i as usize >= leaves || b.v[i as usize].material != 0) {
                    continue;
                }
                let p = [0, 1, 2].map(|k| Vec3::from(b.v[t[k] as usize].pos));
                let a = 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).length();
                for &i in t {
                    let c = b.v[i as usize].color;
                    for k in 0..3 {
                        sum[k] += a / 3.0 * eo_props::ground_plants::species::lin(c[k]);
                    }
                }
                area += a;
            }
            sum.map(|s| s / area)
        };
        for near in [true, false] {
            let m = mean(PlantDetail::ALL, near);
            for k in 0..3 {
                assert!((lo[k]..=hi[k]).contains(&m[k]), "near {near}: mean {m:?} outside the row {lo:?}..{hi:?}");
            }
            // (before: well under the row's darkest green)
            let old = mean(PlantDetail::NONE, near);
            println!("ivy leaves near {near}: linear mean {old:?} -> {m:?} (row {lo:?}..{hi:?})");
            assert!(old[1] < 0.6 * lo[1], "near {near}: old mean {old:?}");
        }
    }

    #[test]
    fn verge_cook_casts_and_materials_follow_the_detail() {
        use crate::props_lib::{GpuPropModel, NONE, P_BIG};
        let cook_with = |detail: PlantDetail, flags: u32| {
            let (mut meshes, mut v, mut i, mut materials, mut layers, mut sources, mut missing) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; crate::props_lib2::RENDER_MODEL_COUNT];
            // (the furniture's own material first, then the library's bark)
            let m_matte = push_mat(&mut materials, [255; 3], 0.85, 0.0, 0, 0);
            let m_atlas = push_mat(&mut materials, [255; 3], 0.9, 0.0, flags, 0);
            let mut out = Out { b: Builder::default(), meshes: &mut meshes, v: &mut v, i: &mut i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
            cook(&mut out, m_matte, m_atlas, bark_cell(), detail);
            let model = |f: Form| models[(crate::props_lib2::VERGE_LIFE_BASE + f as u32) as usize];
            let casts = [Form::WoodlandIvy, Form::LeafLitter, Form::MossyRoots, Form::FallenLog].map(|f| model(f).cast[0]);
            let atlas_verts = v.iter().filter(|p| p.material == m_atlas).count();
            (casts, materials.len(), bytemuck::cast_slice::<_, u8>(&v).to_vec(), i, atlas_verts)
        };
        let textured = crate::props_lib::P_TEX | P_BIG;
        let off = cook_with(PlantDetail::NONE, textured);
        let on = cook_with(PlantDetail::ALL, textured);
        assert_eq!(off.0, [0, 0, 0, 1]);
        assert_eq!(on.0, [0, 0, 1, 1]);
        assert_eq!(off.1, on.1, "the same materials both sides");
        assert_eq!(off.4, 0);
        assert!(on.4 > 500, "{} atlas bark vertices", on.4);
        // the atlas not loaded (its material flat): the wood as before, the roots still cast
        let flat = cook_with(PlantDetail { ivy_albedo: false, ..PlantDetail::ALL }, 0);
        assert_eq!(flat.4, 0);
        assert_eq!(flat.0, [0, 0, 1, 1]);
        assert!(flat.2 == off.2 && flat.3 == off.3, "the flat fallback draws the old verge");
    }

    /// (`--plant-bark`) The cook draws the fallen log in the fallen cypress's bark class and
    /// the roots in theirs (every atlas bark vertex the class's colour at its height, both
    /// classes present); off, every one in `--verge-bark`'s cypress tint; with
    /// `--no-verge-bark` the switch adds no atlas bark to the verge.
    #[test]
    fn plant_bark_draws_the_roots_and_log_in_their_classes() {
        use crate::props_lib::{GpuPropModel, NONE, P_BIG, P_TEX};
        let cook_with = |detail: PlantDetail| {
            let (mut meshes, mut v, mut i, mut materials, mut layers, mut sources, mut missing) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; crate::props_lib2::RENDER_MODEL_COUNT];
            let m_matte = push_mat(&mut materials, [255; 3], 0.85, 0.0, 0, 0);
            let m_atlas = push_mat(&mut materials, [255; 3], 0.9, 0.0, P_TEX | P_BIG, 0);
            let mut out = Out { b: Builder::default(), meshes: &mut meshes, v: &mut v, i: &mut i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
            cook(&mut out, m_matte, m_atlas, bark_cell(), detail);
            v.iter().filter(|p| p.material == m_atlas).map(|p| ([p.color[0], p.color[1], p.color[2]], p.pos[1])).collect::<Vec<_>>()
        };
        let verge = Bark::verge(0, bark_cell()).expect("the verge's bark");
        let (log, root) = (verge.of(BarkClass::CypressLog), verge.of(BarkClass::Root));
        let on = cook_with(PlantDetail::ALL);
        assert!(on.len() > 500, "{} atlas bark vertices", on.len());
        let (mut n_log, mut n_root) = (0, 0);
        for &(c, y) in &on {
            n_log += usize::from(c == log.colour(y));
            n_root += usize::from(c == root.colour(y));
            assert!(c == log.colour(y) || c == root.colour(y), "{c:?} at {y}: neither class's colour");
        }
        assert!(n_log > 100 && n_root > 100, "log {n_log} roots {n_root}");
        let off = cook_with(PlantDetail { plant_bark: false, ..PlantDetail::ALL });
        assert_eq!(off.len(), on.len());
        assert!(off.iter().all(|&(c, y)| c == verge.colour(y)));
        assert!(cook_with(PlantDetail { verge_bark: false, ..PlantDetail::ALL }).is_empty());
    }

    #[test]
    fn blackbird_keeps_feet_fixed_and_fits_brewers_length_range() {
        for hen in [false, true] {
            for near in [false, true] {
                let mut b = Builder::default();
                blackbird(&mut b, 0, hen, near);
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for v in &b.v {
                    lo = lo.min(v.pos[2]);
                    hi = hi.max(v.pos[2]);
                    if v.pos[1] < 0.025 {
                        assert_eq!(v.pad, 0);
                    }
                }
                assert!((0.20..=0.25).contains(&(hi - lo)));
                assert!(b.v.iter().any(|v| v.pad == 1.0f32.to_bits()));
            }
        }
    }

    #[test]
    fn park_furniture_and_woodland_meshes_stay_grounded_and_bounded() {
        let mut bench = Builder::default();
        park_bench(&mut bench, 0, 1, true);
        assert!(bench.v.iter().any(|v| v.pos[1] < -0.05));
        assert!(bench.v.iter().all(|v| v.pos[1] < 1.0 && v.pad == 0));

        let mut lamp = Builder::default();
        park_lamp(&mut lamp, 0, 1, true);
        let max_y = lamp.v.iter().map(|v| v.pos[1]).fold(0.0f32, f32::max);
        assert!((3.4..=4.0).contains(&max_y));
        assert!(lamp.v.iter().any(|v| v.pos[1] < -0.10));

        let atlas = test_atlas();
        for detail in [PlantDetail::NONE, PlantDetail::ALL] {
            let mut log = Builder::default();
            fallen_log(&mut log, 0, 1, true, detail, Some(&atlas));
            assert!(log.v.iter().any(|v| v.pos[1] < 0.0));
            assert!(log.v.len() > 100);

            let mut ivy = Builder::default();
            woodland_ivy(&mut ivy, 0, 1, true, detail);
            assert!(ivy.v.len() > 200);
            assert!(ivy.v.iter().any(|v| f32::from_bits(v.pad) > 0.0));
        }

        let mut lawn = Builder::default();
        lawn_sward(&mut lawn, 0, 1, 0);
        assert!(lawn.v.len() > 500);
        // Keep Phase 5 continuous grass-and-clover mat cheaper on GPU than Phase 3's ~1220 tris.
        assert!(lawn.opaque.len() / 3 <= 1000, "lawn_sward LOD0 tris {}", lawn.opaque.len() / 3);
        assert!(lawn.v.iter().any(|v| f32::from_bits(v.pad) > 0.0));
        assert!(lawn.v.iter().all(|v| v.pos[1] < 0.12));

        let mut litter = Builder::default();
        leaf_litter(&mut litter, 0, 1, true);
        assert!(litter.v.len() > 80);
        assert!(litter.v.iter().all(|v| v.pos[1] >= 0.0 && v.pos[1] < 0.06 && v.pad == 0));

        for detail in [PlantDetail::NONE, PlantDetail::ALL] {
            let mut roots = Builder::default();
            mossy_roots(&mut roots, 0, 1, true, detail, Some(&atlas));
            assert!(roots.v.iter().any(|v| v.pos[1] < -0.05));
            assert!(roots.v.iter().all(|v| v.pos[1] < 0.55));
            assert!(roots.v.len() > 150);
        }
    }
}
