//! The verge-life wood and ivy builders as they stood at 10f07da5 (before the
//! near-plant detail pass), kept verbatim for the tests: with a `PlantDetail`
//! field off, its builder must draw exactly these meshes (`--no-ivy-albedo`,
//! `--no-verge-bark` and `--no-plant-detail` restore the old output).
use super::*;

pub(super) fn woodland_ivy(b: &mut Builder, m_leaf: u32, m_wood: u32, near: bool) {
    let start = b.v.len();
    let runners = if near { 7 } else { 5 };
    for r_idx in 0..runners {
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
            let shade = 0.68 + 0.36 * (0.5 + 0.5 * ((r_idx * 7 + k * 3) as f32 * 1.37).sin());
            let root_c = scale_rgb([14, 34, 16], [shade, shade, shade]);
            let mid_c = scale_rgb([22, 52, 22], [shade, shade, shade]);
            let tip_c = if (r_idx + k) % 4 == 0 {
                scale_rgb([44, 78, 30], [shade, shade, shade])
            } else {
                scale_rgb([30, 62, 24], [shade, shade, shade])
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

pub(super) fn fallen_log(b: &mut Builder, m_bark: u32, m_moss: u32, near: bool) {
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
    // Broken forked weathered eucalyptus side limb & smaller stub branching off the main trunk.
    let (fork_c, fork_r) = spine(0.56);
    let fork_mid = fork_c + Vec3::new(0.28, 0.08, 0.24);
    let fork_tip = fork_c + Vec3::new(0.54, 0.02, 0.44);
    tube(b, m_bark, fork_c.to_array(), fork_mid.to_array(), fork_r * 0.56, if near { 7 } else { 4 }, [126, 112, 92]);
    tube(b, m_bark, fork_mid.to_array(), fork_tip.to_array(), fork_r * 0.34, if near { 6 } else { 4 }, [144, 126, 100]);
    if near {
        let (stub_c, stub_r) = spine(0.28);
        let stub_end = stub_c + Vec3::new(-0.22, 0.14, 0.12);
        tube(b, m_bark, stub_c.to_array(), stub_end.to_array(), stub_r * 0.42, 6, [118, 102, 82]);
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
            blade(
                b,
                m_bark,
                root,
                Vec3::new(side_s * 0.10, 0.028, 0.28 - 0.03 * k as f32),
                Vec3::new(0.038, 0.012, 0.0),
                Vec3::Y * 0.018,
                [86, 54, 40],
                [134, 102, 78],
            );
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

pub(super) fn mossy_roots(b: &mut Builder, m_bark: u32, m_moss: u32, near: bool) {
    let start = b.v.len();
    let roots = if near { 5usize } else { 3usize };
    let sides = if near { 7u32 } else { 4u32 };
    // Central gnarled root boss sunk cleanly below y=0 for steep hillsides.
    ball(
        b,
        m_bark,
        Vec3::new(0.0, 0.03, 0.0),
        Vec3::new(0.20, 0.11, 0.19),
        0.0,
        if near { 4 } else { 2 },
        [114, 96, 76],
        [72, 60, 48],
    );
    for k in 0..roots {
        let a0 = k as f32 * (TAU / roots as f32) + 0.38 * (k as f32 * 1.91).sin();
        let (dir, side) = radial(a0);
        let reach = 0.58 + 0.32 * (0.5 + 0.5 * (k as f32 * 2.37).cos());
        let knee_h = 0.075 + 0.068 * (0.5 + 0.5 * (k as f32 * 1.73).sin());
        let bend = (0.14 * if k % 2 == 0 { 1.0 } else { -1.0 }) * reach;
        let p0 = dir * 0.08 + Vec3::Y * 0.04;
        let p1 = dir * (reach * 0.38) + side * (bend * 0.45) + Vec3::Y * knee_h;
        let p2 = dir * (reach * 0.74) + side * bend + Vec3::Y * (knee_h * 0.32);
        let p3 = dir * reach + side * (bend * 1.15) - Vec3::Y * 0.14;
        let bark_hi = if k % 2 == 0 { [134, 118, 96] } else { [112, 96, 76] };
        let bark_lo = [84, 70, 56];
        tube(b, m_bark, p0.to_array(), p1.to_array(), 0.064, sides, bark_hi);
        tube(b, m_bark, p1.to_array(), p2.to_array(), 0.044, sides, bark_hi);
        tube(b, m_bark, p2.to_array(), p3.to_array(), 0.026, sides.max(4) - 1, bark_lo);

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
            tube(b, m_bark, p1.to_array(), sub_end.to_array(), 0.024, 4, bark_lo);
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
