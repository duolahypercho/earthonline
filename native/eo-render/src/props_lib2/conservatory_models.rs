//! Meter-scale annuals for the Conservatory's seasonal carpet beds, paired
//! mallards, a foraging Anna's hummingbird, and close-up verge turf meshes.
mod verge_life;
use super::{BEDDING_BASE, Builder, HUMMINGBIRD, LibExtras, Out, cyl, lathe, push_mat, torus, tube};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

fn point(b: &mut Builder, m: u32, p: Vec3, n: Vec3, color: [u8; 3]) -> u32 {
    b.vert(
        p.to_array(),
        n.normalize_or_zero().to_array(),
        [0.0; 2],
        color,
        m,
    )
}

fn point_uv(b: &mut Builder, m: u32, p: Vec3, n: Vec3, uv: [f32; 2], color: [u8; 3]) -> u32 {
    b.vert(
        p.to_array(),
        n.normalize_or_zero().to_array(),
        uv,
        color,
        m,
    )
}

fn mix_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| (a[i] as f32 * (1.0 - t) + b[i] as f32 * t).round() as u8)
}

fn scale_rgb(c: [u8; 3], f: [f32; 3]) -> [u8; 3] {
    std::array::from_fn(|i| (c[i] as f32 * f[i]).clamp(0.0, 255.0).round() as u8)
}

// A folded blade or petal, with a narrow base and rounded shoulders. Colour
// down its midrib and across its face is independent of the scene illuminant.
fn blade(
    b: &mut Builder,
    m: u32,
    base: Vec3,
    axis: Vec3,
    side: Vec3,
    ridge: Vec3,
    root: [u8; 3],
    face: [u8; 3],
) {
    let n = side.cross(axis).normalize_or_zero();
    let start = point_uv(b, m, base, n, [0.5, 0.0], root);
    let mid = base + axis * 0.64;
    let l = point_uv(
        b,
        m,
        mid - side,
        n - side.normalize_or_zero() * 0.24,
        [0.0, 0.62],
        face,
    );
    let r = point_uv(
        b,
        m,
        mid + side,
        n + side.normalize_or_zero() * 0.24,
        [1.0, 0.62],
        face,
    );
    let crease = point_uv(b, m, mid + ridge, n, [0.5, 0.62], mix_rgb(root, face, 0.68));
    let tip = point_uv(b, m, base + axis, n, [0.5, 1.0], face);
    for [a, c, d] in [
        [start, l, crease],
        [start, crease, r],
        [crease, l, tip],
        [crease, tip, r],
    ] {
        b.tri(false, a, c, d);
    }
}

// Open oval blade or cupped petal with rounded shoulders, midrib, and UVs.
fn oval(
    b: &mut Builder,
    m: u32,
    base: Vec3,
    axis: Vec3,
    side: Vec3,
    normal: Vec3,
    colors: [[u8; 3]; 2],
    petal: bool,
) {
    let first = b.v.len() as u32;
    let n = normal.normalize();
    let width = side.length();
    let side_dir = side.normalize_or_zero();
    for row in 0..=6 {
        let t = row as f32 / 6.0;
        let arc = (PI * t).sin().max(0.0);
        let breadth = if petal {
            arc.powf(0.58) * (0.48 + 0.86 * t)
        } else {
            arc.powf(0.85) * (1.15 - 0.38 * t)
        };
        let droop = if petal {
            0.14 * t - 0.22 * t * t
        } else {
            0.10 * t - 0.20 * t * t
        };
        for lane in [-1.0f32, 0.0, 1.0] {
            let mid = 1.0 - lane.abs();
            let ruffle = if petal {
                0.05 * (t * 9.0 + lane * 2.2).sin() * t * lane.abs()
            } else {
                0.0
            };
            let camber = if petal {
                0.22 * lane * lane + ruffle
            } else {
                0.18 * mid - 0.09 * lane * lane
            };
            let surface = base
                + axis * t
                + side * (lane * breadth)
                + n * (arc * width * camber + width * droop);
            let mix = (0.18 + 0.76 * t + 0.06 * mid).clamp(0.0, 1.0);
            let col = mix_rgb(colors[0], colors[1], mix);
            let vn = n + side_dir * (0.28 * lane) - axis.normalize_or_zero() * (0.16 * t);
            point_uv(b, m, surface, vn, [0.5 + 0.5 * lane, t], col);
        }
    }
    for row in 0..6 {
        for lane in 0..2 {
            let i = first + row * 3 + lane;
            b.tri(false, i, i + 1, i + 3);
            b.tri(false, i + 1, i + 4, i + 3);
        }
    }
}

/// Sculpted botanical leaf for close-up Conservatory bedding: 5-lane cross-section
/// with sunken central midrib groove, convex pleated lateral veins, scalloped
/// ovate-acuminate margin, natural downward arch, and deep base-to-tip shading.
#[allow(clippy::too_many_arguments)]
fn sculpted_leaf(
    b: &mut Builder,
    m: u32,
    base: Vec3,
    dir: Vec3,
    side_in: Vec3,
    length: f32,
    half_width: f32,
    lift: f32,
    roll: f32,
    seed: f32,
    age_shade: [f32; 3],
) {
    let first = b.v.len() as u32;
    let forward = dir.normalize_or_zero();
    let up0 = side_in.cross(forward).normalize_or_zero();
    let (sr, cr) = roll.sin_cos();
    let side_dir = (side_in.normalize_or_zero() * cr + up0 * sr).normalize_or_zero();
    let n0 = side_dir.cross(forward).normalize_or_zero();
    let n0 = if n0.y < 0.0 { -n0 } else { n0 };

    // Deep chlorophyll botanical greens (shady petiole/midrib -> rich glossy lamina -> sunlit tips).
    let root_col = scale_rgb([18, 42, 19], age_shade);
    let midrib_col = scale_rgb([54, 88, 36], age_shade);
    let lamina_dark = scale_rgb([28, 62, 24], age_shade);
    let lamina_lit = scale_rgb([56, 98, 38], age_shade);
    let tip_col = scale_rgb([74, 114, 45], age_shade);

    const ROWS: u32 = 7;
    const LANES: [f32; 5] = [-1.0, -0.48, 0.0, 0.48, 1.0];
    for row in 0..=ROWS {
        let t = row as f32 / ROWS as f32;
        // Ovate-acuminate outline: fuller near lower-middle shoulder, tapering to a pointed tip.
        let envelope = (PI * t.powf(0.76)).sin().max(0.0);
        let serration = if row > 0 && row < ROWS {
            1.0 + 0.095 * ((row as f32 * PI + seed).sin())
        } else {
            1.0
        };
        let w = half_width * envelope * (1.14 - 0.34 * t) * serration;
        // Graceful botanical arch: rises from stem, arches over and droops gently at tip.
        let arch = lift * t - (0.34 * length + 0.45 * lift) * t * t;
        let lateral_curve = 0.055 * length * (seed * 2.1).sin() * t * t;
        let spine = base + forward * (length * t) + n0 * arch + side_dir * lateral_curve;
        // Derivative of arch along leaf for accurate curving normal.
        let d_arch = (lift - 2.0 * (0.34 * length + 0.45 * lift) * t) / length.max(1e-3);
        let row_n = (n0 - forward * d_arch.clamp(-0.85, 0.85)).normalize_or_zero();

        // Lateral vein pleating: gentle undulating height ridges running diagonally from midrib.
        let vein_wave = (t * 20.5 + seed * 0.7).sin();

        for (li, &lane) in LANES.iter().enumerate() {
            let abs_l = lane.abs();
            // Sunken V-crease at midrib (lane == 0), convex arched cheek at |lane| == 0.48, gently curled edge.
            let groove = if li == 2 {
                -0.15 * w
            } else if li == 1 || li == 3 {
                (0.14 + 0.045 * vein_wave) * w
            } else {
                (-0.04 + 0.03 * vein_wave) * w
            };
            let pos = spine + side_dir * (lane * w) + row_n * groove;

            // Soft botanical cross-section normal (velvety satin rather than sharp plastic specular).
            let cross_tilt = match li {
                0 => -0.34,
                1 => -0.14 + 0.08 * vein_wave,
                2 => 0.0,
                3 => 0.14 - 0.08 * vein_wave,
                _ => 0.34,
            };
            let vn = (row_n + side_dir * cross_tilt + forward * (0.08 * vein_wave * abs_l))
                .normalize_or_zero();

            // Base-to-tip + midrib-to-margin + lateral vein tonal richness.
            let base_to_tip = mix_rgb(lamina_dark, lamina_lit, (t * 1.05).clamp(0.0, 1.0));
            let base_to_tip = mix_rgb(base_to_tip, tip_col, ((t - 0.62) / 0.38).clamp(0.0, 1.0) * 0.65);
            let mut col = mix_rgb(root_col, base_to_tip, (0.18 + 0.82 * t.powf(0.65)).clamp(0.0, 1.0));
            if li == 2 {
                // Slightly paler sunken central vein with deeper base shadow.
                col = mix_rgb(col, midrib_col, (0.48 * (1.0 - 0.35 * t)).clamp(0.0, 1.0));
            } else if li == 1 || li == 3 {
                let vein_hi = 0.5 + 0.5 * vein_wave;
                col = scale_rgb(col, [0.92 + 0.16 * vein_hi, 0.93 + 0.15 * vein_hi, 0.90 + 0.14 * vein_hi]);
            } else {
                // Subtle deeper tone along serrated outer edge.
                col = scale_rgb(col, [0.88, 0.91, 0.88]);
            }

            point_uv(b, m, pos, vn, [0.5 + 0.5 * lane, t], col);
        }
    }
    for row in 0..ROWS {
        for lane in 0..4u32 {
            let i = first + row * 5 + lane;
            b.tri(false, i, i + 1, i + 5);
            b.tri(false, i + 1, i + 6, i + 5);
        }
    }
}

fn corolla(b: &mut Builder, m: u32, base: Vec3, dir: Vec3, side: Vec3, scale: f32) {
    let axis = (dir + Vec3::Y * 0.44).normalize();
    let vertical = side.cross(axis).normalize();
    let first = b.v.len() as u32;
    // Deep crimson calyx base transitioning into velvety scarlet flared tubular corolla.
    let rings = [
        (0.0, 0.0024, 0.0, [118, 16, 24], [94, 14, 20]),
        (0.011, 0.0046, -0.001, [172, 22, 26], [136, 18, 24]),
        (0.024, 0.0056, 0.001, [212, 32, 30], [168, 24, 28]),
        (0.032, 0.0068, 0.0032, [232, 46, 38], [186, 28, 32]),
    ];
    for (distance, width, drop, top_c, bot_c) in rings {
        let phase = distance / 0.032;
        for j in 0..7 {
            let (sn, cs) = (TAU * j as f32 / 7.0).sin_cos();
            let normal = side * cs + vertical * sn;
            let lip = phase * phase * (0.0048 * sn.max(0.0) - 0.0022 * cs.abs());
            let v = base
                + (axis * (distance + lip) + side * (cs * width) + vertical * (sn * width + drop))
                    * scale;
            let col = mix_rgb(bot_c, top_c, (0.5 + 0.5 * sn).clamp(0.0, 1.0));
            point_uv(b, m, v, normal, [j as f32 / 7.0, phase], col);
        }
    }
    for row in 0..3 {
        for j in 0..7 {
            let a = first + row * 7 + j;
            let c = first + row * 7 + (j + 1) % 7;
            b.tri(false, a, c, a + 7);
            b.tri(false, c, c + 7, a + 7);
        }
    }
    let mouth = base + (axis * 0.032 + vertical * 0.0032) * scale;
    for sign in [-1.0, 1.0] {
        oval(
            b,
            m,
            mouth + side * (sign * 0.0026 * scale),
            (dir * 0.011 - vertical * 0.006 + side * sign * 0.0035) * scale,
            side * 0.0046 * scale,
            vertical,
            [[168, 22, 28], [238, 56, 44]],
            true,
        );
    }
}

fn ball(
    b: &mut Builder,
    m: u32,
    at: Vec3,
    radii: Vec3,
    tilt: f32,
    detail: u32,
    back: [u8; 3],
    belly: [u8; 3],
) {
    let base = b.v.len() as u32;
    let rot = glam::Mat3::from_rotation_x(tilt);
    for row in 0..=detail {
        let (s, c) = (PI * row as f32 / detail as f32).sin_cos();
        for col in 0..=detail * 2 {
            let (a, z) = (TAU * col as f32 / (detail * 2) as f32).sin_cos();
            let v = Vec3::new(a * s, c, z * s);
            let t = (v.y * 0.78 - v.z * 0.22 + 0.52).clamp(0.0, 1.0);
            let color =
                std::array::from_fn(|i| (belly[i] as f32 * (1.0 - t) + back[i] as f32 * t) as u8);
            point(b, m, at + rot * (v * radii), rot * (v / radii), color);
        }
    }
    let stride = detail * 2 + 1;
    for r in 0..detail {
        for c in 0..stride - 1 {
            let i = base + r * stride + c;
            if r > 0 {
                b.tri(false, i, i + 1, i + stride);
            }
            if r + 1 < detail {
                b.tri(false, i + 1, i + stride + 1, i + stride);
            }
        }
    }
}

// At 16 m the corolla spans only a few pixels. Keep its projected area and
// folded profile without submitting subpixel petals or the backs of calyces.
fn distant_head(b: &mut Builder, m: u32, head: Vec3, radial: Vec3, form: u32) {
    let (radius, lift, color) = match form {
        0 => (0.036, 0.007, [242, 162, 38]),
        1 => (0.034, 0.012, [148, 108, 184]),
        _ => (0.024, 0.086, [208, 34, 32]),
    };
    let normal = (Vec3::Y + radial * if form == 1 { 0.88 } else { 0.26 }).normalize();
    let side = normal.cross(radial).normalize();
    let across = normal.cross(side);
    let base = if form == 2 {
        head - Vec3::Y * lift
    } else {
        head
    };
    let center = point(b, m, base, normal, color);
    let corners: [u32; 5] = std::array::from_fn(|j| {
        let (sn, cs) = (TAU * j as f32 / 5.0).sin_cos();
        point(
            b,
            m,
            base + (side * cs + across * sn) * radius + normal * lift,
            normal,
            color,
        )
    });
    for j in 0..5 {
        b.tri(false, center, corners[j], corners[(j + 1) % 5]);
    }
}

fn annual(
    b: &mut Builder,
    m_leaf: u32,
    m_petal: u32,
    m_mulch: u32,
    form: u32,
    lod: u32,
    leafy: bool,
) {
    let seed = form as f32 * 1.43;
    // Fibrous shredded redwood bark mulch splinters & shed petals nestled flush on bed loam (LOD0).
    if lod == 0 {
        let mulch_palette: [([u8; 3], [u8; 3]); 4] = [
            ([70, 48, 34], [106, 76, 52]),  // weathered redwood bark shred
            ([88, 64, 44], [124, 92, 64]),  // sunlit pale cedar/bark splinter
            ([54, 40, 28], [84, 62, 44]),   // damp humus bark fibre
            ([78, 52, 36], [116, 82, 56]),  // warm fibrous redwood strip
        ];
        for k in 0..26usize {
            let a = k as f32 * 2.399963 + seed * 1.9 + 0.4;
            let rad = 0.04 + 0.24 * ((k as f32 + 0.35) / 26.0).sqrt();
            let dir = Vec3::new((a * 1.7 + 0.5).cos(), 0.0, (a * 1.7 + 0.5).sin());
            let side = Vec3::new(-dir.z, 0.0, dir.x);
            let base = Vec3::new(a.cos() * rad, 0.002 + 0.003 * (k % 3) as f32, a.sin() * rad);
            // Elongated organic bark shreds (4.0..9.2 cm long x 0.9..2.1 cm wide, tapered ends).
            let len = 0.040 + 0.052 * ((k as f32 * 2.13).sin().abs());
            let hw = 0.0046 + 0.0056 * ((k as f32 * 3.17).cos().abs());
            let tilt = 0.0025 + 0.0050 * ((k as f32 * 1.61).sin().abs());
            let curve = side * (len * 0.16 * if k % 2 == 0 { 1.0 } else { -1.0 });
            let (c0, c1) = mulch_palette[k % mulch_palette.len()];
            let n = (Vec3::Y * 0.93 + side * (0.20 * if k % 2 == 0 { 1.0 } else { -1.0 })).normalize();
            let p_mid = base + dir * (len * 0.52) + curve * 0.5 + Vec3::Y * tilt;
            let p_end = base + dir * len + curve + Vec3::Y * 0.001;
            let i0 = point_uv(b, m_mulch, base, n, [0.5, 0.0], c0);
            let i1 = point_uv(b, m_mulch, p_mid - side * hw, n, [0.05, 0.52], c1);
            let i2 = point_uv(b, m_mulch, p_mid + side * hw, n, [0.95, 0.52], c1);
            let i3 = point_uv(b, m_mulch, p_end, n, [0.5, 1.0], c0);
            b.tri(false, i0, i1, i2);
            b.tri(false, i1, i3, i2);
        }
        // Rich fallen crimson, violet, and golden flower petals & dropped salvia florets resting
        // naturally across the damp shredded redwood mulch.
        let petal_tone: ([u8; 3], [u8; 3]) = match form {
            0 => ([158, 70, 18], [228, 152, 42]),
            1 => ([64, 34, 98], [156, 114, 194]),
            _ => ([142, 26, 24], [218, 48, 38]),
        };
        let accent_tone: ([u8; 3], [u8; 3]) = match form {
            0 => ([136, 54, 16], [202, 118, 30]),
            1 => ([84, 48, 122], [182, 148, 212]),
            _ => ([118, 20, 22], [188, 36, 32]),
        };
        for k in 0..12usize {
            let a = k as f32 * 2.399963 + seed * 2.7 + 0.85;
            let rad = 0.055 + 0.185 * ((k as f32 + 0.35) / 12.0).sqrt();
            let dir = Vec3::new((a * 2.3 + k as f32 * 0.7).cos(), 0.0, (a * 2.3 + k as f32 * 0.7).sin());
            let side = Vec3::new(-dir.z, 0.0, dir.x);
            let base = Vec3::new(a.cos() * rad, 0.0045 + 0.0028 * (k % 3) as f32, a.sin() * rad);
            let (fp_base, fp_tip) = if k % 3 == 0 { accent_tone } else { petal_tone };
            let plen = 0.016 + 0.011 * ((k as f32 * 1.91).sin().abs());
            let pwid = 0.0055 + 0.0038 * ((k as f32 * 2.53).cos().abs());
            blade(
                b,
                m_petal,
                base,
                dir * plen + Vec3::Y * (0.0025 + 0.0025 * (k % 2) as f32),
                side * pwid,
                Vec3::Y * 0.0022,
                fp_base,
                fp_tip,
            );
        }
    }
    if leafy {
        // Basal rosette leaves: deeper mature shaded forest-emerald framing the bed mulch.
        let count = [20, 14, 9][lod as usize];
        for k in 0..count {
            let angle = k as f32 * 2.39996 + seed + 0.16 * (k as f32 * 1.73).sin();
            let rad = Vec3::new(angle.cos(), 0.0, angle.sin());
            let cross = Vec3::new(-rad.z, 0.0, rad.x);
            let extent = 0.115 + 0.095 * (angle * 2.27).cos().abs();
            let base = rad * (0.036 + 0.058 * (angle * 1.3).sin().abs())
                + Vec3::Y * (0.022 + 0.018 * (k % 3) as f32);
            let half_w = 0.028 + 0.021 * (angle * 3.1).sin().abs();
            // Deeper shaded lower-canopy chlorophyll tones with organic leaf-age variety.
            let shade_k = 0.64 + 0.34 * (0.5 + 0.5 * (k as f32 * 2.11 + seed).sin());
            let warm_k = 0.88 + 0.20 * (0.5 + 0.5 * (k as f32 * 3.47).cos());
            if lod == 0 {
                let lift = 0.026 + 0.040 * (0.5 + 0.5 * (angle * 1.9).cos());
                let roll = 0.42 * (k as f32 * 2.71).sin();
                sculpted_leaf(
                    b,
                    m_leaf,
                    base,
                    rad,
                    cross,
                    extent,
                    half_w,
                    lift,
                    roll,
                    k as f32 * 1.37 + seed,
                    [shade_k * warm_k, shade_k * 0.98, shade_k * (1.08 - 0.14 * warm_k)],
                );
            } else {
                let axis = rad * extent + Vec3::Y * (0.018 + 0.030 * (angle * 1.8).cos());
                let root_c = scale_rgb([20, 42, 18], [shade_k, shade_k, shade_k]);
                let face_c = scale_rgb([46, 80, 34], [shade_k * warm_k, shade_k, shade_k]);
                blade(b, m_leaf, base, axis, cross * half_w, Vec3::Y * 0.009, root_c, face_c);
            }
        }
    }
    for stem in 0..8 {
        // Keep stem 0 exact for form 2 so the Anna's hummingbird hovers at the first scarlet spike.
        let a = if stem == 0 && form == 2 {
            seed
        } else {
            stem as f32 * 2.39996 + seed + 0.18 * (stem as f32 * 1.7).cos()
        };
        let radial = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        let reach = if stem == 0 && form == 2 {
            0.235 * (0.35 / 8.0_f32).sqrt()
        } else {
            (0.22 + 0.062 * (stem as f32 * 2.3).sin()) * ((stem as f32 + 0.35) / 8.0).sqrt()
        };
        // Organic height & maturity staging: mix tall mature spikes, mid blooms, and shorter budding shoots.
        let stage_dh = if form == 2 {
            match stem {
                0 => 0.0,
                3 => 0.088,
                5 => 0.048,
                2 | 6 => -0.095,
                _ => 0.025 * (stem as f32 * 2.1).sin(),
            }
        } else {
            0.048 * (stem as f32 * 1.8).sin()
        };
        let height =
            (0.22 + 0.11 * (a * 2.7).sin().abs() + if form == 2 { 0.13 } else { 0.0 } + stage_dh)
                .max(0.15);
        let root = radial * reach * 0.34;
        let lean_out = if stem == 0 && form == 2 {
            Vec3::ZERO
        } else {
            radial * (0.036 * (stem as f32 * 2.5).cos())
        };
        let bend = side * (0.028 * (stem as f32 * 1.9).sin()) + lean_out * 0.5;
        let head = radial * reach + lean_out + Vec3::Y * height;
        let mid_stem = root.lerp(head, 0.52) + bend;
        if lod == 0 {
            let lower_col = [44, 66, 30];
            let upper_col = if form == 2 { [84, 36, 34] } else { [56, 80, 34] };
            tube(b, m_leaf, root.to_array(), mid_stem.to_array(), 0.0030, 4, lower_col);
            tube(b, m_leaf, mid_stem.to_array(), head.to_array(), 0.0024, 4, upper_col);
        }
        let leaf_count = if lod == 0 {
            7
        } else if lod == 1 {
            3
        } else {
            1
        };
        for j in 0..leaf_count {
            let angle = a + j as f32 * 2.38 + 0.22 * (stem as f32).sin();
            let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
            let width = Vec3::new(-dir.z, 0.0, dir.x);
            let frac = 0.16 + 0.088 * j as f32;
            let joint = if frac < 0.52 {
                root.lerp(mid_stem, frac / 0.52)
            } else {
                mid_stem.lerp(head, (frac - 0.52) / 0.48)
            };
            // Lower stem leaves are broader/darker mature foliage; upper leaves are smaller tender olive shoots.
            let len = (0.066 + 0.048 * (angle * 1.9).sin().abs()) * (1.16 - 0.40 * frac);
            let half_w = if form == 2 { 0.028 } else { 0.024 } * (1.14 - 0.36 * frac);
            let young = 0.74 + 0.44 * frac + 0.12 * ((stem * 3 + j) as f32 * 1.7).sin();
            let fresh_warm = 0.90 + 0.18 * frac;
            if lod == 0 {
                let lift = 0.018 + 0.026 * (1.0 - 0.38 * frac);
                let roll = 0.48 * ((stem + j * 2) as f32 * 1.61).sin();
                sculpted_leaf(
                    b,
                    m_leaf,
                    joint,
                    dir,
                    width,
                    len,
                    half_w,
                    lift,
                    roll,
                    (stem * 7 + j) as f32,
                    [young * fresh_warm, young * 1.02, young * (0.94 - 0.10 * frac)],
                );
                continue;
            }
            let root_c = scale_rgb([22, 46, 20], [young, young, young]);
            let face_c = scale_rgb([52, 88, 36], [young * fresh_warm, young * 1.02, young * 0.90]);
            blade(
                b,
                m_leaf,
                joint,
                dir * len + Vec3::Y * 0.028,
                width * if lod == 2 { 0.050 } else { half_w * 0.92 },
                Vec3::Y * 0.011,
                root_c,
                face_c,
            );
        }
        if lod == 2 {
            distant_head(b, m_petal, head, radial, form);
            continue;
        }
        if form == 2 {
            // Varied bloom stages: mature tall racemes (7-8 whorls), mid spikes (6), and young budding shoots (3-4).
            let young_shoot = stem == 2 || stem == 6;
            let levels = if lod == 0 {
                if young_shoot { 4 } else if stem == 0 || stem == 3 { 8 } else { 6 }
            } else {
                if young_shoot { 3 } else { 4 }
            };
            let raceme_h = if young_shoot { 0.068 } else { 0.124 };
            for j in 0..levels {
                let t_lvl = j as f32 / levels as f32;
                let angle = a + 2.35 * j as f32;
                let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
                let cross = Vec3::new(-dir.z, 0.0, dir.x);
                let joint = head - Vec3::Y * (raceme_h * (1.0 - t_lvl));
                for sign in [-1.0, 1.0] {
                    if lod == 0 {
                        let bud_scale = if young_shoot { 0.78 } else { 1.12 };
                        corolla(
                            b,
                            m_petal,
                            joint,
                            dir * sign,
                            cross * sign,
                            (bud_scale - 0.30 * t_lvl).max(0.50),
                        );
                        continue;
                    }
                    let lip = dir * sign * 0.030 + Vec3::Y * 0.017;
                    blade(
                        b,
                        m_petal,
                        joint,
                        lip,
                        cross * sign * 0.009,
                        Vec3::Y * 0.004,
                        [126, 20, 24],
                        [204, 34, 32],
                    );
                    blade(
                        b,
                        m_petal,
                        joint + lip * 0.58,
                        lip * 0.62 - Vec3::Y * 0.014,
                        cross * sign * 0.011,
                        Vec3::Y * 0.003,
                        [168, 24, 28],
                        [236, 54, 42],
                    );
                }
            }
            if lod == 0 {
                // Tight crimson terminal buds (younger shoots show deeper crimson-olive bract tips).
                ball(
                    b,
                    m_petal,
                    head + Vec3::Y * 0.014,
                    Vec3::new(0.0065, if young_shoot { 0.018 } else { 0.014 }, 0.0065),
                    0.0,
                    3,
                    if young_shoot { [156, 36, 30] } else { [196, 32, 32] },
                    if young_shoot { [78, 56, 28] } else { [112, 18, 22] },
                );
            }
            continue;
        }
        if stem == 6 && lod < 2 {
            ball(
                b,
                m_leaf,
                head,
                Vec3::new(0.011, 0.015, 0.010),
                0.24,
                3,
                [120, 134, 54],
                [46, 78, 32],
            );
            continue;
        }
        // The pansy faces the path at a range of inclinations; calendula opens upward.
        let upright = if form == 1 { 0.88 } else { 0.26 };
        let tilt = (radial * upright + Vec3::Y).normalize();
        let across = tilt.cross(side);
        let rays = if form == 1 {
            5
        } else if lod == 0 {
            16
        } else {
            8
        };
        let radius = if form == 1 { 0.036 } else { 0.040 };
        for j in 0..rays {
            let t = TAU * j as f32 / rays as f32 + a;
            let along = side * t.cos() + across * t.sin();
            let width = along.cross(tilt);
            let (base_c, tip_c) = if form == 0 {
                ([168, 64, 14], [248, 168 + (j % 3) as u8 * 12, 42])
            } else if j <= 1 {
                ([44, 20, 72], [134, 92, 182])
            } else {
                ([48, 22, 76], [186, 146, 212])
            };
            if lod == 0 {
                oval(
                    b,
                    m_petal,
                    head,
                    along * radius + tilt * 0.009,
                    width * radius * if form == 1 { 0.68 } else { 0.21 },
                    tilt,
                    [base_c, tip_c],
                    true,
                );
                continue;
            }
            blade(
                b,
                m_petal,
                head,
                along * radius + tilt * 0.009,
                width * radius * if form == 1 { 0.65 } else { 0.22 },
                tilt * 0.003,
                base_c,
                tip_c,
            );
        }
        if lod < 2 {
            let (top_eye, bot_eye) = if form == 0 {
                ([178, 102, 22], [96, 52, 14])
            } else {
                ([246, 190, 42], [164, 102, 22])
            };
            ball(
                b,
                m_petal,
                head + tilt * 0.006,
                Vec3::new(0.0085, 0.0055, 0.0085),
                0.0,
                3,
                top_eye,
                bot_eye,
            );
        }
    }
    for v in &mut b.v {
        v.pad = (v.pos[1].max(0.0) * 0.047).to_bits();
    }
}

fn hummingbird(b: &mut Builder, m: u32) {
    // Cross sections in metres from the tail coverts, across the breast and
    // nape to the forehead. A continuous throat profile carries the slim bill.
    let rings = [
        (-0.034, -0.012, 0.001, 0.002),
        (-0.026, -0.009, 0.006, 0.007),
        (-0.014, -0.004, 0.0105, 0.012),
        (0.0, 0.001, 0.013, 0.015),
        (0.012, 0.006, 0.013, 0.015),
        (0.021, 0.011, 0.012, 0.0127),
        (0.028, 0.015, 0.0108, 0.0102),
        (0.034, 0.016, 0.008, 0.007),
        (0.038, 0.016, 0.002, 0.002),
    ];
    let first = b.v.len() as u32;
    let rows = (rings.len() - 1) * 5;
    let center = |row: usize| {
        let i = (row / 5).min(rings.len() - 2);
        let t = (row - i * 5) as f32 / 5.0;
        let a = rings[i];
        let c = rings[i + 1];
        (
            a.0 + (c.0 - a.0) * t,
            a.1 + (c.1 - a.1) * t,
            a.2 + (c.2 - a.2) * t,
            a.3 + (c.3 - a.3) * t,
        )
    };
    let section = |row: usize, sn: f32, cs: f32| {
        let (z, y, w, h) = center(row);
        Vec3::new(cs * w, y + sn * h, z)
    };
    for row in 0..=rows {
        for col in 0..32 {
            let (sn, cs) = (TAU * col as f32 / 32.0).sin_cos();
            let v = section(row, sn, cs);
            let tangent =
                section((row + 1).min(rows), sn, cs) - section(row.saturating_sub(1), sn, cs);
            let normal = Vec3::new(-sn, cs, 0.0).cross(tangent).normalize();
            let back = (sn * 1.15 + 0.39).clamp(0.0, 1.0);
            let feather = (row as f32 * 1.83 + col as f32 * 2.38 + 0.7 * (row % 2) as f32).cos();
            let fleck = if v.z > 0.01 && sn < -0.24 && feather > 0.55 {
                0.79
            } else {
                1.0
            };
            let col = std::array::from_fn(|i| {
                (([182., 183., 169.][i] * (1.0 - back) + [61., 89., 58.][i] * back)
                    * (0.95 + 0.055 * feather)
                    * fleck) as u8
            });
            point(b, m, v, normal, col);
        }
    }
    for row in 0..rows as u32 {
        for col in 0..32 {
            let a = first + row * 32 + col;
            let c = first + row * 32 + (col + 1) % 32;
            b.tri(false, a, c, a + 32);
            b.tri(false, c, c + 32, a + 32);
        }
    }
    let eye = Vec3::new(0.0106, 0.018, 0.028);
    for sign in [-1.0, 1.0] {
        ball(
            b,
            m,
            eye * Vec3::new(sign, 1.0, 1.0),
            Vec3::splat(0.0021),
            0.0,
            4,
            [30, 32, 27],
            [18, 20, 19],
        );
        ball(
            b,
            m,
            Vec3::new(sign * 0.0114, 0.0186, 0.0238),
            Vec3::new(0.0009, 0.0012, 0.0026),
            -0.21,
            4,
            [180, 178, 160],
            [151, 154, 144],
        );
        let root = Vec3::new(0.007 * sign, 0.006, 0.009);
        let first = b.v.len();
        blade(
            b,
            m,
            root,
            Vec3::new(0.049 * sign, 0.005, -0.018),
            Vec3::new(0.003, 0.0, 0.009 * sign),
            Vec3::Y * 0.003,
            [68, 77, 62],
            [85, 79, 73],
        );
        // The overlapping primaries sweep aft. Their wing roots and the
        // membrane use exactly the same posed transform in every render pass.
        for k in 0..7 {
            let t = k as f32 / 6.0;
            let start = root + Vec3::new((0.007 + 0.019 * t) * sign, 0.001, -0.001);
            let axis = Vec3::new((0.019 + 0.006 * t) * sign, 0.001, -0.019 + 0.009 * t);
            oval(
                b,
                m,
                start,
                axis,
                Vec3::new(0.0018, 0.0, 0.0025 * sign),
                Vec3::Y,
                [[56, 63, 55], [88, 85, 75]],
                false,
            );
        }
        for v in &mut b.v[first..] {
            v.pad = 1.0f32.to_bits();
        }
        blade(
            b,
            m,
            Vec3::new(0.002 * sign, -0.005, -0.014),
            Vec3::new(0.004 * sign, -0.010, -0.032),
            Vec3::new(0.0035, 0.0, 0.0),
            Vec3::Y * 0.001,
            [63, 85, 59],
            [62, 62, 55],
        );
    }
    tube(
        b,
        m,
        [0.0, 0.016, 0.033],
        [0.0, 0.0165, 0.046],
        0.0016,
        6,
        [40, 42, 36],
    );
    tube(
        b,
        m,
        [0.0, 0.0165, 0.046],
        [0.0, 0.017, 0.056],
        0.0008,
        5,
        [39, 39, 36],
    );
}

#[derive(Clone, Copy)]
struct MallardMats {
    feather: u32,
    irid: u32,
    bill: u32,
    eye: u32,
}

fn loft_section(
    b: &mut Builder,
    m: u32,
    rows: usize,
    cols: usize,
    eval: impl Fn(usize, f32, f32) -> (Vec3, [u8; 3], [f32; 2]),
) {
    let first = b.v.len() as u32;
    let pts: Vec<Vec<(Vec3, [u8; 3], [f32; 2])>> = (0..=rows)
        .map(|r| {
            (0..cols)
                .map(|c| {
                    let (sn, cs) = (TAU * c as f32 / cols as f32).sin_cos();
                    eval(r, sn, cs)
                })
                .collect()
        })
        .collect();
    for r in 0..=rows {
        let r0 = r.saturating_sub(1);
        let r1 = (r + 1).min(rows);
        for c in 0..cols {
            let c0 = (c + cols - 1) % cols;
            let c1 = (c + 1) % cols;
            let (p, col, uv) = pts[r][c];
            let dt = pts[r1][c].0 - pts[r0][c].0;
            let dc = pts[r][c1].0 - pts[r][c0].0;
            let mut n = dc.cross(dt);
            if n.length_squared() < 1e-12 {
                n = Vec3::new(p.x, p.y.max(0.05), p.z);
            }
            point_uv(b, m, p, n.normalize_or_zero(), uv, col);
        }
    }
    let cols_u = cols as u32;
    for r in 0..rows as u32 {
        for c in 0..cols_u {
            let a = first + r * cols_u + c;
            let bb = first + r * cols_u + (c + 1) % cols_u;
            b.tri(false, a, bb, a + cols_u);
            b.tri(false, bb, bb + cols_u, a + cols_u);
        }
    }
}

/// Sculpted floating Mallard (*Anas platyrhynchos*), drake (`!hen`) or hen (`hen`).
/// Waterline is local Y=0; lower breast keel extends below Y=-0.04 m. Total length
/// ~0.56 m; animated head/neck group (`v.pad = 1.0`) joins seamlessly at the chest
/// pivot `(0.0, 0.14, 0.115)` used by `props_instance.wgsl`.
fn mallard(b: &mut Builder, mats: MallardMats, hen: bool, lod: u32) {
    let sub = if lod == 0 { 3usize } else { 1usize };
    let cols = if lod == 0 { 24usize } else { 12usize };

    // 1. Continuous anatomical floating body loft: upturned pointed stern -> broad buoyant
    // flanks with flattened waterline chine -> full rounded breast -> shoulder collar.
    // Tuple: (z, y_center, half_width, top_height, bottom_depth)
    let body_ctrl: [(f32, f32, f32, f32, f32); 11] = [
        (-0.275, 0.112, 0.004, 0.004, 0.004), // pointed stern tail tip
        (-0.235, 0.098, 0.032, 0.024, 0.018), // upper/lower tail coverts
        (-0.185, 0.082, 0.064, 0.044, 0.048), // black rump / rear flanks
        (-0.120, 0.068, 0.088, 0.064, 0.080), // rear wing-covert fullness
        (-0.045, 0.058, 0.100, 0.074, 0.098), // widest buoyant mid-flank (keel y=-0.040)
        (0.030, 0.056, 0.096, 0.074, 0.102),  // forward flank / scapulars (keel y=-0.046)
        (0.095, 0.064, 0.084, 0.070, 0.092),  // chest swell
        (0.145, 0.078, 0.066, 0.058, 0.066),  // proud rounded breast front
        (0.172, 0.095, 0.042, 0.036, 0.036),  // upper breast curve
        (0.160, 0.124, 0.034, 0.022, 0.020),  // shoulder collar base
        (0.122, 0.142, 0.024, 0.014, 0.012),  // closed inner neck seat
    ];
    let body_rows = (body_ctrl.len() - 1) * sub;
    let body_sample = |row: usize| {
        let i = (row / sub).min(body_ctrl.len() - 2);
        let t = (row - i * sub) as f32 / sub as f32;
        let t = t * t * (3.0 - 2.0 * t);
        let a = body_ctrl[i];
        let c = body_ctrl[i + 1];
        (
            a.0 + (c.0 - a.0) * t,
            a.1 + (c.1 - a.1) * t,
            a.2 + (c.2 - a.2) * t,
            a.3 + (c.3 - a.3) * t,
            a.4 + (c.4 - a.4) * t,
        )
    };
    loft_section(b, mats.feather, body_rows, cols, |row, sn, cs| {
        let (z, yc, w, ht, hb) = body_sample(row);
        // Duck boat hull cross-section: gently flattened lower chine, domed mantle, slight saddle groove.
        let chine = 1.0 + 0.10 * (-sn).max(0.0) * (1.0 - sn * sn);
        let x = cs * w * chine;
        let y_off = if sn >= 0.0 {
            sn * ht * (1.0 - 0.06 * cs * cs)
        } else {
            sn * hb
        };
        let p = Vec3::new(x, yc + y_off, z);
        let u_along = row as f32 / body_rows as f32;
        let v_around = 0.5 + 0.5 * sn;

        let col = if !hen {
            // Drake plumage: mahogany-chestnut breast, finely vermiculated silver-grey flanks,
            // mottled grey-brown mantle, velvet-black rump, crisp white tail edge.
            let vermic = 0.5 + 0.5 * (z * 165.0 + sn * 9.0).sin();
            let flank = mix_rgb([154, 152, 146], [202, 198, 190], vermic);
            let mantle = mix_rgb([74, 68, 60], [116, 108, 94], 0.5 + 0.5 * (z * 78.0 + cs * 13.0).cos());
            let breast = mix_rgb([92, 38, 24], [134, 58, 34], (0.4 + 0.6 * sn.max(0.0)).clamp(0.0, 1.0));
            let rump = [22, 24, 28];
            let white_tail = [224, 222, 214];
            let back_w = ((sn - 0.34) / 0.42).clamp(0.0, 1.0);
            let mut c = mix_rgb(flank, mantle, back_w);
            // Smooth chestnut breast shield forward of z = 0.055.
            let breast_w = ((z - 0.045) / 0.055).clamp(0.0, 1.0) * (1.0 - ((sn - 0.68) / 0.30).clamp(0.0, 1.0));
            c = mix_rgb(c, breast, breast_w);
            // Velvet-black rump & tail coverts aft of z = -0.145, bright white tail tip.
            let rump_w = ((-0.135 - z) / 0.055).clamp(0.0, 1.0);
            c = mix_rgb(c, rump, rump_w);
            if z < -0.225 && sn.abs() < 0.45 {
                c = mix_rgb(c, white_tail, ((-0.225 - z) / 0.035).clamp(0.0, 1.0));
            }
            c
        } else {
            // Hen plumage: rich natural mottled dark-sepia & warm taupe-brown scalloped feathers
            // (authentic SF female mallard tones, avoiding overly bright peach-orange).
            let scallop = (z * 64.0 + (cs * 7.5).sin() * 2.1).sin() * (sn * 16.0 + cs * 14.0).cos();
            let dark_center = [44, 31, 20];
            let warm_mid = [92, 68, 44];
            let buff_edge = [142, 114, 78];
            let cream_belly = [148, 124, 90];
            let base = if scallop > 0.16 {
                mix_rgb(warm_mid, buff_edge, ((scallop - 0.16) / 0.84).clamp(0.0, 1.0))
            } else {
                mix_rgb(dark_center, warm_mid, ((scallop + 1.0) / 1.16).clamp(0.0, 1.0))
            };
            let belly_w = ((-sn - 0.25) / 0.65).clamp(0.0, 1.0);
            let dorsal_dark = ((sn - 0.35) / 0.65).clamp(0.0, 1.0);
            let c = mix_rgb(base, cream_belly, belly_w * 0.45);
            mix_rgb(c, [42, 30, 20], dorsal_dark * 0.48)
        };
        (p, col, [u_along, v_around])
    });

    // 2. Sculpted folded wing shells, metallic blue white-bordered speculum, primary tips & tail.
    for side in [-1.0f32, 1.0] {
        // Upper folded wing mantle/coverts hugging the flank cleanly.
        let wing_feathers = if lod == 0 { 11 } else { 5 };
        for k in 0..wing_feathers {
            let t = k as f32 / (wing_feathers - 1) as f32;
            let root = Vec3::new(
                side * (0.056 + 0.032 * (PI * t).sin()),
                0.122 - 0.042 * t,
                0.066 - 0.028 * t,
            );
            let len = 0.228 - 0.046 * t;
            let axis = Vec3::new(-side * (0.026 + 0.018 * (1.0 - t)), 0.004 + 0.014 * (1.0 - t), -len);
            let cross = Vec3::new(side * 0.009, 0.017, 0.002);
            let outward = Vec3::new(side * 0.82, 0.56, 0.05).normalize();
            let is_speculum = (0.50..=0.72).contains(&t);
            let is_white_bar = (0.42..0.50).contains(&t) || (0.72..=0.80).contains(&t);
            let mat = if is_speculum { mats.irid } else { mats.feather };
            let colors = if is_speculum {
                [[24, 48, 132], [44, 82, 186]]
            } else if is_white_bar {
                [[208, 206, 196], [230, 228, 218]]
            } else if !hen {
                if t < 0.42 {
                    [[94, 86, 74], [62, 58, 52]]
                } else {
                    [[162, 158, 150], [116, 114, 108]]
                }
            } else if k % 2 == 0 {
                [[114, 86, 56], [46, 33, 21]]
            } else {
                [[84, 62, 38], [134, 104, 70]]
            };
            oval(b, mat, root, axis, cross, outward, colors, false);
        }
        // Tapered dark primary wing tips tucked sleekly over the rump.
        for k in 0..if lod == 0 { 4 } else { 2 } {
            let t = k as f32 / 3.0;
            let root = Vec3::new(side * (0.038 - 0.012 * t), 0.112 - 0.009 * t, -0.098 - 0.016 * t);
            let axis = Vec3::new(-side * (0.036 - 0.006 * t), 0.006, -0.145 + 0.012 * t);
            let col = if !hen {
                [[56, 54, 52], [32, 32, 34]]
            } else {
                [[66, 48, 32], [38, 28, 19]]
            };
            oval(
                b,
                mats.feather,
                root,
                axis,
                Vec3::new(side * 0.007, 0.010, 0.0),
                Vec3::new(side * 0.45, 0.88, 0.0),
                col,
                false,
            );
        }
        // Sleek layered upturned tail feathers hugging the rump contour.
        for k in 0..3 {
            let t = k as f32 / 2.0;
            let root = Vec3::new(side * (0.010 + 0.014 * t), 0.094 + 0.004 * t, -0.198);
            let axis = Vec3::new(side * 0.008 * t, 0.022 + 0.006 * t, -0.084 + 0.008 * t);
            let col = if !hen {
                if k == 2 {
                    [[208, 206, 198], [234, 232, 224]]
                } else {
                    [[32, 34, 38], [56, 58, 62]]
                }
            } else {
                [[94, 72, 48], [142, 116, 82]]
            };
            oval(b, mats.feather, root, axis, Vec3::X * 0.012, Vec3::Y, col, false);
        }
    }
    // Iconic curled black drake tail feathers ("drake curl") arching above the rump.
    if !hen && lod == 0 {
        for side in [-1.0f32, 1.0] {
            let pts = [
                Vec3::new(side * 0.007, 0.114, -0.215),
                Vec3::new(side * 0.009, 0.138, -0.242),
                Vec3::new(side * 0.008, 0.156, -0.228),
                Vec3::new(side * 0.006, 0.152, -0.205),
            ];
            for seg in pts.windows(2) {
                tube(b, mats.irid, seg[0].to_array(), seg[1].to_array(), 0.0045, 5, [18, 22, 26]);
            }
        }
    }

    // 3. Animated S-curved neck + separate horizontal skull loft (zero self-intersection
    // from every angle, including forward dabbling pitch). All vertices from `moving`
    // onward pivot cleanly around `(0.0, 0.14, 0.115)`.
    let moving = b.v.len();
    let head_mat = if !hen { mats.irid } else { mats.feather };

    // 3a. Strictly horizontal-ring vertical S-curved neck loft from upper breast to throat/nape.
    let neck_ctrl: [(f32, f32, f32, f32); 7] = [
        (0.115, 0.118, 0.038, 0.044), // nested inside upper breast
        (0.112, 0.146, 0.034, 0.039), // lower neck (chestnut on drake)
        (0.108, 0.172, 0.030, 0.035), // white drake neck collar
        (0.112, 0.194, 0.029, 0.033), // graceful S-curve inflection
        (0.124, 0.212, 0.032, 0.037), // upper neck meeting throat/nape
        (0.134, 0.228, 0.034, 0.040), // nested cleanly inside skull base
        (0.138, 0.236, 0.012, 0.014), // closed cap inside skull
    ];
    let n_sub = if lod == 0 { 2usize } else { 1usize };
    let n_rows = (neck_ctrl.len() - 1) * n_sub;
    let n_cols = if lod == 0 { 18usize } else { 10usize };
    let neck_sample = |row: usize| {
        let i = (row / n_sub).min(neck_ctrl.len() - 2);
        let t = (row - i * n_sub) as f32 / n_sub as f32;
        let a = neck_ctrl[i];
        let c = neck_ctrl[i + 1];
        (
            a.0 + (c.0 - a.0) * t,
            a.1 + (c.1 - a.1) * t,
            a.2 + (c.2 - a.2) * t,
            a.3 + (c.3 - a.3) * t,
        )
    };
    loft_section(b, head_mat, n_rows, n_cols, |row, sn, cs| {
        let (zc, yc, rx, rz) = neck_sample(row);
        let p = Vec3::new(cs * rx, yc, zc + sn * rz);
        let u = row as f32 / n_rows as f32;
        let col = if !hen {
            if p.y < 0.158 {
                [108, 46, 28]
            } else if p.y < 0.174 {
                let ring = if sn < -0.55 { 0.45 } else { 1.0 };
                mix_rgb([24, 76, 52], [234, 232, 224], ring)
            } else {
                mix_rgb([16, 66, 46], [28, 100, 64], (1.0 - sn.abs()).clamp(0.0, 1.0))
            }
        } else {
            let streak = 0.5 + 0.5 * (p.y * 110.0 + cs * 14.0).sin();
            let nape = if sn < -0.35 { 0.55 } else { 0.0 };
            mix_rgb(mix_rgb([96, 72, 48], [148, 120, 84], streak), [52, 37, 25], nape)
        };
        (p, col, [u, 0.5 + 0.5 * cs])
    });

    // 3b. Clean front-to-back anatomical Anatidae skull loft along +Z (occiput -> cheeks -> forehead -> bill root).
    // (z, y_center, half_width_x, half_height_y)
    let skull_ctrl: [(f32, f32, f32, f32); 9] = [
        (0.086, 0.236, 0.008, 0.008), // rounded occiput back cap
        (0.096, 0.238, 0.028, 0.026), // hindcrown
        (0.114, 0.240, 0.039, 0.035), // full rounded hind cheeks
        (0.136, 0.242, 0.042, 0.038), // widest dome crown
        (0.158, 0.240, 0.039, 0.035), // eye socket & cheek plane
        (0.176, 0.236, 0.031, 0.027), // gently sloped forehead
        (0.190, 0.232, 0.023, 0.019), // loral feathering above culmen
        (0.200, 0.229, 0.016, 0.013), // bill root overlap
        (0.205, 0.228, 0.005, 0.005), // closed front cap inside bill
    ];
    let s_sub = if lod == 0 { 2usize } else { 1usize };
    let s_rows = (skull_ctrl.len() - 1) * s_sub;
    let s_cols = if lod == 0 { 20usize } else { 10usize };
    let skull_sample = |row: usize| {
        let i = (row / s_sub).min(skull_ctrl.len() - 2);
        let t = (row - i * s_sub) as f32 / s_sub as f32;
        let a = skull_ctrl[i];
        let c = skull_ctrl[i + 1];
        (
            a.0 + (c.0 - a.0) * t,
            a.1 + (c.1 - a.1) * t,
            a.2 + (c.2 - a.2) * t,
            a.3 + (c.3 - a.3) * t,
        )
    };
    loft_section(b, head_mat, s_rows, s_cols, |row, sn, cs| {
        let (z, yc, rx, ry) = skull_sample(row);
        // Slightly fuller lower cheeks & smoothly domed top crown.
        let y_shape = if sn >= 0.0 { sn * ry * 1.04 } else { sn * ry * 0.92 };
        let p = Vec3::new(cs * rx, yc + y_shape, z);
        let u = row as f32 / s_rows as f32;
        let col = if !hen {
            let crown = ((sn - 0.45) / 0.55).clamp(0.0, 1.0);
            let cheek = (1.0 - sn.abs()).clamp(0.0, 1.0);
            mix_rgb(
                mix_rgb([16, 66, 46], [28, 104, 68], cheek),
                [14, 58, 44],
                crown * 0.45,
            )
        } else {
            // Hen head: dark sepia crown cap, crisp dark eye-stripe, warm buff supercilium & streaked cheeks.
            let dark_cap = sn > 0.52;
            let eye_stripe = sn > -0.10 && sn < 0.24 && z > 0.115 && cs.abs() > 0.65;
            let supercilium = sn >= 0.24 && sn <= 0.52 && cs.abs() > 0.55;
            if dark_cap || eye_stripe {
                [44, 31, 20]
            } else if supercilium {
                [162, 134, 96]
            } else {
                let streak = 0.5 + 0.5 * (z * 95.0 + cs * 12.0).sin();
                mix_rgb([96, 72, 46], [148, 120, 84], streak)
            }
        };
        (p, col, [u, 0.5 + 0.5 * sn])
    });

    // 4. Sculpted spatulate duck bill (flattened rounded tip, culmen bridge, nostrils, dark nail).
    let bill_ctrl: [(f32, f32, f32, f32); 7] = [
        (0.192, 0.228, 0.020, 0.015), // bill root recessed in facial feathers
        (0.210, 0.224, 0.019, 0.012), // nostril bridge
        (0.232, 0.219, 0.021, 0.0095), // mid culmen
        (0.256, 0.215, 0.024, 0.0080), // classic widened duck spatula
        (0.278, 0.213, 0.022, 0.0068), // rounded distal spatula
        (0.292, 0.212, 0.013, 0.0048), // bill nail rim
        (0.298, 0.211, 0.003, 0.0024), // tip
    ];
    let b_cols = if lod == 0 { 16usize } else { 8usize };
    loft_section(b, mats.bill, bill_ctrl.len() - 1, b_cols, |row, sn, cs| {
        let (z, yc, rw, rh) = bill_ctrl[row];
        // Flatter lower mandible, gently arched upper culmen.
        let y_shape = if sn >= 0.0 { sn * rh } else { sn * rh * 0.65 };
        let p = Vec3::new(cs * rw, yc + y_shape, z);
        let t = row as f32 / (bill_ctrl.len() - 1) as f32;
        let col = if row >= 5 && sn > -0.1 && cs.abs() < 0.58 {
            // Iconic dark horn nail at tip of duck bill.
            [36, 34, 30]
        } else if !hen {
            // Drake: rich olive-yellow / mustard gold bill, slightly olive at base.
            let upper = mix_rgb([162, 146, 52], [214, 178, 48], (t * 1.4).clamp(0.0, 1.0));
            let lower = [148, 122, 46];
            let mut c = mix_rgb(lower, upper, (0.5 + 0.5 * sn).clamp(0.0, 1.0));
            // Subtle dark oval nostril slit at row == 1.
            if row == 1 && sn > 0.35 && (0.28..0.68).contains(&cs.abs()) {
                c = [62, 58, 34];
            }
            c
        } else {
            // Hen: muted burnt-ochre bill with characteristic dark chocolate central saddle.
            let saddle = (row == 1 || row == 2 || row == 3) && sn > 0.05 && cs.abs() < 0.78;
            if saddle {
                [46, 34, 24]
            } else {
                mix_rgb([128, 72, 34], [174, 98, 42], (0.5 + 0.5 * sn).clamp(0.0, 1.0))
            }
        };
        (p, col, [t, 0.5 + 0.5 * cs])
    });

    // 5. Glossy dark eyes nestled cleanly into both cheeks.
    for side in [-1.0f32, 1.0] {
        // Subtle pale feather eyelid ring on hen for lifelike close-up readability.
        if hen && lod == 0 {
            ball(
                b,
                mats.feather,
                Vec3::new(0.037 * side, 0.244, 0.160),
                Vec3::new(0.0052, 0.0066, 0.0072),
                0.0,
                4,
                [162, 136, 98],
                [142, 118, 82],
            );
        }
        ball(
            b,
            mats.eye,
            Vec3::new(0.039 * side, 0.244, 0.162),
            Vec3::splat(0.0054),
            0.0,
            if lod == 0 { 5 } else { 3 },
            [24, 20, 18],
            [14, 12, 12],
        );
    }

    for v in &mut b.v[moving..] {
        v.pad = 1.0f32.to_bits();
    }
}

// The strip's +Z points into the bed. Short blades lean various distances
// over the root line. It fades out when the fringe is smaller than a pixel.
fn clipped_sod(b: &mut Builder, m: u32, lod: u32) {
    let start = b.v.len();
    let count = if lod == 0 { 42 } else { 18 };
    for k in 0..count {
        let t = (k as f32 + 0.45) / count as f32;
        let root_x = (t - 0.5) * 0.23;
        let r = |a: f32| (0.5 + 0.5 * (k as f32 * a + 0.7).sin()).clamp(0.0, 1.0);
        let root_z = -0.012 - 0.033 * r(6.17);
        let h = 0.018 + 0.036 * r(3.61);
        let lean = 0.010 + 0.052 * r(2.28);
        let root = Vec3::new(root_x, 0.0, root_z);
        let tip = root + Vec3::new(0.014 * (r(1.24) - 0.5), h * 0.83, lean);
        let shoulder = root.lerp(tip, 0.52) + Vec3::Y * (h * 0.22);
        let w = Vec3::new(0.0014 + 0.0016 * r(4.31), 0.0, -0.0008);
        let normal = Vec3::new(0.18 * (r(2.14) - 0.5), 0.86, -0.45);
        let green = (r(1.32) * 22.0) as u8;
        let base = point_uv(b, m, root - w, normal, [0.0, 0.0], [42 + green, 62 + green, 32]);
        let right = point_uv(b, m, root + w, normal, [1.0, 0.0], [44 + green, 64 + green, 33]);
        let a = point_uv(
            b,
            m,
            shoulder - w * 0.77,
            normal,
            [0.0, 0.55],
            [68 + green, 94 + green, 44],
        );
        let c = point_uv(
            b,
            m,
            shoulder + w * 0.77,
            normal,
            [1.0, 0.55],
            [70 + green, 96 + green, 45],
        );
        let top = point_uv(b, m, tip, normal, [0.5, 1.0], [88 + green, 114 + green, 56]);
        b.tri(false, base, right, a);
        b.tri(false, a, right, c);
        b.tri(false, a, c, top);
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.35).to_bits();
    }
}

/// Closely cropped turf at the edge of mineral ground. Neighbouring blades
/// share a tiller. The flattened outer blades reveal the stem base and thatch.
fn worn_sod(b: &mut Builder, material: u32, form: u32, near: bool) {
    let start = b.v.len();
    for tuft in 0..if near { 12 } else { 6 } {
        let random =
            |salt| eo_landmarks::vegetation::hash(i64::from(tuft), i64::from(form), salt) as f32;
        let angle = random(790) * std::f32::consts::TAU;
        let radius = 0.17 * random(791).sqrt();
        // On a paved lip +Z faces the asphalt. All roots stay in soil,
        // while the longer blades can fall over the paving.
        let root_z = if form >= 3 {
            -0.008 - 0.60 * (angle.sin() * radius).abs()
        } else {
            angle.sin() * radius
        };
        let root = Vec3::new(angle.cos() * radius, 0., root_z);
        let dry = random(792) < 0.36;
        let face = if dry { [142, 125, 78] } else { [84, 108, 54] };
        let base = if dry { [74, 62, 40] } else { [46, 62, 34] };
        let lean = 0.018 + 0.036 * random(793);
        let height = 0.014 + 0.036 * random(794);
        for j in 0..if near { 8 } else { 5 } {
            let bearing = angle + j as f32 * 2.40 + 0.7 * random(795 + j);
            let dir = Vec3::new(bearing.cos(), 0., bearing.sin());
            let fraction = 0.48 + 0.52 * random(812 + j);
            let tip = dir * (lean * fraction) + Vec3::Y * (height * (1.30 - fraction));
            let width = (0.0012 + 0.0017 * random(848 + j)) * if near { 1. } else { 1.25 };
            blade(
                b,
                material,
                root + dir * (0.001 * j as f32),
                tip,
                Vec3::new(-dir.z, 0., dir.x) * width,
                Vec3::Y * 0.004,
                base,
                face,
            );
        }
    }
    for v in &mut b.v[start..] {
        v.pad = (v.pos[1].max(0.0) * 0.35).to_bits();
    }
}

/// `m_bark`: the library's vegetation-atlas bark and `bark_cell` its cell (props-js
/// `vegetationAtlas.bark`; the verge's roots and logs take them, `--verge-bark`).
pub(super) fn cook(out: &mut Out, extras: &LibExtras, material: u32, m_bark: u32, bark_cell: &serde_json::Value) {
    if extras.verge_life {
        verge_life::cook(out, material, m_bark, bark_cell, eo_landmarks::vegetation::plant_detail());
    }
    let m_leaf_wax = push_mat(out.materials, [255; 3], 0.66, 0.0, 0, 0);
    let m_petal = push_mat(out.materials, [255; 3], 0.60, 0.0, 0, 0);
    let m_mulch = push_mat(out.materials, [255; 3], 0.90, 0.0, 0, 0);
    if extras.turf_fibres {
        for form in 0..5 {
            worn_sod(&mut out.b, m_leaf_wax, form, true);
            let close = out.finish();
            worn_sod(&mut out.b, m_leaf_wax, form, false);
            let far = out.finish();
            out.set(
                super::WORN_TURF_BASE + form,
                [close, far, far],
                [2.7, 6.5, 0., 12.],
                0,
                0.012,
            );
        }
    }
    if extras.bedding {
        for form in 0..3 {
            let levels = std::array::from_fn(|level| {
                annual(
                    &mut out.b,
                    m_leaf_wax,
                    m_petal,
                    m_mulch,
                    form,
                    level as u32,
                    extras.bed_edges,
                );
                out.finish()
            });
            out.set(
                BEDDING_BASE + form,
                levels,
                [4.2, 14.0, 0.0, 104.0],
                1,
                0.04,
            );
        }
    }
    if extras.bed_edges || extras.cycle_verge {
        clipped_sod(&mut out.b, m_leaf_wax, 0);
        let near = out.finish();
        clipped_sod(&mut out.b, m_leaf_wax, 1);
        let middle = out.finish();
        out.set(
            super::CUT_TURF,
            [near, middle, middle],
            [1.8, 5.0, 0.0, 12.0],
            0,
            0.015,
        );
    }
    if extras.park_birds {
        hummingbird(&mut out.b, material);
        let mesh = out.finish();
        out.set(HUMMINGBIRD, [mesh; 3], [4.0, 12.0, 0.0, 32.0], 1, 0.65);
        let mallard_mats = MallardMats {
            feather: push_mat(out.materials, [255; 3], 0.56, 0.0, 0, 0),
            irid: push_mat(out.materials, [255; 3], 0.28, 0.10, 0, 0),
            bill: push_mat(out.materials, [255; 3], 0.34, 0.0, 0, 0),
            eye: push_mat(out.materials, [255; 3], 0.08, 0.0, 0, 0),
        };
        for sex in 0..2 {
            mallard(&mut out.b, MallardMats { ..mallard_mats }, sex == 1, 0);
            let near = out.finish();
            mallard(&mut out.b, MallardMats { ..mallard_mats }, sex == 1, 1);
            let far = out.finish();
            out.set(
                super::MALLARD_BASE + sex,
                [near, far, far],
                [14.0, 36.0, 0.0, 95.0],
                1,
                1.5,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn birds_keep_species_scale_and_animated_vertices_within_the_culling_margin() {
        let mut mesh = Builder::default();
        hummingbird(&mut mesh, 0);
        let length = |b: &Builder| {
            let (min, max) =
                b.v.iter()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), v| {
                        (min.min(v.pos[2]), max.max(v.pos[2]))
                    });
            max - min
        };
        assert!((0.096..0.11).contains(&length(&mesh)));
        assert!(mesh.v.iter().any(|v| v.pad == 1.0f32.to_bits()));
        for hen in [false, true] {
            let mut bird = Builder::default();
            mallard(
                &mut bird,
                MallardMats {
                    feather: 0,
                    irid: 1,
                    bill: 2,
                    eye: 3,
                },
                hen,
                0,
            );
            let len = length(&bird);
            assert!((0.50..0.65).contains(&len), "mallard length {len}");
            assert!(bird.v.iter().any(|v| v.pos[1] < 0.0));
            assert!(bird.v.iter().any(|v| v.pad == 1.0f32.to_bits()));
        }
        for form in 0..3 {
            let mut near = Builder::default();
            annual(&mut near, 0, 1, 2, form, 0, false);
            let mut far = Builder::default();
            annual(&mut far, 0, 1, 2, form, 2, false);
            assert!(
                near.v.iter().any(|v| v.material == 2),
                "form {form} should include ground mulch micro-detail at LOD0"
            );
            assert!(
                far.opaque.len() / 3 < 100 && far.opaque.len() * 8 < near.opaque.len(),
                "form {form}: near={} far={}",
                near.opaque.len() / 3,
                far.opaque.len() / 3
            );
        }
    }
}
