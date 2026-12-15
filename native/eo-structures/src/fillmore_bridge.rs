//! Fillmore St Bridge (`254466689`) & Geary Blvd Underpass (`398846302`/`398846303`)
//! unified concrete deck geometry, roadway markings, expansion joints, and recessed
//! ceiling lighting (`--fillmore-geary-detail` / `--no-fillmore-geary-detail`).
//!
//! All standard lane, striping, chevron, and word-marking dimensions are read from
//! `eo_data::standards::CaStandards`; surveyed local coordinates match the Fillmore
//! Bridge & Geary Underpass 6-sheet CAD blueprint and `eo-landmarks`/`eo-street`.

use eo_data::standards::CaStandards;
use eo_street::material::StreetMaterial;

use crate::mesh::{Builder, DeckGrid, PAINT_LIFT_M, normal3};
use crate::section::Dims;
use crate::sweep::Sweep;
use crate::tunnel::{LIGHT_DROP_M, crown_of, station_index};
use crate::{Chain, StructureClass, StructureWorld, TunnelLight};

/// Surveyed OSM way IDs for Fillmore Bridge and the twin Geary underpass bores.
pub(crate) const FILLMORE_BRIDGE_WAY: &str = "254466689";
pub(crate) const GEARY_WB_BORE_WAY: &str = "398846302";
pub(crate) const GEARY_EB_BORE_WAY: &str = "398846303";

/// Surveyed curb-to-curb unified concrete deck lateral bounds in Fillmore Bridge's
/// local frame (`+u` = East `+lx`, `-u` = West `-lx`): `13.80 m` total width.
pub(crate) const WEST_CURB_X: f64 = -7.40;
pub(crate) const EAST_CURB_X: f64 = 6.40;
pub(crate) const DECK_HALF_W: f64 = 0.5 * (EAST_CURB_X - WEST_CURB_X); // 6.90 m
pub(crate) const DECK_U_OFFSET: f64 = 0.5 * (EAST_CURB_X + WEST_CURB_X); // -0.50 m

/// Surveyed longitudinal half-span of the concrete bridge deck between the flush
/// North (`lz = -12.80 m`) and South (`lz = +12.80 m`) steel expansion joints.
pub(crate) const CONCRETE_HALF_Z: f64 = 12.80;

/// Surveyed outer fascia bounds of the Fillmore Bridge + flanking 4.80 m dark-brick
/// sidewalks + 0.35 m perimeter knee-walls (used to cover the Geary bores cleanly).
pub(crate) const WEST_FASCIA_X: f64 = -12.55;
pub(crate) const EAST_FASCIA_X: f64 = 11.55;

/// Surveyed Fillmore Bridge architectural concrete deck RGB (`#92918a`), coordinated
/// with `eo-render` (`CONCRETE_DECK_PAVING_ALPHA = 252`).
pub(crate) const CONCRETE_DECK_RGB: [u8; 3] = [146, 145, 138];
/// Unified dark-charcoal weathered `asphalt_04` RGB (`#3a3e44`) for the North & South
/// intersection approach mouths (`|lz| > 12.80 m`) meeting the `±12.80 m` expansion joints
/// with 0.000 mm vertical step.
pub(crate) const DARK_ASPHALT_RGB: [u8; 3] = [58, 62, 68];

/// Concrete bridge-deck station range `(s_south_joint, s_north_joint)` along Fillmore Bridge
/// (`254466689`) corresponding to `lz ∈ [-12.80 m, +12.80 m]` (`25.60 m` span).
#[inline]
pub(crate) fn concrete_span(len: f64) -> (f64, f64) {
    let half_z = CONCRETE_HALF_Z * eo_data::groundscale::scale();
    let mid = 0.5 * len;
    ((mid - half_z).max(0.0), (mid + half_z).min(len))
}

/// Number of recessed soffit ceiling luminaires (`L2`) per Geary underpass bore
/// (`6 × 2 = 12` total across WB `398846302` and EB `398846303`).
pub(crate) const BORE_LIGHTS_PER_TUBE: usize = 6;

/// Surveyed Fillmore Bridge origin and unit axes (`+X` = East along Geary,
/// `+Z` = South along Fillmore), matching `254466689` endpoints
/// South `[-1188.4, -687.5]` and North `[-1193.7, -721.3]`.
const ORIGIN_XZ: [f64; 2] = [-1191.05, -704.40];
const SPAN_V: [f64; 2] = [5.3, 33.8];

#[inline]
pub(crate) fn active() -> bool {
    crate::underpass_bridge_fix_enabled() && crate::fillmore_geary_detail_enabled()
}

#[inline]
pub(crate) fn is_fillmore_bridge_way(way: &str) -> bool {
    way == FILLMORE_BRIDGE_WAY
}

#[inline]
pub(crate) fn is_fillmore_bridge(c: &Chain) -> bool {
    c.pieces.iter().any(|p| p.way == FILLMORE_BRIDGE_WAY)
}

#[inline]
pub(crate) fn is_geary_bore(c: &Chain) -> bool {
    c.pieces
        .iter()
        .any(|p| matches!(p.way.as_str(), GEARY_WB_BORE_WAY | GEARY_EB_BORE_WAY))
}

/// Lateral deck offset (`u_offset`) for a chain in ground-scaled metres.
#[inline]
pub(crate) fn chain_u_offset(c: &Chain, scale: f64) -> f64 {
    if active() && is_fillmore_bridge(c) {
        DECK_U_OFFSET * scale
    } else {
        0.0
    }
}

/// Convert world `(x, z)` to local `lz` along Fillmore Bridge (`-12.80` North .. `+12.80` South).
fn local_lz(x: f64, z: f64) -> f64 {
    let span = SPAN_V[0].hypot(SPAN_V[1]);
    let az = [SPAN_V[0] / span, SPAN_V[1] / span];
    (x - ORIGIN_XZ[0]) * az[0] + (z - ORIGIN_XZ[1]) * az[1]
}

/// Cached CA MUTCD marking dimensions read from `CaStandards::bundled()`.
struct BridgeMarkDims {
    local_line_w: f64,
    transit_line_w: f64,
    double_gap: f64,
    chevron_w: f64,
    word_h: f64,
}

impl BridgeMarkDims {
    fn get() -> &'static Self {
        static DIMS: std::sync::OnceLock<BridgeMarkDims> = std::sync::OnceLock::new();
        DIMS.get_or_init(|| {
            let ca = CaStandards::bundled().expect("bundled California street standards");
            let local_line_w = ca.metric_key("line-width-local", "min").expect("line-width-local.min");
            let transit_line_w = ca.metric_key("line-width-local", "max").expect("line-width-local.max");
            let double_gap = ca.metric("double-yellow-spacing").expect("double-yellow-spacing");
            let chevron_w = ca.metric_key("gore-chevron-marking", "chevronWidth").expect("gore-chevron-marking.chevronWidth");
            let word_h = ca.metric_key("word-marking-height", "guidanceMin").expect("word-marking-height.guidanceMin");
            Self { local_line_w, transit_line_w, double_gap, chevron_w, word_h }
        })
    }
}

/// Emit Fillmore St Bridge's surveyed markings onto `StructureClass::Paint`:
/// - `1.80 m` yellow diagonal-hatched painted center median (`u ∈ [-1.40, +0.40]`),
/// - solid white outer bus-lane lines (`u = -4.20 m` SB, `u = +3.20 m` NB),
/// - white `"BUS"` / `"ONLY"` block-letter pavement stencils in both outer transit lanes.
pub(crate) fn emit_bridge_markings(b: &mut Builder, sw: &Sweep, idx: &[usize], dims: &Dims, lod: u8) {
    if idx.len() < 2 || lod >= 2 {
        return;
    }
    let len = sw.st.last().map_or(0.0, |st| st.s);
    if len < 4.0 {
        return;
    }
    let scale = eo_data::groundscale::scale();
    let md = BridgeMarkDims::get();
    let grid = DeckGrid::new(sw, idx, lod, sw.cross[1], dims.barrier_base);
    let (s_lo, s_hi) = (sw.st[idx[0]].s, sw.st[*idx.last().unwrap()].s);
    let mat = StreetMaterial::get();
    let white = mat.tint("markingWhite");
    let yellow = mat.tint("markingYellow");
    let inner: Vec<f64> = idx.iter().map(|&k| sw.st[k].s).collect();

    // Trim markings strictly inside the concrete deck span `[s_c0, s_c1]` (`lz ∈ [-12.80, +12.80]`),
    // clear of the flush transverse steel expansion joints at `s_c0` and `s_c1`.
    let (s_c0, s_c1) = concrete_span(len);
    let c_len = (s_c1 - s_c0).max(1.0);
    let joint_clear = (crate::mesh::JOINT_W_M + 0.15) * scale;
    let run_a = (s_c0 + joint_clear).max(s_lo);
    let run_z = (s_c1 - joint_clear).min(s_hi);
    if run_z - run_a < 0.1 {
        return;
    }

    // Helper: draw one longitudinal stripe along [a, z] at lateral offset `u` and width `w`.
    let mut emit_line = |u_center: f64, w: f64, a: f64, z: f64, rgb: [u8; 3]| {
        let a = a.max(s_lo);
        let z = z.min(s_hi);
        if z - a < 0.05 {
            return;
        }
        let (ul, ur) = (u_center - 0.5 * w, u_center + 0.5 * w);
        let mut ss: Vec<f64> = vec![a];
        ss.extend(inner.iter().copied().filter(|&s| s > a + 1e-6 && s < z - 1e-6));
        ss.push(z);
        let mut all: Vec<f64> = vec![];
        for win in ss.windows(2) {
            all.push(win[0]);
            for u in [ul, u_center, ur] {
                all.extend(grid.diagonals(win[0], win[1], u));
            }
        }
        all.push(z);
        all.sort_by(|p, q| p.total_cmp(q));
        all.dedup_by(|p, q| (*p - *q).abs() < 1e-6);
        let mut prev: Option<(u32, u32)> = None;
        for s in all {
            let st = sw.lerp(s);
            if ul < st.clip[0] - 1e-6 || ur > st.clip[1] + 1e-6 {
                prev = None;
                continue;
            }
            let n = normal3(&st, [0.0, 1.0]);
            let il = b.v(st.at(ul, grid.y(s, ul) + PAINT_LIFT_M), n, rgb, 1.0, [s, 0.0], StructureClass::Paint);
            let ir = b.v(st.at(ur, grid.y(s, ur) + PAINT_LIFT_M), n, rgb, 1.0, [s, 1.0], StructureClass::Paint);
            if let Some((pl, pr)) = prev {
                b.quad([pl, il, ir, pr], n);
            }
            prev = Some((il, ir));
        }
    };

    // 1. 1.80 m yellow diagonal-hatched center median (u ∈ [-1.40, +0.40]).
    let lw = md.local_line_w * scale;
    let dg = md.double_gap * scale;
    let med_w_outer = -1.40 * scale;
    let med_e_outer = 0.40 * scale;
    let pair_step = lw + dg;
    emit_line(med_w_outer + 0.5 * lw, lw, run_a, run_z, yellow);
    emit_line(med_w_outer + 0.5 * lw + pair_step, lw, run_a, run_z, yellow);
    emit_line(med_e_outer - 0.5 * lw, lw, run_a, run_z, yellow);
    emit_line(med_e_outer - 0.5 * lw - pair_step, lw, run_a, run_z, yellow);

    // 2. Solid white outer bus-lane lines (6 in transit lane lines at u = -4.20 and +3.20).
    let bw = md.transit_line_w * scale;
    emit_line(-4.20 * scale, bw, run_a, run_z, white);
    emit_line(3.20 * scale, bw, run_a, run_z, white);

    if lod > 0 {
        return;
    }

    // Helper: draw one arbitrary convex quad in (s, u) bridge deck coordinates.
    let mut emit_su_quad = |pts: [(f64, f64); 4], rgb: [u8; 3]| {
        let s_min = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let s_max = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        if s_max < s_lo - 1e-4 || s_min > s_hi + 1e-4 {
            return;
        }
        // Only emit if the quad centroid falls inside this tile run [s_lo, s_hi] so
        // adjacent tiles do not duplicate stencils or diagonal hatch bars.
        let s_mid = 0.25 * (pts[0].0 + pts[1].0 + pts[2].0 + pts[3].0);
        if !(s_mid >= s_lo && (s_mid < s_hi || (s_hi >= len - 1e-4 && s_mid <= s_hi))) {
            return;
        }
        let mut vs = [0u32; 4];
        let mut n_sum = [0.0; 3];
        for (k, &(s_raw, u)) in pts.iter().enumerate() {
            let s = s_raw.clamp(s_lo, s_hi);
            let st = sw.lerp(s);
            let n = normal3(&st, [0.0, 1.0]);
            n_sum = [n_sum[0] + n[0], n_sum[1] + n[1], n_sum[2] + n[2]];
            let y = grid.y(s, u.clamp(st.clip[0], st.clip[1])) + PAINT_LIFT_M;
            vs[k] = b.v(st.at(u, y), n, rgb, 1.0, [s, u], StructureClass::Paint);
        }
        b.quad(vs, n_sum);
    };

    // 3. 45-degree yellow diagonal hatching inside the 1.80 m center median.
    let u_in_lo = med_w_outer + lw + pair_step + 0.04 * scale;
    let u_in_hi = med_e_outer - lw - pair_step - 0.04 * scale;
    let hatch_w = (md.chevron_w * 0.55) * scale; // ~0.25 m crisp bar width
    let hatch_pitch = 1.80 * scale;
    let hatch_s_lo = (s_c0 + joint_clear + 0.35 * scale).max(0.0);
    let hatch_s_hi = (s_c1 - joint_clear - 0.35 * scale).max(hatch_s_lo);
    let du = u_in_hi - u_in_lo;
    if du > 0.2 * scale && hatch_s_hi - hatch_s_lo > 1.0 * scale {
        // 45-degree diagonal bar: s(u) = s_base + (u - u_in_lo), half-width along s = hatch_w / sqrt(2) * sqrt(2) = hatch_w * sqrt(2) / 2?
        // Perpendicular width w on a 45° bar requires delta_s = w * sqrt(2).
        let ds_bar = hatch_w * std::f64::consts::SQRT_2;
        let mut s_base = hatch_s_lo - du;
        while s_base < hatch_s_hi {
            // Clip line s = s_base + (u - u_in_lo) to u ∈ [u_in_lo, u_in_hi] and s ∈ [hatch_s_lo, hatch_s_hi - ds_bar].
            let u0 = u_in_lo.max(u_in_lo + (hatch_s_lo - s_base));
            let u1 = u_in_hi.min(u_in_lo + (hatch_s_hi - ds_bar - s_base));
            if u1 - u0 > 0.15 * scale {
                let s0 = s_base + (u0 - u_in_lo);
                let s1 = s_base + (u1 - u_in_lo);
                emit_su_quad([(s0, u0), (s1, u1), (s1 + ds_bar, u1), (s0 + ds_bar, u0)], yellow);
            }
            s_base += hatch_pitch;
        }
    }

    // 4. White "BUS" and "ONLY" pavement stencils in West SB (u = -5.80) and East NB (u = +4.80) lanes.
    let word_h = md.word_h * scale;
    let char_w = 0.42 * scale;
    let char_gap = 0.14 * scale;
    // West SB lane: traffic runs South (-s, toward s = 0). Reader looks -s (down-bridge),
    // so upright text reads +s (top) to -s (bottom) and +u (left of SB driver) to -u (right).
    // Wait: facing South (-s), driver's left is East (+u) and driver's right is West (-u).
    // So for SB driver reading "BUS ONLY" upright: top of letters is toward -s, left of word is +u.
    // East NB lane: traffic runs North (+s, toward s = len). Facing North (+s), driver's left is West (-u),
    // right is East (+u), top of letters is toward +s.
    emit_word_stencil(
        &mut emit_su_quad,
        "BUS",
        s_c0 + c_len * 0.62,
        -5.80 * scale,
        word_h,
        char_w,
        char_gap,
        false,
        white,
    );
    emit_word_stencil(
        &mut emit_su_quad,
        "ONLY",
        s_c0 + c_len * 0.36,
        -5.80 * scale,
        word_h,
        char_w,
        char_gap,
        false,
        white,
    );
    emit_word_stencil(
        &mut emit_su_quad,
        "BUS",
        s_c0 + c_len * 0.36,
        4.80 * scale,
        word_h,
        char_w,
        char_gap,
        true,
        white,
    );
    emit_word_stencil(
        &mut emit_su_quad,
        "ONLY",
        s_c0 + c_len * 0.62,
        4.80 * scale,
        word_h,
        char_w,
        char_gap,
        true,
        white,
    );
}

/// Emit a crisp MUTCD block-letter pavement word centered at `(s_center, u_center)`.
/// `northbound = true`: driver travels `+s` (top = `+s`, right = `+u`).
/// `northbound = false`: driver travels `-s` (top = `-s`, right = `-u`).
#[allow(clippy::too_many_arguments)]
fn emit_word_stencil(
    emit_quad: &mut dyn FnMut([(f64, f64); 4], [u8; 3]),
    word: &str,
    s_center: f64,
    u_center: f64,
    letter_h: f64,
    letter_w: f64,
    letter_gap: f64,
    northbound: bool,
    rgb: [u8; 3],
) {
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return;
    }
    let total_w = chars.len() as f64 * letter_w + (chars.len() - 1) as f64 * letter_gap;
    let dir_s = if northbound { 1.0 } else { -1.0 };
    let dir_u = if northbound { 1.0 } else { -1.0 };

    for (ci, ch) in chars.into_iter().enumerate() {
        let x0 = -0.5 * total_w + ci as f64 * (letter_w + letter_gap);
        for &(lx0, ly0, lx1, ly1) in glyph_rects(ch) {
            // Normalized glyph coords: lx ∈ [0, 1] left→right, ly ∈ [0, 1] bottom→top.
            let u0 = u_center + dir_u * (x0 + lx0 * letter_w);
            let u1 = u_center + dir_u * (x0 + lx1 * letter_w);
            let s0 = s_center + dir_s * ((ly0 - 0.5) * letter_h);
            let s1 = s_center + dir_s * ((ly1 - 0.5) * letter_h);
            let (ua, ub) = (u0.min(u1), u0.max(u1));
            let (sa, sb) = (s0.min(s1), s0.max(s1));
            emit_quad([(sa, ua), (sa, ub), (sb, ub), (sb, ua)], rgb);
        }
    }
}

/// Normalized block-letter rectangles `(x0, y0, x1, y1)` in `[0, 1]^2` for MUTCD
/// Highway Gothic pavement word stencils (`B`, `U`, `S`, `O`, `N`, `L`, `Y`).
fn glyph_rects(ch: char) -> &'static [(f64, f64, f64, f64)] {
    const T: f64 = 0.22; // horizontal stroke thickness (fraction of letter width)
    const H: f64 = 0.13; // vertical stroke thickness (fraction of elongated letter height)
    match ch {
        'B' => &[
            (0.0, 0.0, T, 1.0),
            (0.0, 1.0 - H, 0.88, 1.0),
            (0.0, 0.5 - 0.5 * H, 0.88, 0.5 + 0.5 * H),
            (0.0, 0.0, 0.88, H),
            (1.0 - T, 0.54, 1.0, 1.0 - H),
            (1.0 - T, H, 1.0, 0.46),
        ],
        'U' => &[
            (0.0, H, T, 1.0),
            (1.0 - T, H, 1.0, 1.0),
            (0.0, 0.0, 1.0, H),
        ],
        'S' => &[
            (0.0, 1.0 - H, 1.0, 1.0),
            (0.0, 0.5 - 0.5 * H, 1.0, 0.5 + 0.5 * H),
            (0.0, 0.0, 1.0, H),
            (0.0, 0.5, T, 1.0),
            (1.0 - T, 0.0, 1.0, 0.5),
        ],
        'O' => &[
            (0.0, 0.0, T, 1.0),
            (1.0 - T, 0.0, 1.0, 1.0),
            (0.0, 1.0 - H, 1.0, 1.0),
            (0.0, 0.0, 1.0, H),
        ],
        'N' => &[
            (0.0, 0.0, T, 1.0),
            (1.0 - T, 0.0, 1.0, 1.0),
            (T, 0.60, 0.48, 0.88),
            (0.38, 0.36, 0.62, 0.64),
            (0.52, 0.12, 1.0 - T, 0.40),
        ],
        'L' => &[
            (0.0, 0.0, T, 1.0),
            (0.0, 0.0, 1.0, H),
        ],
        'Y' => &[
            (0.0, 0.55, T, 1.0),
            (1.0 - T, 0.55, 1.0, 1.0),
            (0.0, 0.46, 1.0, 0.58),
            (0.5 - 0.5 * T, 0.0, 0.5 + 0.5 * T, 0.52),
        ],
        _ => &[],
    }
}

/// Emit `6×` evenly spaced recessed soffit ceiling luminaires (`L2`) along one Geary
/// underpass bore (`398846302` WB or `398846303` EB; `12×` total across both bores).
pub(crate) fn geary_bore_lights(c: &Chain, sw: &Sweep) -> Vec<TunnelLight> {
    let Some(info) = sw.tunnel.as_ref() else {
        return vec![];
    };
    let n = sw.st.len();
    let cov_lo = info.covered.iter().position(|&v| v);
    let cov_hi = info.covered.iter().rposition(|&v| v);
    let (Some(a), Some(b)) = (cov_lo, cov_hi) else {
        return vec![];
    };
    if b <= a {
        return vec![];
    }
    let (s0, s1) = (sw.st[a].s, sw.st[b].s);
    let span = s1 - s0;
    if span < 2.0 {
        return vec![];
    }
    let count = BORE_LIGHTS_PER_TUBE;
    let margin = (0.08 * span).min(1.8);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let t = (idx as f64 + 0.5) / count as f64;
        let s = s0 + margin + t * (span - 2.0 * margin);
        let st = sw.lerp(s);
        let y = info.crown_y(st.y) - LIGHT_DROP_M;
        let k = station_index(sw, &st).min(n - 1);
        let (uc, half_w) = crown_of(info.wall[k]);
        out.push(TunnelLight {
            chain: c.id,
            s,
            pos: st.at(uc, y),
            half_width: half_w,
            floor: st.y,
            flux_share: 0.55,
        });
    }
    out
}

/// Sample Fillmore Bridge's solved swept deck edge heights (`y_west_curb` at `lx = -7.40`,
/// `y_east_curb` at `lx = +6.40`, `y_center` at `lx = -0.50`) so `eo-street` docks its
/// dark-brick bridge sidewalks and North/South mouths with 0 mm vertical gap.
pub(crate) fn deck_profile(w: &StructureWorld) -> Option<eo_street::joins::BridgeDeckProfile> {
    if !active() {
        return None;
    }
    let c = w.chains.iter().find(|c| c.is_built() && is_fillmore_bridge(c))?;
    let sw = w.tiles.sweeps.get(c.id as usize)?.as_ref()?;
    let len = c.length();
    if len < 2.0 {
        return None;
    }
    let scale = eo_data::groundscale::scale();
    let u_w = WEST_CURB_X * scale;
    let u_e = EAST_CURB_X * scale;
    let u_c = DECK_U_OFFSET * scale;
    let (s_c0, s_c1) = concrete_span(len);
    let steps = 24usize;
    let mut samples: Vec<[f64; 4]> = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let s = s_c0 + (s_c1 - s_c0) * i as f64 / steps as f64;
        let st = sw.lerp(s);
        let lz = local_lz(st.x, st.z);
        let yw = sw.top(&st, sw.clamp_u(&st, u_w));
        let ye = sw.top(&st, sw.clamp_u(&st, u_e));
        let yc = sw.top(&st, sw.clamp_u(&st, u_c));
        samples.push([lz, yw, ye, yc]);
    }
    samples.sort_by(|a, b| a[0].total_cmp(&b[0]));
    Some(eo_street::joins::BridgeDeckProfile { samples })
}
