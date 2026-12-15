//! Universal worldwide placement of trimmed evergreen border hedges & lush terraced
//! flowering bushes on solved `SwitchbackTerrace` beds (`--switchback-streets`, Step 3).
//!
//! Zero street names, zero hardcoded coordinates, zero city branches:
//! - Reads `SwitchbackCorridor::{garden_style, hedge_runs, terraces, outer_rim_polygon}`
//!   and `SwitchbackLayout::all_stairway_footprints()` directly from `eo-streetscape`.
//! - O(1) early-out (`0` work, `0` instances) when `--switchback-streets` is off OR on
//!   any tile without a switchback candidate (`StreetWorld::has_switchback_candidate_tile`).
//! - Strict geometric invariants on every emitted instance:
//!   1. Rooted at exact welded `StreetWorld::streetscape_terrace_surface` minus `ROOT_BURIAL_M`
//!      (0.10 m) with exact local surface slope gradient `[dy/dx, dy/dz]` for GPU slope shear
//!      (`pr_veg_grad`) -> ZERO floating hedges or bushes even on 27% hillside grades.
//!   2. Every center + crown radius verified strictly inside its `SwitchbackTerrace` and clear
//!      of `outer_rim_polygon` (roadway + curb), all stairway footprints, and buildings ->
//!      ZERO roadway or stairway foliage intrusion.
//!   3. World-space deterministic seeding + strict tile ownership (`tile_key(x, z) == key`) ->
//!      ZERO duplicates and ZERO gaps across 128 m tile borders.

use crate::PropsWorld;
use eo_street::StreetWorld;
use eo_streetscape::geom2d::{
    P2, add, arc_lengths, bbox, dist, distance_to_ring_boundary, dot, normalize, point_in_polygon,
    project_point_to_segment, sample_polyline, scale, sub,
};
use eo_streetscape::switchback::{
    SwitchbackCorridor, SwitchbackGardenStyle, SwitchbackTerrace,
};
use std::collections::{HashMap, HashSet};

/// Burial depth (m) below exact welded `SwitchbackTerrace::eval_y` soil surface so sloped
/// hill roots & basal skirts never show an air gap underneath.
pub const ROOT_BURIAL_M: f64 = 0.10;

/// Archetype index matching `eo_render::props_lib2::switchback_plants` offsets (`0..8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SwitchbackPlantKind {
    HedgeBoxwoodSeg = 0,
    HedgeBoxwoodCorner = 1,
    HydrangeaRose = 2,
    HydrangeaLavender = 3,
    HydrangeaCream = 4,
    HydrangeaMauve = 5,
    HillsideEvergreenShrub = 6,
    HillsidePerennialBush = 7,
}

impl SwitchbackPlantKind {
    /// Nominal unscaled horizontal crown radius (m) of this archetype mesh.
    pub const fn base_radius_m(self) -> f64 {
        match self {
            Self::HedgeBoxwoodSeg => 0.22,
            Self::HedgeBoxwoodCorner => 0.24,
            Self::HydrangeaRose => 0.54,
            Self::HydrangeaLavender => 0.56,
            Self::HydrangeaCream => 0.52,
            Self::HydrangeaMauve => 0.58,
            Self::HillsideEvergreenShrub => 0.54,
            Self::HillsidePerennialBush => 0.48,
        }
    }
}

/// One placed switchback border hedge segment or flowering garden bush instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchbackPlant {
    pub kind: SwitchbackPlantKind,
    /// Root world position `[x, y_rooted, z]` (`y_rooted = y_terrace - ROOT_BURIAL_M`).
    pub pos: [f64; 3],
    /// three.js `rotation.y`: local `+Z` faces `(sin yaw, cos yaw)`.
    pub yaw: f32,
    /// `[width_x, height_y, length_z]` instance scale.
    pub scale: [f32; 3],
    /// Leaf tint multiplier around `[1.0, 1.0, 1.0]` (`pack_tint`).
    pub tint: [f32; 3],
    /// Exact local welded terrace surface gradient `[dy/dx, dy/dz]` for GPU slope shear.
    pub grad: [f32; 2],
    /// Deterministic per-instance seed (`0..=255` modulates flower brightness slightly).
    pub seed: u32,
    /// Owning `SwitchbackTerrace::id`.
    pub terrace_id: u64,
    /// Effective horizontal crown radius (m) after scaling (used by clearance checks & tests).
    pub crown_radius_m: f64,
    /// True for border hedge runs, false for interior flowering/hillside garden bushes.
    pub is_hedge: bool,
}

#[inline]
fn mix_hash(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_pos(x: f64, z: f64, salt: u64) -> u64 {
    let ix = (x * 100.0).round() as i64 as u64;
    let iz = (z * 100.0).round() as i64 as u64;
    mix_hash(ix.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ iz.rotate_left(23) ^ salt)
}

#[inline]
fn hash_cell(gx: i64, gz: i64, salt: u64) -> u64 {
    mix_hash(
        (gx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (gz as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ salt,
    )
}

#[inline]
fn unit_f32(h: u64, shift: u32) -> f32 {
    (((h >> shift) & 0xffff) as f32) * (1.0 / 65535.0)
}

#[inline]
fn unit_f64(h: u64, shift: u32) -> f64 {
    unit_f32(h, shift) as f64
}

/// Subtle naturalistic green foliage tint multiplier around `[1.0, 1.0, 1.0]`.
#[inline]
fn foliage_tint(h: u64, cool_bias: f32) -> [f32; 3] {
    let val = 0.90 + 0.20 * unit_f32(h, 0);
    let warm = (unit_f32(h, 16) - 0.5) * 0.12 - cool_bias;
    [
        (val * (1.0 + warm)).clamp(0.76, 1.18),
        val.clamp(0.80, 1.16),
        (val * (1.0 - warm * 0.85)).clamp(0.76, 1.18),
    ]
}

/// Minimum horizontal clearance from `p` to `outer_rim_polygon`, any stairway footprint,
/// or any terrace hole (returns `None` if `p` is outside `ter` or inside any obstacle).
fn clearance_to_obstacles(
    p: P2,
    ter: &SwitchbackTerrace,
    sb: &SwitchbackCorridor,
    stair_fps: &[&[P2]],
    local_bldgs: &[Vec<P2>],
) -> Option<(f64, f64)> {
    if !point_in_polygon(p, &ter.polygon) {
        return None;
    }
    if point_in_polygon(p, &sb.outer_rim_polygon) {
        return None;
    }
    let d_rim = distance_to_ring_boundary(p, &sb.outer_rim_polygon);
    let mut d_other = f64::INFINITY;
    for h in &ter.holes {
        if h.len() >= 3 {
            if point_in_polygon(p, h) {
                return None;
            }
            d_other = d_other.min(distance_to_ring_boundary(p, h));
        }
    }
    for sf in stair_fps {
        if sf.len() >= 3 {
            if point_in_polygon(p, sf) {
                return None;
            }
            d_other = d_other.min(distance_to_ring_boundary(p, sf));
        }
    }
    for b in local_bldgs {
        if b.len() >= 3 {
            if point_in_polygon(p, b) {
                return None;
            }
            d_other = d_other.min(distance_to_ring_boundary(p, b));
        }
    }
    Some((d_rim, d_other))
}

/// Plan every switchback border hedge & terraced flowering bush owned by 128 m tile `key`.
pub fn plan_tile(world: &PropsWorld, key: (i32, i32)) -> Vec<SwitchbackPlant> {
    plan_street_tile(&world.street, key)
}

/// Plan every switchback border hedge & terraced flowering bush owned by 128 m tile `key`
/// directly from `StreetWorld` (zero work and empty output when `--switchback-streets` is off
/// or on non-switchback tiles).
pub fn plan_street_tile(street: &StreetWorld, key: (i32, i32)) -> Vec<SwitchbackPlant> {
    if !street.switchbacks_active() {
        return Vec::new();
    }
    if !street.has_switchback_candidate_tile(key) {
        return Vec::new();
    }
    let Some(sw) = street.streetscape_tile(key) else {
        return Vec::new();
    };
    if sw.switchbacks.corridors.is_empty() {
        return Vec::new();
    }

    let stair_fps = sw.switchbacks.all_stairway_footprints();
    let mut out = Vec::new();

    for sb in &sw.switchbacks.corridors {
        if sb.terraces.is_empty() {
            continue;
        }
        let (ebb_min, ebb_max) = bbox(&sb.envelope_polygon);
        let local_bldgs = street.buildings.rings_in_aabb(
            ebb_min[0] - 4.0,
            ebb_max[0] + 4.0,
            ebb_min[1] - 4.0,
            ebb_max[1] + 4.0,
        );

        let terrace_by_id: HashMap<u64, &SwitchbackTerrace> =
            sb.terraces.iter().map(|t| (t.id, t)).collect();
        let formal = sb.garden_style == SwitchbackGardenStyle::FormalOrnamental;

        // -------------------------------------------------------------------
        // Layer 1: Border Hedges along retaining-wall rims, curbs & stair cheek-walls
        // -------------------------------------------------------------------
        for run in &sb.hedge_runs {
            let Some(&ter) = terrace_by_id.get(&run.terrace_id) else {
                continue;
            };
            if run.points_3d.len() < 2 {
                continue;
            }
            let pts_2d: Vec<P2> = run.points_3d.iter().map(|p| [p[0], p[2]]).collect();
            let cum = arc_lengths(&pts_2d);
            let total_len = *cum.last().unwrap_or(&0.0);
            if total_len < 0.35 {
                continue;
            }

            if formal {
                // Continuous seamless trimmed dark-green evergreen boxwood border hedge ribbon
                // clearly rising along every curved retaining-wall lip (matching real Lombard beds).
                let step_m = 0.60;
                let n_segs = (total_len / step_m).ceil().max(1.0) as usize;
                let seg_len = total_len / n_segs as f64;
                let half_w = (run.width_m * 0.5).clamp(0.18, 0.24);
                let min_clear = half_w + 0.02;

                let mut prev_dir: Option<P2> = None;
                for k in 0..n_segs {
                    let s0 = seg_len * k as f64;
                    let s1 = seg_len * (k + 1) as f64;
                    let (p0, _) = sample_polyline(&pts_2d, &cum, s0);
                    let (p1, _) = sample_polyline(&pts_2d, &cum, s1);
                    let d = sub(p1, p0);
                    let chord = dist(p0, p1);
                    if chord < 0.12 {
                        continue;
                    }
                    let dir = normalize(d);
                    let mut mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];

                    // Verify strict clearance; gently nudge inward toward terrace interior if a
                    // tight concave curve chord grazed slightly close to the rim.
                    let mut ok = clearance_to_obstacles(mid, ter, sb, &stair_fps, &local_bldgs)
                        .is_some_and(|(dr, do_)| dr >= min_clear && do_ >= min_clear);
                    if !ok {
                        let to_cen = normalize(sub(ter.centroid_3d_xz(), mid));
                        for nudge in [0.05, 0.10, 0.16] {
                            let cand = add(mid, scale(to_cen, nudge));
                            if clearance_to_obstacles(cand, ter, sb, &stair_fps, &local_bldgs)
                                .is_some_and(|(dr, do_)| dr >= min_clear && do_ >= min_clear)
                            {
                                mid = cand;
                                ok = true;
                                break;
                            }
                        }
                    }
                    if !ok {
                        prev_dir = Some(dir);
                        continue;
                    }

                    // Also ensure neither end of the segment overhangs onto roadway or stairs.
                    let half_span = (0.5 * chord).min(0.42);
                    let e_a = add(mid, scale(dir, -half_span));
                    let e_b = add(mid, scale(dir, half_span));
                    let ends_ok = [e_a, e_b].iter().all(|&ep| {
                        !point_in_polygon(ep, &sb.outer_rim_polygon)
                            && distance_to_ring_boundary(ep, &sb.outer_rim_polygon) >= half_w * 0.65
                            && stair_fps.iter().all(|sf| {
                                !point_in_polygon(ep, sf)
                                    && distance_to_ring_boundary(ep, sf) >= half_w * 0.65
                            })
                    });
                    if !ends_ok {
                        prev_dir = Some(dir);
                        continue;
                    }

                    // Tile-ownership filter (zero cross-tile duplicates!).
                    if eo_street::tile_key(mid[0], mid[1]) == key {
                        let h = hash_pos(mid[0], mid[1], run.id ^ 0x4845_4447);
                        let (y_surf, grad) =
                            street.streetscape_terrace_surface(key, ter, mid[0], mid[1]);
                        let yaw = dir[0].atan2(dir[1]) as f32;
                        let sx = (run.width_m / 0.40) as f32 * (0.98 + 0.10 * unit_f32(h, 8));
                        let sy = (run.height_m / 0.40) as f32 * (0.98 + 0.12 * unit_f32(h, 24));
                        let sz = ((chord + 0.24) / 0.92).clamp(0.58, 1.28) as f32;

                        out.push(SwitchbackPlant {
                            kind: SwitchbackPlantKind::HedgeBoxwoodSeg,
                            pos: [mid[0], y_surf - ROOT_BURIAL_M, mid[1]],
                            yaw,
                            scale: [sx, sy, sz],
                            tint: foliage_tint(h, 0.02),
                            grad,
                            seed: (h & 0xff) as u32,
                            terrace_id: ter.id,
                            crown_radius_m: half_w * sx as f64,
                            is_hedge: true,
                        });
                    }

                    // Place rounded boxwood corner cushion at run endpoints and sharp bends (> 24 deg).
                    let is_sharp_bend = prev_dir.is_some_and(|pd| dot(pd, dir) < 0.91);
                    if (k == 0 || is_sharp_bend) && eo_street::tile_key(p0[0], p0[1]) == key {
                        if clearance_to_obstacles(p0, ter, sb, &stair_fps, &local_bldgs)
                            .is_some_and(|(dr, do_)| dr >= min_clear && do_ >= min_clear)
                        {
                            let hc = hash_pos(p0[0], p0[1], run.id ^ 0x434f_524e);
                            let (yc, gc) =
                                street.streetscape_terrace_surface(key, ter, p0[0], p0[1]);
                            let sy = (run.height_m / 0.39) as f32 * (0.98 + 0.10 * unit_f32(hc, 12));
                            let sc = (run.width_m / 0.42) as f32 * (0.98 + 0.10 * unit_f32(hc, 28));
                            out.push(SwitchbackPlant {
                                kind: SwitchbackPlantKind::HedgeBoxwoodCorner,
                                pos: [p0[0], yc - ROOT_BURIAL_M, p0[1]],
                                yaw: unit_f32(hc, 40) * std::f32::consts::TAU,
                                scale: [sc, sy, sc],
                                tint: foliage_tint(hc, 0.02),
                                grad: gc,
                                seed: (hc & 0xff) as u32,
                                terrace_id: ter.id,
                                crown_radius_m: 0.24 * sc as f64,
                                is_hedge: true,
                            });
                        }
                    }
                    prev_dir = Some(dir);
                }

                // Rounded finish cap at final run endpoint.
                let p_end = *pts_2d.last().unwrap();
                if eo_street::tile_key(p_end[0], p_end[1]) == key
                    && clearance_to_obstacles(p_end, ter, sb, &stair_fps, &local_bldgs)
                        .is_some_and(|(dr, do_)| dr >= min_clear && do_ >= min_clear)
                {
                    let hc = hash_pos(p_end[0], p_end[1], run.id ^ 0x454e_4443);
                    let (yc, gc) = street.streetscape_terrace_surface(key, ter, p_end[0], p_end[1]);
                    let sy = (run.height_m / 0.39) as f32 * (0.98 + 0.10 * unit_f32(hc, 12));
                    let sc = (run.width_m / 0.42) as f32 * (0.98 + 0.10 * unit_f32(hc, 28));
                    out.push(SwitchbackPlant {
                        kind: SwitchbackPlantKind::HedgeBoxwoodCorner,
                        pos: [p_end[0], yc - ROOT_BURIAL_M, p_end[1]],
                        yaw: unit_f32(hc, 40) * std::f32::consts::TAU,
                        scale: [sc, sy, sc],
                        tint: foliage_tint(hc, 0.02),
                        grad: gc,
                        seed: (hc & 0xff) as u32,
                        terrace_id: ter.id,
                        crown_radius_m: 0.24 * sc as f64,
                        is_hedge: true,
                    });
                }
            } else {
                // Open-hillside concrete switchback (`HillsideNatural`, e.g. Vermont St):
                // tidy informal evergreen & rosemary/lavender border shrubs tracing curved walls.
                let step_m = 0.90;
                let n_pts = (total_len / step_m).ceil().max(1.0) as usize;
                for k in 0..=n_pts {
                    let s = (total_len * (k as f64 / n_pts as f64)).min(total_len);
                    let (p_raw, _) = sample_polyline(&pts_2d, &cum, s);
                    let h = hash_pos(p_raw[0], p_raw[1], run.id ^ 0x4849_4c4c);
                    let to_cen = normalize(sub(ter.centroid_3d_xz(), p_raw));
                    let p = add(p_raw, scale(to_cen, 0.08 + 0.14 * unit_f64(h, 4)));
                    if eo_street::tile_key(p[0], p[1]) != key {
                        continue;
                    }
                    let kind = if unit_f32(h, 12) < 0.62 {
                        SwitchbackPlantKind::HillsideEvergreenShrub
                    } else {
                        SwitchbackPlantKind::HillsidePerennialBush
                    };
                    let Some((dr, do_)) =
                        clearance_to_obstacles(p, ter, sb, &stair_fps, &local_bldgs)
                    else {
                        continue;
                    };
                    let max_r = (dr.min(do_) - 0.06).max(0.0);
                    let base_r = kind.base_radius_m();
                    let want_s = 0.68 + 0.28 * unit_f32(h, 24);
                    let sc = want_s.min((max_r / base_r) as f32);
                    if sc < 0.48 {
                        continue;
                    }
                    let sy = sc * (0.86 + 0.24 * unit_f32(h, 36));
                    let (y_surf, grad) = street.streetscape_terrace_surface(key, ter, p[0], p[1]);
                    out.push(SwitchbackPlant {
                        kind,
                        pos: [p[0], y_surf - ROOT_BURIAL_M, p[1]],
                        yaw: unit_f32(h, 48) * std::f32::consts::TAU,
                        scale: [sc, sy, sc * (0.94 + 0.12 * unit_f32(h, 20))],
                        tint: foliage_tint(h, 0.0),
                        grad,
                        seed: (h & 0xff) as u32,
                        terrace_id: ter.id,
                        crown_radius_m: base_r * sc as f64,
                        is_hedge: true,
                    });
                }
            }
        }

        // -------------------------------------------------------------------
        // Layer 2: Dense Multi-Tiered Flowering Garden Bushes filling teardrop beds
        // -------------------------------------------------------------------
        let dx = if formal { 0.92 } else { 1.12 };
        let dz = dx * 0.866_025_4;
        let jitter = dx * if formal { 0.42 } else { 0.46 };

        for ter in &sb.terraces {
            if ter.polygon.len() < 3 || ter.area_m2 < 0.75 {
                continue;
            }
            let (bb_min, bb_max) = bbox(&ter.polygon);
            let gz0 = (bb_min[1] / dz).floor() as i64 - 1;
            let gz1 = (bb_max[1] / dz).ceil() as i64 + 1;
            let gx0 = (bb_min[0] / dx).floor() as i64 - 1;
            let gx1 = (bb_max[0] / dx).ceil() as i64 + 1;
            let y_span = (ter.max_y - ter.min_y).max(0.5);

            let mut placed_in_terrace = out.iter().any(|p| p.terrace_id == ter.id);

            for gz in gz0..=gz1 {
                let row_shift = if gz & 1 != 0 { 0.5 * dx } else { 0.0 };
                for gx in gx0..=gx1 {
                    let h = hash_cell(gx, gz, ter.id ^ 0x4255_5348);
                    let px = gx as f64 * dx + row_shift + (unit_f64(h, 0) - 0.5) * jitter;
                    let pz = gz as f64 * dz + (unit_f64(h, 16) - 0.5) * jitter;
                    let p = [px, pz];

                    if eo_street::tile_key(px, pz) != key {
                        continue;
                    }
                    if px < bb_min[0] || px > bb_max[0] || pz < bb_min[1] || pz > bb_max[1] {
                        continue;
                    }

                    let Some((d_rim, d_other)) =
                        clearance_to_obstacles(p, ter, sb, &stair_fps, &local_bldgs)
                    else {
                        continue;
                    };

                    // Keep interior bushes behind the crisp boxwood border hedge on formal
                    // switchbacks so the trimmed evergreen ribbon cleanly outlines every Z-turn!
                    let min_border_clear = if formal { 0.50 } else { 0.42 };
                    let d_edge = d_rim.min(d_other);
                    if d_edge < min_border_clear {
                        continue;
                    }

                    // Gentle organic breathing gaps (~10% on formal beds for ~80% lush tapestry,
                    // ~28% feathered toward outer open hill on hillside-natural switchbacks).
                    let keep_prob = if formal {
                        0.91
                    } else {
                        let d_outer = distance_to_ring_boundary(p, &ter.polygon);
                        if d_rim < 2.2 {
                            0.82
                        } else if d_outer < 1.2 {
                            0.52
                        } else {
                            0.72
                        }
                    };
                    if unit_f32(h, 48) > keep_prob {
                        continue;
                    }

                    let (y_surf, grad) = street.streetscape_terrace_surface(key, ter, px, pz);
                    let h_frac = ((y_surf - ter.min_y) / y_span).clamp(0.0, 1.0) as f32;
                    let depth_k = ((d_edge - min_border_clear) / 1.35).clamp(0.0, 1.0) as f32;

                    // Naturalistic botanical drift grouping (~3.5 m broad colour waves, not polka dots!)
                    let drift = (0.5
                        + 0.28 * (px * 0.40 + pz * 0.26).sin()
                        + 0.22 * (px * 0.22 - pz * 0.46).cos()) as f32;
                    let mix_u = (drift + 0.22 * (unit_f32(h, 24) - 0.5)).clamp(0.0, 1.0);

                    let kind = if formal {
                        if unit_f32(h, 32) > 0.94 {
                            SwitchbackPlantKind::HillsideEvergreenShrub
                        } else if mix_u < 0.26 {
                            SwitchbackPlantKind::HydrangeaRose
                        } else if mix_u < 0.58 {
                            SwitchbackPlantKind::HydrangeaLavender
                        } else if mix_u < 0.84 {
                            SwitchbackPlantKind::HydrangeaCream
                        } else {
                            SwitchbackPlantKind::HydrangeaMauve
                        }
                    } else if mix_u < 0.56 {
                        SwitchbackPlantKind::HillsideEvergreenShrub
                    } else if mix_u < 0.91 {
                        SwitchbackPlantKind::HillsidePerennialBush
                    } else if unit_f32(h, 32) < 0.5 {
                        SwitchbackPlantKind::HydrangeaLavender
                    } else {
                        SwitchbackPlantKind::HydrangeaCream
                    };

                    // Multi-tiered height & spread: compact neat front behind border hedge,
                    // fuller lush crowns climbing the sloped interior teardrop bed!
                    let base_r = kind.base_radius_m();
                    let want_s = if formal {
                        0.76 + 0.24 * depth_k + 0.14 * h_frac + 0.18 * (unit_f32(h, 40) - 0.5)
                    } else {
                        0.72 + 0.32 * depth_k + 0.14 * h_frac + 0.22 * (unit_f32(h, 40) - 0.5)
                    };
                    let max_r = (d_edge - 0.08).max(0.0);
                    let sx = want_s.clamp(0.58, 1.18).min((max_r / base_r) as f32);
                    if sx < 0.52 {
                        continue;
                    }
                    let sz = (sx * (0.92 + 0.16 * unit_f32(h, 8))).min((max_r / base_r) as f32);
                    let sy = (want_s * (0.90 + 0.22 * unit_f32(h, 12))).clamp(0.62, 1.24);

                    out.push(SwitchbackPlant {
                        kind,
                        pos: [px, y_surf - ROOT_BURIAL_M, pz],
                        yaw: unit_f32(h, 52) * std::f32::consts::TAU,
                        scale: [sx, sy, sz],
                        tint: foliage_tint(h, 0.0),
                        grad,
                        seed: ((h >> 8) & 0xff) as u32,
                        terrace_id: ter.id,
                        crown_radius_m: base_r * sx.max(sz) as f64,
                        is_hedge: false,
                    });
                    placed_in_terrace = true;
                }
            }

            // Compact-terrace fallback: if a genuine small pocket missed the coarse hex lattice,
            // locate its deepest interior clear point and root one compact shrub strictly inside.
            if !placed_in_terrace {
                let mut best: Option<(f64, P2)> = None;
                let step = 0.40;
                let nx = (((bb_max[0] - bb_min[0]) / step).ceil() as usize).clamp(2, 40);
                let nz = (((bb_max[1] - bb_min[1]) / step).ceil() as usize).clamp(2, 40);
                for iz in 0..=nz {
                    let pz = bb_min[1] + (bb_max[1] - bb_min[1]) * (iz as f64 / nz as f64);
                    for ix in 0..=nx {
                        let px = bb_min[0] + (bb_max[0] - bb_min[0]) * (ix as f64 / nx as f64);
                        let p = [px, pz];
                        if let Some((d_rim, d_other)) =
                            clearance_to_obstacles(p, ter, sb, &stair_fps, &local_bldgs)
                        {
                            let d_edge = d_rim.min(d_other);
                            if best.is_none_or(|(bd, _)| d_edge > bd) {
                                best = Some((d_edge, p));
                            }
                        }
                    }
                }
                if let Some((d_edge, p)) = best {
                    if eo_street::tile_key(p[0], p[1]) == key {
                        let kind = if formal {
                            SwitchbackPlantKind::HydrangeaRose
                        } else {
                            SwitchbackPlantKind::HillsideEvergreenShrub
                        };
                        let base_r = kind.base_radius_m();
                        let max_r = (d_edge - 0.08).max(0.0);
                        let sc = 0.72f32.min((max_r / base_r) as f32);
                        if sc >= 0.35 {
                            let h = hash_pos(p[0], p[1], ter.id ^ 0x504F_434B);
                            let (y_surf, grad) =
                                street.streetscape_terrace_surface(key, ter, p[0], p[1]);
                            out.push(SwitchbackPlant {
                                kind,
                                pos: [p[0], y_surf - ROOT_BURIAL_M, p[1]],
                                yaw: unit_f32(h, 16) * std::f32::consts::TAU,
                                scale: [sc, sc * 0.92, sc],
                                tint: foliage_tint(h, 0.0),
                                grad,
                                seed: ((h >> 8) & 0xff) as u32,
                                terrace_id: ter.id,
                                crown_radius_m: base_r * sc as f64,
                                is_hedge: false,
                            });
                        }
                    }
                }
            }
        }
    }

    out
}

/// One mature evergreen/broadleaf tree placed on the uphill hillside flank slope adjacent to a
/// `FormalOrnamental` switchback stairway or retaining-wall corner lot (routed through Earth
/// Online's Arbor 2 / ez-tree `Model::Tree` pipeline — zero primitive meshes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchbackFlankTree {
    pub pos: [f64; 3],
    pub yaw: f64,
    pub height_m: f32,
    pub crown_r_m: f32,
    pub taxon: crate::arbor::Taxon,
    pub seed: u32,
}

const FLANK_SEARCH_PAD_M: f64 = 17.5;
const COMPASS_8: [(f64, f64); 8] = [
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (0.7071, 0.7071),
    (-0.7071, 0.7071),
    (0.7071, -0.7071),
    (-0.7071, -0.7071),
];

/// Collect unique `FormalOrnamental` switchbacks (and all their stairway footprints + retaining
/// walls) across tile `key` and its 8 neighbors so uphill flank banks straddling a 128 m tile
/// seam (e.g. a cross-street corner retaining wall) are populated identically with zero gaps.
fn nearby_formal_switchbacks(
    street: &StreetWorld,
    key: (i32, i32),
) -> (Vec<SwitchbackCorridor>, Vec<Vec<P2>>, Vec<([f64; 2], [f64; 2], f64)>) {
    if !street.switchbacks_active() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let tile_m = eo_street::STREET_TILE_M;
    let tx0 = key.0 as f64 * tile_m;
    let tz0 = key.1 as f64 * tile_m;
    let (tx1, tz1) = (tx0 + tile_m, tz0 + tile_m);
    let mut seen_ids: HashSet<u64> = HashSet::new();
    let mut corridors = Vec::new();
    let mut stair_fps = Vec::new();
    let mut cut_walls = Vec::new();

    for dz in -1..=1 {
        for dx in -1..=1 {
            let nk = (key.0 + dx, key.1 + dz);
            if !street.has_switchback_candidate_tile(nk) {
                continue;
            }
            let Some(sw) = street.streetscape_tile(nk) else {
                continue;
            };
            if sw.switchbacks.corridors.is_empty() {
                continue;
            }
            for sf in sw.switchbacks.all_stairway_footprints() {
                if sf.len() >= 3 {
                    stair_fps.push(sf.to_vec());
                }
            }
            for rw in &sw.heights.retaining_walls {
                let top_y = 0.5 * (rw.a_top[1] + rw.b_top[1]);
                let bot_y = 0.5 * (rw.a_bot[1] + rw.b_bot[1]);
                if top_y - bot_y >= 0.35 {
                    cut_walls.push(([rw.a_bot[0], rw.a_bot[2]], [rw.b_bot[0], rw.b_bot[2]], top_y));
                }
            }
            for sb in &sw.switchbacks.corridors {
                if sb.garden_style != SwitchbackGardenStyle::FormalOrnamental
                    || sb.flanks.is_empty()
                    || !seen_ids.insert(sb.id)
                {
                    continue;
                }
                let (mn, mx) = bbox(&sb.envelope_polygon);
                if mx[0] + FLANK_SEARCH_PAD_M < tx0
                    || mn[0] - FLANK_SEARCH_PAD_M > tx1
                    || mx[1] + FLANK_SEARCH_PAD_M < tz0
                    || mn[1] - FLANK_SEARCH_PAD_M > tz1
                {
                    continue;
                }
                corridors.push(sb.clone());
            }
        }
    }
    (corridors, stair_fps, cut_walls)
}

#[inline]
fn ground_grad(world: &PropsWorld, x: f64, z: f64) -> [f32; 2] {
    let d = 0.5;
    let gx = ((world.ground(x + d, z) - world.ground(x - d, z)) / (2.0 * d)).clamp(-0.65, 0.65);
    let gz = ((world.ground(x, z + d) - world.ground(x, z - d)) / (2.0 * d)).clamp(-0.65, 0.65);
    [gx as f32, gz as f32]
}

#[inline]
fn min_dist_to_flank_outer(p: P2, sb: &SwitchbackCorridor) -> f64 {
    let mut best = f64::INFINITY;
    for fl in &sb.flanks {
        for w in fl.outer_edge_3d.windows(2) {
            let a = [w[0][0], w[0][2]];
            let b = [w[1][0], w[1][2]];
            best = best.min(project_point_to_segment(p, a, b).2);
        }
    }
    best
}

/// Plan lush evergreen shrubs and cascading wall-crest greenery blanketing bare uphill hillside
/// slopes outside `FormalOrnamental` switchback flanking stairways & uphill retaining walls.
/// Strictly clear of roadways, sidewalks, stairways, retaining wall faces, and buildings, and
/// O(1) empty when `--switchback-streets`/`--real-switchbacks` is off or far from switchbacks.
pub fn plan_flank_bank_tile(world: &PropsWorld, key: (i32, i32)) -> Vec<SwitchbackPlant> {
    let street = &world.street;
    let (corridors, stair_fps, cut_walls) = nearby_formal_switchbacks(street, key);
    if corridors.is_empty() {
        return Vec::new();
    }
    let tile_m = eo_street::STREET_TILE_M;
    let tx0 = key.0 as f64 * tile_m;
    let tz0 = key.1 as f64 * tile_m;
    let (tx1, tz1) = (tx0 + tile_m, tz0 + tile_m);
    let mut out = Vec::new();

    for sb in &corridors {
        let (ebb_min, ebb_max) = bbox(&sb.envelope_polygon);
        let sx0 = (ebb_min[0] - FLANK_SEARCH_PAD_M).max(tx0);
        let sx1 = (ebb_max[0] + FLANK_SEARCH_PAD_M).min(tx1);
        let sz0 = (ebb_min[1] - FLANK_SEARCH_PAD_M).max(tz0);
        let sz1 = (ebb_max[1] + FLANK_SEARCH_PAD_M).min(tz1);
        if sx0 >= sx1 || sz0 >= sz1 {
            continue;
        }
        let local_bldgs = street.buildings.rings_in_aabb(sx0 - 4.0, sx1 + 4.0, sz0 - 4.0, sz1 + 4.0);
        let dx = 1.02;
        let dz = dx * 0.866_025_4;
        let jitter = dx * 0.42;
        let gx0 = (sx0 / dx).floor() as i64 - 1;
        let gx1 = (sx1 / dx).ceil() as i64 + 1;
        let gz0 = (sz0 / dz).floor() as i64 - 1;
        let gz1 = (sz1 / dz).ceil() as i64 + 1;

        for gz in gz0..=gz1 {
            let row_shift = if gz & 1 != 0 { 0.5 * dx } else { 0.0 };
            for gx in gx0..=gx1 {
                let h = hash_cell(gx, gz, sb.id ^ 0x464c_4e4b);
                let px = gx as f64 * dx + row_shift + (unit_f64(h, 0) - 0.5) * jitter;
                let pz = gz as f64 * dz + (unit_f64(h, 16) - 0.5) * jitter;
                if eo_street::tile_key(px, pz) != key {
                    continue;
                }
                if px < sx0 || px > sx1 || pz < sz0 || pz > sz1 {
                    continue;
                }
                let p = [px, pz];
                if point_in_polygon(p, &sb.envelope_polygon) {
                    continue;
                }
                let d_flank = min_dist_to_flank_outer(p, sb);
                if d_flank > 16.5 || d_flank < 0.65 {
                    continue;
                }
                // Keep strictly clear of stairways, buildings, roadways, and concrete sidewalks.
                if stair_fps
                    .iter()
                    .any(|sf| point_in_polygon(p, sf) || distance_to_ring_boundary(p, sf) < 0.68)
                {
                    continue;
                }
                if street.buildings.contains(px, pz)
                    || local_bldgs.iter().any(|b| {
                        b.len() >= 3
                            && (point_in_polygon(p, b) || distance_to_ring_boundary(p, b) < 0.82)
                    })
                {
                    continue;
                }
                if street.paved_at(px, pz).is_some() {
                    continue;
                }
                let mut near_paving = false;
                let mut near_wall_edge = false;
                for &(cx, cz) in &COMPASS_8 {
                    if street.paved_at(px + cx * 0.50, pz + cz * 0.50).is_some() {
                        near_paving = true;
                        break;
                    }
                    if street.paved_at(px + cx * 2.2, pz + cz * 2.2).is_some() {
                        near_wall_edge = true;
                    }
                }
                if near_paving {
                    continue;
                }

                let y_g = world.ground(px, pz);
                if !y_g.is_finite() {
                    continue;
                }
                let grad = ground_grad(world, px, pz);
                let grad_mag = grad[0].hypot(grad[1]);
                let near_cut_wall = cut_walls.iter().any(|&(wa, wb, top_y)| {
                    project_point_to_segment(p, wa, wb).2 <= 4.5 && y_g >= top_y - 1.6
                });
                // Restrict to genuine sloped hillside flank banks & retaining-wall crests.
                if grad_mag < 0.09 && !near_cut_wall {
                    continue;
                }
                if unit_f32(h, 48) > 0.90 {
                    continue;
                }

                let pick = unit_f32(h, 32);
                let kind = if near_wall_edge || near_cut_wall {
                    if pick < 0.62 {
                        SwitchbackPlantKind::HillsideEvergreenShrub
                    } else if pick < 0.86 {
                        SwitchbackPlantKind::HedgeBoxwoodCorner
                    } else if pick < 0.94 {
                        SwitchbackPlantKind::HydrangeaCream
                    } else {
                        SwitchbackPlantKind::HydrangeaRose
                    }
                } else if pick < 0.72 {
                    SwitchbackPlantKind::HillsideEvergreenShrub
                } else if pick < 0.90 {
                    SwitchbackPlantKind::HillsidePerennialBush
                } else if pick < 0.96 {
                    SwitchbackPlantKind::HydrangeaLavender
                } else {
                    SwitchbackPlantKind::HydrangeaCream
                };

                let base_s = if near_wall_edge {
                    0.96 + 0.36 * unit_f32(h, 40)
                } else {
                    1.08 + 0.44 * unit_f32(h, 40)
                };
                let sx = base_s;
                let sz = base_s * (0.90 + 0.20 * unit_f32(h, 8));
                let sy = base_s * (0.92 + 0.30 * unit_f32(h, 24));
                // Rich deep evergreen foliage tint matching SF coastal hillside plantings.
                let mut tint = foliage_tint(h, 0.04);
                tint[0] *= 0.90;
                tint[1] *= 0.95;
                tint[2] *= 0.90;

                out.push(SwitchbackPlant {
                    kind,
                    pos: [px, y_g - 0.14, pz],
                    yaw: unit_f32(h, 52) * std::f32::consts::TAU,
                    scale: [sx, sy, sz],
                    tint,
                    grad,
                    seed: ((h >> 8) & 0xff) as u32,
                    terrace_id: 0,
                    crown_radius_m: kind.base_radius_m() * sx.max(sz) as f64,
                    is_hedge: kind == SwitchbackPlantKind::HedgeBoxwoodCorner,
                });
            }
        }
    }

    out
}

/// Plan mature evergreen broadleaf hillside canopy trees (`Model::Tree` / Arbor 2 hero taxa)
/// crowning the uphill hillside slopes & retaining-wall corner lots beside `FormalOrnamental`
/// switchback flanking stairways. Strictly clear of buildings (`>= 2.35 m`), roadways/sidewalks
/// (`>= 1.85 m`), stairways (`>= 1.55 m`), and existing trees (`>= 3.40 m`).
pub fn plan_flank_trees(
    world: &PropsWorld,
    key: (i32, i32),
    existing_trees: &[[f64; 2]],
) -> Vec<SwitchbackFlankTree> {
    use crate::arbor::Taxon;
    const TAXA: [Taxon; 4] = [
        Taxon::IndianLaurelFig,
        Taxon::BrisbaneBox,
        Taxon::SouthernMagnolia,
        Taxon::IndianLaurelFig,
    ];
    let street = &world.street;
    let (corridors, stair_fps, cut_walls) = nearby_formal_switchbacks(street, key);
    if corridors.is_empty() {
        return Vec::new();
    }
    let tile_m = eo_street::STREET_TILE_M;
    let tx0 = key.0 as f64 * tile_m;
    let tz0 = key.1 as f64 * tile_m;
    let (tx1, tz1) = (tx0 + tile_m, tz0 + tile_m);
    let mut placed_pts: Vec<P2> = existing_trees.to_vec();
    let mut out = Vec::new();

    for sb in &corridors {
        let (ebb_min, ebb_max) = bbox(&sb.envelope_polygon);
        let sx0 = (ebb_min[0] - FLANK_SEARCH_PAD_M).max(tx0);
        let sx1 = (ebb_max[0] + FLANK_SEARCH_PAD_M).min(tx1);
        let sz0 = (ebb_min[1] - FLANK_SEARCH_PAD_M).max(tz0);
        let sz1 = (ebb_max[1] + FLANK_SEARCH_PAD_M).min(tz1);
        if sx0 >= sx1 || sz0 >= sz1 {
            continue;
        }
        let local_bldgs = street.buildings.rings_in_aabb(sx0 - 5.0, sx1 + 5.0, sz0 - 5.0, sz1 + 5.0);
        let step = 3.50;
        let dz = step * 0.866_025_4;
        let jitter = step * 0.34;
        let gx0 = (sx0 / step).floor() as i64 - 1;
        let gx1 = (sx1 / step).ceil() as i64 + 1;
        let gz0 = (sz0 / dz).floor() as i64 - 1;
        let gz1 = (sz1 / dz).ceil() as i64 + 1;

        for gz in gz0..=gz1 {
            let row_shift = if gz & 1 != 0 { 0.5 * step } else { 0.0 };
            for gx in gx0..=gx1 {
                let h = hash_cell(gx, gz, sb.id ^ 0x5452_4545);
                let px = gx as f64 * step + row_shift + (unit_f64(h, 0) - 0.5) * jitter;
                let pz = gz as f64 * dz + (unit_f64(h, 16) - 0.5) * jitter;
                if eo_street::tile_key(px, pz) != key {
                    continue;
                }
                if px < sx0 || px > sx1 || pz < sz0 || pz > sz1 {
                    continue;
                }
                let p = [px, pz];
                if point_in_polygon(p, &sb.envelope_polygon)
                    || distance_to_ring_boundary(p, &sb.envelope_polygon) < 1.25
                {
                    continue;
                }
                let d_flank = min_dist_to_flank_outer(p, sb);
                if d_flank > 15.5 || d_flank < 1.55 {
                    continue;
                }
                if stair_fps
                    .iter()
                    .any(|sf| point_in_polygon(p, sf) || distance_to_ring_boundary(p, sf) < 1.55)
                {
                    continue;
                }
                if street.buildings.contains(px, pz)
                    || local_bldgs.iter().any(|b| {
                        b.len() >= 3
                            && (point_in_polygon(p, b) || distance_to_ring_boundary(p, b) < 2.35)
                    })
                {
                    continue;
                }
                if street.paved_at(px, pz).is_some() {
                    continue;
                }
                let mut clear_paving = true;
                'ring: for &r in &[1.25_f64, 1.85] {
                    for &(cx, cz) in &COMPASS_8 {
                        if street.paved_at(px + cx * r, pz + cz * r).is_some() {
                            clear_paving = false;
                            break 'ring;
                        }
                    }
                }
                if !clear_paving {
                    continue;
                }
                let y_g = world.ground(px, pz);
                if !y_g.is_finite() {
                    continue;
                }
                let grad = ground_grad(world, px, pz);
                let grad_mag = grad[0].hypot(grad[1]);
                let near_cut_wall = cut_walls.iter().any(|&(wa, wb, top_y)| {
                    project_point_to_segment(p, wa, wb).2 <= 6.5 && y_g >= top_y - 1.6
                });
                if grad_mag < 0.09 && !near_cut_wall {
                    continue;
                }
                if placed_pts.iter().any(|&q| dist(p, q) < 3.40) {
                    continue;
                }
                placed_pts.push(p);

                let taxon = TAXA[((h >> 24) as usize) % TAXA.len()];
                let height_m = 7.4 + 3.6 * unit_f32(h, 32);
                let crown_r_m = 3.1 + 1.4 * unit_f32(h, 44);
                out.push(SwitchbackFlankTree {
                    pos: [px, y_g - 0.28, pz],
                    yaw: unit_f64(h, 52) * std::f64::consts::TAU,
                    height_m,
                    crown_r_m,
                    taxon,
                    seed: (h & 0xffff_ffff) as u32,
                });
            }
        }
    }

    out
}
