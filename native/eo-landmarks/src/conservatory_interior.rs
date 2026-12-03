//! Walkable 5-gallery Victorian interior for the Conservatory of Flowers (1879).
//!
//! Layout follows the historic Golden Gate Park plan:
//! - South Entry Vestibule (checkerboard tile foyer, open double doors, welcome desk, entry planters)
//! - Central Octagonal Palm Dome / Lowland Tropics (damp herringbone brick promenade, central
//!   octagonal stone water-lily basin, white cast-iron columns, arches, overhead iron tie-rod ring,
//!   catwalk gallery, multi-tier palms, monsteras, ferns & bromeliads)
//! - West Wing — Highland Tropics & Aquatic Plants (damp brick aisle, elevated carved stone pool
//!   with giant upturned-rim *Victoria amazonica* lily pads, bronze pipe handrail, mossy volcanic
//!   rockery with cloud-forest ferns & highland orchids, West End Pavilion)
//! - East Wing — Potted Plants & Special Exhibits (damp brick aisle, stepped redwood Victorian
//!   staging benches with red-clay terracotta pots & colorful orchids/anthuriums/ferns, cast-iron
//!   benches, East End Pavilion)

use super::{Site, barrel_vault_y, clamp_to_dome, conservatory_precast, landmark_surface};
use crate::geometry::{MeshArrays, Rgb, V3, shade, srgb_hex};
use crate::ground_cover::tree_hash;
use crate::set::Structure;
use std::f64::consts::{PI, TAU};

/// Interior finished floor height above `site.floor` (metres).
pub const FLOOR_H: f64 = 0.56;

/// Walkable floor / approach ramp triangles and solid wall / curb / fixture barrier triangles
/// in world metres (`V3 = [f64; 3]`), plus key open-walkway waypoints for Rapier walkthrough tests.
#[derive(Clone, Debug)]
pub struct InteriorCollision {
    pub walk: Vec<[V3; 3]>,
    pub barrier: Vec<[V3; 3]>,
    pub floor_y: f64,
    pub entry_outside: V3,
    pub entry_vestibule: V3,
    pub palm_dome_south: V3,
    pub palm_dome_west: V3,
    pub palm_dome_east: V3,
    pub west_wing: V3,
    pub east_wing: V3,
}

#[derive(Clone, Copy, Debug)]
pub struct InteriorCamera {
    pub eye: V3,
    pub target: V3,
}

#[derive(Clone, Copy, Debug)]
pub struct InteriorCameras {
    pub palm_dome: InteriorCamera,
    pub west_wing: InteriorCamera,
    pub east_wing: InteriorCamera,
}

pub(super) fn cameras(site: &Site) -> InteriorCameras {
    InteriorCameras {
        // Standing just on the South Entry Vestibule threshold looking through the grand white
        // Victorian archway across the damp red herringbone brick walk, central mirror lily basin,
        // lush feathered palms, overhead dark wrought-iron tie-rod ring & sunlit cupola lantern.
        palm_dome: InteriorCamera {
            eye: site.point(0.0, FLOOR_H + 1.72, 8.65),
            target: site.point(0.0, FLOOR_H + 4.95, -2.5),
        },
        // Standing at the east end of the West Wing looking west along the brick aisle,
        // bronze handrail + mossy volcanic rockery (left) and Victoria amazonica lily pool (right).
        west_wing: InteriorCamera {
            eye: site.point(-9.4, FLOOR_H + 1.68, -1.05),
            target: site.point(-24.5, FLOOR_H + 2.35, -1.42),
        },
        // Standing at the west end of the East Wing looking east along the brick aisle,
        // stepped Victorian redwood staging benches & terracotta pots on both sides.
        east_wing: InteriorCamera {
            eye: site.point(9.4, FLOOR_H + 1.68, -1.10),
            target: site.point(24.5, FLOOR_H + 2.30, -1.10),
        },
    }
}

/// Emit two upward-wound walkable triangles covering quad `(a, b, c, d)`.
fn push_walk_quad(out: &mut Vec<[V3; 3]>, a: V3, b: V3, c: V3, d: V3) {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    if ny >= 0.0 {
        out.push([a, b, c]);
        out.push([a, c, d]);
    } else {
        out.push([a, d, c]);
        out.push([a, c, b]);
    }
}

/// Emit a solid vertical barrier quad between 2D local points `(u0, v0)` and `(u1, v1)` from `y0` to `y1`.
fn push_barrier_wall(
    out: &mut Vec<[V3; 3]>,
    site: &Site,
    u0: f64,
    v0: f64,
    u1: f64,
    v1: f64,
    y0: f64,
    y1: f64,
) {
    let a = site.point(u0, y0, v0);
    let b = site.point(u1, y0, v1);
    let c = site.point(u1, y1, v1);
    let d = site.point(u0, y1, v0);
    out.push([a, b, c]);
    out.push([a, c, d]);
}

/// Emit a solid vertical barrier box around local rectangle `[u0..u1] x [v0..v1]` from `y0` to `y1`.
fn push_barrier_box(
    out: &mut Vec<[V3; 3]>,
    site: &Site,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    y0: f64,
    y1: f64,
) {
    push_barrier_wall(out, site, u0, v0, u1, v0, y0, y1);
    push_barrier_wall(out, site, u1, v0, u1, v1, y0, y1);
    push_barrier_wall(out, site, u1, v1, u0, v1, y0, y1);
    push_barrier_wall(out, site, u0, v1, u0, v0, y0, y1);
}

pub(super) fn collision(site: &Site, ground: &dyn Fn(f64, f64) -> f64) -> InteriorCollision {
    let mut walk = Vec::new();
    let mut barrier = Vec::new();
    let floor_y = site.floor + FLOOR_H;

    // 1. Continuous smooth walkable incline bridging the terrace walk (`v = 17.3`) smoothly up the
    //    3 limestone entrance steps to the South Entry Vestibule foyer (`v = 15.05`, `y = FLOOR_H`).
    let step_cols = 8usize;
    let u_lo = -2.25;
    let u_hi = 2.25;
    let v_outer = 17.35;
    let v_inner = 15.05;
    for i in 0..step_cols {
        let t0 = i as f64 / step_cols as f64;
        let t1 = (i + 1) as f64 / step_cols as f64;
        let u0 = u_lo + (u_hi - u_lo) * t0;
        let u1 = u_lo + (u_hi - u_lo) * t1;
        let g0 = site.point(u0, 0.0, v_outer);
        let g1 = site.point(u1, 0.0, v_outer);
        let y0 = ground(g0[0], g0[2]) + crate::park::PAVEMENT_LIFT_M;
        let y1 = ground(g1[0], g1[2]) + crate::park::PAVEMENT_LIFT_M;
        let a = [g0[0], y0, g0[2]];
        let b = [g1[0], y1, g1[2]];
        let c = site.point(u1, FLOOR_H, v_inner);
        let d = site.point(u0, FLOOR_H, v_inner);
        push_walk_quad(&mut walk, a, b, c, d);
    }

    // 2. Continuous flat interior walkable floor slabs across all 5 galleries (barriers below keep
    //    the player strictly on the tiled foyer, circular brick promenade, aisles & pavilions).
    for (u0, u1, v0, v1) in [
        // South Entry Vestibule
        (-3.55, 3.55, 7.1, 15.10),
        // Central Palm Dome full slab (overlapping Vestibule & both Wing entrances seamlessly)
        (-8.35, 8.35, -8.1, 8.1),
        // West Wing connecting gallery
        (-28.4, -7.2, -6.5, 4.3),
        // West End Pavilion
        (-37.2, -26.6, -7.6, 12.0),
        // East Wing connecting gallery
        (7.2, 28.4, -6.5, 4.3),
        // East End Pavilion
        (26.6, 37.2, -7.6, 12.0),
    ] {
        push_walk_quad(
            &mut walk,
            site.point(u0, FLOOR_H, v1),
            site.point(u1, FLOOR_H, v1),
            site.point(u1, FLOOR_H, v0),
            site.point(u0, FLOOR_H, v0),
        );
    }

    // 3. Exterior glasshouse perimeter barriers (leaving South Vestibule double doorway `|u| <= 1.18` open!).
    let wall_hi = FLOOR_H + 3.2;
    // South Entry Vestibule walls (west flank, east flank, and south sidelights flanking the 2.36 m open doorway)
    push_barrier_wall(&mut barrier, site, -3.52, 7.95, -3.52, 15.05, FLOOR_H, wall_hi);
    push_barrier_wall(&mut barrier, site, 3.52, 7.95, 3.52, 15.05, FLOOR_H, wall_hi);
    push_barrier_wall(&mut barrier, site, -3.52, 15.05, -1.18, 15.05, FLOOR_H, wall_hi);
    push_barrier_wall(&mut barrier, site, 1.18, 15.05, 3.52, 15.05, FLOOR_H, wall_hi);
    // Vestibule welcome desk (east flank) and opposite bench/planter alcove (west flank), leaving
    // a wide 3.40 m unobstructed central corridor straight through the foyer into the Palm Dome.
    push_barrier_box(&mut barrier, site, 1.75, 3.40, 10.6, 14.85, FLOOR_H, FLOOR_H + 1.35);
    push_barrier_box(&mut barrier, site, -3.40, -1.75, 10.6, 14.85, FLOOR_H, FLOOR_H + 1.35);
    push_barrier_box(&mut barrier, site, 1.85, 3.40, 8.2, 10.4, FLOOR_H, FLOOR_H + 1.05);
    push_barrier_box(&mut barrier, site, -3.40, -1.85, 8.2, 10.4, FLOOR_H, FLOOR_H + 1.05);

    // Central Octagonal Palm Dome perimeter faces (skip i=7 South, i=1 East, i=5 West open gallery transitions)
    let oct_uv = |k: usize, r: f64| -> (f64, f64) {
        let theta = (k as f64 + 0.5) * TAU / 8.0;
        (r * theta.sin(), r * theta.cos())
    };
    for i in 0..8 {
        if matches!(i, 1 | 5 | 7) {
            continue;
        }
        let (u0, v0) = oct_uv(i, 8.55);
        let (u1, v1) = oct_uv(i + 1, 8.55);
        push_barrier_wall(&mut barrier, site, u0, v0, u1, v1, FLOOR_H, wall_hi);
    }

    // Central Octagonal Stone Water-Lily Basin (outer radius 2.05 m centered at `(0, 0)`).
    // Leaves a generous circular brick walk (`r = 2.05..5.22 m`) and clean straight-line clearance
    // from `palm_dome_south` to `palm_dome_west` / `palm_dome_east`.
    for i in 0..8 {
        let (u0, v0) = oct_uv(i, 2.05);
        let (u1, v1) = oct_uv(i + 1, 2.05);
        push_barrier_wall(&mut barrier, site, u0, v0, u1, v1, FLOOR_H, FLOOR_H + 1.35);
    }

    // 4 outer curved stone planter curbs in the Palm Dome (`r = 5.22 m`), cleanly interrupted at
    // the South entry spoke (`|u| < 1.82`), West Wing spoke (`v in [-2.45, 0.25]`), and East Wing spoke.
    let dome_curb_arcs: [(f64, f64); 4] = [
        // SE quadrant (from south spoke east edge to east spoke south edge)
        (0.36, 1.48),
        // NE + N + NW continuous northern rainforest quadrant (from east spoke north edge to west spoke north edge)
        (2.08, 4.20),
        // SW quadrant (from west spoke south edge to south spoke west edge)
        (4.80, 5.92),
        // Small northern focal bay reinforcement
        (2.70, 3.58),
    ];
    for &(a0, a1) in &dome_curb_arcs[0..3] {
        let segs = 12usize;
        for k in 0..segs {
            let t0 = a0 + (a1 - a0) * k as f64 / segs as f64;
            let t1 = a0 + (a1 - a0) * (k + 1) as f64 / segs as f64;
            let r = 5.22;
            push_barrier_wall(
                &mut barrier,
                site,
                r * t0.sin(),
                r * t0.cos(),
                r * t1.sin(),
                r * t1.cos(),
                FLOOR_H,
                FLOOR_H + 1.25,
            );
        }
    }

    // West Wing & East Wing outer glass walls (`v = -6.55` north, `v = +4.35` south)
    for sign in [-1.0_f64, 1.0] {
        let (u0, u1) = if sign < 0.0 { (-27.4, -7.8) } else { (7.8, 27.4) };
        push_barrier_wall(&mut barrier, site, u0, -6.55, u1, -6.55, FLOOR_H, wall_hi);
        push_barrier_wall(&mut barrier, site, u0, 4.35, u1, 4.35, FLOOR_H, wall_hi);
    }
    // West Wing interior barriers: North Aquatic Lily Pool (`v <= -2.35`) and South Bronze Rail + Rockery (`v >= +0.15`),
    // keeping the 2.50 m central brick aisle (`v in [-2.35, +0.15]`) 100% open!
    push_barrier_box(&mut barrier, site, -26.5, -9.4, -6.2, -2.35, FLOOR_H, FLOOR_H + 1.35);
    push_barrier_box(&mut barrier, site, -26.6, -9.2, 0.15, 4.25, FLOOR_H, FLOOR_H + 1.35);

    // East Wing interior barriers: North & South Stepped Wooden Staging Benches (`v <= -2.45` & `v >= +0.25`),
    // keeping the 2.70 m central brick aisle (`v in [-2.45, +0.25]`) 100% open!
    push_barrier_box(&mut barrier, site, 9.4, 26.5, -6.1, -2.45, FLOOR_H, FLOOR_H + 1.40);
    push_barrier_box(&mut barrier, site, 9.4, 26.5, 0.25, 4.15, FLOOR_H, FLOOR_H + 1.40);

    // West & East End Pavilion outer walls and perimeter planting curbs (leaving open portal at
    // `u = ±27.4`, `v in [-2.40, +0.20]` and generous brick exhibit court `|u| in [27.4, 34.0], v in [-2.6, +4.4]`).
    for sign in [-1.0_f64, 1.0] {
        let u_in = sign * 26.8;
        let u_out = sign * 37.2;
        let (ux0, ux1) = if sign < 0.0 { (u_out, u_in) } else { (u_in, u_out) };
        push_barrier_wall(&mut barrier, site, u_out, -7.6, u_out, 11.9, FLOOR_H, wall_hi);
        push_barrier_wall(&mut barrier, site, ux0, 11.9, ux1, 11.9, FLOOR_H, wall_hi);
        push_barrier_wall(&mut barrier, site, ux0, -7.6, ux1, -7.6, FLOOR_H, wall_hi);
        // Inward junction walls flanking the open wing archway (`v in [-2.40, +0.20]`)
        push_barrier_wall(&mut barrier, site, u_in, -7.6, u_in, -2.40, FLOOR_H, wall_hi);
        push_barrier_wall(&mut barrier, site, u_in, 0.20, u_in, 11.9, FLOOR_H, wall_hi);
        // Perimeter planter curbs inside each end pavilion
        let (px0, px1) = if sign < 0.0 { (-37.0, -34.2) } else { (34.2, 37.0) };
        push_barrier_box(&mut barrier, site, px0, px1, -7.4, 11.6, FLOOR_H, FLOOR_H + 1.2);
        push_barrier_box(&mut barrier, site, ux0, ux1, 4.4, 11.6, FLOOR_H, FLOOR_H + 1.2);
        push_barrier_box(&mut barrier, site, ux0, ux1, -7.4, -2.7, FLOOR_H, FLOOR_H + 1.2);
    }

    let out_p = site.point(0.0, 0.0, 17.0);
    let out_y = ground(out_p[0], out_p[2]) + crate::park::PAVEMENT_LIFT_M;

    InteriorCollision {
        walk,
        barrier,
        floor_y,
        entry_outside: [out_p[0], out_y, out_p[2]],
        entry_vestibule: site.point(0.0, FLOOR_H, 11.8),
        palm_dome_south: site.point(0.0, FLOOR_H, 4.15),
        palm_dome_west: site.point(-4.15, FLOOR_H, -1.10),
        palm_dome_east: site.point(4.15, FLOOR_H, -1.10),
        west_wing: site.point(-17.5, FLOOR_H, -1.10),
        east_wing: site.point(17.5, FLOOR_H, -1.10),
    }
}

fn upward_quad(mesh: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, color: Rgb) {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    if ny >= 0.0 {
        mesh.quad(a, b, c, d, color);
    } else {
        mesh.quad(a, d, c, b, color);
    }
}

fn solid_box(
    mesh: &mut MeshArrays,
    site: &Site,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    y0: f64,
    y1: f64,
    color: Rgb,
) {
    let pts = [
        site.point(u0, 0.0, v0),
        site.point(u1, 0.0, v0),
        site.point(u1, 0.0, v1),
        site.point(u0, 0.0, v1),
    ]
    .map(|p| [p[0], p[2]]);
    mesh.prism(&pts, site.floor + y0, site.floor + y1, color, true, false);
}

/// Gracefully curving, fibrous ringed palm trunk (tapered multi-ring cylinder, never a ruler stick).
fn ringed_palm_trunk(
    mesh: &mut MeshArrays,
    site: &Site,
    base: [f64; 3],
    crown: [f64; 3],
    r_base: f64,
    r_top: f64,
    trunk_col: Rgb,
) {
    let segs = 7usize;
    let sides = 8usize;
    let bend_u = (crown[0] - base[0]) * 0.22;
    let bend_v = (crown[2] - base[2]) * 0.22;
    let ring_pt = |i: usize, k: usize| -> V3 {
        let t = i as f64 / segs as f64;
        let arc = (PI * t).sin();
        let cu = base[0] + (crown[0] - base[0]) * t + bend_u * arc * 0.35;
        let cv = base[2] + (crown[2] - base[2]) * t + bend_v * arc * 0.35;
        let cy = base[1] + (crown[1] - base[1]) * t;
        let bulge = if i == 0 { 1.24 } else { 1.0 + 0.05 * ((i % 2) as f64 - 0.5) };
        let r = (r_base + (r_top - r_base) * t) * bulge;
        let a = TAU * k as f64 / sides as f64;
        site.point(cu + r * a.cos(), cy, cv + r * a.sin())
    };
    for i in 0..segs {
        let col = shade(trunk_col, if i % 2 == 0 { 0.88 } else { 1.06 });
        for k in 0..sides {
            let kn = (k + 1) % sides;
            mesh.quad(
                ring_pt(i, k),
                ring_pt(i, kn),
                ring_pt(i + 1, kn),
                ring_pt(i + 1, k),
                col,
            );
        }
    }
}

/// Real feathered pinnate palm or fern frond: slender arching rachis stem carrying `pairs` pairs
/// of tapering, gracefully drooping individual pinna leaflets.
#[allow(clippy::too_many_arguments)]
fn pinnate_frond(
    mesh: &mut MeshArrays,
    site: &Site,
    root: [f64; 3],
    angle: f64,
    length: f64,
    arch: f64,
    leaflet_span: f64,
    pairs: usize,
    color: Rgb,
    bound: &dyn Fn([f64; 3]) -> [f64; 3],
) {
    let (sn, cs) = angle.sin_cos();
    let spine = |t: f64| -> [f64; 3] {
        bound([
            root[0] + cs * length * t,
            root[1] + length * (arch * t - (arch * 1.18) * t * t),
            root[2] + sn * length * t,
        ])
    };
    let stem_col = shade(color, 0.72);
    let rachis_segs = (pairs / 2).max(4);
    let mut prev = spine(0.0);
    for s in 1..=rachis_segs {
        let cur = spine(s as f64 / rachis_segs as f64);
        let w = 0.012 + 0.014 * (1.0 - s as f64 / rachis_segs as f64);
        mesh.beam(
            site.point(prev[0], prev[1], prev[2]),
            site.point(cur[0], cur[1], cur[2]),
            w,
            w,
            stem_col,
        );
        prev = cur;
    }
    let leaflet_w = (length / pairs as f64 * 0.78).clamp(0.022, 0.068);
    let dark_col = shade(color, 0.76);
    let tip_col = shade(color, 1.18);
    for j in 1..=pairs {
        let t = 0.14 + 0.84 * (j as f64 / pairs as f64);
        let env = (PI * ((t - 0.10) / 0.90).clamp(0.0, 1.0)).sin().powf(0.72);
        let span = leaflet_span * 1.18 * (0.24 + 0.76 * env);
        let c0 = spine(t);
        let c_next = spine((t + 0.03).min(1.0));
        // Forward-swept vector along the frond rachis
        let sweep = 0.34;
        for side in [-1.0_f64, 1.0] {
            let lat_u = -sn * side;
            let lat_v = cs * side;
            let mid_local = bound([
                c0[0] + (lat_u * 0.65 + cs * sweep * 0.5) * span,
                c0[1] - span * 0.14 + (c_next[1] - c0[1]) * 0.4,
                c0[2] + (lat_v * 0.65 + sn * sweep * 0.5) * span,
            ]);
            let tip_local = bound([
                c0[0] + (lat_u + cs * sweep) * span,
                c0[1] - span * 0.44,
                c0[2] + (lat_v + sn * sweep) * span,
            ]);
            let b0 = site.point(c0[0] - cs * leaflet_w * 0.5, c0[1], c0[2] - sn * leaflet_w * 0.5);
            let b1 = site.point(c0[0] + cs * leaflet_w * 0.5, c0[1], c0[2] + sn * leaflet_w * 0.5);
            let m0 = site.point(mid_local[0] - cs * leaflet_w * 0.36, mid_local[1], mid_local[2] - sn * leaflet_w * 0.36);
            let m1 = site.point(mid_local[0] + cs * leaflet_w * 0.36, mid_local[1], mid_local[2] + sn * leaflet_w * 0.36);
            let tip = site.point(tip_local[0], tip_local[1], tip_local[2]);
            let lc = if side > 0.0 {
                if j * 3 > pairs * 2 { tip_col } else { color }
            } else {
                dark_col
            };
            mesh.quad(b0, b1, m1, m0, lc);
            mesh.tri(m0, m1, tip, tip_col);
        }
    }
}

/// Smooth curved broad tropical leaf (Monstera / Philodendron / Elephant-Ear) with ribbed midvein
/// and natural drooping tip.
#[allow(clippy::too_many_arguments)]
fn broad_leaf(
    mesh: &mut MeshArrays,
    site: &Site,
    root: [f64; 3],
    angle: f64,
    length: f64,
    arch: f64,
    width: f64,
    color: Rgb,
    bound: &dyn Fn([f64; 3]) -> [f64; 3],
) {
    let (sn, cs) = angle.sin_cos();
    let p = |t: f64, w: f64| {
        let local = bound([
            root[0] + cs * length * t - sn * w,
            root[1] + length * (arch * t - (arch * 1.24) * t * t) - w.abs() * 0.24,
            root[2] + sn * length * t + cs * w,
        ]);
        site.point(local[0], local[1], local[2])
    };
    let dark = shade(color, 0.78);
    let tip_col = shade(color, 1.16);
    let segs = 7usize;
    // Slender petiole stem before blade widens
    let p_base = p(0.0, 0.0);
    let p_neck = p(0.22, 0.0);
    mesh.beam(p_base, p_neck, 0.018, 0.018, shade(color, 0.72));
    for j in 0..segs {
        let a = 0.20 + 0.80 * (j as f64 / segs as f64);
        let b = 0.20 + 0.80 * ((j + 1) as f64 / segs as f64);
        let span = |t: f64| {
            let u = ((t - 0.20) / 0.80).clamp(0.0, 1.0);
            0.010 + width * (PI * u.powf(0.72)).sin()
        };
        let c_top = if j >= segs - 2 { tip_col } else { color };
        mesh.quad(p(a, -span(a)), p(b, -span(b)), p(b, 0.0), p(a, 0.0), c_top);
        mesh.quad(p(a, 0.0), p(b, 0.0), p(b, span(b)), p(a, span(a)), dark);
    }
}

/// Tight spiky bromeliad rosette of curving strap leaves with a colorful central floral bract spike.
fn bromeliad_rosette(
    mesh: &mut MeshArrays,
    site: &Site,
    root: [f64; 3],
    scale: f64,
    leaf_col: Rgb,
    bract_col: Rgb,
    salt: i64,
) {
    let leaves = 12usize;
    for k in 0..leaves {
        let a = TAU * (k as f64 / leaves as f64 + 0.08 * tree_hash(salt, k as i64, 61));
        let (sn, cs) = a.sin_cos();
        let tier = if k % 2 == 0 { 1.0 } else { 0.72 };
        let len = scale * (0.28 + 0.14 * tier);
        let w0 = 0.026 * scale;
        let p0 = site.point(root[0] - sn * w0, root[1], root[2] + cs * w0);
        let p1 = site.point(root[0] + sn * w0, root[1], root[2] - cs * w0);
        let mid_r = len * 0.58;
        let mid_h = len * (0.52 * tier);
        let m0 = site.point(root[0] + cs * mid_r - sn * w0 * 0.75, root[1] + mid_h, root[2] + sn * mid_r + cs * w0 * 0.75);
        let m1 = site.point(root[0] + cs * mid_r + sn * w0 * 0.75, root[1] + mid_h, root[2] + sn * mid_r - cs * w0 * 0.75);
        let tip = site.point(root[0] + cs * len, root[1] + len * 0.24 * tier, root[2] + sn * len);
        let col = shade(leaf_col, 0.85 + 0.25 * (k % 2) as f64);
        mesh.quad(p0, p1, m1, m0, col);
        mesh.tri(m0, m1, tip, shade(col, 1.15));
    }
    // Glowing central floral bract spike
    let spike_h = 0.24 * scale;
    let wp = site.point(root[0], 0.0, root[2]);
    mesh.lathe(
        wp[0],
        wp[2],
        &[
            [0.022 * scale, site.floor + root[1] + 0.03],
            [0.048 * scale, site.floor + root[1] + spike_h * 0.55],
            [0.028 * scale, site.floor + root[1] + spike_h * 0.85],
            [0.0, site.floor + root[1] + spike_h],
        ],
        5,
        bract_col,
        None,
        None,
    );
}

/// Delicate double-tier multi-petal tropical water lily or individual orchid bloom.
fn water_blossom(mesh: &mut MeshArrays, site: &Site, center: [f64; 3], radius: f64, petal_col: Rgb, core_col: Rgb) {
    let c_lo = site.point(center[0], center[1] + radius * 0.14, center[2]);
    let c_hi = site.point(center[0], center[1] + radius * 0.24, center[2]);
    // Outer open ring of 8 broad petals
    let outer_n = 8usize;
    for k in 0..outer_n {
        let a0 = TAU * k as f64 / outer_n as f64;
        let a1 = a0 + TAU / (outer_n as f64 * 1.65);
        let am = (a0 + a1) * 0.5;
        let tip = site.point(
            center[0] + radius * am.cos(),
            center[1] + radius * 0.32,
            center[2] + radius * am.sin(),
        );
        let p0 = site.point(
            center[0] + radius * 0.44 * a0.cos(),
            center[1] + radius * 0.12,
            center[2] + radius * 0.44 * a0.sin(),
        );
        let p1 = site.point(
            center[0] + radius * 0.44 * a1.cos(),
            center[1] + radius * 0.12,
            center[2] + radius * 0.44 * a1.sin(),
        );
        mesh.quad(c_lo, p1, tip, p0, shade(petal_col, 0.88 + 0.16 * (k % 2) as f64));
    }
    // Inner upright crown of 6 smaller, brighter petals framing the golden stamen core
    let inner_n = 6usize;
    let inner_col = shade(petal_col, 1.10);
    for k in 0..inner_n {
        let a0 = 0.28 + TAU * k as f64 / inner_n as f64;
        let a1 = a0 + TAU / (inner_n as f64 * 1.8);
        let am = (a0 + a1) * 0.5;
        let tip = site.point(
            center[0] + radius * 0.58 * am.cos(),
            center[1] + radius * 0.56,
            center[2] + radius * 0.58 * am.sin(),
        );
        let p0 = site.point(
            center[0] + radius * 0.26 * a0.cos(),
            center[1] + radius * 0.22,
            center[2] + radius * 0.26 * a0.sin(),
        );
        let p1 = site.point(
            center[0] + radius * 0.26 * a1.cos(),
            center[1] + radius * 0.22,
            center[2] + radius * 0.26 * a1.sin(),
        );
        mesh.quad(c_hi, p1, tip, p0, inner_col);
    }
    let wp = site.point(center[0], 0.0, center[2]);
    mesh.lathe(
        wp[0],
        wp[2],
        &[
            [radius * 0.24, site.floor + center[1] + radius * 0.18],
            [radius * 0.20, site.floor + center[1] + radius * 0.38],
            [0.0, site.floor + center[1] + radius * 0.46],
        ],
        6,
        core_col,
        None,
        None,
    );
}

/// Graceful arching orchid flower spray: slender curving stem with 4 small hanging blooms.
fn orchid_spray(
    mesh: &mut MeshArrays,
    site: &Site,
    root: [f64; 3],
    angle: f64,
    height: f64,
    petal_col: Rgb,
) {
    let (sn, cs) = angle.sin_cos();
    let stem_col = srgb_hex(0x3a5f2b);
    let core_col = srgb_hex(0xf4ce4d);
    let mut prev = root;
    for s in 1..=5 {
        let t = s as f64 / 5.0;
        let cur = [
            root[0] + cs * height * 0.55 * t,
            root[1] + height * (1.28 * t - 0.52 * t * t),
            root[2] + sn * height * 0.55 * t,
        ];
        mesh.beam(
            site.point(prev[0], prev[1], prev[2]),
            site.point(cur[0], cur[1], cur[2]),
            0.008,
            0.008,
            stem_col,
        );
        if s >= 2 {
            let side = if s % 2 == 0 { 0.045 } else { -0.045 };
            water_blossom(
                mesh,
                site,
                [cur[0] - sn * side, cur[1] - 0.015, cur[2] + cs * side],
                0.052 + 0.012 * (5 - s) as f64,
                petal_col,
                core_col,
            );
        }
        prev = cur;
    }
}

/// Add a circular water-lily pad (`upturned_rim > 0` creates an iconic giant *Victoria amazonica*
/// platter with radial venation ribs, two-tone crimson-bronze outer / olive inner upturned rim
/// wall, rolled top lip, and authentic opposing rainwater drainage notches!).
fn lily_pad(
    mesh: &mut MeshArrays,
    site: &Site,
    u: f64,
    v: f64,
    y: f64,
    radius: f64,
    upturned_rim: f64,
    notch_ang: f64,
    col: Rgb,
    rim_outer_col: Rgb,
) {
    let segs = if upturned_rim > 0.0 { 24usize } else { 12usize };
    let center = site.point(u, y + if upturned_rim > 0.0 { 0.004 } else { 0.0 }, v);
    let mid_col = shade(col, 1.08);
    let edge_col = shade(col, 1.18);
    let rim_inner_col = shade(col, 0.94);
    let lip_col = shade(rim_outer_col, 1.24);
    let vein_col = shade(srgb_hex(0x6e8939), 0.92 + 0.12 * (notch_ang.sin() * 0.5 + 0.5));

    for k in 0..segs {
        // Standard Nymphaea pads have a single deep V-notch cleft; Victoria amazonica is a full platter.
        if upturned_rim <= 0.0 && k == 0 {
            continue;
        }
        let a0 = notch_ang + TAU * k as f64 / segs as f64;
        let a1 = notch_ang + TAU * (k + 1) as f64 / segs as f64;
        if upturned_rim > 0.0 {
            let r_mid = radius * 0.56;
            let m0 = site.point(u + r_mid * a0.cos(), y + 0.002, v + r_mid * a0.sin());
            let m1 = site.point(u + r_mid * a1.cos(), y + 0.002, v + r_mid * a1.sin());
            let p0 = site.point(u + radius * a0.cos(), y, v + radius * a0.sin());
            let p1 = site.point(u + radius * a1.cos(), y, v + radius * a1.sin());
            // Counter-clockwise from +Y (`a1` before `a0`) so top platter normals point strictly +Y!
            mesh.tri(center, m1, m0, if k % 2 == 0 { col } else { mid_col });
            upward_quad(mesh, m0, m1, p1, p0, if k % 2 == 0 { mid_col } else { edge_col });

            // Raised radial primary rib veins fanning from center hub to outer rim (every 2nd sector = 12 ribs)
            if k % 2 == 0 {
                let rib_w = (radius * 0.022).clamp(0.007, 0.015);
                mesh.beam(
                    site.point(u, y + 0.007, v),
                    site.point(u + radius * 0.96 * a0.cos(), y + 0.006, v + radius * 0.96 * a0.sin()),
                    rib_w,
                    0.008,
                    vein_col,
                );
            }
            // Delicate secondary cross-vein ring at r = 0.58 * radius
            mesh.beam(
                site.point(u + radius * 0.58 * a0.cos(), y + 0.005, v + radius * 0.58 * a0.sin()),
                site.point(u + radius * 0.58 * a1.cos(), y + 0.005, v + radius * 0.58 * a1.sin()),
                0.007,
                0.006,
                shade(vein_col, 0.92),
            );

            // Authentic opposing rainwater drainage notches in the upturned platter wall (`k == 0` & `k == 12`)
            let drain_notch = k == 0 || k == segs / 2;
            let rim_h = if drain_notch { upturned_rim * 0.26 } else { upturned_rim };
            let r_in = radius * 0.985;
            let r_out = radius * 1.022;
            let pi0 = site.point(u + r_in * a0.cos(), y, v + r_in * a0.sin());
            let pi1 = site.point(u + r_in * a1.cos(), y, v + r_in * a1.sin());
            let qi0 = site.point(u + r_in * a0.cos(), y + rim_h, v + r_in * a0.sin());
            let qi1 = site.point(u + r_in * a1.cos(), y + rim_h, v + r_in * a1.sin());
            let qo0 = site.point(u + r_out * a0.cos(), y + rim_h, v + r_out * a0.sin());
            let qo1 = site.point(u + r_out * a1.cos(), y + rim_h, v + r_out * a1.sin());
            let po0 = site.point(u + r_out * a0.cos(), y - 0.004, v + r_out * a0.sin());
            let po1 = site.point(u + r_out * a1.cos(), y - 0.004, v + r_out * a1.sin());
            // Outward-facing crimson-bronze outer wall, inward-facing green inner wall, and +Y top lip
            mesh.quad(po1, po0, qo0, qo1, rim_outer_col);
            mesh.quad(pi0, pi1, qi1, qi0, rim_inner_col);
            upward_quad(mesh, qi0, qi1, qo1, qo0, lip_col);
        } else {
            let p0 = site.point(u + radius * a0.cos(), y, v + radius * a0.sin());
            let p1 = site.point(u + radius * a1.cos(), y, v + radius * a1.sin());
            mesh.tri(center, p1, p0, if k % 2 == 0 { col } else { edge_col });
        }
    }
}

/// Sculpted irregular volcanic basalt rock boulder (multi-strata craggy polyhedron with organic
/// angular overhangs & flattened ledges, replacing simple faceted cones in West Wing rockery).
#[allow(clippy::too_many_arguments)]
fn basalt_boulder(
    mesh: &mut MeshArrays,
    site: &Site,
    u: f64,
    v: f64,
    y0: f64,
    rx: f64,
    rz: f64,
    rh: f64,
    base_col: Rgb,
    seed: i64,
) {
    let az_n = 10usize;
    let ring_n = 5usize;
    // Stratified height fractions & radial envelope (wide anchored base, slight overhang ledge, terraced top)
    let profile: [(f64, f64); 5] = [
        (0.00, 1.08),
        (0.28, 1.04),
        (0.58, 0.90),
        (0.84, 0.64),
        (1.00, 0.24),
    ];
    let pt = |r_idx: usize, a_idx: usize| -> V3 {
        let a_k = a_idx % az_n;
        let (hf, rf) = profile[r_idx];
        let ang = TAU * a_k as f64 / az_n as f64 + 0.22 * tree_hash(seed, a_k as i64, 91);
        // Angular rock ridge lobe + per-vertex irregular volcanic fracture perturbation
        let lobe = 0.80 + 0.34 * ((ang * 2.0 + seed as f64 * 1.17).sin() * 0.5 + 0.5)
            + 0.18 * ((ang * 3.0 - seed as f64 * 0.73).cos() * 0.5 + 0.5);
        let jitter = 0.84 + 0.32 * tree_hash(seed * 17 + r_idx as i64, a_k as i64, 97);
        let r_scale = rf * lobe * jitter;
        // Slight strata shift as the boulder rises so it looks naturally tilted/layered
        let shift_u = (tree_hash(seed, 3, 93) - 0.5) * rx * 0.35 * hf;
        let shift_v = (tree_hash(seed, 4, 94) - 0.5) * rz * 0.35 * hf;
        let y_jit = if r_idx == 0 {
            0.0
        } else {
            (tree_hash(seed * 13 + r_idx as i64, a_k as i64, 99) - 0.5) * rh * 0.14
        };
        site.point(
            u + shift_u + rx * r_scale * ang.cos(),
            y0 + (rh * hf + y_jit).max(0.0),
            v + shift_v + rz * r_scale * ang.sin(),
        )
    };
    for r_idx in 0..(ring_n - 1) {
        let strata_tone = 0.86 + 0.22 * (r_idx as f64 / (ring_n - 1) as f64);
        for a_idx in 0..az_n {
            let c = shade(
                base_col,
                strata_tone * (0.86 + 0.26 * tree_hash(seed * 11 + r_idx as i64, a_idx as i64, 103)),
            );
            // Counter-clockwise seen from outside (`a_idx + 1` before `a_idx`) -> outward normals!
            mesh.quad(
                pt(r_idx, a_idx + 1),
                pt(r_idx, a_idx),
                pt(r_idx + 1, a_idx),
                pt(r_idx + 1, a_idx + 1),
                c,
            );
        }
    }
    // Craggy top cap (CCW seen from +Y -> upward normals!)
    let top_c = site.point(
        u + (tree_hash(seed, 3, 93) - 0.5) * rx * 0.35,
        y0 + rh * 1.03,
        v + (tree_hash(seed, 4, 94) - 0.5) * rz * 0.35,
    );
    let cap_col = shade(base_col, 1.12);
    for a_idx in 0..az_n {
        mesh.tri(top_c, pt(ring_n - 1, a_idx + 1), pt(ring_n - 1, a_idx), cap_col);
    }
}

/// Flush Victorian slotted cast-iron walkway floor drainage grate (purely visual at `FLOOR_H + 0.004`).
fn floor_drain_grate(mesh: &mut MeshArrays, site: &Site, u: f64, v: f64, iron: Rgb) {
    let half = 0.14;
    let y = FLOOR_H + 0.004;
    let dark_well = shade(iron, 0.45);
    upward_quad(
        mesh,
        site.point(u - half, y, v + half),
        site.point(u + half, y, v + half),
        site.point(u + half, y, v - half),
        site.point(u - half, y, v - half),
        dark_well,
    );
    let bar_y = y + 0.005;
    for (a, b) in [
        (site.point(u - half, bar_y, v - half), site.point(u + half, bar_y, v - half)),
        (site.point(u - half, bar_y, v + half), site.point(u + half, bar_y, v + half)),
        (site.point(u - half, bar_y, v - half), site.point(u - half, bar_y, v + half)),
        (site.point(u + half, bar_y, v - half), site.point(u + half, bar_y, v + half)),
    ] {
        mesh.beam(a, b, 0.022, 0.010, iron);
    }
    for k in 1..6 {
        let off = -half + (2.0 * half) * k as f64 / 6.0;
        mesh.beam(
            site.point(u - half + 0.015, bar_y, v + off),
            site.point(u + half - 0.015, bar_y, v + off),
            0.012,
            0.008,
            shade(iron, 1.12),
        );
    }
}

/// Victorian wrought-iron & brushed-brass botanical specimen plaque tucked inside planter curbs.
fn botanical_plaque(
    mesh: &mut MeshArrays,
    site: &Site,
    u: f64,
    v: f64,
    y0: f64,
    yaw: f64,
    iron: Rgb,
    brass: Rgb,
) {
    let (sn, cs) = yaw.sin_cos();
    let h = 0.54;
    mesh.beam(site.point(u, y0, v), site.point(u, y0 + h, v), 0.018, 0.018, iron);
    let pw = 0.11;
    let ph = 0.068;
    let tilt = 0.045;
    let pt = |side: f64, up: f64, fwd: f64| {
        site.point(
            u + cs * side + sn * fwd,
            y0 + h + up,
            v - sn * side + cs * fwd,
        )
    };
    mesh.quad(
        pt(-pw, -ph * 0.4, tilt),
        pt(pw, -ph * 0.4, tilt),
        pt(pw, ph * 0.6, -tilt),
        pt(-pw, ph * 0.6, -tilt),
        iron,
    );
    mesh.quad(
        pt(-pw * 0.86, -ph * 0.30, tilt + 0.006),
        pt(pw * 0.86, -ph * 0.30, tilt + 0.006),
        pt(pw * 0.86, ph * 0.50, -tilt + 0.006),
        pt(-pw * 0.86, ph * 0.50, -tilt + 0.006),
        brass,
    );
}

/// Ornate Victorian white-painted cast-iron column with stepped chamfered plinth, Attic torus base,
/// subtly entasis-tapered shaft, astragal collar ring, fluted Corinthian capital & scroll brackets.
fn cast_iron_column(
    mesh: &mut MeshArrays,
    site: &Site,
    u: f64,
    v: f64,
    y0: f64,
    y1: f64,
    radius: f64,
    white: Rgb,
    trim: Rgb,
) {
    let p = site.point(u, 0.0, v);
    let base_h = 0.36_f64.min((y1 - y0) * 0.14);
    let cap_h = 0.36_f64.min((y1 - y0) * 0.13);
    // Stepped molded Victorian plinth pedestal at foot of column
    let s0 = radius * 1.44;
    let s1 = radius * 1.30;
    solid_box(mesh, site, u - s0, u + s0, v - s0, v + s0, y0, y0 + base_h * 0.26, trim);
    solid_box(mesh, site, u - s1, u + s1, v - s1, v + s1, y0 + base_h * 0.24, y0 + base_h * 0.88, trim);
    solid_box(mesh, site, u - s0 * 0.96, u + s0 * 0.96, v - s0 * 0.96, v + s0 * 0.96, y0 + base_h * 0.86, y0 + base_h, white);
    // Smooth 12-sided turned cast-iron shaft with Attic base torus, astragal necking & flared Corinthian capital
    mesh.lathe(
        p[0],
        p[2],
        &[
            [radius * 1.36, site.floor + y0 + base_h],
            [radius * 1.42, site.floor + y0 + base_h + 0.04],
            [radius * 1.18, site.floor + y0 + base_h + 0.09],
            [radius * 1.26, site.floor + y0 + base_h + 0.13],
            [radius * 1.02, site.floor + y0 + base_h + 0.19],
            [radius * 0.96, site.floor + (y0 + y1) * 0.52],
            [radius * 0.88, site.floor + y1 - cap_h - 0.06],
            [radius * 1.16, site.floor + y1 - cap_h],
            [radius * 0.96, site.floor + y1 - cap_h + 0.05],
            [radius * 1.24, site.floor + y1 - cap_h * 0.45],
            [radius * 1.54, site.floor + y1 - 0.08],
            [radius * 1.68, site.floor + y1],
        ],
        12,
        white,
        None,
        None,
    );
    // Molded square abacus cap & 4 cast Victorian scroll brackets flaring beneath the arches
    let ab = radius * 1.66;
    solid_box(mesh, site, u - ab, u + ab, v - ab, v + ab, y1 - 0.075, y1 + 0.02, trim);
    for &(du, dv) in &[(-1.0_f64, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
        mesh.beam(
            site.point(u + du * radius * 0.95, y1 - cap_h * 0.85, v + dv * radius * 0.95),
            site.point(u + du * radius * 2.10, y1 - 0.04, v + dv * radius * 2.10),
            0.032,
            0.044,
            trim,
        );
    }
}

/// Decorative white Victorian arched truss / spandrel spanning between two local endpoints `(u0,v0)` and `(u1,v1)`.
fn spandrel_arch(
    mesh: &mut MeshArrays,
    site: &Site,
    u0: f64,
    v0: f64,
    u1: f64,
    v1: f64,
    y_spring: f64,
    y_top: f64,
    white: Rgb,
    trim: Rgb,
) {
    let segs = 10usize;
    let rise = y_top - y_spring;
    // Top horizontal beam
    mesh.beam(
        site.point(u0, y_top, v0),
        site.point(u1, y_top, v1),
        0.13,
        0.14,
        white,
    );
    let mut prev = site.point(u0, y_spring, v0);
    for k in 1..=segs {
        let t = k as f64 / segs as f64;
        let u = u0 + (u1 - u0) * t;
        let v = v0 + (v1 - v0) * t;
        let h = y_spring + rise * (PI * t).sin();
        let cur = site.point(u, h, v);
        mesh.beam(prev, cur, 0.095, 0.11, white);
        // Delicate Victorian vertical filigree balusters filling the spandrel corners.
        if k > 0 && k < segs && (y_top - h) > 0.10 {
            mesh.beam(cur, site.point(u, y_top, v), 0.030, 0.036, trim);
        }
        prev = cur;
    }
}

/// Build all photoreal walkable interior `Structure` meshes (`interior-floor`, `interior-water`,
/// `interior-stone`, `interior-arch`, `interior-metal`, `interior-wood`, `interior-terracotta`,
/// `interior-rockery`, plus the enriched 3D botanical `collection`).
pub(super) fn build_structures(
    site: &Site,
    inside: &mut MeshArrays,
    mut metal_m: MeshArrays,
) -> Vec<Structure> {
    use crate::park_aaa::{
        self, ConservatoryAnchors, PlacementAnchor, SUPPRESS_BASIN_PADS, SUPPRESS_EAST_CC0_POTS,
        SUPPRESS_EAST_ORCHID_POTS, SUPPRESS_LILY_FLOWERS, SUPPRESS_VESTIBULE_PLANTERS,
        SUPPRESS_VICTORIA_PADS, SUPPRESS_VICTORIAN_BENCHES, SUPPRESS_WATERING_CLUTTER,
        SUPPRESS_WEST_FERNS, SUPPRESS_WEST_ROCKERY_FRONT,
    };

    let sup = park_aaa::suppressed();
    let site_yaw = (-site.axis[1]).atan2(site.axis[0]);
    let mut anchors = ConservatoryAnchors {
        site_yaw,
        floor_y: site.floor + FLOOR_H,
        ..Default::default()
    };

    let mut floor_m = MeshArrays::new("conservatory:interior-floor");
    let mut water_m = MeshArrays::new("conservatory:interior-water");
    let mut stone_m = MeshArrays::new("conservatory:interior-stone");
    let mut arch_m = MeshArrays::new("conservatory:interior-arch");
    let mut wood_m = MeshArrays::new("conservatory:interior-wood");
    let mut pot_m = MeshArrays::new("conservatory:interior-terracotta");
    let mut rock_m = MeshArrays::new("conservatory:interior-rockery");

    let white = srgb_hex(0xf4f2e8);
    let trim = srgb_hex(0xe7e3d6);
    let iron = srgb_hex(0x282d2f);
    let bronze = srgb_hex(0x4e3c2b);
    let brass = srgb_hex(0xb88b4a);
    let stone_wall = srgb_hex(0xc4baa7);
    let stone_cap = srgb_hex(0xd0c7b6);
    let tile_seed = srgb_hex(0xd6cdbb); // lum > 0.42 -> foyer checkerboard tile in bayM = -5.0
    let brick_seed = srgb_hex(0x8c3c27); // lum <= 0.42 -> damp herringbone brick in bayM = -5.0
    let water_col = srgb_hex(0x0d1e17);
    let loam = srgb_hex(0x1b2416);
    let cedar = srgb_hex(0x7c5436);
    let cedar_dark = srgb_hex(0x5b3d27);
    let terracotta = srgb_hex(0xb85e3c);
    let bench_iron = srgb_hex(0x1f3026);

    let oct_uv = |k: usize, r: f64| -> (f64, f64) {
        let theta = (k as f64 + 0.5) * TAU / 8.0;
        (r * theta.sin(), r * theta.cos())
    };

    // =========================================================================
    // 1. FLOORS: Vestibule Checkerboard Foyer + Damp Red Herringbone Brick Walks
    // =========================================================================
    // South Entry Vestibule tiled foyer
    upward_quad(
        &mut floor_m,
        site.point(-3.45, FLOOR_H, 15.08),
        site.point(3.45, FLOOR_H, 15.08),
        site.point(3.45, FLOOR_H, 7.65),
        site.point(-3.45, FLOOR_H, 7.65),
        tile_seed,
    );
    // Stone threshold sill band bridging Vestibule tile to Palm Dome brick at `v = 7.65..8.05`
    solid_box(&mut stone_m, site, -2.15, 2.15, 7.62, 7.98, FLOOR_H - 0.05, FLOOR_H + 0.008, stone_cap);

    // Central Palm Dome circular herringbone brick promenade (`r = 2.02..5.35 m`, 32-gon ring)
    let ring_n = 32usize;
    for k in 0..ring_n {
        let a0 = TAU * k as f64 / ring_n as f64;
        let a1 = TAU * (k + 1) as f64 / ring_n as f64;
        let r_in = 1.98;
        let r_out = 5.38;
        upward_quad(
            &mut floor_m,
            site.point(r_in * a0.sin(), FLOOR_H, r_in * a0.cos()),
            site.point(r_out * a0.sin(), FLOOR_H, r_out * a0.cos()),
            site.point(r_out * a1.sin(), FLOOR_H, r_out * a1.cos()),
            site.point(r_in * a1.sin(), FLOOR_H, r_in * a1.cos()),
            brick_seed,
        );
    }
    // Brick connecting spokes from Dome promenade to Vestibule, West Wing, and East Wing
    // (East Wing brick spans the full wing floor beneath the stepped wooden staging benches too!).
    for (u0, u1, v0, v1) in [
        (-1.85, 1.85, 4.9, 7.75),       // South spoke to Vestibule
        (-9.6, -4.9, -2.42, 0.22),      // West spoke to West Wing
        (4.9, 9.6, -2.42, 0.22),        // East spoke to East Wing
        (-28.0, -9.4, -2.42, 0.22),     // West Wing central brick aisle
        (7.4, 28.0, -6.45, 4.25),       // East Wing full brick gallery floor
        (-34.4, -27.4, -2.75, 4.55),    // West End Pavilion brick exhibit court
        (27.4, 34.4, -2.75, 4.55),      // East End Pavilion brick exhibit court
    ] {
        upward_quad(
            &mut floor_m,
            site.point(u0, FLOOR_H, v1),
            site.point(u1, FLOOR_H, v1),
            site.point(u1, FLOOR_H, v0),
            site.point(u0, FLOOR_H, v0),
            brick_seed,
        );
    }

    // =========================================================================
    // 2. CARVED LIMESTONE ENTRANCE STEPS, BASIN, PLANTER CURBS & AQUATIC POOL
    // =========================================================================
    // 3 sculpted limestone entrance steps descending smoothly from the open Vestibule doorway
    // (`v = 15.05`, `y = 0.56`) onto the terrace walk (`v = 16.55`, `y = 0.08`) + cheek curbs.
    solid_box(&mut stone_m, site, -2.35, 2.35, 15.02, 15.56, -0.8, 0.555, stone_cap);
    solid_box(&mut stone_m, site, -2.35, 2.35, 15.54, 15.96, -0.8, 0.375, stone_cap);
    solid_box(&mut stone_m, site, -2.35, 2.35, 15.94, 16.36, -0.8, 0.195, stone_cap);
    solid_box(&mut stone_m, site, -2.45, 2.45, 16.34, 16.85, -0.8, 0.068, stone_wall);
    for sign in [-1.0_f64, 1.0] {
        solid_box(
            &mut stone_m,
            site,
            sign * 2.35 - 0.16,
            sign * 2.35 + 0.16,
            15.05,
            16.50,
            -0.4,
            0.66,
            stone_wall,
        );
    }

    // Central Octagonal Stone Water-Lily Basin (outer r = 2.04 m, inner r = 1.72 m, rim y = 1.02 m)
    for i in 0..8 {
        let a0 = (i as f64 + 0.5) * TAU / 8.0;
        let a1 = (i as f64 + 1.5) * TAU / 8.0;
        let ring_quad = |r0: f64, r1: f64| {
            [
                site.point(r0 * a0.sin(), 0.0, r0 * a0.cos()),
                site.point(r1 * a0.sin(), 0.0, r1 * a0.cos()),
                site.point(r1 * a1.sin(), 0.0, r1 * a1.cos()),
                site.point(r0 * a1.sin(), 0.0, r0 * a1.cos()),
            ]
            .map(|p| [p[0], p[2]])
        };
        let wall_poly = ring_quad(1.74, 2.02);
        stone_m.prism(&wall_poly, site.floor + FLOOR_H, site.floor + FLOOR_H + 0.38, stone_wall, true, false);
        let cap_poly = ring_quad(1.68, 2.10);
        stone_m.prism(&cap_poly, site.floor + FLOOR_H + 0.36, site.floor + FLOOR_H + 0.48, stone_cap, true, false);
        // Dark basin floor & mirror-glossy water surface
        let w0 = site.point(1.78 * a0.sin(), FLOOR_H + 0.34, 1.78 * a0.cos());
        let w1 = site.point(1.78 * a1.sin(), FLOOR_H + 0.34, 1.78 * a1.cos());
        water_m.tri(site.point(0.0, FLOOR_H + 0.34, 0.0), w0, w1, water_col);
        inside.tri(
            site.point(0.0, FLOOR_H + 0.06, 0.0),
            site.point(1.78 * a0.sin(), FLOOR_H + 0.06, 1.78 * a0.cos()),
            site.point(1.78 * a1.sin(), FLOOR_H + 0.06, 1.78 * a1.cos()),
            srgb_hex(0x0d1512),
        );
    }

    // Carved stone planter curbs & raised dark planting loam beds around the 4 Palm Dome quadrants
    for &(a0, a1) in &[(0.34_f64, 1.48), (2.08, 4.20), (4.80, 5.94)] {
        let segs = 12usize;
        for k in 0..segs {
            let t0 = a0 + (a1 - a0) * k as f64 / segs as f64;
            let t1 = a0 + (a1 - a0) * (k + 1) as f64 / segs as f64;
            let seg_poly = |r0: f64, r1: f64| {
                [
                    site.point(r0 * t0.sin(), 0.0, r0 * t0.cos()),
                    site.point(r1 * t0.sin(), 0.0, r1 * t0.cos()),
                    site.point(r1 * t1.sin(), 0.0, r1 * t1.cos()),
                    site.point(r0 * t1.sin(), 0.0, r0 * t1.cos()),
                ]
                .map(|p| [p[0], p[2]])
            };
            stone_m.prism(&seg_poly(5.22, 5.50), site.floor + FLOOR_H, site.floor + FLOOR_H + 0.42, stone_wall, true, false);
            stone_m.prism(&seg_poly(5.16, 5.56), site.floor + FLOOR_H + 0.40, site.floor + FLOOR_H + 0.50, stone_cap, true, false);
            // Dark humid potting soil behind each curb up to the outer octagon wall
            upward_quad(
                inside,
                site.point(5.45 * t0.sin(), FLOOR_H + 0.34, 5.45 * t0.cos()),
                site.point(8.15 * t0.sin(), FLOOR_H + 0.34, 8.15 * t0.cos()),
                site.point(8.15 * t1.sin(), FLOOR_H + 0.34, 8.15 * t1.cos()),
                site.point(5.45 * t1.sin(), FLOOR_H + 0.34, 5.45 * t1.cos()),
                loam,
            );
        }
    }
    // Flanking stone curb returns along the South, West, and East Dome walkways
    for sign in [-1.0_f64, 1.0] {
        solid_box(&mut stone_m, site, sign * 1.84 - 0.14, sign * 1.84 + 0.14, 5.05, 7.80, FLOOR_H, FLOOR_H + 0.48, stone_cap);
        solid_box(&mut stone_m, site, sign * 5.05, sign * 8.10, 0.22, 0.48, FLOOR_H, FLOOR_H + 0.48, stone_cap);
        solid_box(&mut stone_m, site, sign * 5.05, sign * 8.10, -2.68, -2.42, FLOOR_H, FLOOR_H + 0.48, stone_cap);
    }

    // South Entry Vestibule flanking low stone planter curbs (both sides of the foyer!)
    for sign in [-1.0_f64, 1.0] {
        let (u0, u1) = if sign < 0.0 { (-3.40, -1.85) } else { (1.85, 3.40) };
        solid_box(&mut stone_m, site, u0, u1, 13.0, 14.88, FLOOR_H, FLOOR_H + 0.42, stone_cap);
        solid_box(&mut stone_m, site, u0, u1, 8.2, 10.3, FLOOR_H, FLOOR_H + 0.42, stone_cap);
        for (v0, v1) in [(13.1, 14.78), (8.3, 10.2)] {
            upward_quad(
                inside,
                site.point(u0 + 0.08, FLOOR_H + 0.38, v1),
                site.point(u1 - 0.08, FLOOR_H + 0.38, v1),
                site.point(u1 - 0.08, FLOOR_H + 0.38, v0),
                site.point(u0 + 0.08, FLOOR_H + 0.38, v0),
                loam,
            );
        }
    }

    // West Wing Elevated Carved-Stone Aquatic Lily Pool (`u in [-26.2, -9.6], v in [-5.88, -2.35]`)
    let pool_y = FLOOR_H + 0.68;
    // Front aisle-facing pool wall + molded overhanging coping ledge
    solid_box(&mut stone_m, site, -26.2, -9.6, -2.68, -2.36, FLOOR_H, pool_y, stone_wall);
    solid_box(&mut stone_m, site, -26.28, -9.52, -2.74, -2.30, pool_y - 0.04, pool_y + 0.10, stone_cap);
    // Back north wall & east/west pool end walls
    solid_box(&mut stone_m, site, -26.2, -9.6, -5.94, -5.62, FLOOR_H, pool_y + 0.06, stone_wall);
    solid_box(&mut stone_m, site, -26.2, -25.88, -5.94, -2.36, FLOOR_H, pool_y + 0.06, stone_wall);
    solid_box(&mut stone_m, site, -9.92, -9.6, -5.94, -2.36, FLOOR_H, pool_y + 0.06, stone_wall);
    // Mirror-glossy dark water surface inside the West Wing Aquatic Pool (`y = FLOOR_H + 0.60`)
    upward_quad(
        &mut water_m,
        site.point(-25.92, FLOOR_H + 0.60, -2.64),
        site.point(-9.88, FLOOR_H + 0.60, -2.64),
        site.point(-9.88, FLOOR_H + 0.60, -5.66),
        site.point(-25.92, FLOOR_H + 0.60, -5.66),
        water_col,
    );
    // South West Wing rockery border stone curb (`v = +0.20..+0.44`) & raised soil behind pool/rockery
    solid_box(&mut stone_m, site, -26.4, -9.3, 0.22, 0.44, FLOOR_H, FLOOR_H + 0.28, stone_wall);
    upward_quad(
        inside,
        site.point(-26.4, FLOOR_H + 0.24, 4.25),
        site.point(-9.3, FLOOR_H + 0.24, 4.25),
        site.point(-9.3, FLOOR_H + 0.24, 0.42),
        site.point(-26.4, FLOOR_H + 0.24, 0.42),
        loam,
    );
    upward_quad(
        inside,
        site.point(-26.4, FLOOR_H + 0.34, -5.92),
        site.point(-9.4, FLOOR_H + 0.34, -5.92),
        site.point(-9.4, FLOOR_H + 0.34, -6.50),
        site.point(-26.4, FLOOR_H + 0.34, -6.50),
        loam,
    );

    // End Pavilions: perimeter stone curbs & planting soil surrounding the brick exhibit courts
    for sign in [-1.0_f64, 1.0] {
        let (u_a, u_b) = if sign < 0.0 { (-34.2, -27.4) } else { (27.4, 34.2) };
        let (u_c, u_d) = if sign < 0.0 { (-37.0, -34.2) } else { (34.2, 37.0) };
        solid_box(&mut stone_m, site, u_a, u_b, 4.35, 4.62, FLOOR_H, FLOOR_H + 0.44, stone_cap);
        solid_box(&mut stone_m, site, u_a, u_b, -2.92, -2.65, FLOOR_H, FLOOR_H + 0.44, stone_cap);
        let u_curb = if sign < 0.0 { -34.35 } else { 34.35 };
        solid_box(&mut stone_m, site, u_curb - 0.14, u_curb + 0.14, -2.8, 4.5, FLOOR_H, FLOOR_H + 0.44, stone_cap);
        for (x0, x1, z0, z1) in [
            (u_c, u_d, -7.2, 11.4),
            (u_a, u_b, 4.55, 11.4),
            (u_a, u_b, -7.2, -2.85),
        ] {
            upward_quad(
                inside,
                site.point(x0, FLOOR_H + 0.34, z1),
                site.point(x1, FLOOR_H + 0.34, z1),
                site.point(x1, FLOOR_H + 0.34, z0),
                site.point(x0, FLOOR_H + 0.34, z0),
                loam,
            );
        }
    }

    // =========================================================================
    // 3. VICTORIAN INTERIOR ARCHITECTURE: CAST-IRON COLUMNS, ARCHES, TIE-RODS & RAILINGS
    // =========================================================================
    // Central Palm Dome: 8 ornate white cast-iron columns at r = 7.35 m + spandrel arches + catwalk
    for i in 0..8 {
        let (u0, v0) = oct_uv(i, 7.35);
        let (u1, v1) = oct_uv(i + 1, 7.35);
        cast_iron_column(&mut arch_m, site, u0, v0, FLOOR_H, 5.75, 0.13, white, trim);
        // Ornate filigree spandrel arch between each pair of dome columns (`y = 4.35..5.75`)
        spandrel_arch(&mut arch_m, site, u0, v0, u1, v1, 4.38, 5.72, white, trim);
        // Elevated interior perimeter gallery cornice & delicate filigree railing (`y = 5.75..6.42`)
        arch_m.beam(
            site.point(u0, 5.78, v0),
            site.point(u1, 5.78, v1),
            0.22,
            0.24,
            white,
        );
        arch_m.beam(
            site.point(u0, 6.42, v0),
            site.point(u1, 6.42, v1),
            0.055,
            0.065,
            white,
        );
        for k in 1..8 {
            let t = k as f64 / 8.0;
            let uu = u0 + (u1 - u0) * t;
            let vv = v0 + (v1 - v0) * t;
            arch_m.beam(
                site.point(uu, 5.82, vv),
                site.point(uu, 6.42, vv),
                0.028,
                0.032,
                trim,
            );
        }
        // Upper octagonal gallery ring below the clerestory (`y = 12.15`, `r = 5.25 m`)
        let (cu0, cv0) = oct_uv(i, 5.28);
        let (cu1, cv1) = oct_uv(i + 1, 5.28);
        arch_m.beam(
            site.point(cu0, 12.18, cv0),
            site.point(cu1, 12.18, cv1),
            0.18,
            0.20,
            white,
        );
        // Interior octagonal cupola lantern filigree arches (`y = 18.62..19.38`, `r = 0.94 m`)
        let (lu0, lv0) = oct_uv(i, 0.94);
        let (lu1, lv1) = oct_uv(i + 1, 0.94);
        arch_m.beam(
            site.point(lu0, 18.64, lv0),
            site.point(lu1, 18.64, lv1),
            0.10,
            0.11,
            white,
        );
        arch_m.beam(
            site.point(lu0, 18.64, lv0),
            site.point(lu0, 19.38, lv0),
            0.065,
            0.075,
            white,
        );
    }

    // Signature Overhead Dark Wrought-Iron Tension Ring & Radial Tie-Rods (`palm_dome_v2.jpg`!)
    // Suspended at `y = 11.45 m`, central circular ring `r = 1.38 m` with 16 radial iron rods
    // fanning out to the 8 octagonal dome ribs + diagonal tie-rods up to the clerestory corners.
    let ring_y = 11.45;
    let ring_r = 1.38;
    let ring_segs = 24usize;
    for k in 0..ring_segs {
        let a0 = TAU * k as f64 / ring_segs as f64;
        let a1 = TAU * (k + 1) as f64 / ring_segs as f64;
        metal_m.beam(
            site.point(ring_r * a0.sin(), ring_y, ring_r * a0.cos()),
            site.point(ring_r * a1.sin(), ring_y, ring_r * a1.cos()),
            0.095,
            0.115,
            iron,
        );
    }
    for k in 0..16 {
        let a = (k as f64 + 0.5) * TAU / 16.0;
        let outer_r = if k % 2 == 0 { 6.35 } else { 5.90 };
        let outer_y = if k % 2 == 0 { 11.20 } else { 11.55 };
        metal_m.beam(
            site.point(ring_r * a.sin(), ring_y, ring_r * a.cos()),
            site.point(outer_r * a.sin(), outer_y, outer_r * a.cos()),
            0.036,
            0.036,
            iron,
        );
        if k % 2 == 0 {
            let (cu, cv) = oct_uv(k / 2, 5.25);
            metal_m.beam(
                site.point(ring_r * a.sin(), ring_y + 0.04, ring_r * a.cos()),
                site.point(cu, 13.55, cv),
                0.028,
                0.028,
                iron,
            );
        }
    }

    // Grand Molded & Fluted White Victorian Entry Archway (`v = 7.90`, South Vestibule -> Palm Dome)
    for sign in [-1.0_f64, 1.0] {
        let pu = sign * 2.15;
        // Stepped molded pier base pedestal
        solid_box(&mut arch_m, site, pu - 0.30, pu + 0.30, 7.66, 8.18, FLOOR_H, FLOOR_H + 0.14, trim);
        solid_box(&mut arch_m, site, pu - 0.27, pu + 0.27, 7.69, 8.15, FLOOR_H + 0.13, FLOOR_H + 0.44, white);
        solid_box(&mut arch_m, site, pu - 0.29, pu + 0.29, 7.67, 8.17, FLOOR_H + 0.43, FLOOR_H + 0.50, trim);
        // Main pier shaft with raised Victorian wainscot dado collar & molded vertical corner beads
        solid_box(&mut arch_m, site, pu - 0.23, pu + 0.23, 7.73, 8.11, FLOOR_H + 0.49, 3.16, white);
        solid_box(&mut arch_m, site, pu - 0.26, pu + 0.26, 7.70, 8.14, 1.24, 1.32, trim);
        // Recessed shadow flute strips on front & back pier faces for crisp architectural relief
        for &fu in &[-0.10_f64, 0.0, 0.10] {
            arch_m.beam(site.point(pu + fu, 1.42, 8.12), site.point(pu + fu, 3.04, 8.12), 0.030, 0.024, trim);
            arch_m.beam(site.point(pu + fu, 1.42, 7.72), site.point(pu + fu, 3.04, 7.72), 0.030, 0.024, trim);
        }
        // Three-tier classical cornice capital crowning each entrance pier
        solid_box(&mut arch_m, site, pu - 0.27, pu + 0.27, 7.69, 8.15, 3.14, 3.22, trim);
        solid_box(&mut arch_m, site, pu - 0.31, pu + 0.31, 7.65, 8.19, 3.21, 3.31, white);
        solid_box(&mut arch_m, site, pu - 0.35, pu + 0.35, 7.61, 8.23, 3.30, 3.42, trim);
    }
    let arch_segs = 16usize;
    let mut prev_a = site.point(-2.15, 3.35, 7.92);
    let mut prev_outer = site.point(-2.30, 3.35, 7.92);
    for k in 1..=arch_segs {
        let th = PI * k as f64 / arch_segs as f64;
        let cur = site.point(-2.15 * th.cos(), 3.35 + 1.85 * th.sin(), 7.92);
        let cur_out = site.point(-2.30 * th.cos(), 3.35 + 1.98 * th.sin(), 7.92);
        arch_m.beam(prev_a, cur, 0.20, 0.32, white);
        arch_m.beam(prev_outer, cur_out, 0.075, 0.38, trim);
        prev_a = cur;
        prev_outer = cur_out;
    }
    // Sculpted central Victorian keystone block at apex of Vestibule portal arch
    solid_box(&mut arch_m, site, -0.15, 0.15, 7.70, 8.14, 5.06, 5.42, trim);

    // West Wing & East Wing Paired White Cast-Iron Colonnades, Curved Scroll Arches & Barrel Ribs
    for sign in [-1.0_f64, 1.0] {
        let stations = [9.8_f64, 13.0, 16.2, 19.4, 22.6, 25.8];
        for (idx, &st) in stations.iter().enumerate() {
            let u = sign * st;
            // North column standing cleanly on pool coping (West) or north bench aisle edge (East)
            let y_n0 = if sign < 0.0 { pool_y + 0.06 } else { FLOOR_H };
            cast_iron_column(&mut arch_m, site, u, -2.50, y_n0, 4.10, 0.095, white, trim);
            // South column standing cleanly on rockery curb (West) or south aisle edge (East)
            let y_s0 = if sign < 0.0 { FLOOR_H + 0.24 } else { FLOOR_H };
            cast_iron_column(&mut arch_m, site, u, 0.32, y_s0, 4.10, 0.095, white, trim);

            // Transverse curved Victorian iron arch spanning across the aisle & curving into barrel vault
            let mut prev_t = site.point(u, 4.05, -2.50);
            for s in 1..=10 {
                let th = PI * s as f64 / 10.0;
                let vv = -1.09 - 1.41 * th.cos();
                let hh = 4.05 + 1.45 * th.sin();
                let cur = site.point(u, hh, vv);
                arch_m.beam(prev_t, cur, 0.082, 0.11, white);
                prev_t = cur;
            }
            // Curved Victorian side-aisle arches curving smoothly from columns into the outer barrel eaves
            for (v_col, v_eave) in [(-2.50_f64, -6.45_f64), (0.32_f64, 4.25_f64)] {
                let mut prev_s = site.point(u, 4.05, v_col);
                for s in 1..=6 {
                    let t = s as f64 / 6.0;
                    let vv = v_col + (v_eave - v_col) * t;
                    let hh = 4.05 * (1.0 - t) + 2.75 * t + 0.95 * (PI * t).sin();
                    let cur = site.point(u, hh, vv);
                    arch_m.beam(prev_s, cur, 0.068, 0.088, white);
                    prev_s = cur;
                }
            }
            // Horizontal wrought-iron tension tie-rod spanning high across the wing (`y = 4.22`)
            metal_m.beam(site.point(u, 4.22, -2.45), site.point(u, 4.22, 0.28), 0.024, 0.024, iron);

            // Longitudinal Victorian filigree spandrel arches between adjacent columns along both flanks
            if idx + 1 < stations.len() {
                let u_next = sign * stations[idx + 1];
                spandrel_arch(&mut arch_m, site, u, -2.50, u_next, -2.50, 3.45, 4.18, white, trim);
                spandrel_arch(&mut arch_m, site, u, 0.32, u_next, 0.32, 3.45, 4.18, white, trim);
            }
        }
        // Grand Victorian Portal Archway entering each End Pavilion (`u = ±27.4`, centered at `v = -1.10`)
        let up = sign * 27.35;
        solid_box(&mut arch_m, site, up - 0.14, up + 0.14, -2.56, -2.30, FLOOR_H, 2.95, white);
        solid_box(&mut arch_m, site, up - 0.14, up + 0.14, 0.10, 0.36, FLOOR_H, 2.95, white);
        solid_box(&mut arch_m, site, up - 0.18, up + 0.18, -2.60, -2.26, 2.86, 2.98, trim);
        solid_box(&mut arch_m, site, up - 0.18, up + 0.18, 0.06, 0.40, 2.86, 2.98, trim);
        let mut prev_p = site.point(up, 2.95, -2.42);
        for k in 1..=10 {
            let th = PI * k as f64 / 10.0;
            let cur = site.point(up, 2.95 + 1.18 * th.sin(), -1.10 - 1.32 * th.cos());
            arch_m.beam(prev_p, cur, 0.14, 0.18, white);
            prev_p = cur;
        }
    }

    // West Wing Dark Bronze Pipe Handrail along the South Mossy Volcanic Rockery (`west_wing.jpg`!)
    let rail_v = 0.16;
    metal_m.beam(
        site.point(-26.4, FLOOR_H + 0.86, rail_v),
        site.point(-9.3, FLOOR_H + 0.86, rail_v),
        0.044,
        0.044,
        bronze,
    );
    metal_m.beam(
        site.point(-26.4, FLOOR_H + 0.48, rail_v),
        site.point(-9.3, FLOOR_H + 0.48, rail_v),
        0.028,
        0.028,
        bronze,
    );
    for k in 0..=9 {
        let u = -26.3 + 16.9 * k as f64 / 9.0;
        metal_m.beam(
            site.point(u, FLOOR_H, rail_v),
            site.point(u, FLOOR_H + 0.86, rail_v),
            0.036,
            0.036,
            bronze,
        );
        // Cast-bronze bolted base flange collar anchoring each handrail stanchion to the brick floor
        let fp = site.point(u, 0.0, rail_v);
        metal_m.lathe(
            fp[0],
            fp[2],
            &[
                [0.056, site.floor + FLOOR_H],
                [0.056, site.floor + FLOOR_H + 0.016],
                [0.030, site.floor + FLOOR_H + 0.036],
            ],
            8,
            shade(bronze, 0.86),
            None,
            None,
        );
    }

    // Flush Cast-Iron Victorian Floor Drainage Grates along walkway curb edges (zero walk obstruction!)
    // Hero watering-clutter assemblies extend 0.267 m toward -v behind their anchor, so keep
    // >= 0.34 m clearance from the West Wing pool curb (`v = -2.35`), East Wing north bench
    // (`v = -2.45`), and Palm Dome outer curb (`r = 5.22`) to prevent angled plaque wall clipping.
    let clutter_spots: [(f64, f64, f64); 4] = [
        (-12.2, -2.00, site_yaw),                                    // West Wing foreground pool wall
        (-20.4, -2.00, site_yaw),                                    // West Wing mid pool wall
        (12.2, -2.12, site_yaw),                                     // East Wing north bench aisle edge
        (-3.55, 3.30, site_yaw + (3.55_f64).atan2(-3.30)),           // Palm Dome SW curb recess facing basin
    ];
    for (idx, &(cu, cv, cyaw)) in clutter_spots.iter().enumerate() {
        anchors.watering_clutter.push(PlacementAnchor {
            pos: site.point(cu, FLOOR_H, cv),
            yaw: cyaw,
            scale: [1.0, 1.0, 1.0],
            variant: idx as u32,
        });
    }
    for (idx, &(du, dv)) in [
        (-3.60_f64, 3.35),
        (3.60, 3.35),
        (-3.60, -3.55),
        (3.60, -3.55),
        (-12.2, -2.06),
        (-18.0, -2.06),
        (-23.8, -2.06),
        (12.2, -2.14),
        (18.0, -2.14),
        (23.8, -2.14),
    ]
    .iter()
    .enumerate()
    {
        // Indices 0, 4, 7 sit directly under hero watering-clutter assemblies (which carry their own floor grate).
        if (sup & SUPPRESS_WATERING_CLUTTER) != 0 && matches!(idx, 0 | 4 | 7) {
            continue;
        }
        floor_drain_grate(&mut metal_m, site, du, dv, iron);
    }

    // Victorian Wrought-Iron & Brushed-Brass Botanical Specimen Plaques tucked inside curbs
    for &(pu, pv, py, yaw) in &[
        (0.0_f64, 5.42, FLOOR_H + 0.36, 0.0),      // Palm Dome north rainforest plaque
        (-13.8, -2.52, pool_y + 0.08, 0.0),         // West Wing Victoria amazonica plaque
        (-20.4, -2.52, pool_y + 0.08, 0.0),         // West Wing Nymphaea water lily plaque
        (-15.5, 0.48, FLOOR_H + 0.24, PI),          // West Wing Highland Cloud Forest plaque
        (13.2, -2.70, FLOOR_H + 0.72, 0.0),         // East Wing Orchid Collection plaque
        (19.6, 0.50, FLOOR_H + 0.72, PI),           // East Wing Bromeliad & Fern plaque
    ] {
        botanical_plaque(&mut metal_m, site, pu, pv, py, yaw, iron, brass);
    }

    // =========================================================================
    // 4. FURNISHINGS: Vestibule Welcome Desk, East Wing Stepped Staging Benches & Cast-Iron Benches
    // =========================================================================
    // South Entry Vestibule Paneled Victorian Mahogany/Redwood Welcome Desk (east alcove)
    solid_box(&mut wood_m, site, 1.96, 2.98, 10.82, 12.58, FLOOR_H, FLOOR_H + 0.12, shade(cedar_dark, 0.82));
    solid_box(&mut wood_m, site, 1.98, 2.95, 10.85, 12.55, FLOOR_H + 0.11, FLOOR_H + 1.02, cedar_dark);
    solid_box(&mut wood_m, site, 1.90, 3.04, 10.78, 12.62, FLOOR_H + 1.00, FLOOR_H + 1.09, cedar);
    // Molded Victorian wainscot stiles & rails framing recessed front desk panels
    for vv in [10.90_f64, 11.44, 11.98, 12.50] {
        wood_m.beam(site.point(1.96, FLOOR_H + 0.14, vv), site.point(1.96, FLOOR_H + 0.98, vv), 0.055, 0.055, cedar);
    }
    for hy in [FLOOR_H + 0.18, FLOOR_H + 0.94] {
        wood_m.beam(site.point(1.96, hy, 10.86), site.point(1.96, hy, 12.54), 0.050, 0.055, cedar);
    }
    // Brushed brass gallery rail & stanchions atop welcome desk
    metal_m.beam(
        site.point(1.94, FLOOR_H + 1.19, 10.84),
        site.point(1.94, FLOOR_H + 1.19, 12.56),
        0.024,
        0.024,
        brass,
    );
    for vv in [10.90, 11.70, 12.50] {
        metal_m.beam(
            site.point(1.94, FLOOR_H + 1.08, vv),
            site.point(1.94, FLOOR_H + 1.19, vv),
            0.022,
            0.022,
            brass,
        );
    }
    // Matching Victorian Slatted Visitor Benches tucked cleanly into side alcoves (aisles 100% open!)
    for (b_idx, &(bu, bv0, bv1)) in [(-2.55_f64, 10.95, 12.45), (8.65, -4.6, -2.85), (8.65, 0.65, 2.40)]
        .iter()
        .enumerate()
    {
        let dir = if bu < 0.0 { 1.0 } else { -1.0 };
        anchors.benches.push(PlacementAnchor {
            pos: site.point(bu, FLOOR_H, (bv0 + bv1) * 0.5),
            yaw: site_yaw + dir * std::f64::consts::FRAC_PI_2,
            scale: [1.0, 1.0, 1.0],
            variant: b_idx as u32,
        });
        if (sup & SUPPRESS_VICTORIAN_BENCHES) != 0 {
            continue;
        }
        let seat_y = FLOOR_H + 0.45;
        let w = 0.48;
        // 3 slatted redwood seat planks with subtle spacing
        for s in 0..3 {
            let su = bu - w * 0.46 + (s as f64) * (w * 0.34);
            solid_box(&mut wood_m, site, su, su + w * 0.27, bv0, bv1, seat_y, seat_y + 0.048, cedar);
        }
        // 2 slatted backrest planks
        for b in 0..2 {
            let by = seat_y + 0.12 + b as f64 * 0.18;
            solid_box(
                &mut wood_m,
                site,
                bu - dir * w * 0.44 - 0.032,
                bu - dir * w * 0.44 + 0.032,
                bv0,
                bv1,
                by,
                by + 0.14,
                cedar_dark,
            );
        }
        for lv in [bv0 + 0.14, bv1 - 0.14] {
            metal_m.beam(site.point(bu - w * 0.4, FLOOR_H, lv), site.point(bu - w * 0.4, seat_y, lv), 0.045, 0.045, bench_iron);
            metal_m.beam(site.point(bu + w * 0.4, FLOOR_H, lv), site.point(bu + w * 0.4, seat_y, lv), 0.045, 0.045, bench_iron);
            metal_m.beam(
                site.point(bu - dir * w * 0.44, seat_y, lv),
                site.point(bu - dir * w * 0.44, seat_y + 0.44, lv),
                0.036,
                0.036,
                bench_iron,
            );
        }
    }

    // East Wing Stepped 3-Tier Victorian Slatted Redwood Staging Benches (BOTH north & south sides!)
    for (v_front, step_dir) in [(-2.65_f64, -1.0_f64), (0.45, 1.0)] {
        for bay in 0..3 {
            let u0 = 9.9 + bay as f64 * 5.4;
            let u1 = u0 + 4.85;
            for tier in 0..3 {
                let td = 0.88;
                let va = v_front + step_dir * (tier as f64 * 0.96);
                let vb = va + step_dir * td;
                let (v_lo, v_hi) = if va < vb { (va, vb) } else { (vb, va) };
                let shelf_y = FLOOR_H + 0.72 + tier as f64 * 0.36;
                // Individual 4-plank slatted redwood shelf top with realistic greenhouse drainage gaps
                let slats = 4usize;
                let gap = 0.028;
                let slat_w = (td - gap * (slats as f64 - 1.0)) / slats as f64;
                for sl in 0..slats {
                    let sv0 = v_lo + sl as f64 * (slat_w + gap);
                    let sv1 = sv0 + slat_w;
                    let plank_col = shade(cedar, 0.93 + 0.14 * tree_hash((bay * 10 + tier) as i64, sl as i64, 691));
                    solid_box(&mut wood_m, site, u0, u1, sv0, sv1, shelf_y - 0.042, shelf_y, plank_col);
                }
                // Longitudinal apron stringers beneath each slatted tier
                wood_m.beam(
                    site.point(u0 + 0.04, shelf_y - 0.08, v_lo + 0.08),
                    site.point(u1 - 0.04, shelf_y - 0.08, v_lo + 0.08),
                    0.055,
                    0.095,
                    cedar_dark,
                );
                wood_m.beam(
                    site.point(u0 + 0.04, shelf_y - 0.08, v_hi - 0.08),
                    site.point(u1 - 0.04, shelf_y - 0.08, v_hi - 0.08),
                    0.055,
                    0.095,
                    cedar_dark,
                );
                // Timber frame legs + lower horizontal stretcher rails for authentic greenhouse joinery
                for lu in [u0 + 0.14, (u0 + u1) * 0.5, u1 - 0.14] {
                    wood_m.beam(site.point(lu, FLOOR_H, v_lo + 0.08), site.point(lu, shelf_y - 0.04, v_lo + 0.08), 0.072, 0.072, cedar_dark);
                    wood_m.beam(site.point(lu, FLOOR_H, v_hi - 0.08), site.point(lu, shelf_y - 0.04, v_hi - 0.08), 0.072, 0.072, cedar_dark);
                    wood_m.beam(site.point(lu, FLOOR_H + 0.24, v_lo + 0.08), site.point(lu, FLOOR_H + 0.24, v_hi - 0.08), 0.048, 0.058, cedar_dark);
                }
                // Organic Varied Clay Terracotta Pots (`lm-terracotta`) + Damp Potting Soil + Saucers
                // + Feathered Ferns, Bromeliads, Multi-Spike Orchids & Anthuriums!
                let pots = 5 + ((bay + tier) % 3); // 5..7 pots per bay tier to break up grid uniformity!
                for p in 0..pots {
                    let seed = (bay * 47 + tier * 13 + p * 3) as i64 + if step_dir > 0.0 { 500 } else { 0 };
                    let frac = (p as f64 + 0.5) / pots as f64;
                    let pu = u0 + 0.36 + (u1 - u0 - 0.72) * frac
                        + (tree_hash(seed, 1, 701) - 0.5) * 0.24;
                    let pv = (v_lo + v_hi) * 0.5 + (tree_hash(seed, 2, 702) - 0.5) * 0.30;
                    // 3 distinct authentic nursery terracotta pot silhouettes:
                    // 0 = wide low azalea bowl, 1 = classic rolled-rim pot, 2 = tall slender orchid cylinder
                    let style = (seed.rem_euclid(3)) as usize;
                    let (pot_r, pot_h) = match style {
                        0 => (0.165 + 0.045 * tree_hash(seed, 3, 703), 0.145 + 0.045 * tree_hash(seed, 4, 704)),
                        1 => (0.130 + 0.042 * tree_hash(seed, 3, 703), 0.215 + 0.070 * tree_hash(seed, 4, 704)),
                        _ => (0.108 + 0.032 * tree_hash(seed, 3, 703), 0.265 + 0.075 * tree_hash(seed, 4, 704)),
                    };
                    let pot_kind = seed.rem_euclid(4) as u32;
                    let pot_scale_xz = (pot_r / 0.14).clamp(0.75, 1.28);
                    let pot_scale_y = (pot_h / 0.22).clamp(0.80, 1.25);
                    let pot_anchor = PlacementAnchor {
                        pos: site.point(pu, shelf_y, pv),
                        yaw: site_yaw + tree_hash(seed, 7, 714) * TAU,
                        scale: [pot_scale_xz, pot_scale_y, pot_scale_xz],
                        variant: pot_kind,
                    };
                    if pot_kind == 2 {
                        anchors.east_orchid_pots.push(pot_anchor);
                        if (sup & SUPPRESS_EAST_ORCHID_POTS) != 0 {
                            continue;
                        }
                    } else {
                        anchors.east_cc0_pots.push(pot_anchor);
                        if (sup & SUPPRESS_EAST_CC0_POTS) != 0 {
                            continue;
                        }
                    }
                    let wp = site.point(pu, 0.0, pv);
                    let pot_col = shade(terracotta, 0.80 + 0.36 * tree_hash(seed, 5, 705));
                    // Optional terracotta clay drip saucer under ~45% of pots
                    let has_saucer = tree_hash(seed, 11, 706) > 0.55;
                    let pot_y0 = shelf_y + if has_saucer { 0.016 } else { 0.0 };
                    if has_saucer {
                        pot_m.lathe(
                            wp[0],
                            wp[2],
                            &[
                                [pot_r * 0.92, site.floor + shelf_y],
                                [pot_r * 1.12, site.floor + shelf_y + 0.032],
                                [pot_r * 1.04, site.floor + shelf_y + 0.034],
                                [pot_r * 0.84, site.floor + shelf_y + 0.014],
                            ],
                            12,
                            shade(pot_col, 0.90),
                            None,
                            None,
                        );
                    }
                    // Smooth 12-sided clay terracotta pot profile with rolled rim collar & hollow inner lip
                    pot_m.lathe(
                        wp[0],
                        wp[2],
                        &[
                            [pot_r * 0.66, site.floor + pot_y0],
                            [pot_r * 0.95, site.floor + pot_y0 + pot_h * 0.78],
                            [pot_r * 1.11, site.floor + pot_y0 + pot_h * 0.83],
                            [pot_r * 1.11, site.floor + pot_y0 + pot_h],
                            [pot_r * 0.94, site.floor + pot_y0 + pot_h],
                            [pot_r * 0.88, site.floor + pot_y0 + pot_h - 0.030],
                        ],
                        12,
                        pot_col,
                        None,
                        None,
                    );
                    // Recessed dark damp potting soil disc nestled cleanly inside every terracotta pot rim!
                    let soil_y = pot_y0 + pot_h - 0.022;
                    let soil_c = site.point(pu, soil_y, pv);
                    let soil_r = pot_r * 0.89;
                    let soil_col = shade(loam, 0.85 + 0.25 * tree_hash(seed, 12, 707));
                    for k in 0..8 {
                        let a0 = TAU * k as f64 / 8.0;
                        let a1 = TAU * (k + 1) as f64 / 8.0;
                        inside.tri(
                            soil_c,
                            site.point(pu + soil_r * a1.cos(), soil_y, pv + soil_r * a1.sin()),
                            site.point(pu + soil_r * a0.cos(), soil_y, pv + soil_r * a0.sin()),
                            soil_col,
                        );
                    }
                    // Occasional small slanted brass botanical label stake tucked into pot soil
                    if p % 3 == 1 && tier < 2 {
                        let lx = pu + pot_r * 0.46;
                        metal_m.beam(
                            site.point(lx, soil_y, pv),
                            site.point(lx + 0.02, soil_y + 0.14, pv),
                            0.012,
                            0.004,
                            brass,
                        );
                    }
                    let top_y = soil_y + 0.015;
                    let pot_bound = |q: [f64; 3]| {
                        let max_y = barrel_vault_y(q[2] + 1.1, 5.5, 2.7, 4.8, 0.50);
                        [q[0].clamp(8.4, 26.8), q[1].clamp(shelf_y, max_y), q[2].clamp(-6.1, 4.0)]
                    };
                    match seed.rem_euclid(4) {
                        // Delicate lacy cascading Boston / Maidenhair fern pot
                        0 => {
                            for k in 0..8 {
                                let a = TAU * (k as f64 / 8.0 + 0.14 * tree_hash(seed, k, 710));
                                let len = 0.34 + 0.26 * tree_hash(seed, k, 711);
                                let leaf_col = shade(srgb_hex(0x3f732e), 0.80 + 0.38 * tree_hash(seed, k, 712));
                                pinnate_frond(
                                    inside,
                                    site,
                                    [pu, top_y, pv],
                                    a,
                                    len,
                                    0.92,
                                    0.11,
                                    8,
                                    leaf_col,
                                    &pot_bound,
                                );
                            }
                        }
                        // Spiky Bromeliad rosette w/ vivid coral/crimson/tangerine bract
                        1 => {
                            let bcol = match (seed / 4).rem_euclid(3) {
                                0 => srgb_hex(0xd43542),
                                1 => srgb_hex(0xe87b35),
                                _ => srgb_hex(0xd94b82),
                            };
                            bromeliad_rosette(inside, site, [pu, top_y, pv], 0.88 + 0.28 * tree_hash(seed, 6, 713), srgb_hex(0x35642a), bcol, seed);
                        }
                        // Broad foliage + graceful arching Orchid flower spray (sometimes twin-spike!)
                        2 => {
                            for k in 0..5 {
                                let a = TAU * (k as f64 / 5.0 + 0.12 * tree_hash(seed, k, 710));
                                broad_leaf(
                                    inside,
                                    site,
                                    [pu, top_y, pv],
                                    a,
                                    0.26 + 0.16 * tree_hash(seed, k, 711),
                                    0.85,
                                    0.075,
                                    shade(srgb_hex(0x285626), 0.84 + 0.30 * tree_hash(seed, k, 712)),
                                    &pot_bound,
                                );
                            }
                            let bloom_col = match (seed / 4).rem_euclid(4) {
                                0 => srgb_hex(0xde6ba0), // pastel rose orchid
                                1 => srgb_hex(0xf6f0e6), // ivory phalaenopsis
                                2 => srgb_hex(0xc93a6e), // magenta cattleya
                                _ => srgb_hex(0xf0be3e), // golden oncidium
                            };
                            let spray_a = tree_hash(seed, 7, 714) * TAU;
                            orchid_spray(
                                inside,
                                site,
                                [pu, top_y, pv],
                                spray_a,
                                0.42 + 0.18 * tree_hash(seed, 8, 715),
                                bloom_col,
                            );
                            if seed % 2 == 0 {
                                orchid_spray(
                                    inside,
                                    site,
                                    [pu, top_y, pv],
                                    spray_a + 2.35,
                                    0.34 + 0.14 * tree_hash(seed, 9, 716),
                                    bloom_col,
                                );
                            }
                        }
                        // Glossy variegated Anthurium / Calathea with vibrant crimson/coral spathe blooms
                        _ => {
                            for k in 0..6 {
                                let a = TAU * (k as f64 / 6.0 + 0.14 * tree_hash(seed, k, 720));
                                let lcol = shade(
                                    if k % 2 == 0 { srgb_hex(0x224c25) } else { srgb_hex(0x437831) },
                                    0.84 + 0.30 * tree_hash(seed, k, 721),
                                );
                                broad_leaf(
                                    inside,
                                    site,
                                    [pu, top_y, pv],
                                    a,
                                    0.32 + 0.18 * tree_hash(seed, k, 722),
                                    0.98,
                                    0.105,
                                    lcol,
                                    &pot_bound,
                                );
                            }
                            let spathe = if seed % 2 == 0 { srgb_hex(0xc92c34) } else { srgb_hex(0xdf6478) };
                            for sp in 0..2 {
                                let sa = tree_hash(seed, sp + 15, 723) * TAU;
                                let sh = 0.28 + 0.12 * tree_hash(seed, sp + 18, 724);
                                let bx = pu + sa.cos() * 0.08;
                                let bz = pv + sa.sin() * 0.08;
                                inside.beam(site.point(pu, top_y, pv), site.point(bx, top_y + sh, bz), 0.008, 0.008, srgb_hex(0x3a6128));
                                water_blossom(inside, site, [bx, top_y + sh, bz], 0.068, spathe, srgb_hex(0xf2d26b));
                            }
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // 5. WATER LILIES (Central Basin & Giant Victoria amazonica West Wing Pool)
    // =========================================================================
    // Central Octagonal Basin: 18 lush water-lily pads & 8 double-tier blooming pink/ivory lilies
    let basin_water_y = FLOOR_H + 0.352;
    for i in 0..18 {
        let a = TAU * (i as f64 / 18.0 + 0.09 * tree_hash(i, 0, 801));
        let r = 0.28 + 1.15 * tree_hash(i, 1, 802);
        let u = r * a.cos();
        let v = r * a.sin();
        let pr = 0.14 + 0.14 * tree_hash(i, 2, 803);
        let pad_col = shade(
            if i % 2 == 0 { srgb_hex(0x3a6c27) } else { srgb_hex(0x4f8331) },
            0.84 + 0.28 * tree_hash(i, 3, 804),
        );
        anchors.basin_pads.push(PlacementAnchor {
            pos: site.point(u, basin_water_y, v),
            yaw: site_yaw + a + 1.1,
            scale: [pr * 2.0, 0.44, pr * 2.0],
            variant: i as u32,
        });
        if (sup & SUPPRESS_BASIN_PADS) == 0 {
            lily_pad(inside, site, u, v, basin_water_y, pr, 0.0, a + 1.1, pad_col, pad_col);
        }
        if i % 2 == 0 && i < 14 {
            let bcol = if i % 4 == 0 { srgb_hex(0xf3eef0) } else { srgb_hex(0xea9bb5) };
            anchors.lily_flowers.push(PlacementAnchor {
                pos: site.point(u, basin_water_y + 0.008, v),
                yaw: site_yaw + a,
                scale: [0.85, 0.85, 0.85],
                variant: (i / 2) as u32,
            });
            if (sup & SUPPRESS_LILY_FLOWERS) == 0 {
                water_blossom(inside, site, [u, basin_water_y + 0.01, v], 0.095, bcol, srgb_hex(0xf2c849));
            }
        }
    }

    // West Wing Aquatic Pool: 15 Iconic Giant Victoria amazonica platters (0.68..1.38 m diameter
    // with radial venation ribs, deep crimson-bronze outer rim walls & drainage notches!)
    // + 30 smaller Nymphaea water-lily pads + 16 double-tier tropical water blooms!
    let pool_water_y = FLOOR_H + 0.612;
    for i in 0..15 {
        let col_idx = i % 7;
        let row_idx = i / 7;
        let u = if i == 14 {
            -18.2 + (tree_hash(i, 0, 821) - 0.5) * 1.4
        } else {
            -11.2 - col_idx as f64 * 2.18 + (tree_hash(i, 0, 821) - 0.5) * 0.78
        };
        let v = if i == 14 {
            -4.15
        } else {
            -3.32 - row_idx as f64 * 1.48 + (tree_hash(i, 1, 822) - 0.5) * 0.46
        };
        let radius = 0.34 + 0.33 * tree_hash(i, 2, 823);
        let rim_h = (0.068 + 0.036 * (radius / 0.65)).clamp(0.065, 0.104);
        let notch_ang = tree_hash(i, 5, 826) * TAU;
        anchors.west_victoria_pads.push(PlacementAnchor {
            pos: site.point(u, pool_water_y, v),
            yaw: site_yaw + notch_ang,
            scale: [radius * 2.0, rim_h / 0.10, radius * 2.0],
            variant: i as u32,
        });
        if (sup & SUPPRESS_VICTORIA_PADS) == 0 {
            let pad_col = shade(srgb_hex(0x4b802b), 0.84 + 0.28 * tree_hash(i, 3, 824));
            // Authentic Victoria amazonica deep crimson-bronze upturned outer wall
            let rim_outer_col = shade(srgb_hex(0x632428), 0.86 + 0.28 * tree_hash(i, 4, 825));
            lily_pad(inside, site, u, v, pool_water_y, radius, rim_h, notch_ang, pad_col, rim_outer_col);
        }
    }
    for i in 0..30 {
        let u = -25.4 + 15.0 * tree_hash(i, 0, 831);
        let v = -5.35 + 2.45 * tree_hash(i, 1, 832);
        let radius = 0.12 + 0.13 * tree_hash(i, 2, 833);
        let pad_col = shade(srgb_hex(0x376625), 0.80 + 0.36 * tree_hash(i, 3, 834));
        let ang = tree_hash(i, 4, 835) * TAU;
        lily_pad(inside, site, u, v, pool_water_y, radius, 0.0, ang, pad_col, pad_col);
        if i % 2 == 0 {
            let bcol = match (i / 2) % 3 {
                0 => srgb_hex(0xe980a8),
                1 => srgb_hex(0xf6f0ea),
                _ => srgb_hex(0xf2b5ce),
            };
            let fscale = 0.95 + 0.25 * tree_hash(i, 2, 833);
            anchors.lily_flowers.push(PlacementAnchor {
                pos: site.point(u, pool_water_y + 0.010, v),
                yaw: site_yaw + ang,
                scale: [fscale, fscale, fscale],
                variant: ((i / 2) % 3) as u32,
            });
            if (sup & SUPPRESS_LILY_FLOWERS) == 0 {
                water_blossom(inside, site, [u, pool_water_y + 0.015, v], 0.105, bcol, srgb_hex(0xf4cf4e));
            }
        }
    }

    // =========================================================================
    // 6. WEST WING CLOUD-FOREST MOSSY VOLCANIC ROCKERY & HIGHLAND ORCHIDS
    // =========================================================================
    let west_rock_bound = |p: [f64; 3]| {
        let u = p[0].clamp(-26.8, -9.0);
        let v = p[2].clamp(0.32, 4.10);
        let max_y = barrel_vault_y(v + 1.1, 5.5, 2.7, 4.8, 0.48);
        [u, p[1].clamp(FLOOR_H + 0.1, max_y), v]
    };
    // Sculpted multi-strata craggy volcanic basalt rockery outcrops (`lm-basalt-rockery`!) draped
    // with dense cascading emerald cloud-forest ferns, glossy philodendrons, bromeliads & highland orchids.
    for i in 0..56 {
        let u = -26.2 + 16.8 * tree_hash(i, 0, 851);
        let depth = tree_hash(i, 1, 852); // 0 = low ledges near bronze rail, 1 = terraced cliffs against south glass
        let v = 0.54 + depth * 3.16;
        let rx = 0.30 + 0.38 * tree_hash(i, 2, 853);
        let rz = 0.26 + 0.32 * tree_hash(i, 3, 854);
        let rh = 0.28 + depth * 1.05 + 0.28 * tree_hash(i, 4, 855);
        // Natural weathered volcanic basalt charcoal-umber-slate variation (shaded by `lm-basalt-rockery`)
        let rock_base = match i % 3 {
            0 => srgb_hex(0x3a3733),
            1 => srgb_hex(0x47433c),
            _ => srgb_hex(0x2f2e2b),
        };
        let rock_col = shade(rock_base, 0.84 + 0.32 * tree_hash(i, 5, 856));
        let front_rock = depth < 0.36 && i % 2 == 0;
        if front_rock {
            anchors.west_boulders.push(PlacementAnchor {
                pos: site.point(u, FLOOR_H + 0.18, v),
                yaw: site_yaw + tree_hash(i, 5, 856) * TAU,
                scale: [rx * 2.0, rh, rz * 2.0],
                variant: i as u32,
            });
        }
        if !(front_rock && (sup & SUPPRESS_WEST_ROCKERY_FRONT) != 0) {
            basalt_boulder(&mut rock_m, site, u, v, FLOOR_H + 0.10, rx, rz, rh, rock_col, i * 19 + 7);
            // Secondary interlocking craggy lava outcrop shelf beside the main boulder for natural geology
            if i % 2 == 0 {
                let off_u = (tree_hash(i, 7, 858) - 0.5) * 0.52;
                let off_v = (tree_hash(i, 8, 859) - 0.5) * 0.38;
                basalt_boulder(
                    &mut rock_m,
                    site,
                    (u + off_u).clamp(-26.3, -9.2),
                    (v + off_v).clamp(0.46, 3.85),
                    FLOOR_H + 0.10,
                    rx * 0.72,
                    rz * 0.68,
                    rh * 0.62,
                    shade(srgb_hex(0x33312d), 0.86 + 0.28 * tree_hash(i, 9, 859)),
                    i * 23 + 31,
                );
            }
        }
        // Dense cascading cloud-forest ferns, glossy broad leaves, bromeliads & highland orchids
        // spilling organically over the volcanic basalt ledges!
        let top_y = FLOOR_H + 0.12 + rh * 0.84;
        let front_fern = depth < 0.62 && i % 3 == 0;
        if front_fern {
            let fs = 0.72 + 0.38 * tree_hash(i, 2, 861);
            anchors.west_ferns.push(PlacementAnchor {
                pos: site.point(u, top_y - 0.06, v - 0.06),
                yaw: site_yaw + tree_hash(i, 0, 860) * TAU,
                scale: [fs, fs, fs],
                variant: i as u32,
            });
        }
        if !(front_fern && (sup & SUPPRESS_WEST_FERNS) != 0) {
            for k in 0..8 {
                let a = TAU * (k as f64 / 8.0 + 0.14 * tree_hash(i, k, 860));
                let len = 0.44 + 0.44 * tree_hash(i, k, 861);
                let fcol = shade(
                    match (i + k) % 3 {
                        0 => srgb_hex(0x3a6f2a),
                        1 => srgb_hex(0x4c8231),
                        _ => srgb_hex(0x2b5825),
                    },
                    0.78 + 0.40 * tree_hash(i, k, 862),
                );
                pinnate_frond(
                    inside,
                    site,
                    [u, top_y, v - 0.08],
                    a,
                    len,
                    0.96,
                    0.14,
                    8,
                    fcol,
                    &west_rock_bound,
                );
            }
        }
        if i % 2 == 1 {
            for k in 0..5 {
                let a = TAU * (k as f64 / 5.0 + 0.16 * tree_hash(i, k, 865));
                let lcol = shade(srgb_hex(0x245224), 0.80 + 0.38 * tree_hash(i, k, 866));
                broad_leaf(
                    inside,
                    site,
                    [u, top_y - 0.08, v - 0.10],
                    a,
                    0.46 + 0.34 * tree_hash(i, k, 867),
                    0.92,
                    0.13 + 0.06 * tree_hash(i, k, 868),
                    lcol,
                    &west_rock_bound,
                );
            }
        }
        if i % 3 == 1 {
            let bcol = if i % 6 == 1 { srgb_hex(0xd6485c) } else { srgb_hex(0xe88a42) };
            bromeliad_rosette(inside, site, [u, top_y, v - 0.12], 0.90 + 0.24 * depth, srgb_hex(0x35642a), bcol, i);
        }
        if i % 3 == 0 {
            let ocol = match (i / 3) % 3 {
                0 => srgb_hex(0xea9fc6),
                1 => srgb_hex(0xf6f1e8),
                _ => srgb_hex(0xd86da4),
            };
            orchid_spray(inside, site, [u, top_y + 0.04, v - 0.12], -1.4 + tree_hash(i, 9, 864) * 2.2, 0.46 + 0.22 * depth, ocol);
        }
    }
    // Lush north-wall fern & palm jungle behind the West Wing Aquatic Pool (`v = -6.10`, screening outer walls!)
    let west_north_bound = |p: [f64; 3]| {
        let u = p[0].clamp(-26.8, -9.2);
        let v = p[2].clamp(-6.40, -5.68);
        let max_y = barrel_vault_y(v + 1.1, 5.5, 2.7, 4.8, 0.42);
        [u, p[1].clamp(FLOOR_H + 0.2, max_y), v]
    };
    for i in 0..24 {
        let u = -26.0 + 16.4 * (i as f64 / 23.0);
        let h = FLOOR_H + 0.70 + 1.35 * tree_hash(i, 0, 871);
        for k in 0..7 {
            let a = TAU * (k as f64 / 7.0 + 0.12 * tree_hash(i, k, 872));
            let fcol = shade(if k % 2 == 0 { srgb_hex(0x2e5e28) } else { srgb_hex(0x44772f) }, 0.78 + 0.42 * tree_hash(i, k, 873));
            pinnate_frond(inside, site, [u, h, -6.08], a, 0.78 + 0.32 * tree_hash(i, k, 874), 1.05, 0.19, 9, fcol, &west_north_bound);
        }
    }

    // =========================================================================
    // 7. LUSH FEATHERED PALMS, TREE FERNS & MONSTERAS IN DOME BEDS, VESTIBULE & PAVILIONS
    // =========================================================================
    let dome_foliage_bound = |p: [f64; 3]| {
        let q = clamp_to_dome(p, 0.72);
        let r = q[0].hypot(q[2]);
        if q[1] < FLOOR_H + 2.55 && r < 5.05 && r > 1e-4 {
            let s = 5.05 / r;
            [q[0] * s, q[1], q[2] * s]
        } else {
            q
        }
    };
    // 18 Hero Multi-Tier Feathered Palm Dome Palms (dense towering canopy screening the north glass
    // wall & framing the soaring dome just like `palm_dome_v2.jpg`, strictly outside the brick walk!).
    let dome_palm_specs: [(f64, f64, f64); 18] = [
        // Tall soaring upper palms
        (0.65, 6.4, 9.6),
        (1.18, 6.6, 8.2),
        (2.22, 6.3, 10.4),
        (2.58, 6.5, 8.8),
        (2.88, 6.2, 11.1),
        (3.24, 6.3, 10.6),
        (3.56, 6.6, 8.5),
        (3.96, 6.4, 9.8),
        (5.05, 6.5, 8.6),
        (5.58, 6.4, 9.4),
        // Mid-tier lush palms & tree ferns filling the north / NW / NE rainforest screen
        (2.15, 5.9, 4.4),
        (2.48, 6.8, 5.6),
        (2.78, 5.8, 3.8),
        (3.04, 6.9, 5.2),
        (3.38, 5.9, 4.2),
        (3.72, 6.8, 5.5),
        (4.08, 6.0, 4.5),
        (0.95, 6.1, 4.6),
    ];
    for (idx, &(ang, rad, h)) in dome_palm_specs.iter().enumerate() {
        let i = idx as i64;
        let tall = h > 6.5;
        let u0 = rad * ang.sin();
        let v0 = rad * ang.cos();
        let inward = if tall { 0.30 } else { 0.12 };
        let crown_l = clamp_to_dome([u0 * (1.0 - inward), h, v0 * (1.0 - inward)], 0.85);
        let trunk_col = shade(srgb_hex(0x4c4232), 0.80 + 0.35 * tree_hash(i, 3, 905));
        ringed_palm_trunk(
            inside,
            site,
            [u0, FLOOR_H + 0.25, v0],
            crown_l,
            if tall { 0.17 } else { 0.12 },
            if tall { 0.10 } else { 0.08 },
            trunk_col,
        );
        let fronds = if tall { 13 } else { 11 };
        for k in 0..fronds {
            let a = TAU * (k as f64 / fronds as f64 + 0.10 * tree_hash(i, k, 910));
            let len = if tall { 2.25 + 1.05 * tree_hash(i, k, 911) } else { 1.65 + 0.85 * tree_hash(i, k, 911) };
            let arch = 0.72 + 0.48 * tree_hash(i, k, 912);
            let col = shade(
                match k % 3 {
                    0 => srgb_hex(0x497b30),
                    1 => srgb_hex(0x326029),
                    _ => srgb_hex(0x254b24),
                },
                0.78 + 0.44 * tree_hash(i, k, 913),
            );
            pinnate_frond(
                inside,
                site,
                crown_l,
                a,
                len,
                arch,
                if tall { 0.44 } else { 0.34 },
                if tall { 13 } else { 11 },
                col,
                &dome_foliage_bound,
            );
        }
    }

    // Lush foreground Monstera / Philodendron, Tree Ferns & colorful Bromeliads ringing all Dome curbs
    // (dense multi-tier rainforest wall along the north glass screening exterior back-of-house walls,
    // plus broad glossy leaves spilling over foreground curbs!).
    for i in 0..84 {
        let arc_idx = i % 5;
        let (a0, a1) = match arc_idx {
            0 => (0.36, 1.44),           // SE foreground right
            1 | 2 | 3 => (2.02, 4.26),   // Triple density along North / NW / NE rainforest screen!
            _ => (4.84, 5.92),           // SW foreground left
        };
        let ang = a0 + (a1 - a0) * tree_hash(i, 0, 921);
        let rad = 5.56 + 2.25 * tree_hash(i, 1, 922);
        let u = rad * ang.sin();
        let v = rad * ang.cos();
        let is_north = matches!(arc_idx, 1 | 2 | 3);
        let h = if is_north {
            FLOOR_H + 0.55 + 3.45 * tree_hash(i, 2, 923)
        } else {
            FLOOR_H + 0.55 + 1.55 * tree_hash(i, 2, 923)
        };
        let root = [u, h, v];
        if i % 2 == 0 {
            // Broad glossy Monstera / Philodendron / Banana-leaf clump
            for k in 0..8 {
                let a = TAU * (k as f64 / 8.0 + 0.14 * tree_hash(i, k, 924));
                let len = if is_north { 1.05 + 0.85 * tree_hash(i, k, 925) } else { 0.72 + 0.65 * tree_hash(i, k, 925) };
                let col = shade(
                    match (i + k) % 3 {
                        0 => srgb_hex(0x244e24),
                        1 => srgb_hex(0x3a6c2c),
                        _ => srgb_hex(0x4d7f32),
                    },
                    0.78 + 0.42 * tree_hash(i, k, 926),
                );
                broad_leaf(inside, site, root, a, len, 1.02, 0.22 + 0.11 * tree_hash(i, k, 927), col, &dome_foliage_bound);
            }
        } else {
            // Feathered tropical tree fern clump
            for k in 0..8 {
                let a = TAU * (k as f64 / 8.0 + 0.14 * tree_hash(i, k, 924));
                let len = if is_north { 1.15 + 0.85 * tree_hash(i, k, 925) } else { 0.85 + 0.75 * tree_hash(i, k, 925) };
                let col = shade(srgb_hex(0x3e712c), 0.78 + 0.42 * tree_hash(i, k, 926));
                pinnate_frond(inside, site, root, a, len, 0.96, 0.26, 10, col, &dome_foliage_bound);
            }
        }
        if i % 4 == 0 && rad < 6.4 {
            let bcol = if i % 8 == 0 { srgb_hex(0xd63c52) } else { srgb_hex(0xe28ab8) };
            bromeliad_rosette(inside, site, [u * 0.94, FLOOR_H + 0.42, v * 0.94], 1.15, srgb_hex(0x36662a), bcol, i);
        }
        if i % 5 == 0 && rad < 6.4 {
            orchid_spray(inside, site, [u * 0.95, FLOOR_H + 0.46, v * 0.95], ang + PI, 0.55, srgb_hex(0xeb9ac2));
        }
    }

    // Symmetrical Lush Vestibule Entry Planters (feathered parlor palms, monsteras & bromeliads!)
    for i in 0..16 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let front = (i / 2) % 2 == 0;
        let u = side * (2.10 + 1.05 * tree_hash(i, 0, 941));
        let v = if front {
            13.2 + 1.35 * tree_hash(i, 1, 942)
        } else {
            8.45 + 1.65 * tree_hash(i, 1, 943)
        };
        let h = FLOOR_H + 0.60 + 1.25 * tree_hash(i, 2, 944);
        let porch_side_bound = |p: [f64; 3]| {
            let u_cl = if side < 0.0 {
                p[0].clamp(-3.32, -1.78)
            } else {
                p[0].clamp(1.78, 3.32)
            };
            [u_cl, p[1].clamp(FLOOR_H + 0.3, 3.05), p[2].clamp(8.15, 14.78)]
        };
        let root = porch_side_bound([u, h, v]);
        if i % 4 == 0 {
            anchors.vestibule_planters.push(PlacementAnchor {
                pos: site.point(root[0], FLOOR_H + 0.38, root[2]),
                yaw: site_yaw + tree_hash(i, 0, 945) * TAU,
                scale: [1.0, 1.0, 1.0],
                variant: (i / 4) as u32,
            });
            if (sup & SUPPRESS_VESTIBULE_PLANTERS) != 0 {
                continue;
            }
        }
        ringed_palm_trunk(inside, site, [root[0], FLOOR_H + 0.32, root[2]], root, 0.055, 0.038, srgb_hex(0x4a4332));
        for k in 0..7 {
            let a = TAU * (k as f64 / 7.0 + 0.12 * tree_hash(i, k, 945));
            let col = shade(
                if k % 2 == 0 { srgb_hex(0x326029) } else { srgb_hex(0x477a30) },
                0.80 + 0.38 * tree_hash(i, k, 946),
            );
            pinnate_frond(inside, site, root, a, 0.72 + 0.52 * tree_hash(i, k, 947), 1.02, 0.18, 9, col, &porch_side_bound);
        }
        if i % 2 == 0 {
            bromeliad_rosette(inside, site, [root[0] - side * 0.20, FLOOR_H + 0.42, root[2]], 0.95, srgb_hex(0x35642a), srgb_hex(0xd84664), i + 200);
        }
    }

    // West & East End Pavilions: Lush Feathered Specimen Palms, Ferns & Tropical Blooms
    for sign in [-1.0_f64, 1.0] {
        let pav_bound = |p: [f64; 3]| {
            let (u_min, u_max) = if sign < 0.0 { (-36.6, -27.4) } else { (27.4, 36.6) };
            let u = p[0].clamp(u_min, u_max);
            let v = p[2].clamp(-6.8, 11.4);
            let max_y = barrel_vault_y(u - sign * 32.0, 5.35, 3.1, 5.30, 0.55);
            [u, p[1].clamp(FLOOR_H + 0.2, max_y), v]
        };
        for i in 0..34 {
            let salt = if sign < 0.0 { 960 } else { 980 };
            let (u, v) = match i % 3 {
                0 => (sign * (28.0 + 7.8 * tree_hash(i, 0, salt)), 4.9 + 5.9 * tree_hash(i, 1, salt + 1)),
                1 => (sign * (28.0 + 7.8 * tree_hash(i, 0, salt + 2)), -6.5 + 3.4 * tree_hash(i, 1, salt + 3)),
                _ => (sign * (34.6 + 1.6 * tree_hash(i, 0, salt + 4)), -2.6 + 7.2 * tree_hash(i, 1, salt + 5)),
            };
            let h = FLOOR_H + 0.95 + 2.6 * tree_hash(i, 2, salt + 6);
            let root = pav_bound([u, h, v]);
            ringed_palm_trunk(inside, site, [root[0], FLOOR_H + 0.28, root[2]], root, 0.085, 0.055, srgb_hex(0x4b4232));
            for k in 0..8 {
                let a = TAU * (k as f64 / 8.0 + 0.12 * tree_hash(i, k, salt + 7));
                let col = shade(
                    match (i + k) % 3 {
                        0 => srgb_hex(0x285226),
                        1 => srgb_hex(0x3e6f2d),
                        _ => srgb_hex(0x548735),
                    },
                    0.78 + 0.42 * tree_hash(i, k, salt + 8),
                );
                pinnate_frond(inside, site, root, a, 0.95 + 1.05 * tree_hash(i, k, salt + 9), 1.05, 0.24, 10, col, &pav_bound);
            }
            if i % 4 == 0 {
                let bcol = if sign < 0.0 { srgb_hex(0xe895bd) } else { srgb_hex(0xe85a3c) };
                orchid_spray(inside, site, [root[0], FLOOR_H + 0.55, root[2]], tree_hash(i, 10, salt) * TAU, 0.65, bcol);
            }
        }
    }

    // Curated Palm Dome foreground planter bed accents behind outer stone curbs (strictly clear of circular brick walk!)
    for (idx, &ang) in [0.58_f64, 1.04, 2.36, 2.86, 3.40, 3.90, 5.14, 5.66].iter().enumerate() {
        let r = 5.76;
        anchors.dome_planter_accents.push(PlacementAnchor {
            pos: site.point(r * ang.sin(), FLOOR_H + 0.35, r * ang.cos()),
            yaw: site_yaw + ang + PI,
            scale: [1.0, 1.0, 1.0],
            variant: idx as u32,
        });
    }
    park_aaa::record_conservatory_anchors(anchors);

    let interior_floor_y = site.floor + FLOOR_H;
    vec![
        Structure {
            name: floor_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: conservatory_precast(0.55, -5.0, site.floor),
            mesh: floor_m.freeze(),
        },
        Structure {
            name: water_m.name.clone(),
            cast: false,
            footway: false,
            kit: None,
            material: conservatory_precast(0.03, -6.0, site.floor),
            mesh: water_m.freeze(),
        },
        Structure {
            name: stone_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: landmark_surface(0.84, 0.0, "lm-carved-limestone", interior_floor_y, None),
            mesh: stone_m.freeze(),
        },
        Structure {
            name: arch_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: landmark_surface(0.42, 0.0, "lm-victorian-woodwork", site.floor, Some(true)),
            mesh: arch_m.freeze(),
        },
        Structure {
            name: metal_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: landmark_surface(0.36, 0.78, "lm-forged-iron", interior_floor_y, None),
            mesh: metal_m.freeze(),
        },
        Structure {
            name: wood_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: landmark_surface(0.62, 0.0, "lm-redwood-bench", interior_floor_y, None),
            mesh: wood_m.freeze(),
        },
        Structure {
            name: pot_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: landmark_surface(0.78, 0.0, "lm-terracotta", interior_floor_y, None),
            mesh: pot_m.freeze(),
        },
        Structure {
            name: rock_m.name.clone(),
            cast: true,
            footway: false,
            kit: None,
            material: landmark_surface(0.86, 0.0, "lm-basalt-rockery", interior_floor_y, None),
            mesh: rock_m.freeze(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use crate::conservatory::{build, interior_cameras, interior_collision};

    fn test_ring() -> [[f64; 2]; 8] {
        [
            [-36.5, -6.0],
            [36.5, -6.0],
            [36.5, 11.5],
            [4.0, 11.5],
            [4.0, 16.0],
            [-4.0, 16.0],
            [-4.0, 11.5],
            [-36.5, 11.5],
        ]
    }

    /// 2D segment-segment intersection test on horizontal XZ plane to verify open walkable routes.
    fn segments_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
        let cross = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| {
            (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
        };
        let d1 = cross(a, b, c);
        let d2 = cross(a, b, d);
        let d3 = cross(c, d, a);
        let d4 = cross(c, d, b);
        (d1 > 0.0 && d2 < 0.0 || d1 < 0.0 && d2 > 0.0)
            && (d3 > 0.0 && d4 < 0.0 || d3 < 0.0 && d4 > 0.0)
    }

    fn point_seg_dist_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
        let dx = b[0] - a[0];
        let dz = b[1] - a[1];
        let l2 = dx * dx + dz * dz;
        if l2 < 1e-12 {
            return (p[0] - a[0]).hypot(p[1] - a[1]);
        }
        let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
        (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dz))
    }

    #[test]
    fn conservatory_interior_routes_are_unobstructed_and_cameras_lie_inside() {
        let ring = test_ring();
        let floor = |_: f64, _: f64| 72.0;
        let col = interior_collision(&ring, &floor);
        let cams = interior_cameras(&ring, &floor);
        let parts = build(&ring, &floor);

        // Verify all 13 exterior + dedicated Phase 5 walkable interior structures are emitted.
        for expected in [
            "conservatory:stone-plinth",
            "conservatory:wood-sash",
            "conservatory:collection",
            "conservatory:roof-glazing",
            "conservatory:clear-glazing",
            "conservatory:interior-floor",
            "conservatory:interior-water",
            "conservatory:interior-stone",
            "conservatory:interior-arch",
            "conservatory:interior-metal",
            "conservatory:interior-wood",
            "conservatory:interior-terracotta",
            "conservatory:interior-rockery",
        ] {
            assert!(
                parts.iter().any(|s| s.name == expected && !s.mesh.is_empty()),
                "missing or empty structure {expected}"
            );
        }

        // Glazing must not cast opaque shadows so sunlight streams across the interior brick & pools.
        let roof = parts.iter().find(|s| s.name == "conservatory:roof-glazing").unwrap();
        let clear = parts.iter().find(|s| s.name == "conservatory:clear-glazing").unwrap();
        assert!(!roof.cast && !clear.cast);

        // Volcanic rockery boulders must have outward/upward normals (no inverted shells!).
        let rockery = parts.iter().find(|s| s.name == "conservatory:interior-rockery").unwrap();
        let rock_mean_ny: f64 = rockery
            .mesh
            .normals
            .chunks_exact(3)
            .map(|n| f64::from(n[1]))
            .sum::<f64>()
            / (rockery.mesh.normals.len() / 3).max(1) as f64;
        assert!(
            rock_mean_ny > 0.25,
            "expected outward/upward basalt rockery normals, got mean ny={rock_mean_ny:.3}"
        );

        // Every walkable triangle must face upward (`ny > 0`) and support the walkthrough height.
        assert!(!col.walk.is_empty() && !col.barrier.is_empty());
        for tri in &col.walk {
            let e1 = [tri[1][0] - tri[0][0], tri[1][1] - tri[0][1], tri[1][2] - tri[0][2]];
            let e2 = [tri[2][0] - tri[0][0], tri[2][1] - tri[0][1], tri[2][2] - tri[0][2]];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            assert!(ny > 0.0, "walkable triangle not upward-wound: {tri:?}");
        }

        // Verify straight-line walkthrough legs from outside -> Vestibule -> Palm Dome -> West & East
        // Wings do not intersect ANY vertical barrier triangle and maintain >= 0.42 m capsule clearance.
        let legs = [
            ("outside->vestibule", col.entry_outside, col.entry_vestibule),
            ("vestibule->dome_south", col.entry_vestibule, col.palm_dome_south),
            ("dome_south->dome_west", col.palm_dome_south, col.palm_dome_west),
            ("dome_west->west_wing", col.palm_dome_west, col.west_wing),
            ("dome_south->dome_east", col.palm_dome_south, col.palm_dome_east),
            ("dome_east->east_wing", col.palm_dome_east, col.east_wing),
        ];
        for (label, a, b) in legs {
            let a2 = [a[0], a[2]];
            let b2 = [b[0], b[2]];
            for tri in &col.barrier {
                // Only check barriers overlapping standing player capsule height `[floor_y + 0.15, floor_y + 1.80]`.
                let min_y = tri[0][1].min(tri[1][1]).min(tri[2][1]);
                let max_y = tri[0][1].max(tri[1][1]).max(tri[2][1]);
                if max_y < col.floor_y + 0.15 || min_y > col.floor_y + 1.80 {
                    continue;
                }
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    let c2 = [tri[i][0], tri[i][2]];
                    let d2 = [tri[j][0], tri[j][2]];
                    if (c2[0] - d2[0]).hypot(c2[1] - d2[1]) < 1e-4 {
                        continue;
                    }
                    assert!(
                        !segments_intersect_2d(a2, b2, c2, d2),
                        "walkthrough leg {label} intersects barrier edge {c2:?}..{d2:?}"
                    );
                    let dist = point_seg_dist_2d(c2, a2, b2)
                        .min(point_seg_dist_2d(d2, a2, b2))
                        .min(point_seg_dist_2d(a2, c2, d2))
                        .min(point_seg_dist_2d(b2, c2, d2));
                    assert!(
                        dist >= 0.40,
                        "walkthrough leg {label} passes too close ({dist:.2} m < 0.40 m) to barrier edge {c2:?}..{d2:?}"
                    );
                }
            }
        }

        // Interior showcase cameras must stand at eye height (~1.68..1.72 m above floor_y) inside the building.
        for cam in [cams.palm_dome, cams.west_wing, cams.east_wing] {
            let eye_h = cam.eye[1] - col.floor_y;
            assert!((1.55..1.85).contains(&eye_h), "unexpected interior camera height {eye_h:.2} m");
            assert!(cam.target[1] > cam.eye[1], "interior camera should look slightly up into vault");
        }
    }

    #[test]
    fn conservatory_aaa_suppression_removes_replaced_procedural_geometry_and_records_anchors() {
        use crate::park_aaa::*;
        let ring = test_ring();
        let ground = |_x: f64, _z: f64| 12.0;

        let baseline = with_test_suppressed(0, || build(&ring, &ground));
        let (anchors, _) = snapshot_anchors();
        let anchors = anchors.expect("conservatory anchors recorded");
        assert_eq!(anchors.west_victoria_pads.len(), 15);
        assert_eq!(anchors.basin_pads.len(), 18);
        assert_eq!(anchors.lily_flowers.len(), 22);
        assert_eq!(anchors.benches.len(), 3);
        assert_eq!(anchors.watering_clutter.len(), 4);
        assert_eq!(anchors.vestibule_planters.len(), 4);
        assert_eq!(anchors.dome_planter_accents.len(), 8);
        assert!(!anchors.east_orchid_pots.is_empty());
        assert!(!anchors.east_cc0_pots.is_empty());
        assert!(!anchors.west_ferns.is_empty());
        assert!(!anchors.west_boulders.is_empty());

        let tris = |parts: &[crate::set::Structure], name: &str| -> usize {
            parts.iter().find(|s| s.name == name).map_or(0, |s| s.mesh.indices.len() / 3)
        };

        let full_mask = SUPPRESS_VICTORIA_PADS
            | SUPPRESS_LILY_FLOWERS
            | SUPPRESS_BASIN_PADS
            | SUPPRESS_EAST_ORCHID_POTS
            | SUPPRESS_EAST_CC0_POTS
            | SUPPRESS_VICTORIAN_BENCHES
            | SUPPRESS_WATERING_CLUTTER
            | SUPPRESS_WEST_FERNS
            | SUPPRESS_WEST_ROCKERY_FRONT
            | SUPPRESS_VESTIBULE_PLANTERS;
        let suppressed = with_test_suppressed(full_mask, || build(&ring, &ground));
        assert_eq!(tris(&suppressed, "conservatory:interior-terracotta"), 0, "all procedural East Wing pots suppressed");
        assert!(tris(&suppressed, "conservatory:collection") < tris(&baseline, "conservatory:collection"));
        assert!(tris(&suppressed, "conservatory:interior-wood") < tris(&baseline, "conservatory:interior-wood"));
        assert!(tris(&suppressed, "conservatory:interior-metal") < tris(&baseline, "conservatory:interior-metal"));
        assert!(tris(&suppressed, "conservatory:interior-rockery") < tris(&baseline, "conservatory:interior-rockery"));

        // Partial hero-only mask (simulating missing external CC0 models): only orchid pots are suppressed!
        let hero_only = with_test_suppressed(SUPPRESS_EAST_ORCHID_POTS, || build(&ring, &ground));
        let pots_hero = tris(&hero_only, "conservatory:interior-terracotta");
        let pots_base = tris(&baseline, "conservatory:interior-terracotta");
        assert!(pots_hero > 0 && pots_hero < pots_base, "fallback keeps non-orchid procedural pots ({pots_hero} vs {pots_base})");
    }
}
