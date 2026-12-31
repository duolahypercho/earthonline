//! Tubular railings shared by pedestrian steps and boarding approaches.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit<const TUBE_SIDES: usize>(
    builders: &mut BTreeMap<(i32, i32), TileBuilder>,
    pts: &[[f64; 3]],
    side_ns: &[P2],
    radius: f64,
    barrel_lane: u16,
    st_seed: u32,
    target_tile: Option<(i32, i32)>,
) {
    let rail_rgba_st = color_for_surface(SurfaceKind::Handrail);
    let emit_oriented_tri = |builders: &mut BTreeMap<(i32, i32), TileBuilder>,
                             mut pts: [[f64; 3]; 3],
                             want_n: [f64; 3],
                             rgba: u32,
                             kind: SurfaceKind,
                             mut sems: [VertexSemantics; 3]| {
        let ab = [
            pts[1][0] - pts[0][0],
            pts[1][1] - pts[0][1],
            pts[1][2] - pts[0][2],
        ];
        let ac = [
            pts[2][0] - pts[0][0],
            pts[2][1] - pts[0][1],
            pts[2][2] - pts[0][2],
        ];
        let cx = ab[1] * ac[2] - ab[2] * ac[1];
        let cy = ab[2] * ac[0] - ab[0] * ac[2];
        let cz = ab[0] * ac[1] - ab[1] * ac[0];
        if cx * want_n[0] + cy * want_n[1] + cz * want_n[2] < 0.0 {
            pts.swap(1, 2);
            sems.swap(1, 2);
        }
        emit_clipped_tri_to_tiles(builders, pts, rgba, kind, sems, target_tile);
    };
    let emit_oriented_quad = |builders: &mut BTreeMap<(i32, i32), TileBuilder>,
                              q: [[f64; 3]; 4],
                              want_n: [f64; 3],
                              rgba: u32,
                              kind: SurfaceKind,
                              sems: [VertexSemantics; 4]| {
        emit_oriented_tri(
            builders,
            [q[0], q[1], q[2]],
            want_n,
            rgba,
            kind,
            [sems[0], sems[1], sems[2]],
        );
        emit_oriented_tri(
            builders,
            [q[0], q[2], q[3]],
            want_n,
            rgba,
            kind,
            [sems[0], sems[2], sems[3]],
        );
    };

    let make_rail_sem = |lane_id: u16, u: f64, v: f64| -> VertexSemantics {
        VertexSemantics {
            surface_kind: SurfaceKind::Handrail as u8,
            material_id: material_id_for(SurfaceKind::Handrail),
            lane_id,
            uv: [u as f32, v as f32],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: -1.0,
            wear_seed: st_seed,
            flags: 0,
        }
    };

    let m = pts.len();
    if m < 2 || side_ns.len() != m || radius <= 1e-4 {
        return;
    }
    let mut rings: Vec<[[f64; 3]; TUBE_SIDES]> = Vec::with_capacity(m);
    let mut r_nrms: Vec<[[f64; 3]; TUBE_SIDES]> = Vec::with_capacity(m);
    let mut s_acc = Vec::with_capacity(m);
    let mut acc = 0.0f64;
    let norm3 = |v: [f64; 3]| -> [f64; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-9 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            [0.0, 1.0, 0.0]
        }
    };
    let cross3 = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    for i in 0..m {
        if i > 0 {
            let dx = pts[i][0] - pts[i - 1][0];
            let dy = pts[i][1] - pts[i - 1][1];
            let dz = pts[i][2] - pts[i - 1][2];
            acc += (dx * dx + dy * dy + dz * dz).sqrt();
        }
        s_acc.push(acc);
        let tan = if i == 0 {
            norm3([
                pts[1][0] - pts[0][0],
                pts[1][1] - pts[0][1],
                pts[1][2] - pts[0][2],
            ])
        } else if i + 1 == m {
            norm3([
                pts[m - 1][0] - pts[m - 2][0],
                pts[m - 1][1] - pts[m - 2][1],
                pts[m - 1][2] - pts[m - 2][2],
            ])
        } else {
            let t0 = norm3([
                pts[i][0] - pts[i - 1][0],
                pts[i][1] - pts[i - 1][1],
                pts[i][2] - pts[i - 1][2],
            ]);
            let t1 = norm3([
                pts[i + 1][0] - pts[i][0],
                pts[i + 1][1] - pts[i][1],
                pts[i + 1][2] - pts[i][2],
            ]);
            norm3([t0[0] + t1[0], t0[1] + t1[1], t0[2] + t1[2]])
        };
        // Twist-free analytical Bishop frame: `u_axis` horizontal transverse, `v_axis = u x tan`.
        let u_raw = [side_ns[i][0], 0.0, side_ns[i][1]];
        let dot_ut = u_raw[0] * tan[0] + u_raw[1] * tan[1] + u_raw[2] * tan[2];
        let u_axis = norm3([
            u_raw[0] - tan[0] * dot_ut,
            u_raw[1] - tan[1] * dot_ut,
            u_raw[2] - tan[2] * dot_ut,
        ]);
        let v_axis = norm3(cross3(u_axis, tan));
        let mut ring = [[0.0; 3]; TUBE_SIDES];
        let mut nrms = [[0.0; 3]; TUBE_SIDES];
        for j in 0..TUBE_SIDES {
            let ang = (j as f64) * std::f64::consts::TAU / (TUBE_SIDES as f64);
            let ca = ang.cos();
            let sa = ang.sin();
            let rn = [
                u_axis[0] * ca + v_axis[0] * sa,
                u_axis[1] * ca + v_axis[1] * sa,
                u_axis[2] * ca + v_axis[2] * sa,
            ];
            nrms[j] = rn;
            ring[j] = [
                pts[i][0] + rn[0] * radius,
                pts[i][1] + rn[1] * radius,
                pts[i][2] + rn[2] * radius,
            ];
        }
        rings.push(ring);
        r_nrms.push(nrms);
    }
    for i in 0..m - 1 {
        for j in 0..TUBE_SIDES {
            let jn = (j + 1) % TUBE_SIDES;
            let n0 = r_nrms[i][j];
            let n1 = r_nrms[i][jn];
            let want_n = [n0[0] + n1[0], n0[1] + n1[1], n0[2] + n1[2]];
            let v0 = j as f64 / TUBE_SIDES as f64;
            let v1 = (j + 1) as f64 / TUBE_SIDES as f64;
            emit_oriented_quad(
                builders,
                [rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]],
                want_n,
                rail_rgba_st,
                SurfaceKind::Handrail,
                [
                    make_rail_sem(barrel_lane, s_acc[i], v0),
                    make_rail_sem(barrel_lane, s_acc[i], v1),
                    make_rail_sem(barrel_lane, s_acc[i + 1], v1),
                    make_rail_sem(barrel_lane, s_acc[i + 1], v0),
                ],
            );
        }
    }
    // Closed end-caps (`lane_id = 3`).
    let t_start = norm3([
        pts[0][0] - pts[1][0],
        pts[0][1] - pts[1][1],
        pts[0][2] - pts[1][2],
    ]);
    let t_end = norm3([
        pts[m - 1][0] - pts[m - 2][0],
        pts[m - 1][1] - pts[m - 2][1],
        pts[m - 1][2] - pts[m - 2][2],
    ]);
    let cap = |j: usize, s: f64| {
        let k = j as f64 * std::f64::consts::TAU / TUBE_SIDES as f64;
        make_rail_sem(3, s + radius * k.cos(), radius * k.sin())
    };
    for j in 0..TUBE_SIDES {
        let jn = (j + 1) % TUBE_SIDES;
        emit_oriented_tri(
            builders,
            [pts[0], rings[0][j], rings[0][jn]],
            t_start,
            rail_rgba_st,
            SurfaceKind::Handrail,
            [make_rail_sem(3, 0., 0.), cap(j, 0.), cap(jn, 0.)],
        );
        emit_oriented_tri(
            builders,
            [pts[m - 1], rings[m - 1][j], rings[m - 1][jn]],
            t_end,
            rail_rgba_st,
            SurfaceKind::Handrail,
            [make_rail_sem(3, acc, 0.), cap(j, acc), cap(jn, acc)],
        );
    }
}
