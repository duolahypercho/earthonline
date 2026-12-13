//! Surface details for surveyed kerbside tracks. The buffer's metre UVs survive
//! tile clipping and grade subdivision. Place paint and posts on those triangles
//! so the road, the rubber feet and the diagonals share exactly the same grade.

use super::{clip_quad_to_tile_rect, tri_pts};
use crate::{Layer, StreetWorld, TileMesh};
use eo_streetscape::geom2d::{P2, cross, polyline_length, project_point_to_polyline, sub};
use eo_streetscape::section::StripKind;
use eo_streetscape::{StreetscapeWorld, SurfaceKind, VertexSemantics};
use std::collections::{HashMap, HashSet};

struct Buffer {
    paint_seed: u32,
    lo: f64,
    hi: f64,
    length: f64,
    step: f64,
    gaps: Vec<[f64; 2]>,
}

impl Buffer {
    fn open(&self, a: f64, b: f64) -> bool {
        a >= 0.0 && b <= self.length && !self.gaps.iter().any(|[l, h]| a <= *h && b >= *l)
    }
}

impl StreetWorld {
    pub(super) fn append_bike_separators(
        &self,
        key: (i32, i32),
        sw: &StreetscapeWorld,
        mesh: &mut TileMesh,
    ) {
        let Some(d) = self.bike_dims else { return };
        let mount = crate::bikeway::marker_foot_radius(d.post_width * 0.5);
        let mut buffers = HashMap::new();
        for tc in &sw.junctions.trimmed_corridors {
            let ci = tc.corridor_idx;
            let c = &sw.network.corridors[ci];
            let sec = &sw.sections[ci];
            // No inferred separators on a generic bike lane, ambiguous merged
            // carriageway or a taper where the full width is unavailable.
            if tc.level_id != 0
                || c.kerbside_tracks.iter().all(Option::is_none)
                || !sec.tapers.is_empty()
            {
                continue;
            }
            let [id] = c.source_way_ids.as_slice() else {
                continue;
            };
            // SourceWay ids end with :e<entry>. A split may add a #ps suffix.
            let Some(ei) = id
                .split('#')
                .next()
                .and_then(|s| s.rsplit_once(":e"))
                .and_then(|(_, n)| n.parse::<usize>().ok())
            else {
                continue;
            };
            let Some(style) = self.bikeway(ei) else {
                continue;
            };
            if style.class != 4 || !style.posts || style.island {
                continue;
            }
            let e = &self.plan.entries[ei];
            let (mark, gap) =
                crate::paint::broken_line_pattern(&self.city.segments[e.road], &e.highway, &self.o);
            // CA MUTCD 3I.02 and 3B.16, same cadence as the regular street mesh.
            let step = (mark + gap) * 0.5;
            let length = polyline_length(&tc.centerline);
            let Some((start, _, _, _)) = tc
                .centerline
                .first()
                .and_then(|&p| project_point_to_polyline(p, &e.points))
            else {
                continue;
            };
            for strip in sec
                .strips
                .iter()
                .filter(|s| s.kind == StripKind::BikeBuffer)
            {
                let side = if strip.center_u() > 0.0 { 1 } else { -1 };
                let idx = usize::from(side < 0);
                let Some(track) = c.kerbside_tracks[idx] else {
                    continue;
                };
                let scale = if side > 0 {
                    tc.right_scale
                } else {
                    tc.left_scale
                };
                if (strip.width() * scale - track.buffer_m).abs() > 1e-6
                    || strip.width() < 2.0 * mount
                {
                    continue;
                }
                let mut gaps: Vec<_> = self
                    .midblock_gaps(ei)
                    .into_iter()
                    .map(|[a, b]| [a - start, b - start])
                    .collect();
                for drive in &sw.access.driveways {
                    if drive.corridor_idx != Some(ci) || (drive.side != 0 && drive.side != side) {
                        continue;
                    }
                    if let Some((s, _, _, _)) =
                        project_point_to_polyline(drive.curb_point, &tc.centerline)
                    {
                        let radius = drive.width_m * 0.5 + drive.wing_m;
                        gaps.push([s - radius, s + radius]);
                    }
                }
                for cw in &sw.contract.pedestrian_graph.crosswalks {
                    if cw.level_id != 0 || cw.corridor_idx != ci {
                        continue;
                    }
                    let p = cw.center_line[idx];
                    if let Some((s, _, _, _)) = project_point_to_polyline(p, &tc.centerline) {
                        gaps.push([s - cw.width_m * 0.5, s + cw.width_m * 0.5]);
                    }
                }
                // Real paving replaces part of the asphalt seed with its block
                // variation. Match the finished road and leave the paint's
                // own wear independent of this optional surface treatment.
                let paint_seed = strip.wear_seed(c.id);
                let mut sem = VertexSemantics {
                    wear_seed: paint_seed,
                    ..VertexSemantics::default()
                };
                if let Some(&paving) = sw.paving_plan.as_ref().and_then(|p| p.corridors.get(ci)) {
                    super::apply_to_semantics(&mut sem, SurfaceKind::Asphalt, paving);
                }
                buffers.insert(
                    sem.wear_seed,
                    Buffer {
                        paint_seed,
                        lo: strip.u_lo,
                        hi: strip.u_hi,
                        length,
                        step,
                        gaps,
                    },
                );
            }
        }
        if buffers.is_empty() {
            return;
        }
        let mut emitted = HashSet::new();
        let white = crate::material::StreetMaterial::get().tint("markingWhite");
        for t in 0..mesh.layers.len() {
            if mesh.layers[t] != Layer::Carriageway {
                continue;
            }
            let sem: [VertexSemantics; 3] =
                std::array::from_fn(|i| mesh.semantics[mesh.indices[3 * t + i] as usize]);
            // A shared asphalt edge inherits the first strip's seed when
            // vertices weld. Either end may name the parking strip. Use the
            // buffer vertex to identify the host, then check all three UVs.
            let Some(b) = sem.iter().find_map(|v| buffers.get(&v.wear_seed)) else {
                continue;
            };
            if sem.iter().any(|v| {
                v.surface_kind != SurfaceKind::Asphalt as u8
                    || (v.uv[1] as f64) < b.lo - 1e-4
                    || (v.uv[1] as f64) > b.hi + 1e-4
            }) {
                continue;
            }
            let uv = sem.map(|v| v.uv.map(f64::from));
            let p = tri_pts(mesh, t);
            let ab = sub(uv[1], uv[0]);
            let ac = sub(uv[2], uv[0]);
            let det = cross(ab, ac);
            if det.abs() < 1e-10 {
                continue;
            }
            let at = |q: P2| {
                let aq = sub(q, uv[0]);
                let u = cross(aq, ac) / det;
                let v = cross(ab, aq) / det;
                let inside = u >= -1e-7 && v >= -1e-7 && u + v <= 1.0 + 1e-7;
                let pos: [f64; 3] = std::array::from_fn(|k| {
                    p[0][k] + (p[1][k] - p[0][k]) * u + (p[2][k] - p[0][k]) * v
                });
                (pos, inside)
            };
            let s_min = uv.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
            let s_max = uv.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max);
            let center = (b.hi + b.lo) * 0.5;
            let mut record = VertexSemantics {
                surface_kind: SurfaceKind::Marking as u8,
                material_id: SurfaceKind::Marking as u8,
                wear_seed: b.paint_seed,
                ..VertexSemantics::default()
            };
            for k in (s_min / b.step).floor() as i32..=(s_max / b.step).floor() as i32 {
                let s = (k as f64 + 0.5) * b.step;
                let r = d.post_width * 0.5;
                if s > b.length - b.step * 0.5 || !b.open(s - mount, s + mount) {
                    continue;
                }
                let (foot, inside) = at([s, center]);
                if inside
                    && crate::tile_key(foot[0], foot[2]) == key
                    && emitted.insert((b.paint_seed, k))
                {
                    self.tubular_marker(mesh, foot, r, d.post_height);
                    record.uv = [s as f32, center as f32];
                    mesh.semantics.resize(mesh.positions.len(), record);
                }
            }
            // CA MUTCD 9E.07. A stripe at 45 degrees is an interval of s-u.
            // Clip in that frame so even a stripe spanning tiles stays flush.
            let w = b.hi - b.lo;
            if w + 1e-6 < d.buffer_chevrons_from {
                continue;
            }
            let lw = d.line_width * std::f64::consts::SQRT_2;
            let skew = uv.map(|[s, u]| [s - u, 0.0, u]);
            let first = ((s_min - w - lw) / d.chevron_spacing).ceil().max(0.0) as i32;
            for k in first..=(s_max / d.chevron_spacing).floor() as i32 {
                let s = k as f64 * d.chevron_spacing;
                if !b.open(s, s + w + lw) {
                    continue;
                }
                let x = s - b.lo;
                let poly = clip_quad_to_tile_rect(&skew, x, x + lw, b.lo, b.hi);
                for j in 2..poly.len() {
                    let tri = [poly[0], poly[j - 1], poly[j]];
                    let pts = tri.map(|[v, _, u]| {
                        let (mut q, _) = at([v + u, u]);
                        q[1] += self.o.marking_lift;
                        q
                    });
                    let n = mesh.positions.len();
                    mesh.tri_kerb(
                        Layer::Marking,
                        pts,
                        [white; 3],
                        tri.map(|q| ((q[0] - x) / lw).clamp(0.0, 1.0) as f32),
                    );
                    if mesh.positions.len() > n {
                        mesh.semantics.extend(tri.map(|[v, _, u]| VertexSemantics {
                            uv: [(v + u) as f32, u as f32],
                            ..record
                        }));
                    }
                }
            }
        }
    }
}
