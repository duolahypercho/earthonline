//! Live moving 4-face San Francisco Ferry Building tower clock hands (`--ferry-architecture`,
//! Sheet A-02).
//!
//! `eo_landmarks::ferry_building` emits all 8 sculpted 3D dark-bronze hands (4 tower faces ×
//! hour + minute) into the dedicated `ferry-building:clock-hands` structure at exact `12:00`,
//! and `eo_render::landmarks::append_with_water_profiles` records their vertex span in
//! `LandmarkStatic::ferry_clock_hands` together with `LandmarkStatic::ferry_base_y`.
//!
//! Following the exact native dynamic-mesh pattern of `lifts.rs`, [`FerryClockVisuals`] rotates
//! every hand clockwise around its face's exact surveyed hub pivot (`clock_face_specs`) whenever
//! the game's `time_of_day` advances and uploads the 192 updated vertices via
//! `Renderer::write_vertices` (zero shader edits, real shadows, zero GPU writes when time is static).

use eo_landmarks::ferry_building::{ClockFaceSpec, clock_face_specs};
use eo_render::scene::Vertex;
use std::f64::consts::TAU;

/// Minimum clock change (in hours, ~0.36 s) before re-uploading vertices to the GPU.
const MIN_HOUR_DELTA: f64 = 1e-4;

#[derive(Clone, Copy)]
struct RestVert {
    base: Vertex,
    face: u8,
    is_minute: bool,
    /// Position offset from `specs[face].hub` projected onto `(right, up, normal)`.
    local_p: [f64; 3],
    /// Rest vertex normal projected onto `(right, up, normal)`.
    local_n: [f64; 3],
}

pub struct FerryClockVisuals {
    at: u32,
    specs: [ClockFaceSpec; 4],
    rest: Vec<RestVert>,
    last_hour: Option<f64>,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

impl FerryClockVisuals {
    /// Capture the rest `12:00` vertices of `ferry-building:clock-hands` from the built scene.
    ///
    /// Classifies every vertex geometrically to its nearest tower face (`clock_face_specs`) and
    /// hand layer (`dot(p - hub, normal) < 0` => hour hand at `d = 0.320 ± 0.018`, `>= 0` => minute
    /// hand at `d = 0.366 ± 0.016`), remaining invariant even if chunking splits or reorders vertices.
    pub fn new(scene_vertices: &[Vertex], at: u32, count: u32, base_y: f64) -> Option<Self> {
        let start = at as usize;
        let end = start.checked_add(count as usize)?;
        if count == 0 || end > scene_vertices.len() {
            return None;
        }
        let specs = clock_face_specs(base_y);
        let mut rest = Vec::with_capacity(count as usize);
        for &v in &scene_vertices[start..end] {
            let p = [v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64];
            let mut best_face = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (fi, sp) in specs.iter().enumerate() {
                let d2 = dist2(p, sp.hub);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_face = fi;
                }
            }
            let sp = specs[best_face];
            let dp = sub3(p, sp.hub);
            let local_p = [dot3(dp, sp.right), dot3(dp, sp.up), dot3(dp, sp.normal)];
            let n = eo_assets::glb::unpack_normal(v.normal);
            let n64 = [n.x as f64, n.y as f64, n.z as f64];
            let local_n = [dot3(n64, sp.right), dot3(n64, sp.up), dot3(n64, sp.normal)];
            rest.push(RestVert {
                base: v,
                face: best_face as u8,
                is_minute: local_p[2] >= 0.0,
                local_p,
                local_n,
            });
        }
        Some(Self { at, specs, rest, last_hour: None })
    }

    /// Number of animated clock-hand vertices managed (192 across 4 faces × 2 hands).
    pub fn vertex_count(&self) -> usize {
        self.rest.len()
    }

    /// Rotate all 4 tower clock faces to `hour_of_day` (`0.0..24.0`, wraps modulo 12 h).
    /// Returns `Some((first_vertex, vertices))` for `Renderer::write_vertices` only when time moved.
    pub fn update(&mut self, hour_of_day: f64) -> Option<(u32, Vec<Vertex>)> {
        if !hour_of_day.is_finite() {
            return None;
        }
        let h12 = hour_of_day.rem_euclid(12.0);
        if let Some(prev) = self.last_hour {
            let dh = ((h12 - prev + 6.0).rem_euclid(12.0) - 6.0).abs();
            if dh < MIN_HOUR_DELTA {
                return None;
            }
        }
        self.last_hour = Some(h12);
        let theta_h = (h12 / 12.0) * TAU;
        let theta_m = h12.fract() * TAU;
        let (sh, ch) = theta_h.sin_cos();
        let (sm, cm) = theta_m.sin_cos();

        let mut out = Vec::with_capacity(self.rest.len());
        for rv in &self.rest {
            let sp = self.specs[rv.face as usize];
            let (s, c) = if rv.is_minute { (sm, cm) } else { (sh, ch) };
            // Clockwise 12 -> 3 -> 6 -> 9 rotation in the face's `(right, up)` dial plane:
            // `(x, y) -> (x * cos + y * sin, -x * sin + y * cos)`.
            let rx = rv.local_p[0] * c + rv.local_p[1] * s;
            let ry = -rv.local_p[0] * s + rv.local_p[1] * c;
            let rz = rv.local_p[2];
            let pos = [
                (sp.hub[0] + sp.right[0] * rx + sp.up[0] * ry + sp.normal[0] * rz) as f32,
                (sp.hub[1] + sp.right[1] * rx + sp.up[1] * ry + sp.normal[1] * rz) as f32,
                (sp.hub[2] + sp.right[2] * rx + sp.up[2] * ry + sp.normal[2] * rz) as f32,
            ];

            let rnx = rv.local_n[0] * c + rv.local_n[1] * s;
            let rny = -rv.local_n[0] * s + rv.local_n[1] * c;
            let rnz = rv.local_n[2];
            let nw = glam::Vec3::new(
                (sp.right[0] * rnx + sp.up[0] * rny + sp.normal[0] * rnz) as f32,
                (sp.right[1] * rnx + sp.up[1] * rny + sp.normal[1] * rnz) as f32,
                (sp.right[2] * rnx + sp.up[2] * rny + sp.normal[2] * rnz) as f32,
            )
            .normalize_or(glam::Vec3::Y);
            let normal = eo_assets::glb::pack_normal(nw) | (rv.base.normal & 0xff00_0000);
            out.push(Vertex { pos, normal, ..rv.base });
        }
        Some((self.at, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_hands_rotate_accurately_across_all_four_tower_faces() {
        let base_y = 2.4;
        eo_landmarks::features::set_ferry_building_detail(true);
        eo_landmarks::features::set_ferry_building_relief(true);
        eo_landmarks::features::set_ferry_architecture(true);
        let built = eo_landmarks::ferry_building::build(&|_, _| base_y);
        let part = built
            .parts
            .iter()
            .find(|p| p.key == "clock-hands")
            .expect("ferry-building:clock-hands must be emitted under --ferry-architecture");
        let n_verts = part.mesh.vertices();
        assert_eq!(n_verts, 192);

        let mut scene_verts = Vec::with_capacity(n_verts + 4);
        // Put 4 dummy prefix vertices to verify non-zero `at` offset handling.
        for _ in 0..4 {
            scene_verts.push(Vertex { pos: [0.0; 3], normal: 0, color: 0 });
        }
        for i in 0..n_verts {
            let p = [part.mesh.positions[3 * i], part.mesh.positions[3 * i + 1], part.mesh.positions[3 * i + 2]];
            let n = glam::Vec3::new(
                part.mesh.normals[3 * i],
                part.mesh.normals[3 * i + 1],
                part.mesh.normals[3 * i + 2],
            );
            // Tag high normal byte with `0x5a` to prove w-byte preservation.
            let packed = eo_assets::glb::pack_normal(n) | (0x5a_u32 << 24);
            scene_verts.push(Vertex { pos: p, normal: packed, color: 0xff22_2222 });
        }

        let mut clock = FerryClockVisuals::new(&scene_verts, 4, n_verts as u32, base_y)
            .expect("FerryClockVisuals::new");
        assert_eq!(clock.vertex_count(), 192);
        let rest_snapshot: Vec<(u8, bool, [f32; 3])> =
            clock.rest.iter().map(|r| (r.face, r.is_minute, r.base.pos)).collect();
        // Verify exact 24 hour + 24 minute vertices classified on every tower face.
        for fi in 0..4u8 {
            let hr_n = rest_snapshot.iter().filter(|&&(f, m, _)| f == fi && !m).count();
            let mn_n = rest_snapshot.iter().filter(|&&(f, m, _)| f == fi && m).count();
            assert_eq!((hr_n, mn_n), (24, 24), "face {fi} hand vertex split mismatch");
        }

        let specs = clock_face_specs(base_y);
        // Helper: find the farthest tip direction from hub for `(face, is_minute)` in the rotated output.
        let tip_dir = |verts: &[Vertex], fi: usize, is_minute: bool| -> [f64; 3] {
            let sp = specs[fi];
            let mut best_len = 0.0_f64;
            let mut best_v = [0.0_f64; 3];
            for (&(rf, rm, _), v) in rest_snapshot.iter().zip(verts.iter()) {
                if rf as usize != fi || rm != is_minute {
                    continue;
                }
                let dp = sub3([v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64], sp.hub);
                let x = dot3(dp, sp.right);
                let y = dot3(dp, sp.up);
                let r = x.hypot(y);
                if r > best_len {
                    best_len = r;
                    best_v = [
                        (sp.right[0] * x + sp.up[0] * y) / r,
                        (sp.right[1] * x + sp.up[1] * y) / r,
                        (sp.right[2] * x + sp.up[2] * y) / r,
                    ];
                }
            }
            best_v
        };

        // 1. Exact 12:00 matches rest positions and preserves high normal byte.
        let (at, v12) = clock.update(12.0).expect("12:00 initial write");
        assert_eq!(at, 4);
        for (&(_, _, rest_pos), v) in rest_snapshot.iter().zip(v12.iter()) {
            assert_eq!(v.normal & 0xff00_0000, 0x5a_u32 << 24);
            for k in 0..3 {
                assert!((v.pos[k] - rest_pos[k]).abs() < 1e-4, "12:00 rest mismatch");
            }
        }
        // Stationary time produces zero redundant uploads.
        assert!(clock.update(12.0).is_none());
        assert!(clock.update(0.0).is_none());

        // 2. 15:00 (3:00 PM): hour hand -> +right (III), minute hand -> +up (XII) on ALL 4 faces.
        let (_, v15) = clock.update(15.0).expect("15:00 update");
        for (fi, sp) in specs.iter().enumerate() {
            let hd = tip_dir(&v15, fi, false);
            let md = tip_dir(&v15, fi, true);
            assert!(dot3(hd, sp.right) > 0.995, "face {fi} 15:00 hour hand not at III: {hd:?}");
            assert!(dot3(md, sp.up) > 0.995, "face {fi} 15:00 minute hand not at XII: {md:?}");
        }

        // 3. 18:15 (6:15 PM): hour hand -> 187.5 deg CW (past VI), minute hand -> +right (III).
        let (_, v1815) = clock.update(18.25).expect("18:15 update");
        let ang_h = (6.25 / 12.0) * TAU;
        for (fi, sp) in specs.iter().enumerate() {
            let want_h = [
                sp.right[0] * ang_h.sin() + sp.up[0] * ang_h.cos(),
                sp.right[1] * ang_h.sin() + sp.up[1] * ang_h.cos(),
                sp.right[2] * ang_h.sin() + sp.up[2] * ang_h.cos(),
            ];
            let hd = tip_dir(&v1815, fi, false);
            let md = tip_dir(&v1815, fi, true);
            assert!(dot3(hd, want_h) > 0.995, "face {fi} 18:15 hour hand mismatch");
            assert!(dot3(md, sp.right) > 0.995, "face {fi} 18:15 minute hand not at III");
        }

        // 4. 21:00 (9:00 PM): hour hand -> -right (IX), minute hand -> +up (XII).
        let (_, v21) = clock.update(21.0).expect("21:00 update");
        for (fi, sp) in specs.iter().enumerate() {
            let neg_right = [-sp.right[0], -sp.right[1], -sp.right[2]];
            let hd = tip_dir(&v21, fi, false);
            let md = tip_dir(&v21, fi, true);
            assert!(dot3(hd, neg_right) > 0.995, "face {fi} 21:00 hour hand not at IX");
            assert!(dot3(md, sp.up) > 0.995, "face {fi} 21:00 minute hand not at XII");
        }
        assert!(clock.update(21.0 + 1.0 / 60.0).is_some(), "1-minute tick must upload");
    }
}
