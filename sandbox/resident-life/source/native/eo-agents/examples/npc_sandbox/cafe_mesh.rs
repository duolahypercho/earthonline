//! Textured triangle primitive for the existing software sandbox.
//! Camera coordinates, z buffer, daylight and output transfer are shared
//! with the capsule panels. The game still owns all production rendering.
#[path = "cafe_tripod.rs"]
mod tripod;
pub(crate) use tripod::Tripod;
use super::{Camera3D, Canvas, FrameBuf, shade_surface, shade_surface_with_rim};
use eo_assets::park_models::{DecodedImage, ParkAssetMesh};
use glam::{Mat3, Vec2, Vec3, Vec4};

#[derive(Clone, Copy, Default)]
pub(crate) struct Vertex {
    pub pos: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
}

impl Vertex {
    fn lerp(self, b: Self, t: f32) -> Self {
        Self {
            pos: self.pos.lerp(b.pos, t),
            normal: self.normal.lerp(b.normal, t),
            uv: self.uv.lerp(b.uv, t),
        }
    }
}

pub(crate) struct Finish<'a> {
    pub base: Vec4,
    pub skin: bool,
    pub cloth: Option<(eo_agents::wardrobe::CrowdFabric, eo_agents::wardrobe::Garment)>,
    pub color: Option<&'a DecodedImage>,
    pub orm: Option<&'a DecodedImage>,
    pub emission: Vec3,
    pub cutoff: f32,
    pub roughness: f32,
}

fn texel(map: &DecodedImage, uv: Vec2) -> Vec4 {
    let w = map.width as usize;
    let h = map.height as usize;
    let st = (uv - uv.floor()) * Vec2::new(w as f32, h as f32) - Vec2::splat(0.5);
    let x = (st.x.floor() as i32).rem_euclid(w as i32) as usize;
    let y = (st.y.floor() as i32).rem_euclid(h as i32) as usize;
    let f = st - st.floor();
    let at = |x: usize, y: usize| {
        let i = 4 * (y * w + x);
        Vec4::from_array(std::array::from_fn(|k| {
            map.rgba[i + k] as f32 * (1. / 255.)
        }))
    };
    let row = |y| at(x, y).lerp(at((x + 1) % w, y), f.x);
    row(y).lerp(row((y + 1) % h), f.y)
}

#[derive(Clone)]
pub(crate) struct Light {
    pub point: Vec3,
    pub intensity: Vec3,
}

#[derive(Clone)]
pub(crate) struct Panel {
    camera: Camera3D,
    buffer: FrameBuf,
    lights: Vec<Light>,
    floor: f32,
    normals: Vec<[i8; 3]>,
    // One bit per baked pixel. Only the room panel owns this mask.
    visible_floor: Vec<u64>,
}

impl Panel {
    /// A static side view for inspecting skin contact on a diagnostic
    /// frame. The continuous recording always uses its original camera.
    pub fn detail(&self, eye: Vec3, target: Vec3) -> Self {
        Self::new(eye, target, 40., 640, 400, self.lights.clone(), self.floor)
    }

    pub fn new(
        eye: Vec3,
        aim: Vec3,
        angle: f32,
        w: usize,
        h: usize,
        lights: Vec<Light>,
        floor: f32,
    ) -> Self {
        let camera = Camera3D::new(eye, aim, angle, w * 2, h * 2);
        let mut buffer = FrameBuf::new(camera.w, camera.h);
        buffer.rgb.fill([0.49, 0.47, 0.42]);
        let normals = vec![[0; 3]; camera.w * camera.h];
        Self {
            camera,
            buffer,
            lights,
            floor,
            normals,
            visible_floor: Vec::new(),
        }
    }

    /// Three walls and the ceiling of the recorded single shop room.
    /// The storefront remains open to the district. The actual oak
    /// flooring, brick, panelling, fittings and lights are all GLBs.
    pub fn enclose(&mut self, [width, height, depth]: [f32; 3], wall: Vec3, ceiling: Vec3) {
        let x = Vec3::X * width;
        let y = Vec3::Y * height;
        let z = Vec3::NEG_Z * depth;
        let origin = -x * 0.5;
        for (p, a, b, n, color) in [
            (origin, y, z, Vec3::X, wall),
            (origin + x, z, y, -Vec3::X, wall),
            (origin + z, x, y, Vec3::Z, wall),
            (origin + y, x, z, -Vec3::Y, ceiling),
        ] {
            self.flat(p, a, b, n, color);
        }
    }

    fn flat(&mut self, p: Vec3, a: Vec3, b: Vec3, n: Vec3, color: Vec3) {
        let vertices = [p, p + a, p + a + b, p + b].map(|pos| Vertex {
            pos,
            normal: n,
            uv: Vec2::ZERO,
        });
        self.triangles(
            &vertices,
            &[0, 1, 2, 0, 2, 3],
            Finish {
                base: color.extend(1.),
                skin: false,
                cloth: None,
                color: None,
                orm: None,
                emission: Vec3::ZERO,
                cutoff: 0.,
                roughness: 0.9,
            },
        );
    }

    /// Match the walkable opening in the study, including the outer
    /// corners. The survey at the front still gets its cutaway. Outside
    /// is the study's flat walk map, with no city or moving door loaded.
    pub fn entrance(&mut self, front: [[f64; 5]; 2], wall: Vec3) {
        if self.camera.eye.z >= 0. {
            return;
        }
        for (i, solid) in front.into_iter().enumerate() {
            let [left, right, outer, inner, height] = solid.map(|v| v as f32);
            let corner = Vec3::new(if i == 0 { right } else { left }, 0., -inner);
            let y = Vec3::Y * height;
            let x = Vec3::X * (right - left);
            self.flat(Vec3::new(left, 0., -inner), x, y, -Vec3::Z, wall);
            self.flat(corner, y, Vec3::Z * (inner - outer), if i == 0 { Vec3::X } else { -Vec3::X }, wall);
        }
        // This surface and the resident's feet share the exterior datum.
        // The room's floor remains the original mesh.
        self.flat(Vec3::new(-64., 0., 0.), Vec3::X * 128., Vec3::Z * 64., Vec3::Y, Vec3::new(0.64, 0.63, 0.60));
    }

    /// Compute short-range occlusion once on the fixed room. Use the
    /// visible normals so a flat wall never shades itself on a slope.
    pub fn contact_shading(&mut self) {
        let normals = std::mem::take(&mut self.normals);
        let cam = self.camera;
        let point =
            |x: usize, y: usize, depth: f32| cam.ray_dir(x as f32 + 0.5, y as f32 + 0.5) * depth;
        self.visible_floor = vec![0; normals.len().div_ceil(64)];
        let offsets: [(f32, f32); 16] = std::array::from_fn(|k| {
            let angle = k as f32 * 2.399_963;
            let r = (k as f32 + 0.5) / 16.;
            (angle.cos() * r, angle.sin() * r)
        });
        for (i, normal) in normals.into_iter().enumerate() {
            let depth = self.buffer.zbuf[i];
            if !depth.is_finite() {
                continue;
            }
            let x = i % cam.w;
            let y = i / cam.w;
            let p = point(x, y, depth);
            if normal[1].unsigned_abs() >= 124 && (p.y + cam.eye.y - self.floor).abs() <= 0.001 {
                self.visible_floor[i / 64] |= 1u64 << (i % 64);
            }
            let n = Vec3::from(normal.map(|v| f32::from(v) / 127.));
            let px = (0.14 * cam.h as f32 / (cam.tan_half_y * depth)).min(135.);
            let mut occlusion = 0.;
            for (dx, dy) in offsets {
                let u = (x as i32 + (dx * px).round() as i32) as usize;
                let v = (y as i32 + (dy * px).round() as i32) as usize;
                if u >= cam.w || v >= cam.h {
                    continue;
                }
                let d = self.buffer.zbuf[v * cam.w + u];
                if (d - depth).abs() >= 0.36 {
                    continue;
                }
                let ray = point(u, v, d) - p;
                let dist = ray.length();
                if !(0.002..0.36).contains(&dist) {
                    continue;
                }
                occlusion += (n.dot(ray) / dist - 0.06).max(0.) * (1. - dist / 0.36);
            }
            let scale = (1. - 0.12 * occlusion).max(0.48);
            self.buffer.rgb[i] = self.buffer.rgb[i].map(|v| v * scale);
        }
    }

    /// Soft foot contact on the visible oak surface only. Use actual
    /// depth to exclude chair legs, tables and walls in front of it.
    pub fn floor_shade(&mut self, centre: Vec3, radius: f32, strength: f32) {
        if strength <= 0. {
            return;
        }
        let p = centre.with_y(self.floor);
        let extent = Vec3::new(radius, 0., radius);
        let cam = self.camera;
        let Some((l, t, r, b)) = cam.project_aabb(p - extent, p + extent) else {
            return;
        };
        for y in t..=b {
            for x in l..=r {
                let i = y * cam.w + x;
                let d = self.buffer.zbuf[i];
                if !d.is_finite() {
                    continue;
                }
                let q = cam.eye + d * cam.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
                if (q.y - self.floor).abs() > 0.001 {
                    continue;
                }
                let w = (1. - q.distance_squared(p) / (radius * radius)).max(0.);
                self.buffer.rgb[i] = self.buffer.rgb[i].map(|v| v * (1. - strength * w * w));
            }
        }
    }

    pub fn image(&self) -> Canvas {
        self.buffer.downsample_2x()
    }

    pub fn fixture(&mut self, mesh: &ParkAssetMesh, turn: Mat3, origin: Vec3) {
        let vertices: Vec<_> = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, pos)| Vertex {
                pos: origin + turn * Vec3::from(*pos),
                normal: turn * Vec3::from(mesh.normals[i]),
                uv: mesh.uvs[i].into(),
            })
            .collect();
        for part in &mesh.parts {
            let mat = &mesh.materials[part.material as usize];
            let start = part.first_index as usize;
            let indices = &mesh.indices[start..][..part.index_count as usize];
            self.triangles(
                &vertices,
                indices,
                Finish {
                    base: mat.base_color.into(),
                    skin: false,
                    cloth: None,
                    color: mat.albedo.as_ref(),
                    orm: mat.orm.as_ref(),
                    emission: Vec3::from(mat.emissive) * mat.emissive_strength,
                    cutoff: mat.alpha_cutoff,
                    roughness: mat.roughness,
                },
            );
        }
    }

    pub fn triangles(&mut self, vertices: &[Vertex], indices: &[u32], mat: Finish<'_>) {
        let camera = self.camera;
        let depth = |v: Vertex| (v.pos - camera.eye).dot(camera.forward);
        // Clip in camera space before division. A floor triangle can
        // extend behind the near plane even when most of it is visible.
        const NEAR: f32 = 0.125;
        for face in indices.chunks_exact(3) {
            let tri: [Vertex; 3] = std::array::from_fn(|i| vertices[face[i] as usize]);
            let z = tri.map(depth);
            if z.iter().all(|&d| d >= NEAR) {
                self.triangle(tri, &mat);
                continue;
            }
            let mut poly = [Vertex::default(); 4];
            let mut count = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if z[i] >= NEAR {
                    poly[count] = tri[i];
                    count += 1;
                }
                if (z[i] >= NEAR) != (z[j] >= NEAR) {
                    poly[count] = tri[i].lerp(tri[j], (NEAR - z[i]) / (z[j] - z[i]));
                    count += 1;
                }
            }
            for i in 2..count {
                self.triangle([poly[0], poly[i - 1], poly[i]], &mat);
            }
        }
    }

    fn triangle(&mut self, v: [Vertex; 3], mat: &Finish<'_>) {
        let [Some(a), Some(b), Some(c)] = v.map(|p| self.camera.project(p.pos)) else {
            return;
        };
        let p = Vec2::new(a.0, a.1);
        let q = Vec2::new(b.0, b.1);
        let r = Vec2::new(c.0, c.1);
        let lo = p.min(q).min(r).floor().max(Vec2::ZERO);
        let hi = p
            .max(q)
            .max(r)
            .ceil()
            .min(Vec2::new(self.buffer.w as f32, self.buffer.h as f32));
        let area = (q - p).perp_dot(r - p);
        if area.abs() < 1e-6 || lo.x >= hi.x || lo.y >= hi.y {
            return;
        }
        let inverse = Vec3::new(1. / a.2, 1. / b.2, 1. / c.2);
        let edge = |x: Vec2, y: Vec2| (y - x).perp() / area;
        let u = edge(q, r);
        let w = edge(r, p);
        for y in lo.y as usize..hi.y as usize {
            for x in lo.x as usize..hi.x as usize {
                let centre = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let a = u.dot(centre - q);
                let b = w.dot(centre - r);
                let t = Vec3::new(a, b, 1. - a - b);
                if t.min_element() < -1e-5 {
                    continue;
                }
                let t = t * inverse;
                let t = t / t.element_sum();
                let point = t.x * v[0].pos + t.y * v[1].pos + t.z * v[2].pos;
                let view = self.camera.eye - point;
                let distance = view.length();
                let i = y * self.buffer.w + x;
                if distance >= self.buffer.zbuf[i] {
                    continue;
                }
                let uv = t.x * v[0].uv + t.y * v[1].uv + t.z * v[2].uv;
                let tex = mat.color.map_or(Vec4::ONE, |m| texel(m, uv));
                if tex.w * mat.base.w < mat.cutoff {
                    continue;
                }
                let rgb = tex.truncate();
                let mut base = rgb * rgb * mat.base.truncate();
                if let Some((fabric, garment)) = mat.cloth {
                    base = Vec3::from_array(fabric.dye(garment, base.to_array()));
                }
                let orm = mat.orm.map_or(Vec4::ONE, |m| texel(m, uv));
                let mut n = (t.x * v[0].normal + t.y * v[1].normal + t.z * v[2].normal)
                    .normalize_or(Vec3::Y);
                let view = view / distance;
                let spec = (1. - mat.roughness * orm.y).clamp(0., 1.);
                let ambient = if mat.skin {
                    // A grazing interpolated normal can point away from the camera
                    // on a visible skin triangle. Flipping it lights the underside
                    // from above. Keep its orientation and omit the independent
                    // silhouette light used to separate props from the background.
                    shade_surface_with_rim(n, view, base.to_array(), 0.0, 0.08 * spec, 0.0)
                } else {
                    if n.dot(view) < 0. {
                        n = -n;
                    }
                    shade_surface(n, view, base.to_array(), 0.0, 0.08 * spec)
                };
                let ambient = Vec3::from(ambient);
                let mut light = ambient * Vec3::new(0.8, 0.86, 0.92);
                for lamp in &self.lights {
                    let ray = lamp.point - point;
                    let d2 = ray.length_squared().max(0.04);
                    let dir = ray / d2.sqrt();
                    let diffuse = n.dot(dir).max(0.);
                    if diffuse <= 0. {
                        continue;
                    }
                    let half = (dir + view).normalize_or_zero();
                    let glint = n.dot(half).max(0.).powi(24) * spec * 0.12;
                    light += (base * diffuse + Vec3::splat(glint)) * lamp.intensity / (d2 + 0.40);
                }
                self.buffer.rgb[i] = (light * orm.x + mat.emission).to_array();
                self.buffer.zbuf[i] = distance;
                if let Some(normal) = self.normals.get_mut(i) {
                    *normal = n.to_array().map(|a| (a * 127.).round() as i8);
                }
            }
        }
    }
}

/// Lens shift on the original supersampled image plane. The only
/// input is the current followed position. Holding the eye fixed keeps
/// listening, occlusion and room lighting consistent for the whole take.
pub(crate) struct FollowView {
    target: Vec3,
    current: Vec3,
}

impl Default for FollowView {
    fn default() -> Self {
        Self {
            target: Self::WIDE,
            current: Self::WIDE,
        }
    }
}

impl FollowView {
    // Normalized centre and the fraction of the sensor in use.
    const WIDE: Vec3 = Vec3::new(0.5, 0.5, 1.);

    pub fn advance(&mut self, panel: &Panel, feet: Option<Vec3>, dt: f32) {
        let camera = &panel.camera;
        let desired = feet
            .and_then(|p| camera.project(p + Vec3::Y))
            .map(|(x, y, depth)| {
                // Aim to show the actor plus a metre of context.
                // Preserve at least one source pixel per output pixel.
                let size = (3. / (2. * depth * camera.tan_half_y)).clamp(0.53, 1.);
                let centre = Vec2::new(x / camera.w as f32, y / camera.h as f32);
                if centre.min_element() < -0.02 || centre.max_element() > 1.02 {
                    return Self::WIDE;
                }
                let margin = Vec2::splat(0.5 * size);
                centre.clamp(margin, Vec2::ONE - margin).extend(size)
            })
            .unwrap_or(Self::WIDE);
        // Two cascaded low-pass filters avoid a jump when acquiring or
        // losing someone and do not look ahead at the resident's route.
        let blend = 1. - (-4.5 * dt.max(0.)).exp();
        self.target = self.target.lerp(desired, blend);
        self.current = self.current.lerp(self.target, blend);
    }

    pub fn image(&self, panel: &Panel) -> Canvas {
        let buffer = &panel.buffer;
        let size = Vec2::new(buffer.w as f32, buffer.h as f32);
        let scale = self.current.z * 2.;
        let start = (self.current.truncate() - Vec2::splat(0.5 * self.current.z)) * size
            + Vec2::splat(0.5 * (scale - 1.));
        let mut out = Canvas::new(buffer.w / 2, buffer.h / 2, [0; 3]);
        // Resolve in linear light before the same display transfer as
        // FrameBuf::downsample_2x. At full width this is its 2x2 box.
        let tap = |origin: f32, index: usize, extent: usize| {
            let at = (origin + index as f32 * scale).clamp(0., (extent - 1) as f32);
            let i = (at as usize).min(extent - 2);
            (i, at - i as f32)
        };
        let xs: Vec<_> = (0..buffer.w / 2)
            .map(|x| tap(start.x, x, buffer.w))
            .collect();
        for (y, row) in out.rgb.chunks_exact_mut(3 * (buffer.w / 2)).enumerate() {
            let (iy, ty) = tap(start.y, y, buffer.h);
            for (&(ix, tx), pixel) in xs.iter().zip(row.chunks_exact_mut(3)) {
                let offset = iy * buffer.w + ix;
                let horizontal =
                    |i: usize| Vec3::from(buffer.rgb[i]).lerp(Vec3::from(buffer.rgb[i + 1]), tx);
                let rgb = horizontal(offset).lerp(horizontal(offset + buffer.w), ty);
                pixel.copy_from_slice(&rgb.to_array().map(super::linear_to_srgb_u8));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grazing_skin_keeps_its_normal_and_ground_light_across_the_view_horizon() {
        let sample = |skin, normal| {
            let mut panel = Panel::new(Vec3::ZERO, -Vec3::Z, 60., 8, 8, vec![], 0.);
            let vertices = [
                Vec3::new(-1., -1., -1.),
                Vec3::new(1., -1., -1.),
                Vec3::new(0., 1., -1.),
            ].map(|pos| Vertex { pos, normal, uv: Vec2::ZERO });
            panel.triangles(&vertices, &[0, 1, 2], Finish {
                base: Vec4::ONE,
                skin,
                cloth: None,
                color: None,
                orm: None,
                emission: Vec3::ZERO,
                cutoff: 0.,
                roughness: 1.,
            });
            let i = 8 * panel.buffer.w + 8;
            (panel.normals[i], Vec3::from(panel.buffer.rgb[i]))
        };
        let (normal, light) = sample(true, -Vec3::Y);
        assert_eq!(normal, [0, -127, 0]);
        let ground = Vec3::new(0.24, 0.22, 0.20) * 0.78 * Vec3::new(0.8, 0.86, 0.92);
        assert!(light.distance(ground) < 1e-6);
        let (other_normal, other_light) = sample(true, Vec3::new(0., -1., 0.1).normalize());
        assert!(other_normal[1] < 0);
        assert!(other_light.distance(light) < 0.001);
        let (prop_normal, prop_light) = sample(false, -Vec3::Y);
        assert_eq!(prop_normal, [0, 127, 0]);
        assert!(prop_light.y > light.y);
    }

    #[test]
    fn follow_view_stays_in_the_sensor_and_loses_the_subject_smoothly() {
        let mut scene = Panel::new(Vec3::ZERO, -Vec3::Z, 60., 32, 18, vec![], 0.);
        for (i, p) in scene.buffer.rgb.iter_mut().enumerate() {
            *p = [(i % 4) as f32 / 4., 0., 0.5];
        }
        let mut lens = FollowView::default();
        assert_eq!(lens.image(&scene).rgb, scene.image().rgb);
        for target in [
            Some(Vec3::new(6., 0., -6.)),
            Some(Vec3::new(-6., 0., -6.)),
            None,
        ] {
            for _ in 0..90 {
                let last = lens.current;
                lens.advance(&scene, target, 1. / 30.);
                let c = lens.current;
                assert!(last.distance(c) < 0.05);
                assert!(c.z >= 0.5 && c.z <= 1.);
                assert!(c.truncate().min_element() >= 0.5 * c.z - 1e-6);
                assert!(c.truncate().max_element() <= 1. - 0.5 * c.z + 1e-6);
            }
            if target.is_some() {
                assert!(lens.current.z < 0.6);
            }
            assert_eq!(lens.image(&scene).rgb.len(), 32 * 18 * 3);
        }
        assert!(lens.current.distance(FollowView::WIDE) < 0.001);
    }
}
