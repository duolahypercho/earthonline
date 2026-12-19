//! (`--scale-card`) The scene depth of the last frame, read back to the CPU,
//! and what the card reads from it: where a pixel's surface stands in the
//! world, and whether a point is in view (in the frame and not behind
//! something nearer).
//!
//! The frame must have been drawn with `Renderer::set_keep_depth(true)` (a
//! frame otherwise may discard its depth). The depth is reversed-Z (near 1,
//! far 0) through the camera's own projection (eo-render `Camera::proj`).

use anyhow::{Result, ensure};
use eo_render::camera::Camera;
use eo_render::{GpuContext, Renderer, read_mapped, wgpu};
use glam::{DMat4, DVec2, DVec3, DVec4};

const SHADER: &str = r#"
@group(0) @binding(0) var depth_tex: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let size = textureDimensions(depth_tex);
    if (g.x >= size.x || g.y >= size.y) { return; }
    out_buf[g.y * size.x + g.x] = textureLoad(depth_tex, vec2<i32>(g.xy), 0);
}
"#;

/// One frame's depth, row-major from the top-left pixel, with the camera it was drawn with.
pub struct Depth {
    pub w: u32,
    pub h: u32,
    pub d: Vec<f32>,
    cam: Camera,
    inv: DMat4,
}

/// Read the depth the scene was drawn into last frame (`depth`: the bench's
/// target; the renderer's own scaled target instead when it renders scaled).
pub fn read(ctx: &GpuContext, renderer: &Renderer, depth: &wgpu::TextureView, cam: &Camera) -> Result<Depth> {
    read_view(ctx, renderer.scene_depth(depth), cam)
}

/// Read one single-sample depth layer. The caller supplies its projection.
pub(crate) fn read_view(ctx: &GpuContext, view: wgpu::TextureView, cam: &Camera) -> Result<Depth> {
    let tex = view.texture();
    ensure!(tex.sample_count() == 1, "the scene depth is multisampled (--msaa {}): not read back", tex.sample_count());
    let (w, h) = (tex.width(), tex.height());
    let dev = &ctx.device;
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("depth-probe"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let cs = wgpu::ShaderStages::COMPUTE;
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("depth-probe-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: cs,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: cs,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("depth-probe"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("depth-probe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = w as u64 * h as u64 * 4;
    let storage = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("depth-probe-out"), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let readback = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("depth-probe-read"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("depth-probe-bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: storage.as_entire_binding() }],
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("depth-probe"), timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    enc.copy_buffer_to_buffer(&storage, 0, &readback, 0, bytes);
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &readback)?;
    Ok(Depth::new(w, h, bytemuck::pod_collect_to_vec(&raw), *cam))
}

impl Depth {
    pub fn new(w: u32, h: u32, d: Vec<f32>, cam: Camera) -> Self {
        Self { w, h, d, cam, inv: view_proj(&cam).inverse() }
    }

    /// The raw depth at pixel (x, y), None off the frame.
    pub fn at(&self, x: i64, y: i64) -> Option<f64> {
        (x >= 0 && y >= 0 && x < self.w as i64 && y < self.h as i64).then(|| self.d[(y as usize) * self.w as usize + x as usize] as f64)
    }

    /// The pixel a world point falls on (fractional), and its distance along the view axis; None behind the lens.
    pub fn project(&self, p: DVec3) -> Option<(DVec2, f64)> {
        let c = view_proj(&self.cam) * DVec4::new(p.x, p.y, p.z, 1.0);
        if c.w <= 1e-6 {
            return None;
        }
        let (nx, ny) = (c.x / c.w, c.y / c.w);
        Some((DVec2::new((nx + 1.0) * 0.5 * self.w as f64, (1.0 - ny) * 0.5 * self.h as f64), c.w))
    }

    /// The world point the depth at pixel (x, y) stands for; None on the sky (depth 0).
    pub fn world(&self, x: i64, y: i64) -> Option<DVec3> {
        let d = self.at(x, y)?;
        if d <= 0.0 {
            return None;
        }
        let nx = (x as f64 + 0.5) / self.w as f64 * 2.0 - 1.0;
        let ny = 1.0 - (y as f64 + 0.5) / self.h as f64 * 2.0;
        let p = self.inv * DVec4::new(nx, ny, d, 1.0);
        Some(p.truncate() / p.w)
    }

    /// The distance along the view axis of the surface at pixel (x, y) (infinite on the sky).
    pub fn view_z(&self, x: i64, y: i64) -> Option<f64> {
        let d = self.at(x, y)?;
        Some(linear(&self.cam, d))
    }

    /// Whether `p` is in view: in the frame and not behind a surface nearer
    /// than it by more than `slack` metres (plus 1 % of its distance).
    pub fn sees(&self, p: DVec3, slack: f64) -> bool {
        let Some((px, z)) = self.project(p) else { return false };
        let (x, y) = (px.x.floor() as i64, px.y.floor() as i64);
        let Some(surf) = self.view_z(x, y) else { return false };
        surf >= z - (slack + 0.01 * z)
    }

    /// The share of `pts` in view (0 with none).
    pub fn seen_share(&self, pts: &[DVec3], slack: f64) -> f64 {
        if pts.is_empty() {
            return 0.0;
        }
        pts.iter().filter(|p| self.sees(**p, slack)).count() as f64 / pts.len() as f64
    }
}

/// The camera's view-projection in f64 (its eye far from the origin keeps its precision).
fn view_proj(cam: &Camera) -> DMat4 {
    let f = cam.forward().as_dvec3();
    let up = if cam.roll == 0.0 { DVec3::Y } else { cam.up().as_dvec3() };
    let view = glam::dcamera::rh::view::look_to_mat4(cam.eye.as_dvec3(), f, up);
    // reversed-Z as eo-render `Camera::proj` (far given as the near plane); the jitter is left out (under a pixel)
    let proj = glam::dcamera::rh::proj::directx::perspective(f64::from(cam.fov_y_deg).to_radians(), cam.aspect as f64, cam.far as f64, cam.near as f64);
    proj * view
}

/// The view-axis distance of a reversed-Z depth `d` (eo-render `Camera::proj`: near 1, far 0).
pub fn linear(cam: &Camera, d: f64) -> f64 {
    let (n, f) = (cam.near as f64, cam.far as f64);
    if d <= 0.0 {
        return f64::INFINITY;
    }
    n * f / (n + d * (f - n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam() -> Camera {
        let mut c = Camera::new(glam::Vec3::new(-6720.4, 49.9, 2823.5), -1.77, 0.12, 16.0 / 9.0);
        c.fov_y_deg = 41.0;
        c.far = 6000.0;
        c
    }

    #[test]
    fn a_point_projected_and_unprojected_comes_back() {
        let c = cam();
        let (w, h) = (1920u32, 1080u32);
        let p = c.eye.as_dvec3() + c.forward().as_dvec3() * 9.0 + c.right().as_dvec3() * 1.3 - DVec3::Y * 1.1;
        let mut dm = Depth::new(w, h, vec![0.0; (w * h) as usize], c);
        let (px, z) = dm.project(p).unwrap();
        // the depth of p as the projection writes it
        let clip = view_proj(&c) * DVec4::new(p.x, p.y, p.z, 1.0);
        let d = clip.z / clip.w;
        assert!(d > 0.0 && d < 1.0, "{d}");
        assert!((linear(&c, d) - z).abs() < 1e-6, "{} {z}", linear(&c, d));
        let (x, y) = (px.x.floor() as i64, px.y.floor() as i64);
        dm.d[(y as usize) * w as usize + x as usize] = d as f32;
        let back = dm.world(x, y).unwrap();
        // within the pixel's footprint at 9 m (about 7 mm a pixel)
        assert!(back.distance(p) < 0.02, "{back} {p}");
        assert!(dm.sees(p, 0.05));
        assert!(!dm.sees(p + (p - c.eye.as_dvec3()).normalize() * 2.0, 0.05), "a point 2 m behind the surface on its line of sight is hidden");
    }

    #[test]
    fn the_f64_projection_matches_the_renderers() {
        let c = cam();
        let p = c.eye + c.forward() * 20.0 + glam::Vec3::new(0.7, -1.2, 0.4);
        let a = c.view_proj() * p.extend(1.0);
        let b = view_proj(&c) * p.as_dvec3().extend(1.0);
        assert!(((a.x / a.w) as f64 - b.x / b.w).abs() < 1e-3 && ((a.y / a.w) as f64 - b.y / b.w).abs() < 1e-3, "{a} {b}");
        assert!(((a.z / a.w) as f64 - b.z / b.w).abs() < 1e-4);
    }
}
