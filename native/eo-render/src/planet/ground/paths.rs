//! Surveyed ground finishes in one package-local metric frame. A grid on
//! the cut gives the fragment one short list. The triangles, contact height
//! and trace scene stay identical to the walked terrain.

use super::{Scene, cc0};
use eo_data::planet::LocalFrame;
use glam::Vec2;
use wgpu::util::DeviceExt;

const SIDE: usize = 64;
const MAX_PER_CELL: usize = 64;
const MAX_REFS: usize = 65536;
const MAX_SEGMENTS: usize = 4096;
const SCANS: [&str; 4] = [
    "clean_asphalt",
    "concrete_floor_worn_001",
    "patterned_concrete_pavers",
    "gravel_floor_03",
];

#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum PathFinish {
    Asphalt,
    Concrete,
    Pavers,
    Gravel,
}

/// Local coordinates in the source survey, east and south, in metres.
pub struct SurveyedPath<'a> {
    pub key: u64,
    pub points: &'a [[f64; 2]],
    pub width_m: f64,
    pub finish: PathFinish,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stroke {
    ends: [f32; 4],
    data: [f32; 4],
}

pub(super) struct Paths {
    bytes: Vec<u8>,
    ways: Vec<u64>,
    segments: usize,
    finishes: u32,
}

fn projection(from: LocalFrame, survey: LocalFrame) -> [[f32; 4]; 2] {
    let origin = survey.local(from.world([0.; 3]));
    let cols = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|v| survey.local(from.world(v)));
    [0, 2].map(|i| {
        let [x, y, z] = cols.map(|p| (p[i] - origin[i]) as f32);
        [x, y, z, origin[i] as f32]
    })
}

impl Paths {
    fn new(
        frame: LocalFrame,
        survey: LocalFrame,
        mut paths: Vec<SurveyedPath<'_>>,
    ) -> Option<Self> {
        if paths.is_empty() || paths.len() > MAX_SEGMENTS {
            return None;
        }
        // Do not carry a projected local map across the globe or the antipode.
        let anchor = survey.local(frame.world([0.; 3]));
        if anchor
            .into_iter()
            .any(|v| !v.is_finite() || v.abs() > 8192.)
        {
            return None;
        }
        paths.sort_unstable_by_key(|p| p.key);
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = Vec2::splat(f32::NEG_INFINITY);
        let mut strokes = Vec::new();
        let mut ways = Vec::new();
        let mut finishes = 0;
        for path in paths {
            if !(0.1..=32.).contains(&path.width_m)
                || path.points.len() < 2
                || path.points.len() - 1 > MAX_SEGMENTS - strokes.len()
                || ways.last() == Some(&path.key)
            {
                return None;
            }
            let before = strokes.len();
            for pair in path.points.windows(2) {
                let a = Vec2::from_array(pair[0].map(|v| v as f32));
                let b = Vec2::from_array(pair[1].map(|v| v as f32));
                if !a.is_finite() || !b.is_finite() || a.abs().max(b.abs()).max_element() > 4096. {
                    return None;
                }
                let d = b - a;
                let l2 = d.length_squared();
                if l2 < 0.0001 {
                    continue;
                }
                let radius = path.width_m as f32 * 0.5;
                let pad = Vec2::splat(radius + 1.);
                let min = a.min(b) - pad;
                let max = a.max(b) + pad;
                lo = lo.min(min);
                hi = hi.max(max);
                strokes.push((
                    min,
                    max,
                    Stroke {
                        ends: [a.x, a.y, d.x, d.y],
                        data: [radius, l2.recip(), path.finish as u32 as f32, 0.],
                    },
                ));
            }
            if strokes.len() > before {
                ways.push(path.key);
                finishes |= 1 << path.finish as u32;
            }
        }
        if strokes.is_empty() {
            return None;
        }
        let step = ((hi - lo).max_element() / SIDE as f32).ceil().max(8.);
        let cell = |v: Vec2| {
            ((v - lo) / step)
                .min(Vec2::splat((SIDE - 1) as f32))
                .as_uvec2()
        };
        let mut lists = vec![Vec::new(); SIDE * SIDE];
        let mut total = 0;
        for &(min, max, stroke) in &strokes {
            let a = cell(min);
            let b = cell(max);
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let list = &mut lists[y as usize * SIDE + x as usize];
                    if list.len() == MAX_PER_CELL || total == MAX_REFS {
                        return None;
                    }
                    list.push(stroke);
                    total += 1;
                }
            }
        }
        let mut bytes = Vec::with_capacity(48 + 8 * lists.len() + size_of::<Stroke>() * total);
        bytes.extend_from_slice(bytemuck::bytes_of(&projection(frame, survey)));
        bytes.extend_from_slice(bytemuck::bytes_of(&[lo.x, lo.y, step.recip(), 0.]));
        let mut start = 0u32;
        for list in &lists {
            let count = list.len() as u32;
            bytes.extend_from_slice(bytemuck::bytes_of(&[start, count]));
            start += count;
        }
        for list in lists {
            bytes.extend_from_slice(bytemuck::cast_slice(&list));
        }
        Some(Self {
            bytes,
            ways,
            segments: strokes.len(),
            finishes,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes.len() + size_of_val(&self.ways[..])
    }

    pub(super) fn upload(&self, d: &wgpu::Device) -> Option<Bindings> {
        let limits = d.limits();
        if limits.max_storage_buffers_per_shader_stage < 18
            || limits.max_bind_groups < 3
            || limits.max_uniform_buffers_per_shader_stage < 6
            || u64::from(limits.max_storage_buffer_binding_size) < self.bytes.len() as u64
        {
            return None;
        }
        let label = Some("regional surveyed paths");
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label,
            contents: &self.bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let fallback = Bindings::group(d, &layout, &buffer, [-1; 4]);
        Some(Bindings {
            layout,
            buffer,
            fallback,
            ready: Default::default(),
        })
    }

    pub(super) fn status(&self, r: &crate::Renderer) -> serde_json::Value {
        let sources = SCANS
            .iter()
            .enumerate()
            .filter(|(i, _)| self.finishes & (1 << i) != 0)
            .map(|(_, name)| {
                let layer = cc0::layer_of(name);
                serde_json::json!({
                    "name": name, "layer": layer,
                    "backing": layer.map(|id| r.cc0.material_layer_status(id).json()),
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "ways": self.ways, "segments": self.segments,
            "grid_bytes": self.bytes.len(), "scans": sources,
        })
    }
}

pub(in crate::planet) struct Bindings {
    pub(in crate::planet) layout: wgpu::BindGroupLayout,
    buffer: wgpu::Buffer,
    fallback: wgpu::BindGroup,
    ready: std::sync::OnceLock<wgpu::BindGroup>,
}

impl Bindings {
    fn group(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        ids: [i32; 4],
    ) -> wgpu::BindGroup {
        let label = Some("published regional path layers");
        let layers = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label,
            contents: bytemuck::bytes_of(&ids),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: layers.as_entire_binding(),
                },
            ],
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.buffer.size() + 16 + 16 * u64::from(self.ready.get().is_some())
    }

    pub(super) fn bind(&self, pass: &mut wgpu::RenderPass<'_>, renderer: &crate::Renderer) {
        // The early two-scan array cannot answer these logical layer IDs.
        // After publication the renderer's material receipts are immutable.
        let group = if renderer.cc0.is_on() {
            self.ready.get_or_init(|| {
                let ids = SCANS.map(|name| {
                    cc0::layer_of(name)
                        .filter(|&id| renderer.cc0.material_layer_status(id).ready())
                        .map_or(-1, |id| id as i32)
                });
                Self::group(&renderer.look.device, &self.layout, &self.buffer, ids)
            })
        } else {
            &self.fallback
        };
        pass.set_bind_group(2, group, &[]);
    }
}

impl Scene {
    /// A cut either publishes a complete bounded grid or keeps its ordinary
    /// ground intact. No second walk or ray surface is introduced.
    pub fn with_surveyed_paths(mut self, survey: LocalFrame, paths: Vec<SurveyedPath<'_>>) -> Self {
        if let Some(surface) = &mut self.surface {
            surface.paths_requested = paths.len();
            surface.paths = Paths::new(self.frame, survey, paths);
        }
        self
    }

    pub fn surveyed_paths(&self) -> &[u64] {
        self.surface
            .as_ref()
            .and_then(|s| s.paths.as_ref())
            .map_or(&[], |p| p.ways.as_slice())
    }
}

pub(super) fn shader() -> String {
    let cells = SIDE * SIDE;
    let mut src = format!("\nconst PATH_SIDE = {SIDE}u;\nconst PATH_CELLS = {cells}u;\n");
    let vt = crate::virtual_texture::enabled();
    if vt {
        src.push_str(&format!(
            "const CC0_MAT_LAYERS = {}u;\n",
            cc0::material_layers()
        ));
        src.push_str(&crate::virtual_texture::shader());
    }
    src.push_str("\nfn path_tap(uv: vec2f, dx: vec2f, dy: vec2f, layer: i32) -> Cc0Tap {\n");
    if vt {
        src.push_str("if (vt_layer(layer)) { return vt_tap(uv, dx * cc0_grad_scale(), dy * cc0_grad_scale(), layer); }\n");
    }
    src.push_str("return cc0_tap_raw(uv, dx, dy, layer);\n}\n");
    src.push_str(crate::wgsl!("paths.wgsl"));
    src
}

pub(super) const FINISH: &str = r#"
        if (!early) {
            let path = path_sample(v.eye_ray + look.cam_pos.xyz, transpose(basis) * dx, transpose(basis) * dy, v.height_m);
            if (path.cover > 0.) {
                let w = weight * path.cover;
                let top = normalize(n0 + (path.slope - n0 * dot(n0, path.slope)));
                n = normalize(mix(n, top, w));
                albedo = mix(albedo, path.albedo, w);
                rough = mix(rough, path.rough, w);
                ao = mix(ao, path.ao, w);
            }
        }
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::planet::GeoPos;

    fn frame(lon: f64) -> LocalFrame {
        LocalFrame::at(GeoPos::new(-35.278, lon, 0.).unwrap())
    }

    fn line(key: u64, points: &[[f64; 2]]) -> SurveyedPath<'_> {
        SurveyedPath {
            key,
            points,
            width_m: 2.,
            finish: PathFinish::Concrete,
        }
    }

    fn sample(paths: &Paths, point: Vec2) -> f32 {
        let bytes = paths.bytes.as_slice();
        let [x, y, inverse, _]: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[32..48]);
        let cell = ((point - Vec2::new(x, y)) * inverse).floor();
        if cell.min_element() < 0. || cell.max_element() >= SIDE as f32 {
            return f32::NEG_INFINITY;
        }
        let offset = 48 + (cell.y as usize * SIDE + cell.x as usize) * 8;
        let [index, count]: [u32; 2] = bytemuck::pod_read_unaligned(&bytes[offset..offset + 8]);
        (index..index + count)
            .map(|idx| {
                let at = 48 + 8 * SIDE * SIDE + idx as usize * 32;
                let s: Stroke = bytemuck::pod_read_unaligned(&bytes[at..at + 32]);
                let [x, y, dx, dy] = s.ends;
                let d = Vec2::new(dx, dy);
                let p = point - Vec2::new(x, y);
                s.data[0] - (p - d * (p.dot(d) * s.data[1]).clamp(0., 1.)).length()
            })
            .fold(f32::NEG_INFINITY, f32::max)
    }

    #[test]
    fn surveyed_paths_keep_metric_width_across_cells_and_rebase() {
        let source = frame(149.1186);
        let next = frame(149.1260);
        let pts = [[-20., 0.], [-20., 0.], [90., 0.], [90., -30.]];
        let paths = Paths::new(next, source, vec![line(1, &pts)]).unwrap();
        assert_eq!(paths.ways, [1]);
        assert_eq!(paths.segments, 2);
        for x in -20..=90 {
            let local = next.local(source.world([x as f64, 0., 0.]));
            let p = glam::Vec3::from_array(local.map(|c| c as f32)).extend(1.);
            let q = Vec2::from_array([0, 16].map(|i| {
                let row: [f32; 4] = bytemuck::pod_read_unaligned(&paths.bytes[i..i + 16]);
                glam::Vec4::from_array(row).dot(p)
            }));
            assert!((q - Vec2::new(x as f32, 0.)).length() < 0.001);
            assert!(sample(&paths, q) > 0.999);
            assert!(sample(&paths, q + Vec2::Y * 1.04) < 0.);
            assert!(sample(&paths, q + Vec2::Y * 0.96) > 0.);
        }
        assert!(sample(&paths, Vec2::new(90., -31.05)) < 0.);
    }

    #[test]
    fn surveyed_paths_decline_invalid_or_overloaded_cuts_atomically() {
        let f = frame(149.1);
        let p = [[1., 0.], [10., 0.]];
        assert!(Paths::new(f, f, vec![line(1, &p), line(1, &p)]).is_none());
        assert!(Paths::new(f, frame(-31.), vec![line(1, &p)]).is_none());
        assert!(
            Paths::new(
                f,
                f,
                vec![line(1, &p), line(2, &[[0., f64::NAN], [1., 2.]])]
            )
            .is_none()
        );
        let coincident = |n| (0..n).map(|i| line(i as u64 + 1, &p)).collect();
        assert!(Paths::new(f, f, coincident(MAX_PER_CELL)).is_some());
        assert!(Paths::new(f, f, coincident(MAX_PER_CELL + 1)).is_none());
    }
}
