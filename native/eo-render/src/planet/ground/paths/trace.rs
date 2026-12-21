//! One optional regional index-buffer tail. The BLAS index ranges stay in
//! the original prefix; only material queries consume the appended records.
use super::{MAX_PER_CELL, MAX_REFS, Paths, SCANS, SIDE, Stroke, cc0};
use crate::GpuContext;

const MAGIC: u32 = 0x454f_5046;
const VERSION: u32 = 1;
const GRID_FIXED: usize = 48 + SIDE * SIDE * 8;
const MEANS_WORDS: usize = 16;
const TRAILER_WORDS: usize = 5;
type Rows = [[f32; 4]; 4];

pub(in crate::planet) fn published_means(
    mats: &[cc0::LayerInfo], receipts: &[cc0::LayerStatus],
) -> [Option<[f32; 4]>; 4] {
    SCANS.map(|name| {
        let layer = cc0::layer_of(name)? as usize;
        let receipt = *receipts.get(layer)?;
        let info = mats.get(layer)?;
        if !receipt.ready()
            || matches!(receipt.source, cc0::LayerSource::Neutral | cc0::LayerSource::Unavailable)
            || !info.mean_rgb.iter().all(|v| (0.001..=1.).contains(v))
            || !(0.0..=1.0).contains(&info.mean_rough)
        {
            return None;
        }
        let [r, g, b] = info.mean_rgb;
        Some([r, g, b, info.mean_rough.clamp(0.65, 0.95)])
    })
}

// The raster cooker writes consecutive bounded cell spans. Check the exact
// byte contract before exposing the copy via a raw u32 storage binding.
fn valid_grid(bytes: &[u8]) -> bool {
    let Some(rows) = bytes.len().checked_sub(GRID_FIXED) else { return false };
    if rows % size_of::<Stroke>() != 0 || rows / size_of::<Stroke>() > MAX_REFS {
        return false;
    }
    let count = rows / size_of::<Stroke>();
    let axes: [f32; 12] = bytemuck::pod_read_unaligned(&bytes[..48]);
    if !axes.iter().all(|v| v.is_finite()) || axes[10] <= 0. {
        return false;
    }
    let mut end = 0usize;
    for cell in bytes[48..GRID_FIXED].chunks_exact(8) {
        let [start, len]: [u32; 2] = bytemuck::pod_read_unaligned(cell);
        if start as usize != end || len as usize > MAX_PER_CELL {
            return false;
        }
        end += len as usize;
        if end > count { return false; }
    }
    end == count && bytes[GRID_FIXED..].chunks_exact(size_of::<Stroke>()).all(|raw| {
        let s: Stroke = bytemuck::pod_read_unaligned(raw);
        s.ends.iter().chain(&s.data).all(|v| v.is_finite())
            && (s.data[3] != 0. || ((0.0..=3.0).contains(&s.data[2]) && s.data[2].fract() == 0.))
    })
}

pub(in crate::planet) struct TraceFinishTail {
    bytes: Vec<u8>,
    mean_offset: u64,
    classes: u32,
}

impl TraceFinishTail {
    pub(in crate::planet::ground) fn new(
        paths: &Paths, index_words: usize, heights: &[&[f32]], max_extra: usize,
        max_binding: u64,
    ) -> Option<Self> {
        let vertices = heights.iter().try_fold(0usize, |n, h| n.checked_add(h.len()))?;
        if vertices == 0 || index_words == 0 || paths.finishes == 0 {
            return None;
        }
        let vertex_bytes = vertices.checked_mul(size_of::<f32>())?;
        let mean_at = vertex_bytes.checked_add(paths.bytes.len())?;
        let extra = mean_at.checked_add((MEANS_WORDS + TRAILER_WORDS) * 4)?;
        let index_bytes = index_words.checked_mul(size_of::<u32>())?;
        let size = index_bytes.checked_add(extra)?;
        if extra > max_extra || size as u64 > max_binding || !valid_grid(&paths.bytes) {
            return None;
        }
        let trailer = [
            MAGIC, VERSION, u32::try_from(index_words).ok()?,
            u32::try_from(vertices).ok()?, u32::try_from(paths.bytes.len() / 4).ok()?,
        ];
        let mut bytes = Vec::with_capacity(extra);
        for slice in heights {
            if !slice.iter().all(|h| h.is_finite() && *h >= 0.) { return None; }
            bytes.extend_from_slice(bytemuck::cast_slice(slice));
        }
        bytes.extend_from_slice(&paths.bytes);
        // Zero roughness denotes an unavailable layer. No query becomes live
        // until a completed, verified CC0 publication has populated a row.
        bytes.resize(mean_at + MEANS_WORDS * 4, 0);
        bytes.extend_from_slice(bytemuck::bytes_of(&trailer));
        Some(Self {
            bytes,
            mean_offset: (index_bytes + mean_at) as u64,
            classes: paths.finishes,
        })
    }

    pub(in crate::planet) fn upload(self, ctx: &GpuContext, indices: &[u32]) -> Option<(wgpu::Buffer, TraceFinishUpload)> {
        let prefix = bytemuck::cast_slice(indices);
        let extra = self.bytes.len();
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("regional trace indices and surveyed finishes"),
            size: (prefix.len() + extra) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                | if ctx.ray_query { wgpu::BufferUsages::BLAS_INPUT } else { wgpu::BufferUsages::empty() },
            mapped_at_creation: true,
        });
        {
            let mut view = buffer.slice(..).get_mapped_range_mut().ok()?;
            view.slice(..prefix.len()).copy_from_slice(prefix);
            view.slice(prefix.len()..).copy_from_slice(&self.bytes);
        }
        buffer.unmap();
        let upload = TraceFinishUpload {
            queue: ctx.queue.clone(),
            buffer: buffer.clone(),
            mean_offset: self.mean_offset,
            bytes: extra as u64,
            classes: self.classes,
            rows: [[0.; 4]; 4],
            traces_at_update: 0,
            secondary_at_update: 0,
            updates: 0,
        };
        Some((buffer, upload))
    }
}

pub(in crate::planet) struct TraceFinishUpload {
    queue: wgpu::Queue,
    buffer: wgpu::Buffer,
    mean_offset: u64,
    bytes: u64,
    classes: u32,
    rows: Rows,
    traces_at_update: u64,
    secondary_at_update: u64,
    updates: u64,
}

impl TraceFinishUpload {
    pub(in crate::planet) fn bytes(&self) -> u64 { self.bytes }

    pub(in crate::planet) fn stage(
        &mut self, published: Option<&[Option<[f32; 4]>; 4]>, trace_frames: u64, secondary_frames: impl FnOnce() -> u64,
    ) -> bool {
        let rows = std::array::from_fn(|i| {
            if self.classes & (1 << i) == 0 { return [0.; 4]; }
            published.and_then(|means| means[i]).unwrap_or([0.; 4])
        });
        if rows == self.rows { return false; }
        self.queue.write_buffer(&self.buffer, self.mean_offset, bytemuck::bytes_of(&rows));
        self.rows = rows;
        self.traces_at_update = trace_frames;
        self.secondary_at_update = secondary_frames();
        self.updates += 1;
        true
    }

    pub(in crate::planet) fn status(&self, live: bool, frames: u64, secondary_frames: u64) -> serde_json::Value {
        let scans = SCANS.iter().zip(self.rows).filter_map(|(name, row)| {
            (row[3] > 0.).then(|| serde_json::json!({"name": name, "linear_rgb_and_roughness": row}))
        }).collect::<Vec<_>>();
        let traces = frames.saturating_sub(self.traces_at_update);
        let secondary = secondary_frames.saturating_sub(self.secondary_at_update);
        serde_json::json!({
            "attached": true,
            "active": live && !scans.is_empty() && traces != 0 && secondary != 0,
            "published_scans": scans,
            "bytes": self.bytes,
            "updates": self.updates,
            "traced_submissions_since_refresh": traces,
            "secondary_pass_submissions_since_refresh": secondary,
            "scope": "Barycentric terrain-hit material means. Counts show availability and traced draws, not hit/pixel coverage.",
        })
    }
}

pub(crate) fn trace_query_shader() -> String {
    let mut shader = super::query_shader();
    shader.push_str(&format!(
        "\nconst RT_PATH_MAGIC: u32 = {MAGIC}u;\nconst RT_PATH_VERSION: u32 = {VERSION}u;\nconst RT_PATH_MEANS: u32 = {MEANS_WORDS}u;\nconst RT_PATH_TRAILER: u32 = {TRAILER_WORDS}u;\nconst RT_PATH_GRID_FIXED: u32 = {}u;\n",
        GRID_FIXED / 4
    ));
    shader.push_str(&format!("\nconst RT_PATH_DRY_M: f32 = {};\n", super::super::DRY_M));
    shader.push_str(crate::wgsl!("trace.wgsl"));
    shader
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{PathFinish, SurveyedPath};
    use eo_data::planet::{GeoPos, LocalFrame};
    use wgpu::util::DeviceExt;

    fn grid() -> Paths {
        let frame = LocalFrame::at(GeoPos::new(-35.278, 149.1, 0.).unwrap());
        let lot = [[4., 4.], [18., 4.], [18., 18.], [4., 18.], [4., 4.]];
        let line = [[1., 12.], [38., 12.]];
        let paths = [SurveyedPath { key: 1, points: &line, width_m: 2., finish: PathFinish::Concrete }];
        let grid = Paths::with_parking(frame, frame, &paths, &[], &[], &[(2, &lot)]).unwrap();
        assert_eq!(grid.parking, [2]);
        grid
    }

    #[test]
    fn regional_trace_finish_tail_bounded_and_exact() {
        let mut grid = grid();
        let heights: &[&[f32]] = &[&[1., 2., 3.], &[0., 0., 0.]];
        let packed = TraceFinishTail::new(&grid, 6, heights, 1 << 20, 1 << 20).unwrap();
        let at = 6 * size_of::<f32>();
        let bytes = at + grid.bytes.len() + (MEANS_WORDS + TRAILER_WORDS) * 4;
        assert_eq!(packed.bytes.len(), bytes);
        assert_eq!(&packed.bytes[..at], bytemuck::cast_slice::<f32, u8>(&[1f32, 2., 3., 0., 0., 0.]));
        assert_eq!(&packed.bytes[at..at + grid.bytes.len()], &grid.bytes);
        assert_eq!(packed.mean_offset, (6 * 4 + at + grid.bytes.len()) as u64);
        assert_eq!(packed.classes, 3);
        assert!(TraceFinishTail::new(&grid, 6, heights, bytes - 1, 1 << 20).is_none());
        assert!(TraceFinishTail::new(&grid, 6, heights, bytes, (bytes + 23) as u64).is_none());
        assert!(TraceFinishTail::new(&grid, 6, &[&[f32::NAN]], bytes, 1 << 20).is_none());
        grid.bytes[52..56].copy_from_slice(&((MAX_PER_CELL + 1) as u32).to_ne_bytes());
        assert!(TraceFinishTail::new(&grid, 6, heights, bytes, 1 << 20).is_none());
    }

    #[test]
    fn regional_trace_finish_means_require_real_backing_and_finite_values() {
        let layers = cc0::material_layers();
        let mut mats = vec![cc0::LayerInfo::default(); layers];
        let mut receipts = vec![cc0::LayerStatus::default(); layers];
        let asphalt = cc0::layer_of(SCANS[0]).unwrap() as usize;
        let concrete = cc0::layer_of(SCANS[1]).unwrap() as usize;
        mats[asphalt].mean_rgb = [0.1, 0.11, 0.12];
        mats[asphalt].mean_rough = 0.8;
        mats[concrete].mean_rgb = [0.3, 0.4, 0.5];
        mats[concrete].mean_rough = f32::NAN;
        receipts[asphalt] = cc0::LayerStatus::full(4096);
        receipts[concrete] = cc0::LayerStatus::full(4096);
        assert_eq!(published_means(&mats, &receipts), [Some([0.1, 0.11, 0.12, 0.8]), None, None, None]);
        receipts[asphalt] = cc0::LayerStatus { source: cc0::LayerSource::Neutral, resolution: None };
        assert_eq!(published_means(&mats, &receipts), [None; 4]);
    }

    const POINTS: &str = r#"
const A: vec3f = vec3f(0., -150., 0.);
const B: vec3f = vec3f(40., 120., 0.);
const C: vec3f = vec3f(0., 900., 40.);
fn probe_bary(i: u32) -> vec2f {
    if (i == 1u) { return vec2f(0.25, 0.30); }
    if (i == 2u) { return vec2f(0.50, 0.45); }
    return vec2f(0.25, 0.25);
}
"#;

    fn read_probes(ctx: &GpuContext, shader: String, input: &wgpu::Buffer, count: u32, rows: u64) -> Vec<[f32; 4]> {
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("regional mapped finish probe"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("probe"),
            compilation_options: Default::default(), cache: None,
        });
        let size = u64::from(count) * rows * 16;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read).unwrap())
    }

    #[test]
    fn regional_trace_finish_gpu_shared_parking_path_mask_and_rollback() {
        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP regional mapped finish GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let grid = grid();
        let indices = [0u32, 1, 2, 0, 1, 2];
        let heights: &[&[f32]] = &[&[1000., 2000., 3000.], &[0., 0., 0.]];
        let packed = TraceFinishTail::new(&grid, indices.len(), heights, 1 << 20, 1 << 20).unwrap();
        let (buffer, mut upload) = packed.upload(&ctx, &indices).unwrap();
        let rt = trace_query_shader() + POINTS + r#"
@group(0) @binding(0) var<storage, read> rt_idx: array<u32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) i: vec3u) {
    let bary = probe_bary(i.x);
    let point = A + (B - A) * bary.x + (C - A) * bary.y;
    let ids = select(vec3u(0u, 1u, 2u), vec3u(3u, 4u, 5u), i.x == 3u);
    let eye = point + select(vec3f(0., 2., 0.), vec3f(2000., 2., 0.), i.x == 4u);
    let f = rt_terrain_finish(select(ids, vec3u(100u), i.x == 5u), A, B, C, bary, eye);
    result[2u * i.x] = f.mean;
    result[2u * i.x + 1u] = vec4f(f.cover, f32(rt_idx[0]), f32(rt_idx[1]), f32(rt_idx[2]));
}
"#;
        let baseline = read_probes(&ctx, rt.clone(), &buffer, 6, 2);
        assert!(baseline.chunks_exact(2).all(|p| p[0] == [0.; 4] && p[1] == [0., 0., 1., 2.]));
        let asphalt = [0.12, 0.1, 0.08, 0.8];
        let concrete = [0.4, 0.5, 0.6, 0.75];
        assert!(upload.stage(Some(&[Some(asphalt), Some(concrete), None, None]), 0, || 0));
        let got = read_probes(&ctx, rt.clone(), &buffer, 6, 2);

        let raster = super::super::query_shader() + crate::wgsl!("../paths_table.wgsl") + POINTS + r#"
@group(0) @binding(0) var<storage, read> ground_paths: GroundPaths;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) i: vec3u) {
    let bary = probe_bary(i.x);
    let point = A + (B - A) * bary.x + (C - A) * bary.y;
    let height = 1000. + 1000. * bary.x + 2000. * bary.y;
    let table = PathTable(0u, 0u);
    let q = path_mask(table, path_uv_m(table, point, height), 0.01, vec4i(0, 1, -1, -1));
    result[i.x] = vec4f(f32(q.layer), q.line, q.asphalt, select(0., 1., q.use_asphalt));
}
"#;
        let raster_buffer = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: &grid.bytes, usage: wgpu::BufferUsages::STORAGE,
        });
        let mask = read_probes(&ctx, raster, &raster_buffer, 3, 1);
        assert_eq!(mask, [[-1., 0., 1., 1.], [1., 1., 0., 0.], [-1., 0., 0., 0.]]);
        assert_eq!(got[0], asphalt);
        assert_eq!(got[2], concrete);
        assert_eq!([got[1][0], got[3][0]], [1., 1.]);
        assert!(got[4..].chunks_exact(2).all(|p| p[0] == [0.; 4] && p[1] == [0., 0., 1., 2.]));

        // Losing the line's scan exposes the same parking underneath it.
        assert!(upload.stage(Some(&[Some(asphalt), None, None, None]), 1, || 1));
        let partial = read_probes(&ctx, rt.clone(), &buffer, 6, 2);
        assert_eq!(partial[2], asphalt);
        assert_eq!(partial[3][0], 1.);
        assert!(upload.stage(None, 2, || 2));
        assert!(!upload.stage(None, 3, || panic!("unchanged rows queried submission counters")));
        assert_eq!(read_probes(&ctx, rt, &buffer, 6, 2), baseline);
    }
}
