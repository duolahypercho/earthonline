//! `--vt-resolved-table`: a page lookup is one read of the table.
//!
//! The ordinary table holds a page's own slot or nothing, so the shader walks from mip to mip until
//! it meets a resident ancestor. Each step waits for the read before it, and a road pixel makes
//! dozens of lookups. Here the walk is done on the CPU, once, when the table is published: a word
//! names the page that serves its page, itself or the nearest resident ancestor. The shader then
//! looks up both mips of a tap at once, and reads both, two anisotropic samples at a time.
//!
//! The addresses, the filter's samples, their order and the page requests are the ordinary ones.
use super::{GRID, Layout, MIP_GRID, MIP_START};
use eo_assets::virtual_texture as vt;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--vt-resolved-table", "--no-vt-resolved-table"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--vt-resolved-table" => true,
        "--no-vt-resolved-table" => false,
        _ => on,
    })
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

/// Constant for the process: the shaders' text and the words they read go together.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

// A word, from the low bit: 5 bits column and 5 bits row in the slice's grid, 8 bits slice, 1 bit
// for the second physical level, 4 bits for how many mips below the last the serving page lies,
// 1 bit when the page itself is resident. Zero is what an empty table gives: the last mip in slot 0,
// and a miss. virtual_texture.wgsl `vt_address` reads it.
const ROW: u32 = 5;
const SLICE: u32 = 10;
const EXTRA: u32 = 18;
const MIP: u32 = 19;
pub(super) const RESIDENT: u32 = 1 << 23;
const _: () = assert!(GRID <= 1 << ROW && MIP_GRID <= 1 << ROW && vt::LEVELS <= 16);

fn word(layout: Layout, slot: usize, mip: usize) -> u32 {
    let extra = layout.extra_level && slot >= MIP_START;
    let (grid, slot) = if extra { (MIP_GRID, slot - MIP_START) } else { (GRID, slot) };
    let (slice, place) = (slot / (grid * grid), slot % (grid * grid));
    (place % grid) as u32
        | ((place / grid) as u32) << ROW
        | (slice as u32) << SLICE
        | u32::from(extra) << EXTRA
        | ((vt::LEVELS - 1 - mip) as u32) << MIP
        | RESIDENT
}

/// One scan's words from its pages' slots (slot + 1, zero for a miss), coarse to fine.
fn resolve(layout: Layout, slots: &[u32], words: &mut [u32]) {
    let mut above = 0;
    for mip in (vt::TAIL..vt::LEVELS).rev() {
        let id = vt::FINE + mip - vt::TAIL;
        above = if slots[id] != 0 { word(layout, slots[id] as usize - 1, mip) } else { above & !RESIDENT };
        words[id] = above;
    }
    for mip in (0..vt::TAIL).rev() {
        let grid = (vt::SIDE >> mip) / vt::TILE;
        let start = vt::page_id(mip, 0, 0).unwrap();
        for y in 0..grid {
            for x in 0..grid {
                let id = start + y * grid + x;
                words[id] = if slots[id] != 0 {
                    word(layout, slots[id] as usize - 1, mip)
                } else {
                    words[vt::page_id(mip + 1, x / 2, y / 2).unwrap()] & !RESIDENT
                };
            }
        }
    }
}

/// The words of the last published table, and the slots they came from.
#[derive(Default)]
pub(super) struct Published {
    slots: Vec<u32>,
    words: Vec<u32>,
}

impl Published {
    /// `table`'s words. Only the scans with a changed page are worked out again.
    pub(super) fn update(&mut self, layout: Layout, table: &[u32]) -> &[u32] {
        // An empty table's words are zero too.
        self.slots.resize(table.len(), 0);
        self.words.resize(table.len(), 0);
        for (scan, new) in table.chunks_exact(vt::PAGES).enumerate() {
            let at = scan * vt::PAGES..(scan + 1) * vt::PAGES;
            if self.slots[at.clone()] != *new {
                self.slots[at.clone()].copy_from_slice(new);
                resolve(layout, new, &mut self.words[at]);
            }
        }
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CITY_LAYOUT, PILOT_LAYOUT, layout, parent_page, shader, test_shared_sources, with_shared_city_test};
    use super::*;
    use crate::pbr_pipeline as p;

    fn next(state: &mut u32) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        (*state >> 4) as usize
    }

    fn shared() -> Layout {
        Layout { sources: test_shared_sources(), slices: 4, extra_level: true }
    }

    /// Random pages in the fine slots, every level as often as another while it has pages left;
    /// the scans' last mips in their own slots, but for the ones in `without`.
    fn table(layout: Layout, fine: usize, without: &[usize], state: &mut u32) -> Vec<u32> {
        let mut table = vec![0u32; layout.count()];
        for scan in 0..layout.sets() {
            for tail in 0..vt::PINNED {
                if !without.contains(&(scan * vt::PINNED + tail)) {
                    table[scan * vt::PAGES + vt::FINE + tail] = (scan * vt::PINNED + tail + 1) as u32;
                }
            }
        }
        let mut slot = layout.locked();
        while slot < layout.locked() + fine {
            let mip = next(state) % vt::TAIL;
            let grid = (vt::SIDE >> mip) / vt::TILE;
            let id = next(state) % layout.sets() * vt::PAGES + vt::page_id(mip, next(state) % grid, next(state) % grid).unwrap();
            if table[id] == 0 {
                slot += 1;
                table[id] = slot as u32;
            }
        }
        table
    }

    #[test]
    fn the_resolved_table_follows_the_last_switch() {
        let [on, off] = SWITCHES;
        assert!(accepts(on) && accepts(off) && !accepts("--vt-visible-feedback"));
        assert!(!requested(["--virtual-texturing"].iter()));
        assert!(requested([off, on].iter()));
        assert!(!requested([on, "--virtual-texturing", off].iter()));
        p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
            for on in [false, true] {
                with(on, || assert_eq!(shader().matches(&format!("const VT_RESOLVED: bool = {on};")).count(), 1));
            }
        });
    }

    /// Every page's word names the slot, the mip and the miss that the shader's walk finds.
    #[test]
    fn a_word_is_what_the_walk_finds() {
        let mut state = 0x2545F491;
        for layout in [PILOT_LAYOUT, CITY_LAYOUT, shared()] {
            let room = layout.slots() - layout.locked();
            let gone: Vec<usize> = (0..vt::PINNED).chain([vt::PINNED, 2 * vt::PINNED + 3, 4 * vt::PINNED - 1]).collect();
            for (fine, without) in [(0, &[][..]), (room / 9, &gone), (room, &[]), (room, &gone)] {
                let table = table(layout, fine, without, &mut state);
                let mut published = Published::default();
                let words = published.update(layout, &table);
                assert_eq!(words.len(), layout.count());
                for (id, &word) in words.iter().enumerate() {
                    let mut at = id;
                    let mut mip = (0..vt::LEVELS)
                        .find(|&m| {
                            let first = vt::page_id(m, 0, 0).unwrap();
                            let grid = ((vt::SIDE >> m) / vt::TILE).max(1);
                            (first..first + grid * grid).contains(&(id % vt::PAGES))
                        })
                        .unwrap();
                    while table[at] == 0 && mip + 1 < vt::LEVELS {
                        at = parent_page(at).unwrap_or(at + 1);
                        mip += 1;
                    }
                    let slot = (table[at].max(1) - 1) as usize;
                    let extra = layout.extra_level && slot >= MIP_START;
                    let (grid, first) = if extra { (MIP_GRID, MIP_START) } else { (GRID, 0) };
                    let field = |from: u32, bits: u32| (word >> from & ((1 << bits) - 1)) as usize;
                    assert_eq!(field(SLICE, 8) * grid * grid + field(ROW, 5) * grid + field(0, 5) + first, slot, "page {id}");
                    assert_eq!(field(EXTRA, 1) == 1, extra, "page {id}");
                    assert_eq!(vt::LEVELS - 1 - field(MIP, 4), mip, "page {id}");
                    assert_eq!(word & RESIDENT != 0, table[id] != 0, "page {id}");
                }
            }
        }
        // Before the first publication the buffer is zero, and so is an empty table.
        assert!(Published::default().update(PILOT_LAYOUT, &vec![0; PILOT_LAYOUT.count()]).iter().all(|&w| w == 0));
    }

    #[test]
    fn a_later_table_replaces_the_words_of_its_changed_scans() {
        let mut state = 77;
        let layout = shared();
        let room = layout.slots() - layout.locked();
        let mut published = Published::default();
        let mut now = table(layout, room, &[], &mut state);
        for _ in 0..20 {
            for _ in 0..12 {
                let (a, b) = (next(&mut state) % now.len(), next(&mut state) % now.len());
                if a % vt::PAGES < vt::FINE && b % vt::PAGES < vt::FINE {
                    now.swap(a, b);
                }
            }
            let words = published.update(layout, &now).to_vec();
            assert!(words == Published::default().update(layout, &now));
        }
    }

    const PROBE: &str = r#"
struct Sample { uv: vec2f, dx: vec2f, dy: vec2f, layer: i32, pad: u32 }
@group(0) @binding(0) var<storage, read> samples: array<Sample>;
@group(0) @binding(1) var<storage, read_write> output: array<mat4x4f>;
@group(0) @binding(17) var cc0_albedo: texture_2d_array<f32>;
@group(0) @binding(18) var cc0_normal: texture_2d_array<f32>;
@group(0) @binding(19) var cc0_rhm: texture_2d_array<f32>;
@group(0) @binding(20) var cc0_samp: sampler;
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let s = samples[id.x];
    let f = vt_filter(s.dx, s.dy);
    let t = vt_tap(s.uv, s.dx, s.dy, s.layer);
    let h = vt_map(cc0_rhm, vt_pair(s.layer, s.uv, f));
    let a = vt_lookup(s.layer, s.uv, u32(f.lod));
    output[id.x] = mat4x4f(t.alb, vec4f(t.n, t.rough, t.ao), vec4f(t.h, t.metal, a.uv), h);
}
"#;

    /// What `samples` read and which pages they asked for.
    fn read(ctx: &crate::GpuContext, on: bool, table: &[u32], samples: &[[f32; 8]], atlas: &wgpu::TextureView) -> anyhow::Result<(Vec<[f32; 16]>, Vec<u32>)> {
        use wgpu::BufferUsages as U;
        let (d, q) = (&ctx.device, &ctx.queue);
        let layout = layout();
        let tap = include_str!("../cc0.wgsl").split_once("struct Cc0Tap").unwrap().1.split_once("};").unwrap().0;
        let source = with(on, || format!("struct Cc0Tap {tap}}};\nconst CC0_MAT_LAYERS = {}u;\n{}{PROBE}", layout.sets(), shader()));
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("VT lookups"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("VT lookups"),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let input = buffer(std::mem::size_of_val(samples) as u64, U::STORAGE | U::COPY_DST);
        q.write_buffer(&input, 0, bytemuck::cast_slice(samples));
        let prefix = buffer(layout.bytes() + 16, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let mut published = Published::default();
        q.write_buffer(&prefix, layout.feedback(), bytemuck::cast_slice(if on { published.update(layout, table) } else { table }));
        let output = buffer(samples.len() as u64 * 64, U::STORAGE | U::COPY_SRC);
        let sampler = crate::cc0::Cc0Gpu::new(d).sampler;
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(atlas) },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(atlas) },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(atlas) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 21, resource: prefix.as_entire_binding() },
            ],
        });
        let (values, votes) = (buffer(output.size(), U::COPY_DST | U::MAP_READ), buffer(layout.feedback(), U::COPY_DST | U::MAP_READ));
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(samples.len() as u32 / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &values, 0, output.size());
        enc.copy_buffer_to_buffer(&prefix, 0, &votes, 0, layout.feedback());
        q.submit([enc.finish()]);
        Ok((bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &values)?), bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &votes)?)))
    }

    /// Both forms on random charts, footprints and pages over an atlas of noise: the same page
    /// requests, and the same samples but for the last bit of an address.
    #[test]
    #[ignore = "native GPU, run this case alone"]
    fn resolved_lookups_match_the_walk_gpu() -> anyhow::Result<()> {
        let options = crate::GpuOptions::default();
        let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)?;
        let (d, q) = (&ctx.device, &ctx.queue);
        let mut state = 0x9E3779B9;
        let noise: Vec<u32> = (0..vt::SIDE * vt::SIDE + 64).map(|_| (next(&mut state) as u32).wrapping_mul(0x85EBCA6B)).collect();
        let mut run = || -> anyhow::Result<()> {
            let layout = layout();
            let mips = 1 + u32::from(layout.extra_level);
            let atlas = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("noise atlas"),
                size: wgpu::Extent3d { width: vt::SIDE as u32, height: vt::SIDE as u32, depth_or_array_layers: layout.slices as u32 },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (slice, mip) in (0..layout.slices as u32).flat_map(|s| (0..mips).map(move |m| (s, m))) {
                let side = vt::SIDE as u32 >> mip;
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &atlas, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: slice }, aspect: wgpu::TextureAspect::All },
                    &bytemuck::cast_slice(&noise)[(slice * 8 + mip * 4) as usize * 4..][..(side * side * 4) as usize],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * 4), rows_per_image: None },
                    wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                );
            }
            let view = atlas.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
            let table = table(layout, layout.slots() - layout.locked(), &[vt::PINNED, 2 * vt::PINNED + 5], &mut state);
            let mut part = || next(&mut state) as f32 / (1 << 28) as f32;
            let samples: Vec<[f32; 8]> = (0..1 << 16)
                .map(|i| {
                    let whole = i % 8 == 0; // one mip, and one request
                    let lod = if whole { (part() * 11.).floor() } else { part() * 12. - 1. };
                    let (long, turn) = if whole { (1., 0.) } else { ((part() * 6.).exp2(), part() * std::f32::consts::TAU) };
                    let texel = lod.exp2() / vt::SIDE as f32;
                    let (s, c) = turn.sin_cos();
                    let layer = ((part() * layout.sets() as f32) as i32).min(layout.sets() as i32 - 1);
                    [part() * 4. - 2., part() * 4. - 2., c * texel * long, s * texel * long, -s * texel, c * texel, f32::from_bits(layer as u32), 0.]
                })
                .collect();
            let (walk, asked) = read(&ctx, false, &table, &samples, &view)?;
            let (resolved, asked_too) = read(&ctx, true, &table, &samples, &view)?;
            let missed = asked[layout.count()];
            let total: u32 = asked[..layout.count()].iter().sum();
            let (mut equal, mut near, mut worst) = (0, 0, 0f32);
            for (a, b) in walk.iter().zip(&resolved).flat_map(|(a, b)| a.iter().zip(b)) {
                assert!(a.is_finite() && b.is_finite());
                equal += usize::from(a == b);
                near += usize::from((a - b).abs() <= 1. / 1024.);
                worst = worst.max((a - b).abs());
            }
            let all = walk.len() * 16;
            eprintln!("{} scans: {total} lookups, {missed} missed; of {all} values {equal} equal, {near} within 1/1024, worst {worst}", layout.sets());
            assert!(total > samples.len() as u32 * 4 && missed > total / 10 && missed < total, "{total} lookups, {missed} missed");
            assert!(asked == asked_too, "other pages were asked for");
            assert!(near as f64 >= all as f64 * 0.999 && worst < 0.02);
            Ok(())
        };
        p::with_mask(p::BIT_VIRTUAL_TEXTURES, || run())?;
        p::with_mask(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY, || with_shared_city_test(|| run()))
    }
}
