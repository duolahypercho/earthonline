//! `--settled-uniforms` on the GPU: the pipeline with the values built in gives the bits of the
//! one without, and never outlives the values. Needs a GPU. One test at a time: the switch and
//! its counts belong to the process.

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;
use wgpu_hal::metal as hal;

/// The vendored crate runs no tests here: those of its file of word lists run with these.
#[path = "../../../vendor/wgpu-hal/src/metal/settled/memory.rs"]
mod memory;
type Slot = (u32, u32);

/// And the order of its builds.
#[path = "../../../vendor/wgpu-hal/src/metal/settled/order.rs"]
mod order;

mod by_worth {
    use super::order::{again_after, draws_guess, full_screen, indirect_guess, patience_ms, pixels, worth, Churn, Key, Queue, Used, OLDEST_EVERY};
    use std::collections::HashMap;

    /// (label, its size): what each draws now comes from the map.
    type Job = (&'static str, usize);

    fn key<'a>(on_screen: &'a HashMap<&str, u64>) -> impl Fn(&Job) -> Key + 'a {
        |&(label, size)| Key { worth: worth(on_screen.get(label).copied().unwrap_or(0), size), size, ..Key::default() }
    }

    #[test]
    fn what_saves_most_on_screen_is_built_first() {
        let on_screen = HashMap::from([("street", 1_900_000), ("wall", 40_000), ("sign", 40_000), ("tiny", 9)]);
        let mut queue = Queue::new();
        for job in [("tiny", 60_000), ("wall", 1_000), ("gone", 90_000), ("street", 66_000), ("sign", 3_000)] {
            queue.push(job);
        }
        let built: Vec<_> = std::iter::from_fn(|| queue.take(key(&on_screen))).map(|j| j.0).collect();
        assert_eq!(built, ["street", "sign", "wall", "tiny", "gone"]);
    }

    /// The view changes while builds are under way: the next free builder goes by the new view,
    /// and each job is handed out once.
    #[test]
    fn a_changed_view_is_weighed_at_the_next_free_builder() {
        let mut on_screen = HashMap::from([("here-a", 1000), ("here-b", 900), ("there-a", 0), ("there-b", 0)]);
        let mut queue = Queue::new();
        for label in ["here-a", "here-b", "there-b", "there-a"] {
            queue.push((label, 10));
        }
        assert_eq!(queue.take(key(&on_screen)).unwrap().0, "here-a");
        on_screen = HashMap::from([("here-b", 1), ("there-a", 500), ("there-b", 800), ("new", 2000)]);
        queue.push(("new", 10));
        let built: Vec<_> = std::iter::from_fn(|| queue.take(key(&on_screen))).map(|j| j.0).collect();
        assert_eq!(built, ["new", "there-b", "there-a", "here-b"]);
    }

    #[test]
    fn what_is_worth_little_is_not_starved() {
        let on_screen = HashMap::from([("big", 1_000_000), ("small", 1)]);
        let mut queue = Queue::new();
        queue.push(("small", 1));
        let turn = (1..100).find(|_| {
            queue.push(("big", 100));
            queue.take(key(&on_screen)).unwrap().0 == "small"
        });
        assert_eq!(turn, Some(OLDEST_EVERY));
    }

    #[test]
    fn a_failed_build_waits_longer_each_time_and_is_given_up() {
        let again = |error| [1, 2, 3].map(|fails| again_after(fails, error));
        assert_eq!(again("Metal: out of memory"), [Some(60_000), Some(120_000), None]);
        // the compiler refused it alone and for size: not once more
        assert_eq!(again("new_render_pipeline_state: XPC_ERROR_CONNECTION_INTERRUPTED"), [None; 3]);
        assert_eq!(again("Metal: Compilation failed: interrupted connection"), [None; 3]);
    }

    #[test]
    fn pixels_are_estimated_in_one_unit() {
        const SCREEN: u64 = 1920 * 1080;
        assert!(full_screen(3, 1, false) && full_screen(6, 1, false));
        assert!(!full_screen(3, 2, false) && !full_screen(3, 1, true) && !full_screen(36, 1, false));
        // a street's car receivers, and a list of thousands of draws
        assert_eq!(pixels(0, draws_guess(84, SCREEN), SCREEN), 84 * 2025);
        assert_eq!(pixels(0, draws_guess(4000, SCREEN), SCREEN), SCREEN / 4);
        // what is known has no bound
        assert_eq!(pixels(3 * SCREEN, draws_guess(1, SCREEN), SCREEN), 3 * SCREEN + 2025);
        assert_eq!(indirect_guess(0, SCREEN), (SCREEN / 4, true));
        assert_eq!(indirect_guess(4096, SCREEN), (4096, false));
    }

    #[test]
    fn a_shader_with_much_on_screen_waits_briefly_for_an_earlier_run() {
        assert_eq!(patience_ms(1_900_000, 2_073_600), 2_500);
        assert_eq!(patience_ms(40_000, 2_073_600), 30_000);
        assert_eq!(patience_ms(40_000, 0), 30_000);
    }

    #[test]
    fn only_variants_that_did_not_last_count() {
        let mut churn = Churn::default();
        // a place every five minutes, for ever
        assert!((0..100).all(|i| churn.built(i * 300_000) == 0));
        let short: Vec<_> = (0..3).map(|i| churn.built(99 * 300_000 + 1_000 * (i + 1))).collect();
        assert_eq!(short, [1, 2, 3]);
    }

    #[test]
    fn what_a_pipeline_issued_is_its_last_whole_frame() {
        let used = Used::default();
        for _ in 0..5 {
            used.add(100, 1);
        }
        assert_eq!(used.amount(100), 5);
        used.add(101, 1);
        assert_eq!((used.amount(101), used.amount(102)), (5, 1));
        assert_eq!(used.amount(120), 0);
        used.add(200, 7);
        assert_eq!(used.amount(200), 7);
    }
}

static ALONE: Mutex<()> = Mutex::new(());

/// The switch on, with waits short enough for a test. Pipelines and buffers made while this
/// lives take part.
struct On {
    _alone: MutexGuard<'static, ()>,
}

impl On {
    fn new() -> Self {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        hal::settle_uniforms_after(40, 0, 2);
        hal::use_settled_uniforms(true);
        hal::set_settled_uniforms(2);
        Self { _alone }
    }
}

impl Drop for On {
    fn drop(&mut self) {
        hal::set_settled_uniforms(0);
        hal::use_settled_uniforms(true);
        hal::settle_uniforms_after(1500, 0, 24);
        hal::remember_settled_uniforms(None, 0);
    }
}

fn context() -> Option<crate::GpuContext> {
    let options = crate::GpuOptions::default();
    match crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) {
        Ok(ctx) => Some(ctx),
        Err(e) if e.to_string().starts_with("no GPU adapter:") => {
            eprintln!("SKIP: {e}");
            None
        }
        Err(e) => panic!("{e:#}"),
    }
}

/// Reads its uniforms in every way the renderer's shaders do.
const READS: &str = r#"
struct Part { a: vec4f, b: array<vec4f, 3>, m: mat3x4f, n: vec2u };
struct All { flags: vec4f, one: Part, parts: array<Part, 2>, mode: u32, steps: i32, scale: f32, pad: f32 };
@group(0) @binding(0) var<uniform> u: All;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f, 32>;

fn of_part(p: Part) -> vec4f { return p.a + p.b[1] * 3.0 + p.m[2] + vec4f(vec4u(p.n, p.n)); }
fn chosen(a: vec4f, b: vec4f) -> vec4f {
    if (u.flags.x > 0.5 && u.flags.y < 0.5) { return a / u.scale; }
    return b;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    result[0] = u.flags;
    result[1] = u.flags.wzyx;
    result[2] = vec4f(u.flags.xy, u.one.a.y, u.one.b[2].z);
    result[3] = u.one.m * vec3f(1.0, 2.0, 3.0);
    result[4] = u.one.m[1] - u.parts[0].m[0].yzwx;
    result[5] = of_part(u.parts[1]);
    result[6] = u.parts[id.x].b[id.x + 1u];
    switch (u.mode) {
        case 3u: { result[7] = vec4f(1.0, u.scale, 0.0, 0.0); }
        case 4u: { result[7] = vec4f(2.0, u.scale, 0.0, 0.0); }
        default: { result[7] = vec4f(9.0); }
    }
    for (var j = 0; j < u.steps; j++) {
        if (f32(j) == u.one.a.w) { continue; }
        result[8 + j] = vec4f(f32(j) * u.scale, vec3f(u.one.n.yxy));
    }
    let part = &u.one;
    result[20] = chosen((*part).a.xyxy, vec4f((*part).n.xyxy));
    result[21] = select(vec4f(5.0), sqrt(abs(u.one.b[0])), u.one.b[0] > vec4f(1.0));
}
"#;

const FLAGS: usize = 0;
const ONE: usize = 4;
const PART: usize = 32;
const MODE: usize = ONE + 3 * PART;

/// Whole numbers in most words, as switches and counts are, and fractions in a few.
fn contents() -> Vec<u32> {
    let mut words: Vec<u32> = (0..MODE + 4).map(|i| ((i * 7 % 13) as f32).to_bits()).collect();
    let mut set = |at: usize, v: &[f32]| v.iter().enumerate().for_each(|(i, f)| words[at + i] = f.to_bits());
    set(FLAGS, &[1.0, 0.0, 2.0, 0.25]);
    set(ONE, &[0.1, 7.0, -3.0, 2.0]);
    set(ONE + 4, &[4.0, 0.3, 9.0, -1.0]);
    for part in 0..3 {
        words[ONE + part * PART + 28] = 5 + part as u32;
        words[ONE + part * PART + 29] = 40_000 * part as u32;
    }
    words[MODE] = 3;
    words[MODE + 1] = 6;
    words[MODE + 2] = 4.0f32.to_bits();
    words
}

struct Compute<'a> {
    ctx: &'a crate::GpuContext,
    pipeline: wgpu::ComputePipeline,
    result: wgpu::Buffer,
}

impl<'a> Compute<'a> {
    fn new(ctx: &'a crate::GpuContext, wgsl: &str, constants: &[(&str, f64)]) -> Self {
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("settled"), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("settled"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
            cache: None,
        });
        let result = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { ctx, pipeline, result }
    }

    fn uniform(&self, words: &[u32]) -> wgpu::Buffer {
        self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn bind(&self, uniform: &wgpu::Buffer) -> wgpu::BindGroup {
        self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.result.as_entire_binding() },
            ],
        })
    }

    /// One dispatch over cleared results, after `first`.
    fn encode(&self, bind: &wgpu::BindGroup, first: impl FnOnce(&mut wgpu::CommandEncoder)) -> (wgpu::CommandBuffer, wgpu::Buffer) {
        let d = &self.ctx.device;
        let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 512, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.result, 0, None);
        first(&mut enc);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.result, 0, &out, 0, 512);
        (enc.finish(), out)
    }

    fn run(&self, bind: &wgpu::BindGroup) -> Vec<f32> {
        let (buffer, out) = self.encode(bind, |_| ());
        self.ctx.queue.submit([buffer]);
        floats(&crate::read_mapped(self.ctx, &out).unwrap())
    }

    /// Run until a pipeline with values built in is used, and give what that run gave.
    fn settle(&self, bind: &wgpu::BindGroup) -> Vec<f32> {
        settle(|| self.run(bind))
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn settle<T>(mut run: impl FnMut() -> T) -> T {
    let start = Instant::now();
    loop {
        let before = hal::settled_uniforms().uses_settled;
        let got = run();
        if hal::settled_uniforms().uses_settled > before {
            return got;
        }
        let s = hal::settled_uniforms();
        assert!(start.elapsed() < Duration::from_secs(20), "no pipeline with values built in after 20 s: {s:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Every way of reading a uniform, whole numbers built in, fractions still read: the same bits.
#[test]
fn values_built_in_give_the_same_bits() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let job = Compute::new(&ctx, READS, &[]);
    let bind = job.bind(&job.uniform(&contents()));
    let general = job.run(&bind);
    let built = hal::settled_uniforms();
    let settled = job.settle(&bind);
    let now = hal::settled_uniforms();
    eprintln!("{} uniform reads replaced by values, {} pipelines built, {} ms", now.reads - built.reads, now.variants - built.variants, now.build_ms - built.build_ms);
    assert!(now.reads - built.reads >= 10, "{} reads replaced", now.reads - built.reads);
    assert_eq!(bits(&general), bits(&settled));
    assert_eq!(general[..4], [1.0, 0.0, 2.0, 0.25]);
    assert_eq!(general[28..32], [1.0, 4.0, 0.0, 0.0]);
    // and with the switch's lab toggle at 0 the pipeline is the one that was made
    hal::use_settled_uniforms(false);
    let before = hal::settled_uniforms();
    assert_eq!(bits(&job.run(&bind)), bits(&general));
    assert_eq!(hal::settled_uniforms(), before);
    drop(on);
}

/// A word that changes is read at once, one that changes back finds its pipeline again, and
/// the next pipeline leaves that word out.
#[test]
fn a_changed_value_takes_effect_in_the_next_run() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let job = Compute::new(&ctx, READS, &[]);
    let (mut words, uniform) = (contents(), job.uniform(&contents()));
    let bind = job.bind(&uniform);
    let three = job.settle(&bind);
    let built = hal::settled_uniforms().variants;
    for (mode, first) in [(4u32, 2.0), (3, 1.0), (77, 9.0), (3, 1.0)] {
        words[MODE] = mode;
        ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
        let before = hal::settled_uniforms();
        let got = job.run(&bind);
        let after = hal::settled_uniforms();
        assert_eq!(got[28], first, "mode {mode}");
        assert_eq!(after.uses_settled - before.uses_settled, u64::from(mode == 3), "mode {mode}");
        assert_eq!(bits(&got[..28]), bits(&three[..28]));
    }
    assert_eq!(hal::settled_uniforms().variants, built);
    // a fraction that was never built in changes under the pipeline with the others
    words[FLAGS + 3] = 0.75f32.to_bits();
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    let before = hal::settled_uniforms();
    assert_eq!(job.run(&bind)[3], 0.75);
    assert_eq!(hal::settled_uniforms().uses_settled, before.uses_settled + 1);
    // the mode has moved twice: the next pipeline reads it and keeps the rest
    words[MODE] = 4;
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    assert_eq!(job.settle(&bind)[28], 2.0);
    let before = hal::settled_uniforms();
    words[MODE] = 5;
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    assert_eq!(job.run(&bind)[28], 9.0);
    assert_eq!(hal::settled_uniforms().uses_settled, before.uses_settled + 1, "it reads the mode");
    assert_eq!(hal::settled_uniforms().late, before.late);
    drop(on);
}

/// A write between the end of an encoder and its submission: the pass has the old value once,
/// which is counted, and from then on the word is read.
#[test]
fn a_write_between_a_pass_and_its_submit_is_noticed() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let job = Compute::new(&ctx, READS, &[]);
    let (mut words, uniform) = (contents(), job.uniform(&contents()));
    let bind = job.bind(&uniform);
    job.settle(&bind);
    let mut late = |mode: u32| {
        let (buffer, out) = job.encode(&bind, |_| ());
        words[MODE] = mode;
        ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
        ctx.queue.submit([buffer]);
        floats(&crate::read_mapped(&ctx, &out).unwrap())[28]
    };
    let before = hal::settled_uniforms();
    assert_eq!(late(4), 1.0, "the value that was built in");
    let after = hal::settled_uniforms();
    assert_eq!((after.late, after.uses_settled), (before.late + 1, before.uses_settled + 1));
    for (mode, first) in [(3, 1.0), (4, 2.0), (77, 9.0), (3, 1.0)] {
        assert_eq!(late(mode), first, "mode {mode}");
    }
    // the next pipeline reads the word, so the same write is right
    assert_eq!(job.settle(&bind)[28], 1.0);
    let settled = hal::settled_uniforms();
    assert_eq!(late(4), 2.0);
    let last = hal::settled_uniforms();
    assert_eq!((last.late, last.uses_settled), (after.late, settled.uses_settled + 1));
    drop(on);
}

/// Fractions that seldom change go in later, on top of a pipeline without them, and when one
/// changes that first pipeline takes over again. One that changed often, as a camera does,
/// stays out however long it holds.
#[test]
fn values_that_seldom_change_are_built_in_later() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    hal::settle_uniforms_after(40, 1000, 2);
    let job = Compute::new(&ctx, READS, &[]);
    let (mut words, uniform) = (contents(), job.uniform(&contents()));
    let bind = job.bind(&uniform);
    let camera = ONE + 5;
    for i in 0..12 {
        words[camera] = (0.3 + i as f32 * 0.37).to_bits();
        words[FLAGS + 3] = if i < 6 { 0.4f32 } else { 0.25 }.to_bits();
        ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    }
    let general = job.run(&bind);
    let start = hal::settled_uniforms();
    assert_eq!(bits(&job.settle(&bind)), bits(&general));
    let first = hal::settled_uniforms();
    assert_eq!(first.variants, start.variants + 1);
    let since = Instant::now();
    while hal::settled_uniforms().variants == first.variants {
        assert_eq!(bits(&job.run(&bind)), bits(&general));
        assert!(since.elapsed() < Duration::from_secs(20), "{:?}", hal::settled_uniforms());
        std::thread::sleep(Duration::from_millis(5));
    }
    let second = hal::settled_uniforms();
    eprintln!("reads replaced: {} at first, {} later", first.reads - start.reads, second.reads - first.reads);
    assert!(second.reads - first.reads > first.reads - start.reads);
    assert_eq!(bits(&job.run(&bind)), bits(&general));
    words[FLAGS + 3] = 0.75f32.to_bits();
    let before = hal::settled_uniforms();
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    let got = job.run(&bind);
    assert_eq!((got[3], got[4]), (0.75, 0.75));
    assert_eq!(bits(&got[8..]), bits(&general[8..]));
    let after = hal::settled_uniforms();
    assert_eq!((after.changes, after.uses_settled), (before.changes + 1, before.uses_settled + 1));
    words[camera] = 9.5f32.to_bits();
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    let moved = job.run(&bind);
    let last = hal::settled_uniforms();
    assert_eq!((last.changes, last.uses_settled), (after.changes, after.uses_settled + 1), "it was built in");
    hal::use_settled_uniforms(false);
    assert_eq!(bits(&job.run(&bind)), bits(&moved));
    drop(on);
}

/// What a pipeline of an earlier run had built in goes into the one of the next at once, without
/// the waiting times, and is only used while the buffer holds it.
#[test]
fn words_of_an_earlier_run_are_built_in_at_once() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let file = std::env::temp_dir().join(format!("eo-settled-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&file);
    hal::remember_settled_uniforms(Some(file.clone()), 3);
    let job = Compute::new(&ctx, READS, &[]);
    let bind = job.bind(&job.uniform(&contents()));
    let general = job.run(&bind);
    for _ in 0..4 {
        assert_eq!(bits(&job.settle(&bind)), bits(&general));
    }
    let start = Instant::now();
    while !file.exists() {
        assert!(start.elapsed() < Duration::from_secs(20), "no file");
        std::thread::sleep(Duration::from_millis(5));
    }

    // the next run, in which nothing settles by itself in time
    hal::remember_settled_uniforms(Some(file.clone()), 3);
    hal::settle_uniforms_after(600_000, 0, 2);
    let mut words = contents();
    words[MODE] = 4;
    let job = Compute::new(&ctx, READS, &[]);
    let uniform = job.uniform(&words);
    let bind = job.bind(&uniform);
    let before = hal::settled_uniforms();
    for _ in 0..40 {
        assert_eq!(job.run(&bind)[28], 2.0);
        std::thread::sleep(Duration::from_millis(2));
    }
    let after = hal::settled_uniforms();
    assert_eq!((after.variants, after.uses_settled), (before.variants, before.uses_settled), "other words: nothing is built");
    words[MODE] = 3;
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    assert_eq!(bits(&job.settle(&bind)), bits(&general));
    let last = hal::settled_uniforms();
    assert_eq!((last.variants, last.remembered), (before.variants + 1, before.remembered + 1));
    words[MODE] = 4;
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    assert_eq!(job.run(&bind)[28], 2.0);
    assert_eq!(hal::settled_uniforms().uses_settled, last.uses_settled);
    std::fs::remove_file(&file).unwrap();
    drop(on);
}

/// Two buffers in turn at one binding (as the shadow cascades have) are left alone, and so is
/// one that the GPU fills, also when the CPU filled it before.
#[test]
fn only_buffers_the_cpu_alone_writes_are_built_in() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let mut other = contents();
    other[MODE] = 4;
    let job = Compute::new(&ctx, READS, &[]);
    let binds = [job.bind(&job.uniform(&contents())), job.bind(&job.uniform(&other))];
    let before = hal::settled_uniforms();
    let start = Instant::now();
    while hal::settled_uniforms().bare == before.bare {
        assert_eq!([job.run(&binds[0])[28], job.run(&binds[1])[28]], [1.0, 2.0]);
        assert!(start.elapsed() < Duration::from_secs(20), "{:?}", hal::settled_uniforms());
    }
    assert_eq!(hal::settled_uniforms().variants, before.variants);

    let job = Compute::new(&ctx, READS, &[]);
    let uniform = job.uniform(&contents());
    let bind = job.bind(&uniform);
    assert_eq!(job.settle(&bind)[28], 1.0);
    for mode in [4u32, 3, 8] {
        other[MODE] = mode;
        let source = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&other),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let before = hal::settled_uniforms();
        let (buffer, out) = job.encode(&bind, |enc| enc.copy_buffer_to_buffer(&source, 0, &uniform, 0, 4 * other.len() as u64));
        ctx.queue.submit([buffer]);
        let got = floats(&crate::read_mapped(&ctx, &out).unwrap());
        assert_eq!(got[28], [1.0, 2.0, 9.0][[3, 4, 8].iter().position(|m| *m == mode).unwrap()], "mode {mode}");
        assert_eq!(hal::settled_uniforms().uses_settled, before.uses_settled);
    }
    drop(on);
}

/// The GPU writes one word of a buffer in the frame, as the sun's page count is written into the
/// look's: that word is read each time, and all the others are still built in.
#[test]
fn a_copy_on_the_gpu_takes_only_its_own_bytes_out() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let job = Compute::new(&ctx, READS, &[]);
    let (words, uniform) = (contents(), job.uniform(&contents()));
    let bind = job.bind(&uniform);
    let one = |mode: u32| {
        let source = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&mode),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
        let (buffer, out) = job.encode(&bind, |enc| enc.copy_buffer_to_buffer(&source, 0, &uniform, 4 * MODE as u64, 4));
        ctx.queue.submit([buffer]);
        floats(&crate::read_mapped(&ctx, &out).unwrap())
    };
    let general = one(4);
    assert_eq!(general[28], 2.0);
    let start = hal::settled_uniforms();
    let settled = settle(|| one(4));
    let built = hal::settled_uniforms();
    assert_eq!(bits(&settled), bits(&general));
    assert!(built.reads - start.reads >= 10, "{} reads replaced", built.reads - start.reads);
    for (mode, first) in [(3u32, 1.0), (8, 9.0), (4, 2.0)] {
        let before = hal::settled_uniforms();
        let got = one(mode);
        assert_eq!(got[28], first, "mode {mode}");
        assert_eq!(bits(&got[..28]), bits(&general[..28]));
        let after = hal::settled_uniforms();
        assert_eq!(after.uses_settled, before.uses_settled + 1, "mode {mode}");
        assert_eq!((after.changes, after.late), (before.changes, before.late), "mode {mode}");
    }
    drop(on);
}

/// What differs from the pipeline as it was made: a write between the end of an encoder and its
/// submission reaches the next one. It is counted.
#[test]
fn a_write_after_the_encoder_ended_is_counted_as_late() {
    let Some(ctx) = context() else { return };
    let on = On::new();
    let job = Compute::new(&ctx, READS, &[]);
    let (mut words, uniform) = (contents(), job.uniform(&contents()));
    let bind = job.bind(&uniform);
    job.settle(&bind);
    let before = hal::settled_uniforms();
    let (buffer, out) = job.encode(&bind, |_| ());
    words[MODE] = 4;
    ctx.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
    ctx.queue.submit([buffer]);
    assert_eq!(floats(&crate::read_mapped(&ctx, &out).unwrap())[28], 1.0);
    assert_eq!(hal::settled_uniforms().late, before.late + 1);
    assert_eq!(job.run(&bind)[28], 2.0);
    drop(on);
}

/// Pipeline constants, several entry points in one module and names that differ.
#[test]
fn constants_and_other_entry_points_stay_as_they_were() {
    const WGSL: &str = r#"
override gain: f32 = 2.0;
override wide: bool = false;
struct U { a: vec4f, b: vec4u };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f, 32>;
fn shared_part(i: u32) -> vec4f { return u.a * gain + vec4f(u.b) + f32(i); }
@compute @workgroup_size(2) fn unused() { result[1] = u.a * 7.0; }
@compute @workgroup_size(1) fn main() {
    result[0] = shared_part(u.b.y);
    if (wide) { result[1] = shared_part(3u) + u.a.wwww; }
}
"#;
    let Some(ctx) = context() else { return };
    let on = On::new();
    for (gain, wide) in [(0.1, 0.0), (3.0, 1.0)] {
        let job = Compute::new(&ctx, WGSL, &[("gain", gain), ("wide", wide)]);
        let words: Vec<u32> = [1.0f32, 2.0, 0.0, 5.0].iter().map(|f| f.to_bits()).chain([4, 5, 6, 7]).collect();
        let bind = job.bind(&job.uniform(&words));
        let general = job.run(&bind);
        assert_eq!(bits(&general), bits(&job.settle(&bind)), "gain {gain}");
        assert!((general[0] - (gain as f32 + 9.0)).abs() < 1e-5, "{}", general[0]);
    }
    drop(on);
}

const PICTURE: &str = r#"
struct U { tint: vec4f, mode: vec4f, place: vec4f };
@group(0) @binding(0) var<uniform> u: U;
struct Out { @builtin(position) clip: vec4f, @location(0) at: vec2f };
@vertex fn vs(@builtin(vertex_index) v: u32) -> Out {
    let p = vec2f(f32(v & 1u) * 4.0 - 1.0, f32(v >> 1u) * 4.0 - 1.0);
    return Out(vec4f(p * u.place.x, 0.5, 1.0), p);
}
fn shade(at: vec2f) -> vec4f {
    var c = u.tint;
    if (u.mode.x > 0.5) { c = c * (0.5 + 0.5 * sin(at.x * 40.0)); } else { c = c.zyxw * at.y; }
    for (var i = 0u; i < u32(u.mode.y); i++) { c += vec4f(0.01) * cos(at.yxyx * f32(i)); }
    return c;
}
@fragment fn fs(in: Out) -> @location(0) vec4f {
    if (u.mode.z > 0.5 && fract(in.at.x * 9.0) < 0.3) { discard; }
    return shade(in.at) + vec4f(dpdx(in.at.x) * u.mode.w);
}
"#;

/// A picture: the fragment stage with the values built in, the vertex stage as it was, in the
/// middle of a pass that also draws with another pipeline.
#[test]
fn a_picture_keeps_its_bits() {
    const SIZE: u32 = 64;
    let Some(ctx) = context() else { return };
    let on = On::new();
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("settled"), source: wgpu::ShaderSource::Wgsl(PICTURE.into()) });
    let pipeline = |blend: Option<wgpu::BlendState>| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("settled"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipelines = [pipeline(None), pipeline(Some(wgpu::BlendState::ALPHA_BLENDING))];
    let values = |mode: [f32; 4]| -> Vec<f32> { [[0.3, 1.0, 0.0, 0.7], mode, [1.0, 0.0, 0.0, 0.0]].concat() };
    let uniforms: Vec<_> = [[1.0, 5.0, 1.0, 2.0], [0.0, 3.0, 0.0, 1.0]]
        .iter()
        .map(|mode| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&values(*mode)),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        })
        .collect();
    let binds: Vec<_> = pipelines
        .iter()
        .zip(&uniforms)
        .map(|(p, u)| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &p.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() }],
            })
        })
        .collect();
    let target = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let draw = || {
        let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(SIZE * SIZE) * 8, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            for i in [0, 1, 0, 1] {
                pass.set_pipeline(&pipelines[i]);
                pass.set_bind_group(0, &binds[i], &[]);
                pass.draw(0..3, 0..1);
            }
        }
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &out, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 8), rows_per_image: Some(SIZE) } },
            wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        );
        ctx.queue.submit([enc.finish()]);
        crate::read_mapped(&ctx, &out).unwrap()
    };
    let general = draw();
    // until all four draws of a pass take a pipeline with the values built in
    let start = Instant::now();
    let settled = loop {
        let before = hal::settled_uniforms();
        let got = draw();
        if hal::settled_uniforms().uses_settled == before.uses_settled + 4 {
            break got;
        }
        assert!(got == general, "the picture changed on the way");
        assert!(start.elapsed() < Duration::from_secs(20), "{:?}", hal::settled_uniforms());
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(general.chunks(8).any(|p| p != &general[..8]), "an even picture");
    assert!(settled == general, "the picture differs");
    // another tint, a fraction, with the switches still built in
    let before = hal::settled_uniforms();
    ctx.queue.write_buffer(&uniforms[0], 0, bytemuck::bytes_of(&0.9f32));
    assert!(draw() != general);
    assert_eq!(hal::settled_uniforms().uses_settled, before.uses_settled + 4);
    // the first pipeline's mode changes: its draws read it, the other's keep theirs
    ctx.queue.write_buffer(&uniforms[0], 0, bytemuck::cast_slice(&values([0.0, 5.0, 1.0, 2.0])));
    let changed = draw();
    assert_eq!(hal::settled_uniforms().uses_settled, before.uses_settled + 6);
    hal::use_settled_uniforms(false);
    assert!(draw() == changed);
    drop(on);
}
