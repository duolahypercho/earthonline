// Earth Online change (`--own-shader-archives`, see vendor/wgpu-hal/EARTH-ONLINE.md):
// compiled pipelines kept in Metal binary archives of our own, one file a pipeline.
//
// Off until `set_own_archives` gives a folder. A pipeline that has a file is taken from it
// (`FailOnBinaryArchiveMiss`, so a hit is known to be one); anything that goes wrong with
// the file is a miss, and the pipeline is compiled as without this. A compiled pipeline is
// put in its file afterwards by one thread of low priority. Mesh pipelines and modules
// given as Metal code are not kept.
use core::{
    cell::RefCell,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::{
    format,
    path::PathBuf,
    string::{String, ToString as _},
    sync::{mpsc, Mutex, OnceLock, PoisonError},
    time::Instant,
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSCopying as _, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLPipelineOption, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState,
};

#[path = "own_archive_files.rs"]
mod files;

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type Archive = Retained<ProtocolObject<dyn MTLBinaryArchive>>;
type Render = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type Compute = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Bytes the archives may take (`EO_SHADER_ARCHIVES_GB`).
const LIMIT_GB: u64 = 8;

struct Home {
    base: PathBuf,
    limit: u64,
}

static HOME: OnceLock<Home> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SAVED_MS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static SAID_NOT_KEPT: AtomicBool = AtomicBool::new(false);

std::thread_local! {
    /// What the pipeline being built on this thread is made from (`None`: it cannot be kept).
    static KEY: RefCell<Option<String>> = const { RefCell::new(None) };
}

static REFUSED_TEXTS: OnceLock<PathBuf> = OnceLock::new();

/// Keep the Metal text of each pipeline that is built for size under `folder`.
pub fn set_refused_texts(folder: PathBuf) {
    let _ = REFUSED_TEXTS.set(folder);
}

/// `source` is compiled for size: its text is worth keeping (once a start a label and stage).
pub(super) fn keep_refused(label: Option<&str>, stage: naga::ShaderStage, source: &str) {
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let Some(folder) = REFUSED_TEXTS.get() else { return };
    let plain: String = label
        .unwrap_or("unnamed")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    let name = format!("{plain}-{stage:?}.metal");
    let new = SEEN.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_default().insert(name.clone());
    if new && std::fs::create_dir_all(folder).and_then(|()| std::fs::write(folder.join(&name), source)).is_err() {
        std::eprintln!("shader {label:?}: its text could not be kept");
    }
}

/// Keep compiled pipelines under `folder`. The first call counts.
pub fn set_own_archives(folder: PathBuf) {
    let gb = std::env::var("EO_SHADER_ARCHIVES_GB").ok().and_then(|v| v.trim().parse().ok());
    let home = Home { base: folder, limit: gb.unwrap_or(LIMIT_GB) << 30 };
    if HOME.set(home).is_ok() {
        let _ = std::thread::Builder::new().name("mtl-archive-prune".into()).spawn(|| {
            if let Some(home) = HOME.get() {
                BYTES.fetch_add(files::prune(&home.base, home.limit), Ordering::Relaxed);
            }
        });
    }
}

/// What the archives did since the start, for a status row.
#[derive(Clone, Copy, Debug)]
pub struct OwnArchives {
    pub on: bool,
    pub hits: u64,
    pub misses: u64,
    pub stored: u64,
    /// Compiled but not written: the writer's queue was full.
    pub skipped: u64,
    pub failed: u64,
    pub saved_ms: u64,
    pub bytes: u64,
}

pub fn own_archives() -> OwnArchives {
    let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
    OwnArchives {
        on: HOME.get().is_some(),
        hits: get(&HITS),
        misses: get(&MISSES),
        stored: get(&STORED),
        skipped: get(&SKIPPED),
        failed: get(&FAILED),
        saved_ms: get(&SAVED_MS),
        bytes: get(&BYTES),
    }
}

/// A pipeline build starts on this thread.
pub(super) fn begin() {
    KEY.with(|k| *k.borrow_mut() = HOME.get().map(|_| String::new()));
}

fn note(text: impl FnOnce() -> String) {
    KEY.with(|k| {
        if let Some(k) = k.borrow_mut().as_mut() {
            k.push_str(&text());
        }
    });
}

/// A stage's final Metal text and how it is compiled.
pub(super) fn text(stage: naga::ShaderStage, language: u64, relaxed_math: bool, for_size: bool, source: &str) {
    note(|| format!("{stage:?} {language} {relaxed_math} {for_size} {} {}:", source.len(), files::name(source)));
}

/// The stage's function and which of its buffers do not change.
pub(super) fn entry_point(function: &str, immutable_buffers: usize) {
    note(|| format!("{function}:{immutable_buffers:x};"));
}

/// The pipeline has a part that has no text here: it is not kept.
pub(super) fn not_kept(why: &str) {
    if HOME.get().is_some() && !SAID_NOT_KEPT.swap(true, Ordering::Relaxed) {
        std::eprintln!("own shader archives: {why} pipelines are not kept (said once)");
    }
    KEY.with(|k| *k.borrow_mut() = None);
}

/// Where the pipeline of this thread's build and `state` is kept.
fn place(device: &Device, state: &str) -> Option<PathBuf> {
    static BUILD: OnceLock<String> = OnceLock::new();
    let home = HOME.get()?;
    let key = KEY.with(|k| k.borrow().clone())?;
    let build = BUILD.get_or_init(|| {
        std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            .ok()
            .and_then(|plist| files::os_build(&plist).map(|b| b.to_string()))
            .unwrap_or_else(|| "unknown".into())
    });
    let folder = files::folder(&home.base, build, &device.name().to_string());
    std::fs::create_dir_all(&folder).ok()?;
    Some(folder.join(files::name(&format!("{key}|{state}"))).with_extension(files::EXTENSION))
}

fn url(path: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

fn open(device: &Device, path: &std::path::Path) -> Option<Archive> {
    let descriptor = MTLBinaryArchiveDescriptor::new();
    descriptor.setUrl(Some(&url(path)));
    device.newBinaryArchiveWithDescriptor_error(&descriptor).ok()
}

fn hit(path: &std::path::Path, since: Instant) {
    files::touch(path);
    HITS.fetch_add(1, Ordering::Relaxed);
    let saved = files::kept_ms(path) - since.elapsed().as_secs_f64() * 1e3;
    SAVED_MS.fetch_add(saved.max(0.0) as u64, Ordering::Relaxed);
}

/// The render pipeline of `descriptor`: from its file, or made with `make` and kept.
pub(super) fn render<E>(
    device: &Device,
    descriptor: &MTLRenderPipelineDescriptor,
    state: &str,
    make: impl FnOnce() -> Result<Render, E>,
) -> Result<Render, E> {
    let Some(path) = place(device, state) else {
        return make();
    };
    let start = Instant::now();
    if path.exists() {
        if let Some(archive) = open(device, &path) {
            descriptor.setBinaryArchives(Some(&NSArray::from_retained_slice(&[archive])));
            let found = device.newRenderPipelineStateWithDescriptor_options_reflection_error(
                descriptor,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            );
            descriptor.setBinaryArchives(None);
            if let Ok(found) = found {
                hit(&path, start);
                return Ok(found);
            }
        }
        // Damaged, or the compiler failed this once: the file stays until a compile has made
        // the pipeline, and is then written over.
    }
    let made = make()?;
    MISSES.fetch_add(1, Ordering::Relaxed);
    store(Job {
        device: device.clone(),
        pipeline: Pipeline::Render(descriptor.copy()),
        path,
        ms: start.elapsed().as_secs_f64() * 1e3,
        large: super::pipeline_threads::large_held(),
    });
    Ok(made)
}

/// [`render`] for a compute pipeline.
pub(super) fn compute<E>(
    device: &Device,
    descriptor: &MTLComputePipelineDescriptor,
    state: &str,
    make: impl FnOnce() -> Result<Compute, E>,
) -> Result<Compute, E> {
    let Some(path) = place(device, state) else {
        return make();
    };
    let start = Instant::now();
    if path.exists() {
        if let Some(archive) = open(device, &path) {
            descriptor.setBinaryArchives(Some(&NSArray::from_retained_slice(&[archive])));
            let found = device.newComputePipelineStateWithDescriptor_options_reflection_error(
                descriptor,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            );
            descriptor.setBinaryArchives(None);
            if let Ok(found) = found {
                hit(&path, start);
                return Ok(found);
            }
        }
    }
    let made = make()?;
    MISSES.fetch_add(1, Ordering::Relaxed);
    store(Job {
        device: device.clone(),
        pipeline: Pipeline::Compute(descriptor.copy()),
        path,
        ms: start.elapsed().as_secs_f64() * 1e3,
        large: super::pipeline_threads::large_held(),
    });
    Ok(made)
}

enum Pipeline {
    Render(Retained<MTLRenderPipelineDescriptor>),
    Compute(Retained<MTLComputePipelineDescriptor>),
}

struct Job {
    device: Device,
    pipeline: Pipeline,
    path: PathBuf,
    ms: f64,
    /// Bytes of large Metal text the pipeline has (`pipeline_retry`).
    large: usize,
}

/// Pipelines that may wait for the writer. One past that is not written this time.
const QUEUE: usize = 512;

// SAFETY: the descriptor is a copy nothing else holds, and Metal's device may be used from
// any thread.
unsafe impl Send for Job {}

fn store(job: Job) {
    static WRITER: OnceLock<Mutex<mpsc::SyncSender<Job>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Job>(QUEUE);
        let _ = std::thread::Builder::new().name("mtl-archive".into()).spawn(move || {
            unsafe extern "C" {
                fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
            }
            /// `QOS_CLASS_UTILITY`: below the frame's threads and the builders.
            const UTILITY: u32 = 0x11;
            // SAFETY: a Darwin call on this thread.
            unsafe { pthread_set_qos_class_self_np(UTILITY, 0) };
            let mut written = 0u64;
            while let Ok(job) = rx.recv() {
                written += 1;
                super::pipeline_threads::aside(job.large, || {
                    objc2::rc::autoreleasepool(|_| write(job, written))
                });
                if let (0, Some(home)) = (written % 256, HOME.get()) {
                    BYTES.store(files::prune(&home.base, home.limit), Ordering::Relaxed);
                }
            }
        });
        Mutex::new(tx)
    });
    if writer.lock().unwrap_or_else(PoisonError::into_inner).try_send(job).is_err() {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
}

fn write(job: Job, n: u64) {
    let written = (|| {
        let descriptor = MTLBinaryArchiveDescriptor::new();
        let archive = job.device.newBinaryArchiveWithDescriptor_error(&descriptor).ok()?;
        match &job.pipeline {
            Pipeline::Render(d) => archive.addRenderPipelineFunctionsWithDescriptor_error(d).ok()?,
            Pipeline::Compute(d) => archive.addComputePipelineFunctionsWithDescriptor_error(d).ok()?,
        }
        let temporary = files::temporary(&job.path, n);
        if archive.serializeToURL_error(&url(&temporary)).is_err() {
            let _ = std::fs::remove_file(&temporary);
            return None;
        }
        files::commit(&temporary, &job.path, job.ms).ok()
    })();
    match written {
        Some(bytes) => {
            STORED.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
        None => {
            FAILED.fetch_add(1, Ordering::Relaxed);
        }
    }
}
