//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): with
//! `EO_PIPELINE_DUMP=<folder>`, every pipeline built leaves its MSL and fixed
//! state there, so that Apple's compiler can build it again outside the game
//! (its statistics, or an edit to try). Without the variable nothing is written.
//!
//! `<number>-<label>-<entry>.metal` is the text Metal was given. Next to it are
//! the same function without naga's loop counters (`.loops`), also without its
//! ray query state (`.rays`), and with no run-time check at all (`.none`).
//! `index.jsonl` has one line per pipeline.
//!
//! `EO_PIPELINE_DUMP_LABELS=<a,b>` keeps to the pipelines whose label has one of these in it.

use alloc::{
    format,
    string::{String, ToString as _},
    vec::Vec,
};
use core::{
    cell::RefCell,
    sync::atomic::{AtomicUsize, Ordering},
};
use std::{
    io::Write as _,
    path::PathBuf,
    sync::{Mutex, OnceLock},
};

static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);
static INDEX: Mutex<()> = Mutex::new(());

std::thread_local! {
    /// The stages of the pipeline being built on this thread.
    static STAGES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn dir() -> Option<&'static PathBuf> {
    DIR.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("EO_PIPELINE_DUMP")?);
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    })
    .as_ref()
}

/// Whether the pipeline of this label is written.
pub(super) fn on(label: Option<&str>) -> bool {
    static LABELS: OnceLock<Option<String>> = OnceLock::new();
    dir().is_some()
        && LABELS
            .get_or_init(|| std::env::var("EO_PIPELINE_DUMP_LABELS").ok())
            .as_ref()
            .is_none_or(|l| l.split(',').any(|l| label.unwrap_or_default().contains(l)))
}

/// The same entry point with fewer of naga's run-time checks.
pub(super) fn variants(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: &naga::back::msl::Options,
    pipeline: &naga::back::msl::PipelineOptions,
) -> Vec<(&'static str, String)> {
    use naga::proc::BoundsCheckPolicy::Unchecked;
    let mut o = options.clone();
    let mut out = Vec::new();
    let mut add = |name, o: &naga::back::msl::Options| {
        if let Ok((text, _)) = naga::back::msl::write_string(module, info, o, pipeline) {
            out.push((name, text));
        }
    };
    o.force_loop_bounding = false;
    add("loops", &o);
    o.ray_query_initialization_tracking = false;
    add("rays", &o);
    o.bounds_check_policies.index = Unchecked;
    o.bounds_check_policies.buffer = Unchecked;
    o.bounds_check_policies.image_load = Unchecked;
    o.emit_int_div_checks = false;
    add("none", &o);
    out
}

/// One stage of the pipeline this thread builds.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage(
    label: &str,
    entry: &str,
    function: &str,
    kind: naga::ShaderStage,
    relaxed_math: bool,
    immutable_buffers: usize,
    source: &str,
    variants: &[(&'static str, String)],
) {
    let Some(dir) = dir() else { return };
    let clean: String = label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .take(80)
        .collect();
    let name = format!("{:04}-{clean}-{entry}", NEXT.fetch_add(1, Ordering::Relaxed));
    let mut names = Vec::new();
    let _ = std::fs::write(dir.join(format!("{name}.metal")), source);
    for (variant, text) in variants {
        if std::fs::write(dir.join(format!("{name}.{variant}.metal")), text).is_ok() {
            names.push(format!("{variant:?}"));
        }
    }
    let row = format!(
        "{{\"stage\":\"{kind:?}\",\"file\":{name:?},\"function\":{function:?},\"entry\":{entry:?},\
         \"relaxed\":{relaxed_math},\"immutable\":{immutable_buffers},\"variants\":[{}]}}",
        names.join(",")
    );
    STAGES.with(|s| s.borrow_mut().push(row));
}

/// The pipeline this thread built, from its stages and `state` (JSON fields).
pub(super) fn pipeline(kind: &str, label: Option<&str>, state: impl FnOnce() -> String) {
    let Some(dir) = dir().filter(|_| on(label)) else {
        return;
    };
    let stages = STAGES.with(|s| core::mem::take(&mut *s.borrow_mut())).join(",");
    let state = state();
    let comma = if state.is_empty() { "" } else { "," };
    let row = format!(
        "{{\"kind\":{kind:?},\"label\":{:?},\"stages\":[{stages}]{comma}{state}}}\n",
        label.unwrap_or_default().to_string()
    );
    let _one = INDEX.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("index.jsonl"))
    {
        let _ = f.write_all(row.as_bytes());
    }
}
