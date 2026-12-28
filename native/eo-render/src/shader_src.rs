//! WGSL shader source loading.
//!
//! By default (`not(feature = "disk-shaders")`), `crate::wgsl!("foo.wgsl")`
//! expands to `crate::wgsl!("foo.wgsl")` so release builds remain self-contained.
//!
//! With `--features disk-shaders`, `crate::wgsl!("foo.wgsl")` reads from disk
//! at runtime relative to the calling `.rs` file (matching `include_str!`
//! semantics) instead of embedding the file, so editing any `.wgsl` file does
//! not trigger a Rust recompile of `eo-render`.

use std::fmt;
use std::ops::Deref;

// Only the compilation worker enters a scope. A failed compile (including a
// panic in a source generator) cannot replace the running game's sources.
type Overrides = std::collections::BTreeMap<String, String>;
thread_local! {
    static PREVIEW: std::cell::RefCell<Overrides> = const { std::cell::RefCell::new(Overrides::new()) };
    /// This thread compiles a live edit (`scoped`): it reads the usual set, not the lab's overlay.
    static IN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn scoped<T>(files: Overrides, compile: impl FnOnce() -> T) -> T {
    struct Restore(Overrides, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREVIEW.replace(std::mem::take(&mut self.0));
            IN_SCOPE.set(self.1);
        }
    }
    let _restore = Restore(PREVIEW.replace(files), IN_SCOPE.replace(true));
    compile()
}

pub(crate) fn current(name: &str, original: &'static str) -> std::borrow::Cow<'static, str> {
    PREVIEW.with_borrow(|files| match files.get(name) {
        Some(text) => std::borrow::Cow::Owned(text.clone()),
        None => std::borrow::Cow::Borrowed(original),
    })
}

macro_rules! live_wgsl {
    // (`tt`, not `literal`: a `literal` handed on to `wgsl!` never matches its "look_common.wgsl"
    // arm, and the world's shaders were built with `TRUE_SOURCES` false under `--true-sources`)
    ($name:tt) => {
        (&*$crate::shader_src::current($name, $crate::wgsl!($name)))
    };
}
pub(crate) use live_wgsl;

/// (`disk-shaders`) The sources read so far, by (caller file, relative path).
#[cfg(feature = "disk-shaders")]
#[derive(Default)]
struct Sources {
    /// The usual set's, as first read: a tree edited later does not change them, so pipelines
    /// built again match the ones that were not.
    base: std::collections::HashMap<(&'static str, &'static str), &'static str>,
    /// (the resident lab) A directory laid over the shaders: a file in it named as a shader's
    /// relative path is read in that shader's place; a shader it does not hold is read as without it.
    dir: Option<std::path::PathBuf>,
    over: std::collections::HashMap<(&'static str, &'static str), &'static str>,
    /// The overlay files read since the overlay was last set.
    read: std::collections::BTreeSet<std::path::PathBuf>,
    /// Every text handed out, kept once (they live as long as the process).
    texts: std::collections::HashSet<&'static str>,
}

#[cfg(feature = "disk-shaders")]
static SOURCES: std::sync::Mutex<Option<Sources>> = std::sync::Mutex::new(None);

#[cfg(feature = "disk-shaders")]
fn with_sources<T>(f: impl FnOnce(&mut Sources) -> T) -> T {
    f(SOURCES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// (the resident lab) The overlay's files that pipelines built since `set_overlay` read
/// (a file of the overlay not in it reached no pipeline).
pub fn overlay_read() -> Vec<std::path::PathBuf> {
    #[cfg(feature = "disk-shaders")]
    {
        with_sources(|s| s.read.iter().cloned().collect())
    }
    #[cfg(not(feature = "disk-shaders"))]
    {
        vec![]
    }
}

/// (the resident lab) Read shaders from `dir` laid over the usual set from now
/// on (None: the usual set, as first read), so pipelines built after this read
/// the new text. Pipelines already built are unchanged, and a live edit's own
/// compile (`scoped`) never sees the overlay.
/// Without `disk-shaders` the sources are compiled in and this fails.
pub fn set_overlay(dir: Option<std::path::PathBuf>) -> anyhow::Result<()> {
    #[cfg(feature = "disk-shaders")]
    {
        if let Some(d) = &dir {
            anyhow::ensure!(d.is_dir(), "shader overlay {} is not a directory", d.display());
        }
        with_sources(|s| {
            s.dir = dir;
            s.over.clear();
            s.read.clear();
        });
        Ok(())
    }
    #[cfg(not(feature = "disk-shaders"))]
    {
        let _ = dir;
        anyhow::bail!("shader overlays need a build with --features eo-render/disk-shaders")
    }
}

#[cfg(feature = "disk-shaders")]
pub fn load(caller_file: &'static str, rel_path: &'static str) -> &'static str {
    use std::path::{Path, PathBuf};

    fn keep(s: &mut Sources, path: &Path) -> &'static str {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read WGSL shader {}: {e}", path.display()));
        if let Some(&kept) = s.texts.get(text.as_str()) {
            return kept;
        }
        let leaked: &'static str = Box::leak(text.into_boxed_str());
        s.texts.insert(leaked);
        leaked
    }

    let key = (caller_file, rel_path);
    with_sources(|s| {
        if !IN_SCOPE.get() {
            if let Some(&text) = s.over.get(&key) {
                return text;
            }
            // the overlay holds `<rel>` beside the caller's folder below `src/` (`groundcover/rock_cull.wgsl`), or flat.
            let over = s.dir.as_ref().and_then(|d| {
                let sub = caller_file.split_once("/src/").map(|(_, rest)| Path::new(rest).parent().unwrap_or(Path::new("")).to_path_buf()).unwrap_or_default();
                [d.join(&sub).join(rel_path), d.join(rel_path)].into_iter().find(|p| p.is_file())
            });
            if let Some(p) = over {
                let text = keep(s, &p);
                s.read.insert(p);
                s.over.insert(key, text);
                return text;
            }
        }
        if let Some(&text) = s.base.get(&key) {
            return text;
        }
        let full = if let Ok(dir) = std::env::var("EO_SHADER_DIR") {
            PathBuf::from(dir).join(rel_path)
        } else {
            // `file!()` is workspace-relative (e.g. `eo-render/src/foo.rs`), while
            // `CARGO_MANIFEST_DIR` is `.../native/eo-render`. Resolve relative to
            // the workspace root (parent of CARGO_MANIFEST_DIR).
            let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")));
            let caller_dir = ws_root
                .join(caller_file)
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
            caller_dir.join(rel_path)
        };
        let text = keep(s, &full);
        s.base.insert(key, text);
        text
    })
}

/// Const-compatible handle to a WGSL source string that supports both
/// `include_str!` and `--features disk-shaders`.
#[derive(Copy, Clone)]
pub struct WgslSrc(pub fn() -> &'static str);

impl WgslSrc {
    #[inline]
    pub fn as_str(self) -> &'static str {
        (self.0)()
    }
}

impl Deref for WgslSrc {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        (self.0)()
    }
}

impl AsRef<str> for WgslSrc {
    #[inline]
    fn as_ref(&self) -> &str {
        (self.0)()
    }
}

impl fmt::Display for WgslSrc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str((self.0)())
    }
}

impl From<WgslSrc> for std::borrow::Cow<'static, str> {
    #[inline]
    fn from(s: WgslSrc) -> Self {
        std::borrow::Cow::Borrowed((s.0)())
    }
}

#[cfg(not(feature = "disk-shaders"))]
#[macro_export]
macro_rules! wgsl {
    ("look_common.wgsl") => {
        $crate::true_sources::patched(include_str!("look_common.wgsl"), $crate::true_sources::on())
    };
    ($path:literal) => {
        include_str!($path)
    };
}

#[cfg(feature = "disk-shaders")]
#[macro_export]
macro_rules! wgsl {
    ("look_common.wgsl") => {
        $crate::true_sources::patched($crate::shader_src::load(file!(), "look_common.wgsl"), $crate::true_sources::on())
    };
    ($path:literal) => {
        $crate::shader_src::load(file!(), $path)
    };
}
