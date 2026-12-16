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
}

pub(crate) fn scoped<T>(files: Overrides, compile: impl FnOnce() -> T) -> T {
    struct Restore(Overrides);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREVIEW.replace(std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(PREVIEW.replace(files));
    compile()
}

pub(crate) fn current(name: &str, original: &'static str) -> std::borrow::Cow<'static, str> {
    PREVIEW.with_borrow(|files| match files.get(name) {
        Some(text) => std::borrow::Cow::Owned(text.clone()),
        None => std::borrow::Cow::Borrowed(original),
    })
}

macro_rules! live_wgsl {
    ($name:literal) => {
        (&*$crate::shader_src::current($name, $crate::wgsl!($name)))
    };
}
pub(crate) use live_wgsl;

#[cfg(feature = "disk-shaders")]
pub fn load(caller_file: &'static str, rel_path: &'static str) -> &'static str {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<(&'static str, &'static str), &'static str>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = map.get(&(caller_file, rel_path)) {
        return s;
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
    let text = std::fs::read_to_string(&full)
        .unwrap_or_else(|e| panic!("failed to read WGSL shader {}: {e}", full.display()));
    let leaked: &'static str = Box::leak(text.into_boxed_str());
    map.insert((caller_file, rel_path), leaked);
    leaked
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
    ($path:literal) => {
        include_str!($path)
    };
}

#[cfg(feature = "disk-shaders")]
#[macro_export]
macro_rules! wgsl {
    ($path:literal) => {
        $crate::shader_src::load(file!(), $path)
    };
}
