//! Load one trusted, locally built generation. The owner keeps its Library
//! through the last call to destroy. No hook or plugin object may outlive it.

use super::abi::*;
use anyhow::{Context, Result, ensure};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

// macOS <dlfcn.h>. Restrict the getter lookup to this image, including when
// another generation with the same exported name is still in use.
const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x4;
const RTLD_FIRST: c_int = 0x100;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *mut c_char;
}

fn error() -> anyhow::Error {
    // SAFETY: copy this thread's error before the next call to dyld.
    let message = unsafe { dlerror() };
    if message.is_null() {
        anyhow::anyhow!("no dyld diagnostic")
    } else {
        anyhow::anyhow!("{}", unsafe { CStr::from_ptr(message) }.to_string_lossy())
    }
}

struct Image(NonNull<c_void>);

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: one dlopen reference, including on a failed ABI check.
        unsafe { dlclose(self.0.as_ptr()) };
    }
}

pub(super) struct Library {
    api: Api,
    _image: Image,
}

impl Library {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let file = CString::new(path.canonicalize()?.as_os_str().as_bytes())?;
        // SAFETY: the file name is terminated and stays alive through dlopen.
        let handle = unsafe { dlopen(file.as_ptr(), RTLD_NOW | RTLD_LOCAL | RTLD_FIRST) };
        let image = Image(
            NonNull::new(handle)
                .ok_or_else(error)
                .with_context(|| format!("load {}", path.display()))?,
        );
        // SAFETY: the image is pinned and its one entry point has this fixed signature.
        let symbol = unsafe { dlsym(image.0.as_ptr(), c"eo_resident_v2".as_ptr()) };
        let symbol = NonNull::new(symbol)
            .ok_or_else(error)
            .context("missing eo_resident_v2")?;
        let get: unsafe extern "C" fn() -> *const Api =
            unsafe { std::mem::transmute(symbol.as_ptr()) };
        // SAFETY: the resident getter returns a static table in this image.
        let api = unsafe { checked(get()) }?;
        Ok(Self { api, _image: image })
    }

    pub(super) fn api(&self) -> &Api {
        &self.api
    }
}

/// A non-null pointer must provide a readable header and, if it matches,
/// a table with the declared size and calling conventions.
const HOOKS: [&str; 10] = ["create", "save", "destroy", "frame", "fly", "focus", "view", "motion", "world", "water"];

unsafe fn checked(table: *const Api) -> Result<Api> {
    type Header = [u64; 2];
    const _: () =
        assert!(size_of::<Api>() == size_of::<Header>() + HOOKS.len() * size_of::<*const ()>());
    ensure!(
        !table.is_null() && table.is_aligned(),
        "invalid resident API pointer"
    );
    // SAFETY: only the fixed header is guaranteed for other ABI versions.
    let [version, size] = unsafe { table.cast::<Header>().read() };
    ensure!(
        version == VERSION,
        "resident ABI {version}, expected {VERSION}"
    );
    ensure!(
        size == API_SIZE,
        "resident API size {size}, expected {API_SIZE}"
    );
    // SAFETY: inspect each nullable word before ever creating an Api, whose
    // extern function pointers must all be non-null even when never called.
    let hooks = unsafe { table.cast::<Header>().add(1).cast::<*const ()>() };
    for (index, name) in HOOKS.iter().enumerate() {
        ensure!(
            !unsafe { hooks.add(index).read() }.is_null(),
            "missing resident hook {name}"
        );
    }
    Ok(unsafe { table.read() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_incompatible_header_needs_no_read_of_the_hooks() {
        // SAFETY: the wrong version or size makes the two-word header sufficient.
        unsafe {
            assert!(checked(std::ptr::null()).is_err());
            for header in [
                [VERSION + 1, API_SIZE],
                [VERSION, 16],
                [VERSION, API_SIZE + 8],
            ] {
                assert!(checked(header.as_ptr().cast()).is_err());
            }
        }
    }

    #[test]
    fn every_hook_is_required_before_the_table_can_be_used() {
        #[repr(C)]
        struct Partial {
            header: [u64; 2],
            hooks: [*const (); HOOKS.len()],
        }
        extern "C" fn unused() {}
        for index in 0..HOOKS.len() {
            let mut table = Partial {
                header: [VERSION, API_SIZE],
                hooks: [unused as *const (); HOOKS.len()],
            };
            table.hooks[index] = std::ptr::null();
            // SAFETY: a complete buffer with a missing pointer. No hook is called.
            assert!(unsafe { checked((&raw const table).cast()) }.is_err());
        }
    }
}
