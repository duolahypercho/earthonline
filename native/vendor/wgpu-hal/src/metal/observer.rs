//! Earth Online change (see EARTH-ONLINE.md): a library that watches the Metal calls (diagnostic).
//!
//! With `EO_METAL_OBSERVER=<library>` the library is loaded before anything is made on a device,
//! and stays. Its constructor does the rest. (`DYLD_INSERT_LIBRARIES` does not get through the
//! system's own programs that start the game.) Without the variable nothing is loaded.

pub(super) fn load() {
    static LOADED: std::sync::Once = std::sync::Once::new();
    LOADED.call_once(|| {
        let Some(path) = std::env::var_os("EO_METAL_OBSERVER") else {
            return;
        };
        // SAFETY: running the library's constructor is what the variable asks for.
        match unsafe { libloading::Library::new(&path) } {
            Ok(library) => core::mem::forget(library),
            Err(error) => std::eprintln!("metal: no observer: {error}"),
        }
    });
}
