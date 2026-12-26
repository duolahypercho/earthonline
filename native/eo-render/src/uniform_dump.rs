//! With `EO_PIPELINE_DUMP=<folder>` (see vendor/wgpu-hal/EARTH-ONLINE.md) the frame's uniform
//! blocks go there too: `uniform-<name>-<k>.bin`, one a second, the last eight kept, and the
//! city's material and object tables as `table-<name>.bin`. Beside the shaders they show which
//! branches the current settings and materials can reach. Without the variable nothing is written.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const KEPT: usize = 8;

fn dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("EO_PIPELINE_DUMP").map(PathBuf::from)).as_ref()
}

fn write(dir: &std::path::Path, file: &str, bytes: &[u8]) {
    let path = dir.join(file);
    if let Err(e) = std::fs::write(&path, bytes) {
        eprintln!("{}: {e}", path.display());
    }
}

/// The table `name` as the city's shaders will read it.
pub(crate) fn table(name: &str, bytes: &[u8]) {
    if let Some(dir) = dir() {
        write(dir, &format!("table-{name}.bin"), bytes);
    }
}

/// `bytes` as they were just written to the block `name`.
pub(crate) fn note(name: &'static str, bytes: &[u8]) {
    static LAST: Mutex<Option<HashMap<&'static str, (Instant, usize)>>> = Mutex::new(None);
    let Some(dir) = dir() else { return };
    let now = Instant::now();
    let k = {
        let mut last = LAST.lock().unwrap();
        let row = last.get_or_insert_default().entry(name);
        match row {
            std::collections::hash_map::Entry::Occupied(mut o) => {
                if now - o.get().0 < Duration::from_secs(1) {
                    return;
                }
                let k = o.get().1 + 1;
                o.insert((now, k));
                k
            }
            std::collections::hash_map::Entry::Vacant(v) => v.insert((now, 0)).1,
        }
    };
    write(dir, &format!("uniform-{name}-{}.bin", k % KEPT), bytes);
}
