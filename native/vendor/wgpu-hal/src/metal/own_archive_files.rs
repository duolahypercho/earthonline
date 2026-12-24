// Earth Online change (`--own-shader-archives`, see vendor/wgpu-hal/EARTH-ONLINE.md): the
// files of the kept compiled pipelines. Only the standard library, so that eo-render can
// test it without a device.
//
// `<folder>/<macOS build>-<GPU>/<name>.binarchive` holds one pipeline; `<name>.ms` beside it
// says how long it took to compile. `<name>` is a hash of everything the pipeline was made
// from. A name that is wrong can cost a compile and no more: Metal takes a function from an
// archive only when the function and the descriptor are the ones asked for.
use core::hash::Hasher as _;
use std::{
    collections::hash_map::DefaultHasher,
    format, fs,
    path::{Path, PathBuf},
    string::{String, ToString as _},
    time::{Duration, SystemTime},
    vec::Vec,
};

pub(super) const EXTENSION: &str = "binarchive";

/// 32 hex digits for `text`.
pub(super) fn name(text: &str) -> String {
    let half = |seed: u8| {
        let mut h = DefaultHasher::new();
        h.write_u8(seed);
        h.write(text.as_bytes());
        h.finish()
    };
    format!("{:016x}{:016x}", half(1), half(2))
}

/// The folder of one system and card: letters, digits, `.`, `-` and `_` only.
pub(super) fn folder(base: &Path, os_build: &str, gpu: &str) -> PathBuf {
    let plain: String = format!("{os_build}-{gpu}")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' })
        .collect();
    base.join(plain)
}

/// The build number in the text of `SystemVersion.plist`.
pub(super) fn os_build(plist: &str) -> Option<&str> {
    let rest = plist.split_once("<key>ProductBuildVersion</key>")?.1;
    Some(rest.split_once("<string>")?.1.split_once("</string>")?.0)
}

/// The compile time kept beside `file`, in milliseconds.
pub(super) fn kept_ms(file: &Path) -> f64 {
    fs::read_to_string(file.with_extension("ms")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0.0)
}

/// Put the written `temporary` file in `file`'s place, with its compile time.
pub(super) fn commit(temporary: &Path, file: &Path, ms: f64) -> std::io::Result<u64> {
    let bytes = fs::metadata(temporary)?.len();
    fs::write(file.with_extension("ms"), format!("{ms:.0}"))?;
    fs::rename(temporary, file)?;
    Ok(bytes)
}

/// A name for the file while it is written, this process's own.
pub(super) fn temporary(file: &Path, n: u64) -> PathBuf {
    file.with_extension(format!("{}-{n}.tmp", std::process::id()))
}

/// `file` was used now.
pub(super) fn touch(file: &Path) {
    if let Ok(f) = fs::File::options().append(true).open(file) {
        let _ = f.set_modified(SystemTime::now());
    }
}

pub(super) fn remove(file: &Path) {
    let _ = fs::remove_file(file);
    let _ = fs::remove_file(file.with_extension("ms"));
}

/// Remove the longest unused archives under `base` (every system's and card's) until they
/// take `limit` bytes or less, and what a process that died left half written. The bytes left.
pub(super) fn prune(base: &Path, limit: u64) -> u64 {
    let mut kept: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let hour_ago = SystemTime::now() - Duration::from_secs(3600);
    for folder in fs::read_dir(base).into_iter().flatten().flatten() {
        for entry in fs::read_dir(folder.path()).into_iter().flatten().flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            match path.extension().map(|e| e.to_string_lossy().to_string()).as_deref() {
                Some(EXTENSION) => kept.push((used, meta.len(), path)),
                Some("tmp") if used < hour_ago => {
                    let _ = fs::remove_file(path);
                }
                _ => {}
            }
        }
    }
    kept.sort();
    let mut bytes: u64 = kept.iter().map(|k| k.1).sum();
    for (_, size, path) in kept {
        if bytes <= limit {
            break;
        }
        remove(&path);
        bytes -= size;
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("eo-own-archive-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_name_holds_the_whole_text() {
        assert_eq!(name("abc"), name("abc"));
        assert_ne!(name("abc"), name("abd"));
        assert_eq!(name("abc").len(), 32);
        assert_eq!(folder(Path::new("/c"), "26B118", "Apple M5 Ultra/x"), Path::new("/c/26B118-Apple_M5_Ultra_x"));
        let plist = "<dict><key>ProductBuildVersion</key>\n\t<string>26B118</string></dict>";
        assert_eq!(os_build(plist), Some("26B118"));
        assert_eq!(os_build("<dict/>"), None);
    }

    #[test]
    fn a_file_appears_whole_and_the_longest_unused_leave_first() {
        let base = scratch("prune");
        let dir = base.join("26B118-gpu");
        fs::create_dir_all(&dir).unwrap();
        let files: Vec<_> = ["old", "used", "new"].iter().map(|n| dir.join(n).with_extension(EXTENSION)).collect();
        for (i, file) in files.iter().enumerate() {
            let tmp = temporary(file, i as u64);
            fs::write(&tmp, [0u8; 100]).unwrap();
            assert!(!file.exists());
            assert_eq!(commit(&tmp, file, 1500.0).unwrap(), 100);
            assert!(!tmp.exists());
            assert_eq!(kept_ms(file), 1500.0);
            let age = Duration::from_secs(300 - 100 * i as u64);
            fs::File::options().append(true).open(file).unwrap().set_modified(SystemTime::now() - age).unwrap();
        }
        touch(&files[1]);
        assert_eq!(prune(&base, 1000), 300);
        assert_eq!(prune(&base, 200), 200);
        assert!(!files[0].exists() && !files[0].with_extension("ms").exists());
        assert!(files[1].exists() && files[2].exists());
        assert_eq!(prune(&base, 100), 100);
        assert!(files[1].exists(), "the one used last stays");
        fs::remove_dir_all(base).unwrap();
    }
}
