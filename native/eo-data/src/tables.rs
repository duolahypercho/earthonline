//! The crates' data tables (`<crate>/data/*.json`) read at run time from the
//! checkout the binary was built in, so an edit to one shows on the next run
//! without a build, and rebuilds none of the crates that read it
//! (`--no-live-data` turns the reads off).
//!
//! A table is named by its path under `native/`
//! (`eo-landmarks/data/ferry-building.json`). The crates that read one
//! through [`text`] do not compile it in. The binaries carry a copy of each
//! (the `eo-builtin` crate, handed over by [`install_builtin`] at the start
//! of `main`), so an edit rebuilds that one small crate and the binaries'
//! own crates, not every crate between the table and the binary.
//!
//! Which copy a read gets:
//!
//! * a binary with built-in copies, running inside the `native/` folder it
//!   reads ([`native_dir`](crate::native_dir): the folder it was built in,
//!   `target/release/eo-app`): the file there. When the file differs from
//!   the built-in copy, the first read says so, with both SHA-256 digests;
//! * the same binary run from elsewhere (an evidence `bin/` copy, a packaged
//!   build), or with `--no-live-data` or `EO_LIVE_DATA=0`: the built-in
//!   copy, the table as it was when the binary was built;
//! * a binary with no built-in copies (the crates' own test binaries): the
//!   file under `native_dir`, as every other `data/` table is read.
//!
//! A table that is neither on disk nor built in is an error naming it. One on disk that its
//! reader refuses is reported, and the built-in copy read in its place ([`parsed`]).
//! [`report`] lists every table read, its digest and its copy.

use anyhow::{Result, anyhow};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// The kill switch: every table from the binary's built-in copy (eo-app and eo-server accept it).
pub const NO_LIVE_DATA_SWITCH: &str = "--no-live-data";

/// The binary's built-in copies, (path under `native/`, text), set once by [`install_builtin`].
static BUILTIN: OnceLock<&'static [(&'static str, &'static str)]> = OnceLock::new();

/// Which copy of a table a read got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The file in the checkout.
    Checkout,
    /// The copy built into the binary.
    BuiltIn,
}

impl Origin {
    pub fn name(self) -> &'static str {
        match self {
            Origin::Checkout => "checkout",
            Origin::BuiltIn => "built-in",
        }
    }
}

/// One table as it was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    pub path: &'static str,
    pub origin: Origin,
    /// SHA-256 of the bytes read (lower-case hex).
    pub sha256: String,
    /// SHA-256 of the built-in copy, when there is one and it differs from what was read.
    pub builtin_sha256: Option<String>,
}

/// Hand the binary's built-in copies over: once, before any table is read.
pub fn install_builtin(tables: &'static [(&'static str, &'static str)]) {
    let _ = BUILTIN.set(tables);
}

/// The binary's built-in copy of a table.
pub fn builtin(path: &str) -> Option<&'static str> {
    BUILTIN.get().and_then(|t| t.iter().find(|(p, _)| *p == path)).map(|(_, s)| *s)
}

/// Reads go to the checkout unless `--no-live-data` is on the command line or `EO_LIVE_DATA` is `0`.
pub fn live_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("EO_LIVE_DATA").map_or(true, |v| v != "0") && !std::env::args().any(|a| a == NO_LIVE_DATA_SWITCH))
}

/// Whether the running binary sits inside `native` (the folder the tables are read from).
fn runs_inside(native: &Path) -> bool {
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    std::env::current_exe().is_ok_and(|exe| canon(&exe).starts_with(canon(native)))
}

/// The copy [`text`] reads, before the file system has its say: the built-in copy when the
/// binary has one and either reads are off or it runs outside its folder; else the checkout.
pub fn choose(live: bool, inside: bool, has_builtin: bool) -> Origin {
    if has_builtin && !(live && inside) { Origin::BuiltIn } else { Origin::Checkout }
}

/// Whether this process reads the checkout's files over its built-in copies: reads on, and the
/// binary inside its own folder.
pub fn live_here() -> bool {
    live_on() && runs_inside(&crate::native_dir())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    sha256(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

type Reads = BTreeMap<&'static str, (&'static str, Read)>;

fn reads() -> &'static Mutex<Reads> {
    static R: OnceLock<Mutex<Reads>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// The table at `path` (under `native/`), read once per process; every later call returns the same text.
pub fn text(path: &'static str) -> Result<&'static str> {
    let mut map = reads().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((s, _)) = map.get(path) {
        return Ok(s);
    }
    let native = crate::native_dir();
    let builtin = builtin(path);
    let (text, origin) = match (choose(live_on(), runs_inside(&native), builtin.is_some()), builtin) {
        (Origin::BuiltIn, Some(b)) => (b, Origin::BuiltIn),
        _ => {
            let file = native.join(path);
            match std::fs::read_to_string(&file) {
                Ok(s) => (&*Box::leak(s.into_boxed_str()), Origin::Checkout),
                // the checkout lost the file: the copy this binary was built with
                Err(e) => match builtin {
                    Some(b) => {
                        eprintln!("data: {path}: {} not read ({e}); the built-in copy stands", file.display());
                        (b, Origin::BuiltIn)
                    }
                    None => return Err(anyhow!("data: {path}: reading {}: {e} (this binary has no built-in copy)", file.display())),
                },
            }
        }
    };
    let sha256 = sha256_hex(text.as_bytes());
    let builtin_sha256 = builtin.map(|b| sha256_hex(b.as_bytes())).filter(|b| *b != sha256);
    if let Some(b) = &builtin_sha256 {
        eprintln!(
            "data: {path} read from the checkout (sha256 {}), not the built-in copy (sha256 {}): the file changed after this binary was built ({NO_LIVE_DATA_SWITCH} reads the built-in copy)",
            &sha256[..16],
            &b[..16]
        );
    }
    map.insert(path, (text, Read { path, origin, sha256, builtin_sha256 }));
    Ok(text)
}

/// The table at `path` as `parse` reads it. A file `parse` refuses is reported, and from then
/// on the copy built into the binary is the table: a slip in a file is no reason for the game
/// to stop. Without such a copy (a crate's own tests), or when it is refused too, the error
/// stands.
pub fn parsed<T>(path: &'static str, parse: impl Fn(&'static str) -> Result<T>) -> Result<T> {
    let value = parse(text(path)?);
    let (Err(e), Some(copy)) = (&value, builtin(path)) else { return value };
    let Ok(good) = parse(copy) else { return value };
    eprintln!("data: {path} is not used: {e:#}; the copy built into this binary stands");
    set(path, copy, Origin::BuiltIn);
    Ok(good)
}

/// `text` is the table at `path` for every read from now on.
fn set(path: &'static str, text: &'static str, origin: Origin) {
    let sha256 = sha256_hex(text.as_bytes());
    let builtin_sha256 = builtin(path).map(|b| sha256_hex(b.as_bytes())).filter(|b| *b != sha256);
    reads().lock().unwrap_or_else(|e| e.into_inner()).insert(path, (text, Read { path, origin, sha256, builtin_sha256 }));
}

/// (tests) `text` as if the checkout's file at `path` held it.
#[doc(hidden)]
pub fn stand_in(path: &'static str, text: &'static str) {
    set(path, text, Origin::Checkout);
}

/// Every table read so far, in path order.
pub fn report() -> Vec<Read> {
    reads().lock().unwrap_or_else(|e| e.into_inner()).values().map(|(_, r)| r.clone()).collect()
}

/// A digest of every table this binary carries, as this run reads it (the
/// checkout's file or the built-in copy, by [`text`]). A cache whose key holds
/// a build-time digest of a crate's sources and `data/` (eo-structures'
/// `STRUCTURES_SOURCE_HASH`) adds this too: a table edited after the build is
/// read live, and the build-time digest still names the old one. Unedited,
/// it is the same on every run of a build, and on builds with the same
/// tables. With no built-in copies (a crate's test binary, rebuilt by cargo
/// when its tables change) it digests nothing.
pub fn digest() -> &'static str {
    static D: OnceLock<String> = OnceLock::new();
    D.get_or_init(|| {
        let tables: &[(&'static str, &'static str)] = BUILTIN.get().copied().unwrap_or(&[]);
        let read: Vec<(&str, &str)> = tables.iter().map(|&(path, copy)| (path, text(path).unwrap_or(copy))).collect();
        digest_of(&read)
    })
}

/// The digest of `(path, text)` pairs, in the order given (lower-case hex).
pub fn digest_of(tables: &[(&str, &str)]) -> String {
    let mut h = Sha256::new();
    for (path, text) in tables {
        for s in [path, text] {
            h.update((s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_binary_reads_its_checkout_only_inside_it_and_with_reads_on() {
        // (live, inside, has a built-in copy) -> the copy read
        assert_eq!(choose(true, true, true), Origin::Checkout);
        assert_eq!(choose(true, false, true), Origin::BuiltIn, "a copied or packaged binary keeps its own tables");
        assert_eq!(choose(false, true, true), Origin::BuiltIn, "--no-live-data");
        assert_eq!(choose(false, false, true), Origin::BuiltIn);
        // no built-in copy (a crate's test binary): the checkout, whatever the switch
        for (live, inside) in [(true, true), (true, false), (false, true), (false, false)] {
            assert_eq!(choose(live, inside, false), Origin::Checkout);
        }
    }

    #[test]
    fn a_table_is_read_once_and_its_digest_reported() {
        let path = "eo-landmarks/data/ferry-building.json";
        let a = text(path).unwrap();
        let b = text(path).unwrap();
        assert!(std::ptr::eq(a, b), "the second read returns the first text");
        let disk = std::fs::read(crate::native_dir().join(path)).unwrap();
        assert_eq!(a.as_bytes(), disk.as_slice());
        let r = report().into_iter().find(|r| r.path == path).unwrap();
        assert_eq!(r.origin, Origin::Checkout, "this test binary has no built-in copies");
        assert_eq!(r.sha256, sha256_hex(&disk));
        assert_eq!(r.builtin_sha256, None);
        assert_eq!(r.sha256.len(), 64);
    }

    /// A crate's own test binary has no built-in copy: a broken table is its error. (The
    /// fallback itself: eo-builtin tests/broken_tables.rs.)
    #[test]
    fn a_refused_table_without_a_built_in_copy_is_an_error() {
        let path = "eo-data/data/refused.json";
        stand_in(path, "{");
        let e = parsed(path, |t| Ok(serde_json::from_str::<serde_json::Value>(t)?)).unwrap_err().to_string();
        assert!(e.contains("EOF"), "{e}");
        assert_eq!(parsed(path, |t| Ok(t.len())).unwrap(), 1);
    }

    #[test]
    fn the_tables_digest_follows_every_path_and_text() {
        let a = [("eo-landmarks/data/a.json", "{\"x\": 1}"), ("eo-landmarks/data/b.json", "[]")];
        let same = digest_of(&a);
        assert_eq!(same, digest_of(&a), "the same tables give the same digest");
        assert_eq!(same.len(), 64);
        let edited = [a[0], ("eo-landmarks/data/b.json", "[1]")];
        assert_ne!(same, digest_of(&edited), "an edited table moves it");
        let renamed = [a[0], ("eo-landmarks/data/c.json", "[]")];
        assert_ne!(same, digest_of(&renamed), "a renamed table moves it");
        // lengths are fed, so text cannot slide across the path / text boundary
        assert_ne!(digest_of(&[("ab", "c")]), digest_of(&[("a", "bc")]));
        // no built-in copies here (a test binary): the digest of no tables, the same every call
        assert_eq!(digest(), digest_of(&[]));
        assert!(std::ptr::eq(digest(), digest()));
    }

    #[test]
    fn a_missing_table_is_an_error_that_names_it() {
        let e = text("eo-data/data/no-such-table.json").unwrap_err().to_string();
        assert!(e.contains("eo-data/data/no-such-table.json") && e.contains("no built-in copy"), "{e}");
    }
}
