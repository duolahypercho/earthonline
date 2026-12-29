// For the joins' disk cache (src/cache.rs):
// - STRUCTURES_SOURCE_HASH, a digest of the code and compiled-in data the
//   structures' build can run beyond the street's (whose digest,
//   eo-street's STREET_WORLD_SOURCE_HASH, covers eo-street, eo-data,
//   eo-streetscape and the standards): this crate and eo-landmarks (its
//   sources and the bridge, tunnel and landmark tables it compiles in). An
//   edit anywhere else leaves the cache valid.
// - switches.rs, every command-line switch ("--...") and environment
//   variable ("EO_...") these crates and eo-data name in a string literal
//   (but src/cache.rs, which names them to leave them out): the
//   ones the build may read straight from the command line, whose values the
//   key takes (cache.rs `switch_values`), so a switch added later is in the
//   key without anyone listing it.
use std::hash::{Hash, Hasher};

fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// Strip `#[cfg(test)]` and `#[test]` items so test-only switch literals never pollute `NAMED_ARGS`.
fn strip_tests(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < lines.len() {
        let t = lines[i].trim();
        if t != "#[cfg(test)]" && t != "#[test]" {
            out.push_str(lines[i]);
            out.push('\n');
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < lines.len() && lines[j].trim_start().starts_with("#[") {
            j += 1;
        }
        if lines.get(j).is_some_and(|l| l.trim().ends_with(';')) {
            i = j + 1;
            continue;
        }
        let (mut depth, mut opened, mut k) = (0i32, false, j);
        while k < lines.len() {
            for c in lines[k].chars() {
                match c {
                    '{' => {
                        depth += 1;
                        opened = true;
                    }
                    '}' => depth -= 1,
                    _ => {}
                }
            }
            k += 1;
            if opened && depth <= 0 {
                break;
            }
        }
        i = k;
    }
    out
}

/// The string literals in `text` that start with `prefix` and run on in `[A-Za-z0-9_-]`.
fn literals(text: &str, prefix: &str, out: &mut std::collections::BTreeSet<String>) {
    let quoted = format!("\"{prefix}");
    let mut rest = text;
    while let Some(i) = rest.find(&quoted) {
        let tail = &rest[i + 1..];
        let end = tail.find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_')).unwrap_or(tail.len());
        if tail[end..].starts_with('"') && end > prefix.len() {
            out.insert(tail[..end].to_string());
        }
        rest = &tail[end..];
    }
}

fn main() {
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut files = vec![];
    walk(&root.join("src"), &mut files);
    walk(&root.join("../eo-landmarks/src"), &mut files);
    walk(&root.join("../eo-landmarks/data"), &mut files);
    // The Palace is placed on the finished ground after the deck solve.
    // Its ornament, terrain samples and switches belong to the site's own
    // cache. Editing a column must not regrade the city's road bridges.
    let palace = root.join("../eo-landmarks/src/palace");
    files.retain(|f| !f.starts_with(&palace) && *f != palace.with_extension("rs"));
    files.sort();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for f in &files {
        println!("cargo:rerun-if-changed={}", f.display());
        f.strip_prefix(&root).unwrap_or(f).to_string_lossy().replace('\\', "/").hash(&mut h);
        std::fs::read(f).unwrap_or_default().hash(&mut h);
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=../eo-landmarks/src");
    println!("cargo:rerun-if-changed=../eo-landmarks/data");
    println!("cargo:rustc-env=STRUCTURES_SOURCE_HASH={:016x}", h.finish());

    let mut scanned = files.clone();
    walk(&root.join("../eo-data/src"), &mut scanned);
    println!("cargo:rerun-if-changed=../eo-data/src");
    let (mut args, mut env) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    // (cache.rs names switches only to leave them out of the key and in its tests)
    for f in scanned.iter().filter(|f| f.extension().is_some_and(|x| x == "rs") && !f.ends_with("src/cache.rs")) {
        // The driving presets mention play and bench modes only to select
        // cars, lights and controls. None of these inputs builds a deck.
        if f.ends_with("eo-data/src/drive_next.rs") {
            continue;
        }
        let text = strip_tests(&std::fs::read_to_string(f).unwrap_or_default());
        literals(&text, "--", &mut args);
        literals(&text, "EO_", &mut env);
    }
    let list = |s: &std::collections::BTreeSet<String>| s.iter().map(|a| format!("    {a:?},\n")).collect::<String>();
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("switches.rs");
    std::fs::write(
        out,
        format!(
            "/// Command-line switches named in eo-structures, eo-landmarks and eo-data (build.rs).\npub const NAMED_ARGS: &[&str] = &[\n{}];\n/// Environment variables named there.\npub const NAMED_ENV: &[&str] = &[\n{}];\n",
            list(&args),
            list(&env)
        ),
    )
    .unwrap();
}
