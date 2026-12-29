//! The commit the binary is built from, for the capture manifests
//! (`EO_BUILD_COMMIT`, "unknown" without git). Rebuilt when HEAD moves.

use std::path::PathBuf;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

fn main() {
    // The main thread builds the city renderer before any worker can take
    // over. Its Windows stack is set by the executable, independently of
    // RUST_MIN_STACK. Reserve room for the renderer and Vulkan pipelines,
    // leaving the initial commit and the worker threads unchanged.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        println!("cargo:rustc-link-arg-bin=eo-app=/STACK:33554432");
    }
    println!("cargo:rustc-check-cfg=cfg(eo_resident_host)");
    println!("cargo:rerun-if-env-changed=EO_RESIDENT_HOST");
    if std::env::var_os("CARGO_FEATURE_ENGINE").is_some()
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var("EO_RESIDENT_HOST").as_deref() == Ok("1")
    {
        println!("cargo:rustc-cfg=eo_resident_host");
    }
    println!("cargo:rerun-if-changed=build.rs");
    let commit = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=EO_BUILD_COMMIT={commit}");
    // HEAD, the branch it names and the packed refs: the commit changes only with one of them.
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let branch = git(&["rev-parse", "--symbolic-full-name", "HEAD"]);
    // HEAD's reflog too: it changes on every commit, checkout or rebase of this worktree, also when
    // the branch's ref was packed at build time and had no file to watch (the stamp then stayed old).
    let mut watch = vec![
        git(&["rev-parse", "--git-path", "HEAD"]),
        git(&["rev-parse", "--git-path", "logs/HEAD"]),
        git(&["rev-parse", "--git-path", "packed-refs"]),
    ];
    if let Some(b) = branch.filter(|b| b.starts_with("refs/")) {
        watch.push(git(&["rev-parse", "--git-path", &b]));
    }
    for p in watch.into_iter().flatten() {
        let p = PathBuf::from(p);
        let p = if p.is_absolute() { p } else { dir.join(p) };
        // a missing file would rerun this script on every build (a packed ref has no file of its own).
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    sky_flags(&dir);
}

/// Discover renderer booleans at build time.
fn option_fields(dir: &std::path::Path, file: &str, name: &str, ty_name: &str) -> Vec<String> {
    let path = dir.join(file);
    println!("cargo:rerun-if-changed={}", path.display());
    let src = std::fs::read_to_string(&path).expect("read renderer options");
    let marker = format!("pub struct {name} {{");
    let (_, rest) = src.split_once(&marker).expect("render option struct");
    let (body, _) = rest.split_once("\n}").expect("render option struct closes");
    body.lines().filter_map(|line| {
        let (name, ty) = line.trim().strip_prefix("pub ")?.split_once(':')?;
        (ty.trim().trim_end_matches(',') == ty_name).then(|| name.trim().to_owned())
    }).collect()
}

fn sky_flags(dir: &std::path::Path) {
    let sky = option_fields(dir, "../eo-render/src/sky.rs", "SkyOptions", "bool");
    let look = option_fields(dir, "../eo-render/src/look.rs", "LookOptions", "bool");
    let lighting = option_fields(dir, "../eo-render/src/look.rs", "LightingOptions", "bool");
    let shaders = option_fields(dir, "../eo-render/src/look.rs", "ShaderFeatures", "bool");
    // The rail flags are runtime uniforms with their pipelines already attached; the tree
    // shadows' is a bit of the props pass's own uniform.
    const LIVE_LOOK: &[&str] = &["rail_lighting", "rail_finish", "tree_shadow_detail"];
    let mut out = String::from("// Generated from renderer option structs.\n");
    let mut fields: Vec<_> = sky.iter().map(|name| (name.as_str(), format!("sky.{name}"))).collect();
    for &name in LIVE_LOOK {
        assert!(look.iter().any(|field| field == name), "unknown live LookOptions field {name}");
        fields.push((name, name.to_string()));
    }
    for (i, (_, path)) in fields.iter().enumerate() {
        out.push_str(&format!("fn flag_get_{i}(s: &LookOptions) -> bool {{ s.{path} }}\n"));
        out.push_str(&format!("fn flag_set_{i}(s: &mut LookOptions, v: bool) {{ s.{path} = v; }}\n"));
    }
    out.push_str("pub const SPECS: &[FlagSpec] = &[\n");
    for (i, (name, _)) in fields.iter().enumerate() {
        let cli = if *name == "contact" { "contact-shadows".into() } else { name.replace('_', "-") };
        out.push_str(&format!("    FlagSpec {{ name: {name:?}, cli: {cli:?}, get: flag_get_{i}, set: flag_set_{i} }},\n"));
    }
    out.push_str("];\n");
    out.push_str("pub const LOOK_OPTIONS: &[(&str, fn(&LookOptions) -> Option<bool>)] = &[\n");
    for name in &look {
        out.push_str(&format!("    ({name:?}, |s| Some(s.{name})),\n"));
    }
    for name in &lighting {
        out.push_str(&format!("    (\"lighting.{name}\", |s| Some(s.lighting.{name})),\n"));
    }
    for name in option_fields(dir, "../eo-render/src/look.rs", "LookOptions", "Option<bool>") {
        out.push_str(&format!("    ({name:?}, |s| s.{name}),\n"));
    }
    out.push_str("];\n");
    out.push_str("pub const LEVEL_OPTIONS: &[(&str, fn(&LookOptions) -> u8)] = &[\n");
    for (file, name, prefix) in [
        ("../eo-render/src/look.rs", "LookOptions", ""),
        ("../eo-render/src/look.rs", "LightingOptions", "lighting."),
        ("../eo-render/src/sky.rs", "SkyOptions", "sky."),
    ] {
        for field in option_fields(dir, file, name, "u8") {
            out.push_str(&format!("    (\"{prefix}{field}\", |s| s.{prefix}{field}),\n"));
        }
    }
    out.push_str("];\n");
    out.push_str("pub const SHADER_OPTIONS: &[(&str, fn(&eo_render::look::ShaderFeatures) -> bool)] = &[\n");
    for name in &shaders {
        out.push_str(&format!("    ({name:?}, |s| s.{name}),\n"));
    }
    out.push_str("];\n");
    // Read the same typed launch fields the game uses. The generated
    // accessors never supply their own defaults.
    out.push_str("pub(crate) const APP_OPTIONS: &[(&str, fn(&crate::Args) -> bool)] = &[\n");
    for (file, name, prefix) in [
        ("src/main.rs", "Args", ""),
        ("src/props.rs", "Props2Args", "props2."),
    ] {
        for field in option_fields(dir, file, name, "bool") {
            if field == "capture" || field.starts_with("no_") { continue; }
            let cli = match field.as_str() {
                "lounge_motions" => "lounge".to_owned(),
                "capture_park" => "capture-golden-gate-park".to_owned(),
                _ => field.replace('_', "-"),
            };
            out.push_str(&format!("    ({cli:?}, |s| s.{prefix}{field}),\n"));
        }
    }
    out.push_str("];\n");
    let out_path = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("sky_flags_generated.rs");
    std::fs::write(out_path, out).expect("write generated render flags");
}
