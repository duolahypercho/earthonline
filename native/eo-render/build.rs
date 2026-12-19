// Digests of the code three cached stages can run, baked into the crate so an
// entry cached by other code is never read. An edit anywhere else in the
// renderer leaves these caches valid.
//
// SHOP_LIGHTS_SOURCE_HASH: the shop lights' placement (shop_lights.rs, its
// cache shop_light_cache.rs, eo-sky's trade table shops.rs; shop_light_cache.rs
// `key`). The kit planner's and the street's own digests reach that key
// through the kit's inputs key.
//
// LOW_FRONTAGE_SOURCE_HASH: the `--low-frontage-floor` front pick
// (low_frontage.rs), which plans kit buildings from outside the kit crate;
// it reaches the kit tile key through eo-kit `low_frontage_cache_tag`.
//
// LAWN_BLADES_SOURCE_HASH: the lawn blades' build (lawn_blades.rs, its sward
// and cache, the scene's layout, eo-landmarks' ground cover and vegetation
// with their tables, eo-data's ground scale; lawn_blades_cache.rs `key`).
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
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

fn digest(root: &Path, mut files: Vec<PathBuf>) -> u64 {
    files.sort();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for f in &files {
        println!("cargo:rerun-if-changed={}", f.display());
        f.strip_prefix(root).unwrap_or(f).to_string_lossy().replace('\\', "/").hash(&mut h);
        std::fs::read(f).unwrap_or_default().hash(&mut h);
    }
    h.finish()
}

mod cloud_lab;

fn main() {
    // A fixed-size procedural texture. Cargo caches the bake with its source.
    println!("cargo:rerun-if-changed=cloud_lab.rs");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("cumulus.r8"), cloud_lab::cumulus(18)).expect("write Cloud Lab field");

    println!("cargo:rustc-check-cfg=cfg(eo_resident_host)");
    println!("cargo:rerun-if-env-changed=EO_RESIDENT_HOST");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var("EO_RESIDENT_HOST").as_deref() == Ok("1")
    {
        println!("cargo:rustc-cfg=eo_resident_host");
    }
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());

    let shop = vec![root.join("src/shop_lights.rs"), root.join("src/shop_light_cache.rs"), root.join("../eo-sky/src/shops.rs")];
    println!("cargo:rustc-env=SHOP_LIGHTS_SOURCE_HASH={:016x}", digest(&root, shop));

    let low_frontage = vec![root.join("src/low_frontage.rs")];
    println!("cargo:rustc-env=LOW_FRONTAGE_SOURCE_HASH={:016x}", digest(&root, low_frontage));

    let mut lawn = vec![
        root.join("src/lawn_blades.rs"),
        root.join("src/lawn_blades_sward.rs"),
        root.join("src/lawn_blades_cache.rs"),
        root.join("src/scene.rs"),
        root.join("../eo-data/src/groundscale.rs"),
    ];
    walk(&root.join("../eo-landmarks/src"), &mut lawn);
    walk(&root.join("../eo-landmarks/data"), &mut lawn);
    let lawn = digest(&root, lawn);
    println!("cargo:rerun-if-changed=../eo-landmarks/src");
    println!("cargo:rerun-if-changed=../eo-landmarks/data");
    println!("cargo:rustc-env=LAWN_BLADES_SOURCE_HASH={lawn:016x}");
}
