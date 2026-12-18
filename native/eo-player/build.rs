fn main() {
    println!("cargo:rustc-check-cfg=cfg(eo_resident_host)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=EO_RESIDENT_HOST");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var("EO_RESIDENT_HOST").as_deref() == Ok("1")
    {
        println!("cargo:rustc-cfg=eo_resident_host");
    }
}
