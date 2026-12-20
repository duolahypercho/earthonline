// intel_tex_2 0.5.0 (the CC0 sets' BC7 and BC5 compression) links a prebuilt
// C++ static library, ispc_texcomp_astc, without the C++ runtime it needs. On
// macOS and Windows the system links that runtime anyway; on Linux the final
// link fails on `__gxx_personality_v0`. Link the GNU C++ runtime there.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Invalidate locally derived page packs independently of the binary.
    let mut fingerprint = 0xcbf29ce484222325u64;
    for file in ["src/cc0.rs", "src/virtual_texture.rs"] {
        println!("cargo:rerun-if-changed={file}");
        for b in std::fs::read(file).expect("texture cooker source") {
            fingerprint = (fingerprint ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=EO_TEXTURE_COOK_HASH={fingerprint:016x}");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
