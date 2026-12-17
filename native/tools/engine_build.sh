#!/bin/zsh
# Build the shared engine: the game with everything a running process can take (shader texts from
# disk, changed Rust code), and the tool that prepares such code. Run from anywhere; no launch.
#   tools/engine_build.sh [cargo switches]
cd ${0:A:h:h} || exit 1
# (statics keep their own names: a swap finds them by name)
export RUSTFLAGS="-C llvm-args=-aarch64-enable-global-merge=false"
# (parts of a crate that did not change are not compiled again)
export CARGO_INCREMENTAL=1
cargo build --release -p eo-app --features engine "$@" && cargo build --release -p eo-hot --features tool --target-dir target/hot-tool "$@"
