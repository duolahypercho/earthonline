//! Bake the Photoreal Trees species exported by `scripts/vegetation/photoreal-export.py` into
//! the stored impostors `--photoreal-impostors` loads (eo-render `photoreal_trees`):
//!
//!     cargo run --release -p eo-render --example photoreal_impostors -- \
//!         [<meshes dir> [<add-on zip>]]
//!
//! Defaults: `external/photoreal-trees/meshes` and
//! `external/photoreal-trees/photoreal_trees-1.0.1.zip`; writes
//! `public/assets/vegetation/photoreal/`.

fn main() -> anyhow::Result<()> {
    let repo = eo_data::DataPaths::discover()?.repo_root;
    let mut args = std::env::args().skip(1);
    let meshes = args.next().map(std::path::PathBuf::from).unwrap_or_else(|| repo.join("external/photoreal-trees/meshes"));
    let addon = args.next().map(std::path::PathBuf::from).unwrap_or_else(|| repo.join("external/photoreal-trees/photoreal_trees-1.0.1.zip"));
    eo_render::photoreal_trees::bake_stored(&meshes, &addon, &repo.join(eo_render::photoreal_trees::DIR))
}
