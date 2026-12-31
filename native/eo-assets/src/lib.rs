//! Assets of the native slice that come from the game's hand-built buildings:
//! the Blender building manifest, hash-verified GLB loading and cooking, the
//! binary model cache, the authored kit's materials, and placement.

pub mod bc; // BC7 for the renderer's cooked textures (tree impostors)
pub mod cache;
pub mod bc7; // the largest height a packed block can hold (`--hex-weight-skip`)
pub mod lawn_atlas;
pub mod cc0; // the CC0 texture sets read from outside the repository
pub mod virtual_texture;
pub mod facade_detail; // facade
pub mod glb;
pub mod extension_atlas;
pub mod material_extensions;
pub use eo_data::{material_live, material_record}; // contract 6: one sourced record per material (SU1, SU5; the cars' first, CM2)
pub mod furnished_rooms; // (`--furnished-rooms`) the lived-in rooms behind windows
pub mod interiors;
pub mod window_people; // (`--room-people`) the figures seen in the rooms behind windows
pub mod jpeg;
pub mod kit;
pub mod material_tags; // Earth-wide unified semantic material tags -> 4K CC0 sets, detail slots & wear tiers
pub mod mesh_polish;
pub mod park_models; // CC0 scanned park models (external/park-models) & shared textured GLB loader
pub mod park_textures_4k; // true 4K (4096px) CC0 photogrammetry PBR texture sets (external/park-textures-4k)
pub mod street_maps;
pub mod street_props_4k; // hash-verified 4K PBR upgrades of recurring SF sidewalk props
pub mod trim_sheet; // Priority 8 (`--trim-sheets`): 4K PBR architectural trim sheet layout & profile baker
pub mod validate;   // Priority 8: cook-time AAA asset quality validator, weighted normals, curvature & SU10 scan gate
pub mod vlog_props; // hash-verified SF street-vlog hero prop manifest & GLB verifier
pub mod manifest;
pub mod region;
pub mod placement;

pub use cache::{LoadSource, load_model};
pub use glb::{CookedMaterial, CookedModel, CookedPart, GlbCounts};
pub use kit::{KitLibrary, KitSpec};
pub use manifest::{AssetRef, BlenderBuilding, load_blender_buildings};
pub use placement::{Placement, PlacementConstants};

/// `native/cache` beside this crate (git-ignored; inside the game's folder in
/// a packaged build), or `EO_NATIVE_CACHE`.
pub fn default_cache_dir() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("EO_NATIVE_CACHE") {
        return p.into();
    }
    eo_data::native_dir().join("cache")
}
