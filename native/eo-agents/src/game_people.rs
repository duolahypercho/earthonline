//! Test the seated and entry poses on the native motion rig. Use the actual
//! player mesh where installed. Without private art the tests bind the same
//! joints to an empty mesh so no visual substitute can enter the game.

use crate::library::{CookOptions, Library, PeopleSource};
use anyhow::{Result, ensure};
use std::path::Path;

/// The library of `repo_root` with `options`' cars, the game's people, the seated and entry poses
/// baked and the player's live rig installed.
pub fn library(repo_root: &Path, options: CookOptions) -> Result<Library> {
    let options = CookOptions { vehicle_poses: true, ..options };
    let mut lib = Library::load_opts(repo_root, Some(&repo_root.join("native/cache")), &PeopleSource::MetaHuman, options)?;
    if let Some(root) = eo_data::external::METAHUMAN_ACTOR.root().filter(|p| p.join("cast.json").is_file()) {
        lib = lib.with_metahuman_actor(&root)?;
    } else {
        lib.meta.player_model = motion_fixture(&mut lib)?;
    }
    ensure!(lib.meta.vehicle_poses && !lib.meta.people_models.is_empty(), "no people: {:?}", lib.meta.people_fallback);
    ensure!(lib.install_player_live_rig()? && lib.player_live_rig.is_some(), "the player's body has no live rig");
    Ok(lib)
}

/// Resident tests use a different slot from the lead, even with no installed
/// portraits. This palette has no triangles and never enters the play library.
pub fn motion_fixture(lib: &mut Library) -> Result<u32> {
    use crate::{CLASS_PERSON, GpuMesh, GpuModel, LODS};
    let joints = lib.meta.motion.group_bind.first().map_or(0, Vec::len) as u32;
    ensure!(joints >= crate::pose_pool::LIVE_POSE_JOINTS as u32, "missing native motion rig");
    let mesh = lib.meshes.len() as u32;
    let model = lib.models.len() as u32;
    lib.meshes.push(GpuMesh { pad: [lib.meta.reference_palette, joints, 0], ..Default::default() });
    lib.models.push(GpuModel { meshes: [mesh; LODS], class: CLASS_PERSON, joints, ..Default::default() });
    lib.meta.model_names.push("neutral motion test rig".into());
    lib.meta.people_models.push(model);
    lib.meta.motion.person_group.push(0);
    Ok(model)
}
