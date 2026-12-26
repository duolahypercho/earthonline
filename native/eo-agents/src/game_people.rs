//! The library with the people the game draws, for tests that pose a body in a car: today the
//! generated humans (`--human-generator --human-body`), made from code. The one place to change
//! when other bodies take their place. A library with no body to pose is an error: a test that
//! cannot load people has tested nothing.

use crate::library::{CookOptions, Library, PeopleSource};
use anyhow::{Result, ensure};
use std::path::Path;

/// The library of `repo_root` with `options`' cars, the game's people, the seated and entry poses
/// baked and the player's live rig installed.
pub fn library(repo_root: &Path, options: CookOptions) -> Result<Library> {
    let options = CookOptions { vehicle_poses: true, generate_outfits: true, human_body: crate::humans::BodyStyle::Fitted, ..options };
    let mut lib = Library::load_opts(repo_root, Some(&repo_root.join("native/cache")), &PeopleSource::Off, options)?;
    ensure!(lib.meta.vehicle_poses && !lib.meta.people_models.is_empty(), "no people: {:?}", lib.meta.people_fallback);
    ensure!(lib.install_player_live_rig()? && lib.player_live_rig.is_some(), "the player's body has no live rig");
    Ok(lib)
}
