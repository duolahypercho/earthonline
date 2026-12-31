//! Where the optional open assets are read from.
//!
//! Each public set (motion clips and walking styles, the
//! scanned CC0 surfaces, the sounds, the sign art, the far-shore elevation)
//! lives in `<repo>/external/<set>/`, a git-ignored folder that
//! `scripts/setup-assets.py` fills from the set's manifest. The set's
//! environment variable, when set and not empty, names another folder
//! instead. The repository is found as [`crate::DataPaths::discover`] finds
//! it (`EO_REPO_ROOT`, or the walk up to `public/data/sf/sf-city.json.gz`);
//! no path here is absolute.
//!
//! This only says where to look. Whether the folder holds a copy that
//! matches its manifest is each reader's own check, which refuses a folder
//! that does not and says why in one log line.
//!
//! `--no-external` ([`set_default_enabled`]) turns the default folder off:
//! only the variables are read, as before the folder existed.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The folder under the repository root that holds the sets.
pub const DIR: &str = "external";

/// One optional set: the variable that names its folder, and its folder under `external/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Set {
    pub env: &'static str,
    pub dir: &'static str,
}

/// Avatar-free clips (`native/assets/people-motions-manifest.json`).
pub const PEOPLE_MOTIONS: Set = Set { env: "EO_PEOPLE_MOTIONS_ROOT", dir: "people-motions" };
/// 100STYLE walking styles (`native/assets/100style-manifest.json`).
pub const PEOPLE_STYLES: Set = Set { env: "EO_PEOPLE_STYLES_ROOT", dir: "people-styles" };
/// Scanned CC0 surface sets (`native/assets/cc0-manifest.json`).
pub const CC0: Set = Set { env: "EO_CC0_ROOT", dir: "cc0" };
/// Sound clips (`native/assets/audio-manifest.json`).
pub const AUDIO: Set = Set { env: "EO_AUDIO_ROOT", dir: "audio" };
/// Official sign art and the sign font (`native/eo-props/data/sign-art-manifest.json`).
pub const SIGN_ART: Set = Set { env: "EO_SIGN_ART_ROOT", dir: "sign-art" };
/// Optional measured terrain, water depths and planting imagery (survey-manifest.json).
pub const SURVEY: Set = Set { env: "EO_SURVEY_ROOT", dir: "survey" };
/// Cooked yard ground and canopy, grouped by area.
pub const PARCELS: Set = Set { env: "EO_PARCELS_DIR", dir: "parcels" };
/// Far-shore elevation tiles (`native/assets/dem-manifest.json`).
pub const DEM: Set = Set { env: "EO_DEM_ROOT", dir: "dem" };
/// (`--hero-locomotion`) Curated 60 fps continuous athletic locomotion captures
/// for player motion matching (`native/assets/hero-motions-manifest.json`).
pub const HERO_MOTIONS: Set = Set { env: "EO_HERO_MOTIONS_ROOT", dir: "hero-motions" };

/// (`--npc-life` dogs) The owner's own dog sounds (`native/assets/animal-sounds-owner.json`):
/// made with a sound generator whose terms forbid handing the clips out as
/// loose files, so they are never in the public repository and
/// `scripts/setup-assets.py` does not fill this folder (not in [`ALL`]).
/// `scripts/assets/animals/build-animal-sounds-v1.py --fetch` copies them from
/// the private asset store (`EO_ASSET_REMOTE`); without them the game plays
/// the shipped CC0 sounds only.
pub const ANIMAL_SFX: Set = Set { env: "EO_ANIMAL_SFX_ROOT", dir: "animal-sfx" };

/// The fleet bodies' baked wear masks (`native/eo-agents/data/vehicle-masks.json`, step CM8
/// of Docs/CAR-MATERIALS-PLAN.md): built by `scripts/assets/enhance-vehicles/build_masks.py`
/// and kept in the asset store (`EO_ASSET_REMOTE`), not in the repository, so
/// `scripts/setup-assets.py` does not fill this folder (not in [`ALL`]); `build_masks.py
/// --fetch` does. Without them every car is drawn without masks.
pub const VEHICLE_MASKS: Set = Set { env: "EO_VEHICLE_MASKS_ROOT", dir: "vehicle-masks" };

/// The fleet bodies' crash cages and cage weights (`native/eo-agents/data/vehicle-cages.json`,
/// step CM11 of Docs/CAR-MATERIALS-PLAN.md): built by
/// `scripts/assets/enhance-vehicles/build_cages.py` and kept in the asset store
/// (`EO_ASSET_REMOTE`), not in the repository, so `scripts/setup-assets.py` does not fill this
/// folder (not in [`ALL`]); `build_cages.py --fetch` does. Without them every car is drawn
/// undented.
pub const VEHICLE_CAGES: Set = Set { env: "EO_VEHICLE_CAGES_ROOT", dir: "vehicle-cages" };

/// The cars' sticker atlas (`native/eo-agents/data/car-decals-atlas.json`, step CM9 of
/// Docs/CAR-MATERIALS-PLAN.md): drawn by `scripts/assets/car-decals/build_atlas.py` and kept
/// in the asset store (`EO_ASSET_REMOTE`), not in the repository, so `scripts/setup-assets.py`
/// does not fill this folder (not in [`ALL`]); `build_atlas.py --fetch` does. Without it no
/// sticker is drawn.
pub const CAR_DECALS: Set = Set { env: "EO_CAR_DECALS_ROOT", dir: "car-decals" };

/// The tyres' baked tread and sidewall maps (`native/eo-agents/data/vehicle-treads.json`, step
/// CM7 of Docs/CAR-MATERIALS-PLAN.md): built by `scripts/assets/enhance-vehicles/build_treads.py`
/// and kept in the asset store (`EO_ASSET_REMOTE`), not in the repository, so
/// `scripts/setup-assets.py` does not fill this folder (not in [`ALL`]); `build_treads.py
/// --fetch` does. Without them every tyre is drawn without tread maps.
pub const VEHICLE_TREADS: Set = Set { env: "EO_VEHICLE_TREADS_ROOT", dir: "vehicle-treads" };

/// The models a floor plan places and `--front-fittings` hangs (`native/assets/household-items.json`):
/// built by `scripts/assets/household-items/` and kept in the asset store (`EO_ASSET_REMOTE`),
/// not in the repository, so `scripts/setup-assets.py` does not fill this folder (not in [`ALL`]);
/// `install.py --fetch` there does. Their records stay in `public/assets/items/`. Without the
/// folder a walk-in house stands empty and a front keeps its boxes.
pub const HOUSEHOLD_ITEMS: Set = Set { env: "EO_HOUSEHOLD_ITEMS_ROOT", dir: "household-items" };

/// A privately cooked collection. Never fetched by setup-assets.py.
pub const METAHUMAN_ACTOR: Set = Set { env: "EO_METAHUMAN_ACTOR", dir: "metahuman-actor" };
/// Fitted bodies and the resident collection follow the same private packaging rules.
pub const METAHUMAN_FIT: Set = Set { env: "EO_METAHUMAN_FIT", dir: "metahuman-fit" };
pub const METAHUMAN_CROWD: Set = Set { env: "EO_METAHUMAN_CROWD", dir: "metahuman-crowd" };

/// Every set, in the order `scripts/setup-assets.py` fills them.
pub const ALL: [Set; 7] = [PEOPLE_MOTIONS, PEOPLE_STYLES, CC0, AUDIO, SIGN_ART, DEM, HERO_MOTIONS];

static DEFAULT_ON: AtomicBool = AtomicBool::new(true);

/// `false` (`--no-external`): a set is read only from the folder its variable names.
pub fn set_default_enabled(on: bool) {
    DEFAULT_ON.store(on, Ordering::Relaxed);
}

pub fn default_enabled() -> bool {
    DEFAULT_ON.load(Ordering::Relaxed)
}

impl Set {
    /// The set's folder this run: the variable's folder when it is set and
    /// not empty, else `<repo>/external/<dir>`; None when the variable is
    /// unset and the repository is not found (or `--no-external`).
    pub fn root(&self) -> Option<PathBuf> {
        let var = std::env::var_os(self.env);
        let repo = if default_enabled() && var.as_ref().is_none_or(|v| v.is_empty()) { crate::DataPaths::discover().ok().map(|p| p.repo_root) } else { None };
        self.resolve(var, repo.as_deref())
    }

    /// [`Set::root`] from given inputs: the variable's value and the repository root.
    pub fn resolve(&self, var: Option<OsString>, repo_root: Option<&Path>) -> Option<PathBuf> {
        match var.filter(|v| !v.is_empty()) {
            Some(v) => Some(PathBuf::from(v)),
            None => repo_root.map(|r| r.join(DIR).join(self.dir)),
        }
    }

    /// Skip an optional pack only when the default directory is absent.
    /// Keep overrides, broken links and incomplete installs for the loader
    /// to diagnose, even when they do not contain a readable manifest.
    pub fn installed(&self, var: Option<OsString>, repo_root: Option<&Path>) -> Option<PathBuf> {
        let explicit = var.as_ref().is_some_and(|v| !v.is_empty());
        let root = self.resolve(var, repo_root)?;
        if !explicit && matches!(root.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            return None;
        }
        Some(root)
    }

    /// Where a file that a record names by its repository path is read from: one under
    /// `external/<dir>/` in this set's folder this run (None: nowhere), any other in the repository.
    pub fn file(&self, repo_root: &Path, rel: &str) -> Option<PathBuf> {
        let Ok(own) = Path::new(rel).strip_prefix(Path::new(DIR).join(self.dir)) else { return Some(repo_root.join(rel)) };
        let root = self.resolve(std::env::var_os(self.env), default_enabled().then_some(repo_root))?;
        Some(root.join(own))
    }

    /// Whether this run's folder comes from the variable (else the default folder).
    pub fn from_env(&self) -> bool {
        std::env::var_os(self.env).is_some_and(|v| !v.is_empty())
    }

    /// For a log line: where the set was looked for, and how to fill it.
    pub fn looked_in(&self) -> String {
        match self.root() {
            Some(p) if self.from_env() => format!("{} (from {})", p.display(), self.env),
            Some(p) => format!("{} (fill it with `python3 scripts/setup-assets.py --only {}`, or set {} to another copy)", p.display(), self.dir, self.env),
            None if !default_enabled() => format!("nowhere ({} is not set and --no-external is on)", self.env),
            None => format!("nowhere ({} is not set and the repository was not found)", self.env),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variable_wins_over_the_default_folder() {
        let repo = Path::new("repo");
        assert_eq!(CC0.resolve(Some("elsewhere/cc0-copy".into()), Some(repo)), Some(PathBuf::from("elsewhere/cc0-copy")));
        assert_eq!(CC0.resolve(Some("elsewhere".into()), None), Some(PathBuf::from("elsewhere")));
    }

    #[test]
    fn unset_or_empty_means_the_external_folder() {
        let repo = Path::new("repo");
        for set in ALL {
            let want = repo.join("external").join(set.dir);
            assert_eq!(set.resolve(None, Some(repo)), Some(want.clone()), "{}", set.env);
            assert_eq!(set.resolve(Some(OsString::new()), Some(repo)), Some(want), "{} empty", set.env);
        }
    }

    #[test]
    fn survey_and_parcels_respect_external_and_explicit_roots() {
        let repo = Path::new("repo");
        for (set, name) in [(SURVEY, "survey"), (PARCELS, "parcels")] {
            let local = repo.join("external").join(name);
            assert_eq!(set.resolve(None, Some(repo)), Some(local.clone()));
            assert_eq!(set.resolve(Some(OsString::new()), Some(repo)), Some(local));
            assert_eq!(set.resolve(None, None), None);
            for root in [None, Some(repo)] {
                assert_eq!(set.resolve(Some("custom".into()), root), Some(PathBuf::from("custom")));
            }
        }
    }

    #[test]
    fn a_record_names_a_sets_file_by_its_repository_path() {
        let set = Set { env: "EO_TEST_NO_SUCH_SET_ROOT", dir: "household-items" };
        let repo = Path::new("repo");
        assert_eq!(set.file(repo, "external/household-items/fridge/fridge.glb"), Some(repo.join("external/household-items/fridge/fridge.glb")));
        assert_eq!(set.file(repo, "public/assets/items/a.glb"), Some(repo.join("public/assets/items/a.glb")));
        assert_eq!(set.file(repo, "external/household-items-2/a.glb"), Some(repo.join("external/household-items-2/a.glb")));
    }

    #[test]
    fn no_variable_and_no_repository_is_nowhere() {
        for set in ALL {
            assert_eq!(set.resolve(None, None), None, "{}", set.env);
        }
    }

    #[test]
    fn sets_have_distinct_variables_and_folders() {
        for (i, a) in ALL.iter().enumerate() {
            assert!(a.env.starts_with("EO_") && a.env.ends_with("_ROOT"), "{}", a.env);
            assert!(!a.dir.is_empty() && a.dir.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'), "{}", a.dir);
            for b in &ALL[i + 1..] {
                assert_ne!(a.env, b.env);
                assert_ne!(a.dir, b.dir);
            }
        }
    }

    /// In this process (no variable set for a set): the folder under the
    /// repository this checkout is. A set whose variable is set is checked
    /// against the variable instead.
    #[test]
    fn this_checkout_resolves_to_its_own_external_folder() {
        let repo = crate::DataPaths::discover().expect("the repository").repo_root;
        for set in ALL {
            let got = set.root();
            match std::env::var_os(set.env).filter(|v| !v.is_empty()) {
                Some(v) => assert_eq!(got, Some(PathBuf::from(v)), "{}", set.env),
                None => {
                    assert_eq!(got, Some(repo.join("external").join(set.dir)), "{}", set.env);
                    assert!(!set.from_env());
                    assert!(set.looked_in().contains("setup-assets.py"), "{}", set.looked_in());
                }
            }
        }
    }

    /// The owner-only set has its own variable and folder, and the public setup script never fills it.
    #[test]
    fn the_owner_set_is_apart_from_the_public_ones() {
        for set in ALL {
            assert_ne!(set.env, ANIMAL_SFX.env);
            assert_ne!(set.dir, ANIMAL_SFX.dir);
        }
        let repo = crate::DataPaths::discover().expect("the repository").repo_root;
        let script = std::fs::read_to_string(repo.join("scripts/setup-assets.py")).expect("scripts/setup-assets.py");
        assert!(!script.contains(ANIMAL_SFX.env), "scripts/setup-assets.py must not fetch the owner's sounds");
        if std::env::var_os(ANIMAL_SFX.env).is_none() {
            assert_eq!(ANIMAL_SFX.root(), Some(repo.join("external").join("animal-sfx")));
        }
    }

    /// The vehicle masks come from the asset store, not the setup script, in a folder of their own.
    #[test]
    fn the_vehicle_masks_are_a_set_of_their_own() {
        for set in ALL.iter().chain([&ANIMAL_SFX]) {
            assert_ne!(set.env, VEHICLE_MASKS.env);
            assert_ne!(set.dir, VEHICLE_MASKS.dir);
        }
        let repo = Path::new("repo");
        assert_eq!(VEHICLE_MASKS.resolve(None, Some(repo)), Some(repo.join("external").join("vehicle-masks")));
        assert_eq!(VEHICLE_MASKS.resolve(Some("elsewhere".into()), Some(repo)), Some(PathBuf::from("elsewhere")));
    }

    /// The vehicle cages too, in a folder of their own.
    #[test]
    fn the_vehicle_cages_are_a_set_of_their_own() {
        for set in ALL.iter().chain([&ANIMAL_SFX, &VEHICLE_MASKS]) {
            assert_ne!(set.env, VEHICLE_CAGES.env);
            assert_ne!(set.dir, VEHICLE_CAGES.dir);
        }
        let repo = Path::new("repo");
        assert_eq!(VEHICLE_CAGES.resolve(None, Some(repo)), Some(repo.join("external").join("vehicle-cages")));
        assert_eq!(VEHICLE_CAGES.resolve(Some("elsewhere".into()), Some(repo)), Some(PathBuf::from("elsewhere")));
    }

    /// The car sticker atlas comes from the asset store, not the setup script, in a folder of its own.
    #[test]
    fn the_car_decals_are_a_set_of_their_own() {
        for set in ALL.iter().chain([&ANIMAL_SFX, &VEHICLE_MASKS, &VEHICLE_CAGES]) {
            assert_ne!(set.env, CAR_DECALS.env);
            assert_ne!(set.dir, CAR_DECALS.dir);
        }
        let repo = Path::new("repo");
        assert_eq!(CAR_DECALS.resolve(None, Some(repo)), Some(repo.join("external").join("car-decals")));
        assert_eq!(CAR_DECALS.resolve(Some("elsewhere".into()), Some(repo)), Some(PathBuf::from("elsewhere")));
    }

    /// The tyres' tread maps come from the asset store too, in a folder of their own.
    #[test]
    fn the_vehicle_treads_are_a_set_of_their_own() {
        for set in ALL.iter().chain([&ANIMAL_SFX, &VEHICLE_MASKS, &VEHICLE_CAGES, &CAR_DECALS]) {
            assert_ne!(set.env, VEHICLE_TREADS.env);
            assert_ne!(set.dir, VEHICLE_TREADS.dir);
        }
        let repo = Path::new("repo");
        assert_eq!(VEHICLE_TREADS.resolve(None, Some(repo)), Some(repo.join("external").join("vehicle-treads")));
        assert_eq!(VEHICLE_TREADS.resolve(Some("elsewhere".into()), Some(repo)), Some(PathBuf::from("elsewhere")));
    }

    /// The setup script fills the same folders the game reads, and names the same variables.
    #[test]
    fn the_setup_script_fills_these_folders() {
        let repo = crate::DataPaths::discover().expect("the repository").repo_root;
        let script = std::fs::read_to_string(repo.join("scripts/setup-assets.py")).expect("scripts/setup-assets.py");
        for set in ALL {
            assert!(script.contains(&format!("('{}', '{}', ", set.dir, set.env)), "scripts/setup-assets.py has no SETS row for {} ({})", set.dir, set.env);
        }
        assert!(script.contains("REPO / 'external'"), "the script's default root is not <repo>/external");
    }
}
