//! Use the same optional sets and cache boundary as the playable engine.
use anyhow::{Context, Result, ensure};
use eo_agents::library::{Library, PeopleSource};
use eo_agents::{PortraitHair, wardrobe::Generator};
use eo_data::external::{self, METAHUMAN_ACTOR, METAHUMAN_CROWD, METAHUMAN_FIT};
use std::path::{Path, PathBuf};

pub struct Packs {
    actor: Option<PathBuf>,
    fit: Option<PathBuf>,
    crowd: Option<PathBuf>,
}

impl Packs {
    pub fn discover(repo: &Path) -> Result<Self> {
        let installed = |set: external::Set| {
            set.installed(std::env::var_os(set.env), external::default_enabled().then_some(repo))
        };
        let actor = installed(METAHUMAN_ACTOR);
        let fit = installed(METAHUMAN_FIT);
        ensure!(fit.is_none() || actor.is_some(), "a MetaHuman fit requires its source actor");
        Ok(Self { actor, fit, crowd: installed(METAHUMAN_CROWD) })
    }

    pub fn source(&self) -> PeopleSource {
        if self.actor.is_some() || self.crowd.is_some() {
            PeopleSource::MetaHuman
        } else {
            PeopleSource::Off
        }
    }

    pub fn attach(self, mut lib: Library) -> Result<Library> {
        const SEED: u64 = 37;
        if self.source() == PeopleSource::MetaHuman {
            lib.generator = Some(Generator::new(SEED));
        }
        if let Some(root) = self.actor {
            lib = lib.with_portrait_build(&root, self.fit.as_deref(), true, PortraitHair::Source.into(), None)
                .with_context(|| format!("loading MetaHuman actor from {}", root.display()))?;
        }
        if let Some(root) = self.crowd {
            lib = lib.with_resident_profiles(&root, PortraitHair::Source, SEED)
                .with_context(|| format!("loading MetaHuman residents from {}", root.display()))?;
        }
        Ok(lib)
    }
}
