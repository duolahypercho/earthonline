//! A car file brought into the running game (`earth_vehicle_import`, or the side panel's
//! "Import car"): read, checked and cooked on a worker thread into a copy of the library the
//! game draws, then that copy takes its place between two frames. The car joins at the end of
//! the library, so every other model keeps its id (eo-agents `library/imports.rs`).

use super::*;
use crate::agents::{AgentRuntime, car_parts};
use eo_agents::library::{Library, imports};
use std::path::PathBuf;

/// The folder the side panel lists, under `imports::ROOT`.
const INBOX: &str = "inbox";

#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Step {
    Start,
    Status,
}

/// One import asked for.
#[derive(Clone, Debug, Default)]
pub(super) struct Ask {
    pub actor: String,
    pub files: Vec<PathBuf>,
    pub name: String,
    pub length_m: Option<f64>,
    pub parts: BTreeMap<String, String>,
}

impl Ask {
    pub fn check(&self) -> Result<()> {
        imports::check_name(&self.name)?;
        ensure!(self.name != INBOX, "{INBOX} is the side panel's folder, take another name");
        ensure!((1..=3).contains(&self.files.len()), "give one .glb, or two or three levels of detail, the finest first");
        for f in &self.files {
            ensure!(f.is_absolute(), "{}: give the file's absolute path", f.display());
            ensure!(f.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) && f.is_file(), "{}: no such .glb file", f.display());
        }
        ensure!(self.parts.len() <= 256, "name at most 256 parts");
        Ok(())
    }
}

type Cooked = Result<(Library, imports::Report, imports::Import)>;

#[derive(Default)]
pub(super) struct Imports {
    queued: Option<Ask>,
    running: Option<(String, String, mpsc::Receiver<Cooked>)>,
    /// By name: where it is, and what it came to.
    last: BTreeMap<String, Value>,
}

impl Imports {
    pub fn start(&mut self, ask: Ask) -> Result<Value> {
        ask.check()?;
        ensure!(self.queued.is_none() && self.running.is_none(), "another import is cooking: ask its status, then try again");
        let state = json!({"name": ask.name, "state": "cooking"});
        self.last.insert(ask.name.clone(), state.clone());
        self.queued = Some(ask);
        Ok(state)
    }

    pub fn status(&self, name: &str) -> Result<Value> {
        self.last.get(name).cloned().with_context(|| format!("no import of {name:?} was asked for in this run"))
    }

    fn failed(&mut self, name: &str, error: &anyhow::Error) -> String {
        eprintln!("live import: {name}: {error:#}");
        self.last.insert(name.to_owned(), json!({"name": name, "state": "error", "error": format!("{error:#}")}));
        format!("{name}: {error:#}")
    }
}

/// The `.glb` files the side panel offers.
pub(super) fn inbox() -> Vec<PathBuf> {
    let Ok(paths) = eo_data::DataPaths::discover() else { return vec![] };
    let dir = paths.repo_root.join(imports::ROOT).join(INBOX);
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")))
        .collect();
    out.sort();
    out
}

/// A file's name as an import's: what is no letter, digit, - or _ becomes _.
pub(super) fn name_of(file: &std::path::Path) -> String {
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("car");
    stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).take(48).collect()
}

impl Session {
    /// Between two frames: start the asked import, or take the cooked one into the game.
    pub(in crate::play) fn import_cars(&mut self, ctx: &eo_render::GpuContext, renderer: &mut eo_render::Renderer, agents: &mut AgentRuntime) {
        if let Some((name, actor, done)) = &self.imports.running {
            let name = name.clone();
            let actor = actor.clone();
            let cooked = match done.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Err(anyhow::anyhow!("the cook stopped (see the log)")),
                Ok(cooked) => cooked,
            };
            self.imports.running = None;
            let taken = cooked.and_then(|(lib, report, import)| {
                agents.install_library(ctx, renderer, lib)?;
                agents.keep_import(&import)?;
                car_parts::name_parts(&report.asset, report.part_slots());
                self.scene.catalog.models.clear();
                if let Some(lib) = agents.lib.as_deref() {
                    self.scene.catalog.load(lib);
                }
                Ok(report)
            });
            match taken {
                Ok(report) => {
                    let parts = self.scene.catalog.part_list(&report.asset).unwrap_or_default();
                    eprintln!("live import: {} drawn as {}", report.name, report.asset);
                    self.drawer.message = Some(format!("Imported {}", report.name));
                    let value = json!({"name": name, "state": "ready", "report": report, "roles": parts["parts"],
                        "place": format!("earth_apply object.<id> {{\"asset\":\"{}\",\"position\":[x,y,z]}}", report.asset)});
                    self.scene.operation(&actor, "Imported", format!("{name} · {}", report.asset));
                    self.imports.last.insert(name, value);
                }
                Err(e) => {
                    let reason = self.imports.failed(&name, &e);
                    self.diagnostics.rejection(&actor, self.frame, &reason);
                    self.drawer.message = Some(reason);
                }
            }
            return;
        }
        if self.imports.queued.is_none() || agents.lib.is_none() {
            return;
        }
        let ask = self.imports.queued.take().expect("queued");
        match agents.cook_import(ask.clone()) {
            Ok(done) => self.imports.running = Some((ask.name, ask.actor, done)),
            Err(e) => {
                let reason = self.imports.failed(&ask.name, &e);
                self.diagnostics.rejection(&ask.actor, self.frame, &reason);
                self.drawer.message = Some(reason);
            }
        }
    }
}

impl AgentRuntime {
    /// Cook `ask` into a copy of the library on a thread of its own.
    fn cook_import(&self, ask: Ask) -> Result<mpsc::Receiver<Cooked>> {
        let lib = self.lib.clone().context("the agent library is not loaded yet")?;
        let recipe = self.recipe.as_ref().context("this run loads no agent library of its own")?;
        let (opts, kept) = (recipe.cook_options(), recipe.imported());
        ensure!(!lib.meta.vehicle_models.contains_key(&ask.name) || kept.contains(&ask.name), "{} is a car of the game already, take another name", ask.name);
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new().name("eo-car-import".into()).spawn(move || {
            let run = || -> Cooked {
                let levels = ask.files.iter().map(|f| imports::read_level(f)).collect::<Result<_>>()?;
                let import = imports::Import { name: ask.name, levels, length_m: ask.length_m, parts: ask.parts };
                let mut lib = Library::clone(&lib);
                let report = imports::append(&mut lib, &import, opts, imports::DETECT)?;
                Ok((lib, report, import))
            };
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|_| Err(anyhow::anyhow!("the file made the cook panic (see the log)")));
            let _ = tx.send(done);
        })?;
        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_import_is_asked_for_by_name_and_absolute_files_one_at_a_time() {
        let dir = std::env::temp_dir().join(format!("eo-import-ask-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("My Car.v2.glb");
        std::fs::write(&file, b"glTF").unwrap();
        assert_eq!(name_of(&file), "My_Car_v2");
        let ask = |files: Vec<PathBuf>, name: &str| Ask { files, name: name.into(), ..Default::default() };
        let mut imports = Imports::default();
        for (bad, says) in [
            (ask(vec![file.clone()], "../x"), "name"),
            (ask(vec![file.clone()], INBOX), "another name"),
            (ask(vec![], "car"), "one .glb"),
            (ask(vec!["car.glb".into()], "car"), "absolute"),
            (ask(vec![dir.join("none.glb")], "car"), "no such"),
        ] {
            let e = imports.start(bad).unwrap_err().to_string();
            assert!(e.contains(says), "{e}");
        }
        assert_eq!(imports.start(ask(vec![file.clone()], "car")).unwrap()["state"], "cooking");
        assert!(imports.start(ask(vec![file], "other")).is_err(), "one at a time");
        assert_eq!(imports.status("car").unwrap()["state"], "cooking");
        assert!(imports.status("other").is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
