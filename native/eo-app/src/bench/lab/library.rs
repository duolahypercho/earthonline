//! (the live A/B) A side's vehicle files: the whole agent library cooked again with them in
//! place, on a worker thread, from the engine's own start-up recipe (agents.rs `LibraryRecipe`:
//! the same cook options, people and order), then its agent renderer built between two frames
//! before the job (`Renderer::agents_set`; Metal's cache holds the pipelines). A side is drawn
//! by swapping the two complete sets: the renderer's `AgentsGpu` and the runtime's library
//! handle (`Renderer::swap_agents`). The traffic is the engine's on both sides (the same ids,
//! places and clocks); the feed keeps the engine's library for its poses. A set is freed when
//! its job ends, or stays as the engine's own (`keep_new`) until the engine restarts.

use crate::agents::{AgentRuntime, LibraryRecipe, library_features};
use anyhow::{Result, anyhow, bail};
use eo_agents::library::Library;
use eo_render::agents::AgentsGpu;
use eo_render::{GpuContext, Renderer};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub type Swaps = BTreeMap<String, PathBuf>;

/// How long a cook nobody asked for again is kept, s.
const KEEP_S: f64 = 600.0;

/// A file of the agent library's vehicles (the catalog's bodies under `public/assets/vehicles`).
pub fn is_vehicle(rel: &str) -> bool {
    (rel.starts_with("public/assets/vehicles/") && rel.to_ascii_lowercase().ends_with(".glb"))
        || eo_agents::rail::is_fleet_file(rel)
}

/// (the others, the vehicles' files)
pub fn split(all: Swaps) -> (Swaps, Swaps) {
    all.into_iter().partition(|(rel, _)| !is_vehicle(rel))
}

type Cooked = Arc<Mutex<Option<(Result<Library, String>, f64)>>>;

/// A side's second set: its library and the renderer built over it.
struct Set {
    lib: Arc<Library>,
    gpu: AgentsGpu,
    rail: Option<eo_render::rt_scene::RailSwap>,
    cook_s: f64,
    build_ms: f64,
}

#[derive(Default)]
pub struct Libraries {
    /// the cooks, by a side's vehicle files: done when the slot holds a result.
    cooks: HashMap<Swaps, (Cooked, Instant)>,
    /// (this job) the sets built, and why one could not be.
    sets: Vec<(Swaps, Set)>,
    refused: Vec<(Swaps, String)>,
    /// the set drawn now (None: the engine's own).
    drawn: Option<usize>,
    /// the vehicle files a job left as the engine's own (`keep_new`): in every later cook too.
    kept: Swaps,
    report: Vec<Value>,
}

/// The library's own memory, bytes (the vectors that hold most of it).
fn cpu_bytes(lib: &Library) -> u64 {
    let n = |len: usize, size: usize| (len * size) as u64;
    n(lib.vertices.len(), size_of::<eo_agents::AgentVertex>())
        + n(lib.indices.len(), 4)
        + n(lib.bones.len(), 16)
        + n(lib.hero_extra.len(), size_of::<eo_agents::HeroVertexExtra>())
        + lib.atlases.iter().map(|a| a.maps.iter().chain(&a.bc).map(|m| m.len() as u64).sum::<u64>()).sum::<u64>()
        + lib.gltf_maps.images.iter().map(|i| i.rgba.len() as u64).sum::<u64>()
}

/// Why `side`'s library cannot stand in for `own`: the traffic's model ids must mean the same bodies.
pub fn mismatch(own: &Library, side: &Library) -> Option<String> {
    let (a, b) = (&own.meta.model_names, &side.meta.model_names);
    if a != b {
        let only = |x: &Vec<String>, y: &Vec<String>| x.iter().filter(|n| !y.contains(n)).cloned().collect::<Vec<_>>();
        return Some(format!("its models are not the engine's ({} against {}; only the side's: {:?}, only the engine's: {:?})", b.len(), a.len(), only(b, a), only(a, b)));
    }
    let class = |l: &Library| l.models.iter().map(|m| m.class).collect::<Vec<_>>();
    (class(own) != class(side)).then(|| "its models' classes are not the engine's".to_string())
}

impl Libraries {
    /// Start the cooks the sides need; true when they are all done.
    pub fn prepare(&mut self, recipe: Option<&LibraryRecipe>, sides: &[&Swaps]) -> bool {
        self.cooks.retain(|k, (_, at)| sides.contains(&k) || at.elapsed().as_secs_f64() < KEEP_S);
        let mut done = true;
        for &swaps in sides.iter().filter(|s| !s.is_empty()) {
            let (slot, at) = self.cooks.entry(swaps.clone()).or_insert_with(|| {
                let slot: Cooked = Default::default();
                let out = slot.clone();
                match recipe.cloned() {
                    None => *out.lock().unwrap() = Some((Err("this engine has no agent library".into()), 0.0)),
                    Some(recipe) => {
                        let mut swaps = swaps.clone();
                        for (rel, file) in &self.kept {
                            swaps.entry(rel.clone()).or_insert_with(|| file.clone());
                        }
                        let failed = slot.clone();
                        let spawned = std::thread::Builder::new().name("eo-lab-agent-cook".into()).spawn(move || {
                            let t = Instant::now();
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recipe.library(&swaps)));
                            let r = match r {
                                Ok(r) => r.map_err(|e| format!("{e:#}")),
                                Err(_) => Err("the cook panicked (see the log)".into()),
                            };
                            eprintln!("live A/B: agent library with {} vehicle files cooked in {:.1} s", swaps.len(), t.elapsed().as_secs_f64());
                            *out.lock().unwrap() = Some((r, t.elapsed().as_secs_f64()));
                        });
                        if let Err(e) = spawned {
                            *failed.lock().unwrap() = Some((Err(format!("no cook thread: {e}")), 0.0));
                        }
                    }
                }
                (slot, Instant::now())
            });
            *at = Instant::now();
            done &= slot.lock().unwrap().is_some();
        }
        done
    }

    /// Between two frames, before the job: the sides' renderers built over their cooked libraries
    /// (a side that cannot be drawn is refused at `begin`, with the reason).
    pub fn build(&mut self, ctx: &GpuContext, renderer: &Renderer, agents: &AgentRuntime, sides: &[&Swaps]) {
        self.end_sets();
        for &swaps in sides.iter().filter(|s| !s.is_empty()) {
            if self.sets.iter().any(|(k, _)| k == swaps) || self.refused.iter().any(|(k, _)| k == swaps) {
                continue;
            }
            let taken = self.cooks.remove(swaps).and_then(|(slot, _)| slot.lock().unwrap().take());
            let built = (|| -> Result<Set> {
                let (lib, cook_s) = taken.ok_or_else(|| anyhow!("its cook was not done"))?;
                let lib = lib.map_err(|e| anyhow!("its library did not cook: {e}"))?;
                let own = agents.lib.as_deref().ok_or_else(|| anyhow!("the engine's agent library is not loaded yet"))?;
                if let Some(why) = mismatch(own, &lib) {
                    bail!("{why}");
                }
                if renderer.agents.get().is_none() {
                    bail!("the engine draws no agents");
                }
                let t = Instant::now();
                let gpu = eo_render::look::with_shader_features(library_features(&lib), || eo_render::pipeline_threads::defer(|| renderer.agents_set(ctx, &lib, agents.opts.car_detail)))?;
                agents.dress_gpu(&gpu);
                let rail = swaps.keys().any(|p| eo_agents::rail::is_fleet_file(p));
                if rail && !lib.models.iter().any(eo_agents::rail::is_rolling_stock) {
                    bail!("the vehicle library contains no trains, enable --subway --trains");
                }
                Ok(Set { lib: Arc::new(lib), gpu, rail: rail.then(Default::default), cook_s, build_ms: t.elapsed().as_secs_f64() * 1e3 })
            })();
            match built {
                Ok(set) => {
                    eprintln!("live A/B: second agent set built in {:.0} ms ({:.2} GiB on the GPU)", set.build_ms, set.gpu.bytes as f64 / (1u64 << 30) as f64);
                    self.sets.push((swaps.clone(), set));
                }
                Err(e) => self.refused.push((swaps.clone(), format!("{e:#}"))),
            }
        }
    }

    /// The job's start: refuses a side whose set could not be built, and says what is not measured.
    pub fn begin(&mut self, renderer: &Renderer, sides: &[&Swaps]) -> Result<Vec<String>> {
        self.report.clear();
        let mut warnings = vec![];
        for &swaps in sides.iter().filter(|s| !s.is_empty()) {
            if let Some((_, why)) = self.refused.iter().find(|(k, _)| k == swaps) {
                bail!("the agent library with {} cannot be drawn live: {why}", names(swaps));
            }
            let Some((_, set)) = self.sets.iter().find(|(k, _)| k == swaps) else {
                bail!("the agent library with {} was not built before the job", names(swaps));
            };
            self.report.push(json!({
                "files": swaps, "cook_s": (set.cook_s * 10.0).round() / 10.0, "gpu_build_ms": set.build_ms.round(),
                "gpu_gib": set.gpu.bytes as f64 / (1u64 << 30) as f64, "cpu_gib": cpu_bytes(&set.lib) as f64 / (1u64 << 30) as f64,
            }));
        }
        if self.sets.iter().any(|(files, _)| files.keys().any(|p| !eo_agents::rail::is_fleet_file(p))) {
            if renderer.rt_scene().is_some() {
                warnings.push("NOT measured: the ray-traced scene's copies of the agents (its pool keeps the engine's models; rt_scene.rs register_dyn_library never frees)".into());
            }
            warnings.push("the feed poses the traffic from the engine's library (wheel radius, wheelbase); paint-shop tunings are not on the side's set".into());
        }
        Ok(warnings)
    }

    /// Draw `side`'s set (none: the engine's own) from the next frame.
    pub fn apply(&mut self, renderer: &mut Renderer, agents: &mut AgentRuntime, side: &Swaps) -> Result<()> {
        let want = if side.is_empty() { None } else { Some(self.sets.iter().position(|(k, _)| k == side).ok_or_else(|| anyhow!("no agent set for {}", names(side)))?) };
        if want == self.drawn {
            return Ok(());
        }
        if let Some(i) = self.drawn {
            swap(renderer, agents, &mut self.sets[i].1)?;
            self.drawn = None;
        }
        if let Some(j) = want {
            swap(renderer, agents, &mut self.sets[j].1)?;
            self.drawn = Some(j);
        }
        Ok(())
    }

    /// The job's end: the engine's own set drawn again (or, with `keep`, that side's set stays
    /// the engine's own and the old one goes), and the second sets freed.
    pub fn end(&mut self, renderer: &mut Renderer, agents: &mut AgentRuntime, keep: Option<&Swaps>) -> Result<()> {
        let kept = keep.filter(|k| !k.is_empty()).and_then(|k| self.sets.iter().position(|(s, _)| s == k));
        if let Some(j) = kept {
            self.apply(renderer, agents, &self.sets[j].0.clone())?;
            // the set in its slot is now the engine's old one: freed below
            self.drawn = None;
            self.kept.extend(self.sets[j].0.clone());
            self.cooks.clear();
            eprintln!("live A/B: the engine draws the agent library with {} from now on", names(&self.sets[j].0));
        } else if let Some(i) = self.drawn {
            swap(renderer, agents, &mut self.sets[i].1)?;
            self.drawn = None;
        }
        self.end_sets();
        Ok(())
    }

    fn end_sets(&mut self) {
        if self.drawn.is_none() {
            self.sets.clear();
        }
        self.refused.clear();
    }

    pub fn report(&self) -> Value {
        json!(self.report)
    }
}

fn swap(renderer: &mut Renderer, agents: &mut AgentRuntime, set: &mut Set) -> Result<()> {
    let Some(lib) = agents.lib.as_mut() else { bail!("the engine's agent library is gone") };
    if let Some(rail) = &mut set.rail {
        renderer.swap_rail_agents(&mut set.gpu, rail)?;
    } else if !renderer.swap_agents(&mut set.gpu) {
        bail!("the engine draws no agents");
    }
    std::mem::swap(lib, &mut set.lib);
    Ok(())
}

fn names(swaps: &Swaps) -> String {
    swaps.keys().map(|k| k.rsplit('/').next().unwrap_or(k)).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vehicle_files_go_to_the_agent_library() {
        let all: Swaps = [("public/assets/vehicles/fleet-v3/sedan-lod0.glb", "/a"), ("external/cc0/x/y_diff_4k.jpg", "/b")]
            .map(|(k, v)| (k.to_string(), PathBuf::from(v)))
            .into();
        let (rest, cars) = split(all);
        assert_eq!(cars.keys().collect::<Vec<_>>(), ["public/assets/vehicles/fleet-v3/sedan-lod0.glb"]);
        assert_eq!(rest.keys().collect::<Vec<_>>(), ["external/cc0/x/y_diff_4k.jpg"]);
    }

    #[test]
    fn train_bodies_and_manifest_go_to_the_same_cook() {
        let fleet = ["public/assets/trains/bart.glb", eo_agents::rail::PROVENANCE];
        let (other, cars) = split(fleet.map(|name| (name.to_owned(), PathBuf::from(name))).into());
        assert!(other.is_empty());
        assert_eq!(cars.len(), fleet.len());
    }

    #[test]
    fn a_library_with_other_models_is_refused() {
        let lib = |names: &[&str]| {
            let mut l = Library::default();
            l.meta.model_names = names.iter().map(|n| n.to_string()).collect();
            l.models = names.iter().map(|_| Default::default()).collect();
            l
        };
        assert_eq!(mismatch(&lib(&["sedan", "taxi"]), &lib(&["sedan", "taxi"])), None);
        let why = mismatch(&lib(&["sedan", "taxi"]), &lib(&["sedan"])).unwrap();
        assert!(why.contains("only the engine's: [\"taxi\"]"), "{why}");
    }
}
