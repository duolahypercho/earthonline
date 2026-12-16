//! One pair per presented frame, with identical requests sharing the pair.
//! Jobs hold immutable GPU inputs, never a watch name to resolve at draw time.
use super::*;
use eo_render::reload::{Measurement, Sample, Work};

#[derive(Debug, Copy, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Auto {
    Asset,
    Selection,
    Shader,
}

#[derive(Debug, Copy, Clone, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Action {
    Asset,
    Selection,
    Shader,
    Stress,
    Pin,
    Compare,
    Status,
    Cancel,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Options {
    generation: Option<u64>,
    model: Option<usize>,
    base: Option<usize>,
    models: Option<Vec<usize>>,
    copies: Option<u32>,
    pairs: Option<usize>,
}

pub(super) struct Baseline {
    version: Arc<Version>,
    index: usize,
    generation: u64,
    hash: String,
}

fn inventory(v: &Version, indices: &[usize], copies: u32) -> Result<Value> {
    let s = v.inventory(indices)?;
    let n = copies as u64;
    Ok(
        json!({"indices":indices,"copies":copies,"triangles":n*s.triangles,
        "vertices":n*s.vertices,"draw_calls":n*s.draws,"blended_draws":n*s.blended_draws,
        "alpha_masked_draws":n*s.masked_draws,"geometry_bytes":s.geometry_bytes,
        "bound_textures":s.textures,"bound_rgba8_bytes":s.texture_bytes}),
    )
}

pub(super) fn models(v: &Version) -> Value {
    Value::Array(
        (0..v.model_count())
            .map(|i| {
                let mut info = inventory(v, &[i], 1).expect("valid model index");
                info["position_yaw_scale"] = json!(v.transform(i));
                info
            })
            .collect(),
    )
}

impl Previews {
    pub(crate) fn benchmark(
        &mut self,
        device: &wgpu::Device,
        actor: &str,
        action: Action,
        opts: &Options,
    ) -> Result<Value> {
        let s = self
            .slots
            .get_mut(actor)
            .context("call earth_watch first in this MCP session")?;
        s.last = Instant::now();
        if action == Action::Cancel {
            self.trials.forget(actor);
            return Ok(json!({"state":"cancelled"}));
        }
        if action != Action::Status {
            ensure!(s.phase == "ready", "wait for a ready preview");
            ensure!(
                opts.generation.is_none_or(|g| g == s.generation),
                "preview generation changed, refresh status"
            );
            if action == Action::Pin {
                let v = s.version.as_ref().unwrap();
                let index = opts.model.unwrap_or(0);
                let info = inventory(v, &[index], 1)?;
                s.baseline = Some(Baseline {
                    version: v.clone(),
                    index,
                    generation: s.generation,
                    hash: s.hash.clone().unwrap(),
                });
                return Ok(json!({"state":"pinned","generation":s.generation,
                                 "source_sha256":s.hash,"asset":info}));
            }
            self.trials.start(device, actor, s, action, opts)?;
        }
        self.trials
            .status(actor, s)
            .context("no benchmark for this session")
    }
}

#[derive(Default)]
pub(super) struct Trials {
    serial: u64,
    queue: VecDeque<Trial>,
    results: BTreeMap<String, Value>,
}

struct Trial {
    id: u64,
    key: String,
    version: Arc<Version>,
    work: Work,
    pairs: usize,
    submitted: usize,
    pending: VecDeque<mpsc::Receiver<Result<Sample>>>,
    samples: Vec<Sample>,
    started: Instant,
    size: Option<(u32, u32)>,
    failure: Option<String>,
}

impl Trials {
    pub(super) fn pending(&self) -> bool {
        self.queue.iter().any(|j| j.submitted <= j.pairs)
    }

    pub(super) fn forget(&mut self, actor: &str) {
        if let Some(old) = self.results.remove(actor) {
            let id = &old["job"];
            if !self.results.values().any(|v| &v["job"] == id) {
                self.queue.retain(|j| *id != j.id);
            }
        }
    }

    pub(super) fn automatic(&mut self, d: &wgpu::Device, actor: &str, s: &Slot, auto: Auto) {
        self.forget(actor);
        let action = match auto {
            Auto::Shader => Action::Shader,
            Auto::Selection => Action::Selection,
            Auto::Asset => Action::Asset,
        };
        if let Err(e) = self.start(d, actor, s, action, &Options::default()) {
            self.results.insert(
                actor.to_owned(),
                json!({"state":"error","error":e.to_string(),"generation":s.generation}),
            );
        }
    }

    pub(super) fn status(&self, actor: &str, s: &Slot) -> Option<Value> {
        let mut data = self.results.get(actor)?.clone();
        data["current"] = json!(s.phase == "ready" && data["generation"] == s.generation);
        if let Some(j) = self.queue.iter().find(|j| data["job"] == j.id) {
            data["state"] = json!(if j.submitted == 0 {
                "queued"
            } else {
                "running"
            });
            data["completed_pairs"] = json!(j.samples.len());
            data["elapsed_ms"] = json!(j.started.elapsed().as_millis());
            if let Some(first) = j.samples.first() {
                data["first_pair_ms"] = json!({"base":first.base_ms, "candidate":first.candidate_ms,
                                             "visible":first.candidate_visible});
            }
        }
        Some(data)
    }

    fn start(
        &mut self,
        d: &wgpu::Device,
        actor: &str,
        s: &Slot,
        action: Action,
        opts: &Options,
    ) -> Result<()> {
        let v = s.version.as_ref().context("no ready preview")?;
        let pairs = opts.pairs.unwrap_or(6);
        ensure!(
            (4..=24).contains(&pairs) && pairs % 2 == 0,
            "use an even number of pairs from 4 to 24"
        );
        let copies = opts
            .copies
            .unwrap_or(if action == Action::Stress { 100 } else { 1 });
        ensure!((1..=1000).contains(&copies), "use 1 to 1000 copies");
        let mut info = json!({"generation":s.generation, "source_sha256":s.hash, "pairs":pairs,
            "warmup_pairs":1,"estimate":true,"budget_gate":false});
        let mut key = format!("{:?}:{:?}:{pairs}", s.hash, action);
        let work = if action == Action::Shader {
            info["base"] = json!("host shader");
            Work::Shader
        } else {
            let indices = if action == Action::Selection {
                opts.models
                    .clone()
                    .unwrap_or_else(|| (0..v.model_count()).collect())
            } else {
                vec![opts.model.unwrap_or(0)]
            };
            ensure!(
                !indices.is_empty()
                    && indices.len() <= 32
                    && indices
                        .iter()
                        .enumerate()
                        .all(|(n, i)| !indices[..n].contains(i)),
                "select 1 to 32 distinct model indices"
            );
            info["asset"] = inventory(v, &indices, copies)?;
            info["layout"] = json!(if copies > 1 {
                "tiled viewports"
            } else {
                "current camera"
            });
            let poses: Vec<_> = indices.iter().map(|&i| v.transform(i)).collect();
            info["position_yaw_scale"] = json!(poses);
            key.push_str(&format!(":{copies}:{indices:?}:{poses:?}"));
            let baseline = if action == Action::Compare {
                let (b, i, g, hash) = if let Some(i) = opts.base {
                    (v, i, s.generation, s.hash.as_ref().unwrap())
                } else {
                    let b = s
                        .baseline
                        .as_ref()
                        .context("call earth_benchmark_pin before editing, or supply base index")?;
                    (&b.version, b.index, b.generation, &b.hash)
                };
                let base = inventory(b, &[i], copies)?;
                ensure!(
                    v.transform(indices[0]) == b.transform(i),
                    "match position, yaw and scale on both models"
                );
                info["base"] = json!({"generation":g,"source_sha256":hash,"asset":base});
                key.push_str(&format!(":{hash}:{i}"));
                Some((b.clone(), i))
            } else {
                info["base"] = json!("same pass without models");
                None
            };
            Work::Models {
                indices,
                baseline,
                copies,
            }
        };
        info["scope"] = json!(work.validate(v)?);
        self.forget(actor);
        if !d.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            info["state"] = json!("unavailable");
            info["reason"] = json!("host lacks GPU timestamps");
        } else {
            let id = if let Some(j) = self.queue.iter().find(|j| j.key == key) {
                j.id
            } else {
                self.serial += 1;
                self.queue.push_back(Trial {
                    id: self.serial,
                    key,
                    version: v.clone(),
                    work,
                    pairs,
                    submitted: 0,
                    pending: VecDeque::new(),
                    samples: Vec::new(),
                    started: Instant::now(),
                    size: None,
                    failure: None,
                });
                self.serial
            };
            info["job"] = json!(id);
        }
        self.results.insert(actor.to_owned(), info);
        Ok(())
    }

    pub(super) fn next(&mut self, target: &wgpu::Texture, scratch: Arc<Scratch>) -> Option<Output> {
        let i = self.queue.iter().position(|j| j.submitted <= j.pairs)?;
        let mut j = self.queue.remove(i)?;
        let size = (target.width(), target.height());
        if j.size.is_some_and(|s| s != size) || size.0.min(size.1) < 32 {
            j.failure = Some("viewport changed or too small, retry with a stable viewport".into());
            self.queue.push_back(j);
            return None;
        }
        j.size = Some(size);
        let (tx, rx) = mpsc::channel();
        let output = Output {
            view: target.create_view(&Default::default()),
            scratch,
            version: j.version.clone(),
            measurement: Some(Measurement::new(j.work.clone(), j.submitted % 2 == 0, tx)),
        };
        j.pending.push_back(rx);
        j.submitted += 1;
        self.queue.push_back(j);
        Some(output)
    }

    pub(super) fn collect(&mut self) {
        self.queue.retain_mut(|j| {
            while let Some(rx) = j.pending.front() {
                match rx.try_recv() {
                    Ok(Ok(sample)) => {
                        // Discard the first pair, including any lazy pipeline work.
                        if j.submitted != j.pending.len() {
                            j.samples.push(sample);
                        }
                    }
                    Ok(Err(e)) => j.failure = Some(e.to_string()),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        j.failure = Some("GPU trial interrupted".into())
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
                j.pending.pop_front();
            }
            if j.failure.is_none() && j.samples.len() < j.pairs {
                return true;
            }
            let result = if let Some(error) = &j.failure {
                json!({"state":"error","error":error})
            } else {
                summarize(
                    &j.samples,
                    matches!(
                        &j.work,
                        Work::Models {
                            baseline: Some(_),
                            ..
                        }
                    ),
                )
            };
            for data in self.results.values_mut().filter(|data| data["job"] == j.id) {
                data.as_object_mut()
                    .unwrap()
                    .extend(result.as_object().unwrap().clone());
                data["elapsed_ms"] = json!(j.started.elapsed().as_millis());
                data["viewport"] = json!(j.size);
            }
            false
        });
    }
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5
}

fn summarize(samples: &[Sample], compare: bool) -> Value {
    let base: Vec<_> = samples.iter().map(|s| s.base_ms).collect();
    let candidate: Vec<_> = samples.iter().map(|s| s.candidate_ms).collect();
    let deltas: Vec<_> = samples.iter().map(|s| s.candidate_ms - s.base_ms).collect();
    let delta = median(&deltas);
    // Large asymmetric stalls can leave a deceptively small median
    // absolute deviation. Use the wider side of the central half instead.
    let mut ranked = deltas.clone();
    ranked.sort_by(f64::total_cmp);
    let q = (ranked.len() - 1) / 4;
    let spread = (delta - ranked[q]).max(ranked[ranked.len() - 1 - q] - delta);
    let order = |skip| {
        median(
            &deltas
                .iter()
                .skip(skip)
                .step_by(2)
                .copied()
                .collect::<Vec<_>>(),
        )
    };
    let noise = (2. * spread).max((order(0) - order(1)).abs() * 0.5);
    let hidden = samples
        .iter()
        .any(|s| s.candidate_visible == Some(false) || (compare && s.base_visible == Some(false)));
    let stats = |v: &[f64]| {
        json!({"median": median(v), "min":v.iter().copied().reduce(f64::min),
        "max":v.iter().copied().reduce(f64::max), "samples":v})
    };
    json!({"state":"ready","completed_pairs":samples.len(),"gpu_ms":{
        "base":stats(&base), "candidate":stats(&candidate), "paired_delta":delta,"noise":noise},
        "candidate_visible_pairs":samples[0].candidate_visible.map(|_| samples.iter().filter(|s|s.candidate_visible==Some(true)).count()),
        "base_visible_pairs":samples[0].base_visible.map(|_| samples.iter().filter(|s|s.base_visible==Some(true)).count()),
        "signal":if hidden {"inconclusive_visibility"} else if delta.abs()<=noise || (!compare && samples[0].candidate_visible.is_some() && delta<0.) {"within_noise"}
                 else if delta>0. {"higher"} else {"lower"}})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(delta: f64) -> Sample {
        Sample {
            base_ms: 1.,
            candidate_ms: 1. + delta,
            base_visible: Some(false),
            candidate_visible: Some(true),
        }
    }

    #[test]
    fn paired_noise_and_visibility_prevent_false_wins() {
        let noisy = [0.25, -0.125, 0.25, -0.125].map(sample);
        assert_eq!(summarize(&noisy, false)["signal"], "within_noise");
        let bimodal = [0.03, 0.5, 3.8, 4.5, 4.6, 4.7].map(sample);
        assert_eq!(summarize(&bimodal, false)["signal"], "within_noise");
        // One spike shifts the order median with two pairs per order.
        let short = [0.25, 0.25, 0.25, 8.].map(sample);
        assert_eq!(summarize(&short, false)["signal"], "within_noise");
        let mut stable = [0.25, 0.25, 0.25, 8., 0.25, 0.25].map(sample);
        let r = summarize(&stable, false);
        assert_eq!(r["signal"], "higher");
        assert_eq!(r["gpu_ms"]["paired_delta"], 0.25);
        assert_eq!(
            summarize(&stable, true)["signal"],
            "inconclusive_visibility"
        );
        stable[0].candidate_visible = Some(false);
        assert_eq!(
            summarize(&stable, false)["signal"],
            "inconclusive_visibility"
        );
    }

    fn pending() -> Trials {
        let mut trials = Trials::default();
        trials.queue.push_back(Trial {
            id: 1,
            key: String::new(),
            version: Arc::default(),
            work: Work::Shader,
            pairs: 4,
            submitted: 0,
            pending: VecDeque::new(),
            samples: Vec::new(),
            started: Instant::now(),
            size: Some((64, 64)),
            failure: None,
        });
        for actor in ["a", "b"] {
            trials
                .results
                .insert(actor.into(), json!({"job":1,"generation":3}));
        }
        trials
    }

    #[test]
    fn shared_trial_discards_warmup_and_survives_unsubscribe() {
        let mut t = pending();
        t.forget("b");
        for delta in [9., 0.25, 0.25, 0.25, 0.25] {
            let j = &mut t.queue[0];
            let (tx, rx) = mpsc::channel();
            j.pending.push_back(rx);
            j.submitted += 1;
            tx.send(Ok(sample(delta))).unwrap();
        }
        t.collect();
        assert!(t.queue.is_empty() && !t.results.contains_key("b"));
        let r = &t.results["a"];
        assert_eq!(r["state"], "ready");
        assert_eq!(r["gpu_ms"]["candidate"]["max"], 1.25);
        assert_eq!(r["completed_pairs"], 4);
    }

    #[test]
    fn no_orphans_and_no_synthetic_timings_on_readback_failure() {
        let mut t = pending();
        t.forget("b");
        t.forget("a");
        assert!(t.queue.is_empty());
        let mut t = pending();
        t.queue[0].pending.push_back(mpsc::channel().1);
        t.collect();
        assert!(t.queue.is_empty());
        assert_eq!(t.results["a"]["state"], "error");
        assert_eq!(t.results["b"]["state"], "error");
        assert!(t.results["b"].get("gpu_ms").is_none());
    }
}
