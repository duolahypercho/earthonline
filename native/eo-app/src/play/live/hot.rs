//! One watcher and compiler per game. Session state only changes at a frame
//! boundary. The public frame cache never contains a private preview.
use super::*;
use eo_render::reload::{Compiler, ModelInput, Output, Scratch, Version};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
pub(super) mod bench;

const MAX_WATCHES: usize = 48;
const INTERVAL: Duration = Duration::from_millis(150);
const IDLE: Duration = Duration::from_secs(30 * 60);

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sources {
    #[serde(default)]
    shaders: Vec<String>,
    #[serde(default)]
    models: Vec<Model>,
    /// `"game"` (`EO_LIVE_GAME=1`): also swap the play frame's own pipelines.
    #[serde(default)]
    target: Target,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Target {
    #[default]
    Preview,
    Game,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    file: Option<String>,
    albedo: Option<String>,
    normal: Option<String>,
    orm: Option<String>,
    position: Option<[f32; 3]>,
    yaw: Option<f32>,
    scale: Option<f32>,
}

#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Action {
    Watch,
    Reload,
    PreviewStatus,
    PreviewFrame,
    ShowPreview,
    HidePreview,
    Unwatch,
}

struct Build {
    root: PathBuf,
    files: BTreeMap<String, u64>,
    shaders: BTreeMap<String, String>,
    models: Vec<Model>,
    anchor: [f32; 3],
    angle: f32,
    game: bool,
    /// The bytes and digest of each file as last read: a save reads only the files it changed.
    read: BTreeMap<String, (Stamp, Arc<Vec<u8>>, String)>,
}

// Worktree roots are known to the running checkout. Never execute anything
// from a candidate checkout or accept a path into an unrelated repository.
pub(super) fn trusted_root(host: &Path, requested: &Path) -> Result<PathBuf> {
    ensure!(requested.is_absolute(), "supply an absolute worktree root");
    let root = requested.canonicalize().context("unknown worktree")?;
    let host = host.canonicalize()?;
    if root == host {
        return Ok(root);
    }
    let dot = host.join(".git");
    let common = if dot.is_dir() {
        dot.canonicalize()?
    } else {
        let content = fs::read_to_string(&dot)?;
        let admin = host.join(
            content
                .trim()
                .strip_prefix("gitdir: ")
                .context("invalid host checkout")?,
        );
        admin
            .join(fs::read_to_string(admin.join("commondir"))?.trim())
            .canonicalize()?
    };
    let known = root.join(".git") == common
        || fs::read_dir(common.join("worktrees"))?
            .flatten()
            .any(|entry| {
                fs::read_to_string(entry.path().join("gitdir"))
                    .ok()
                    .is_some_and(|s| Path::new(s.trim()) == root.join(".git"))
            });
    ensure!(known, "use a registered Git worktree of this game");
    Ok(root)
}

pub(super) fn file(root: &Path, name: &str) -> Result<PathBuf> {
    let rel = Path::new(name);
    ensure!(
        name.len() <= 512
            && rel
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
            && ["native", "public", "external", "tmp"]
                .iter()
                .any(|base| rel.starts_with(base)),
        "use relative paths under native, public, external or tmp"
    );
    let path = root.join(rel);
    ensure!(
        path.canonicalize().ok().as_ref() == Some(&path),
        "missing file or symlink: {name}"
    );
    Ok(path)
}

#[derive(PartialEq, Clone, Debug)]
struct Stamp(u64, u64, i64, i64);
type Snapshot = Vec<Stamp>;

impl Build {
    fn new(
        host: &Path,
        requested: &Path,
        sources: Sources,
        anchor: [f32; 3],
        angle: f32,
    ) -> Result<Self> {
        let root = trusted_root(host, requested)?;
        let mut files = BTreeMap::new();
        let mut shaders = BTreeMap::new();
        ensure!(
            sources.shaders.len() <= eo_render::reload::modules().len()
                && sources.models.len() <= 32,
            "watch each shader once and up to 32 model instances"
        );
        for source in sources.shaders {
            let name = Path::new(&source)
                .file_name()
                .and_then(|p| p.to_str())
                .context("invalid shader name")?
                .to_owned();
            ensure!(
                eo_render::reload::modules().contains(&name.as_str()),
                "unsupported shader {name}, see earth_features"
            );
            let src = if source == name {
                format!("native/eo-render/src/{source}")
            } else {
                source
            };
            ensure!(
                shaders.insert(name, src.clone()).is_none(),
                "duplicate shader module"
            );
            files.insert(src, 2 * 1024 * 1024);
        }
        for m in &sources.models {
            ensure!(
                m.position
                    .unwrap_or(anchor)
                    .iter()
                    .all(|v| v.abs() <= 100000.)
                    && (0.001..=1000.).contains(&m.scale.unwrap_or(1.))
                    && m.yaw.unwrap_or(0.).abs() <= 360.,
                "invalid preview transform"
            );
            if let Some(f) = &m.file {
                ensure!(
                    f.to_ascii_lowercase().ends_with(".glb"),
                    "preview model must be a GLB"
                );
                files.insert(f.clone(), 64 * 1024 * 1024);
            }
            ensure!(
                m.file.is_some() || m.albedo.is_some() || m.normal.is_some() || m.orm.is_some(),
                "model needs a file or texture"
            );
            for f in [&m.albedo, &m.normal, &m.orm].into_iter().flatten() {
                ensure!(
                    [".png", ".jpg", ".jpeg"]
                        .iter()
                        .any(|ext| f.to_ascii_lowercase().ends_with(ext)),
                    "use PNG or baseline JPEG maps"
                );
                files.insert(f.clone(), 64 * 1024 * 1024);
            }
        }
        ensure!(
            !files.is_empty() && files.len() <= 64,
            "specify 1 to 64 distinct files"
        );
        let game = sources.target == Target::Game;
        ensure!(
            !game || !shaders.is_empty(),
            "target game reloads shaders; models stay in the preview"
        );
        Ok(Self {
            root,
            files,
            shaders,
            models: sources.models,
            anchor,
            angle,
            game,
            read: BTreeMap::new(),
        })
    }

    fn stat(&self) -> Result<Snapshot> {
        let mut total = 0;
        let mut stamps = Vec::with_capacity(self.files.len());
        for (name, max) in &self.files {
            let meta = file(&self.root, name)?.metadata()?;
            total += meta.len();
            ensure!(
                meta.is_file() && meta.len() <= *max && total <= 128 * 1024 * 1024,
                "invalid or oversized input {name}, limit 128 MiB total"
            );
            stamps.push(Stamp(
                meta.ino(),
                meta.len(),
                meta.ctime(),
                meta.ctime_nsec(),
            ));
        }
        Ok(stamps)
    }

    fn compile(&mut self, compiler: &mut Compiler) -> Result<(Arc<Version>, String)> {
        let mut data = BTreeMap::new();
        // Include file roles, order and overrides. The same bytes can be
        // bound to different passes or maps. Resolved poses join the key
        // separately when sharing an in-flight measurement.
        let mut hashes = format!("{:?}:{:?}", self.shaders, self.models);
        for (name, limit) in &self.files {
            use std::io::Read;
            let path = file(&self.root, name)?;
            let meta = path.metadata()?;
            let stamp = Stamp(meta.ino(), meta.len(), meta.ctime(), meta.ctime_nsec());
            if self.read.get(name).is_none_or(|r| r.0 != stamp) {
                let mut bytes = Vec::new();
                fs::File::open(&path)?.take(limit + 1).read_to_end(&mut bytes)?;
                ensure!(
                    !bytes.is_empty() && bytes.len() as u64 <= *limit,
                    "empty or oversized {name}"
                );
                let digest = eo_assets::glb::sha256_hex(&bytes);
                self.read.insert(name.clone(), (stamp, Arc::new(bytes), digest));
            }
            let (_, bytes, digest) = &self.read[name];
            hashes.push_str(digest);
            data.insert(name, bytes.clone());
        }
        let mut shaders = BTreeMap::new();
        for (name, path) in &self.shaders {
            shaders.insert(name.clone(), std::str::from_utf8(&data[path])?.to_string());
        }
        let models = self
            .models
            .iter()
            .map(|m| ModelInput {
                glb: m.file.as_ref().map(|p| data[p].clone()),
                maps: [&m.albedo, &m.normal, &m.orm].map(|p| p.as_ref().map(|n| data[n].clone())),
                position: m.position.unwrap_or(self.anchor),
                yaw: m
                    .yaw
                    .unwrap_or(if m.file.is_none() { self.angle } else { 0. }),
                scale: m.scale.unwrap_or(1.),
            })
            .collect::<Vec<_>>();
        let version = compiler.build_for(shaders, &models, self.game)?;
        Ok((
            Arc::new(version),
            eo_assets::glb::sha256_hex(hashes.as_bytes()),
        ))
    }
}

struct Watch {
    id: u64,
    build: Build,
    pending: Option<Snapshot>,
    applied: Option<Snapshot>,
    broken: bool,
}

enum Job {
    Start(String, u64, PathBuf, Sources, [f32; 3], f32),
    Retry(String, u64),
    Stop(String),
}
enum Event {
    Compiling,
    Ready(Arc<Version>, String, u128),
    Error(String),
}
struct Worker {
    jobs: mpsc::SyncSender<Job>,
    events: mpsc::Receiver<(String, u64, Event)>,
}

impl Worker {
    fn start(mut compiler: Compiler) -> Result<Self> {
        let (jobs, rx) = mpsc::sync_channel(128);
        let (tx, events) = mpsc::sync_channel(128);
        let host = eo_data::DataPaths::discover()?.repo_root;
        std::thread::Builder::new()
            .name("earth-reload".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                let mut watches: BTreeMap<String, Watch> = BTreeMap::new();
                let mut next = Instant::now();
                loop {
                    match rx.recv_timeout(next.saturating_duration_since(Instant::now())) {
                        Ok(Job::Start(actor, id, path, sources, position, yaw)) => {
                            watches.remove(&actor);
                            match Build::new(&host, &path, sources, position, yaw) {
                                Ok(build) => {
                                    watches.insert(
                                        actor,
                                        Watch {
                                            id,
                                            build,
                                            pending: None,
                                            applied: None,
                                            broken: false,
                                        },
                                    );
                                }
                                Err(e) => {
                                    let _ = tx.send((actor, id, Event::Error(e.to_string())));
                                }
                            }
                        }
                        Ok(Job::Stop(actor)) => {
                            watches.remove(&actor);
                        }
                        Ok(Job::Retry(actor, id)) => {
                            if let Some(w) = watches.get_mut(&actor) {
                                w.id = id;
                                w.pending = None;
                                w.applied = None;
                                w.broken = false;
                            } else {
                                let _ = tx.send((
                                    actor,
                                    id,
                                    Event::Error(
                                        "provide a valid earth_watch configuration".into(),
                                    ),
                                ));
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    if Instant::now() < next {
                        continue;
                    }
                    next = Instant::now() + INTERVAL;
                    for (actor, w) in &mut watches {
                        let emit = |event| tx.send((actor.clone(), w.id, event));
                        let stamp = match w.build.stat() {
                            Ok(v) => v,
                            Err(e) => {
                                if !w.broken {
                                    let _ = emit(Event::Error(e.to_string()));
                                }
                                w.broken = true;
                                w.pending = None;
                                w.applied = None;
                                continue;
                            }
                        };
                        w.broken = false;
                        if w.applied.as_ref() == Some(&stamp) {
                            continue;
                        }
                        // Editors often replace a file or write a GLB and its maps in
                        // succession. Read only after two equal snapshots.
                        if w.pending.as_ref() != Some(&stamp) {
                            w.pending = Some(stamp);
                            continue;
                        }
                        if emit(Event::Compiling).is_err() {
                            return;
                        }
                        let start = Instant::now();
                        let build = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            w.build.compile(&mut compiler)
                        }));
                        if w.build.stat().as_ref().ok() != Some(&stamp) {
                            w.pending = None;
                            w.applied = None;
                            continue;
                        }
                        w.applied = Some(stamp);
                        w.pending = None;
                        let event = match build {
                            Ok(Ok((v, hash))) => Event::Ready(v, hash, start.elapsed().as_millis()),
                            Ok(Err(e)) => {
                                Event::Error(format!("{e:#}").chars().take(1600).collect())
                            }
                            Err(_) => {
                                Event::Error("input rejected by mesh or shader decoder".into())
                            }
                        };
                        if emit(event).is_err() {
                            return;
                        }
                    }
                }
            })?;
        Ok(Self { jobs, events })
    }
}

struct Slot {
    id: u64,
    last: Instant,
    phase: &'static str,
    error: Option<String>,
    generation: u64,
    hash: Option<String>,
    ms: u128,
    version: Option<Arc<Version>>,
    auto: Option<bench::Auto>,
    baseline: Option<bench::Baseline>,
    inventory: Value,
    game: bool,
    /// Milliseconds from the save's read to the version's install in the frame.
    swapped: Option<u64>,
}

#[derive(Default)]
pub(super) struct Previews {
    trials: bench::Trials,
    worker: Option<Worker>,
    slots: BTreeMap<String, Slot>,
    next: u64,
    visible: Option<String>,
    requested: Option<Arc<Version>>,
    private: Option<wgpu::Texture>,
    scratch: Arc<Scratch>,
    /// The session whose version draws in the play frame (`"target":"game"`).
    in_game: Option<String>,
}

impl Previews {
    pub(super) fn walk_idle(&self) -> bool {
        self.slots.is_empty() && self.visible.is_none() && self.requested.is_none()
            && self.in_game.is_none() && !self.trials.pending()
    }

    pub(super) fn pin(
        &self,
        actor: &str,
        generation: Option<u64>,
    ) -> Result<(Arc<Version>, u64, String)> {
        let s = self
            .slots
            .get(actor)
            .context("call earth_watch first in this MCP session")?;
        ensure!(
            generation.is_none_or(|g| g == s.generation),
            "preview generation changed, refresh status"
        );
        ensure!(s.phase == "ready", "wait for a ready preview");
        Ok((
            s.version.clone().context("no ready version")?,
            s.generation,
            s.hash.clone().context("no source digest")?,
        ))
    }

    pub(super) fn hide(&mut self) -> bool {
        self.visible.take().is_some()
    }

    /// At a frame boundary: the play frame takes a ready game version whole,
    /// or the host's pipelines back. A failed compile changes nothing.
    fn install(&mut self, renderer: &eo_render::Renderer, actor: Option<&str>) {
        let pipes = actor
            .and_then(|a| self.slots.get(a))
            .and_then(|s| s.version.as_ref())
            .and_then(|v| v.game.clone());
        let on = pipes.is_some();
        if renderer.set_live_game(pipes) {
            self.in_game = actor.filter(|_| on).map(str::to_owned);
        }
    }

    pub(super) fn poll(&mut self, renderer: &eo_render::Renderer) {
        let device = renderer.gpu_device();
        let Some(worker) = &self.worker else { return };
        let mut install = None;
        self.trials.collect();
        while let Ok((actor, id, event)) = worker.events.try_recv() {
            let Some(slot) = self.slots.get_mut(&actor).filter(|s| s.id == id) else {
                continue;
            };
            match event {
                Event::Compiling => {
                    slot.phase = "compiling";
                    slot.error = None;
                }
                Event::Error(e) => {
                    slot.phase = "error";
                    slot.error = Some(e);
                }
                Event::Ready(version, hash, ms) => {
                    slot.phase = "ready";
                    slot.error = None;
                    slot.generation += 1;
                    slot.inventory = bench::models(&version);
                    slot.version = Some(version);
                    slot.hash = Some(hash);
                    slot.ms = ms;
                    if slot.game {
                        slot.swapped = Some(ms as u64);
                        install = Some(actor.clone());
                    }
                    if let Some(auto) = slot.auto {
                        self.trials.automatic(device, &actor, slot, auto);
                    }
                }
            }
        }
        self.slots.retain(|actor, slot| {
            if slot.last.elapsed() < IDLE || worker.jobs.try_send(Job::Stop(actor.clone())).is_err()
            {
                return true;
            }
            if self.visible.as_ref() == Some(actor) {
                self.visible = None;
            }
            self.trials.forget(actor);
            false
        });
        if let Some(actor) = install {
            self.install(renderer, Some(&actor));
        } else if self.in_game.as_ref().is_some_and(|a| !self.slots.contains_key(a)) {
            self.install(renderer, None);
        }
        if self.slots.is_empty() {
            *self = Self::default();
        }
    }

    pub(super) fn command(
        &mut self,
        renderer: &eo_render::Renderer,
        actor: &str,
        action: Action,
        worktree: &Option<PathBuf>,
        sources: &Option<Sources>,
        benchmark: Option<bench::Auto>,
        generation: Option<u64>,
        anchor: [f32; 3],
        angle: f32,
    ) -> Result<Value> {
        let show = self.visible.as_deref() == Some(actor);
        if action == Action::Watch {
            ensure!(
                self.slots.contains_key(actor) || self.slots.len() < MAX_WATCHES,
                "too many preview sessions"
            );
            let root = worktree.clone().context("specify worktree")?;
            let files = sources.clone().context("specify sources")?;
            let game = files.target == Target::Game;
            if self.worker.is_none() {
                self.worker = Some(Worker::start(Compiler::new(renderer)?)?);
            }
            self.next += 1;
            self.worker
                .as_ref()
                .unwrap()
                .jobs
                .try_send(Job::Start(
                    actor.to_owned(),
                    self.next,
                    root,
                    files,
                    anchor,
                    angle,
                ))
                .context("reload queue busy")?;
            let slot = self.slots.entry(actor.to_owned()).or_insert_with(|| Slot {
                id: 0,
                last: Instant::now(),
                phase: "queued",
                error: None,
                generation: 0,
                hash: None,
                ms: 0,
                version: None,
                auto: None,
                baseline: None,
                inventory: Value::Null,
                game: false,
                swapped: None,
            });
            slot.game = game;
            slot.auto = benchmark;
            slot.id = self.next;
            slot.phase = "queued";
            slot.error = None;
        }
        if action == Action::Unwatch {
            if let Some(worker) = &self.worker {
                worker
                    .jobs
                    .try_send(Job::Stop(actor.to_owned()))
                    .context("reload queue busy")?;
            }
            if show {
                self.hide();
            }
            if self.in_game.as_deref() == Some(actor) {
                self.install(renderer, None);
            }
            self.slots.remove(actor);
            self.trials.forget(actor);
            return Ok(json!({"state":"closed"}));
        }
        let slot = self
            .slots
            .get_mut(actor)
            .context("call earth_watch first in this MCP session")?;
        slot.last = Instant::now();
        if let Some(g) = generation {
            ensure!(
                g == slot.generation,
                "preview generation changed, refresh status"
            );
        }
        match action {
            Action::Reload => {
                self.next += 1;
                self.worker
                    .as_ref()
                    .unwrap()
                    .jobs
                    .try_send(Job::Retry(actor.to_owned(), self.next))
                    .context("reload queue busy")?;
                slot.id = self.next;
                slot.phase = "queued";
                slot.error = None;
            }
            Action::ShowPreview => {
                ensure!(
                    slot.phase == "ready",
                    "wait for a valid preview before showing it"
                );
                ensure!(
                    self.visible.is_none() || show,
                    "another session owns the window preview"
                );
                self.visible = Some(actor.to_owned());
            }
            Action::HidePreview => {
                ensure!(show, "this session does not own the window preview");
                self.visible = None;
            }
            Action::PreviewFrame => {
                self.requested = Some(
                    slot.version
                        .clone()
                        .context("preview has no valid generation, check earth_preview_status")?,
                );
            }
            _ => {}
        }
        let v = slot.version.as_ref();
        Ok(
            json!({"state":slot.phase,"error":slot.error,"generation":slot.generation,
            "has_preview":v.is_some(),"visible":self.visible.as_deref()==Some(actor),
            "source_sha256":slot.hash,"compile_and_upload_ms":slot.ms,
            "models":slot.inventory, "benchmark":self.trials.status(actor, slot),
            "rebuilt":v.map(|v|&v.rebuilt),"triangles":v.map(|v|v.triangles),
            "target":if slot.game {"game"} else {"preview"},
            "in_game":self.in_game.as_deref()==Some(actor),"read_to_swap_ms":slot.swapped}),
        )
    }

    pub(super) fn outputs(
        &mut self,
        d: &wgpu::Device,
        tv: &wgpu::TextureView,
        recording: bool,
    ) -> Vec<Output> {
        let mut outputs = vec![];
        if let Some(version) = self
            .visible
            .as_ref()
            .and_then(|id| self.slots.get(id))
            .and_then(|s| s.version.clone())
        {
            outputs.push(Output {
                measurement: None,
                version,
                view: tv.clone(),
                scratch: self.scratch.clone(),
            });
        }
        if let Some(version) = self.requested.take() {
            let surface = tv.texture();
            let tex = self
                .private
                .get_or_insert_with(|| private_target(d, surface));
            if tex.size() != surface.size() || tex.format() != surface.format() {
                *tex = private_target(d, surface);
            }
            outputs.push(Output {
                measurement: None,
                version,
                view: tex.create_view(&Default::default()),
                scratch: self.scratch.clone(),
            });
        } else if !recording && self.trials.pending() {
            let surface = tv.texture();
            let tex = self
                .private
                .get_or_insert_with(|| private_target(d, surface));
            if tex.size() != surface.size() || tex.format() != surface.format() {
                *tex = private_target(d, surface);
            }
            if let Some(output) = self.trials.next(tex, self.scratch.clone()) {
                outputs.push(output);
            }
        }
        outputs
    }

    pub(super) fn private(&self) -> Result<&wgpu::Texture> {
        self.private.as_ref().context("no preview frame")
    }

    pub(super) fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        if self.worker.is_some() {
            self.scratch.resolve_completed(enc);
        }
    }
}

pub(super) fn private_target(d: &wgpu::Device, surface: &wgpu::Texture) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("private preview output"),
        size: surface.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: surface.format(),
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watches_only_accept_registered_checkouts_and_regular_files() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "earth-tree-test-{}-{:?}",
            std::process::id(),
            Instant::now()
        ));
        fs::create_dir(&dir)?;
        struct Remove(PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Remove(dir.clone());
        let root = dir.canonicalize()?;
        let host = root.join("host");
        let other = root.join("other");
        let admin = host.join(".git/worktrees/other");
        fs::create_dir_all(&admin)?;
        fs::create_dir_all(other.join("tmp"))?;
        fs::write(admin.join("gitdir"), other.join(".git").to_str().unwrap())?;
        fs::write(admin.join("commondir"), "../..")?;
        fs::write(other.join(".git"), format!("gitdir: {}", admin.display()))?;
        assert_eq!(trusted_root(&host, &other)?, other);
        assert_eq!(trusted_root(&other, &host)?, host);
        assert!(trusted_root(&host, &root).is_err());
        assert!(trusted_root(&host, Path::new("other")).is_err());
        fs::write(other.join("tmp/item.glb"), b"first")?;
        fs::write(other.join("tmp/map.png"), b"map")?;
        std::os::unix::fs::symlink(host.join(".git"), other.join("tmp/outside"))?;
        for bad in [
            "/tmp/item.glb",
            "tmp/../.git",
            ".git",
            "tmp/outside/worktrees/other/gitdir",
        ] {
            assert!(file(&other, bad).is_err(), "{bad}");
        }
        let sources = serde_json::from_value(
            json!({"models":[{"file":"tmp/item.glb","albedo":"tmp/map.png"}]}),
        )?;
        let build = Build::new(&host, &other, sources, [0.; 3], 0.)?;
        let mut stamp = build.stat()?;
        for name in ["item.glb", "map.png"] {
            fs::write(other.join("tmp/new"), b"next!")?;
            fs::rename(other.join("tmp/new"), other.join("tmp").join(name))?;
            let next = build.stat()?;
            assert_ne!(stamp, next, "{name} atomic replacement");
            stamp = next;
        }
        fs::remove_file(other.join("tmp/map.png"))?;
        assert!(build.stat().is_err());
        Ok(())
    }

    #[test]
    fn reject_unsupported_or_ambiguous_watch_lists() -> Result<()> {
        let host = std::env::current_dir()?;
        let build = |data| -> Result<Build> {
            Build::new(&host, &host, serde_json::from_value(data)?, [0.; 3], 0.)
        };
        for input in [
            json!({}),
            json!({"shaders":["unknown.wgsl"]}),
            json!({"shaders":["look_post.wgsl","tmp/look_post.wgsl"]}),
            json!({"models":[{"file":"tmp/not.glb.txt"}]}),
            json!({"models":[{"orm":"tmp/pbr.gif"}]}),
            json!({"models":[{"albedo":"tmp/map.png","scale":-1}]}),
            json!({"models":[{"file":"tmp/model.glb","execute":true}]}),
            json!({"models":vec![json!({"file":"tmp/a.glb"});33]}),
        ] {
            assert!(build(input.clone()).is_err(), "{input}");
        }
        let watch = build(
            json!({"shaders":["look_sky.wgsl"],"models":[{"normal":"tmp/N.JPEG","orm":"public/p.png"}]}),
        )?;
        assert!(
            watch
                .files
                .contains_key("native/eo-render/src/look_sky.wgsl")
        );
        assert_eq!(watch.files.len(), 3);
        Ok(())
    }
}
