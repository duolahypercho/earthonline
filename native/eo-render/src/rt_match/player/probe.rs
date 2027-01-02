//! Optional frame-specific proof of the player mesh assignment. Read the
//! actual camera scatter addressed by the opaque command. A newer camera,
//! pose, agent upload, library or simulation can never reuse a result.
use super::{Pair, SkinCand, SkinLayout, SkinPick, Source, admission::{Offer, Published}};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex, atomic::{AtomicU8, AtomicU64, Ordering}};

mod submission;
use crate::agents::page_cull::CameraCull;

const RECORD: u64 = 4;
const VISIBLE: u64 = crate::agents::AGENT_CAPACITY as u64 * 4;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    Other,
    Person(Option<[u32; 2]>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Selection {
    flagged: usize,
    other_models: usize,
    people: usize,
    unknown_models: usize,
    index: Option<usize>,
}

impl Selection {
    fn from_upload(agents: &[eo_agents::GpuAgent], models: &[Role]) -> Self {
        // AGENT_PLAYER also keeps a carried phone, a leash, or a vehicle from
        // distance demotion. Resolve the subject on this upload's model table,
        // before any skin budget or camera filtering can conceal duplicates.
        let mut s = Self::default();
        for (i, agent) in agents.iter().enumerate() {
            if agent.flags & eo_agents::AGENT_PLAYER == 0 { continue }
            s.flagged += 1;
            match models.get(agent.model as usize) {
                Some(Role::Person(_)) => {
                    s.people += 1;
                    s.index = Some(i);
                }
                Some(Role::Other) => s.other_models += 1,
                None => s.unknown_models += 1,
            }
        }
        if s.people != 1 || s.unknown_models != 0 { s.index = None; }
        s
    }

    fn subject(self, agents: &[eo_agents::GpuAgent], picks: &[SkinCand]) -> (Option<SkinCand>, &'static str) {
        if self.unknown_models != 0 { return (None, "unknown_model"); }
        if self.people > 1 { return (None, "multiple_flags"); }
        let Some(i) = self.index else {
            return (None, if self.flagged == 0 { "no_flag" } else { "no_flagged_person" });
        };
        let a = &agents[i];
        if a.clip == eo_agents::occupants::CABIN_CLIP { return (None, "cabin"); }
        let mut candidates = picks.iter().filter(|p| p.agent as usize == i);
        let Some(&p) = candidates.next() else { return (None, "no_skin_source"); };
        if candidates.next().is_some() || p.model != a.model || p.pos != a.pos || p.scale != a.scale {
            return (None, "inconsistent_skin_source");
        }
        let origin = if a.flags & eo_agents::AGENT_HERO_CLAIMED != 0 { "hero_claimed" }
        else if p.player_center.is_some() { "live_palette" }
        else { "ordinary_agent_mesh" };
        (Some(p), origin)
    }
}

pub(crate) struct Probe {
    models: Vec<Role>,
    catalog: submission::Catalog,
    records: wgpu::Buffer,
    visible: wgpu::Buffer,
    staging: wgpu::Buffer,
    done: Arc<AtomicU8>,
    data: Mutex<Data>,
}

#[derive(Clone, Copy, Default, Eq, PartialEq, Debug)]
pub(super) struct Stamp {
    epoch: u64,
    frame: u64,
    upload: u64,
    palette: u64,
}

#[derive(Default)]
struct Data {
    current: Stamp,
    frame: submission::Frame,
    body: Option<SkinCand>,
    submitted: Option<Arc<Published>>,
    origin: &'static str,
    selection: Selection,
    pending: Option<(Sample, Arc<Published>)>,
    completed: Option<(Stamp, Value)>,
    rejected: Option<Stamp>,
}

impl Stamp {
    pub(super) fn json(self) -> Value {
        json!({"epoch":self.epoch, "frame":self.frame, "upload":self.upload, "palette_upload":self.palette})
    }
}

struct Sample {
    stamp: Stamp,
    rt_frame: u64,
    meshes: [u32; 2],
    source: Source,
    body: SkinCand,
    trace: Option<SkinPick>,
}

impl Data {
    fn accept(&self, s: &Sample) -> bool {
        self.current == s.stamp && self.body == Some(s.body)
            && self.submitted.as_ref().is_none_or(|r| r.frame == s.rt_frame)
    }

    fn owns_publication(&self, published: &Arc<Published>) -> bool {
        self.submitted.as_ref().is_some_and(|p| Arc::ptr_eq(p, published))
            && published.offer.stamp == self.current && published.offer.subject == self.body
    }

    fn report(&self) -> Value {
        let mut out = self.completed.as_ref().filter(|(stamp, _)| *stamp == self.current)
            .map(|(_, value)| value.clone()).unwrap_or_else(|| json!({}));
        let source = self.completed.as_ref().map(|(s, _)| *s)
            .or_else(|| self.pending.as_ref().map(|(s, _)| s.stamp)).or(self.rejected);
        out["subject_origin"] = json!(self.origin);
        out["flagged_upload"] = json!({
            "records":self.selection.flagged, "people":self.selection.people,
            "nonperson":self.selection.other_models, "unknown":self.selection.unknown_models,
            "person_index":self.selection.index,
        });
        out["skin_admission"] = self.submitted.as_ref()
            .filter(|p| p.offer.stamp == self.current && p.offer.subject == self.body)
            .map_or(Value::Null, |p| p.json());
        out["current"] = self.current.json();
        out["current_player"] = json!(self.body.map(|b| json!({"agent_index":b.agent,"model":b.model,"position":b.pos})));
        out["source"] = json!(source.map(Stamp::json));
        out["source_age_frames"] = json!(source.filter(|s| s.epoch == self.current.epoch)
            .map(|s| self.current.frame.saturating_sub(s.frame)));
        out["state"] = json!(if self.body.is_none() { "absent" }
            else if source != Some(self.current) { "unavailable" }
            else if self.completed.is_some() { "current" }
            else if self.pending.is_some() { "pending" } else { "rejected" });
        out
    }
}

fn next_epoch() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Probe {
    /// A regional cut can return to the city without another frame. Retain
    /// the upload but revoke any previous camera and skin admission. A pending
    /// map still owns the staging buffer until harvest rejects its old stamp.
    pub(crate) fn cut(&self) {
        let mut data = self.data.lock().unwrap();
        data.current.epoch = next_epoch();
        data.completed = None;
        data.submitted = None;
        data.rejected = None;
    }

    pub(crate) fn new(d: &wgpu::Device, records: &wgpu::Buffer, visible: &wgpu::Buffer, lib: &eo_agents::library::Library) -> Self {
        let mut data = Data::default();
        data.current.epoch = next_epoch();
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("player-camera-scatter"),
            // One player record, the same visible scatter and the opaque
            // indirect list (at most 511 commands in an agent library).
            size: RECORD + VISIBLE + lib.meshes.len() as u64 * crate::DRAW_ARGS_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Staged subjects can use an ordinary crowd mesh instead of the
        // interactive rig. Only address real, in-bounds indirect commands.
        let models = lib.models.iter().map(|m| {
            if m.class != eo_agents::CLASS_PERSON { return Role::Other; }
            let ids = [m.meshes[0], m.meshes[1]];
            Role::Person(ids.iter().all(|&id| (id as usize) < lib.meshes.len()).then_some(ids))
        }).collect();
        Self { models, catalog: submission::Catalog::new(lib), records: records.clone(), visible: visible.clone(), staging, done: Arc::default(), data: Mutex::new(data) }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.staging.size()
    }

    pub(crate) fn begin_frame(&self) {
        let mut data = self.data.lock().unwrap();
        data.current.frame += 1;
        data.completed = None;
    }

    pub(crate) fn velocity(&self, history: bool, current: &[[f32; 4]], previous: &[[f32; 4]]) {
        let mut data = self.data.lock().unwrap();
        let stamp = data.current;
        data.frame.velocity(stamp, history, current, previous);
    }

    pub(crate) fn upload(&self, agents: &[eo_agents::GpuAgent], picks: &[SkinCand],
        previous: impl Fn(usize) -> Option<(eo_agents::GpuAgent, u32)>) {
        let selection = Selection::from_upload(agents, &self.models);
        let (body, origin) = selection.subject(agents, picks);
        let mut data = self.data.lock().unwrap();
        data.current.upload += 1;
        data.frame.upload(agents, picks, previous);
        data.selection = selection;
        data.body = body;
        data.origin = origin;
        data.completed = None;
    }

    pub(crate) fn observe(&self, source: Source, before: &[SkinPick], layout: SkinLayout,
        pair: Option<Pair>, offered: bool, eye: glam::Vec3, radius: f32) -> Box<Offer> {
        let data = self.data.lock().unwrap();
        Box::new(Offer {
            stamp: data.current, subject: data.body, origin: data.origin, source, before: before.to_vec(),
            layout, pair, offered, radius,
            distance: data.body.and_then(|c| c.player_center).map(|p| glam::Vec3::from(p).distance(eye)),
        })
    }

    pub(crate) fn pose_changed(&self) {
        let mut data = self.data.lock().unwrap();
        data.current.palette += 1;
        data.completed = None;
    }

    fn harvest(&self, data: &mut Data) {
        let status = self.done.load(Ordering::Acquire);
        if status == 0 { return; }
        let Some((s, published)) = data.pending.take() else { return };
        data.rejected = Some(s.stamp);
        if status == 1 {
            if data.accept(&s)
                && data.owns_publication(&published)
                && let Ok(raw) = self.staging.slice(..).get_mapped_range() {
                let (record, rest) = raw.split_at(RECORD as usize);
                let (visible, commands) = rest.split_at(VISIBLE as usize);
                let mut words = [0u32; 11];
                words[0] = bytemuck::pod_read_unaligned(record);
                for (i, mesh) in s.meshes.iter().enumerate() {
                    let offset = *mesh as usize * crate::DRAW_ARGS_BYTES as usize;
                    let cmd: [u32; 5] = bytemuck::pod_read_unaligned(&commands[offset..offset + 20]);
                    words[1 + i * 5..][..5].copy_from_slice(&cmd);
                }
                let mesh = words[0] >> 23;
                let canonical = s.meshes.iter().position(|&id| id == mesh)
                    .and_then(|i| self.catalog.source(mesh, &words[1 + i * 5..][..5], &data.frame));
                let stamp = s.stamp;
                let mut decoded = s.decode_source(words, visible, canonical);
                self.catalog.report(&data.frame, &published, words[0], commands, visible).attach(&mut decoded);
                data.completed = Some((stamp, decoded));
            }
            self.staging.unmap();
        }
        self.done.store(0, Ordering::Release);
    }

    pub(crate) fn report(&self) -> Value {
        let mut data = self.data.lock().unwrap();
        self.harvest(&mut data);
        data.report()
    }

    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, cmds: &wgpu::Buffer,
        submitted: Arc<Published>, camera: Option<&CameraCull>) {
        let mut data = self.data.lock().unwrap();
        self.harvest(&mut data);
        if submitted.offer.stamp != data.current || submitted.offer.subject != data.body { return; }
        // Keep current CPU evidence available even while the camera
        // staging buffer belongs to a previous, still pending sample.
        // A replacement dispatch may share the scene frame. Keep the camera
        // result only for the immutable publication copied at submission.
        if !data.owns_publication(&submitted) {
            data.completed = None;
        }
        data.submitted = Some(submitted.clone());
        let Some(body) = data.body else { return };
        if data.pending.is_some() || data.origin == "hero_claimed" { return; }
        let Some(&Role::Person(Some(meshes))) = self.models.get(body.model as usize) else { return };
        let source = submitted.offer.source;
        data.pending = Some((Sample { stamp: data.current, rt_frame: submitted.frame, meshes,
            source, body, trace: submitted.subject_pick() }, submitted));
        enc.copy_buffer_to_buffer(&self.records, u64::from(body.agent) * crate::agents::VIEWS * 4, &self.staging, 0, 4);
        data.frame.pages = camera.and_then(CameraCull::page_map);
        enc.copy_buffer_to_buffer(&self.visible, 0, &self.staging, RECORD, VISIBLE);
        enc.copy_buffer_to_buffer(cmds, 0, &self.staging, RECORD + VISIBLE, self.staging.size() - RECORD - VISIBLE);
        let done = self.done.clone();
        enc.map_buffer_on_submit(&self.staging, wgpu::MapMode::Read, .., move |r| {
            done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
    }
}

impl Sample {
    #[cfg(test)]
    fn decode(self, words: [u32; 11], visible: &[u8]) -> Value {
        self.decode_source(words, visible, None)
    }

    fn decode_source(self, words: [u32; 11], visible: &[u8], canonical: Option<u32>) -> Value {
        let record = words[0];
        let lod = (record >> 21) & 3;
        let mesh = record >> 23;
        let slot = record & 0x1f_ffff;
        let live = self.body.player_center.is_some() && self.body.model == self.source.model
            && self.meshes == self.source.meshes;
        let draw = self.meshes.get(lod as usize).filter(|&&m| m == mesh)
            .map(|_| &words[1 + lod as usize * 5..][..5])
            .filter(|cmd| cmd[0] != 0 && cmd[1] > slot)
            .and_then(|cmd| {
                let end = cmd[4].checked_add(cmd[1])?;
                if end > crate::agents::AGENT_CAPACITY { return None; }
                let at = (cmd[4] + slot) as usize * 4;
                let entry = u32::from_le_bytes(visible.get(at..at + 4)?.try_into().ok()?);
                (entry == (self.body.agent | (lod << 28))).then_some((cmd, entry))
            });
        let trace = self.trace.filter(|p| p.agent == self.body.agent && p.model == self.body.model && p.pos == self.body.pos);
        let matched = draw.zip(trace).map(|((cmd, entry), p)| {
            entry == (p.agent | (p.lod << 28)) && p.key.index_count == cmd[0] && p.key.first_index == canonical.unwrap_or(cmd[2])
                && i64::from(p.key.src_first) + i64::from(p.key.index_shift) == i64::from(cmd[3] as i32)
                && p.live.is_none()
        });
        json!({
            "rt_scene_frame": self.rt_frame, "agent_index": self.body.agent, "model": self.body.model,
            "position": self.body.pos, "requested": self.source.enabled,
            "palette": live.then_some(self.source.palette), "joints": live.then_some(self.source.joints),
            "pose": if live { "ag_pose_live_palette" } else { "ordinary_agent_mesh" },
            "camera": draw.map(|(cmd, entry)| json!({"lod":lod, "mesh":mesh, "indices":cmd[0], "first_index":cmd[2],
                "source_first_index":canonical,
                "base_vertex":cmd[3] as i32, "instance":cmd[4] + slot, "scatter_entry":entry})),
            "trace":trace.map(|p| json!({"slot":p.slot, "lod":p.lod, "vertices":p.key.vcount,
                "indices":p.key.index_count, "first_index":p.key.first_index})),
            "same_indexed_mesh":matched
        })
    }
}

#[test]
fn rt_player_lod_witness_rejects_bad_scatter_and_late_completions() {
    let (src, layout, cands) = super::tests::fixture();
    let pick = super::tests::choose(&src, &layout, &cands)[1];
    let stamp = Stamp { epoch: 9, frame: 12, upload: 6, palette: 7 };
    let sample = || Sample { stamp, rt_frame: 123, meshes: [0, 1], source: src.player.unwrap(), body: cands[1], trace: Some(pick) };
    let mut words = [0, 407106, 1, 0, 0, 1, 72102, 1, 0, 0, 1];
    let visible = bytemuck::cast_slice(&[0u32, 1u32]);
    let good = sample().decode(words, visible);
    assert_eq!(good["same_indexed_mesh"], true);
    words[5] = 0;
    assert!(sample().decode(words, visible)["same_indexed_mesh"].is_null());
    words[5] = 1;
    words[3] = 7;
    assert_eq!(sample().decode(words, visible)["same_indexed_mesh"], false);
    let mut d = Data { body: Some(cands[1]), current: stamp, completed: Some((stamp, good)), ..Default::default() };
    assert!(d.accept(&sample()));
    for s in [Stamp { epoch: 10, ..stamp }, Stamp { frame: 13, ..stamp },
        Stamp { upload: 7, ..stamp }, Stamp { palette: 8, ..stamp }] {
        d.current = s;
        assert!(!d.accept(&sample()));
        assert!(d.report()["camera"].is_null());
    }
    d.body = None;
    assert_eq!(d.report()["state"], "absent");
}

#[test]
fn rt_player_lod_admission_reports_actual_ownership_and_budget() {
    let (src, layout, cands) = super::tests::fixture();
    let eye = glam::Vec3::Y;
    let before = crate::rt_match::select(eye, &cands, &src, &layout, [6., 34., 145., 240.], [0.; 4]);
    let pair = Pair::plan(&src, &layout).unwrap();
    let stamp = Stamp { epoch: 1, frame: 3, upload: 4, palette: 2 };
    let fixture = |charged| {
        let mut picks = before.clone();
        let pending = pair.offer(&before, cands[1], eye, 6., None).unwrap();
        let extra = pending.admit(&mut picks, 400_000, charged);
        Published {
            frame: 23, static_count: 99, placed_count: 42, picks,
            limit: 400_000, built: charged + extra, extra,
            offer: Box::new(Offer {
                stamp, subject: Some(cands[1]), origin: "live_palette", source: src.player.unwrap(),
                before: before.clone(), layout, pair: Some(pair), offered: true,
                distance: Some(2.), radius: 6.,
            }),
        }
    };
    let accepted = fixture(288_332);
    let r = accepted.json();
    assert_eq!(r["decision"], "admitted");
    assert_eq!(r["remaining_after"], 0);
    assert_eq!(r["pair"]["near_before"]["agent_index"], 0);
    assert_eq!(r["picks"][0]["slot"], 5);
    assert_eq!(r["trace"]["slot"], 3);
    assert_eq!(r["trace"]["instance_index"], 142);
    assert_eq!(r["trace"]["instance_custom_data"], crate::rt_scene::encode_dyn_custom_data(43));
    assert_eq!(r["trace"]["geo_base"], crate::rt_match::SKIN_GEO_FIRST + 3);
    let mut denied = fixture(288_333);
    let r = denied.json();
    assert_eq!(r["decision"], "triangle_pressure");
    assert_eq!(r["remaining_before"], 111_667);
    assert_eq!(r["trace"]["slot"], 5);
    assert_eq!(r["trace"]["triangles"], 24_034);
    denied.offer.source.enabled = false;
    denied.offer.offered = false;
    denied.offer.pair = None;
    assert_eq!(denied.json()["decision"], "rollback");
    let held = Arc::new(accepted);
    let mut data = Data { current: stamp, body: Some(cands[1]), submitted: Some(held.clone()), ..Default::default() };
    assert!(data.owns_publication(&held));
    let replacement = Arc::new(fixture(288_332));
    assert_eq!(replacement.frame, held.frame);
    assert!(!data.owns_publication(&replacement));
    assert_eq!(data.report()["skin_admission"]["rt_scene_frame"], 23);
    assert!(data.report()["same_indexed_mesh"].is_null());
    data.current.upload += 1;
    assert!(!data.owns_publication(&held));
    assert!(data.report()["skin_admission"].is_null());
}

#[test]
fn rt_player_lod_ordinary_subject_never_claims_live_palette() {
    let (src, layout, cands) = super::tests::fixture();
    let p = super::tests::choose(&src, &layout, &cands)[2];
    let sample = Sample { stamp: Stamp::default(), rt_frame: 12, meshes: [2, 3],
        source: src.player.unwrap(), body: cands[2], trace: Some(p) };
    let mut words = [0u32; 11];
    words[0] = (3 << 23) | (1 << 21);
    words[6..].copy_from_slice(&[p.key.index_count, 1, p.key.first_index, 0, 0]);
    let r = sample.decode(words, bytemuck::cast_slice(&[2u32 | (1 << 28)]));
    assert_eq!(r["model"], 0);
    assert_eq!(r["camera"]["mesh"], 3);
    assert_eq!(r["pose"], "ordinary_agent_mesh");
    assert!(r["palette"].is_null() && r["joints"].is_null());
    assert_eq!(r["same_indexed_mesh"], true);
}

#[test]
fn rt_player_lod_witness_joins_only_the_unique_flagged_person_on_this_upload() {
    use eo_agents::{GpuAgent, AGENT_PLAYER};
    let hand_prop = GpuAgent { model: 0, flags: AGENT_PLAYER, scale: 1., ..Default::default() };
    let player = GpuAgent { model: 1, pos: [0., 1., 2.], ..hand_prop };
    let models = [Role::Other, Role::Person(Some([0, 1])), Role::Person(None)];
    let picked = SkinCand { card_actor: None, agent: 1, model: player.model, scale: player.scale, pos: player.pos,
        player_center: Some(player.pos), color_flags: [1.; 4] };
    let upload = [hand_prop, player, GpuAgent { flags: 0, ..player }, hand_prop];
    let selection = Selection::from_upload(&upload, &models);
    assert_eq!((selection.people, selection.flagged, selection.other_models), (1, 3, 2));
    assert_eq!(selection.subject(&upload, &[picked]), (Some(picked), "live_palette"));
    let subject = |rows: &[GpuAgent]| Selection::from_upload(rows, &models).subject(rows, &[picked]);
    assert_eq!(subject(&[hand_prop]), (None, "no_flagged_person"));
    assert_eq!(subject(&[hand_prop, player, player]), (None, "multiple_flags"));
    assert_eq!(subject(&[hand_prop, player, GpuAgent { model: 2, ..player }]), (None, "multiple_flags"));
    assert_eq!(subject(&[hand_prop, player, GpuAgent { model: u32::MAX, ..hand_prop }]), (None, "unknown_model"));
    assert_eq!(subject(&[hand_prop, GpuAgent { clip: eo_agents::occupants::CABIN_CLIP, ..player }]), (None, "cabin"));
    assert_eq!(subject(&[player, hand_prop]), (None, "no_skin_source"));
    let old = SkinCand { scale: 0.5, ..picked };
    for picks in [&[picked, picked][..], &[old]] {
        assert_eq!(selection.subject(&upload, picks), (None, "inconsistent_skin_source"));
    }
}
