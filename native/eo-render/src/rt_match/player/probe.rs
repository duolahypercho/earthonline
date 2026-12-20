//! Optional frame-specific proof of the player mesh assignment. Read the
//! actual camera scatter addressed by the opaque command. A newer camera,
//! pose, agent upload, library or simulation can never reuse a result.
use super::{SkinCand, SkinPick, Source};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex, atomic::{AtomicU8, AtomicU64, Ordering}};

const HEADER: u64 = 4 + 2 * crate::DRAW_ARGS_BYTES;
const VISIBLE: u64 = crate::agents::AGENT_CAPACITY as u64 * 4;

pub(crate) struct Probe {
    records: wgpu::Buffer,
    visible: wgpu::Buffer,
    staging: wgpu::Buffer,
    done: Arc<AtomicU8>,
    data: Mutex<Data>,
}

#[derive(Clone, Copy, Default, Eq, PartialEq, Debug)]
struct Stamp {
    epoch: u64,
    frame: u64,
    upload: u64,
    palette: u64,
}

#[derive(Default)]
struct Data {
    current: Stamp,
    body: Option<SkinCand>,
    pending: Option<Sample>,
    completed: Option<(Stamp, Value)>,
    rejected: Option<Stamp>,
}

impl Stamp {
    fn json(self) -> Value {
        json!({"epoch":self.epoch, "frame":self.frame, "upload":self.upload, "palette_upload":self.palette})
    }
}

struct Sample {
    stamp: Stamp,
    rt_frame: u64,
    source: Source,
    body: SkinCand,
    trace: Option<SkinPick>,
}

impl Data {
    fn accept(&self, s: &Sample) -> bool {
        self.current == s.stamp && self.body == Some(s.body)
    }

    fn report(&self) -> Value {
        let mut out = self.completed.as_ref().filter(|(stamp, _)| *stamp == self.current)
            .map(|(_, value)| value.clone()).unwrap_or_else(|| json!({}));
        let source = self.completed.as_ref().map(|(s, _)| *s)
            .or_else(|| self.pending.as_ref().map(|p| p.stamp)).or(self.rejected);
        out["current"] = self.current.json();
        out["current_player"] = json!(self.body.map(|b| json!({"agent_index":b.agent,"model":b.model,"position":b.pos})));
        out["source"] = json!(source.map(Stamp::json));
        out["source_age_frames"] = json!(source.map(|s| self.current.frame.saturating_sub(s.frame)));
        out["state"] = json!(if self.body.is_none() { "absent" }
            else if source != Some(self.current) { "unavailable" }
            else if self.completed.is_some() { "current" }
            else if self.pending.is_some() { "pending" } else { "rejected" });
        out
    }
}

impl Probe {
    pub(crate) fn new(d: &wgpu::Device, records: &wgpu::Buffer, visible: &wgpu::Buffer) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let mut data = Data::default();
        data.current.epoch = NEXT.fetch_add(1, Ordering::Relaxed);
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("player-camera-scatter"),
            size: HEADER + VISIBLE,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { records: records.clone(), visible: visible.clone(), staging, done: Arc::default(), data: Mutex::new(data) }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.staging.size()
    }

    pub(crate) fn begin_frame(&self) {
        let mut data = self.data.lock().unwrap();
        data.current.frame += 1;
        data.completed = None;
    }

    pub(crate) fn upload(&self, body: Option<SkinCand>) {
        let mut data = self.data.lock().unwrap();
        data.current.upload += 1;
        data.body = body;
        data.completed = None;
    }

    pub(crate) fn pose_changed(&self) {
        let mut data = self.data.lock().unwrap();
        data.current.palette += 1;
        data.completed = None;
    }

    fn harvest(&self, data: &mut Data) {
        let status = self.done.load(Ordering::Acquire);
        if status == 0 { return; }
        let Some(s) = data.pending.take() else { return };
        data.rejected = Some(s.stamp);
        if status == 1 {
            if data.accept(&s) && let Ok(raw) = self.staging.slice(..).get_mapped_range() {
                let (header, visible) = raw.split_at(HEADER as usize);
                data.completed = Some((s.stamp, s.decode(bytemuck::pod_read_unaligned(header), visible)));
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

    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, cmds: &wgpu::Buffer, source: Source,
        body: SkinCand, rt_frame: u64, trace: Option<SkinPick>) {
        let mut data = self.data.lock().unwrap();
        self.harvest(&mut data);
        if data.pending.is_some() || data.body != Some(body) { return; }
        data.pending = Some(Sample { stamp: data.current, rt_frame, source, body, trace });
        enc.copy_buffer_to_buffer(&self.records, u64::from(body.agent) * crate::agents::VIEWS * 4, &self.staging, 0, 4);
        for (lod, mesh) in source.meshes.into_iter().enumerate() {
            let n = crate::DRAW_ARGS_BYTES;
            enc.copy_buffer_to_buffer(cmds, u64::from(mesh) * n, &self.staging, 4 + lod as u64 * n, n);
        }
        enc.copy_buffer_to_buffer(&self.visible, 0, &self.staging, HEADER, VISIBLE);
        let done = self.done.clone();
        enc.map_buffer_on_submit(&self.staging, wgpu::MapMode::Read, .., move |r| {
            done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
    }
}

impl Sample {
    fn decode(self, words: [u32; 11], visible: &[u8]) -> Value {
        let record = words[0];
        let lod = (record >> 21) & 3;
        let mesh = record >> 23;
        let slot = record & 0x1f_ffff;
        let draw = self.source.meshes.get(lod as usize).filter(|&&m| m == mesh)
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
            entry == (p.agent | (p.lod << 28)) && p.key.index_count == cmd[0] && p.key.first_index == cmd[2]
                && i64::from(p.key.src_first) + i64::from(p.key.index_shift) == i64::from(cmd[3] as i32)
                && p.live.is_none()
        });
        json!({
            "rt_scene_frame": self.rt_frame, "agent_index": self.body.agent, "model": self.source.model,
            "position": self.body.pos, "requested": self.source.enabled,
            "palette": self.source.palette, "joints": self.source.joints, "pose": "ag_pose_live_palette",
            "camera": draw.map(|(cmd, entry)| json!({"lod":lod, "mesh":mesh, "indices":cmd[0], "first_index":cmd[2],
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
    let sample = || Sample { stamp, rt_frame: 123, source: src.player.unwrap(), body: cands[1], trace: Some(pick) };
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
