//! Optional, bounded observation of the existing primary RT sun pass.
//! No second ray and no change to the shadow targets or filter.
use super::{PENDING_LIMIT, RtScene, SceneState};
use crate::cluster_draw::PresentedFrame;
use serde_json::{Value, json};
use std::sync::{Arc, Weak, atomic::{AtomicU8, AtomicU64, Ordering}};
use wgpu::util::DeviceExt;

const WORDS: usize = 8 + 4 + 64 + 8 * 24;
pub(crate) const BYTES: u64 = (WORDS * 4) as u64;
const SHADER: &str = include_str!("sun.wgsl");

fn supported(l: &wgpu::Limits) -> bool {
    // The shared scene takes at most eleven compute storage buffers.
    // Use the same conservative headroom as the existing card witness.
    l.max_bind_groups >= 3 && l.max_bindings_per_bind_group > 10
        && l.max_storage_buffers_per_shader_stage >= 16
        && u64::from(l.max_storage_buffer_binding_size) >= BYTES && l.max_buffer_size >= BYTES
}

fn specialize(source: &str) -> Option<String> {
    // Work on the selected shadow module only. The two primary paths
    // have similar returns. Require the leaf-specific path and a unique
    // blocked return after the last proxy rejection.
    let (_, s) = source.split_once("fn rt_sun_visibility_primary(")?;
    let (primary, _) = s.split_once("fn rt_sun_visible(")?;
    let hit = "return vec3<f32>(0.0, h.t, foliage_hit);";
    let call = "let fol = clamp(res.z, 0.0, 1.0);";
    if !primary.contains("RT_MASK_SCENE | RT_MASK_LEAF_CARDS")
        || !primary.contains("rt_leaf_card_blocks(c.instance_custom_data")
        || primary.matches(hit).count() != 1 || source.matches(primary).count() != 1
    { return None; }
    let (prefix, trace) = source.split_once("fn rs_trace(")?;
    let end = trace.find("\n}")?;
    if trace[..end].matches(call).count() != 1
        || !trace[..end].contains("rt_sun_visibility_primary(o, l_ray, tmin, rs.fwd.w)")
        || !prefix.contains(primary)
    { return None; }
    let record = "sun32_committed = vec4u(h.instance_index, h.instance_custom_data, h.geometry_index, h.primitive_index);";
    let prefix = prefix.replacen(primary, &primary.replacen(hit, &format!("{record}\n        {hit}"), 1), 1);
    let write = "sun32_store(px, rs.size.zw, frame_u, world, n, nl, o, l_ray, vd, vis, blocker_d, fol);";
    let trace = trace.replacen(call, &format!("{call}\n    {write}"), 1);
    Some(format!("{prefix}fn rs_trace({trace}\n{SHADER}"))
}

pub(crate) fn requested() -> bool {
    super::enabled() && std::env::var("EO_RT_WIND_SUN_WITNESS").as_deref() == Ok("1")
}

pub(crate) struct Recorder {
    pub(crate) buffer: wgpu::Buffer,
    epoch: Arc<AtomicU64>,
}

struct Pending {
    read: wgpu::Buffer,
    state: Arc<AtomicU8>,
    stamp: Stamp,
}

struct Stamp {
    epoch: Weak<AtomicU64>,
    serial: u64,
    frame: u64,
    tlas: u64,
    build: u64,
    origin: PresentedFrame,
    header: [u32; 8],
    size: [u32; 4],
    meta: Value,
}

impl Stamp {
    fn active(&self) -> bool {
        self.epoch.upgrade().is_some_and(|v| v.load(Ordering::Acquire) == self.serial)
    }
    fn current(&self, frame: u64, tlas: u64, build: u64,
        origin: Option<PresentedFrame>, owner: Option<&Value>,
    ) -> bool {
        (self.frame, self.tlas, self.build) == (frame, tlas, build)
            && origin == Some(self.origin)
            && owner.is_some_and(|meta| self.meta.get("owner") == Some(meta))
            && self.active()
    }
}

#[derive(Default)]
pub(in crate::rt_scene) struct Tracker {
    pub(in crate::rt_scene) origin: Option<PresentedFrame>,
    recorder: Weak<AtomicU64>,
    pending: Vec<Pending>,
    done: Option<(Stamp, Value)>,
    skipped: u64,
    reason: Option<&'static str>,
    initialization_error: Option<String>,
}

impl Tracker {
    fn collect(&mut self) {
        if self.done.as_ref().is_some_and(|(s, _)| !s.active()) { self.done = None; }
        let mut i = 0;
        while i < self.pending.len() {
            let status = self.pending[i].state.load(Ordering::Acquire);
            if status == 0 { i += 1; continue; }
            let p = self.pending.swap_remove(i);
            if !p.stamp.active() {
                if status == 1 { p.read.unmap(); }
                continue;
            }
            let data = if status == 1 {
                let result = p.read.slice(..).get_mapped_range().ok().and_then(|view| {
                    let words: Vec<u32> = view.chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
                    decode(&words, &p.stamp.header, p.stamp.size)
                });
                p.read.unmap();
                result
            } else { None };
            if let Some(data) = data {
                self.done = Some((p.stamp, data));
            } else { self.reason = Some("map failed or invalid GPU receipt"); }
        }
    }

    pub(super) fn report(&mut self, frame: u64, tlas: u64, build: u64, live: bool,
        owner: Option<&Value>, owner_ok: bool,
    ) -> Value {
        self.collect();
        let done = self.done.as_ref().filter(|(s, _)| {
            live && self.recorder.ptr_eq(&s.epoch) && s.current(frame, tlas, build, self.origin, owner)
        });
        let confirmed = done.is_some_and(|(_, d)| d["owner_blocked"].as_u64().is_some_and(|n| n > 0));
        json!({
            "stage":"rs_trace before contact refinement, history, spatial filtering and composite",
            "pending":self.pending.len(), "skipped_readback_cap":self.skipped,
            "buffer_bytes":BYTES, "max_pending":PENDING_LIMIT, "reason":self.reason,
            "initialization_error":self.initialization_error,
            "frame":frame, "tlas_frame":tlas, "tlas_build":build,
            "current_presented_frame":self.origin.map(|p| p.frame),
            "current_revision":self.origin.and_then(|p| p.revision).map(|(id, rev)|format!("{id:x}-{rev}")),
            "current":done.is_some(), "verified_current_owner_block":owner_ok && confirmed,
            "submission":done.map(|(s,_)| &s.meta), "gpu":done.map(|(_,gpu)| gpu)
        })
    }
}

fn eligible(meta: &Value, frame: u64, tlas: u64, build: u64) -> Option<[u32; 4]> {
    let twin = &meta["twin"];
    let posed = twin["posed"].as_bool()?;
    if meta["coordinate_space"] != "sf" || meta.get("reason").is_some()
        || build == 0 || tlas > frame || meta["tlas_frame"].as_u64()? != tlas
        || meta["tlas_build"].as_u64()? != build || meta["wind_compiled"].as_bool()? != posed
        || (posed && (frame != tlas || meta["tlas_source"] != "presentation"
            || meta["wind_source_bound"] != true || !twin["wind_blas_slot"].is_u64()))
    { return None; }
    let field = |k: &str| u32::try_from(twin[k].as_u64()?).ok();
    let indices = field("indices")?;
    let custom = field("instance_custom_data")?;
    if indices < 3 || indices % 3 != 0 || custom != (super::RT_DYN_BIT | super::RT_LEAF_BIT | field("geo_base")?) {
        return None;
    }
    Some([field("instance_index")?, custom, field("geometry_index")?, indices / 3])
}

impl Recorder {
    pub(crate) fn candidate(scene: &RtScene, source: &str) -> Result<(Self, String), &'static str> {
        if scene.regional { return Err("regional primary sun witness unavailable"); }
        let d = &scene.device;
        if !supported(&d.limits()) { return Err("insufficient primary sun witness binding headroom"); }
        let instrumented = specialize(source).ok_or("primary card shadow shader unavailable")?;
        let sensor = Self {
            buffer: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wind primary shadow"), size: BYTES, mapped_at_creation: false,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            }),
            epoch: Arc::new(AtomicU64::new(0)),
        };
        Ok((sensor, instrumented))
    }

    pub(crate) fn installed(&self, scene: &RtScene) {
        // A replacement pipeline must not inherit another recorder's
        // pending or completed observations.
        scene.state.lock().unwrap().wind_witness.sun = Some(Box::new(Tracker {
            recorder: Arc::downgrade(&self.epoch),
            ..Default::default()
        }));
    }

    pub(crate) fn initialization_failed(scene: &RtScene, error: String) {
        eprintln!("wind primary sun witness unavailable: {error}");
        scene.state.lock().unwrap().wind_witness.sun = Some(Box::new(Tracker {
            reason: Some("primary sun witness initialization failed"),
            initialization_error: Some(error),
            ..Default::default()
        }));
    }

    pub(crate) fn invalidate(&self) { self.epoch.fetch_add(1, Ordering::AcqRel); }

    pub(crate) fn begin(&self, scene: &RtScene, enc: &mut wgpu::CommandEncoder, size: [u32; 4],
        eye: [f32; 4], forward: [f32; 4], history: bool) -> Option<Ticket> {
        // Never leave the preceding frame's target armed, including a region,
        // no candidate, a retired owner, or a full staging ring.
        enc.clear_buffer(&self.buffer, 0, None);
        if scene.regional { return None; }
        let mut lock = scene.state.lock().unwrap();
        let st: &mut SceneState = &mut lock;
        let w = &mut st.wind_witness;
        let tracker = w.sun.as_mut()?;
        if !tracker.recorder.ptr_eq(&Arc::downgrade(&self.epoch)) { return None; }
        tracker.collect();
        tracker.reason = Some("missing or stale owner");
        let (frame, tlas, build) = (st.frame_seq, st.last_tlas_frame, st.stats.tlas_builds);
        if !st.tlas_live || frame == 0 { return None; }
        let Some(origin) = tracker.origin else {
            tracker.reason = Some("no presented frame for trace");
            return None;
        };
        let meta = w.submission.as_ref()?;
        let owner = eligible(meta, frame, tlas, build)?;
        if tracker.pending.len() >= PENDING_LIMIT {
            tracker.reason = Some("readback cap");
            tracker.skipped = tracker.skipped.saturating_add(1);
            return None;
        }
        tracker.reason = None;
        let serial = self.epoch.load(Ordering::Acquire);
        let header = [owner[0], owner[1], owner[2], owner[3], frame as u32, build as u32, serial as u32, eye[3] as u32];
        let upload = scene.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind shadow owner"), contents: bytemuck::cast_slice(&header), usage: wgpu::BufferUsages::COPY_SRC,
        });
        enc.copy_buffer_to_buffer(&upload, 0, &self.buffer, 0, 32);
        let details = json!({
            "submission_id":serial, "renderer_frame":frame, "tlas_frame":tlas, "tlas_build":build,
            "presented_frame":origin.frame,
            "revision":origin.revision.map(|(id, rev)|format!("{id:x}-{rev}")),
            "shadow_tick":header[7], "eye":&eye[..3], "forward":&forward[..3],
            "size_half_full":size, "shadow_history_available":history, "owner":meta,
        });
        Some(Ticket(Stamp { epoch: Arc::downgrade(&self.epoch), serial, frame, tlas, build, origin, header, size, meta: details }))
    }

    pub(crate) fn finish(&self, scene: &RtScene, enc: &mut wgpu::CommandEncoder, Ticket(stamp): Ticket) {
        let mut st = scene.state.lock().unwrap();
        let (frame, tlas, build, live) = (st.frame_seq, st.last_tlas_frame, st.stats.tlas_builds, st.tlas_live);
        let w = &mut st.wind_witness;
        let Some(t) = w.sun.as_mut() else { return; };
        if !live || !t.recorder.ptr_eq(&stamp.epoch)
            || !stamp.current(frame, tlas, build, t.origin, w.submission.as_ref())
            || t.pending.len() >= PENDING_LIMIT
        { return; }
        let read = scene.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wind primary sun readback"), size: BYTES, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        enc.copy_buffer_to_buffer(&self.buffer, 0, &read, 0, BYTES);
        let state = Arc::new(AtomicU8::new(0));
        let complete = state.clone();
        enc.map_buffer_on_submit(&read, wgpu::MapMode::Read, .., move |r| {
            complete.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        t.pending.push(Pending { stamp, state, read });
    }
}
pub(crate) struct Ticket(Stamp);

#[cfg(test)]
pub(crate) fn fixture_initialization_error(scene: &RtScene) -> Option<String> {
    scene.state.lock().unwrap().wind_witness.sun.as_ref()?.initialization_error.clone()
}

#[cfg(test)]
pub(crate) fn fixture_header(scene: &RtScene) -> [u32; 8] {
    let lock = scene.state.lock().unwrap();
    assert_eq!(lock.stats.leaf_instances, 1);
    let base = lock.leaf.as_ref().unwrap().models[&0].geo_base;
    // Fixture has one opaque stand-in followed by one two-triangle twin.
    [1, super::RT_DYN_BIT | super::RT_LEAF_BIT | base, 0, 2, 1, 1, 1, 1]
}

#[cfg(test)]
pub(crate) fn fixture_read(bytes: &[u8], h: &[u32; 8]) -> Value {
    decode(bytemuck::cast_slice(bytes), h, [2,1,4,2]).unwrap()
}

fn decode(w: &[u32], header: &[u32; 8], size: [u32; 4]) -> Option<Value> {
    if w.len() != WORDS || &w[..8] != header || w[3] == 0 { return None; }
    let [rays, lit, blocked, up] = [w[8], w[9], w[10], w[11]];
    if rays > size[0].checked_mul(size[1])? || lit.checked_add(blocked)? > rays || up > blocked
        || w[12..76].iter().map(|v| u64::from(*v)).sum::<u64>() != u64::from(blocked)
    { return None; }
    let mut examples = Vec::new();
    for e in w[76..].chunks_exact(24).take(blocked.min(8) as usize) {
        let (x, y) = (e[0], e[1]);
        if x >= size[2] || y >= size[3] || (x | y) & 1 != 0 || x / 2 >= size[0] || y / 2 >= size[1]
            || e[2] >= header[3] || e[3] != 0 || e[4..7] != header[..3] || e[7] != header[7]
            || w[12 + ((y * 8 / size[3]) * 8 + x * 8 / size[2]) as usize] == 0
        { return None; }
        let f: Vec<_> = e[8..].iter().copied().map(f32::from_bits).collect();
        let unit = |v: &[f32]| (v.iter().map(|x| x*x).sum::<f32>() - 1.).abs() < 0.002;
        if !f.iter().all(|v| v.is_finite()) || !unit(&f[4..7]) || !unit(&f[8..11])
            || f[3] < 0.15 || f[15] <= 0. || !(0. ..=1.).contains(&f[11])
        { return None; }
        examples.push(json!({
            "pixel":[x,y], "primitive":e[2], "visibility":f32::from_bits(e[3]),
            "instance_index":e[4], "instance_custom_data":e[5], "geometry_index":e[6],
            "world":&f[..3], "blocker_m":f[3], "normal":&f[4..7], "sun_cosine":f[7],
            "solar_ray":&f[8..11], "proxy":f[11], "origin":&f[12..15], "view_depth":f[15]
        }));
    }
    Some(json!({
        "rays":rays, "visible":lit, "owner_blocked":blocked, "owner_blocked_upward":up,
        "owner_bins_8x8":&w[12..76], "examples":examples,
        "scope":"One solar-disc ray at each eligible even pixel. Examples are unordered. No attribution after filtering."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_primary_sun_variants_with_local_structures() {
        crate::rt_scene::local::with(true, wind_primary_sun_variants);
        crate::rt_scene::refit::with(true, || crate::rt_scene::local::with(true, wind_primary_sun_variants));
    }

    #[test]
    fn wind_primary_sun_variants() {
        for high in [false, true] {
            let f = crate::look::ShaderFeatures {
                rt_shadows: true, rt_leaf_shadows: true, rt_wind_leaf_shadows: high,
                rt_contact: high, rt_map_hold: high, source_lighting: high,
                ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(f, || {
                use wgpu::naga;
                let s = specialize(&crate::rt_shadow::shader_source()).unwrap();
                let m = naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m).unwrap();
            });
        }
        crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, || {
            assert!(specialize(&crate::rt_shadow::shader_source()).is_none());
        });
        let l = wgpu::Limits { max_storage_buffers_per_shader_stage: 11, ..Default::default() };
        assert!(!supported(&l));
    }

    #[test]
    fn wind_primary_sun_rejects_reused_poses_and_stale_readbacks() {
        let mut target = json!({
            "coordinate_space":"sf", "tlas_frame":42, "tlas_build":11, "tlas_source":"presentation",
            "wind_compiled":true, "wind_source_bound":true,
            "twin":{"posed":true,"wind_blas_slot":0,"geometry_index":0,
                    "instance_index":7,"instance_custom_data":12582912,"geo_base":0,"indices":9}
        });
        let owner = eligible(&target,42,42,11).unwrap();
        assert!(eligible(&target,43,42,11).is_none());
        target["tlas_source"] = json!("prepare");
        assert!(eligible(&target,42,42,11).is_none());
        target["wind_compiled"] = json!(false);
        target["twin"]["posed"] = json!(false);
        target["wind_source_bound"] = json!(false);
        target["twin"]["wind_blas_slot"] = Value::Null;
        assert_eq!(eligible(&target,43,42,11), Some(owner));
        let epoch = Arc::new(AtomicU64::new(1));
        let header = [owner[0], owner[1], owner[2], owner[3], 43, 11, 1, 8];
        let size = [2, 1, 4, 2];
        let origin = PresentedFrame { frame: 123, revision: Some((0xab, 5)) };
        let s = Stamp { epoch:Arc::downgrade(&epoch), serial:1, frame:43, tlas:42, build:11,
            origin, header, size, meta:json!({"owner":target.clone()}) };
        assert!(s.current(43,42,11,Some(origin),Some(&target)));
        assert!(!s.current(44,42,11,Some(origin),Some(&target)));
        assert!(!s.current(43,42,12,Some(origin),Some(&target)));
        assert!(!s.current(43,42,11,None,Some(&target)));
        assert!(!s.current(43,42,11,Some(origin),None));
        for changed in [
            PresentedFrame { frame: 124, ..origin },
            PresentedFrame { revision: Some((0xab, 6)), ..origin },
            PresentedFrame { revision: Some((0xcd, 5)), ..origin },
            PresentedFrame { revision: None, ..origin },
        ] {
            assert!(!s.current(43,42,11,Some(changed),Some(&target)));
        }
        // Identical scene/frame stamps cannot attest a different TLAS owner.
        let mut wrong = target.clone();
        wrong["twin"]["instance_index"] = json!(8);
        assert!(!s.current(43,42,11,Some(origin),Some(&wrong)));
        epoch.fetch_add(1, Ordering::AcqRel);
        assert!(!s.current(43,42,11,Some(origin),Some(&target)));
        drop(epoch);
        assert!(!s.active());
        let mut data = [0u32; WORDS];
        data[..8].copy_from_slice(&header);
        data[8] = 2;
        data[9] = 2;
        assert_eq!(decode(&data,&header,size).unwrap()["owner_blocked"], 0);
        data[9] = 1;
        data[10] = 1;
        data[12] = 1;
        let e = &mut data[76..];
        e[4..7].copy_from_slice(&owner[..3]);
        e[7] = 8;
        for k in [11, 13, 17, 23] { e[k] = 1f32.to_bits(); }
        assert!(decode(&data,&header,size).is_some());
        data[80] += 1;
        assert!(decode(&data,&header,size).is_none());
        data[80] -= 1;
        data[6] += 1;
        assert!(decode(&data,&header,size).is_none());
    }
}
