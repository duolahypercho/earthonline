//! Optional --shots evidence for the compact VT route. Counts page requests
//! committed by the normal fragment shaders. Alpha and fade rejects are
//! excluded. A late depth test or a later surface can still hide a sample.
use crate::{Renderer, virtual_texture as vt};
use serde_json::{Value, json};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU8, Ordering},
};

pub(super) const BYTES: u64 = 8;

// The page table ends two words before the vec4-aligned material rows.
// Use only those words. Leave the miss and out-of-range sentinels intact.
fn offset(layout: vt::Layout) -> Option<u64> {
    let end = layout.feedback().checked_add(4 * layout.count() as u64)?;
    (end.checked_add(BYTES)? == layout.bytes()).then_some(end)
}

pub(super) fn enabled() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    super::coverage_enabled()
        && *REQUESTED.get_or_init(|| std::env::var("EO_LAB_VT_INSTANCES").as_deref() == Ok("1"))
        && vt::shared_city()
        && offset(vt::layout()).is_some()
}

#[derive(Clone, Copy)]
pub(crate) enum Receiver {
    Props,
    Agents,
}

impl Receiver {
    pub(crate) fn shader(self) -> String {
        let source = vt::specialization::instance_shader();
        if enabled() {
            self.instrument(source)
        } else {
            source
        }
    }

    pub(crate) fn instrument(self, source: String) -> String {
        assert!(offset(vt::layout()).is_some());
        const ROWS: &str = "    entries: array<vec4f>,";
        const COMMIT: &str = "fn vt_commit() {";
        assert_eq!(source.matches(ROWS).count(), 1);
        assert_eq!(source.matches(COMMIT).count(), 1);
        let index = match self {
            Self::Props => 0,
            Self::Agents => 1,
        };
        let with_counters = source.replacen(
            ROWS,
            &format!("    instance_votes: array<atomic<u32>, 2>,\n{ROWS}"),
            1,
        );
        // Fail closed above 31 bits. Any wrapping increment must issue a
        // MAX afterwards, including an increment of the MAX sentinel itself.
        let commit = format!(
            r#"{COMMIT}
    if (vt_request_count > 0u) {{
        let prev = atomicAdd(&vt_materials.instance_votes[{index}], vt_request_count);
        if (prev >= 0x80000000u) {{
            atomicMax(&vt_materials.instance_votes[{index}], 0xffffffffu);
        }}
    }}"#
        );
        with_counters.replacen(COMMIT, &commit, 1)
    }
}

pub(crate) struct Sample {
    source: wgpu::Buffer,
    offset: u64,
    frame: u64,
}

pub(super) struct Readback {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

pub(crate) fn begin(r: &Renderer, enc: &mut wgpu::CommandEncoder) -> Option<Sample> {
    let pending = r.city_probe.as_ref()?;
    if !enabled() {
        return None;
    }
    let frame = pending
        .lock()
        .unwrap()
        .as_ref()
        .filter(|f| f.set.is_none() && f.mode == super::Mode::Coverage)?
        .id;
    let source = &r.cc0.active_vt().filter(|gpu| gpu.ready())?.buffer;
    let offset = offset(vt::layout())?;
    if source.size() < vt::layout().bytes() + 16
        || !source
            .usage()
            .contains(wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST)
    {
        return None;
    }
    // Clear inside this command stream. Earlier warmup draws may have
    // shared the submission, so a queue write before submit would be stale.
    enc.clear_buffer(source, offset, Some(BYTES));
    Some(Sample {
        source: source.clone(),
        offset,
        frame,
    })
}

impl Sample {
    pub(crate) fn finish(self, r: &Renderer, enc: &mut wgpu::CommandEncoder) {
        let Some(pending) = &r.city_probe else { return };
        let mut locked = pending.lock().unwrap();
        let Some(f) = locked
            .as_mut()
            .filter(|f| f.set.is_none() && f.id == self.frame)
        else {
            return;
        };
        // More than one encode in this draw cannot prove a single camera.
        if let Some(old) = &mut f.instance_votes {
            old.state = Arc::new(AtomicU8::new(3));
            return;
        }
        if !r
            .cc0
            .active_vt()
            .is_some_and(|gpu| gpu.buffer == self.source && gpu.ready())
        {
            return;
        }
        let buffer = r.look.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("saved draw VT instance votes"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&self.source, self.offset, &buffer, 0, BYTES);
        let state = Arc::new(AtomicU8::new(0));
        let status = state.clone();
        enc.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            status.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        f.instance_votes = Some(Readback { buffer, state });
    }
}

fn decode(props: u32, agents: u32) -> Value {
    if (props | agents) >= 0x8000_0000 {
        return json!({"state":"overflow"});
    }
    json!({
        "state":"ok", "props":props, "agents":agents,
        "scope":"Committed VT page votes in the saved draw before previews. Late depth rejection and overdraw are possible."
    })
}

impl Readback {
    pub(super) fn report(&self) -> Value {
        match self.state.load(Ordering::Acquire) {
            1 => {}
            0 => return json!({"state":"pending"}),
            3 => return json!({"state":"multiple_encodes"}),
            _ => return json!({"state":"map_failed"}),
        }
        let Ok(raw) = self.buffer.slice(..).get_mapped_range() else {
            return json!({"state":"range_failed"});
        };
        decode(
            u32::from_le_bytes(raw[..4].try_into().unwrap()),
            u32::from_le_bytes(raw[4..].try_into().unwrap()),
        )
    }
}

#[test]
fn shared_city_vt_vote_decode_rejects_out_of_domain_counts() {
    assert_eq!(decode(0, 8)["props"], 0);
    assert_eq!(decode(12, 8)["agents"], 8);
    for (props, agents) in [(u32::MAX, 0), (9, 0x8000_0000)] {
        let receipt = decode(props, agents);
        assert_eq!(receipt["state"], "overflow");
        assert!(receipt.get("props").is_none() && receipt.get("agents").is_none());
    }
}
