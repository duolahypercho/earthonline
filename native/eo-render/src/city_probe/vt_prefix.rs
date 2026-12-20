use crate::{Renderer, virtual_texture::FEEDBACK_BYTES};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

pub(super) struct Samples {
    source: wgpu::Buffer,
    staging: wgpu::Buffer,
    backup: Option<wgpu::Buffer>,
    state: Arc<AtomicU8>,
    eligibility: Value,
}

impl Samples {
    pub(super) fn begin(
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        restore: bool,
    ) -> Option<Self> {
        let eligibility = r.cc0.virtual_report();
        if r.cc0.is_on()
            || r.cc0.run_bits() != 0
            || eligibility["requested"].as_bool() != Some(true)
            || eligibility["compiled"].as_bool() != Some(true)
            || eligibility["active"].as_bool() != Some(false)
            || [
                "views_read",
                "samples",
                "hits",
                "misses",
                "pending",
                "pressure",
                "resident_fine",
            ]
            .iter()
            .any(|key| eligibility["cache"][*key].as_u64() != Some(0))
        {
            return None;
        }
        let (source, _) = r.cc0.table_buffers()?;
        let total = FEEDBACK_BYTES.checked_mul(3)?;
        if FEEDBACK_BYTES < 8
            || FEEDBACK_BYTES % 4 != 0
            || source.size() < FEEDBACK_BYTES
            || !source.usage().contains(wgpu::BufferUsages::COPY_SRC)
            || (restore && !source.usage().contains(wgpu::BufferUsages::COPY_DST))
            || total > r.look.device.limits().max_buffer_size
        {
            return None;
        }
        let staging = r.look.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("city-probe-vt-feedback"),
            size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(source, 0, &staging, 0, FEEDBACK_BYTES);
        // The null control is intentionally the real writable pipeline.
        // Keep a private GPU copy for exact rollback before production.
        let backup = restore.then(|| {
            let b = r.look.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("city-probe-vt-rollback"),
                size: FEEDBACK_BYTES,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(source, 0, &b, 0, FEEDBACK_BYTES);
            b
        });
        Some(Self {
            source: source.clone(),
            backup,
            staging,
            state: Arc::new(AtomicU8::new(0)),
            eligibility,
        })
    }

    pub(super) fn end_probe(&self, enc: &mut wgpu::CommandEncoder) {
        if self
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.state.store(5, Ordering::Release);
            return;
        }
        enc.copy_buffer_to_buffer(
            &self.source,
            0,
            &self.staging,
            FEEDBACK_BYTES,
            FEEDBACK_BYTES,
        );
        if let Some(backup) = &self.backup {
            enc.copy_buffer_to_buffer(backup, 0, &self.source, 0, FEEDBACK_BYTES);
        }
    }

    pub(super) fn end_real(&self, enc: &mut wgpu::CommandEncoder) {
        if self
            .state
            .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.state.store(5, Ordering::Release);
            return;
        }
        enc.copy_buffer_to_buffer(
            &self.source,
            0,
            &self.staging,
            2 * FEEDBACK_BYTES,
            FEEDBACK_BYTES,
        );
        let state = self.state.clone();
        enc.map_buffer_on_submit(&self.staging, wgpu::MapMode::Read, .., move |result| {
            let _ = state.compare_exchange(
                2,
                if result.is_ok() { 3 } else { 4 },
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        });
    }

    pub(super) fn report(&self) -> Value {
        let failure = match self.state.load(Ordering::Acquire) {
            0 => Some("missing_probe_end"),
            1 => Some("missing_real_end"),
            2 => Some("pending_at_poll"),
            3 => None,
            4 => Some("map_failed"),
            _ => Some("out_of_order"),
        };
        let fail = |state| json!({"state":state, "eligibility":self.eligibility});
        if let Some(state) = failure {
            return fail(state);
        }
        let Ok(view) = self.staging.slice(..).get_mapped_range() else {
            return fail("range_failed");
        };
        let n = FEEDBACK_BYTES as usize;
        if view.len() != 3 * n {
            return fail("length_failed");
        }
        let before = &view[..n];
        let after_probe = &view[n..2 * n];
        let after_real = &view[2 * n..];
        let equal = before == after_probe && after_probe == after_real;
        let all_zero = view.iter().all(|&b| b == 0);
        let describe = |bytes: &[u8]| {
            let mut words = bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
            let samples = words.by_ref().take(n / 4 - 2).map(u64::from).sum::<u64>();
            // Last two words are the miss counter and the reserved outside counter.
            json!({"samples":samples, "misses":words.next(), "outside":words.next()})
        };
        json!({
            "state":if equal && all_zero {"ok"} else {"feedback_detected"},
            "eligibility":self.eligibility, "prefix_bytes":n,"restored":self.backup.is_some(),
            "all_zero":all_zero, "equal":equal,
            "before":describe(before), "after_probe":describe(after_probe), "after_real":describe(after_real),
        })
    }
}
