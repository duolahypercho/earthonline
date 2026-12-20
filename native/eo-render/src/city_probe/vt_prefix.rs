use super::Mode;
use crate::{
    Renderer,
    virtual_texture as vt,
};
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
    active: bool,
    stride: u64,
}

impl Samples {
    pub(super) fn begin(r: &Renderer, enc: &mut wgpu::CommandEncoder, mode: Mode) -> Option<Self> {
        let mut eligibility = r.cc0.virtual_report();
        let active = matches!(mode, Mode::VtSplit | Mode::VtPartial | Mode::VtWriterCost);
        let restore = active || mode == Mode::VtNull;
        if r.cc0.is_on() != active
            || (r.cc0.run_bits() != 0) != active
            || eligibility["requested"].as_bool() != Some(true)
            || eligibility["compiled"].as_bool() != Some(true)
            || eligibility["active"].as_bool() != Some(active)
            || (!active
                && [
                    "views_read",
                    "samples",
                    "hits",
                    "misses",
                    "pending",
                    "pressure",
                    "resident_fine",
                ]
                .iter()
                .any(|key| eligibility["cache"][*key].as_u64() != Some(0)))
        {
            return None;
        }
        let (source, _) = r.cc0.table_buffers()?;
        if active {
            let vt = r.cc0.active_vt()?;
            if &vt.buffer != source || !vt.ready() {
                return None;
            }
            eligibility["pack_keys"] = json!(vt.probe_keys());
        }
        // The active experiment captures the complete page table as well
        // as the counter prefix. Also verify the rollback before production.
        let stride = if active { vt::layout().bytes() } else { vt::layout().feedback() };
        let total = stride.checked_mul(if active { 4 } else { 3 })?;
        if vt::layout().feedback() < 8
            || vt::layout().feedback() % 4 != 0
            || source.size() < stride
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
        enc.copy_buffer_to_buffer(source, 0, &staging, 0, stride);
        // The null and active comparisons intentionally write real counters.
        // Keep a private GPU copy for exact rollback before production.
        let backup = restore.then(|| {
            let b = r.look.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("city-probe-vt-rollback"),
                size: vt::layout().feedback(),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(source, 0, &b, 0, vt::layout().feedback());
            b
        });
        Some(Self {
            source: source.clone(),
            backup,
            staging,
            state: Arc::new(AtomicU8::new(0)),
            eligibility,
            active,
            stride,
        })
    }

    pub(super) fn end_probe(&self, enc: &mut wgpu::CommandEncoder) {
        if self
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.state.store(5, Ordering::Release);
        }
        enc.copy_buffer_to_buffer(&self.source, 0, &self.staging, self.stride, self.stride);
        if let Some(backup) = &self.backup {
            enc.copy_buffer_to_buffer(backup, 0, &self.source, 0, vt::layout().feedback());
            if self.active {
                enc.copy_buffer_to_buffer(
                    &self.source,
                    0,
                    &self.staging,
                    2 * self.stride,
                    self.stride,
                );
            }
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
            (if self.active { 3 } else { 2 }) * self.stride,
            self.stride,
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

    pub(super) fn report(
        &self,
        private: Option<&super::attribution::Attribution>,
        trial: Option<super::writer_cost::Trial>,
    ) -> Value {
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
        if self.active {
            let n = self.stride as usize;
            if view.len() != 4 * n {
                return fail("length_failed");
            }
            let restored = self.backup.is_some() && view[..n] == view[2 * n..3 * n];
            if let Some(private) = private {
                let before = &view[..n];
                let real = &view[3 * n..];
                let Some(attribution) = private.report(before, real, trial) else {
                    return fail("missing_private_readback");
                };
                // Private material copies must not touch the real counters.
                // Validate the actual production histogram independently and
                // report class totals separately from shared-binding trials.
                let pristine = before == &view[n..2 * n];
                let Some(production) = super::demand::report(before, real, real) else {
                    return fail("invalid_production");
                };
                if trial.is_some() {
                    let valid = pristine
                        && restored
                        && production["equal"] == true
                        && attribution["selection_matches"] == true;
                    return json!({"state":if valid {"writer_contrast"} else {"invalid_contrast"},
                        "eligibility":self.eligibility, "pristine":pristine, "restored":restored,
                        "prefix_bytes":vt::layout().feedback(), "stride":self.stride,
                        "attribution":attribution, "production":production});
                }
                let valid = restored
                    && pristine
                    && attribution["equal"] == true
                    && production["equal"] == true;
                return json!({"state":if valid{"isolated"}else{"attribution_mismatch"},
                    "eligibility":self.eligibility,"restored":restored,"pristine":pristine,
                    "prefix_bytes":vt::layout().feedback(),"stride":self.stride,"production_only":production,"attribution":attribution});
            }
            let Some(demand) = super::demand::report(&view[..n], &view[n..2 * n], &view[3 * n..])
            else {
                return fail("invalid_demand");
            };
            let equal = view[n..2 * n] == view[3 * n..] && demand["equal"].as_bool() == Some(true);
            return json!({"eligibility":self.eligibility,"restored":restored,"equal":equal,
                "prefix_bytes":vt::layout().feedback(),"stride":self.stride,"demand":demand,
                "state": if restored && equal {"paired"} else {"feedback_mismatch"}});
        }
        let n = vt::layout().feedback() as usize;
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
