//! Calibration-only copies of binding 21. Retain source data and the
//! installed table, zero just the private counters, and issue the original
//! and candidate draw lists at the same camera. The real draw uses the
//! unchanged global binding a third time, after both calibration passes.
use super::{Lane, Snapshot, split};
use crate::{
    Renderer,
    virtual_texture as vt,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

const LANES: usize = 7;

pub(super) struct Attribution {
    groups: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    staging: wgpu::Buffer,
    state: Arc<AtomicU8>,
    pub(super) first: Option<(Vec<Lane>, Option<Snapshot>)>,
}
impl Attribution {
    pub(super) fn new(r: &Renderer, enc: &mut wgpu::CommandEncoder) -> Option<Self> {
        let (source, _) = r.cc0.table_buffers()?;
        if source.size() < vt::layout().bytes() || source.size() % 4 != 0 {
            return None;
        }
        let device = &r.look.device;
        let front = r.probe.front().0;
        let groups = (0..LANES)
            .map(|_| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("private-vt-camera-materials"),
                    size: source.size(),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                enc.copy_buffer_to_buffer(source, 0, &buffer, 0, source.size());
                enc.clear_buffer(&buffer, 0, Some(vt::layout().feedback()));
                let bindings =
                    r.camera_material_bindings(device, &r.object_buf, &r.facade, Some(&buffer));
                (buffer, bindings[front].clone())
            })
            .collect();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("private-vt-class-demand"),
            size: vt::layout().bytes() * 2 * LANES as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            groups,
            staging,
            state: Arc::new(AtomicU8::new(0)),
            first: None,
        })
    }
    pub(super) fn group(&self, counter: u64) -> &wgpu::BindGroup {
        &self.groups[split::lane(counter / 4) as usize].1
    }
    pub(super) fn collect(&self, enc: &mut wgpu::CommandEncoder) {
        let second = self.first.is_some();
        for (i, (buffer, _)) in self.groups.iter().enumerate() {
            let slot = i + if second { LANES } else { 0 };
            enc.copy_buffer_to_buffer(buffer, 0, &self.staging, slot as u64 * vt::layout().bytes(), vt::layout().bytes());
            if !second {
                enc.clear_buffer(buffer, 0, Some(vt::layout().feedback()));
            }
        }
        if second {
            let state = self.state.clone();
            enc.map_buffer_on_submit(&self.staging, wgpu::MapMode::Read, .., move |result| {
                state.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
            });
        }
    }
    pub(super) fn report(
        &self,
        before: &[u8],
        real: &[u8],
        trial: Option<super::writer_cost::Trial>,
    ) -> Option<Value> {
        if self.state.load(Ordering::Acquire) != 1 {
            return None;
        }
        let mapped = self.staging.slice(..).get_mapped_range().ok()?;
        let report = compare(&mapped, before, real)?;
        Some(match trial {
            Some(t) => super::writer_cost::compare(t, &mapped, before, real, report),
            None => report,
        })
    }
}

// Compare every counter, including the miss and reserved words. Table
// padding is part of the immutable comparison. No wraparound is allowed.
fn compare(mapped: &[u8], before: &[u8], real: &[u8]) -> Option<Value> {
    let n = vt::layout().bytes() as usize;
    let c = vt::layout().feedback() as usize;
    if mapped.len() != 2 * LANES * n || before.len() != n || real.len() != n {
        return None;
    }
    let word = |bytes: &[u8], i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let mut table_ok = before[c..] == real[c..];
    let mut exact = true;
    let mut rows = Vec::new();
    let mut mismatched_sums = 0;
    let mut sums = [[0u64; 2]; LANES];
    let mut missing = [[0u64; 2]; LANES];
    let mut misses_ok = true;
    let sha256 = mapped
        .chunks_exact(n)
        .map(|d| {
            Sha256::digest(d)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        })
        .collect::<Vec<_>>();
    for k in 0..2 * LANES {
        table_ok &= mapped[k * n + c..(k + 1) * n] == before[c..];
    }
    for i in (0..c).step_by(4) {
        let mut aggregate = [u64::from(word(before, i)); 2];
        for lane in 0..LANES {
            let pair = [
                word(mapped, lane * n + i),
                word(mapped, (lane + LANES) * n + i),
            ];
            exact &= pair[0] == pair[1];
            if pair != [0, 0] {
                rows.push([lane as u32, (i / 4) as u32, pair[0], pair[1]]);
            }
            for arm in 0..2 {
                aggregate[arm] += u64::from(pair[arm]);
                if i < c - 8 {
                    sums[lane][arm] += u64::from(pair[arm]);
                    if word(before, c + i) == 0 {
                        missing[lane][arm] += u64::from(pair[arm]);
                    }
                } else if i == c - 8 {
                    misses_ok &= missing[lane][arm] == u64::from(pair[arm]);
                } else {
                    misses_ok &= pair[arm] == 0;
                }
            }
        }
        if aggregate != [u64::from(word(real, i)); 2] {
            mismatched_sums += 1;
        }
    }
    Some(
        json!({"table_ok":table_ok,"same_classes":exact,"mismatched_sums":mismatched_sums,"sums":sums,
        "misses_ok":misses_ok,"missing":missing,"sha256":sha256,
        "equal":table_ok && exact && mismatched_sums==0 && misses_ok,
        "columns":["lane","word","original","partial"],"rows":rows}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_texture::{BYTES, FEEDBACK_BYTES};

    fn set(bytes: &mut [u8], i: usize, n: u32) {
        bytes[i..i + 4].copy_from_slice(&n.to_le_bytes());
    }

    #[test]
    fn cost_pair_requires_unchanged_global_and_only_the_selected_private_difference() {
        use super::super::writer_cost;
        let n = BYTES as usize;
        let c = FEEDBACK_BYTES as usize;
        let mut before = vec![0; n];
        set(&mut before, 0, 7);
        let mut real = before.clone();
        set(&mut real, 0, 12);
        set(&mut real, 4, 6);
        set(&mut real, c - 8, 11);
        for reference in 0..2 {
            let t = writer_cost::Trial {
                omit: 2,
                reference,
                copy: false,
            };
            let mut data = vec![0; 2 * LANES * n];
            let offset = |arm: usize, lane: usize| (LANES * arm + lane) * n;
            for arm in 0..2 {
                // General and near-general share one page. Unsplit street-near
                // owns a different page and must survive both draws.
                for (lane, id, count) in [(0, 0, 2), (1, 0, 3), (3, 1, 6)] {
                    if lane == 1 && arm != reference {
                        continue;
                    }
                    set(&mut data, offset(arm, lane) + id * 4, count);
                    set(&mut data, offset(arm, lane) + c - 8, count);
                }
            }
            let verify = |raw: &[u8], global: &[u8]| {
                let strict = compare(raw, &before, global).unwrap();
                writer_cost::compare(t, raw, &before, global, strict)
            };
            let valid = verify(&data, &real);
            assert_eq!(valid["equal"], false);
            assert_eq!(valid["selection_matches"], true);
            let mut dropped = real.clone();
            set(&mut dropped, 0, 9);
            set(&mut dropped, c - 8, 8);
            assert_eq!(verify(&data, &dropped)["selection_matches"], false);
            let contrast = 1 - reference;
            for off in [
                offset(contrast, 1),
                offset(contrast, 3) + 4,
                offset(contrast, 0) + c - 8,
                offset(reference, 2) + c - 4,
                n - 1,
            ] {
                data[off] ^= 1;
                assert_eq!(verify(&data, &real)["selection_matches"], false);
                data[off] ^= 1;
            }
            // Correct totals and misses cannot conceal a changed private page.
            set(&mut data, offset(contrast, 0), 0);
            set(&mut data, offset(contrast, 0) + 4, 2);
            assert_eq!(verify(&data, &real)["selection_matches"], false);
        }
    }

    #[test]
    fn attribution_rejects_redistribution_even_when_shared_counts_match() {
        let n = BYTES as usize;
        let c = FEEDBACK_BYTES as usize;
        let mut before = vec![0; n];
        set(&mut before, 0, 7);
        let mut real = before.clone();
        set(&mut real, 0, 12);
        set(&mut real, c - 8, 5);
        let mut data = vec![0; 2 * LANES * n];
        for (k, count) in [(0, 2), (1, 3), (LANES, 2), (LANES + 1, 3)] {
            set(&mut data, k * n, count);
            set(&mut data, k * n + c - 8, count);
        }
        let result = compare(&data, &before, &real).unwrap();
        assert_eq!(result["equal"], true);
        assert_eq!(result["sha256"].as_array().unwrap().len(), 14);
        for (k, count) in [(LANES, 3), (LANES + 1, 2)] {
            set(&mut data, k * n, count);
            set(&mut data, k * n + c - 8, count);
        }
        let result = compare(&data, &before, &real).unwrap();
        assert_eq!(result["mismatched_sums"], 0);
        assert_eq!(result["same_classes"], false);
        assert_eq!(result["equal"], false);
    }

    #[test]
    fn attribution_checks_each_miss_reserved_word_table_padding_length_and_overflow() {
        let n = BYTES as usize;
        let c = FEEDBACK_BYTES as usize;
        let mut before = vec![0; n];
        let mut real = vec![0; n];
        let mut data = vec![0; 2 * LANES * n];
        assert!(compare(&data[1..], &before, &real).is_none());
        for i in [c - 8, c - 4, c, n - 1] {
            for k in [0, LANES] {
                data[k * n + i] = 1;
            }
            real[i] = 1;
            let result = compare(&data, &before, &real).unwrap();
            assert_eq!(result["equal"], false);
            assert_eq!(result[if i < c { "misses_ok" } else { "table_ok" }], false);
            real[i] = 0;
            for k in [0, LANES] {
                data[k * n + i] = 0;
            }
        }
        set(&mut before, 0, u32::MAX);
        set(&mut real, c - 8, 1);
        for k in [0, LANES] {
            set(&mut data, k * n, 1);
            set(&mut data, k * n + c - 8, 1);
        }
        let result = compare(&data, &before, &real).unwrap();
        assert_eq!(result["mismatched_sums"], 1);
        assert_eq!(result["equal"], false);
    }
}
