//! Read the same resolved mask copied into mip one. Diagnostic play only.
//! Each byte represents the union of eight sky directions at one receiver
//! height, so overlapping actors never multiply a blocked sector.
use super::{MASK_BYTES, SIDE};
use crate::{bounds::Feedback, cluster_draw::PresentedFrame};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy)]
struct Source {
    origin: PresentedFrame,
    start: [f32; 2],
    agents: u32,
}

pub(super) struct Survey {
    reads: Feedback<Source>,
    start: Option<[f32; 2]>,
    last: Option<PresentedFrame>,
    ready: Option<(u64, Value)>,
}

impl Survey {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            reads: Feedback::new(device, MASK_BYTES),
            start: None,
            last: None,
            ready: None,
        }
    }

    pub(super) fn position(&mut self, start: [f32; 2]) {
        self.start = Some(start);
    }

    pub(super) fn retire(&mut self) {
        self.start = None;
        self.last = None;
        self.ready = None;
        self.reads.discard_through(u64::MAX);
    }

    pub(super) fn record(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        mask: &wgpu::Buffer,
        origin: PresentedFrame,
        agents: u32,
    ) {
        let Some(start) = self.start.take() else {
            self.retire();
            return;
        };
        // Reject late completions across an edit, host switch, stopped
        // overlay or regional excursion, even if the feed itself survived.
        if let Some(last) = self.last
            && (last.revision != origin.revision || last.frame.checked_add(1) != Some(origin.frame))
        {
            self.retire();
            if last == origin {
                return;
            }
        }
        self.last = Some(origin);
        self.collect();
        self.reads.stamp(queue, origin.frame);
        self.reads.record(
            enc,
            origin.frame,
            &[(mask, MASK_BYTES, 0)],
            Source {
                origin,
                start,
                agents,
            },
        );
    }

    fn collect(&mut self) {
        let ready = &mut self.ready;
        self.reads.collect(
            |s| s.origin.frame,
            |source, words| {
                let frame = source.origin.frame;
                if ready.as_ref().is_none_or(|(previous, _)| frame > *previous) {
                    *ready = coverage(source, words).map(|v| (frame, v));
                }
            },
        );
    }

    pub(super) fn report(&mut self) -> Option<Value> {
        self.collect();
        let (frame, result) = self.ready.as_ref()?;
        let mut result = result.clone();
        result["age_frames"] = self.last?.frame.checked_sub(*frame)?.into();
        Some(result)
    }
}

fn coverage(s: Source, words: &[u32]) -> Option<Value> {
    if words.len() != (SIDE * SIDE) as usize || s.agents == 0 {
        return None;
    }
    let mut receivers = [0u32; 4];
    let mut sectors = [0u32; 4];
    for &word in words {
        for (layer, raw) in word.to_le_bytes().into_iter().enumerate() {
            // resolve packs count/8 into positive SNORM8. Reverse that
            // quantization and reject bytes outside the possible bins.
            let encoded = u32::from(raw) * 8;
            let count = (encoded + 63) / 127;
            if count > 8 || encoded.abs_diff(count * 127) > 4 {
                return None;
            }
            receivers[layer] += u32::from(count != 0);
            sectors[layer] += count;
        }
    }
    let digest: String = Sha256::digest(bytemuck::cast_slice::<u32, u8>(words))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Some(json!({
        "source_frame":s.origin.frame,
        "source_revision":s.origin.revision.map(|(host, version)| format!("{host:x}-{version}")),
        "agent_instances":s.agents, "window_xz_m":s.start, "side":SIDE,
        "blocked_cells":words.iter().filter(|&&w| w != 0).count(),
        "blocked_receivers_by_height":receivers, "blocked_sectors_by_height":sectors,
        "blocked_sectors":sectors.iter().sum::<u32>(), "resolved_sha256":digest,
        "readback_bytes":(MASK_BYTES + 16) * crate::bounds::FEEDBACK_SLOTS as u64 + 16,
        "scope":"Resolved vehicle sky mask. Eight sectors per metre cell at 0.5, 1.5, 2.5 and 3.5 m above terrain. Counts precede texture filtering and camera shading."
    }))
}

#[test]
fn lumen_software_vehicle_coverage_decodes_resolved_sectors_and_rejects_corrupt_masks() {
    let source = Source {
        origin: PresentedFrame {
            frame: 9,
            revision: Some((0xab, 3)),
        },
        start: [-16., 16.],
        agents: 2,
    };
    let mut words = vec![0u32; (SIDE * SIDE) as usize];
    assert_eq!(coverage(source, &words).unwrap()["blocked_sectors"], 0);
    words[0] = u32::from_le_bytes([0, 16, 32, 48]);
    words[1] = u32::from_le_bytes([64, 79, 95, 111]);
    words[2] = u32::from_le_bytes([127, 0, 0, 0]);
    let result = coverage(source, &words).unwrap();
    assert_eq!(result["source_revision"], "ab-3");
    assert_eq!(result["blocked_sectors"], 36);
    assert_eq!(result["blocked_receivers_by_height"], json!([2, 2, 2, 2]));
    assert_eq!(result["blocked_sectors_by_height"], json!([12, 6, 8, 10]));
    assert_eq!(result["blocked_cells"], 3);
    words[2] = 63; // either round direction for 63.5
    assert_eq!(coverage(source, &words).unwrap()["blocked_sectors"], 32);
    words[2] = 128;
    assert!(coverage(source, &words).is_none());
    words[2] = 7;
    assert!(coverage(source, &words).is_none());
    assert!(coverage(source, &words[1..]).is_none());
}
