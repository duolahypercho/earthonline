//! Slot masks from a single completed GPU submission. A candidate identifies
//! a nonempty command, not which fragment won the depth or alpha test.
use super::{Receipt, residency};
use serde_json::{Value, json};

impl Receipt {
    pub(super) fn caster_classes(&self, overflow: u32) -> Value {
        let mut mapped = 0u32;
        let mut redraw = 0u32;
        for (slot, cell) in self.ticket.cells.iter().enumerate() {
            if cell.is_some() {
                mapped |= 1 << slot;
                if self.ticket.written[slot] != 0 {
                    redraw |= 1 << slot;
                }
            }
        }
        let slots = |candidates: u32| json!({
            "candidates": candidates,
            "accepted": candidates & !overflow,
            "rejected": candidates & overflow,
        });
        let [near, far, reduced, single] = self.source_classes[0].to_le_bytes();
        let [opaque, cutout, evaluated, cutout_input] = self.source_classes[1].to_le_bytes();
        let measured = u32::from(evaluated) & mapped;
        let spans: &[f32] = if self.ticket.clip { &residency::CLIP_SPANS } else { &residency::SPANS };
        json!({
            "scope": "Slot masks for nonempty caster commands. Rejected slots fall through to coarser levels or cascades. Alpha and depth test outcomes are not classified.",
            "slot_cells": self.ticket.cells, "eye": self.ticket.eye, "axes": self.ticket.axes,
            "origin": &self.ticket.origin[..spans.len()], "span_m": spans,
            "static_redraw_mask": redraw,
            "static": {
                "terrain": slots(self.terrain & redraw),
                "lod_near": slots(u32::from(near) & redraw),
                "lod_far": slots(u32::from(far) & redraw),
                "lod_reduced": slots(u32::from(reduced) & redraw),
                "single_range": slots(u32::from(single) & redraw),
            },
            // Without page-specific lists, C0 remains authoritative but
            // we cannot attribute its prop classes to individual pages.
            "prop_evaluated_mask": measured,
            "indexed_props": (measured != 0).then(|| json!({
                "c0_cutout_input": u32::from(cutout_input) & measured,
                "opaque": slots(u32::from(opaque) & measured),
                "cutout": slots(u32::from(cutout) & measured),
            })),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ALL_CELLS, BIN_BYTES, REQUEST_WORDS, SLOTS, State, Ticket, residency};

    #[test]
    fn vsm_caster_classes_follow_completed_pages_across_overflow_and_slot_reuse() {
        let mut state = State::default();
        state.frame = 12;
        let mut ticket = Ticket {
            frame: 11,
            origin: [[3, 1]; residency::LEVELS],
            eye: [1., 2., 3.],
            axes: [[1., 0., 0.], [0., 1., 0.]],
            cells: [None; SLOTS],
            clip: true,
            written: [0; SLOTS],
        };
        ticket.cells[0] = Some(36);
        ticket.cells[3] = Some((ALL_CELLS - 1) as u16);
        ticket.cells[7] = Some(42); // static depth kept, posed props redrawn
        ticket.written[0] = 11;
        ticket.written[3] = 11;
        let mut data = [0; REQUEST_WORDS + BIN_BYTES as usize / 4];
        let bins = &mut data[REQUEST_WORDS..];
        bins[0] = 512;
        bins[3] = 513;
        bins[SLOTS] = 0x3f80_0008;
        bins[SLOTS + 1] = 8;
        bins[SLOTS + 2] = u32::from_le_bytes([9, 8, 1, 0]);
        bins[SLOTS + 3] = u32::from_le_bytes([1, 0x88, 0x89, 0x89]);
        state.receive(ticket, &data);
        let report = state.hints().unwrap().caster_classes(state.overflow);
        assert_eq!(report["slot_cells"][3], ALL_CELLS - 1);
        assert_eq!(report["static_redraw_mask"], 9);
        assert_eq!(report["static"]["terrain"]["rejected"], 8);
        assert_eq!(report["static"]["lod_near"]["accepted"], 1);
        assert_eq!(report["static"]["lod_far"]["accepted"], 0);
        assert_eq!(report["static"]["lod_reduced"]["accepted"], 1);
        assert_eq!(report["indexed_props"]["c0_cutout_input"], 0x89);
        assert_eq!(report["indexed_props"]["opaque"]["accepted"], 1);
        assert_eq!(report["indexed_props"]["cutout"]["accepted"], 0x80);
        assert_eq!(report["indexed_props"]["cutout"]["rejected"], 8);

        let mut next = ticket;
        next.frame = 12;
        next.cells[3] = Some(61);
        next.clip = false;
        let empty = [0; REQUEST_WORDS + BIN_BYTES as usize / 4];
        state.receive(next, &empty);
        state.receive(ticket, &data); // stale report arrives after the next owner
        let newer = state.hints().unwrap().caster_classes(state.overflow);
        assert_eq!(newer["slot_cells"][3], 61);
        assert_eq!(newer["prop_evaluated_mask"], 0);
        assert!(newer["indexed_props"].is_null());
        assert_eq!(newer["static"]["lod_near"]["candidates"], 0);
    }
}
