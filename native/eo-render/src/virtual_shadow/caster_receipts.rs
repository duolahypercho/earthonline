//! Slot masks from a single completed GPU submission. A candidate identifies
//! a nonempty command, not which fragment won the depth or alpha test.
use super::{CasterBins, State, Ticket, residency};
use serde_json::{Value, json};

impl State {
    pub(super) fn caster_feedback(&self, owner: u64) -> Option<Value> {
        let r = self.hints()?;
        Some(r.bins.report(owner, &r.ticket, self.overflow))
    }
}

impl CasterBins {
    pub(super) fn report(&self, owner: u64, ticket: &Ticket, overflow: u32) -> Value {
        json!({
            "owner":owner, "serial":ticket.frame, "redraw_commands":self.commands,
            "terrain_candidates":self.terrain, "terrain_accepted":self.terrain & !overflow,
            "source_classes":self.caster_classes(ticket, overflow),
            "cascade_fallback":overflow,
        })
    }

    fn caster_classes(&self, ticket: &Ticket, overflow: u32) -> Value {
        let mut mapped = 0u32;
        let mut redraw = 0u32;
        for (slot, cell) in ticket.cells.iter().enumerate() {
            if cell.is_some() {
                mapped |= 1 << slot;
                if ticket.written[slot] != 0 {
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
        let [skinned, unbounded, agent_evaluated, skinned_input] = self.source_classes[2].to_le_bytes();
        let agents = u32::from(agent_evaluated) & mapped;
        let spans: &[f32] = if ticket.clip { &residency::CLIP_SPANS } else { &residency::SPANS };
        json!({
            "scope": "Slot masks for nonempty caster commands. Rejected slots fall through to coarser levels or cascades. Alpha and depth test outcomes are not classified.",
            "slot_cells": ticket.cells, "eye": ticket.eye, "axes": ticket.axes,
            "origin": &ticket.origin[..spans.len()], "span_m": spans,
            "static_redraw_mask": redraw,
            "static": {
                "terrain": slots(self.terrain & redraw),
                "lod_near": slots(u32::from(near) & redraw),
                "lod_far": slots(u32::from(far) & redraw),
                "lod_reduced": slots(u32::from(reduced) & redraw),
                "single_range": slots(u32::from(single) & redraw),
            },
            // Without page-specific lists, C0 remains authoritative but
            // we cannot attribute its posed casters to individual pages.
            "agent_evaluated_mask": agents,
            "agents": (agents != 0).then(|| json!({
                "scope": "Page lists only. Bounded skinned people have registered pose bounds. Unbounded includes vehicles and unsupported poses. Separate hero draws are excluded.",
                "c0_bounded_skinned_input": u32::from(skinned_input) & agents,
                "bounded_skinned": slots(u32::from(skinned) & agents),
                "unbounded": slots(u32::from(unbounded) & agents),
            })),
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
        bins[SLOTS + 4] = u32::from_le_bytes([0x88, 1, 0x89, 0x89]);
        state.receive(ticket, &data);
        let first = state.caster_feedback(19).unwrap();
        assert_eq!(first["owner"], 19);
        assert_eq!(first["serial"], 11);
        assert_eq!(first["serial"], state.overflow_receipt(19).unwrap()["serial"]);
        assert_eq!(first["cascade_fallback"], 8);
        let report = &first["source_classes"];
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
        assert_eq!(report["agent_evaluated_mask"], 0x89);
        assert_eq!(report["agents"]["c0_bounded_skinned_input"], 0x89);
        assert_eq!(report["agents"]["bounded_skinned"]["accepted"], 0x80);
        assert_eq!(report["agents"]["bounded_skinned"]["rejected"], 8);
        assert_eq!(report["agents"]["unbounded"]["accepted"], 1);

        let mut next = ticket;
        next.frame = 12;
        next.cells[3] = Some(61);
        next.clip = false;
        let empty = [0; REQUEST_WORDS + BIN_BYTES as usize / 4];
        state.receive(next, &empty);
        state.receive(ticket, &data); // stale report arrives after the next owner
        let second = state.caster_feedback(19).unwrap();
        assert_eq!(second["serial"], 12);
        assert_eq!(second["cascade_fallback"], 0);
        let newer = &second["source_classes"];
        assert_eq!(newer["slot_cells"][3], 61);
        assert_eq!(newer["prop_evaluated_mask"], 0);
        assert!(newer["indexed_props"].is_null());
        assert_eq!(newer["agent_evaluated_mask"], 0);
        assert!(newer["agents"].is_null());
        assert_eq!(newer["static"]["lod_near"]["candidates"], 0);

        state.invalidate();
        state.receive(ticket, &data);
        assert!(state.caster_feedback(19).is_none());
    }
}
