//! Shot-scoped CPU encoding evidence for pixel-projected sea reflection.
//! Actual pixel coverage requires a separately verified receiver mask.
use super::{FEAT_PPR, WaterGpu, WaterMask};
use serde_json::{Value, json};
use std::sync::{Mutex, atomic::{AtomicBool, Ordering}};

#[derive(Clone, Copy)]
pub struct Candidate {
    generation: u64,
    shot_frame: usize,
}

pub(super) struct Draw {
    pub water_frame: u64,
    pub shader_enabled: bool,
    pub sea_copy: bool,
    pub fogged: bool,
    pub receiver_skipped: bool,
    pub dispatched: bool,
    pub receiver_encoded: bool,
    pub active_size: [u32; 2],
    pub buffer_bytes: u64,
    pub replay: Option<anyhow::Result<(wgpu::Texture, Option<[String; 3]>)>>,
}

struct Pending {
    candidate: Candidate,
    water_frame_before: u64,
    scene_frame: Option<u64>,
    shader_enabled: bool,
    calls: usize,
    draw: Option<Draw>,
}

#[derive(Default)]
struct State {
    generation: u64,
    pending: Option<Pending>,
}

#[derive(Default)]
pub(super) struct Evidence {
    armed: AtomicBool,
    state: Mutex<State>,
}

impl Evidence {
    fn arm(&self, shot_frame: usize, water_frame_before: u64, shader_enabled: bool, previous: Option<u64>) -> Candidate {
        let mut st = self.state.lock().unwrap();
        st.generation = st.generation.wrapping_add(1);
        let candidate = Candidate { generation: st.generation, shot_frame };
        st.pending = Some(Pending {
            candidate, water_frame_before,
            scene_frame: previous.map(|n| n.wrapping_add(1)),
            shader_enabled, calls: 0, draw: None,
        });
        self.armed.store(true, Ordering::Release);
        candidate
    }

    pub(super) fn record(&self, draw: impl FnOnce() -> Draw) {
        if !self.armed.load(Ordering::Acquire) { return; }
        if let Some(pending) = self.state.lock().unwrap().pending.as_mut() {
            pending.calls += 1;
            if pending.calls == 1 { pending.draw = Some(draw()); }
        }
    }

    fn finish(&self, candidate: Candidate, scene_frame: Option<u64>) -> anyhow::Result<(Value, Option<WaterMask>)> {
        let mut st = self.state.lock().unwrap();
        let pending = st.pending.as_ref().ok_or_else(|| anyhow::anyhow!("PPR receipt has no candidate"))?;
        anyhow::ensure!(pending.candidate.generation == candidate.generation
            && pending.candidate.shot_frame == candidate.shot_frame, "stale PPR shot candidate");
        self.armed.store(false, Ordering::Release);
        let pending = st.pending.take().unwrap();
        anyhow::ensure!(pending.calls <= 1, "multiple water encodes in one PPR shot frame");
        anyhow::ensure!(scene_frame == pending.scene_frame,
            "PPR and display-input frame differ");
        let mut result = json!({
            "scope": "CPU encoded dispatch and draw; no water pixel coverage or projection hits counted",
            "attached": true, "shot_frame": candidate.shot_frame, "generation": candidate.generation,
            "scene_frame": pending.scene_frame, "shader_enabled": pending.shader_enabled,
            "draw_called": false, "dispatch_encoded": false, "receiver_encoded": false,
            "active": false, "receiver_path": null, "reason": "no-water-draw",
        });
        let mut mask = None;
        if let Some(draw) = pending.draw {
            anyhow::ensure!(draw.water_frame == pending.water_frame_before.wrapping_add(1),
                "PPR received stale or multiple water updates");
            anyhow::ensure!(draw.shader_enabled == pending.shader_enabled,
                "PPR shader feature changed during candidate");
            anyhow::ensure!(draw.dispatched == (draw.shader_enabled && draw.sea_copy && !draw.fogged),
                "PPR dispatch decision disagrees with encoding");
            anyhow::ensure!(draw.receiver_encoded == (!draw.fogged && !draw.receiver_skipped),
                "PPR receiver decision disagrees with encoding");
            if let Some(target) = draw.replay {
                anyhow::ensure!(draw.receiver_encoded && draw.sea_copy, "mask without a copy receiver");
                let (target, projection) = target?;
                mask = Some(WaterMask {
                    target,
                    projection,
                    generation: candidate.generation,
                    frame: candidate.shot_frame,
                    water_frame: draw.water_frame,
                    scene_frame: scene_frame.ok_or_else(|| anyhow::anyhow!("mask without a display-input frame"))?,
                });
            }
            let active = draw.dispatched && draw.receiver_encoded && draw.sea_copy;
            let reason = if active { "active" }
                else if !draw.shader_enabled { "shader-disabled" }
                else if draw.fogged { "fogged" }
                else if !draw.sea_copy { "no-sea-copy" }
                else if draw.receiver_skipped { "receiver-skipped" }
                else { "inactive" };
            result["water_frame"] = json!(draw.water_frame);
            result["draw_called"] = json!(true);
            result["sea_copy"] = json!(draw.sea_copy);
            result["fogged"] = json!(draw.fogged);
            result["receiver_skipped"] = json!(draw.receiver_skipped);
            result["dispatch_encoded"] = json!(draw.dispatched);
            result["receiver_encoded"] = json!(draw.receiver_encoded);
            result["active"] = json!(active);
            result["reason"] = json!(reason);
            result["active_size"] = json!(draw.active_size);
            result["buffer_bytes"] = json!(draw.buffer_bytes);
            result["receiver_path"] = json!(draw.receiver_encoded.then_some(
                if draw.sea_copy { "copy" } else { "blend" }
            ));
            if draw.dispatched {
                result["dispatch_groups"] = json!([
                    draw.active_size[0].div_ceil(8), draw.active_size[1].div_ceil(8), 1
                ]);
            }
        }
        Ok((result, mask))
    }
}

impl WaterGpu {
    /// Arm one saved shot candidate immediately before Renderer::update/encode.
    pub fn begin_ppr_candidate(&self, shot_frame: usize) -> Candidate {
        let water_frame_before = self.state.lock().unwrap().frame;
        self.ppr_evidence.arm(
            shot_frame, water_frame_before, self.features & FEAT_PPR != 0,
            crate::scene_light::recorded_frame(),
        )
    }

    /// Complete immediately after that draw, before the camera or frame advances.
    pub fn finish_ppr_candidate(&self, candidate: Candidate) -> anyhow::Result<(Value, Option<WaterMask>)> {
        self.ppr_evidence.finish(candidate, crate::scene_light::recorded_frame())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode() -> Draw {
        Draw {
            water_frame: 91, shader_enabled: true, sea_copy: true, fogged: false,
            receiver_skipped: false, dispatched: true, receiver_encoded: true,
            active_size: [1919, 1073], buffer_bytes: 1920 * 1080 * 4, replay: None,
        }
    }

    #[test]
    fn water_ppr_requires_the_current_draw_and_display_input() -> anyhow::Result<()> {
        let evidence = Evidence::default();
        let stale = evidence.arm(8, 8, true, Some(2));
        let now = evidence.arm(16, 90, true, Some(10));
        assert!(evidence.finish(stale, Some(3)).is_err());
        evidence.record(encode);
        let (good, replay) = evidence.finish(now, Some(11))?;
        assert!(replay.is_none());
        assert_eq!(good["generation"], now.generation);
        assert_eq!(good["shot_frame"], 16);
        assert_eq!(good["scene_frame"], 11);
        assert_eq!(good["dispatch_groups"], json!([240, 135, 1]));
        assert_eq!(good["active"], true);
        assert!(evidence.finish(now, Some(11)).is_err());
        for (frame, copies, noted) in [(90, 1, 11), (91, 2, 11), (91, 1, 12)] {
            let candidate = evidence.arm(24, 90, true, Some(10));
            for _ in 0..copies {
                evidence.record(|| Draw { water_frame: frame, ..encode() });
            }
            assert!(evidence.finish(candidate, Some(noted)).is_err());
        }
        Ok(())
    }

    #[test]
    fn water_ppr_mask_is_lazy_and_receiver_errors_cannot_be_reused() -> anyhow::Result<()> {
        let evidence = Evidence::default();
        evidence.record(|| panic!("ordinary frames must never encode a replay"));
        let broken = evidence.arm(24, 90, true, Some(12));
        evidence.record(|| Draw { replay: Some(Err(anyhow::anyhow!("unsupported extent"))), ..encode() });
        assert!(evidence.finish(broken, Some(13)).is_err());
        evidence.record(|| panic!("failed candidate must disarm the replay"));
        let retry = evidence.arm(32, 90, true, Some(13));
        evidence.record(encode);
        let (report, replay) = evidence.finish(retry, Some(14))?;
        assert!(replay.is_none());
        assert_ne!(report["generation"], broken.generation);
        Ok(())
    }

    #[test]
    fn water_ppr_skipped_receivers_and_projection_are_inactive() -> anyhow::Result<()> {
        let evidence = Evidence::default();
        let idle = evidence.arm(8, 90, true, None);
        assert_eq!(evidence.finish(idle, None)?.0["draw_called"], false);
        for (draw, why) in [
            (Draw { receiver_skipped: true, receiver_encoded: false, ..encode() }, "receiver-skipped"),
            (Draw { shader_enabled: false, dispatched: false, buffer_bytes: 16, ..encode() }, "shader-disabled"),
            (Draw { sea_copy: false, dispatched: false, ..encode() }, "no-sea-copy"),
            (Draw { fogged: true, dispatched: false, receiver_encoded: false, ..encode() }, "fogged"),
        ] {
            let candidate = evidence.arm(8, 90, draw.shader_enabled, None);
            evidence.record(|| draw);
            let (report, replay) = evidence.finish(candidate, None)?;
            assert!(replay.is_none());
            assert_eq!(report["active"], false);
            assert_eq!(report["reason"], why);
        }
        Ok(())
    }
}
