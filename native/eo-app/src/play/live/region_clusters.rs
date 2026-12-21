//! One optional same-encoder regional command receipt for a pending live RPC.
use super::{Camera, Value, json, Result, Context, ensure, wgpu};
use crate::{fly::FlyMode, planet::Flight};
use eo_render::Renderer;
use std::sync::mpsc;

const HEADER_WORDS: usize = 28;
const COMMAND_WORDS: usize = 5;
const LEAF_CAP: usize = 32_768;
const HEADER_BYTES: u64 = (HEADER_WORDS * 4) as u64;

pub(in crate::play) struct Readback {
    buffer: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    frame: u64,
    revision: String,
    camera: Value,
    sampled: Value,
    viewport: [u32; 2],
    planet: Value,
    status: Option<Value>,
    copied: bool,
}

fn camera_json(cam: &Camera) -> Value {
    json!({"eye_m":cam.eye.to_array(),"forward":cam.forward().to_array(),"fov_y_deg":cam.fov_y_deg})
}

fn cut(renderer: &Renderer, planet: (&Flight, &FlyMode), cam: &Camera) -> Result<Value> {
    let (flight, fly) = planet;
    let record = flight.live_status(fly);
    let view = fly.on.then(|| flight.view(fly, cam.aspect)).flatten();
    match (view, renderer.planet_scene()) {
        (Some((actual, scene, false)), Some(attached)) => {
            ensure!(std::ptr::eq(scene.as_ref(), attached) && actual.view_proj() == cam.view_proj()
                && actual.eye == cam.eye && actual.forward() == cam.forward()
                && actual.fov_y_deg == cam.fov_y_deg,
                "regional flight cut or camera was not the encoded cut");
            ensure!(matches!(record["view"].as_str(), Some("flight" | "walking"))
                && record["cell"].is_string() && record["package_revision"].is_string(),
                "regional cut has not settled");
        }
        (None, None) => ensure!(matches!(record["view"].as_str(), Some("city" | "player")),
            "SF return has not settled"),
        _ => anyhow::bail!("no matching surface-level regional or SF camera"),
    }
    Ok(json!({"view":record["view"],"cell":record["cell"],"package_revision":record["package_revision"],
        "eye_llh":record["eye_llh"],"feet_llh":record["feet_llh"]}))
}

fn bytes_for(leaves: usize) -> Option<u64> {
    (leaves <= LEAF_CAP).then_some(HEADER_BYTES + (leaves.min(LEAF_CAP) * COMMAND_WORDS * 4) as u64)
}

fn decode(bytes: &[u8], copied: bool, leaves: usize) -> Result<Value> {
    ensure!(bytes_for(leaves) == Some(bytes.len() as u64), "regional readback size mismatch");
    let hash = eo_data::tables::sha256_hex(bytes);
    if !copied {
        ensure!(bytes.iter().all(|&b| b == 0), "failed regional copy changed the cleared witness");
        return Ok(json!({"header":[],"command_words_le_hex":"","readback_sha256":hash,
            "zero_suffix":true,"disabled_slots_zero":true,"selected_leaves":0,"selected_triangles":0}));
    }
    ensure!(leaves > 0, "copied regional selector had no leaves");
    let words: Vec<u32> = bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
    let (header, commands) = words.split_at(HEADER_WORDS);
    let mut count = 0u32;
    let mut triangles = 0u32;
    for row in commands.chunks_exact(COMMAND_WORDS) {
        if row[0] == 0 {
            ensure!(row == [0; COMMAND_WORDS], "disabled regional leaf retained a draw argument");
            continue;
        }
        ensure!(row[0] % 3 == 0 && row[0] <= (3 * eo_render::cluster_geometry::CLUSTER_TRIANGLES) as u32
            && row[1] == 1 && row[2].checked_add(row[0]).is_some(),
            "invalid regional indexed leaf");
        count += 1;
        triangles += row[0] / 3;
    }
    let mut expected = [0; HEADER_WORDS];
    expected[15] = count;
    expected[18] = triangles;
    expected[27] = triangles;
    ensure!(header == expected, "regional selection counters disagree with commands");
    // Compact exact representation; one hex byte pair per original mapped
    // command byte, preserving every disabled slot and signed base bits.
    let digits = b"0123456789abcdef";
    let mut commands_hex = String::with_capacity((bytes.len() - HEADER_BYTES as usize) * 2);
    for &b in &bytes[HEADER_BYTES as usize..] {
        commands_hex.push(char::from(digits[(b >> 4) as usize]));
        commands_hex.push(char::from(digits[(b & 15) as usize]));
    }
    Ok(json!({"header":header,"command_words_le_hex":commands_hex,"readback_sha256":hash,
        "disabled_slots_zero":true,"selected_leaves":count,"selected_triangles":triangles}))
}

impl Readback {
    pub(super) fn record(
        device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, renderer: &Renderer,
        frame: u64, revision: String, cam: &Camera, viewport: [u32; 2], planet: (&Flight, &FlyMode),
    ) -> Result<Self> {
        // MetalFX can finish and replace the opaque encoder even when
        // worker splitting is off. Do not certify that as one submission.
        ensure!(!renderer.look.sky.options().metalfx,
            "regional command readback requires a single encoder without MetalFX");
        let planet = cut(renderer, planet, cam)?;
        let jitter = renderer.look.sky.jitter();
        let sampled = Camera { jitter:[cam.jitter[0]+jitter[0],cam.jitter[1]+jitter[1]], ..*cam };
        ensure!(renderer.look.current_camera() == Some((sampled.view_proj(), cam.eye,
            cam.forward(), cam.fov_y_deg.to_radians())), "regional sampled camera changed");
        let status = renderer.planet_cluster_status();
        let leaves = status.as_ref().filter(|s| s["attached"] == true)
            .map_or(Ok(0), |s| {
                let n = s["leaves"].as_u64().context("missing regional leaf count")?;
                usize::try_from(n).context("regional leaf count overflow")
            })?;
        let size = bytes_for(leaves).context("regional readback leaf cap")?;
        ensure!(renderer.planet_cluster_evidence_bytes(true) == (leaves > 0).then_some(size)
            && size <= device.limits().max_buffer_size, "regional evidence allocation mismatch");
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen regional selector receipt"), size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.clear_buffer(&buffer, 0, None);
        let copied = renderer.copy_planet_cluster_evidence(enc, &buffer, 0, true);
        ensure!(copied == status.as_ref().is_some_and(|s| s["active"] == true),
            "regional copy disagrees with encoded selection");
        let (send, ready) = mpsc::channel();
        enc.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        Ok(Self { buffer, ready, frame, revision, camera:camera_json(cam),
            sampled:json!({"jitter":sampled.jitter,"view_proj":sampled.view_proj().to_cols_array()}),
            viewport, planet, status, copied })
    }

    // Called only after the existing offscreen submission-specific GPU wait.
    pub(super) fn finish(
        self, renderer: &Renderer, frame: u64, revision: &str, cam: &Camera,
        viewport: [u32; 2], planet: Option<(&Flight, &FlyMode)>,
    ) -> Result<Value> {
        let end_cut = cut(renderer, planet.context("regional controller disappeared")?, cam)?;
        ensure!(self.frame == frame && self.revision == revision && self.camera == camera_json(cam)
            && self.viewport == viewport && self.planet == end_cut
            && self.status == renderer.planet_cluster_status(),
            "regional readback belongs to a different presented frame");
        self.ready.try_recv().context("regional map callback not completed by submission wait")??;
        let mapped = self.buffer.slice(..).get_mapped_range()?;
        let leaves = (mapped.len() - HEADER_BYTES as usize) / (COMMAND_WORDS * 4);
        let decoded = decode(&mapped, self.copied, leaves);
        drop(mapped);
        self.buffer.unmap();
        let mut report = decoded?;
        report["schema"] = json!("regional-selector-readback-v1");
        report["status"] = json!("recorded");
        report["presented_frame"] = json!(frame);
        report["presented_revision"] = json!(revision);
        report["camera"] = self.camera;
        report["sampled_camera"] = self.sampled;
        report["viewport"] = json!(viewport);
        report["cell"] = self.planet["cell"].clone();
        report["package_revision"] = self.planet["package_revision"].clone();
        report["planet"] = self.planet;
        report["cluster_status"] = json!(self.status);
        report["buffer_bytes"] = json!(self.buffer.size());
        report["command_slots"] = json!(leaves);
        report["same_encoder"] = json!(true);
        report["submitted"] = json!(true);
        report["copy_attempted"] = json!(true);
        report["copied"] = json!(self.copied);
        Ok(report)
    }
}

/// Check the CPU Flight stamp already carried by the pending Status/Frame.
/// Do not attach device evidence to a request from a different route.
pub(super) fn matches_reply(report: &Value, reply: &Value, input_active: bool) -> bool {
    let planet = &reply["planet"];
    // Play actions can enter this batch after Status without a scene edit.
    planet["input_active"].as_bool() == Some(input_active)
        && report["presented_revision"].is_string()
        && report["presented_revision"] == reply["revision"]
        && ["view","cell","package_revision","eye_llh","feet_llh"].iter()
        .all(|&k| report["planet"][k] == planet[k])
        && report["cluster_status"] == reply["rendering"]["planet"]["clusters"]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regional_live_readback_rejects_an_intervening_edit() {
        let mut reply = json!({
            "revision":"a-4", "planet":{"view":"player","input_active":false}, "rendering":{"planet":null}
        });
        let mut report = json!({"planet":{"view":"player"}, "cluster_status":null, "presented_revision":"a-5"});
        assert!(!matches_reply(&report, &reply, false));
        reply["revision"] = json!("a-5");
        assert!(matches_reply(&report, &reply, false));
        assert!(!matches_reply(&report, &reply, true));
        report["planet"]["view"] = json!("streaming");
        assert!(!matches_reply(&report, &reply, false));
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w|w.to_le_bytes()).collect()
    }
    #[test]
    fn regional_live_readback_caps_and_checks_disabled_slots() {
        assert_eq!(bytes_for(0), Some(112));
        assert_eq!(bytes_for(32_768), Some(655_472));
        assert!(bytes_for(32_769).is_none() && bytes_for(usize::MAX).is_none());
        let mut words = vec![0;HEADER_WORDS + 2*COMMAND_WORDS];
        words[15] = 1;
        words[18] = 2;
        words[27] = 2;
        words[HEADER_WORDS..HEADER_WORDS+COMMAND_WORDS].copy_from_slice(&[6,1,3,u32::MAX,7]);
        let decoded = decode(&bytes(&words), true, 2).unwrap();
        assert_eq!(decoded["selected_triangles"], 2);
        assert_eq!(decoded["command_words_le_hex"].as_str().unwrap().len(), 80);
        words[HEADER_WORDS+COMMAND_WORDS+3] = 1;
        assert!(decode(&bytes(&words), true, 2).is_err());
        assert!(decode(&[0;112], false, 0).is_ok());
        assert!(decode(&[1;112], false, 0).is_err());
        assert!(decode(&[0;111], false, 0).is_err());
    }
}
