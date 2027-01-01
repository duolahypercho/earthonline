//! Keep one repeatable tap per page in explicit scene-light captures.
//! The delayed live sample keeps its existing small counter bank.
use super::{BYTES, SurfaceCache, radiosity};
use anyhow::{Result, ensure};
use eo_data::material_live;
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Filter {
    revision: Option<u64>,
    bypass: u16,
    fallback: bool,
}

impl Filter {
    pub(super) fn update(&mut self) -> (u32, bool) {
        let mut changed = false;
        if self.revision != Some(material_live::scoped_revision()) {
            let mut store = material_live::store();
            let request = store.add_settings().and_then(|()| {
                store.resolve_number(
                    "lighting/radiosity.filter",
                    &eo_data::scoped::Here::default(),
                    1.,
                )
            });
            self.fallback = request.is_err();
            if !self.fallback {
                store.set_drawn("lighting/radiosity");
            }
            let bypass = ((1. - request.unwrap_or(1.)) * 65535.).round() as u16;
            changed = self.revision.is_some() && bypass != self.bypass;
            self.bypass = bypass;
            self.revision = Some(store.scoped_revision());
        }
        (
            u32::from(self.bypass) << 16 | u32::from(changed) << 3,
            changed,
        )
    }

    pub(super) fn strength(&self) -> f64 {
        1. - f64::from(self.bypass) / 65535.
    }

    pub(super) fn report(&self) -> Value {
        json!({"effective": self.strength(), "setting":"lighting/radiosity.filter",
            "fallback": self.fallback.then_some("settings unavailable, using full filtering")})
    }
}

impl SurfaceCache {
    pub(crate) fn shot_bytes(&self) -> u64 {
        self.sample_bytes()
            + if self.radiosity_active() {
                radiosity::SAMPLE_BYTES
            } else {
                0
            }
    }

    pub(super) fn copy_probes(&self, enc: &mut wgpu::CommandEncoder, out: &wgpu::Buffer) {
        if self.radiosity_active() && out.size() == self.shot_bytes() {
            enc.copy_buffer_to_buffer(
                &self.buffer,
                BYTES + radiosity::SAMPLE_AT,
                out,
                self.sample_bytes(),
                radiosity::SAMPLE_BYTES,
            );
        }
    }

    pub(crate) fn probe_report(&self, data: &[u8]) -> Result<Value> {
        ensure!(
            self.radiosity_active() && data.len() == radiosity::SAMPLE_BYTES as usize,
            "Incomplete card probes"
        );
        let state = self.state.lock().unwrap();
        let mut rows = Vec::new();
        for (page, bytes) in data.chunks_exact(80).take(state.pages as usize).enumerate() {
            let words: [u32; 20] = bytemuck::pod_read_unaligned(bytes);
            let [address, geometry, decision, changes] = words[..4].try_into().unwrap();
            let floats = words.map(f32::from_bits);
            ensure!(
                floats[15] == 1. && floats[8..].iter().all(|v| v.is_finite()),
                "Invalid card sample on page {page}"
            );
            if decision == 0 {
                ensure!(
                    floats[11] < 0. && floats[19] == 0.,
                    "Uncaptured probe retained radiance"
                );
                continue;
            }
            let mesh = (address & 255) as usize;
            ensure!(
                mesh < state.meshes as usize
                    && address >> 16 < 6
                    && floats[11] >= 0.
                    && matches!(decision, 104..=107),
                "Card sample outside its page"
            );
            ensure!(
                decision != 104 || (changes == 0 && state.filter.strength() > 0.),
                "Invalid retained probe"
            );
            let item = &state.candidates[mesh];
            rows.push(json!({
                "page":page, "face":address >> 16, "source":item.identity(),
                "geometry":geometry, "normal":words[4], "material":words[5], "primitive":words[6],
                "flags":words[7], "depth":floats[11], "position_m":&floats[12..15],
                "direct":&floats[8..11], "indirect":&floats[16..19], "integrated":floats[19] > 0.,
                "history":match decision {104=>"retained",105=>"uncached",106=>"capture_changed",_=>"ray_changed"},
                "changes":changes,
            }));
        }
        Ok(
            json!({"frame":state.frames,"atlas":self.atlas,"probe":[2,2],"samples":rows,
            "scope":"One fixed probe per valid card, omitted if uncaptured. Indirect is outgoing linear radiance before screen-space gathering."}),
        )
    }
}
