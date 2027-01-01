//! Keep one repeatable tap per page in explicit scene-light captures.
//! The delayed live sample keeps its existing small counter bank.
use super::{BYTES, SurfaceCache, radiosity};
use anyhow::{Result, ensure};
use eo_data::material_live;
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Controls {
    revision: Option<u64>,
    bypass: u16,
    fallback: bool,
    pub(super) point_lights: bool,
    pub(super) trace_only: bool,
}

impl Controls {
    pub(super) fn update(&mut self, radio: bool) -> (u32, bool, bool) {
        if self.revision == Some(material_live::scoped_revision()) {
            return (self.mask(false), false, false);
        }
        self.read(&mut material_live::store(), radio)
    }

    fn read(&mut self, store: &mut material_live::LiveRecords, radio: bool) -> (u32, bool, bool) {
        let request = store.add_settings().and_then(|()| {
            let get = |key| store.resolve_number(key, &eo_data::scoped::Here::default(), 1.);
            let strength = if radio {
                get("lighting/radiosity.filter")?
            } else {
                1.
            };
            Ok((
                strength,
                get("lighting/cards.shared_lights")?,
                get("lighting/cards.multiview")?,
            ))
        });
        self.fallback = request.is_err();
        if !self.fallback {
            store.set_drawn("lighting/cards");
            if radio {
                store.set_drawn("lighting/radiosity");
            }
        }
        let (strength, shared, multi) = request.unwrap_or((1., 1., 1.));
        let bypass = ((1. - strength) * 65535.).round() as u16;
        let changed = self.revision.is_some() && bypass != self.bypass;
        let trace_only = multi < 0.5;
        let reproject = self.revision.is_some() && trace_only != self.trace_only;
        self.point_lights = shared < 0.5;
        self.trace_only = trace_only;
        self.bypass = bypass;
        self.revision = Some(store.scoped_revision());
        (self.mask(changed), changed, reproject)
    }

    fn mask(&self, changed: bool) -> u32 {
        u32::from(self.bypass) << 16 | u32::from(changed) << 3 | u32::from(self.point_lights) << 4
    }

    pub(super) fn capture_settings(&self) -> Value {
        json!({"shared_lights":!self.point_lights,"multiview":!self.trace_only,
               "fallback":self.fallback.then_some("settings unavailable, using shared lights and eligible card views")})
    }

    pub(super) fn strength(&self) -> f64 {
        1. - f64::from(self.bypass) / 65535.
    }

    pub(super) fn report(&self) -> Value {
        json!({"effective": self.strength(), "setting":"lighting/radiosity.filter",
            "fallback": self.fallback.then_some("settings unavailable, using full filtering")})
    }
}

#[test]
fn lumen_card_controls_independently_reset_only_their_own_history() {
    let mut settings = material_live::LiveRecords::default();
    let mut controls = Controls::default();
    assert_eq!(controls.read(&mut settings, true), (0, false, false));
    for record in ["lighting/cards", "lighting/radiosity"] {
        assert!(settings.is_drawn(record));
    }
    for (key, expected) in [
        ("lighting/cards.shared_lights", (16, false, false)),
        ("lighting/cards.multiview", (0, false, true)),
        ("lighting/radiosity.filter", (0xffff0008, true, true)),
    ] {
        let doc = json!({"schema":"eo-scoped-settings/1","at":{"world":{(key):0}}});
        settings
            .set_layer(eo_data::scoped::Layer::parse(&doc.to_string()).unwrap())
            .unwrap();
        assert_eq!(controls.read(&mut settings, true), expected);
        assert_eq!(
            controls.read(&mut settings, true),
            (expected.0 & !8, false, false)
        );
    }
    settings.set_layer(Default::default()).unwrap();
    assert_eq!(controls.read(&mut settings, true), (8, true, false));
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
                decision != 104 || (changes == 0 && state.controls.strength() > 0.),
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
