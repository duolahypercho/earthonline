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
                radiosity::sample_bytes()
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
                radiosity::sample_bytes(),
            );
        }
    }

    pub(crate) fn probe_report(
        &self,
        data: &[u8],
        emitters: &crate::rt_dynamic_lights::RtDynamicLightsExtractor,
    ) -> Result<Value> {
        ensure!(
            self.radiosity_active() && data.len() == radiosity::sample_bytes() as usize,
            "Incomplete card probes"
        );
        let state = self.state.lock().unwrap();
        let (probes, lamps) = data.split_at(radiosity::SAMPLE_BYTES as usize);
        let mut report = probe_rows(&state, self.atlas, probes)?;
        if !lamps.is_empty() {
            super::card_lamps::attach(&mut report, probes, lamps, emitters)?;
        }
        Ok(report)
    }
}

fn probe_rows(state: &super::Resident, atlas: u64, data: &[u8]) -> Result<Value> {
    let mut rows = Vec::new();
    let mut rejected = Vec::new();
    let pages = state.pages as usize;
    ensure!(data.len() >= pages * 80, "Missing active card probes");
    let projections = state.visibility.projections(pages);
    for (page, bytes) in data.chunks_exact(80).take(pages).enumerate() {
        let words: [u32; 20] = bytemuck::pod_read_unaligned(bytes);
        let [address, geometry, decision, changes] = words[..4].try_into().unwrap();
        let floats = words.map(f32::from_bits);
        ensure!(
            floats[15] == 1. && floats[8..].iter().all(|v| v.is_finite()),
            "Invalid card sample on page {page}"
        );
        let mesh = (address & 255) as usize;
        let face = address >> 16;
        ensure!(
            mesh < state.meshes as usize && face < 6,
            "Card sample outside its page"
        );
        let item = &state.candidates[mesh];
        let projection = projections[page];
        ensure!(
            projection.is_none_or(|key| key[3] == face && key[7] == item.slot),
            "Stale probe projection on page {page}"
        );
        if decision == 0 {
            ensure!(
                floats[11] < 0. && floats[16..20] == [0.; 4],
                "Uncaptured probe retained radiance"
            );
            let code = words[4];
            let slot = words[5].checked_sub(1).filter(|&i| i < super::SLOTS);
            let custom = words[6];
            let same = slot == Some(item.slot) && custom == item.custom;
            let reason = match code {
                1 if words[5..8] == [0; 3] => "miss",
                2 if slot.is_none() => "unidentified",
                3 if slot.is_some() && !same => "other_owner",
                4 if same => "unsupported",
                5 if same => "backface",
                6 if same => "outside",
                _ => anyhow::bail!("Invalid card rejection on page {page}"),
            };
            let depth = (code != 1).then_some(floats[7]);
            ensure!(depth.is_none_or(f32::is_finite), "Invalid rejected depth");
            rejected.push(json!({
                "page":page, "face":face, "source":item.identity(), "projection":projection,
                "reason":reason, "hit_slot":slot, "hit_custom":custom, "hit_depth":depth,
                "changes":changes,
            }));
            continue;
        }
        ensure!(
            floats[11] >= 0. && matches!(decision, 104..=107),
            "Invalid visible card sample"
        );
        ensure!(
            decision != 104 || (matches!(item.owner, super::Owner::Static(_))
                && changes == 0 && state.controls.strength() > 0.),
            "Invalid retained probe"
        );
        rows.push(json!({
            "page":page, "face":face, "source":item.identity(), "projection":projection,
            "geometry":geometry, "normal":words[4], "material":words[5], "primitive":words[6],
            "flags":words[7], "depth":floats[11], "position_m":&floats[12..15],
            "direct":&floats[8..11], "indirect":&floats[16..19], "integrated":floats[19] > 0.,
            "history":match decision {104=>"retained",105=>"uncached",106=>"capture_changed",_=>"ray_changed"},
            "changes":changes,
        }));
    }
    Ok(
        json!({"frame":state.frames,"atlas":atlas,"probe":[2,2],"samples":rows,"rejected":rejected,
        "scope":"One fixed orthographic tap per active card. A different first hit alone cannot establish occlusion. Indirect is outgoing linear radiance before screen-space gathering."}),
    )
}

#[cfg(test)]
fn empty_card_probes() -> [[u32; 20]; 6] {
    let mut data = [[0u32; 20]; 6];
    for (face, words) in data.iter_mut().enumerate() {
        words[0] = (face as u32) << 16;
        words[4] = 1;
        words[11] = (-1f32).to_bits();
        words[15] = 1f32.to_bits();
    }
    data
}

#[test]
fn lumen_card_actor_tracks_the_published_owner_without_changing_gpu_words() {
    use super::{Instance, Owner, Resident};
    use crate::agents::CardActor::{Vehicle, Walker};
    use glam::Vec3;

    let observe = |owner| {
        let mut state = Resident::default();
        state.candidates.push(Instance {
            slot: 0,
            custom: crate::rt_scene::encode_dyn_custom_data(0),
            min: -Vec3::ONE,
            max: Vec3::ONE,
            owner,
        });
        state.visibility.sync(&state.candidates, 1, true);
        let words = state.directory(Vec3::ZERO);
        let mut data = empty_card_probes();
        data[0][2] = 105;
        data[0][11] = 0.25f32.to_bits();
        let frame = probe_rows(&state, 42, bytemuck::cast_slice(&data)).unwrap();
        let sample = &frame["samples"][0];
        assert_eq!(sample["source"], frame["rejected"][0]["source"]);
        assert!(sample["projection"].is_null());
        data[0][2] = 104;
        assert!(probe_rows(&state, 42, bytemuck::cast_slice(&data)).is_err());
        (words, sample["source"].clone())
    };
    let transform = crate::rt_scene::agent_transform_3x4([0.; 3], [0., 1., 0., 0.], 2.);
    let car = |id| Owner::Rigid {
        kind: crate::rt_scene::RT_DYN_KIND_VEHICLE,
        model: 9,
        card_actor: Some(Vehicle(id)),
        rigid_transform: Some(transform),
    };
    let (words, first) = observe(car(0));
    let (same_words, next) = observe(car(u64::MAX));
    assert_eq!(words, same_words);
    assert_eq!(first["actor"], json!({"kind":"vehicle","id":0}));
    assert_eq!(next["actor"], json!({"kind":"vehicle","id":u64::MAX}));
    assert_eq!(next["rigid_transform"], json!(transform));

    let skin = |card_actor| Owner::Skinned { model: 9, actor: 3, card_actor };
    let (words, missing) = observe(skin(None));
    let (same_words, tracked) = observe(skin(Some(Walker(7))));
    assert_eq!(words, same_words);
    assert_eq!(missing.get("actor"), Some(&Value::Null));
    assert_eq!(tracked["source"]["skinned_actor"], 3);
    assert_eq!(tracked["actor"], json!({"kind":"walker","id":7}));
    assert_eq!(tracked.get("rigid_transform"), Some(&Value::Null));
}

#[test]
fn lumen_card_probe_reports_the_rejected_hit_without_reusing_radiance() {
    use super::{Instance, Owner, Resident};
    use glam::Vec3;

    let mut state = Resident::default();
    state.candidates.push(Instance {
        slot: 0,
        custom: 17,
        min: -Vec3::ONE,
        max: Vec3::ONE,
        owner: Owner::Static(crate::rt_scene::RtKey::Model(71)),
    });
    state.visibility.sync(&state.candidates, 1, true);
    state.directory(Vec3::ZERO);
    assert_eq!(state.pages, 6);
    let mut data = empty_card_probes();
    let read = |d: &[[u32; 20]; 6]| probe_rows(&state, 42, bytemuck::cast_slice(d));
    let hit = &mut data[2];
    hit[4..8].copy_from_slice(&[3, 5, 19, 0.125f32.to_bits()]);
    let frame = read(&data).unwrap();
    assert_eq!(frame["rejected"][0]["reason"], "miss");
    assert!(frame["rejected"][0]["hit_depth"].is_null());
    let blocked = &frame["rejected"][2];
    assert_eq!(blocked["reason"], "other_owner");
    assert_eq!(blocked["hit_slot"], 4);
    assert_eq!(blocked["hit_depth"], 0.125);
    assert_eq!(blocked["projection"][3], 2);
    assert_eq!(blocked["projection"][7], 0);
    data[2][17] = 1f32.to_bits();
    assert!(read(&data).is_err(), "stale indirect energy");
    data[2][17] = 0;
    data[2][5..7].copy_from_slice(&[1, 17]);
    assert!(
        read(&data).is_err(),
        "a backface cannot be a different owner"
    );
    data[2][4] = 5;
    assert_eq!(read(&data).unwrap()["rejected"][2]["reason"], "backface");
    data[2][2] = 106;
    data[2][11] = 0.75f32.to_bits();
    let clear = read(&data).unwrap();
    assert_eq!(clear["samples"][0]["projection"], blocked["projection"]);
    assert_eq!(clear["samples"][0]["source"], blocked["source"]);
    assert_eq!(blocked["source"].get("actor"), Some(&Value::Null));
    assert_eq!(blocked["source"].get("rigid_transform"), Some(&Value::Null));
    assert_eq!(clear["rejected"].as_array().unwrap().len(), 5);
    data[2][0] = 0;
    assert!(
        read(&data).is_err(),
        "reassigned page attributed to its previous projection"
    );
}
