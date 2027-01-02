//! The bounded list names an actual draw, but both arena addresses can
//! change between launches. Record only model uploads for instrumented clips.
//! Join delayed feedback to the placement that was resident at submission.
use crate::authored::{ArenaBase, AuthoredBuilding, ModelUpload};
use crate::scene::{GpuObject, ObjectKind};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};

struct Part {
    draw: GpuObject,
    digest: String,
}

struct Model {
    base: ArenaBase,
    source: String,
    object: String,
    revision: String,
    parts: Vec<Option<Part>>,
    first_frame: u64,
}

impl Model {
    fn capture(
        base: ArenaBase,
        group: u32,
        source: &str,
        record: &str,
        revision: &str,
        up: &ModelUpload,
    ) -> Self {
        // Same placement key as authored::model_primitive. The vertices have
        // already been transformed, painted and assigned any packed UVs.
        let key = u64::from_le_bytes(Sha256::digest(record.as_bytes())[..8].try_into().unwrap());
        let parts = up
            .objects
            .iter()
            .enumerate()
            .map(|(i, draw)| {
                if draw.lod_group != group || u32::try_from(draw.base_vertex) != Ok(base.vertex) {
                    return None;
                }
                let signature = up.secondary_signature(i, base.index)?;
                let digest = signature.iter().map(|b| format!("{b:02x}")).collect();
                Some(Part { draw: *draw, digest })
            })
            .collect();
        Self {
            base,
            source: source.into(),
            object: format!("{key:016x}"),
            revision: revision.into(),
            parts,
            first_frame: 0,
        }
    }

    fn receipt(&self, row: &Value, frame: u64, serial: u64, scene_id: u32) -> Option<Value> {
        let part = scene_id.checked_sub(self.base.object)?;
        let part_data = self.parts.get(part as usize)?.as_ref()?;
        let o = &part_data.draw;
        if row["base_vertex"] != o.base_vertex
            || row["source_first"] != o.first_index
            || row["source_count"] != o.index_count
            || row["material"] != o.material
            || row["group"] != o.lod_group
            || row["role"] != o.lod_role
            || row["kind"] != o.kind
            || row["min"] != json!(o.min)
            || row["max"] != json!(o.max)
        {
            return None;
        }
        let index_offset = o.first_index.checked_sub(self.base.index)?;
        Some(json!({
            "frame":frame, "serial":serial, "scene_id":scene_id, "object":self.object,
            "source":self.source, "revision":self.revision, "part":part, "group":o.lod_group,
            "resolved_material":o.material, "upload_sha256":part_data.digest,
            "base_object":self.base.object, "base_vertex":self.base.vertex, "base_index":self.base.index,
            "index_offset":index_offset, "first_index":o.first_index, "index_count":o.index_count,
        }))
    }
}

#[derive(Default)]
pub(super) struct Registry {
    pending: BTreeMap<u32, Model>,
    live: BTreeMap<u32, Model>,
    retired: VecDeque<(u64, Model)>,
}

impl Registry {
    pub(super) fn discard_history(&mut self) {
        self.retired.clear();
    }

    // The upload pump publishes the ready word before the next bounded
    // plan. A previous list can be read back for up to four further draws.
    fn retire(&mut self, object: u32, frame: u64) {
        self.pending.remove(&object);
        if let Some(model) = self.live.remove(&object)
            && model.first_frame <= frame
        {
            self.retired.push_back((frame, model));
        }
        while self
            .retired
            .front()
            .is_some_and(|(end, _)| frame.saturating_sub(*end) > 4)
        {
            self.retired.pop_front();
        }
    }

    fn publish(&mut self, object: u32, frame: u64) {
        let next = self.pending.remove(&object);
        self.retire(object, frame);
        if let Some(mut model) = next {
            model.first_frame = frame + 1;
            self.live.insert(object, model);
        }
    }

    fn at(&self, id: u32, frame: u64) -> Option<&Model> {
        if let Some((_, live)) = self.live.range(..=id).next_back()
            && live.first_frame <= frame
            && ((id - live.base.object) as usize) < live.parts.len()
        {
            return Some(live);
        }
        self.retired
            .iter()
            .rev()
            .take_while(|(end, _)| *end >= frame)
            .map(|(_, m)| m)
            .find(|m| {
                m.first_frame <= frame
                    && id
                        .checked_sub(m.base.object)
                        .is_some_and(|part| (part as usize) < m.parts.len())
            })
    }

    pub(super) fn identify(&self, frame: u64, mut list: Value) -> Value {
        let Some(serial) = list["serial"].as_u64().filter(|&v| v != 0) else {
            return list;
        };
        if let Some(rows) = list["spans"].as_array_mut() {
            for row in rows {
                if row["kind"] != ObjectKind::Model as u32 {
                    continue;
                }
                let upload = row["object"]
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .and_then(|id| self.at(id, frame)?.receipt(row, frame, serial, id));
                row["upload"] = upload.unwrap_or(Value::Null);
            }
        }
        list
    }
}

impl crate::Renderer {
    /// Capture the final arena addresses before ownership moves to the upload queue.
    pub fn queue_secondary_model(
        &self,
        building: &AuthoredBuilding,
        up: &ModelUpload,
        object: u32,
        vertex: u32,
        index: u32,
    ) {
        if !self.bounded || !self.draw_bounds.lock().unwrap().capture.0 {
            return;
        }
        let base = ArenaBase {
            object,
            vertex,
            index,
        };
        let model = Model::capture(
            base,
            building.group,
            &building.asset.url,
            &building.record_key,
            &building.asset.sha256,
            up,
        );
        self.draw_bounds
            .lock()
            .unwrap()
            .secondary
            .uploads
            .pending
            .insert(object, model);
    }

    /// The streamed upload wrote all buffers and published the ready word.
    pub fn publish_secondary_model(&self, object: u32) {
        if !self.bounded {
            return;
        }
        let mut b = self.draw_bounds.lock().unwrap();
        if b.capture.0 {
            let frame = b.frame;
            b.secondary.uploads.publish(object, frame);
        }
    }

    /// Cancellation and eviction must retire both pending and active metadata.
    pub fn retire_secondary_model(&self, object: u32) {
        if !self.bounded {
            return;
        }
        let mut b = self.draw_bounds.lock().unwrap();
        if b.capture.0 {
            let frame = b.frame;
            b.secondary.uploads.retire(object, frame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{LOD_NEAR, Vertex};

    fn model(vertex: u32, index: u32, record: &str) -> (Model, Value) {
        let mut o = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], index + 3, 3, vertex as i32);
        o.lod_group = 7;
        o.lod_role = LOD_NEAR;
        o.material = 11;
        let up = ModelUpload {
            camera_pages: None,
            building: 2,
            vertices: [[0.; 3], [1., 0., 0.], [0., 1., 0.]]
                .map(|pos| Vertex {
                    pos,
                    normal: 0,
                    color: 0,
                })
                .to_vec(),
            indices: vec![0, 0, 0, 0, 1, 2],
            objects: vec![o],
            source: eo_assets::LoadSource::Cache,
            load_ms: 0.,
            triangles: 1,
        };
        let model = Model::capture(
            ArenaBase {
                object: 100,
                vertex,
                index,
            },
            7,
            "model.glb",
            record,
            &"a5".repeat(32),
            &up,
        );
        let list = json!({"serial":45,"spans":[{
            "kind":o.kind,"role":o.lod_role,"group":7,"object":100,"material":11,
            "min":o.min,"max":o.max,"base_vertex":vertex,"source_first":index + 3,"source_count":3,
        }]});
        (model, list)
    }

    fn receipt(reg: &Registry, frame: u64, list: &Value) -> Value {
        reg.identify(frame, list.clone())["spans"][0]["upload"].clone()
    }

    #[test]
    fn secondary_upload_matches_relocated_geometry_only_at_its_actual_addresses() {
        let mut draws = Vec::new();
        for (vertex, index) in [(32, 410), (135, 700)] {
            let mut reg = Registry::default();
            let (model, list) = model(vertex, index, "placed-42");
            reg.pending.insert(100, model);
            assert!(receipt(&reg, 1, &list).is_null());
            reg.publish(100, 1);
            assert!(receipt(&reg, 1, &list).is_null());
            let r = receipt(&reg, 2, &list);
            assert_eq!(r["frame"], 2);
            assert_eq!(r["serial"], 45);
            assert_eq!(r["index_offset"], 3);
            assert_eq!(r["base_vertex"], vertex);
            assert_eq!(r["first_index"], index + 3);
            assert_eq!(r["upload_sha256"].as_str().unwrap().len(), 64);
            let key = crate::authored::model_primitive("model.glb", "placed-42", &"a5".repeat(32), 0, 5, 11)
                .unwrap()
                .key;
            assert_eq!(r["object"], format!("{:016x}", key.object));
            for field in [
                "base_vertex",
                "source_first",
                "source_count",
                "material",
                "group",
                "role",
                "min",
                "max",
                "object",
            ] {
                let mut bad = list.clone();
                bad["spans"][0][field] = json!(77);
                assert!(receipt(&reg, 2, &bad).is_null(), "{field}");
            }
            draws.push(r);
        }
        assert_eq!(draws[0]["upload_sha256"], draws[1]["upload_sha256"]);
        assert_eq!(draws[0]["object"], draws[1]["object"]);
    }

    #[test]
    fn secondary_upload_uses_the_submission_before_retirement_and_slot_reuse() {
        let mut state = super::super::Observed::default();
        let (first, list) = model(50, 100, "west");
        state.uploads.pending.insert(100, first);
        state.uploads.publish(100, 2);
        let original = receipt(&state.uploads, 3, &list);
        state.uploads.retire(100, 3);
        let (cancelled, _) = model(50, 100, "cancelled");
        state.uploads.pending.insert(100, cancelled);
        state.uploads.retire(100, 3);
        state.uploads.publish(100, 3);
        assert!(receipt(&state.uploads, 4, &list).is_null());
        let (second, _) = model(50, 100, "east");
        state.uploads.pending.insert(100, second);
        state.uploads.publish(100, 4);
        let next = receipt(&state.uploads, 5, &list);
        assert_ne!(next["object"], original["object"]);
        assert_eq!(next["upload_sha256"], original["upload_sha256"]);
        assert_eq!(receipt(&state.uploads, 3, &list), original);
        // A bounded probe list returns after the allocation changed hands.
        // Exercise the real ordinary-model counter tail and delayed report.
        let frame = crate::FrameBounds {
            frame: 3,
            probe: Some((glam::Vec3::ZERO, 4, 1)),
            ..Default::default()
        };
        let mut words = vec![0; super::super::source::Capture(true).bytes(false) as usize / 4];
        words[0] = 1;
        words[12 + 3] = 1;
        let at = 12 + 28 + 48 * 19;
        let one = 1f32.to_bits();
        words[at..at + 19].copy_from_slice(&[
            0,
            100,
            ObjectKind::Model as u32,
            7,
            LOD_NEAR,
            11,
            50,
            103,
            3,
            103,
            3,
            0,
            0,
            0,
            0,
            0,
            one,
            one,
            one,
        ]);
        state.record(frame, Some(45), |_, lane| words[lane]);
        let report = state.report(5, 0);
        assert_eq!(report["probe"]["sources"]["valid"], true);
        assert_eq!(report["probe"]["sources"]["spans"][0]["upload"], original);
        assert!(receipt(&state.uploads, 4, &list).is_null());
        state.reset();
        assert!(receipt(&state.uploads, 3, &list).is_null());
        assert_eq!(receipt(&state.uploads, 5, &list), next);
    }
}
