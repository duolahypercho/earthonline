//! The bounded list names an actual draw, but both arena addresses can
//! change between launches. Record only model uploads for instrumented clips.
//! Join delayed feedback to the placement that was resident at submission.
use crate::authored::{ArenaBase, AuthoredBuilding, ModelUpload};
use crate::cluster_geometry::submission::Primitive;
use crate::scene::{BLEND_BIT, GpuObject, LOD_NEAR, ObjectKind};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};

struct Part {
    draw: GpuObject,
    digest: Option<String>,
    original_material: Option<u32>,
    baked_pose: Option<u64>,
}

struct Model {
    base: ArenaBase,
    source: String,
    record: String,
    object: String,
    revision: String,
    parts: Vec<Option<Part>>,
    first_frame: u64,
}

fn hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

impl Model {
    fn capture(
        base: ArenaBase,
        group: u32,
        source: &str,
        record: &str,
        revision: &str,
        up: &ModelUpload,
        bindings: &BTreeMap<u32, Option<(Primitive, [u8; 32], Option<u64>)>>,
    ) -> Self {
        // Same placement key as authored::model_primitive. The vertices have
        // already been transformed, painted and assigned any packed UVs.
        let key = u64::from_le_bytes(Sha256::digest(record.as_bytes())[..8].try_into().unwrap());
        let parts = up
            .objects
            .iter()
            .enumerate()
            .map(|(i, draw)| {
                let id = base.object.checked_add(u32::try_from(i).ok()?)?;
                let offset = draw.first_index.checked_sub(base.index)?;
                if draw.lod_group != group
                    || u32::try_from(draw.base_vertex) != Ok(base.vertex)
                    || draw.lod_role != LOD_NEAR
                    || draw.copy != 0
                    || draw.index_count == 0
                    || draw.index_count % 3 != 0
                    || offset.checked_add(draw.index_count)? as usize > up.indices.len()
                {
                    return None;
                }
                let (signature, original_material, baked_pose) = match bindings.get(&id) {
                    Some(Some((p, hash, pose)))
                        if p.scene_id == id
                            && p.key.source.as_ref() == source
                            && p.key.object == key
                            && p.key.part as usize == i
                            && *pose == (!p.rigid).then(|| p.baked_serial())
                            && draw.kind == ObjectKind::Model as u32
                            && p.resolved_material == draw.material
                            && hex(&p.revision) == revision =>
                    {
                        (Some(*hash), Some(p.original_material), *pose)
                    }
                    Some(_) => return None,
                    // A blended sibling occupies a real part slot, but cannot
                    // contribute an opaque camera or material signature.
                    None if draw.kind == (ObjectKind::Model as u32 | BLEND_BIT) => (None, None, None),
                    None => (Some(up.secondary_signature(i, base.index)?), None, None),
                };
                Some(Part {
                    draw: *draw,
                    digest: signature.as_ref().map(hex),
                    original_material,
                    baked_pose,
                })
            })
            .collect();
        Self {
            base,
            source: source.into(),
            record: record.into(),
            object: format!("{key:016x}"),
            revision: revision.into(),
            parts,
            first_frame: 0,
        }
    }

    // Synchronous tracked clips use the current resident upload. Unlike a
    // delayed draw list, their placement is never read from retired history.
    fn tracked(
        &self,
        record: &str,
        source: &str,
        revision: &str,
        group: u32,
        expected: u32,
        materials: &[u32],
    ) -> Option<Value> {
        if self.record != record
            || self.source != source
            || self.revision != revision
            || expected == 0
            || self.parts.len() != expected as usize
        {
            return None;
        }
        let mut rows = Vec::with_capacity(self.parts.len());
        for (part, entry) in self.parts.iter().enumerate() {
            // A missing or rejected binding invalidates the roster. Only an
            // explicitly blended sibling can lack an ordered upload digest.
            let entry = entry.as_ref()?;
            let o = &entry.draw;
            if o.lod_group != group
                || entry
                    .original_material
                    .is_some_and(|original| materials.get(original as usize) != Some(&o.material))
            {
                return None;
            }
            let scene_id = self.base.object.checked_add(part as u32)?;
            let index_offset = o.first_index.checked_sub(self.base.index)?;
            rows.push(json!({
                "part":part, "scene_id":scene_id, "group":group, "baked_pose":entry.baked_pose,
                "resolved_material":o.material, "registered_original_material":entry.original_material,
                "first_index":o.first_index, "index_offset":index_offset, "index_count":o.index_count,
                "upload_sha256":entry.digest, "exclusion":(o.kind & BLEND_BIT != 0).then_some("blended")
            }));
        }
        Some(json!({
            "object":self.object, "base_object":self.base.object, "base_vertex":self.base.vertex,
            "base_index":self.base.index, "parts":rows,
            "scope":"Final resident model upload. A registered original material denotes a verified camera binding. No per-part visibility claim."
        }))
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
            "resolved_material":o.material, "upload_sha256":part_data.digest.as_ref()?, "baked_pose":part_data.baked_pose,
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
        tracked: bool,
    ) {
        if !tracked && (!self.bounded || !self.draw_bounds.lock().unwrap().capture.0) {
            return;
        }
        let base = ArenaBase {
            object,
            vertex,
            index,
        };
        let bindings = self
            .cluster_draw
            .as_ref()
            .map(|d| d.pending_model_bindings(object))
            .unwrap_or_default();
        let model = Model::capture(
            base,
            building.group,
            &building.asset.url,
            &building.record_key,
            &building.asset.sha256,
            up,
            &bindings,
        );
        self.draw_bounds
            .lock()
            .unwrap()
            .secondary
            .uploads
            .pending
            .insert(object, model);
    }

    /// Clip commands use scene IDs from this same resident roster. Resolve
    /// the requested groups only, independent of HLOD and camera paging.
    pub(crate) fn tracked_model_scene_ids(&self, groups: &[u32]) -> std::collections::BTreeSet<u32> {
        let bounds = self.draw_bounds.lock().unwrap();
        let mut ids = std::collections::BTreeSet::new();
        for model in bounds.secondary.uploads.live.values() {
            for (i, part) in model.parts.iter().enumerate() {
                if let Some(part) = part
                    && groups.contains(&part.draw.lod_group)
                    && let Some(id) = model.base.object.checked_add(i as u32)
                {
                    ids.insert(id);
                }
            }
        }
        ids
    }

    /// A clip can track an authored placement even without camera paging
    /// or the bounded list observer. Only published uploads are candidates.
    pub fn tracked_model_upload(&self, b: &AuthoredBuilding, object: u32) -> Option<Value> {
        let bounds = self.draw_bounds.lock().unwrap();
        bounds.secondary.uploads.live.get(&object)?.tracked(
            &b.record_key,
            &b.asset.url,
            &b.asset.sha256,
            b.group,
            b.slot.object_count,
            &b.material_map,
        )
    }

    /// The streamed upload wrote all buffers and published the ready word.
    pub fn publish_secondary_model(&self, object: u32, tracked: bool) {
        if !self.bounded && !tracked {
            return;
        }
        let mut b = self.draw_bounds.lock().unwrap();
        if b.capture.0 || tracked {
            let frame = if b.capture.0 { b.frame } else { 0 };
            b.secondary.uploads.publish(object, frame);
        }
    }

    /// Cancellation and eviction must retire both pending and active metadata.
    pub fn retire_secondary_model(&self, object: u32, tracked: bool) {
        if !self.bounded && !tracked {
            return;
        }
        let mut b = self.draw_bounds.lock().unwrap();
        if b.capture.0 || tracked {
            let frame = if b.capture.0 { b.frame } else { 0 };
            b.secondary.uploads.retire(object, frame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Vertex;

    fn upload(vertex: u32, index: u32) -> ModelUpload {
        let mut o = GpuObject::new(
            ObjectKind::Model,
            [0.; 3],
            [1.; 3],
            index + 3,
            3,
            vertex as i32,
        );
        o.lod_group = 7;
        o.lod_role = LOD_NEAR;
        o.material = 11;
        ModelUpload {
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
        }
    }

    fn model(vertex: u32, index: u32, record: &str) -> (Model, Value) {
        let up = upload(vertex, index);
        let o = up.objects[0];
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
            &BTreeMap::new(),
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
    fn tracked_upload_joins_the_final_parts_and_rejects_changed_registration() {
        let revision = "a5".repeat(32);
        let arena = ArenaBase {
            object: 100,
            vertex: 32,
            index: 410,
        };
        let mut up = upload(arena.vertex, arena.index);
        let mut blend = up.objects[0];
        blend.kind |= BLEND_BIT;
        blend.first_index = arena.index;
        up.objects.push(blend);
        let capture = |up: &ModelUpload, bindings: &_| {
            Model::capture(arena, 7, "model.glb", "west", &revision, up, bindings)
        };
        let receipt = |m: &Model| m.tracked("west", "model.glb", &revision, 7, 2, &[10, 11]);
        let ordinary = capture(&up, &BTreeMap::new());
        let expected = receipt(&ordinary).unwrap();
        let signature = up.secondary_signature(0, arena.index).unwrap();
        assert_eq!(expected["parts"][0]["upload_sha256"], hex(&signature));
        assert!(expected["parts"][0]["registered_original_material"].is_null());
        assert_eq!(expected["parts"][1]["scene_id"], 101);
        assert_eq!(expected["parts"][1]["exclusion"], "blended");
        assert!(expected["parts"][1]["upload_sha256"].is_null());

        let mut p =
            crate::authored::model_primitive("model.glb", "west", &revision, 0, 1, 11).unwrap();
        p.scene_id = 100;
        let registered = |p| capture(&up, &BTreeMap::from([(100, Some((p, signature, None)))]));
        let matched = registered(p.clone());
        let parts = &receipt(&matched).unwrap()["parts"];
        assert_eq!(
            parts[0]["upload_sha256"],
            expected["parts"][0]["upload_sha256"]
        );
        assert_eq!(parts[0]["registered_original_material"], 1);
        assert!(
            matched
                .tracked("west", "model.glb", &revision, 7, 2, &[10, 12])
                .is_none()
        );
        let mut posed = p.clone();
        posed.rigid = false;
        assert!(receipt(&registered(posed.clone())).is_none());
        let serial = posed.baked_serial();
        let with_pose = |stamp| capture(&up, &BTreeMap::from([(100,
            Some((posed.clone(), signature, Some(stamp))))]));
        assert!(receipt(&with_pose(serial ^ 1)).is_none());
        assert_eq!(receipt(&with_pose(serial)).unwrap()["parts"][0]["baked_pose"], serial);
        p.key.part = 1;
        assert!(receipt(&registered(p)).is_none());
        assert!(receipt(&capture(&up, &BTreeMap::from([(100, None)]))).is_none());
        up.vertices[1].color ^= 0x0100; // packed UV change on the ordinary path
        let changed = receipt(&capture(&up, &BTreeMap::new())).unwrap();
        assert_ne!(
            changed["parts"][0]["upload_sha256"],
            expected["parts"][0]["upload_sha256"]
        );
    }

    #[test]
    fn tracked_upload_requires_publication_and_excludes_retired_slots_without_bounded_draws() {
        let mut registry = Registry::default();
        let current = |r: &Registry, record: &str| {
            r.live
                .get(&100)?
                .tracked(record, "model.glb", &"a5".repeat(32), 7, 1, &[])
        };
        registry.pending.insert(100, model(50, 100, "west").0);
        assert!(current(&registry, "west").is_none());
        registry.publish(100, 0);
        let first = current(&registry, "west").unwrap();
        assert_eq!(first["parts"][0]["first_index"], 103);
        registry.retire(100, 0);
        assert!(current(&registry, "west").is_none());
        registry.pending.insert(100, model(52, 200, "east").0);
        registry.retire(100, 0);
        registry.publish(100, 0);
        assert!(current(&registry, "east").is_none());
        registry.pending.insert(100, model(51, 300, "east").0);
        registry.publish(100, 0);
        assert!(current(&registry, "west").is_none());
        let next = current(&registry, "east").unwrap();
        assert_ne!(next["object"], first["object"]);
        assert_eq!(
            next["parts"][0]["upload_sha256"],
            first["parts"][0]["upload_sha256"]
        );
        assert_eq!(next["base_vertex"], 51);
        assert!(registry.retired.is_empty());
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
            let key = crate::authored::model_primitive(
                "model.glb",
                "placed-42",
                &"a5".repeat(32),
                0,
                5,
                11,
            )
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
