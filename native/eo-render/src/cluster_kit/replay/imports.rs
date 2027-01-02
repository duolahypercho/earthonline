//! Verified placed-model ownership survives the choice between a reduced
//! parent and exact camera replay. Neither arena offsets nor bank numbers
//! are asset identities.
use super::*;
use crate::authored::{AuthoredBuilding, MaterialTable, model_primitive};
use crate::cluster_geometry::submission::{BakedPose, Frame, Registration, State, validate_frame};

// Only the native GLB cook can name a deformed batch. This is an immutable
// snapshot for one revision, not a claim on a live animation frame. Bind
// against the final worker vertices and recheck them on arena publication.
pub(super) fn pose<'a>(
    p: &'a Primitive, vertices: &'a [Vertex], baked: bool,
) -> Option<BakedPose<'a>> {
    if !baked || p.rigid { return None; }
    Some(BakedPose { owner: p, serial: p.baked_serial(), first_vertex: 0, vertices })
}

pub(super) fn frame<'a>(pose: &'a BakedPose<'a>) -> Frame<'a> {
    Frame { serial: pose.serial, poses: std::slice::from_ref(pose) }
}

#[derive(Clone)]
pub(super) struct Binding {
    pub(super) primitive: Primitive,
    pub(super) signature: [u8; 32],
    pub(super) baked_pose: Option<u64>,
    offset: u32,
    group: u32,
}

impl Binding {
    pub(super) fn new(
        primitive: Primitive,
        o: &GpuObject,
        base: u32,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> Option<Self> {
        Self::admitted(Registration { primitive: &primitive, state: State::Rigid }, o, base, vertices, indices)
    }

    pub(super) fn admitted(
        registration: Registration<'_>, o: &GpuObject, base: u32, vertices: &[Vertex], indices: &[u32],
    ) -> Option<Self> {
        let p = registration.primitive;
        if p.scene_id != 0 || p.resolved_material != o.material { return None; }
        let baked_pose = match registration.state {
            State::Rigid if p.rigid => None,
            State::Posed(serial) if !p.rigid && serial == p.baked_serial() => Some(serial),
            _ => return None,
        };
        Some(Self {
            baked_pose,
            signature: model_signature(o.material, vertices, indices)?,
            offset: o.first_index.checked_sub(base)?,
            group: o.lod_group,
            primitive: p.clone(),
        })
    }

    pub(super) fn matches(
        &self,
        o: &GpuObject,
        base: u32,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> bool {
        o.lod_group == self.group
            && o.first_index.checked_sub(base) == Some(self.offset)
            && o.material == self.primitive.resolved_material
            && model_signature(o.material, vertices, indices) == Some(self.signature)
    }
}

impl ModelPages {
    pub(crate) fn from_model(
        upload: &crate::authored::ModelUpload,
        base: u32,
        materials: &MaterialTable,
        budget: &Arc<std::sync::atomic::AtomicUsize>,
        building: &AuthoredBuilding,
        model: &eo_assets::CookedModel,
    ) -> Option<Self> {
        let register = |part: usize| {
            let src = model.parts.get(part)?;
            let o = upload.objects.get(part)?;
            let resolved = *building.material_map.get(src.material as usize)?;
            if o.lod_group != building.group
                || o.first_index.checked_sub(base) != Some(src.first_index)
                || o.index_count != src.index_count
                || o.material != resolved
            {
                return None;
            }
            model_primitive(
                &building.asset.url,
                &building.record_key,
                &building.asset.sha256,
                part,
                src.material,
                resolved,
            )
        };
        // Exact siblings do not reserve page offers or acquire a new draw.
        // Preserve the worker binding even if no part admits a reduction.
        let mut pages =
            Self::cook_sources(upload, base, materials, budget, &register, &model.posed_parts).unwrap_or_else(|| Self {
                parents: Vec::new(),
                exact: Vec::new(),
            });
        for (part, o) in upload.objects.iter().enumerate() {
            if !(12..=WORDS).contains(&(o.index_count as usize))
                || pages.parents.iter().any(|p| p.part == part)
                || crate::cluster_geometry::submission::opaque_material(
                    &materials.gpu,
                    o.material as usize,
                ) != Ok(true)
            {
                continue;
            }
            let Some(i) = model_indices(o, &upload.indices, base) else {
                continue;
            };
            let Some(mut p) = register(part) else { continue };
            let binding = if model.posed_parts.binary_search(&(part as u32)).is_ok() {
                // An exact sibling still needs the same pose checks, but
                // must not reserve a reduced parent or build a second mesh.
                let local = GpuObject { first_index: 0, base_vertex: 0, ..*o };
                p.rigid = false;
                let pose = pose(&p, &upload.vertices, true);
                validate_frame(&upload.vertices, i, &[local], materials, std::slice::from_ref(&p),
                    pose.as_ref().map(frame)).ok()
                    .and_then(|batch| Binding::admitted(batch.registration(0)?, o, base, &upload.vertices, i))
            } else {
                Binding::new(p, o, base, &upload.vertices, i)
            };
            if let Some(binding) = binding {
                pages.exact.push(binding);
            }
        }
        (!pages.parents.is_empty() || !pages.exact.is_empty()).then_some(pages)
    }

    #[cfg(test)]
    pub(crate) fn imported_part(
        self, up: &crate::authored::ModelUpload, base: u32, index_base: u32,
    ) -> Option<(Primitive, Option<u64>, bool)> {
        let pending = PendingModel::prepare(base, &up.objects, &up.vertices, &up.indices,
            index_base, Some(self), |_| true);
        let binding = pending.parts.into_iter().find(|(id, _)| *id == base)?.1.registration?;
        Some((binding.primitive, binding.baked_pose, !pending.parents.is_empty()))
    }

    pub(super) fn binding(&self, part: usize) -> Option<(&Binding, Option<&Arc<Cooked>>)> {
        if let Some(p) = self.parents.iter().find(|p| p.part == part) {
            return Some((&p.binding, Some(&p.mesh)));
        }
        let i = self
            .exact
            .binary_search_by_key(&part, |b| b.primitive.key.part as usize)
            .ok()?;
        Some((&self.exact[i], None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authored::{ArenaBase, AuthoredSet, model_upload};
    use crate::cluster_geometry::submission::opaque_material;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn camera_model_import_keeps_shipped_exact_parts_after_arena_relocation() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let kit = eo_assets::kit::KitLibrary::load().unwrap();
        let constants = eo_assets::placement::PlacementConstants::load().unwrap();
        let set =
            AuthoredSet::prepare(&paths.repo_root, &city, &elevation, &kit, &constants).unwrap();
        let opaque = |id: u32| opaque_material(&set.materials.gpu, id as usize) == Ok(true);
        let budget = Arc::new(AtomicUsize::new(OFFERS));
        let mut placements = BTreeSet::new();
        let mut roster = Roster::with_camera(&[], 1);

        // Real exterior models seen by the facade and Folsom camera routes.
        for name in ["sf-building-261137070", "sf-building-118229926"] {
            let i = set.buildings.iter().position(|b| b.id == name).unwrap();
            let building = &set.buildings[i];
            let (model, _) =
                eo_assets::load_model(&paths.repo_root, None, &building.asset).unwrap();
            let arena = ArenaBase {
                vertex: 700,
                index: 900,
                object: 500,
            };
            let first = arena.index + building.slot.index_offset;
            let owner = arena.object + building.slot.object_offset;
            let mut up = model_upload(&set, i, &model, arena, &set.materials.gpu).unwrap();
            let cook = |upload: &crate::authored::ModelUpload| {
                ModelPages::from_model(upload, first, &set.materials, &budget, building, &model)
                    .unwrap()
            };
            let pages = cook(&up);
            let stale = cook(&up);
            assert!(pages.parents.is_empty());
            assert_eq!(budget.load(Ordering::Relaxed), OFFERS);
            let record = u64::from_le_bytes(
                Sha256::digest(building.record_key.as_bytes())[..8]
                    .try_into()
                    .unwrap(),
            );
            assert!(placements.insert(record));
            for o in &mut up.objects {
                o.first_index += 123;
                o.base_vertex += 321;
            }
            let prepare = |objects: &[GpuObject], pages: ModelPages| {
                PendingModel::prepare(
                    owner,
                    objects,
                    &up.vertices,
                    &up.indices,
                    first + 123,
                    Some(pages),
                    opaque,
                )
            };
            let pending = prepare(&up.objects, pages);
            let ids: Vec<_> = pending.parts.iter().map(|(id, _)| *id).collect();
            assert!(ids.len() >= 2, "{name} has no multipart coverage");
            roster.catalog.queue_model(owner, pending);
            for &id in &ids {
                assert!(roster.catalog.registered_asset(id, owner).is_none());
            }
            let ready = roster
                .catalog
                .finish_model(owner, |_| panic!("no ray staging"))
                .unwrap();
            ready.publish(&mut roster, owner, 5);
            let mut materials = BTreeSet::new();
            for &id in &ids {
                let part = (id - owner) as usize;
                let src = &model.parts[part];
                let resolved = building.material_map[src.material as usize];
                let p = roster.catalog.registered_asset(id, owner).unwrap();
                assert_eq!(
                    (p.key.object, p.key.part, p.scene_id),
                    (record, id - owner, id)
                );
                assert_eq!(p.key.source.as_ref(), building.asset.url.as_str());
                assert_eq!(
                    (p.original_material, p.resolved_material),
                    (src.material, resolved)
                );
                assert!(roster.catalog.registered_asset(id, owner + 1).is_none());
                materials.insert(resolved);
                let (live, c) = roster.catalog.rediscovered(id);
                assert_eq!(live, owner);
                assert!(
                    c.mesh
                        .coarse_indices
                        .iter()
                        .copied()
                        .eq((0..src.index_count).step_by(3))
                );
                let status = roster
                    .catalog
                    .cook_status(id, live, &c, ObjectKind::Model)
                    .unwrap();
                assert_eq!(status["path"], "exact_replay");
                let asset = &status["asset"];
                assert_eq!(asset["revision"], building.asset.sha256);
                assert_eq!(asset["material_matches"], true);
                assert_eq!(asset["index_count"], src.index_count);
                assert_eq!(asset["first_index"], first + 123 + src.first_index);
                assert_eq!(asset["upload_sha256"].as_str().unwrap().len(), 64);
            }
            assert!(materials.len() >= 2, "{name} lost the GLB material mapping");
            eprintln!(
                "{name} placement {record:016x} exact parts {} materials {}",
                ids.len(),
                materials.len()
            );

            // Changing one material after the worker signs its upload must
            // leave the whole exact draw intact and retire only its binding.
            let changed = (ids[0] - owner) as usize;
            let o = &mut up.objects[changed];
            o.material = *materials.iter().find(|&&m| m != o.material).unwrap();
            let updated = prepare(&up.objects, stale);
            assert_eq!(updated.parts.len(), ids.len());
            for (id, part) in updated.parts {
                if id == ids[0] {
                    assert_eq!(part.check.reason, "changed_upload");
                    assert!(part.registration.is_none());
                    assert_eq!(part.draw_count(), model.parts[changed].index_count);
                } else {
                    assert!(part.registration.is_some());
                }
            }
        }
    }

    #[test]
    fn camera_model_import_rejects_stale_group_vertex_and_unbaked_pose() {
        let mut object = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 100, 12, 0);
        object.lod_role = LOD_NEAR;
        object.lod_group = 7;
        object.material = 2;
        let mut vertices = [Vertex::zeroed(); 3];
        let indices = [0, 1, 2].repeat(4);
        let mut p = model_primitive("mesh.glb", "placement-1", &"ac".repeat(32), 0, 4, 2).unwrap();
        let binding = Binding::new(p.clone(), &object, 100, &vertices, &indices).unwrap();
        p.rigid = false;
        assert!(Binding::new(p, &object, 100, &vertices, &indices).is_none());
        assert!(binding.matches(&object, 100, &vertices, &indices));
        assert!(!binding.matches(&object, 99, &vertices, &indices));
        object.lod_group += 1;
        assert!(!binding.matches(&object, 100, &vertices, &indices));
        object.lod_group -= 1;
        vertices[2].color ^= 1;
        assert!(!binding.matches(&object, 100, &vertices, &indices));
    }
}
