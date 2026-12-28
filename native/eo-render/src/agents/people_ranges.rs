//! Partition the existing camera opaque commands, once per installed library.
//! Commands sharing an index interval can have separate mesh slots and palettes.
//! The culler already omits claimed heroes. Their separate draws, glass, bore
//! replay, contacts, velocity and shadow lists never use these ranges.

use eo_agents::library::{Library, MAX_MESHES, PHONE_SLAB_NAME};
use eo_agents::{CLASS_PERSON, GpuMesh, M_ATLAS, M_HERO_HEAD, M_PERSON_ROLE_MASK, NO_MESH};
use std::ops::Range;

pub(super) struct Ranges {
    pub(super) early: Vec<Range<u32>>,
    pub(super) late: Vec<Range<u32>>,
}

fn helper(lib: &Library, id: u32) -> bool {
    let m = &lib.meta;
    let helpers = [
        m.phone_model,
        m.contact_model,
        m.dog_model,
        m.dog_puddle_model,
        m.dog_poop_model,
        m.leash_model,
        m.bicycle.as_ref().map(|b| b.index),
    ];
    helpers.contains(&Some(id))
        || m.handheld_prop_models.contains(&id)
        || m.creatures.iter().any(|c| c.model == id)
        || m.driver_cabins.contains_key(&id)
        || m.vehicle_models.values().any(|&v| v == id)
        || m.model_names.get(id as usize).is_some_and(|n| n == PHONE_SLAB_NAME)
}

// All three corners matter. A later primitive or a different provoking
// vertex must not sneak a helper or a non-atlas material into this draw.
fn common_surface(lib: &Library, mesh: &GpuMesh) -> bool {
    if mesh.index_count == 0 || mesh.index_count % 3 != 0 || mesh.glass_count != 0 || mesh.pad[1] == 0 {
        return false;
    }
    let Some(end) = mesh.first_index.checked_add(mesh.index_count) else { return false };
    let Some(indices) = lib.indices.get(mesh.first_index as usize..end as usize) else { return false };
    indices.iter().all(|&raw| {
        let Ok(index) = usize::try_from(i64::from(mesh.base_vertex) + i64::from(raw)) else { return false };
        let Some(vertex) = lib.vertices.get(index) else { return false };
        let Some(mat) = lib.materials.get((vertex.tag & 0xffff) as usize) else { return false };
        // Portrait metrics may occupy base.a. Use the cooked command and
        // material flags for opacity. Alpha cutouts still run in ag_surface.
        // Dye changes only the cloth's pigment. The fitted receiver uses
        // the same opaque material and performs the same cut-out test.
        let role = (mat.flags & M_PERSON_ROLE_MASK) >> eo_agents::M_PERSON_ROLE_SHIFT;
        let dye = if role == eo_agents::M_ROLE_CLOTH { eo_agents::M_RESIDENT_DYE } else { 0 };
        mat.flags & M_ATLAS != 0
            && mat.flags & !(M_ATLAS | M_HERO_HEAD | M_PERSON_ROLE_MASK | dye) == 0
            && role <= eo_agents::M_ROLE_GEAR
            && mat.emissive[3] >= 0.0
            && (mat.layer as usize) < lib.atlases.len()
    })
}

/// Only the split people pipeline may consume this plan. Subway riders use
/// the very same model as pedestrians. The fragment path must still honor
/// ag_rail_rider and omit receiver factors there, plus the usual bore, fade
/// and cutout discards. None leaves the entire suffix in its original draw.
pub(super) fn plan(lib: &Library, split: u32, count: u32) -> Option<Ranges> {
    if count as usize != lib.meshes.len() || lib.meshes.len() > MAX_MESHES || split >= count {
        return None;
    }
    const PERSON: u8 = 1;
    const OTHER: u8 = 2;
    let mut owners = [0u8; MAX_MESHES];
    for (i, model) in lib.models.iter().enumerate() {
        let common = model.class == CLASS_PERSON
            && model.skeleton != eo_agents::rail::RAIL
            && !helper(lib, u32::try_from(i).ok()?);
        for mesh in model.meshes {
            if mesh == NO_MESH {
                continue;
            }
            if mesh >= count || (common && mesh < split) {
                return None;
            }
            owners[mesh as usize] |= if common { PERSON } else { OTHER };
        }
    }

    // One decision per command, including empty slots. Maximal runs keep
    // both lists ordered and bound their combined length by MAX_MESHES.
    let mut result = Ranges { early: Vec::new(), late: Vec::new() };
    for slot in split..count {
        let i = slot as usize;
        let ranges = if owners[i] == PERSON && common_surface(lib, &lib.meshes[i]) {
            &mut result.early
        } else {
            &mut result.late
        };
        if let Some(last) = ranges.last_mut().filter(|r| r.end == slot) {
            last.end += 1;
        } else {
            ranges.push(slot..slot + 1);
        }
    }
    (!result.early.is_empty()).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::{AgentMaterial, AgentVertex, CLASS_CREATURE, CLASS_VEHICLE, GpuModel};

    fn library(count: usize) -> Library {
        let mut lib = Library::default();
        lib.atlases.push(Default::default());
        lib.materials.push(AgentMaterial {
            flags: M_ATLAS,
            layer: 0,
            base: [0.03, 0.01, 0.01, 1.02],
            params: [0.01, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        for pos in [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]] {
            lib.vertices.push(AgentVertex {
                pos,
                tag: eo_agents::tag_with_role(0, 15, eo_agents::M_ROLE_CORNEA_IRIS),
                weights: [255, 0, 0, 0],
                ..Default::default()
            });
        }
        lib.indices.extend([0, 1, 2]);
        lib.meshes.resize(count, GpuMesh { index_count: 3, pad: [0, 55, 0], ..Default::default() });
        lib
    }

    fn owner(class: u32, mesh: u32) -> GpuModel {
        GpuModel { class, meshes: [mesh; 4], joints: 55, ..Default::default() }
    }

    fn partition(lib: &Library, split: u32, expected: &[u32]) {
        let count = lib.meshes.len() as u32;
        let result = plan(lib, split, count).expect("expected a common person draw");
        let complement: Vec<_> = (split..count).filter(|i| !expected.contains(i)).collect();
        for (runs, want) in [(&result.early, expected), (&result.late, complement.as_slice())] {
            assert!(runs.iter().all(|r| r.start < r.end));
            assert!(runs.windows(2).all(|w| w[0].end < w[1].start));
            assert_eq!(runs.iter().cloned().flatten().collect::<Vec<_>>().as_slice(), want);
        }
    }

    #[test]
    fn every_small_mask_and_the_most_fragmented_library_partition_exactly() {
        let mut lib = library(9);
        for mask in 0..256u32 {
            lib.models.clear();
            let mut want = Vec::new();
            for i in 1..9 {
                if mask & (1 << (i - 1)) != 0 {
                    lib.models.push(owner(CLASS_PERSON, i));
                    want.push(i);
                } else if i % 2 == 0 {
                    lib.models.push(owner(CLASS_CREATURE, i));
                } // Remaining slots have no owners.
            }
            if mask == 0 {
                assert!(plan(&lib, 1, 9).is_none());
            } else {
                partition(&lib, 1, &want);
            }
        }
        let mut lib = library(MAX_MESHES);
        let want: Vec<_> = (0..MAX_MESHES as u32).step_by(2).collect();
        lib.models.extend(want.iter().map(|&i| owner(CLASS_PERSON, i)));
        partition(&lib, 0, &want);
        lib.meshes.push(Default::default());
        assert!(plan(&lib, 0, lib.meshes.len() as u32).is_none());
    }

    #[test]
    fn mixed_owners_and_sparse_levels_are_independent_of_model_order() {
        let mut lib = library(7);
        let mut person = owner(CLASS_PERSON, 1);
        person.meshes = [1, NO_MESH, 4, 3];
        lib.models.extend([person, owner(CLASS_PERSON, 3), owner(CLASS_CREATURE, 4),
            owner(CLASS_PERSON, 5), owner(CLASS_VEHICLE, 5)]);
        partition(&lib, 1, &[1, 3]);
        lib.models.reverse();
        partition(&lib, 1, &[1, 3]);
        assert!(plan(&lib, 2, 7).is_none());
        assert!(plan(&lib, 7, 7).is_none());
        assert!(plan(&lib, 1, 6).is_none());
        lib.models.push(owner(CLASS_PERSON, 7));
        assert!(plan(&lib, 1, 7).is_none());
    }

    #[test]
    fn helper_metadata_vetoes_even_an_apparent_person_reference() {
        let mut lib = library(11);
        lib.models.extend((0..11).map(|i| owner(CLASS_PERSON, i)));
        lib.meta.phone_model = Some(1);
        lib.meta.model_names = vec![String::new(); 11];
        lib.meta.model_names[2] = PHONE_SLAB_NAME.into();
        lib.meta.handheld_prop_models.push(3);
        lib.meta.contact_model = Some(4);
        lib.meta.dog_model = Some(5);
        lib.meta.dog_puddle_model = Some(6);
        lib.meta.dog_poop_model = Some(7);
        lib.meta.leash_model = Some(8);
        lib.models[9].skeleton = eo_agents::rail::RAIL;
        lib.meta.vehicle_models.insert("body".into(), 10);
        lib.models.push(owner(CLASS_PERSON, 4));
        partition(&lib, 0, &[0]);
    }

    #[test]
    fn opaque_commands_require_valid_atlas_materials_at_every_index() {
        let mut lib = library(2);
        lib.models.extend([owner(CLASS_PERSON, 0), owner(CLASS_PERSON, 1)]);
        let mut second = lib.materials[0];
        second.flags |= M_HERO_HEAD | (eo_agents::M_ROLE_CLOTH << eo_agents::M_PERSON_ROLE_SHIFT);
        lib.materials.push(second);
        let mut extra = lib.vertices[2];
        extra.tag = eo_agents::tag_with_role(1, 0, eo_agents::M_ROLE_CLOTH);
        lib.vertices.push(extra);
        lib.indices.extend([1, 2, 3, 1, 2, 4]);
        let valid = GpuMesh { first_index: 3, index_count: 6, base_vertex: -1, ..lib.meshes[0] };
        lib.meshes[1] = valid;
        partition(&lib, 0, &[0, 1]);
        lib.materials[1].flags |= eo_agents::M_RESIDENT_DYE;
        partition(&lib, 0, &[0, 1]);
        for flags in [M_ATLAS | eo_agents::M_RESIDENT_DYE, 0, M_ATLAS | eo_agents::M_HEAD, M_ATLAS | eo_agents::F_BLEND,
            M_ATLAS | eo_agents::F_GLASS, M_ATLAS | eo_agents::M_CONTACT, M_ATLAS | eo_agents::M_PAINT] {
            lib.materials[1].flags = flags;
            partition(&lib, 0, &[0]);
        }
        lib.materials[1] = second;
        lib.materials[1].layer = 1;
        partition(&lib, 0, &[0]);
        lib.materials[1] = second;
        for bad in [
            GpuMesh { glass_count: 3, ..valid },
            GpuMesh { first_index: u32::MAX, ..valid },
            GpuMesh { index_count: 0, ..valid },
            GpuMesh { index_count: 5, ..valid },
            GpuMesh { index_count: 9, ..valid },
            GpuMesh { base_vertex: -2, ..valid },
            GpuMesh { base_vertex: i32::MAX, ..valid },
        ] {
            lib.meshes[1] = bad;
            partition(&lib, 0, &[0]);
        }
        lib.meshes[1] = valid;
        lib.vertices[3].tag = 0xffff;
        partition(&lib, 0, &[0]);
    }

    #[test]
    fn live_rig_appended_after_contact_keeps_its_own_camera_slots() {
        let mut lib = library(2);
        lib.models.extend([owner(CLASS_VEHICLE, 0), owner(CLASS_PERSON, 1)]);
        lib.meta.model_names = vec!["body".into(), "original".into()];
        lib.meta.player_model = 1;
        lib.meta.people_models.push(1);
        // a pool's bind is found through its group (`Meta::model_bind`)
        lib.meta.motion.person_group = vec![0; lib.meta.people_models.len()];
        lib.meta.motion.group_bind = vec![vec![[0.; 3]; 55]];
        lib.meta.clip_frames = [1; 4];
        for _ in 0..55 {
            lib.bones.extend([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]);
        }
        lib.add_contact_model();
        assert!(lib.install_player_live_rig().unwrap());
        let player = &lib.models[lib.player_live_rig.as_ref().unwrap().model as usize];
        assert_eq!(player.meshes, [3, 4, 5, 6]);
        let live = lib.meshes[player.meshes[0] as usize];
        assert_eq!(live.first_index, lib.meshes[1].first_index);
        assert_eq!(live.base_vertex, lib.meshes[1].base_vertex);
        assert_eq!(live.pad[2], 1);
        lib.meshes.push(lib.meshes[1]);
        lib.models.push(GpuModel { skeleton: eo_agents::rail::RAIL, ..owner(CLASS_VEHICLE, 7) });
        let split = crate::agents::person_mesh_split(&lib).unwrap();
        assert_eq!(split, 1);
        partition(&lib, split, &[1, 3, 4, 5, 6]);
    }
}
