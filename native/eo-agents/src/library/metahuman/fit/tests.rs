use super::*;
use crate::{GpuModel, CLASS_PERSON, library::Library, wardrobe::Generator};
use std::path::PathBuf;

fn base(vehicle_poses: bool) -> Library {
    let mut lib = Library::default();
    lib.generator = Some(Generator::new(42));
    // A vehicle may already have a palette. Check that offsets are in
    // matrices, not bytes or rows, even when starting away from zero.
    lib.bones.resize(7 * 3, [0.; 4]);
    crate::humans::bake(&mut lib, vehicle_poses, true);
    lib.models.push(GpuModel {
        class: CLASS_PERSON, joints: 55, skeleton: 7, ..Default::default()
    });
    lib.meta.people_models.push(0);
    lib.meta.family_heights.push(1.75);
    lib.meta.model_names.push("base".into());
    lib.meta.motion.person_group.push(0);
    lib
}

fn optional() -> Option<(PathBuf,PathBuf)> {
    let Some(dir) = std::env::var_os("EO_METAHUMAN_FIT") else {
        eprintln!("skipping optional source measurements");
        return None;
    };
    Some((std::env::var_os("EO_METAHUMAN_ACTOR").expect("supply corresponding actor pack").into(),dir.into()))
}

#[test]
fn metahuman_fit_preserves_generator_and_routes_all_tiers() {
    let Some((root,dir)) = optional() else {return};
    for vehicles in [false,true] {
        let source = base(vehicles);
        let old_bind = source.meta.motion.group_bind.clone();
        let old_rows = source.bones.clone();
        let old_frames = source.meta.clip_frames;
        let old_offsets = source.meta.clip_base;
        let lib = source.with_metahuman_fit(&root,&dir).unwrap();
        assert_eq!(lib.meta.motion.group_bind,old_bind);
        assert_eq!(lib.meta.people_models,[0]);
        assert_eq!(lib.meta.motion.person_group,[0]);
        assert_eq!(lib.meta.clip_frames,old_frames);
        assert_eq!(lib.meta.clip_base,old_offsets);
        assert_eq!(&lib.bones[..old_rows.len()],old_rows);
        let cast = lib.meta.metahuman_actor.as_ref().unwrap();
        assert!(cast.actor_bind(0).is_none());
        assert!(cast.fit_sha256.is_some());
        let id = cast.models[0];
        let bind = cast.actor_bind(id).unwrap();
        let model = lib.models[id as usize];
        assert_eq!(model.skeleton as usize * 3,old_rows.len());
        assert_eq!(lib.bones.len(),old_rows.len()+old_frames.iter().sum::<u32>() as usize * 55 * 3);
        for mesh in model.meshes {
            assert_eq!(lib.meshes[mesh as usize].pad[..2],[model.skeleton,55]);
        }
        let hero = lib.meta.hero_models.iter().find(|h| h.model==id).unwrap();
        for (p,eye) in [(bind[7],hero.eye_left),(bind[8],hero.eye_right)] {
            assert!(Vec3::from(p).distance(Vec3::from_slice(&eye)) < 0.005);
        }
        assert!(hero.has_morphs && hero.face_tri_count > 0 && !cast.eye_overlay(model.meshes[0]).is_empty());
        assert_eq!(lib.strand_grooms[hero.default_grooms[0] as usize].attach_tri_count,hero.face_tri_count);
        eprintln!("fit {:?} frames {:?}, {:?} triangles, {} vertices, {} deltas", cast.fit_sha256, old_frames,
            model.meshes.map(|i| lib.meshes[i as usize].index_count/3),hero.vertex_count,lib.morph_deltas.len());
    }
}
