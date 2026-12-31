use super::*;
use crate::{library::Library, wardrobe::Generator};
use std::path::PathBuf;

fn base(vehicle_poses: bool) -> Library {
    let mut lib = Library::default();
    lib.generator = Some(Generator::new(42));
    // A vehicle may already have a palette. Check that offsets are in
    // matrices, not bytes or rows, even when starting away from zero.
    lib.bones.resize(7 * 3, [0.; 4]);
    crate::humans::bake(&mut lib, vehicle_poses);
    lib.meta.reference_palette = 7;
    lib
}

fn optional() -> Option<(PathBuf,PathBuf)> {
    let Some(dir) = std::env::var_os("EO_METAHUMAN_FIT") else {
        eprintln!("skipping optional source measurements");
        return None;
    };
    Some((std::env::var_os("EO_METAHUMAN_ACTOR").expect("supply corresponding actor pack").into(),dir.into()))
}

fn assert_live_knees(lib: &Library, model: u32, registered: bool) {
    use crate::{HERO_FLAG_KNEES, HERO_MAX_JOINTS, feed::player_body,
                pose_pool::{LiveHeroRequest, LivePosePool}};
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    assert_eq!(cast.knee_rig(model).is_some(), registered);
    let model_mesh = lib.models[model as usize];
    let full = lib.meshes[model_mesh.meshes[0] as usize].base_vertex as usize;
    let next = lib.meshes[model_mesh.meshes[1] as usize].base_vertex as usize;
    let live = lib.meshes[cast.portrait_mesh_for(model).unwrap() as usize].base_vertex as usize;
    let mut seen = std::collections::BTreeSet::new();
    let mut counts = [0; 2];
    for (index, weight) in cast.knee_weights() {
        let i = index as usize;
        assert!(seen.insert(i));
        assert!((full..next).contains(&i) || i >= live);
        counts[usize::from(i >= live)] += 1;
        assert_eq!(lib.hero_extra[i].morph_vertex, u32::MAX);
        assert!(lib.vertices[i].joints.iter().all(|&joint| joint < 55));
        assert_eq!(weight.weights.iter().map(|&w| w as u16).sum::<u16>(), 255);
        assert!(weight.joints.iter().all(|&joint| joint < 63));
    }
    if registered {
        assert!(counts[0] > 1000 && counts[1] > 50 && counts[1] < counts[0], "{counts:?}");
        // A stale table still passes a body-role check after two reduced
        // vertices are exchanged. Reject it before a pose reaches the GPU.
        cast.validate_knee_vertices(lib).unwrap();
        let mut stale = cast.clone();
        let rows = &mut stale.fitted.get_mut(&model).unwrap().knees.as_mut().unwrap().vertices;
        let a = rows.iter().position(|&(i, _)| i as usize >= live).unwrap();
        let b = rows.iter().position(|&(i, _)| i as usize >= live
            && lib.vertices[i as usize].pos != lib.vertices[rows[a].0 as usize].pos).unwrap();
        (rows[a].1, rows[b].1) = (rows[b].1, rows[a].1);
        let err = stale.validate_knee_vertices(lib).unwrap_err();
        assert!(err.to_string().contains("stale knee binding"));
    } else {
        assert_eq!(counts, [0; 2]);
    }
    let mut pool = LivePosePool::new(1);
    let mut moved = false;
    for tick in 0..40 {
        let time = tick as f64 / 60.;
        let z = time * 1.3;
        let mut agent = player_body(lib, [0., 0., z], 0., 1.3, z / 1.43, time).unwrap();
        agent.flags = 0;
        agent.model = model;
        agent.scale = lib.meta.model_scale(model) as f32;
        let request = LiveHeroRequest {
            citizen_key: 42, agent_index: 0, agent: &agent, rich: None,
            region_origin: [0.; 2], dist_to_cam: 1.14, seated_wheel_local: None,
            seated_steer_rad: 0., ev100: 14., cold_fog: 0., rain_wetness: 0.,
            wind_world: Vec3::ZERO, emit_strands: false, pose_override: None,
        };
        let (frame, _) = pool.evaluate(lib, &[request], time, |_, _| 0.);
        assert_eq!(frame.live_bones.len(), HERO_MAX_JOINTS * 3);
        let info = frame.instances[0].rig_info;
        assert_eq!(info[1], 55);
        assert_eq!(info[3] & HERO_FLAG_KNEES != 0, registered);
        if let Some(knees) = cast.knee_rig(model) {
            let rows = knees.evaluate(&frame.live_bones[..165]).unwrap();
            assert_eq!(frame.live_bones[165..189], rows);
            moved |= rows.iter().any(|row| row[3].abs() > 0.001);
        }
    }
    assert_eq!(moved, registered);
}

#[test]
fn metahuman_authored_actor_needs_the_matching_bind_and_keeps_measured_size() {
    let Some(root) = std::env::var_os("EO_METAHUMAN_STUDIES").map(PathBuf::from) else {
        eprintln!("skipping optional paired source solves");
        return;
    };
    let mut origins = std::collections::BTreeSet::new();
    let mut fits = std::collections::BTreeSet::new();
    let mut heights = Vec::new();
    for (name, other, male) in [("female", "male", false), ("male", "female", true)] {
        let pack = root.join(name);
        let actor = pack.join("actor");
        let profile = pack.join("fit");
        let raw = std::fs::read(profile.join("surface.bin")).unwrap();
        assert_eq!(raw.len(), BIND);
        let pivots = raw.chunks_exact(12).map(|s| xyz(s).to_array()).collect::<Vec<_>>();
        assert!(base(false).with_metahuman_actor(&actor).is_err());
        assert!(base(false).with_metahuman_fit(&actor, &root.join(other).join("fit")).is_err());
        let mut proof: serde_json::Value =
            serde_json::from_slice(&std::fs::read(actor.join("1/provenance.json")).unwrap()).unwrap();
        let hash = hex_digest(&std::fs::read(actor.join("cast.json")).unwrap());
        proof["inputs"]["authored_rest"]["bind_sha256"] = "ba".repeat(32).into();
        assert!(Fit::read(&profile, &hash, &pivots, &proof).is_err());
        let source = base(false);
        let original = source.bones.clone();
        let lib = source.with_styled_portrait(&actor, Some(&profile), true, crate::PortraitHair::Source).unwrap();
        let cast = lib.meta.metahuman_actor.as_ref().unwrap();
        let model = cast.models[0];
        assert_eq!(cast.source_male(0), Some(male));
        assert_live_knees(&lib, model, profile.join("knees.bin").exists());
        origins.insert(cast.source_head(0).unwrap().to_owned());
        fits.insert(cast.fitted_head(0).unwrap().to_owned());
        assert_eq!(cast.actor_bind(model).unwrap(), pivots);
        assert_eq!(lib.meta.model_scale(model), eo_data::groundscale::people());
        assert_eq!(&lib.bones[..original.len()], original);
        heights.push(cast.stature_for(model).unwrap());
        assert_fitted_distant_surfaces(&lib, lib.models[model as usize].meshes, &pivots);
    }
    assert_eq!(origins.len(), 1);
    assert_eq!(fits.len(), 2);
    assert!(heights[1] - heights[0] > 0.10);
}

#[test]
fn metahuman_ensemble_keeps_each_pose_and_vertex_map_on_its_own_model() {
    use std::collections::BTreeSet;
    use crate::library::metahuman::expressions::PAIR_KEYS;
    let Some(root) = std::env::var_os("EO_METAHUMAN_ENSEMBLE").map(PathBuf::from) else {
        eprintln!("skipping optional assembled portrait studies");
        return;
    };
    let actor = root.join("actor");
    let fit = root.join("fit");
    let style = crate::PortraitHair::Source;
    assert!(base(false).with_styled_portrait(&actor, None, true, style).is_err());
    assert!(base(false).with_styled_portrait(&actor, Some(&fit.join("1")), true, style).is_err());
    let lib = base(false).with_styled_portrait(&actor, Some(&fit), true, style).unwrap();
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let count = cast.models.len();
    assert!((2..=8).contains(&count));
    let index = Ensemble::read(&fit, &cast.manifest_sha256, count).unwrap();
    assert_eq!(cast.fit_sha256.as_deref(), Some(index.digest.as_str()));
    assert_eq!(cast.models, lib.meta.people_models);
    assert_eq!(cast.models[0], lib.meta.player_model);
    let mut palettes = BTreeSet::new();
    let mut faces = BTreeSet::new();
    for (slot, &id) in cast.models.iter().enumerate() {
        let target = cast.target_index(slot).unwrap();
        let dir = (target + 1).to_string();
        let raw = std::fs::read(fit.join(&dir).join("surface.bin")).unwrap();
        let bind = raw.chunks_exact(12).map(|s| xyz(s).to_array()).collect::<Vec<_>>();
        assert_eq!(bind.len(), 55);
        assert_eq!(cast.actor_bind(id).unwrap(), bind);
        assert_eq!(crate::pose_pool::actor_rest(&lib, id).unwrap().bind.as_slice(), bind);
        assert_eq!(lib.meta.model_scale(id), eo_data::groundscale::people());
        assert_eq!(cast.portrait_hair_for(id), Some(index.hair(target)));
        assert!(faces.insert(cast.fitted_head(slot).unwrap().to_owned()));
        let model = lib.models[id as usize];
        assert!(palettes.insert(model.skeleton));
        for mesh in model.meshes {
            assert_eq!(lib.meshes[mesh as usize].pad[..2], [model.skeleton, 55]);
        }
        let [lod0, lod1, lod2, _] = model.meshes.map(|m| lib.meshes[m as usize].base_vertex as usize);
        let sources = cast.actor_lod1_sources(id).unwrap();
        assert_eq!(sources.len(), lod2 - lod1);
        for (i, &source) in sources.iter().enumerate() {
            assert!((source as usize) < lod1 - lod0);
            let original = &lib.vertices[lod0 + source as usize];
            let reduced = &lib.vertices[lod1 + i];
            assert_eq!(original.pos, reduced.pos);
        }
        let (span, trace) = cast.reduced_trace(id).unwrap();
        assert_eq!(trace.len(), sources.len());
        assert!(trace.iter().all(|&j| j < span));
        let live = cast.portrait_mesh_for(id).unwrap();
        assert_eq!(lib.meshes[live as usize].pad[..2], [model.skeleton, 55]);
        assert!(cast.speech_rig_for(id));
        let expression = std::fs::read(actor.join(dir).join("expressions.eoa")).unwrap();
        super::super::actions::measured::assert_fitted_action_surfaces(&lib, id, lod0..lod1);
        if expression.starts_with(b"EOA2") {
            let mut found = [0usize; 3];
            for v in &lib.hero_extra[lod0..lod1] {
                let Some(header) = lib.morph_headers.get(v.morph_vertex as usize) else { continue };
                let start = header.delta_offset as usize;
                for d in &lib.morph_deltas[start..start + header.delta_count as usize] {
                    let (key, p, n) = crate::morphs::unpack_morph_delta(*d);
                    if let Some(k) = PAIR_KEYS.iter().position(|&k| k == key as usize) {
                        assert!(p.is_finite() && n.is_finite());
                        found[k] += 1;
                    }
                }
            }
            assert!(found.iter().all(|&n| n > 1000), "missing speech pairs {found:?}");
        }
        assert_fitted_distant_surfaces(&lib, model.meshes, &bind);
    }
    assert!(cast.actor_bind(u32::MAX).is_none());
    assert!(cast.reduced_trace(u32::MAX).is_none());
    cast.validate_knee_vertices(&lib).unwrap();
}

fn assert_paired_eye_charts(lib: &Library) {
    use std::collections::{HashMap, HashSet};
    let lead = lib.meta.metahuman_actor.as_ref().unwrap();
    let crowd = lib.meta.metahuman_crowd.as_ref().unwrap();
    let donor = lead.models[0];
    assert_eq!(lead.optical_source(donor), Some(donor));
    let source = lib.meta.hero_models.iter().find(|h| h.model == donor).unwrap();
    let range = source.base_vertex as usize..(source.base_vertex + source.vertex_count) as usize;
    let mut chart = HashMap::new();
    let mut ordinary = HashSet::new();
    let mut materials = [None; 2];
    for i in range {
        let ex = lib.hero_extra[i];
        if !matches!(ex.attrs, [156, _, _, 0x54 | 0x55]) { continue; }
        let v = lib.vertices[i];
        let role = crate::vertex_role(v.tag);
        chart.insert((v.joints[0], ex.hd_uv), v.uv);
        ordinary.insert((v.joints[0], v.uv));
        materials[(role - 4) as usize] = Some(v.tag & 0xffff);
    }
    assert_eq!(chart.len(), 1604);
    for &model in &crowd.models {
        assert_eq!(crowd.optical_source(model), Some(donor));
        let hero = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
        let (skin, body) = crate::people::unpack_hd_layer(hero.hd_head_layer);
        assert_eq!(body, source.hd_head_layer);
        assert_ne!(skin, body);
        let levels = lib.models[model as usize].meshes;
        let live = crowd.portrait_mesh_for(model);
        for id in levels.into_iter().chain(live) {
            let mesh = lib.meshes[id as usize];
            let close = id == levels[0] || Some(id) == live;
            let first = mesh.first_index as usize;
            let mut eyes = HashSet::new();
            for &index in &lib.indices[first..first + mesh.index_count as usize] {
                let i = mesh.base_vertex as usize + index as usize;
                let v = lib.vertices[i];
                let role = crate::vertex_role(v.tag);
                if !matches!(role, 4 | 5) { continue; }
                assert_eq!(Some(v.tag & 0xffff), materials[(role - 4) as usize]);
                if close {
                    let ex = lib.hero_extra[i];
                    assert_eq!(ex.attrs[0], 156);
                    assert_eq!(ex.attrs[3], 0x50 | role as u8);
                    let key = (v.joints[0], ex.hd_uv);
                    assert_eq!(chart[&key], v.uv);
                    eyes.insert(key);
                } else {
                    // A collapsed ordinary triangle can toggle one UNORM16 bit.
                    // No reduced vertex may wander outside the donor chart.
                    let [u, w] = v.uv;
                    assert!([[u, w], [u ^ 1, w], [u, w ^ 1], [u ^ 1, w ^ 1]]
                        .into_iter().any(|uv| ordinary.contains(&(v.joints[0], uv))));
                }
            }
            if close { assert_eq!(eyes.len(), chart.len()); }
        }
    }
}

// Check the actual uploaded bytes, including non-face islands and channels
// that share an RGBA row with the transferred surface.
fn assert_resident_surfaces(lib: &Library, crowd: &std::path::Path, paired: bool) {
    const PLANE: usize = 256 * 256 * 4;
    let cast = lib.meta.metahuman_crowd.as_ref().unwrap();
    let first = lib.atlases.len() - cast.target_count();
    for slot in 0..cast.target_count() {
        let raw = std::fs::read(crowd.join((slot + 1).to_string()).join("crowd.rgba")).unwrap();
        assert_eq!(raw.len(), 3 * PLANE);
        let target = &lib.atlases[first + slot].maps;
        let mut changed = 0;
        for i in (0..PLANE).step_by(4) {
            let texel = |m: &[u8]| <[u8; 4]>::try_from(&m[i..i + 4]).unwrap();
            let original: [[u8; 4]; 3] = std::array::from_fn(|plane| texel(&raw[plane * PLANE..]));
            let actual = target.each_ref().map(|map| texel(map));
            if original == actual {
                continue;
            }
            assert!(paired && i / 4 % 256 < 128 && i / 4 / 256 < 192);
            let donor = &lib.atlases[first - 1].maps;
            let mut expected = original;
            expected[1][..2].copy_from_slice(&donor[1][i..i + 2]);
            expected[2][1] = donor[2][i + 1];
            assert_eq!(actual, expected, "resident {slot}, texel {}", i / 4);
            changed += 1;
        }
        if paired {
            assert!(changed > 20_000, "resident {slot} restored only {changed} texels");
        }
    }
}

#[test]
fn metahuman_crowd_fits_one_look_per_head_and_keeps_the_player() {
    use crate::PortraitHair;
    let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD").map(PathBuf::from) else {
        eprintln!("skipping optional resident pack");
        return;
    };
    let actor = optional();
    for mixed in [false, true] {
        let mut lib = base(true);
        let player = lib.meta.player_model;
        if mixed {
            let Some((root, fit)) = &actor else { continue };
            lib = lib.with_styled_portrait(root, Some(fit), true, PortraitHair::Bun).unwrap();
        }
        let old_layers = lib.hd_heads.len();
        let lib = lib.with_local_crowd(&crowd, PortraitHair::Varied, mixed, mixed.then_some(42)).unwrap();
        assert_resident_surfaces(&lib, &crowd, mixed);
        let cast = lib.meta.metahuman_crowd.as_ref().unwrap();
        let heads = cast.target_count();
        assert_eq!(cast.models.len(), heads);
        assert_eq!(lib.meta.player_model, player);
        assert_eq!(&lib.meta.people_models[cast.first_pool..], cast.models);
        assert_eq!(cast.first_pool, usize::from(mixed));
        assert_eq!(lib.meta.people_models.len(), lib.meta.motion.person_group.len());
        assert_eq!(lib.meta.people_models.len(), lib.meta.family_heights.len());
        assert_eq!(lib.hd_heads.len(), old_layers + if mixed { 1 } else { heads });
        assert_eq!(lib.meta.metahuman_actor.is_some(), mixed);
        let fitted: std::collections::BTreeSet<_> = (0..heads).map(|slot| cast.fitted_head(slot).unwrap()).collect();
        assert_eq!(fitted.len(), heads);
        if let Some(lead) = &lib.meta.metahuman_actor {
            assert_paired_eye_charts(&lib);
            let matches: Vec<_> = (0..heads).filter(|&slot| cast.shares_face(slot, lead)).collect();
            assert_eq!(matches.len(), 1);
            assert_eq!(cast.fitted_head(matches[0]), lead.fitted_head(0));
            assert_eq!(cast.source_head(matches[0]), lead.source_head(0));
            assert_eq!(lead.portrait_hair_for(player), Some(PortraitHair::Bun));
        }
        for (slot, &model) in cast.models.iter().enumerate() {
            assert_eq!(cast.target_index(slot), Some(slot));
            let live = cast.portrait_mesh_for(model);
            assert_eq!(live.is_some(), mixed);
            assert_eq!(crate::pose_pool::portrait_speech_rig(&lib, model), mixed);
            if let Some(id) = live {
                let reduced = lib.meshes[id as usize];
                assert!((1..=24_000).contains(&(reduced.index_count / 3)));
                assert!(reduced.index_count < lib.meshes[lib.models[model as usize].meshes[0] as usize].index_count);
            }
            assert_eq!(cast.head_tile(model), mixed.then_some(slot as u32));
            assert_eq!(crate::rig::adult_pool(&lib, model), Some(cast.first_pool + slot));
            assert_eq!(lib.meta.motion.person_group[cast.first_pool + slot],
                lib.meta.motion.person_group[cast.first_pool]);
            let meshes = lib.models[model as usize].meshes;
            let triangles = meshes.map(|m| lib.meshes[m as usize].index_count / 3);
            for (n, budget) in triangles[1..].iter().zip([14000, 3600, 900]) {
                assert!((1..=budget).contains(n), "resident {slot} triangles {triangles:?}");
            }
            let source = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
            let (skin, body) = crate::people::unpack_hd_layer(source.hd_head_layer);
            assert_eq!(skin as usize, if mixed { old_layers } else { slot });
            let maps = &lib.hd_heads[skin as usize];
            assert_eq!(maps.res, if mixed { 4096 } else { 1024 });
            assert!(maps.body_albedo_bc3.is_empty());
            if body != skin {
                assert!(mixed && body < skin);
                assert!(!lib.hd_heads[body as usize].body_albedo_bc3.is_empty());
            }
            assert_eq!(cast.portrait_hair_for(model), Some(super::super::portrait_cut(PortraitHair::Varied, slot)));
        }
    }
}

#[test]
fn metahuman_profiles_reuse_binds_motions_and_clothing_at_the_requested_height() {
    use crate::{PortraitHair, humans::Build};
    let Some((root, fit)) = optional() else { return };
    let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD").map(PathBuf::from) else {
        eprintln!("skipping optional resident pack");
        return;
    };
    let lib = base(true);
    let player = lib.meta.player_model;
    let bind = lib.meta.motion.group_bind.clone();
    let frames = lib.meta.clip_frames;
    let bones = lib.bones.clone();
    let build = Build { height_m: 1.53, hips: 0.6, shoe: -0.5, ..Build::starting(true) };
    let lib = lib.with_portrait_build(&root, Some(&fit), true, PortraitHair::Lob.into(), Some(build)).unwrap();
    let lib = lib.with_local_crowd(&crowd, PortraitHair::All, true, Some(37)).unwrap();
    assert_eq!(lib.meta.player_model, player);
    assert_eq!(lib.meta.motion.group_bind, bind);
    assert_eq!(lib.meta.clip_frames, frames);
    assert_eq!(&lib.bones[..bones.len()], bones);
    let lead = lib.meta.metahuman_actor.as_ref().unwrap();
    let model = lead.models[0];
    assert_eq!(lead.build_for(model), Some(build));
    assert_eq!(lead.portrait_hair_for(model), Some(PortraitHair::Lob));
    if eo_data::stature::real() {
        let h = lead.stature_for(model).unwrap() * lead.scale_for(model).unwrap();
        assert!((h - build.height_m * eo_data::groundscale::people() as f32).abs() < 1e-5);
    }
    let residents = lib.meta.metahuman_crowd.as_ref().unwrap();
    for (slot, &id) in residents.models.iter().enumerate() {
        let face = residents.faces[residents.target_index(slot).unwrap()].as_ref().unwrap();
        let index = 1 + (face.identity.saturating_sub(1) % 23) as usize;
        let profile = residents.build_for(id).unwrap();
        assert_eq!(profile, Build::seeded(37, index));
        let person = lib.meta.hero_models.iter().find(|p| p.model == id).unwrap();
        assert_eq!(person.is_male, profile.frame < 0.);
        assert_eq!(lib.models[id as usize].joints, 55);
        assert_eq!(lib.models[id as usize].skeleton, lib.meta.reference_palette);
        for (mesh, cap) in lib.models[id as usize].meshes[1..].iter().zip([14_000, 3_600, 900]) {
            assert!((1..=cap).contains(&(lib.meshes[*mesh as usize].index_count / 3)));
        }
    }
}

#[test]
fn metahuman_crowd_network_births_keep_their_appearance_across_clients() {
    use crate::feed::{Feeder, Ground};
    use crate::library::{CookOptions, PeopleSource};
    use crate::{PortraitHair};
    use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE, WalkerLook};
    use eo_sim::world::Frame;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    let Some((actor, fit)) = optional() else { return };
    let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD").map(PathBuf::from) else {
        eprintln!("skipping optional resident pack");
        return;
    };
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut lib = Library::load_opts(&root, None, &PeopleSource::MetaHuman, CookOptions {
        vehicle_poses: true,
        ..Default::default()
    }).unwrap();
    lib.generator = Some(Generator::new(42));
    let lib = lib.with_styled_portrait(&actor, Some(&fit), true, PortraitHair::Bun).unwrap();
    let lib = Arc::new(lib.with_local_crowd(&crowd, PortraitHair::Varied, true, Some(42)).unwrap());
    let fitted = lib.meta.metahuman_crowd.as_ref().unwrap();
    let portrait = lib.meta.metahuman_actor.as_ref().unwrap();
    let draw = |block: u32, reverse: bool, eye: f32| {
        let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
        feed.context.cam_pos = [0., 1.65, eye];
        let mut region = AgentBuffer::default();
        // Four by four nearby pages straddling the 65535-to-1 origin seam.
        for i in 0..10_000u32 {
            let n = if reverse { 9_999 - i } else { i };
            let page = n % 16;
            let origin = 1 + ((page % 4) + 255 * (page / 4) + 65535 - 512) % 65535;
            let id = ((block + page) << 16) | (n / 16);
            let birth = (origin << 16) | (n / 16);
            region.walker_looks.push(WalkerLook { id, birth, cast_page: page == 0 });
            region.walkers.push(AgentInstance {
                id,
                kind: KIND_WALKER_BASE,
                pos: [(n % 20) as f32, 0., -((n / 20) as f32)],
                ..Default::default()
            });
        }
        let births: BTreeMap<_, _> = region.walker_looks.iter().map(|w| (w.id, w.birth)).collect();
        let mut out = Vec::new();
        feed.build(&Frame { regions: vec![region], ..Default::default() }, &mut out);
        feed.walker_slots.iter().map(|slot| {
            let a = out[slot.index];
            (births[&(slot.id as u32)], (a.model, !a.color & 0x00ff_ffff, a.scale.to_bits()))
        }).collect::<BTreeMap<_, _>>()
    };
    let first = draw(30, false, 1.);
    assert_eq!(first.len(), 10_000);
    assert_eq!(first.values().collect::<BTreeSet<_>>().len(), first.len());
    let models: BTreeSet<_> = first.values().map(|v| v.0).collect();
    let expected: BTreeSet<_> = (0..lib.meta.resident_count())
        .map(|k| lib.meta.people_models[lib.meta.resident_pool(k).unwrap()])
        .chain(std::iter::once(portrait.models[0])).collect();
    assert_eq!(models, expected);
    for (slot, model) in fitted.models.iter().enumerate() {
        assert_eq!(models.contains(model), !fitted.shares_face(slot, portrait));
    }
    assert_eq!(first.values().filter(|v| v.0 == portrait.models[0]).count(), 1);
    for other in [draw(190, true, 20.), draw(470, false, 1.)] {
        assert_eq!(other.len(), first.len());
        for (birth, appearance) in &first {
            assert_eq!(other[birth], *appearance, "birth {birth}");
        }
    }
}

#[test]
fn metahuman_profiled_walkers_keep_fitted_faces_from_the_street_to_a_closeup() {
    use crate::feed::{Feeder, Ground};
    use crate::library::{CookOptions, PeopleSource};
    use crate::{PortraitHair};
    use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE};
    use eo_sim::world::Frame;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    let Some((actor, fit)) = optional() else { return };
    let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD").map(PathBuf::from) else {
        eprintln!("skipping optional resident pack");
        return;
    };
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut lib = Library::load_opts(&root, None, &PeopleSource::MetaHuman, CookOptions {
        profile_arms: true,
        vehicle_poses: true,
        ..Default::default()
    }).unwrap();
    lib.generator = Some(Generator::new(42));
    let lib = lib.with_styled_portrait(&actor, Some(&fit), true, PortraitHair::Waves).unwrap();
    let lib = Arc::new(lib.with_local_crowd(&crowd, PortraitHair::All, true, Some(42)).unwrap());
    let residents = lib.meta.metahuman_crowd.as_ref().unwrap();
    let portrait = lib.meta.metahuman_actor.as_ref().unwrap();
    let expected = residents.models.iter().enumerate()
        .filter(|(i, _)| !residents.shares_face(*i, portrait))
        .map(|(_, &id)| id).collect::<BTreeSet<_>>();
    let draw = |eye: f32, reverse: bool| {
        let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
        feed.context.cam_pos = [0., 1.65, eye];
        feed.context.local_cast = Some(Arc::from([]));
        let mut region = AgentBuffer::default();
        for i in 1..=500 {
            region.walkers.push(AgentInstance {
                id: if reverse { 501 - i } else { i },
                kind: KIND_WALKER_BASE,
                pos: [0., 0., -2.],
                ..Default::default()
            });
        }
        let mut out = Vec::new();
        feed.build(&Frame { regions: vec![region], ..Default::default() }, &mut out);
        feed.walker_slots.iter().map(|slot| {
            let a = out[slot.index];
            (slot.id, (a.model, !a.color & 0x00ff_ffff, a.scale.to_bits()))
        }).collect::<BTreeMap<_, _>>()
    };
    let near = draw(0., false);
    assert_eq!(near.len(), 500);
    assert_eq!(near.values().map(|v| v.0).collect::<BTreeSet<_>>(), expected);
    assert_eq!(near.values().collect::<BTreeSet<_>>().len(), near.len());
    assert_eq!(near, draw(80., true));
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
        assert!(cast.actor_bind(u32::MAX).is_none());
        assert!(cast.fit_sha256.is_some());
        let id = cast.models[0];
        let bind = cast.actor_bind(id).unwrap();
        let model = lib.models[id as usize];
        assert!(cast.actor_lod1_sources(u32::MAX).is_none());
        let sources = cast.actor_lod1_sources(id).unwrap();
        let lod0 = lib.meshes[model.meshes[0] as usize].base_vertex as usize;
        let lod1 = lib.meshes[model.meshes[1] as usize].base_vertex as usize;
        let lod2 = lib.meshes[model.meshes[2] as usize].base_vertex as usize;
        assert_eq!(sources.len(), lod2 - lod1);
        for (&source, &vertex) in sources.iter().zip(&lib.vertices[lod1..lod2]) {
            assert!((source as usize) < lod1 - lod0);
            let mut original = lib.vertices[lod0 + source as usize];
            for axis in 0..2 {
                assert!(vertex.uv[axis].abs_diff(original.uv[axis]) <= 1);
            }
            original.uv = vertex.uv;
            assert_eq!(vertex, original);
        }
        assert_eq!(model.skeleton as usize * 3,old_rows.len());
        assert_eq!(lib.bones.len(),old_rows.len()+old_frames.iter().sum::<u32>() as usize * 55 * 3);
        for mesh in model.meshes {
            assert_eq!(lib.meshes[mesh as usize].pad[..2],[model.skeleton,55]);
        }
        // Find each shoe independently of the simplifier. The live contact solver
        // measures cloth carrying the full packed weight of one foot and toe pair.
        use crate::pose_pool::{J_L_FOOT, J_L_TOE, J_R_FOOT, J_R_TOE};
        let support = |v: &crate::AgentVertex| {
            if crate::vertex_role(v.tag) != crate::M_ROLE_CLOTH {
                return None;
            }
            [[J_L_FOOT, J_L_TOE], [J_R_FOOT, J_R_TOE]].iter().position(|pair| {
                let mut weight = 0u16;
                for (joint, w) in v.joints.into_iter().zip(v.weights) {
                    if pair.contains(&usize::from(joint)) {
                        weight += u16::from(w);
                    }
                }
                weight == 255
            })
        };
        let shoes = model.meshes.map(|mesh| {
            let m = lib.meshes[mesh as usize];
            let indices = &lib.indices[m.first_index as usize..][..m.index_count as usize];
            let mut sides = [Vec::new(), Vec::new()];
            for tri in indices.chunks_exact(3) {
                let vertices = [0, 1, 2].map(|i| lib.vertices[m.base_vertex as usize + tri[i] as usize]);
                let Some(side) = support(&vertices[0]) else { continue };
                if vertices[1..].iter().any(|v| support(v) != Some(side)) {
                    continue;
                }
                // Ignore vertex numbers and cyclic rotation, retain winding and multiplicity.
                let [a, b, c] = vertices.map(|v| (v.pos.map(f32::to_bits), v.joints, v.weights));
                sides[side].push([a, b, c].min([b, c, a]).min([c, a, b]));
            }
            for side in &mut sides {
                side.sort_unstable();
            }
            sides
        });
        eprintln!("fit vehicles={vehicles}, LOD0..3 triangles {:?}, shoes [left, right] {:?}",
            model.meshes.map(|i| lib.meshes[i as usize].index_count / 3),
            shoes.each_ref().map(|pair| [pair[0].len(), pair[1].len()]));
        for (side, name) in ["left", "right"].into_iter().enumerate() {
            let source = &shoes[0][side];
            assert!(!source.is_empty(), "missing indexed {name} shoe at LOD0");
            for (level, pair) in shoes.iter().enumerate().skip(1) {
                assert!(&pair[side] == source,
                    "LOD {level} changed {name} shoe triangles or skin weights ({} vs {})",
                    pair[side].len(), source.len());
            }
        }
        // Compare the actual indexed skin and garment including joint weights.
        use crate::pose_pool::{J_HEAD, J_NECK};
        let neck_top = (bind[J_NECK][1] + bind[J_HEAD][1]) * 0.5;
        let surfaces = |level: usize| {
            let m = lib.meshes[model.meshes[level] as usize];
            let indices = &lib.indices[m.first_index as usize..][..m.index_count as usize];
            let mut tris = Vec::new();
            let mut neck = Vec::new();
            for tri in indices.chunks_exact(3) {
                let vertices = [0,1,2].map(|i| lib.vertices[m.base_vertex as usize + tri[i] as usize]);
                if vertices.iter().all(|v| matches!(crate::vertex_role(v.tag),
                    crate::M_ROLE_BODY_SKIN | crate::M_ROLE_CLOTH)) {
                    let mut posed = vertices.map(|v| (v.pos.map(f32::to_bits), v.joints, v.weights));
                    let start = (0..3).min_by_key(|&k| posed[k]).unwrap();
                    posed.rotate_left(start);
                    tris.push(posed);
                }
                if vertices.iter().any(|v| {
                    crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN && v.pos[1] <= neck_top
                }) {
                    let mut face = vertices.map(|v| (v.pos.map(f32::to_bits), v.joints, v.weights));
                    let start = (0..3).min_by_key(|&k| face[k]).unwrap();
                    face.rotate_left(start);
                    neck.push(face);
                }
            }
            tris.sort();
            neck.sort();
            (tris, neck)
        };
        let (near, collar) = surfaces(1);
        assert!(!near.is_empty());
        assert!(!collar.is_empty());
        for level in [2,3] {
            let (distant, neck) = surfaces(level);
            assert!(neck == collar, "LOD {level} changed fitted neck triangles");
            assert!(distant == near, "LOD {level} changed fitted surfaces ({} vs {})", distant.len(), near.len());
        }
        let m = lib.meshes[model.meshes[0] as usize];
        let drawn = lib.indices[m.first_index as usize..][..m.index_count as usize].iter()
            .map(|&i| lib.vertices[m.base_vertex as usize + i as usize]);
        let sole = drawn.clone().filter(|v| crate::vertex_role(v.tag) == crate::M_ROLE_CLOTH)
            .map(|v| v.pos[1]).fold(f32::INFINITY, f32::min);
        let crown = drawn.filter(|v| crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN)
            .map(|v| v.pos[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!((cast.crown_y.unwrap() - crown).abs() < 0.001);
        assert!((cast.stature_m.unwrap() - (crown - sole)).abs() < 0.001);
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

// Same support as the contact solver, classified independently from the
// packed joint lanes. Ignore zero influences and merge repeated toe lanes.
fn support_key(v: &crate::AgentVertex) -> Option<(usize, [u32; 3], u8)> {
    use crate::pose_pool::{J_L_FOOT, J_L_TOE, J_R_FOOT, J_R_TOE};
    if crate::vertex_role(v.tag) != crate::M_ROLE_CLOTH {
        return None;
    }
    let sum = |joint: usize| v.joints.into_iter().zip(v.weights)
        .filter(|&(j, _)| usize::from(j) == joint)
        .map(|(_, w)| u16::from(w)).sum::<u16>();
    for (side, (ankle, toe)) in [(J_L_FOOT, J_L_TOE), (J_R_FOOT, J_R_TOE)].into_iter().enumerate() {
        let t = sum(toe);
        if sum(ankle) + t == 255 {
            return Some((side, v.pos.map(f32::to_bits), t as u8));
        }
    }
    None
}

#[test]
fn metahuman_fit_support_classifies_mixed_lanes_without_counting_cuffs() {
    use crate::pose_pool::{J_L_FOOT, J_L_TOE, J_R_FOOT, J_R_TOE};
    let mut v = crate::AgentVertex {
        joints: [J_L_TOE as u8, J_L_FOOT as u8, J_L_TOE as u8, J_R_TOE as u8],
        weights: [15, 195, 45, 0],
        tag: crate::tag_with_role(1, 0, crate::M_ROLE_CLOTH),
        ..Default::default()
    };
    assert_eq!(support_key(&v), Some((0, [0; 3], 60)));
    v.weights = [15, 194, 45, 1];
    assert!(support_key(&v).is_none());
    v.joints[3] = (J_L_FOOT - 1) as u8;
    assert!(support_key(&v).is_none());
    v.joints[1] = J_R_FOOT as u8;
    v.weights = [0, 255, 0, 0];
    assert_eq!(support_key(&v), Some((1, [0; 3], 0)));
    v.tag = crate::tag_with_role(1, 0, crate::M_ROLE_BODY_SKIN);
    assert!(support_key(&v).is_none());
}

// CI can still run the existing optional check. Explicit proof runs must
// fail on missing inputs rather than count a skipped optional fixture.
#[test]
#[ignore = "requires EO_METAHUMAN_ACTOR and EO_METAHUMAN_FIT"]
fn metahuman_fit_indexed_contact_all_tiers_required() {
    let (root, dir) = optional().expect("supply EO_METAHUMAN_FIT with its EO_METAHUMAN_ACTOR");
    check_live_fitted_contact(root, dir);
}

#[test]
fn metahuman_fit_live_rows_plant_the_drawn_shoes_and_retain_the_source_rig() {
    let Some((root, dir)) = optional() else { return };
    check_live_fitted_contact(root, dir);
}

fn check_live_fitted_contact(root: PathBuf, dir: PathBuf) {
    use crate::pose_pool::{LiveHeroRequest, LivePosePool};
    use crate::{CLIP_IDLE, CLIP_PHONE, CLIP_TALK, GpuAgent};
    use glam::Quat;

    let lib = base(false).with_metahuman_fit(&root, &dir).unwrap();
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let id = cast.models[0];
    let bind = cast.actor_bind(id).unwrap();
    let hero = lib.meta.hero_models.iter().find(|h| h.model == id).unwrap();
    let groom = &lib.strand_grooms[hero.default_grooms[0] as usize];
    let vertices = &lib.vertices[hero.base_vertex as usize..][..hero.vertex_count as usize];
    {
        let source = base(false).with_metahuman_actor(&root).unwrap();
        assert!(source.meta.metahuman_actor.as_ref().unwrap().actor_lod1_sources(id).is_none());
        let old = source.meta.hero_models.iter().find(|h| h.model == id).unwrap();
        let original = &source.vertices[old.base_vertex as usize..][..old.vertex_count as usize];
        assert_eq!(vertices.len(), original.len());
        for (a, b) in vertices.iter().zip(original) {
            assert_eq!((a.joints, a.weights, a.uv), (b.joints, b.weights, b.uv));
        }
        assert!(lib.morph_headers == source.morph_headers);
        assert!(lib.morph_deltas == source.morph_deltas);
        let scalp = &source.strand_grooms[old.default_grooms[0] as usize];
        assert_eq!(groom.strands.len(), 111_789);
        assert!(groom.strands == scalp.strands && groom.control_verts == scalp.control_verts);
    }

    // Independently skin the actual indexed footwear using only the emitted
    // matrices. A joint reaching its target does not prove sole contact.
    let mesh = lib.meshes[hero.lod0_mesh as usize];
    let mut indices = lib.indices[mesh.first_index as usize..][..mesh.index_count as usize].to_vec();
    indices.sort_unstable();
    indices.dedup();
    let shoes: Vec<_> = indices.iter().map(|&i| vertices[i as usize])
        .filter(|v| crate::vertex_role(v.tag) == crate::M_ROLE_CLOTH && v.pos[1] < bind[48][1])
        .collect();
    assert!(!shoes.is_empty());
    // Shoe::measured sees all source points. Test its lower envelope,
    // without requiring unused source vertices to have drawn counterparts.
    let measured: Vec<_> = vertices.iter()
        .filter_map(|v| support_key(v).map(|k| (k.0, *v))).collect();
    let mut tiers = Vec::new();
    let mut tier_peaks = [0.0f32; 4];
    let mut stance = [[0usize; 2]; 4];
    let mut swing = [[0usize; 2]; 4];
    let model = lib.models[id as usize];
    assert_eq!(model.meshes[0], hero.lod0_mesh);
    assert_eq!(model.meshes.len(), 4);
    for (level, mesh_id) in model.meshes.into_iter().enumerate() {
        let m = lib.meshes[mesh_id as usize];
        let start = usize::try_from(m.base_vertex).unwrap();
        let raw = &lib.indices[m.first_index as usize..][..m.index_count as usize];
        assert!(!raw.is_empty() && raw.len() % 3 == 0);
        let mut local = raw.to_vec();
        local.sort_unstable();
        local.dedup();
        let lo = local[0] as usize;
        let hi = *local.last().unwrap() as usize;
        let span = hi - lo + 1;
        if level == 1 {
            // Mirror the two CPU limits at the eo-render boundary:
            // agents.rs builds the inclusive range before rt_match.rs
            // checks SKIN_MAX_VERTS. This does not prove slot selection.
            const RT_LANE_VERTICES: usize = 65_536;
            let map = cast.actor_lod1_sources(id).expect("LOD1 source indices");
            eprintln!("fitted RT LOD1: span {span}, unique {}, cap {RT_LANE_VERTICES}, indices {}, packed words {}",
                local.len(), raw.len(), 5 * span + raw.len());
            assert!(span <= RT_LANE_VERTICES && span <= 2 * local.len() + 64);
            assert!(map[lo..=hi].iter().all(|&s| (s as usize) < vertices.len()));
        }
        // Include support vertices on mixed triangles. The rest of a
        // trouser cuff is free to simplify. UV splits are immaterial.
        let mut points = std::collections::BTreeMap::new();
        for &i in &local {
            let v = lib.vertices[start + i as usize];
            if let Some(k) = support_key(&v) {
                if level == 1 {
                    let original = cast.actor_lod1_sources(id).unwrap()[i as usize];
                    assert_eq!(support_key(&vertices[original as usize]), Some(k));
                }
                points.insert(k, v);
            }
        }
        let counts = [0, 1].map(|side| points.keys().filter(|k| k.0 == side).count());
        let blended = points.keys().filter(|k| k.2 > 0 && k.2 < 255).count();
        eprintln!("fitted LOD {level} indexed support {counts:?}, blended {blended}");
        assert!(counts.iter().all(|&n| n > 0));
        tiers.push(points.into_iter().map(|(k, v)| (k.0, v)).collect::<Vec<_>>());
    }
    let mut peak = 0.0f32;
    let mut steps = 0;
    for (dx, dz, bank) in [(0., 0., 0.), (0.13, -0.04, 0.03), (-0.09, 0.22, -0.04)] {
        let mut pool = LivePosePool::new(1);
        let rot = Quat::from_rotation_y(1.3) * Quat::from_rotation_z(bank);
        let origin = Vec3::new(2074., 2.4, -1717.);
        let ground = |x: f64, z: f64| {
            f64::from(origin.y) + dx * (x - f64::from(origin.x)) + dz * (z - f64::from(origin.z))
        };
        for (clip, weight, count) in [
            (CLIP_IDLE, 0., lib.meta.clip_frames[CLIP_IDLE as usize]),
            (CLIP_IDLE, 1., lib.meta.clip_frames[0]),
            (CLIP_TALK, 0., lib.meta.clip_frames[CLIP_TALK as usize]),
            (CLIP_PHONE, 0., lib.meta.clip_frames[CLIP_PHONE as usize]),
            (CLIP_IDLE, 0.5, lib.meta.clip_frames[0]),
        ] {
            for i in 0..count {
                let agent = GpuAgent {
                    model: id, pos: origin.to_array(), rot: rot.to_array(), scale: 1.07,
                    clip, clip_phase: i as f32 / count as f32, anim: (i as f32 + 0.5) / count as f32,
                    speed: 1.25 * weight, steer: 1. + weight, ..Default::default()
                };
                let request = LiveHeroRequest {
                    citizen_key: 44, agent_index: 3, agent: &agent, rich: None, region_origin: [0.; 2],
                    dist_to_cam: 2., seated_wheel_local: None, seated_steer_rad: 0.,
                    ev100: 10., cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO,
                    emit_strands: true, pose_override: None,
                };
                let (frame, _) = pool.evaluate(&lib, &[request], steps as f64 / 30., ground);
                steps += 1;
                let instance = frame.instances[0];
                assert_eq!(instance.rig_info[1], 55);
                assert_eq!(frame.strand_instances[0].groom_id, hero.default_grooms[0]);
                assert!(frame.live_bones.iter().flatten().all(|x| x.is_finite()));
                assert!(frame.morph_weights.iter().all(|x| x.is_finite()));
                assert_eq!(frame.instances.len(), 1);
                assert_eq!(instance.rig_info[0], 0);
                assert_eq!(instance.mesh_slice[3], 3);
                assert_eq!(instance.pos_scale, [origin.x, origin.y, origin.z, agent.scale]);
                let gap_at = |v: &crate::AgentVertex| {
                    let skin = posed_vertex(v, &frame.live_bones);
                    let delta = Quat::from_array(instance.rot) * (skin * instance.pos_scale[3]);
                    delta.y - dx as f32 * delta.x - dz as f32 * delta.z
                };
                let mut low = [f32::INFINITY; 2];
                for v in &shoes {
                    let gap = gap_at(v);
                    let side = usize::from(v.pos[0] < 0.);
                    low[side] = low[side].min(gap);
                }
                // Compare the projected sole, not the ankle or the rest bounds.
                let envelope = |points: &[(usize, crate::AgentVertex)]| {
                    let mut gaps = [f32::INFINITY; 2];
                    for (side, v) in points {
                        let d = gap_at(v);
                        assert!(d.is_finite());
                        gaps[*side] = gaps[*side].min(d);
                    }
                    assert!(gaps.iter().all(|d| d.is_finite()));
                    gaps
                };
                let all = envelope(&measured);
                for (level, points) in tiers.iter().enumerate() {
                    let g = envelope(points);
                    let support_error = g[0].min(g[1]).abs();
                    assert!(support_error < 0.001,
                        "LOD {level} clip {clip} weight {weight} frame {i} grade [{dx},{dz}] gaps {g:?}");
                    tier_peaks[level] = tier_peaks[level].max(support_error);
                    for side in 0..2 {
                        assert!((g[side] - all[side]).abs() < 0.001,
                            "LOD {level} side {side} clip {clip} frame {i} indexed {g:?}, solver {all:?}");
                        if weight == 1. {
                            stance[level][side] += usize::from(g[side].abs() < 0.001);
                            swing[level][side] += usize::from(g[side] > 0.035);
                        }
                    }
                    if weight == 1. && dx == 0. && i == count / 3 {
                        assert!(g[0].max(g[1]) > 0.035, "LOD {level} lost swing clearance: {g:?}");
                    }
                }
                let error = low[0].min(low[1]).abs();
                assert!(error < 0.001, "clip {clip}, frame {i}, grade [{dx},{dz}]: {low:?}");
                peak = peak.max(error);
                if weight == 1. && dx == 0. && i == count / 3 {
                    assert!(low[0].max(low[1]) > 0.035, "lost swing clearance: {low:?}");
                }
            }
        }
    }
    assert!(steps > 0);
    eprintln!("LOD0..3 worst indexed gaps (m) {tier_peaks:?}, stance {stance:?}, swing {swing:?}");
    for level in 0..4 {
        assert!(stance[level].iter().all(|&n| n > 0) && swing[level].iter().all(|&n| n > 0),
            "LOD {level} must exercise both feet through stance and swing");
    }
    eprintln!("{steps} fitted live poses, {} shoe vertices, worst support {} mm, {} roots, {} morph deltas",
        shoes.len(), peak * 1000., groom.strands.len(), lib.morph_deltas.len());
}


fn posed_vertex(v: &crate::AgentVertex, bones: &[[f32; 4]]) -> Vec3 {
    use glam::Vec4;
    let point = Vec3::from(v.pos).extend(1.);
    let mut skin = Vec3::ZERO;
    for (joint, w) in v.joints.into_iter().zip(v.weights) {
        if w == 0 {
            continue;
        }
        let rows = &bones[3 * joint as usize..];
        let q = Vec3::from_array(std::array::from_fn(|j| Vec4::from(rows[j]).dot(point)));
        skin += q * (f32::from(w) / 255.);
    }
    skin
}

#[test]
fn portrait_walker_plants_the_drawn_tread_on_bends_and_slopes() {
    use crate::GpuAgent;
    use glam::Quat;
    let Some((root, dir)) = optional() else { return };
    let lib = base(false).with_local_portrait(&root, Some(&dir), true).unwrap();
    for (hz, speed, turn, grade) in [
        (30, 0.84, 0., 0.10),
        (120, 1.28, 0., 0.),
        (30, 2.05, 0.42, -0.07),
        (60, 0.25, 1.2, 0.07),
    ] {
        let ground = |x: f64, z: f64| grade * (z + 0.35 * x);
        let cadence = if speed < 0.5 {
            eo_sim::pedestrians::cadence_for_speed(1.28) * speed / 1.28
        } else {
            eo_sim::pedestrians::cadence_for_speed(speed)
        };
        check_drawn_tread(&lib, hz, ground, |now| {
            let yaw: f64 = turn * now;
            let (x, z) = if turn == 0. {
                (0., speed * now)
            } else {
                ((1. - yaw.cos()) * speed / turn, yaw.sin() * speed / turn)
            };
            GpuAgent {
                pos: [x as f32, ground(x, z) as f32, z as f32],
                rot: Quat::from_rotation_y(yaw as f32).to_array(),
                scale: 1.,
                speed: speed as f32,
                anim: (now * cadence * 0.5).fract() as f32,
                ..Default::default()
            }
        });
    }
}

#[test]
fn portrait_walker_keeps_the_drawn_tread_planted_through_a_queue_stop_and_restart() {
    use crate::GpuAgent;
    use glam::Quat;
    let Some((root, dir)) = optional() else { return };
    let lib = base(false).with_local_portrait(&root, Some(&dir), true).unwrap();
    let hz = 120;
    let pace = 1.28;
    let cadence = eo_sim::pedestrians::cadence_for_speed(pace);
    let mut z = 0.0f64;
    let mut cycle = 0.0f64;
    let ramp = |t: f64| {
        let t = t.clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    check_drawn_tread(&lib, hz, |_, _| 0., |now| {
        // Walk up to the queue, wait from 4.45 to 5.4 s, then step off.
        let speed = pace * (ramp((now - 1.4) / 0.75) - ramp((now - 3.5) / 0.95)
            + ramp((now - 5.4) / 0.6));
        z += speed / hz as f64;
        // A queue slows the cycle with the walker. The standing clip keeps time.
        if speed > 0.001 {
            cycle += 0.5 * (cadence * speed / pace) / hz as f64;
        }
        GpuAgent {
            pos: [0., 0., z as f32],
            rot: Quat::IDENTITY.to_array(),
            scale: 1.,
            speed: speed as f32,
            anim: cycle.fract() as f32,
            ..Default::default()
        }
    });
}

// Cross-check what is drawn. Follow each indexed tread vertex in world
// space as long as it stays in contact, independently of the IK telemetry.
fn check_drawn_tread(
    lib: &Library,
    hz: usize,
    ground: impl Fn(f64, f64) -> f64 + Copy,
    mut sample: impl FnMut(f64) -> crate::GpuAgent,
) {
    use crate::pose_pool::{LiveHeroRequest, LivePosePool};
    use crate::CLIP_IDLE;
    use glam::Quat;
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let model = cast.models[0];
    let bind = cast.actor_bind(model).unwrap();
    let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let mut indices = lib.indices[mesh.first_index as usize..][..mesh.index_count as usize].to_vec();
    indices.sort_unstable();
    indices.dedup();
    let shoes: Vec<_> = indices
        .into_iter()
        .map(|i| lib.vertices[mesh.base_vertex as usize + i as usize])
        .filter(|v| crate::vertex_role(v.tag) == crate::M_ROLE_CLOTH && v.pos[1] < bind[48][1])
        .collect();
    assert!(!shoes.is_empty());
    let mut pool = LivePosePool::new(1);
    let mut plants = vec![None; shoes.len()];
    let mut supported = [0; 2];
    let mut lifted = [false; 2];
    let mut stopped = 0;
    for k in 0..(hz * 6) {
        let now = k as f64 / hz as f64;
        let agent = crate::GpuAgent {
            model,
            clip: CLIP_IDLE,
            clip_phase: (now / f64::from(lib.meta.clip_seconds[CLIP_IDLE as usize])).fract() as f32,
            ..sample(now)
        };
        let request = LiveHeroRequest {
            citizen_key: 7,
            agent_index: 0,
            agent: &agent,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: 1.25,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 10.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,

            emit_strands: false,
            pose_override: None,
        };
        let (frame, _) = pool.evaluate(lib, &[request], now, ground);
        if k < hz {
            continue;
        }
        let inst = frame.instances[0];
        assert_eq!(inst.rig_info[0], 0);
        let rot = Quat::from_array(inst.rot);
        let origin = Vec3::from_slice(&inst.pos_scale);
        let mut low = [f32::INFINITY; 2];
        for (v, plant) in shoes.iter().zip(&mut plants) {
            let p = origin + rot * (posed_vertex(v, &frame.live_bones) * inst.pos_scale[3]);
            let gap = p.y - ground(f64::from(p.x), f64::from(p.z)) as f32;
            let side = usize::from(v.pos[0] < 0.);
            low[side] = low[side].min(gap);
            if gap <= 1e-5 {
                if let Some(start) = *plant {
                    let drift = p.distance(start);
                    assert!(
                        drift < 0.001,
                        "{hz} Hz at {} m/s, frame {k} foot {side} drifted {drift} m",
                        agent.speed
                    );
                    supported[side] += 1;
                } else {
                    *plant = Some(p);
                }
            } else {
                *plant = None;
            }
        }
        assert!(low[0].min(low[1]).abs() < 1e-4, "{hz} Hz frame {k} gaps {low:?}");
        // A stop can arrive in mid-swing. Require continuous support above,
        // then check both soles once each foot has had time to replant.
        stopped = if agent.speed == 0. { stopped + 1 } else { 0 };
        if stopped > hz * 2 / 3 {
            assert!(low[0].max(low[1]) < 1e-4, "frame {k} waiting, gaps {low:?}");
        }
        for i in 0..2 {
            lifted[i] |= low[i] > 0.01;
        }
    }
    assert!(
        supported.iter().all(|n| *n > hz / 4),
        "{hz} Hz contacts {supported:?}"
    );
    assert_eq!(lifted, [true, true]);
}

// The distant fitted cuts retain the body and garment surfaces that survived
// the first reduction, including the first triangle ring beyond the neck.
// Match actual indexed, oriented triangles by their packed skinning data.
// Vertex numbering and cyclic triangle starts are irrelevant; a reversed
// triangle or a changed multiplicity is not. A UV repair may duplicate a
// corner and toggle exactly the low bit of either packed UV component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ProtectedCorner {
    position: [u32; 3],
    normal: [i8; 4],
    chart: [u16; 2],
    joints: [u8; 4],
    weights: [u8; 4],
    tag: u32,
}

type ProtectedFace = [ProtectedCorner; 3];

fn protected_face_key(face: [crate::AgentVertex; 3]) -> ProtectedFace {
    let k = face.map(|v| ProtectedCorner {
        position: v.pos.map(f32::to_bits),
        normal: v.normal,
        chart: v.uv.map(|x| x & !1),
        joints: v.joints,
        weights: v.weights,
        tag: v.tag,
    });
    [k, [k[1], k[2], k[0]], [k[2], k[0], k[1]]].into_iter().min().unwrap()
}

#[test]
fn metahuman_fit_distant_surface_key_preserves_pose_and_winding() {
    let vertex = |pos, uv| crate::AgentVertex {
        pos, uv, normal: [0, 0, 127, 0], joints: [0, 1, 0, 0],
        weights: [255, 0, 0, 0],
        tag: crate::tag_with_role(0, 0, crate::M_ROLE_CLOTH),
    };
    let a = vertex([0., 0., 0.], [100, 100]);
    let b = vertex([1., 0., 0.], [100, 108]);
    let c = vertex([0., 1., 0.], [108, 100]);
    let key = protected_face_key([a, b, c]);
    assert_eq!(key, protected_face_key([c, a, b]));
    assert_ne!(key, protected_face_key([a, c, b]));
    let mut repair = b;
    repair.uv[0] ^= 1;
    assert_eq!(key, protected_face_key([a, repair, c]));
    repair.uv[0] ^= 2;
    assert_ne!(key, protected_face_key([a, repair, c]));
    let mut posed = b;
    posed.weights = [254, 1, 0, 0];
    assert_ne!(key, protected_face_key([a, posed, c]));
    let mut altered = c;
    altered.normal = [0, 1, 127, 0];
    assert_ne!(key, protected_face_key([a, b, altered]));
}

fn assert_fitted_distant_surfaces(lib: &Library, meshes: [u32; 4], bind: &[[f32; 3]]) {
    use crate::{M_ROLE_BODY_SKIN, M_ROLE_CLOTH, M_ROLE_FACE_SKIN, vertex_role};
    use crate::pose_pool::{J_HEAD, J_NECK};
    use glam::DVec3;

    assert_eq!(bind.len(), 55);
    let top = (bind[J_NECK][1] + bind[J_HEAD][1]) * 0.5;
    assert!(top.is_finite());
    let names = ["body skin", "garment and shoes", "neckline and first triangle ring"];
    let collect = |mesh_id: u32, level: usize| {
        let m = lib.meshes[mesh_id as usize];
        assert_eq!(m.pad[1], 55);
        assert_eq!(m.glass_count, 0, "fitted cut moved indexed geometry to glass");
        let base = usize::try_from(m.base_vertex).unwrap();
        let ix = &lib.indices[m.first_index as usize..][..m.index_count as usize];
        assert!(!ix.is_empty() && ix.len() % 3 == 0);
        let mut protected: [Vec<ProtectedFace>; 3] = std::array::from_fn(|_| Vec::new());
        for (face_index, t) in ix.chunks_exact(3).enumerate() {
            let face = [t[0], t[1], t[2]].map(|i| lib.vertices[base + i as usize]);
            // Include every face touching either protected role. A mixed
            // face cannot silently disappear from the comparison. For the
            // collar, include complete triangles touching measured face skin
            // below the neck/head midpoint, even corners above that plane.
            let roles = face.map(|v| vertex_role(v.tag));
            let keep = [
                roles.contains(&M_ROLE_BODY_SKIN),
                roles.contains(&M_ROLE_CLOTH),
                face.iter().any(|v| vertex_role(v.tag) == M_ROLE_FACE_SKIN && v.pos[1] <= top),
            ];
            if !keep.contains(&true) {
                continue;
            }
            for v in &face {
                assert!(v.pos.iter().all(|p| p.is_finite()),
                    "nonfinite position at LOD {level}, face {face_index}");
                // The importer normalizes, then rounds to signed 127 steps.
                // sqrt(3) / (2*127) bounds the vector error from quantizing.
                let n = Vec3::new(
                    f32::from(v.normal[0]), f32::from(v.normal[1]), f32::from(v.normal[2])
                ) / 127.;
                assert!((n.length() - 1.).abs() <= 0.007,
                    "bad packed unit normal at LOD {level}, face {face_index}");
                assert!(v.joints.iter().all(|&j| j < 55));
                assert_eq!(v.weights.iter().map(|&w| u16::from(w)).sum::<u16>(), 255);
            }
            let [a, b, c] = face.map(|v| DVec3::from(v.pos.map(f64::from)));
            assert!((b - a).cross(c - a).length_squared() > 0.,
                "collapsed fitted surface at LOD {level}, face {face_index}");
            assert!(super::super::valid_chart(face.map(|v| v.uv)),
                "collapsed actual crowd UV at LOD {level}, face {face_index}");
            let face_key = protected_face_key(face);
            for (set, keep) in protected.iter_mut().zip(keep) {
                if keep {
                    set.push(face_key);
                }
            }
        }
        for (name, set) in names.iter().zip(&mut protected) {
            assert!(!set.is_empty(), "empty {name} at LOD {level}");
            set.sort_unstable();
        }
        eprintln!("fitted LOD {level}: measured neckline y={top} m, body/garment/collar indexed faces {:?}",
            protected.each_ref().map(Vec::len));
        protected
    };

    let expected = collect(meshes[1], 1);
    for (level, mesh) in meshes.into_iter().enumerate().skip(2) {
        let actual = collect(mesh, level);
        for ((name, a), b) in names.iter().zip(&expected).zip(&actual) {
            assert_eq!(a.len(), b.len(),
                "changed fitted {name} triangle multiplicity from LOD1 to LOD{level}");
            if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
                panic!("changed fitted {name} triangle from LOD1 to LOD{level}: {:?} versus {:?}",
                    a[i], b[i]);
            }
        }
    }
}

#[test]
#[ignore = "requires EO_METAHUMAN_ACTOR and EO_METAHUMAN_FIT"]
fn metahuman_fit_distant_full_surfaces_required() {
    let (root, dir) = optional().expect("supply the actor pack and fit");
    let lib = base(false).with_metahuman_fit(&root, &dir).unwrap();
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    assert!(cast.fit_sha256.is_some());
    let id = cast.models[0];
    let bind = cast.actor_bind(id).unwrap();
    assert_fitted_distant_surfaces(&lib, lib.models[id as usize].meshes, bind);
}

// CPU evidence for the fitted actor only. Compare the indexed support and
// hand/garment surfaces using the palettes on both sides of hero admission.
// Geometry crossings are diagnostics. A hidden closure can also intersect.
#[test]
#[ignore = "requires EO_METAHUMAN_ACTOR and EO_METAHUMAN_FIT"]
fn metahuman_fit_baked_handoff_required() {
    use crate::pose_pool::{J_L_HAND, J_R_HAND, LiveHeroRequest, LivePosePool};
    use crate::{AgentVertex, CLIP_IDLE, CLIP_TALK, CLIP_WALK, GpuAgent};
    use glam::{DVec3, Quat, Vec4};

    type Face = [usize; 3];
    type Tri = [DVec3; 3];
    type Rows = [[Vec4; 3]; 55];

    // Strict interior crossings only. Omit coplanar contact and edge ties.
    fn pierces(p: DVec3, q: DVec3, [a, b, c]: Tri) -> bool {
        let n = (b - a).cross(c - a);
        if n.dot(p - a) * n.dot(q - a) >= 0. {
            return false;
        }
        let edge = |u: DVec3, v: DVec3| (q - p).dot((u - p).cross(v - p));
        let side = [edge(a, b), edge(b, c), edge(c, a)];
        side.iter().all(|&x| x > 0.) || side.iter().all(|&x| x < 0.)
    }
    fn crosses(a: Tri, b: Tri) -> bool {
        (0..3).any(|i| {
            let j = (i + 1) % 3;
            pierces(a[i], a[j], b) || pierces(b[i], b[j], a)
        })
    }
    let flat = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let p = DVec3::new(0.25, 0.25, 0.);
    let blade = [p + DVec3::Z, p - DVec3::Z, p + DVec3::X];
    assert!(crosses(flat, blade) && crosses(blade, flat));
    assert!(!crosses(flat, flat) && !crosses(flat, blade.map(|v| v + DVec3::X)));

    // Reject whole separated surfaces before testing individual triangle
    // pairs. Count a garment face once per hand even at a fingertip seam.
    fn crossings(hand: &[Face], lower: &[Face], points: &[Vec3]) -> usize {
        let triangle = |face: &Face| face.map(|i| points[i].as_dvec3());
        let bounds = |[a, b, c]: Tri| (a.min(b).min(c), a.max(b).max(c));
        let overlaps = |(lo, hi): (DVec3, DVec3), (a, b): (DVec3, DVec3)| {
            lo.cmple(b).all() && a.cmple(hi).all()
        };
        let hands: Vec<_> = hand.iter().map(triangle).map(|t| (bounds(t), t)).collect();
        let all = hands.iter().fold(hands[0].0, |(lo, hi), &((a, b), _)| (lo.min(a), hi.max(b)));
        lower.iter().map(triangle).filter(|&cloth| {
            let b = bounds(cloth);
            overlaps(b, all) && hands.iter().any(|&(a, skin)| overlaps(a, b) && crosses(skin, cloth))
        }).count()
    }

    #[derive(Default)]
    struct Tier {
        vertices: Vec<AgentVertex>,
        support: [Vec<usize>; 2],
        hands: [Vec<Face>; 2],
        lower: Vec<Face>,
    }
    impl Tier {
        fn measure(&self, rows: &Rows) -> ([f32; 2], [usize; 2]) {
            let points: Vec<_> = self.vertices.iter().map(|v| {
                let p = Vec3::from(v.pos).extend(1.);
                let mut q = Vec3::ZERO;
                for (joint, w) in v.joints.into_iter().zip(v.weights) {
                    if w != 0 {
                        let r = rows[usize::from(joint)];
                        q += Vec3::from_array(r.map(|row| row.dot(p))) * (f32::from(w) / 255.);
                    }
                }
                assert!(q.is_finite());
                q
            }).collect();
            let low = self.support.each_ref().map(|ids| {
                ids.iter().map(|&i| points[i].y).reduce(f32::min).unwrap()
            });
            (low, self.hands.each_ref().map(|hand| crossings(hand, &self.lower, &points)))
        }
    }

    let (root, dir) = optional().expect("supply the actor pack and fit");
    let lib = base(false).with_metahuman_fit(&root, &dir).unwrap();
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    assert!(cast.fit_sha256.is_some());
    let id = cast.models[0];
    let bind = cast.actor_bind(id).unwrap();
    let model = lib.models[id as usize];
    let hero = lib.meta.hero_models.iter().find(|h| h.model == id).unwrap();
    assert_eq!(model.meshes[0], hero.lod0_mesh);
    assert_eq!(model.meshes.len(), 4);
    assert_fitted_distant_surfaces(&lib, model.meshes, bind);
    let tiers = model.meshes.map(|mesh| {
        let m = lib.meshes[mesh as usize];
        // rig::joint_rows uses the first mesh. Check the actual distant
        // palette offsets, joint count and absence of a live row override.
        assert_eq!(m.pad, [model.skeleton, 55, 0]);
        let start = usize::try_from(m.base_vertex).unwrap();
        let indices = &lib.indices[m.first_index as usize..][..m.index_count as usize];
        assert!(!indices.is_empty() && indices.len() % 3 == 0);
        let mut tier = Tier::default();
        let mut remap = vec![usize::MAX; *indices.iter().max().unwrap() as usize + 1];
        for tri in indices.chunks_exact(3) {
            let ix = [0, 1, 2].map(|k| tri[k] as usize);
            let vs = ix.map(|i| &lib.vertices[start + i]);
            // Mirror the fitted contact population, retaining the first
            // triangle ring at the wrist and waist. No inferred cap mask.
            let lower = vs.iter().all(|v| crate::vertex_role(v.tag) == crate::M_ROLE_CLOTH
                && v.uv[0] >= 32768 && v.uv[1] < 16384)
                && vs.iter().any(|v| v.pos[1] < bind[0][1] + 0.025);
            let hands = [J_L_HAND, J_R_HAND].map(|wrist| {
                vs.iter().all(|v| crate::vertex_role(v.tag) == crate::M_ROLE_BODY_SKIN)
                    && vs.iter().any(|v| v.joints.into_iter().zip(v.weights)
                        .filter(|(j, _)| (wrist..wrist + 16).contains(&usize::from(*j)))
                        .map(|(_, w)| u16::from(w)).sum::<u16>() > 127)
            });
            let soles = vs.map(support_key);
            if !lower && !hands.contains(&true) && soles.iter().all(Option::is_none) {
                continue;
            }
            let face = [0, 1, 2].map(|k| {
                let index = &mut remap[ix[k]];
                if *index == usize::MAX {
                    *index = tier.vertices.len();
                    tier.vertices.push(*vs[k]);
                    if let Some((side, _, _)) = soles[k] {
                        tier.support[side].push(*index);
                    }
                }
                *index
            });
            if lower {
                tier.lower.push(face);
            }
            for (side, keep) in hands.into_iter().enumerate() {
                if keep {
                    tier.hands[side].push(face);
                }
            }
        }
        assert!(!tier.lower.is_empty() && tier.support.iter().all(|s| !s.is_empty()));
        assert!(tier.hands.iter().all(|s| !s.is_empty()));
        eprintln!("mesh {mesh}: soles {:?}, hand faces {:?}, garment faces {}",
            tier.support.each_ref().map(Vec::len), tier.hands.each_ref().map(Vec::len), tier.lower.len());
        tier
    });

    // Half-frame samples include the last-to-first interval. Start a fresh
    // actor per case to keep an unrelated clip transition out of the rows.
    let walk = lib.meta.clip_frames[CLIP_WALK as usize];
    for (clip, weight) in [(CLIP_IDLE, 0.0f32), (CLIP_TALK, 0.), (CLIP_IDLE, 0.5), (CLIP_IDLE, 1.)] {
        let count = if weight > 0. { walk } else { lib.meta.clip_frames[clip as usize] };
        assert!(count > 1, "missing clip {clip}, walk weight {weight}");
        let mut pool = LivePosePool::new(1);
        let mut previous: Option<Rows> = None;
        let mut animated = false;
        let mut peak_live = 0.0f32;
        let mut min_gap = [f32::INFINITY; 4];
        let mut max_gap = [f32::NEG_INFINITY; 4];
        let mut jump = [[0.0f32; 2]; 4];
        let mut worst_step = [[0u32; 2]; 4];
        let mut history = Vec::new();
        for step in 0..2 * count {
            let phase = (step as f32 * 0.5) / count as f32;
            let agent = GpuAgent {
                model: id, pos: [0.; 3], rot: Quat::IDENTITY.to_array(), scale: 1.,
                clip, clip_phase: phase,
                anim: if weight == 0.5 { ((step + 1) as f32 * 0.5) / count as f32 } else { phase },
                speed: 1.25 * weight, steer: 1. + weight, ..Default::default()
            };
            let baked: Rows = std::array::from_fn(|j| crate::rig::joint_rows(&lib, &agent, j).unwrap());
            assert!(baked.iter().flatten().all(|r| r.is_finite()));
            animated |= previous.replace(baked).is_some_and(|old| old != baked);
            let request = LiveHeroRequest {
                citizen_key: 44, agent_index: 3, agent: &agent, rich: None, region_origin: [0.; 2],
                dist_to_cam: 2., seated_wheel_local: None, seated_steer_rad: 0.,
                ev100: 10., cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO,
                emit_strands: true, pose_override: None,
            };
            let (frame, _) = pool.evaluate(&lib, &[request], f64::from(step) / 60., |_, _| 0.);
            assert_eq!(frame.instances.len(), 1);
            let actor = frame.instances[0];
            assert_eq!(&actor.rig_info[..2], &[0, 55]);
            assert_eq!(actor.mesh_slice[0], hero.base_vertex);
            assert_eq!(actor.mesh_slice[3], 3);
            assert_eq!(actor.pos_scale, [0., 0., 0., 1.]);
            assert_eq!(actor.rot, agent.rot);
            let live: Rows = std::array::from_fn(|j| {
                std::array::from_fn(|k| Vec4::from(frame.live_bones[3 * j + k]))
            });
            let (feet, hits) = tiers[0].measure(&live);
            let gap = feet[0].min(feet[1]).abs();
            assert!(gap < 0.001, "live clip {clip} weight {weight} step {step} gaps {feet:?}");
            peak_live = peak_live.max(gap);

            // Isolate LOD changes from live post-blend contact. Baked rows
            // have no grounding solve. Report that difference independently.
            let measured = tiers.each_ref().map(|tier| tier.measure(&baked));
            for (level, (low, _)) in measured.iter().enumerate() {
                let gap = low[0].min(low[1]);
                min_gap[level] = min_gap[level].min(gap);
                max_gap[level] = max_gap[level].max(gap);
                for side in 0..2 {
                    let diff = (low[side] - feet[side]).abs();
                    if diff > jump[level][side] {
                        jump[level][side] = diff;
                        worst_step[level][side] = step;
                    }
                }
                assert_eq!(*low, measured[0].0,
                    "indexed support changed at LOD {level} clip {clip} weight {weight} step {step}");
                if level > 1 {
                    assert_eq!(measured[level].1, measured[1].1,
                        "crossings changed at LOD {level} clip {clip} weight {weight} step {step}");
                }
            }
            let by_tier = measured.map(|(_, h)| h);
            if hits != [0; 2] || by_tier.iter().any(|h| *h != [0; 2]) {
                history.push((step, hits, by_tier));
            }
        }
        assert!(animated, "frozen clip {clip} weight {weight}");
        eprintln!("clip {clip} weight {weight} steps {} live peak {peak_live} m, baked LOD0..3 lowest sole min {min_gap:?} max {max_gap:?} m, peak absolute change from live per foot {jump:?} m at half-steps {worst_step:?}",
            2 * count);
        eprintln!("crossed garment faces [left,right] at half-steps (step, live, baked LOD0..3) {history:?}");
    }
}

#[test]
fn metahuman_fit_daily_gaze_preserves_target_height_on_hills() {
    use crate::feed::{Feeder, Ground};
    use eo_data::{ElevationGrid, ElevationMeta};
    use eo_sim::navigation::WalkMap;
    use eo_sim::output::{AgentBuffer, AgentInstance, ID_NONE, KIND_WALKER_BASE, NpcRichState};
    use eo_sim::world::Frame;
    use glam::Vec4;
    use std::sync::Arc;

    let Some((root, dir)) = optional() else { return };
    let lib = Arc::new(base(false).with_metahuman_fit(&root, &dir).unwrap());
    let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
    let gaze = |floor: f32, daily: bool, citizen_id: u32, interior: bool, rise: f32| {
        let ground = Ground::Elevation(Arc::new(ElevationGrid {
            meta: ElevationMeta {
                version: eo_data::SF_ELEVATION_GRID_VERSION.into(),
                origin_x: -10., origin_z: -10., cell_size: 10.,
                width: 2, height: 2, nodata: -32768,
            },
            lidar: vec![floor; 4], topobathy: vec![-32768; 4], height_scale: 1.,
        }));
        let mut feeder = Feeder::new(lib.clone(), ground, None, 42).unwrap();
        if daily {
            let mut map = WalkMap::default();
            map.elevation = Some(Arc::new(move |_| f64::from(floor)));
            feeder.walk_map = Some(Arc::new(map));
        }
        feeder.hero.live_pose = true;
        // This fixture installs a single reserved lead. Bind the simulated
        // walker to that role, exactly as a cast-page snapshot does.
        feeder.context.local_cast = Some(Arc::from([7u64]));
        feeder.context.cam_pos = [0., floor + 1.6, 0.];
        feeder.context.cam_planes = Some([
            Vec4::new(1., 0., 0., 4.), Vec4::new(-1., 0., 0., 4.),
            Vec4::new(0., 1., 0., 1. - floor), Vec4::new(0., -1., 0., floor + 4.),
            Vec4::new(0., 0., 1., 8.), Vec4::new(0., 0., -1., -0.1),
        ]);
        let y = if interior || (daily && citizen_id == 7) { floor } else { 0. };
        let actor = AgentInstance { id: 7, kind: KIND_WALKER_BASE, pos: [0., 0., -3.], ..Default::default() };
        let state = NpcRichState {
            walker_id: 7, citizen_id, look_at_weight: 1., look_at: [0.25, y + 1.62 + rise, 0.],
            interior_y: if interior { floor } else { f32::NAN }, ..Default::default()
        };
        let frame = Frame {
            regions: vec![AgentBuffer { walkers: vec![actor], npc_rich: vec![state], ..Default::default() }],
            ..Default::default()
        };
        let mut agents = Vec::new();
        feeder.build(&frame, &mut agents);
        assert_eq!(feeder.hero_output.instances.len(), 1);
        let instance = feeder.hero_output.instances[0];
        assert_eq!(agents[instance.mesh_slice[3] as usize].model, model);
        assert!((instance.pos_scale[1] - floor).abs() < 1.0e-4);
        instance.eye_target[1] - floor
    };
    let level = gaze(0., true, 7, false, 0.);
    for y in [0.2, 42.] {
        for (daily, citizen, inside) in [
            (true, 7, false), (false, 7, false), (true, ID_NONE, false), (true, 7, true),
        ] {
            let actual = gaze(y, daily, citizen, inside, 0.);
            assert!((actual - level).abs() < 0.001, "gaze {actual} vs {level} on floor {y}");
        }
        assert!(gaze(y, true, 7, false, 0.55) > level + 0.15, "lost uphill gaze");
    }
}

#[test]
fn portrait_sculpt_keeps_the_bite_eyes_bind_and_hair_attachment() {
    use crate::PortraitHair;
    use crate::library::metahuman::PortraitStyle;
    let Some((root, profile)) = optional() else { return };
    let build = |style: PortraitStyle| {
        base(false)
            .with_styled_portrait(&root, Some(&profile), true, style)
            .unwrap()
    };
    let source = build(PortraitHair::Ponytail.into());
    let shaped = build(PortraitStyle {
        hair: PortraitHair::Ponytail,
        contour: 1.,
        brow_width: 0.60,
    });
    let head = |lib: &Library| {
        let actor = lib.meta.metahuman_actor.as_ref().unwrap();
        lib.meshes[lib.models[actor.models[0] as usize].meshes[0] as usize]
    };
    let a = head(&source);
    let b = head(&shaped);
    let n = a.index_count as usize;
    assert_eq!(n, b.index_count as usize);
    let corners = &source.indices[a.first_index as usize..][..n];
    assert_eq!(corners, &shaped.indices[b.first_index as usize..][..n]);
    let scalp = &source.strand_grooms[0];
    let mut cheeks = 0;
    let mut brows = 0;
    for &i in corners {
        let j = a.base_vertex as usize + i as usize;
        let k = b.base_vertex as usize + i as usize;
        let (v, w) = (source.vertices[j], shaped.vertices[k]);
        assert_eq!(
            (v.tag, v.joints, v.weights, v.uv),
            (w.tag, w.joints, w.weights, w.uv)
        );
        if v.pos == w.pos {
            continue;
        }
        let moved = glam::Vec3::from(v.pos).distance(glam::Vec3::from(w.pos));
        match source.hero_extra[j].attrs {
            [0x42, _, _, 0x87] => {
                assert!(moved < 0.0005);
                brows += 1;
            }
            [_, _, _, 0x11] => {
                assert!(moved < 0.006);
                cheeks += 1;
            }
            tag => panic!("moved a fixed contact {tag:?} by {moved} m"),
        }
    }
    assert!(brows > 0 && cheeks > 0);
    for strand in &scalp.strands {
        let t = 3 * strand.tri_idx as usize;
        for &i in &corners[t..t + 3] {
            assert_eq!(
                source.vertices[a.base_vertex as usize + i as usize].pos,
                shaped.vertices[b.base_vertex as usize + i as usize].pos
            );
        }
    }
}

// Check the installed pack when present. Synthetic guide tests above cannot
// establish that the cooked face and the groom still agree on root indices.
#[test]
fn portrait_hair_changes_the_silhouette_without_moving_the_face_or_body() {
    use crate::{HERO_GROOM_LOCK, M_ROLE_HAIR, PortraitHair};
    let Some((root, profile)) = optional() else { return };
    let make = |style| {
        base(false)
            .with_styled_portrait(&root, Some(&profile), true, style)
            .unwrap()
    };
    let reference = make(PortraitHair::Source);
    let original = &reference.strand_grooms[0];
    let cast = reference.meta.metahuman_actor.as_ref().unwrap();
    let model = cast.models[0] as usize;
    let rest = reference.meshes[reference.models[model].meshes[0] as usize];
    let count = 3 * original.attach_tri_count as usize;
    let face = &reference.indices[rest.first_index as usize..][..count];
    for style in [PortraitHair::Bun, PortraitHair::SidePart, PortraitHair::Crop, PortraitHair::Ponytail, PortraitHair::Waves, PortraitHair::Lob] {
        let lib = make(style);
        let installed = lib.meta.metahuman_actor.as_ref().unwrap();
        assert_eq!(installed.stature_m, cast.stature_m);
        assert_eq!(installed.fit_sha256, cast.fit_sha256);
        let groom = &lib.strand_grooms[0];
        assert_eq!(groom.attach_tri_count, original.attach_tri_count);
        assert_eq!(groom.strands.len(), original.strands.len());
        for (root, old) in groom.strands.iter().zip(&original.strands) {
            assert_eq!(
                (root.tri_idx, root.bary_u, root.bary_v),
                (old.tri_idx, old.bary_u, old.bary_v)
            );
        }
        let meshes = lib.models[model].meshes;
        let full = lib.meshes[meshes[0] as usize];
        assert_eq!(&lib.indices[full.first_index as usize..][..count], face);
        for &i in face {
            let current = lib.vertices[full.base_vertex as usize + i as usize];
            let before = reference.vertices[rest.base_vertex as usize + i as usize];
            assert_eq!(current.pos, before.pos);
            assert_eq!(current.normal, before.normal);
        }
        for m in meshes.into_iter().chain(installed.portrait_mesh) {
            let mesh = lib.meshes[m as usize];
            let corners = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
            let mut ext = f32::NEG_INFINITY;
            let mut locks = 0;
            for &i in corners {
                let k = mesh.base_vertex as usize + i as usize;
                let v = lib.vertices[k];
                if crate::vertex_role(v.tag) != M_ROLE_HAIR {
                    continue;
                }
                if matches!(lib.hero_extra[k].attrs, [HERO_GROOM_LOCK, _, _, 0x86]) {
                    locks += 1;
                }
                ext = ext.max(if !matches!(style, PortraitHair::SidePart | PortraitHair::Ponytail | PortraitHair::Waves | PortraitHair::Lob) {
                    v.pos[1] - installed.crown_y.unwrap()
                } else {
                    -v.pos[1] + installed.crown_y.unwrap()
                });
            }
            assert!(
                ext > if matches!(style, PortraitHair::SidePart | PortraitHair::Ponytail | PortraitHair::Waves | PortraitHair::Lob) { 0.24 } else { 0.016 },
                "lost {style:?} on mesh {m}: {ext}"
            );
            if m == meshes[0] || Some(m) == installed.portrait_mesh {
                assert!(locks > 0);
            }
        }
    }
}

#[test]
fn fitted_phone_uses_the_same_palm_depth_in_both_socket_paths() {
    use crate::{CLIP_PHONE, GpuAgent, motion::{Family, MotionRoots}, rig};
    use eo_sim::output::HeldPropKind;
    use glam::{Quat, Vec3, Vec4};
    let Some((root, profile)) = optional() else { return };
    let packs = MotionRoots::from_env();
    if packs.clips.is_none() || packs.styles.is_none() {
        eprintln!("missing motion packs, skipping the installed handset check");
        return;
    }
    let mut lib = Library::motion_only_packed(42).unwrap().with_metahuman_fit(&root, &profile).unwrap();
    lib.install_handheld_props(&eo_data::DataPaths::discover().unwrap().repo_root);
    let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
    let rest = crate::pose_pool::actor_rest(&lib, model).unwrap();
    let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let start = mesh.base_vertex as usize;
    let end = lib.meshes[lib.models[model as usize].meshes[1] as usize].base_vertex as usize;
    let mut person = GpuAgent { model, clip: CLIP_PHONE, rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
    let slot = CLIP_PHONE as usize;
    let mut checked = 0;
    for (i, role) in lib.meta.motion.loops[slot].iter().enumerate() {
        if !matches!(role.family, Family::Call | Family::Text) { continue; }
        for phase in [0., 0.5, 0.9] {
            person.clip_phase = lib.meta.motion.clip_phase(slot, i, phase);
            let phone = crate::feed::person_held_phone_instance(&lib, &person, role.family).unwrap();
            let attached = crate::props::emit_handheld_prop(&lib, &person, HeldPropKind::Phone, None, 0.).unwrap();
            let centre = Vec3::from(phone.pos);
            assert!(centre.distance(Vec3::from(attached.pos)) < 1e-5);
            let (wrist, _, normal, _) = rig::right_hand(&lib, &person).unwrap();
            let depth = (centre - wrist).dot(normal) - 0.5 * rig::PHONE_M[2];
            assert!((depth - rest.phone_depth[1].unwrap()).abs() < 1e-5);
            let rows: [[Vec4; 3]; 55] = std::array::from_fn(|j| rig::joint_rows(&lib, &person, j).unwrap());
            let mut gap = f32::INFINITY;
            let mut ear = f32::INFINITY;
            let rotation = Quat::from_array(phone.rot).inverse();
            let eye = Vec3::from(rest.bind[8]);
            for v in &lib.vertices[start..end] {
                let role = crate::vertex_role(v.tag);
                let pos = Vec3::from(v.pos);
                let hand = role == crate::M_ROLE_BODY_SKIN && v.joints.iter().zip(v.weights)
                    .filter(|(j, _)| (31..47).contains(*j))
                    .map(|(_, weight)| u16::from(weight)).sum::<u16>() > 127;
                let pinna = role == crate::M_ROLE_FACE_SKIN && pos.x < -0.075
                    && (pos.y - eye.y).abs() < 0.055 && (pos.z - eye.z + 0.075).abs() < 0.060;
                if !hand && !pinna { continue; }
                let p = pos.extend(1.);
                let mut skin = Vec3::ZERO;
                for (joint, weight) in v.joints.into_iter().zip(v.weights) {
                    if weight == 0 { continue; }
                    let row = rows[joint as usize];
                    skin += Vec3::new(row[0].dot(p), row[1].dot(p), row[2].dot(p)) * (weight as f32 / 255.);
                }
                let local = rotation * (skin - centre);
                if hand && local.x.abs() < 0.5 * rig::PHONE_M[0] && local.y.abs() < 0.5 * rig::PHONE_M[1] {
                    gap = gap.min(-0.5 * rig::PHONE_M[2] - local.z);
                }
                if pinna { ear = ear.min(local.distance(Vec3::new(0., 0.055, 0.5 * rig::PHONE_M[2]))); }
            }
            assert!((0.0..0.002).contains(&gap), "{}: palm gap {gap}", role.role);
            if role.family == Family::Call {
                assert!(ear < 0.025, "{}: receiver distance {ear}", role.role);
            }
            checked += 1;
        }
    }
    assert!(checked >= 9);
}
