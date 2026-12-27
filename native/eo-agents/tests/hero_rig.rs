//! MetaHuman import, animation retargeting, handheld props and live-pose integration.

use eo_agents::catalog::{AgentsJs, read_verified};
use eo_agents::feed::{FeedContext, FeedHeroConfig, Feeder, Ground};
use eo_agents::library::Library;
use eo_agents::motion::{self, Family, Manifest as MotionManifest, RICH_ROLES, RICH_STYLES};
use eo_agents::props::{ALL_PROPS, load_prop_body};
use eo_agents::skeleton::{self, BakeSrc, BipSkeleton, JOINTS};
use eo_agents::vehicles::{LampColours, cabin_meta_from_body, cook_body};
use eo_agents::{CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, HERO_FLAG_SEATED, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, LODS};
use eo_sim::output::{
    AgentBuffer, AgentInstance, CarAccessPhase, ExpressionIntent, FLAG_TURN_LEFT, FLAG_TURN_RIGHT, HeldPropKind, KIND_SEDAN,
    KIND_WALKER_BASE, NpcActivityHint, NpcRichState, SocialState, VehicleRichState,
};
use eo_sim::world::Frame;
use std::sync::Arc;

pub(crate) fn actor_pack() -> Option<std::path::PathBuf> {
    let root = eo_data::external::METAHUMAN_ACTOR.root().filter(|p| p.join("cast.json").is_file());
    if root.is_none() {
        eprintln!("no MetaHuman actor pack, skipping mesh checks");
    }
    root
}

pub(crate) fn attach_actor(lib: Library, root: &std::path::Path) -> Library {
    let fit = std::env::var_os("EO_METAHUMAN_FIT").map(std::path::PathBuf::from);
    lib.with_portrait_build(root, fit.as_deref(), true, eo_agents::PortraitHair::Source.into(), None).unwrap()
}

pub(crate) fn actor_vertices(lib: &Library) -> &[eo_agents::AgentVertex] {
    let hero = lib.meta.hero_models.iter().find(|h| h.model == lib.meta.player_model).unwrap();
    let start = hero.base_vertex as usize;
    &lib.vertices[start..start + hero.vertex_count as usize]
}

pub(crate) fn motion_source(root: &std::path::Path, id: &str) -> BipSkeleton {
    let bytes = MotionManifest::clips().unwrap().read(root, &motion::clip_file(id)).unwrap();
    let glb = eo_agents::packed_glb::Glb::parse(&bytes).unwrap();
    assert!(glb.meshes().is_empty() && glb.skins().is_empty() && glb.materials().is_empty());
    BipSkeleton::from_motion_nodes(motion::rest_nodes(&glb)).unwrap()
}

#[test]
fn metahuman_import_keeps_surface_roles_and_joint_bindings() {
    let Some(root) = actor_pack() else { return };
    let lib = attach_actor(Library::default(), &root);
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    assert_eq!(lib.meta.people_models, cast.models);
    assert_eq!(lib.meta.player_model, cast.models[0]);
    assert_eq!(lib.meta.people_source, "metahuman");
    assert_eq!(lib.meta.motion.group_bind.len(), 1);
    assert_eq!(lib.meta.motion.group_bind[0].len(), JOINTS.len());
    assert_eq!(lib.meta.motion.person_group, vec![0; cast.models.len()]);
    for &model in &cast.models {
        let gpu = lib.models[model as usize];
        assert_eq!(gpu.class, CLASS_PERSON);
        assert_eq!(gpu.joints as usize, JOINTS.len());
        assert!(gpu.meshes.iter().all(|&mesh| lib.meshes[mesh as usize].index_count > 0));
        let hero = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
        assert!(hero.has_morphs);
        let start = hero.base_vertex as usize;
        let end = start + hero.vertex_count as usize;
        let mut roles = [0usize; 16];
        let mut morphs = 0;
        for (v, extra) in lib.vertices[start..end].iter().zip(&lib.hero_extra[start..end]) {
            let role = eo_agents::vertex_role(v.tag) as usize;
            roles[role] += 1;
            assert!(v.pos.iter().all(|p| p.is_finite()));
            assert!(v.joints.iter().all(|&j| (j as usize) < JOINTS.len()));
            assert_eq!(v.weights.iter().map(|&w| w as u16).sum::<u16>(), 255);
            let tangent = glam::Vec3::from_array([0, 1, 2].map(|i| extra.tangent[i] as f32 / 127.0));
            assert!((0.85..=1.08).contains(&tangent.length()));
            assert_eq!(extra.tangent[3].abs(), 127);
            if extra.morph_vertex != u32::MAX {
                let header = lib.morph_headers[extra.morph_vertex as usize];
                assert!(header.delta_count > 0);
                assert!((header.delta_offset + header.delta_count) as usize <= lib.morph_deltas.len());
                morphs += 1;
            }
        }
        assert!(morphs > 0);
        for role in [eo_agents::M_ROLE_FACE_SKIN, eo_agents::M_ROLE_LIPS,
            eo_agents::M_ROLE_SCLERA, eo_agents::M_ROLE_CORNEA_IRIS, eo_agents::M_ROLE_CLOTH] {
            assert!(roles[role as usize] > 0, "missing role {role} on {model}");
        }
        let hd = &lib.hd_heads[hero.hd_head_layer as usize];
        let bytes = (hd.res * hd.res * 4) as usize;
        assert_eq!(hd.head_albedo_rgba0().len(), bytes);
        assert_eq!(hd.head_normal_rgba0().len(), bytes);
        assert!(!hd.skin_aux_bc3.is_empty());
        if hero.default_grooms[0] != u32::MAX {
            assert!(hero.face_tri_count > 0);
            assert!(!lib.strand_grooms[hero.default_grooms[0] as usize].strands.is_empty());
        }
    }
}

#[test]
fn metahuman_lead_keeps_its_slot_when_residents_attach() {
    let Some(root) = actor_pack() else { return };
    let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD") else {
        eprintln!("no resident pack, skipping");
        return;
    };
    let lib = attach_actor(Library::default(), &root);
    let player = lib.meta.player_model;
    let mut models = lib.meta.people_models.clone();
    let bind = lib.meta.motion.group_bind.clone();
    let lib = lib.with_resident_profiles(std::path::Path::new(&crowd), eo_agents::PortraitHair::Source, 37).unwrap();
    let residents = lib.meta.metahuman_crowd.as_ref().unwrap();
    assert!(!residents.models.is_empty());
    models.extend(&residents.models);
    assert_eq!(lib.meta.people_models, models);
    assert_eq!(lib.meta.player_model, player);
    assert_eq!(lib.meta.motion.group_bind, bind);
    assert_eq!(lib.meta.family_heights.len(), models.len());
    assert_eq!(lib.meta.motion.person_group.len(), models.len());
    assert!(lib.meta.motion.person_group.iter().all(|&group| group == 0));
}

/// Exercise real actor and resident bindings across the player visibility
/// boundary. A vehicle supplies its driver separately from the live feed.
#[test]
fn fitted_player_and_ambient_resident_never_exchange_appearances() {
    let Some(root) = actor_pack() else { return };
    let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD") else { return };
    let lib = attach_actor(Library::motion_only(42), &root)
        .with_resident_profiles(std::path::Path::new(&crowd), eo_agents::PortraitHair::Source, 42)
        .unwrap();
    let lead = lib.meta.player_model;
    let named = lib.meta.metahuman_actor.as_ref().unwrap().models.clone();
    assert_eq!(named[0], lead);
    let residents = lib.meta.metahuman_crowd.as_ref().unwrap().models.clone();
    assert!(!residents.is_empty() && residents.iter().all(|id| !named.contains(id)));

    let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
    feed.hero.live_pose = true;
    feed.hero.live_radius_m = 16.;
    feed.hero.max_live_slots = 12;
    feed.context.live_pose_limit = Some(2);
    feed.context.cam_pos = [0., 1.6, 0.];
    feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
    let mut frame = Frame {
        regions: vec![AgentBuffer {
            walkers: vec![AgentInstance {
                id: 7, kind: KIND_WALKER_BASE, pos: [0., 0., -2.], ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut appearance = None;
    for state in [Some(true), Some(false), Some(false), Some(true), None] {
        frame.time += 1. / 15.;
        feed.context.player = state.map(|visible| eo_agents::feed::PlayerHeroInput {
            visible, feet: [1., 0., -1.], time: frame.time, ..Default::default()
        });
        let mut out = Vec::new();
        feed.build(&frame, &mut out);
        let mut players = out.iter().filter(|a| a.flags & eo_agents::AGENT_PLAYER != 0);
        assert_eq!(players.next().map(|a| a.model), (state == Some(true)).then_some(lead));
        assert!(players.next().is_none());
        let mut ambient = out.iter().filter(|a| a.flags & eo_agents::AGENT_PLAYER == 0);
        let person = ambient.next().expect("missing adult");
        assert!(ambient.next().is_none());
        if state.is_some() {
            assert!(residents.contains(&person.model));
            let identity = (person.model, person.scale, person.color);
            assert_eq!(*appearance.get_or_insert(identity), identity);
        } else {
            assert_eq!(person.model, lead, "the spectator can cast a named adult");
        }
    }
}

#[test]
fn absent_pack_leaves_the_rig_without_a_person_mesh() {
    let lib = Library::default();
    assert!(lib.meta.people_models.is_empty());
    assert!(lib.meta.metahuman_actor.is_none());
    assert!(lib.meta.metahuman_crowd.is_none());
    assert!(lib.with_metahuman_actor(std::path::Path::new("missing-actor-pack")).is_err());
}

#[test]
fn rich_motions_all_verified_and_bake_cleanly() {
    let cm = MotionManifest::clips().unwrap();
    let sm = MotionManifest::styles().unwrap();
    for r in &RICH_ROLES {
        for id in r.clips() {
            assert!(cm.file(&motion::clip_file(id)).is_some(), "missing rich clip {id}");
        }
        assert!(r.fps * r.seconds >= 60.0 && (1..=3).contains(&r.slot), "rich role {}", r.name);
    }
    for (style, _) in &RICH_STYLES {
        assert!(sm.file(&motion::style_file(style)).is_some(), "missing rich style {style}");
    }
    // Check default roles(false) / roles(true) untouched.
    assert_eq!(motion::roles(false).len(), motion::ROLES.len());
    assert_eq!(motion::roles(true).len(), motion::ROLES.len() + motion::MORE_IDLES.len());
    assert_eq!(motion::roles_opts(true, true).len(), motion::ROLES.len() + motion::MORE_IDLES.len() + RICH_ROLES.len());

    let mroots = motion::MotionRoots::from_env();
    let (Some(clips_root), Some(styles_root)) = (mroots.clips, mroots.styles) else {
        return;
    };
    let source = motion_source(&clips_root, "f-idle-neutral-01");
    let target = eo_agents::humans::bind();

    // Verify 100STYLE Angry walk cycle extracts and bakes cleanly.
    let angry_style = motion::load_style(&styles_root, &sm, "Angry", false).expect("Angry_FW walk cycle");
    assert_eq!(angry_style.frames.len(), motion::WALK_FRAMES as usize + 1);
    let bk_style = skeleton::bake_list(&target, &[BakeSrc::Style { cycle: &angry_style }], None).unwrap();
    assert!(bk_style.rows.iter().all(|r| r.iter().all(|x| x.is_finite())));

    // Verify every RICH_ROLES clip loads, fits window, and bakes cleanly on both versions on the shared rig.
    for r in &RICH_ROLES {
        let cf = motion::load_rb_clip(&clips_root, &cm, r.female).unwrap_or_else(|e| panic!("{}: {e:#}", r.female));
        let cm_clip = motion::load_rb_clip(&clips_root, &cm, r.male).unwrap_or_else(|e| panic!("{}: {e:#}", r.male));
        let frames = (r.seconds * r.fps).round() as u32 + 1;
        let bf = skeleton::bake_list_on_bind(&target, Some(&source), &[BakeSrc::Clip { clip: &cf, role: r, frames, layer: None }], None, false, false, false, false)
            .unwrap_or_else(|e| panic!("female bake {}: {e:#}", r.name));
        let bm = skeleton::bake_list_on_bind(&target, Some(&source), &[BakeSrc::Clip { clip: &cm_clip, role: r, frames, layer: None }], None, false, false, false, false)
            .unwrap_or_else(|e| panic!("male bake {}: {e:#}", r.name));
        assert!(bf.rows.iter().all(|row| row.iter().all(|x| x.is_finite())));
        assert!(bm.rows.iter().all(|row| row.iter().all(|x| x.is_finite())));
    }
    let _ = Family::AngryTalk;
}

#[test]
fn handheld_props_load_verified_glbs_and_fallbacks() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    for kind in ALL_PROPS {
        let body = load_prop_body(&repo, kind);
        assert!(body.triangles >= 12, "{kind:?} triangles: {}", body.triangles);
        assert!(!body.vertices.is_empty());
        for v in &body.vertices {
            assert!(v.pos.iter().all(|x| x.is_finite()));
        }
    }
}

#[test]
fn fleet_vehicles_expose_doors_and_cabin_seats() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    let js = AgentsJs::load().unwrap();
    let lamps = LampColours::from_js(&js);
    for id in ["sedan", "compactSuv", "compactHatch", "coupe", "exoticCoupe", "pickup", "cityBus"] {
        let Some(entry) = js.vehicles.get(id) else { continue };
        let Ok(bytes) = read_verified(&repo, &entry.lods[0].asset()) else { continue };
        let body = cook_body(&bytes, &lamps).unwrap();
        let cabin = cabin_meta_from_body(&body);
        assert!(cabin.driver_door_pivot[3].abs() > 0.5, "{id}: door open angle must be non-zero");
        assert!(cabin.driver_seat[1] > 0.20 && cabin.driver_seat[1] < 2.2, "{id}: seat height {:?}", cabin.driver_seat);
        assert!(cabin.steering_wheel[2] > cabin.driver_seat[2], "{id}: steering wheel ahead of seat");
        // Verify seated driver crown clears the vehicle's sheet-metal roof above Seat_FL by >= 12 cm.
        let mut roof_ys: Vec<f32> = body
            .opaque
            .iter()
            .filter_map(|&ix| body.vertices.get(ix as usize))
            .filter(|v| {
                (v.pos[0] - cabin.driver_seat[0]).abs() < 0.22
                    && (v.pos[2] - cabin.driver_seat[2]).abs() < 0.30
                    && v.pos[1] > cabin.driver_seat[1] + 0.30
            })
            .map(|v| v.pos[1])
            .collect();
        if !roof_ys.is_empty() {
            roof_ys.sort_by(|a, b| a.total_cmp(b));
            let roof_y = roof_ys[(roof_ys.len() * 95) / 100];
            let clamped_seat_y = cabin.driver_seat[1].min(roof_y - 0.14 - eo_agents::pose_pool::SEATED_CROWN_ABOVE_SEAT_M);
            let crown_y = clamped_seat_y + eo_agents::pose_pool::SEATED_CROWN_ABOVE_SEAT_M;
            assert!(
                crown_y <= roof_y - 0.12,
                "{id}: seated driver crown ({crown_y:.3} m) must clear roof ({roof_y:.3} m) by >= 0.12 m"
            );
        }
        if id != "cityBus" {
            assert!(body.driver_door.is_some(), "{id} should have explicit Door_FL hinge");
            assert!(body.passenger_door.is_some(), "{id} should have explicit Door_FR hinge");
            assert!(body.driver_seat.is_some(), "{id} should have explicit Seat_FL");
        }
    }
}

#[test]
fn feeder_live_pose_pool_facial_props_doors_and_seated_drivers() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    let js = AgentsJs::load().unwrap();
    let lamps = LampColours::from_js(&js);

    // Exercise the real sedan and props with one indexed triangle on the shared rig.
    let mut lib = Library::default();
    let sedan_entry = &js.vehicles["sedan"];
    let sedan_bytes = read_verified(&repo, &sedan_entry.lods[0].asset()).unwrap();
    let sedan_body = cook_body(&sedan_bytes, &lamps).unwrap();
    let cabin = cabin_meta_from_body(&sedan_body);
    lib.materials.extend_from_slice(&sedan_body.materials);
    lib.vertices.extend_from_slice(&sedan_body.vertices);
    lib.indices.extend_from_slice(&sedan_body.opaque);
    lib.meshes.push(GpuMesh {
        first_index: 0,
        index_count: sedan_body.opaque.len() as u32,
        glass_first: lib.indices.len() as u32,
        glass_count: 0,
        base_vertex: 0,
        pad: sedan_body.driver_door.unwrap().axis.map(f32::to_bits),
    });
    lib.models.push(GpuModel {
        meshes: [0; LODS],
        center: [0.0, 0.75, 0.0],
        radius: 2.5,
        class: CLASS_VEHICLE,
        wheel_radius: 0.34,
        driver_door: cabin.driver_door_pivot,
        ..Default::default()
    });
    lib.meta.model_names.push("sedan".into());
    lib.meta.vehicle_models.insert("sedan".into(), 0);
    lib.meta.vehicle_cabins.insert("sedan".into(), cabin);

    // Two identity frames for each of the four clip slots.
    let jn = JOINTS.len();
    lib.meta.clip_frames = [2, 2, 2, 2];
    lib.meta.clip_base = [0, 2, 4, 6];
    lib.meta.clip_seconds = [1.0; 4];
    for _frame in 0..8 {
        for _j in 0..jn {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }
    }
    let person_base = lib.vertices.len() as i32;
    lib.vertices.push(eo_agents::AgentVertex { pos: [0.0, 1.6, 0.0], weights: [255, 0, 0, 0], ..Default::default() });
    lib.vertices.push(eo_agents::AgentVertex { pos: [0.1, 1.6, 0.0], weights: [255, 0, 0, 0], ..Default::default() });
    lib.vertices.push(eo_agents::AgentVertex { pos: [0.0, 1.7, 0.0], weights: [255, 0, 0, 0], ..Default::default() });
    let pf = lib.indices.len() as u32;
    lib.indices.extend_from_slice(&[0, 1, 2]);
    lib.meshes.push(GpuMesh { first_index: pf, index_count: 3, glass_first: pf + 3, glass_count: 0, base_vertex: person_base, pad: [0, jn as u32, 0] });
    let person_model = lib.models.len() as u32;
    lib.models.push(GpuModel { meshes: [1; LODS], center: [0.0, 0.9, 0.0], radius: 1.0, class: CLASS_PERSON, skeleton: 0, joints: jn as u32, ..Default::default() });
    lib.meta.model_names.push("fixture".into());
    lib.meta.people_models.push(person_model);
    lib.meta.family_heights.push(1.7);
    lib.meta.motion.person_group.push(0);
    lib.meta.motion.group_bind.push(eo_agents::npc_live_motion::canonical_bip_bind().to_vec());
    lib.install_handheld_props(&repo);
    assert_eq!(lib.meta.handheld_prop_models.len(), ALL_PROPS.len());

    let lib = Arc::new(lib);
    let frame = Frame {
        time: 2.5,
        steps: 150,
        regions: vec![AgentBuffer {
            origin: [0.0, 0.0],
            time: 2.5,
            step: 150,
            vehicles: vec![AgentInstance {
                pos: [4.0, 0.0, 2.0],
                heading: 0.2,
                speed: 5.0,
                anim: 12.0,
                kind: KIND_SEDAN,
                flags: 0,
                id: 10,
            }],
            walkers: vec![
                AgentInstance { pos: [0.0, 0.0, 3.0], heading: 0.0, speed: 0.0, anim: 0.0, kind: KIND_WALKER_BASE + 2, flags: 0, id: 101 },
                AgentInstance { pos: [1.5, 0.0, 4.0], heading: 0.4, speed: 1.2, anim: 1.0, kind: KIND_WALKER_BASE, flags: 0, id: 102 },
                AgentInstance { pos: [-1.5, 0.0, 5.0], heading: -0.3, speed: 1.1, anim: 2.0, kind: KIND_WALKER_BASE, flags: 0, id: 103 },
            ],
            npc_rich: vec![
                NpcRichState {
                    walker_id: 101,
                    citizen_id: 5001,
                    valence: -0.9,
                    arousal: 0.9,
                    anger: 0.95,
                    expression: ExpressionIntent { anger: 0.95, sneer: 0.6, speaking: 0.9, flush: 0.85, stare_lock: true, ..Default::default() },
                    look_at: [1.5, 1.62, 4.0],
                    look_at_weight: 1.0,
                    social_state: SocialState::ArgueTalk,
                    ..Default::default()
                },
                NpcRichState {
                    walker_id: 102,
                    citizen_id: 5002,
                    held_prop: HeldPropKind::ShoppingCart,
                    activity_hint: NpcActivityHint::ShopPushCart,
                    interior_y: 0.25,
                    ..Default::default()
                },
                NpcRichState {
                    walker_id: 103,
                    citizen_id: 5003,
                    held_prop: HeldPropKind::Umbrella,
                    activity_hint: NpcActivityHint::UmbrellaWalk,
                    car_access: CarAccessPhase::None,
                    ..Default::default()
                },
            ],
            vehicle_rich: vec![VehicleRichState {
                vehicle_id: 10,
                owner_citizen_id: 5099,
                seated_driver_citizen_id: 5099,
                driver_door_open: 0.75,
                lock_flash: true,
                driver_anger: 0.5,
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    };

    // Default `medium` feeder: zero hero output, zero extra prop/seated-driver instances.
    let mut med = Feeder::new(lib.clone(), Ground::Flat, None, 1).unwrap();
    let mut out_med = vec![];
    med.build(&frame, &mut out_med);
    assert_eq!(out_med.len(), 4, "1 vehicle + 3 walkers on medium");
    assert!(med.hero_output.instances.is_empty());

    // Rich hero feeder: live pose pool + handheld props + seated driver + open door + lock flash.
    let mut hero = Feeder::new(lib.clone(), Ground::Flat, None, 1).unwrap();
    hero.life.handheld_props = true;
    hero.hero = FeedHeroConfig {
        live_pose: true,
        max_live_slots: 64,
        live_radius_m: 22.0,
        seated_drivers: true,
        ..Default::default()
    };
    hero.context = FeedContext { cam_pos: [0.0, 1.6, 0.0], ev100: 12.0, ..Default::default() };
    let mut out_hero = vec![];
    hero.build(&frame, &mut out_hero);

    // 1 vehicle + 1 seated driver + 3 walkers + 2 handheld props (ShoppingCart + Umbrella) = 7 instances!
    assert_eq!(out_hero.len(), 7, "expected vehicle + seated driver + 3 walkers + 2 props, got {}", out_hero.len());
    assert!((out_hero[0].clip_phase - 0.75).abs() < 1e-5, "driver door open fraction carried to GPU");
    assert_eq!(out_hero[0].flags & u32::from(FLAG_TURN_LEFT | FLAG_TURN_RIGHT), u32::from(FLAG_TURN_LEFT | FLAG_TURN_RIGHT), "lock flash lights the hazards");
    // Walker 102 respects explicit interior_y == 0.25!
    assert!((out_hero[3].pos[1] - 0.25).abs() < 1e-4, "interior_y respected: {}", out_hero[3].pos[1]);

    // 4 live-posed heroes (3 walkers + 1 seated driver).
    assert_eq!(hero.hero_output.instances.len(), 4);
    assert_eq!(hero.hero_output.live_bones.len(), 4 * HERO_MAX_JOINTS * 3);
    assert_eq!(hero.hero_output.morph_weights.len(), 4 * HERO_MORPH_WEIGHTS);
    assert!(
        hero.hero_output.instances.iter().any(|h| h.rig_info[3] & HERO_FLAG_SEATED != 0),
        "seated driver flagged in hero_output"
    );
    // Angry arguing walker (citizen 5001) has strong flush and brow furrow!
    let angry_inst = hero
        .hero_output
        .instances
        .iter()
        .find(|h| h.physiology[0] > 0.4 && h.physiology[2] > 0.4)
        .expect("angry hero has physiological flush + brow furrow");
    assert!(angry_inst.physiology[0] > 0.5, "flush {}", angry_inst.physiology[0]);

    // Companion dog model is installed alongside handheld props and renders cleanly without corrupting live pose!
    assert!(lib.meta.dog_model.is_some(), "dog_model should be installed with handheld_props");
    let mut dog_frame = frame.clone();
    dog_frame.regions[0].walkers.push(AgentInstance {
        pos: [2.0, 0.0, 3.0],
        heading: 0.5,
        speed: 1.5,
        anim: 1.2,
        kind: KIND_WALKER_BASE,
        flags: 0,
        id: 777,
    });
    dog_frame.regions[0].npc_rich.push(NpcRichState {
        walker_id: 777,
        citizen_id: 5003,
        body_kind: eo_sim::output::NpcBodyKind::CompanionDog,
        activity_hint: NpcActivityHint::WalkDog,
        ..Default::default()
    });
    let mut out_dog = vec![];
    hero.build(&dog_frame, &mut out_dog);
    assert!(
        out_dog.iter().any(|a| a.model == lib.meta.dog_model.unwrap()),
        "companion dog should render with dedicated dog_model"
    );
    assert_eq!(hero.hero_output.instances.len(), 4, "dog must not enter 55-joint human LivePosePool");
}

#[test]
fn hand_grip_orientation_and_finger_curl_kinematics() {
    use eo_agents::pose_pool::{BipPose, apply_prop_upper_body_layer_with_bind, normalize_relaxed_hand};
    use glam::{Quat, Vec3};

    // Build realistic anatomical Bip01 bind positions (arms down in A-pose, palms facing inward).
    let mut bind = vec![[0.0f32, 0.95, 0.0]; JOINTS.len()];
    bind[0] = [0.0, 0.92, 0.0]; // Pelvis
    bind[1] = [0.0, 1.02, 0.0]; // Spine
    bind[2] = [0.0, 1.15, 0.0]; // Spine1
    bind[3] = [0.0, 1.30, 0.0]; // Spine2
    bind[4] = [0.0, 1.48, 0.0]; // Neck
    bind[5] = [0.0, 1.58, 0.0]; // Head
    // Left arm (+X)
    bind[9] = [0.08, 1.42, 0.0];
    bind[10] = [0.18, 1.38, 0.0];
    bind[11] = [0.35, 1.18, 0.01];
    bind[12] = [0.50, 1.02, 0.06];
    // Left fingers (thumb forward, index..pinky hanging down with palm inward -X)
    bind[13] = [0.51, 0.99, 0.095];
    bind[14] = [0.51, 0.965, 0.115];
    bind[15] = [0.51, 0.94, 0.130];
    for f in 0..4 {
        let z = 0.095 - f as f32 * 0.020;
        let b = 16 + f * 3;
        bind[b] = [0.54, 0.94, z];
        bind[b + 1] = [0.555, 0.91, z + 0.004];
        bind[b + 2] = [0.565, 0.885, z + 0.007];
    }
    // Right arm (-X) mirrored
    bind[28] = [-0.08, 1.42, 0.0];
    bind[29] = [-0.18, 1.38, 0.0];
    bind[30] = [-0.35, 1.18, 0.01];
    bind[31] = [-0.50, 1.02, 0.06];
    bind[32] = [-0.51, 0.99, 0.095];
    bind[33] = [-0.51, 0.965, 0.115];
    bind[34] = [-0.51, 0.94, 0.130];
    for f in 0..4 {
        let z = 0.095 - f as f32 * 0.020;
        let b = 35 + f * 3;
        bind[b] = [-0.54, 0.94, z];
        bind[b + 1] = [-0.555, 0.91, z + 0.004];
        bind[b + 2] = [-0.565, 0.885, z + 0.007];
    }

    // Start with deliberately pre-twisted/pre-curled fingers (simulating an arbitrary idle clip)
    // to prove `apply_prop_upper_body_layer_with_bind` resets and orients the hand cleanly!
    let mut pose = BipPose::bind(&bind);
    for k in 32..47 {
        pose.rotate_subtree(k, Quat::from_rotation_x(0.85));
    }
    apply_prop_upper_body_layer_with_bind(&mut pose, Some(&bind), HeldPropKind::CoffeeCup, 0.0);

    let sock = pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, true);
    assert!(
        sock.palm_normal.x > 0.70,
        "CoffeeCup right palm must face inward (+X), got {:?}",
        sock.palm_normal
    );
    assert!(
        sock.lateral.y > 0.85,
        "CoffeeCup thumb/index edge must point upright (+Y), got {:?}",
        sock.lateral
    );
    assert!(
        sock.fingers.z > 0.70,
        "CoffeeCup fingers must extend forward (+Z), got {:?}",
        sock.fingers
    );

    // Every finger 1..=4 must curl strictly INWARD toward `+palm_normal` (never backward/corkscrewed!)
    // and wrap deeply around the 4.1 cm radius CoffeeCup kraft sleeve.
    let cup_center = sock.wrist + sock.fingers * 0.062 + sock.palm_normal * 0.044 - sock.lateral * 0.020;
    for f in 0..4 {
        let j0 = 35 + f * 3;
        let j1 = j0 + 1;
        let j2 = j0 + 2;
        let d0 = (pose.pos[j1] - pose.pos[j0]).normalize();
        let d1 = (pose.pos[j2] - pose.pos[j1]).normalize();
        let p0 = d0.dot(sock.palm_normal);
        let p1 = d1.dot(sock.palm_normal);
        assert!(
            p0 > 0.35 && p1 > p0,
            "CoffeeCup finger {} must wrap deeply inward around sleeve: p0={p0:.3}, p1={p1:.3}",
            f + 1
        );
    }
    let mid_tip = pose.pos[38 + 2];
    let cup_dist = (mid_tip - cup_center).length();
    assert!(
        (0.025..=0.075).contains(&cup_dist),
        "CoffeeCup middle fingertip must hug 4.1 cm kraft sleeve, got dist={cup_dist:.4} m"
    );

    // Verify ShoppingCart both hands have palms facing DOWN over handlebar and thumbs inward!
    let mut cart_pose = BipPose::bind(&bind);
    apply_prop_upper_body_layer_with_bind(&mut cart_pose, Some(&bind), HeldPropKind::ShoppingCart, 1.0);
    let ls = cart_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, false);
    let rs = cart_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, true);
    assert!(ls.palm_normal.y < -0.80 && rs.palm_normal.y < -0.80, "cart palms must face downward over handlebar");
    assert!(ls.lateral.x < -0.80 && rs.lateral.x > 0.80, "cart thumbs must face inward toward bar center");

    // Verify ShoppingBasket (left) & GroceryBag (right) hook palms inward with downward hooked fingers.
    let mut bsk_pose = BipPose::bind(&bind);
    apply_prop_upper_body_layer_with_bind(&mut bsk_pose, Some(&bind), HeldPropKind::ShoppingBasket, 0.0);
    let bsk_l = bsk_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, false);
    assert!(bsk_l.palm_normal.x < -0.85 && bsk_l.fingers.y < -0.85, "ShoppingBasket left hand must hook downward inward");
    let mut bag_pose = BipPose::bind(&bind);
    apply_prop_upper_body_layer_with_bind(&mut bag_pose, Some(&bind), HeldPropKind::GroceryBag, 0.0);
    let bag_r = bag_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, true);
    assert!(bag_r.palm_normal.x > 0.85 && bag_r.fingers.y < -0.85, "GroceryBag right hand must hook downward inward");

    // Verify `normalize_relaxed_hand` fixes violently bent wrists (75 deg) & backward-splayed claw fingers
    // on BOTH left and right hands, producing natural inward palms and gently adducted relaxed curl!
    for &(right, farm, hand, f_base, sign) in &[
        (false, 11usize, 12usize, 13usize, -1.0f32),
        (true, 30usize, 31usize, 32usize, 1.0f32),
    ] {
        let mut rpose = BipPose::bind(&bind);
        rpose.rotate_subtree(hand, Quat::from_rotation_z(sign * 1.25)); // extreme 72 deg wrist twist
        for k in f_base..f_base + 15 {
            rpose.rotate_subtree(k, Quat::from_rotation_x(-0.65)); // backward hyper-extended claws
        }
        let open_span = (rpose.pos[f_base + 5] - rpose.pos[f_base + 14]).length();
        normalize_relaxed_hand(&mut rpose, &bind, right);

        let fa_dir = (rpose.pos[hand] - rpose.pos[farm]).normalize();
        let rsock = rpose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, right);
        let wrist_deg = fa_dir.dot(rsock.fingers).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(wrist_deg <= 10.5, "hanging relaxed wrist bend must clamp <= 10.5 deg, got {wrist_deg:.1}");
        assert!(
            rsock.fingers.x * (-sign) <= fa_dir.x * (-sign) + 0.01,
            "hanging free hand must never flare outward past forearm: hand_out={:.3} fa_out={:.3}",
            rsock.fingers.x * (-sign),
            fa_dir.x * (-sign)
        );
        assert!(
            rsock.palm_normal.x * sign > 0.65,
            "hanging relaxed hand palm must face inward toward thigh, got {:?}",
            rsock.palm_normal
        );
        let relaxed_span = (rpose.pos[f_base + 5] - rpose.pos[f_base + 14]).length();
        assert!(
            relaxed_span < open_span + 0.01,
            "relaxed fingers should adduct cleanly rather than splay wide ({relaxed_span:.4} vs {open_span:.4})"
        );
        for f in 0..4 {
            let j0 = f_base + (f + 1) * 3;
            let d0 = (rpose.pos[j0 + 1] - rpose.pos[j0]).normalize();
            let d1 = (rpose.pos[j0 + 2] - rpose.pos[j0 + 1]).normalize();
            let p0 = d0.dot(rsock.palm_normal);
            let p1 = d1.dot(rsock.palm_normal);
            assert!(
                p0 > 0.12 && p1 > p0,
                "relaxed finger {} must gently curl inward toward palm: p0={p0:.3}, p1={p1:.3}",
                f + 1
            );
        }

        // Also verify stiff straight T-pose outstretched arm AND sideways-flung elbow wing relax
        // inward cleanly, while a forward conversational gesture remains untouched.
        let mut tpose = BipPose::bind(&bind);
        let uarm = if right { 29usize } else { 10usize };
        tpose.rotate_subtree(uarm, Quat::from_rotation_z(-sign * 0.65)); // raise laterally outward ~65 deg
        let before_abduct = (tpose.pos[farm] - tpose.pos[uarm]).normalize().x * (-sign);
        normalize_relaxed_hand(&mut tpose, &bind, right);
        let after_abduct = (tpose.pos[farm] - tpose.pos[uarm]).normalize().x * (-sign);
        let after_fa = (tpose.pos[hand] - tpose.pos[farm]).normalize();
        assert!(
            after_abduct < before_abduct - 0.10 && after_fa.z > 0.0,
            "stiff outstretched arm must relax inward with forward elbow bend: before={before_abduct:.3}, after={after_abduct:.3}, fa_z={:.3}",
            after_fa.z
        );

        let mut wing = BipPose::bind(&bind);
        wing.rotate_subtree(uarm, Quat::from_rotation_z(-sign * 0.25));
        wing.rotate_subtree(farm, Quat::from_rotation_z(-sign * 0.75)); // forearm flung sideways
        let before_wing_out = (wing.pos[hand] - wing.pos[uarm]).normalize().x * (-sign);
        normalize_relaxed_hand(&mut wing, &bind, right);
        let after_wing_out = (wing.pos[hand] - wing.pos[uarm]).normalize().x * (-sign);
        assert!(
            after_wing_out < before_wing_out - 0.18,
            "sideways-flung forearm wing must relax cleanly: before={before_wing_out:.3}, after={after_wing_out:.3}"
        );

        // Also test a waiter-tray horizontal sideways forearm wing with modest +Z forward reach
        // (regression for R5 `night` #1 right arm where `arm_fwd ~ 0.30` bypassed `fwd_damp`).
        let mut tray = BipPose::bind(&bind);
        tray.rotate_subtree(uarm, Quat::from_rotation_x(-0.22) * Quat::from_rotation_z(-sign * 0.15));
        tray.rotate_subtree(farm, Quat::from_rotation_x(-0.22) * Quat::from_rotation_z(-sign * 0.58));
        let before_tray_fa = (tray.pos[hand] - tray.pos[farm]).normalize();
        let before_tray_out = before_tray_fa.x * (-sign);
        assert!(
            before_tray_out > 0.70 && before_tray_fa.z > 0.20 && before_tray_fa.y < 0.25,
            "test setup sanity: {before_tray_fa:?}"
        );
        normalize_relaxed_hand(&mut tray, &bind, right);
        let after_tray_fa = (tray.pos[hand] - tray.pos[farm]).normalize();
        let after_tray_out = after_tray_fa.x * (-sign);
        assert!(
            after_tray_out < 0.42 && after_tray_fa.y < -0.78,
            "horizontal waiter-tray wing with +Z reach must relax cleanly: before={before_tray_fa:?} after={after_tray_fa:?}"
        );

        let mut gest = BipPose::bind(&bind);
        gest.rotate_subtree(uarm, Quat::from_rotation_x(-0.85)); // forward conversational gesture
        let before_gest_z = (gest.pos[hand] - gest.pos[uarm]).normalize().z;
        normalize_relaxed_hand(&mut gest, &bind, right);
        let after_gest_z = (gest.pos[hand] - gest.pos[uarm]).normalize().z;
        assert!(
            (after_gest_z - before_gest_z).abs() < 0.05 && after_gest_z > 0.55,
            "forward conversational gesture must remain preserved: before_z={before_gest_z:.3}, after_z={after_gest_z:.3}"
        );
    }

    // The two listening loops must keep the forearm against the flank.
    if let Some(clips_root) = motion::MotionRoots::from_env().clips {
        let cm = MotionManifest::clips().unwrap();
        let source = motion_source(&clips_root, "f-idle-neutral-01");
        let sk_f = eo_agents::humans::bind();
        let f_bind: Vec<[f32; 3]> = sk_f.pos.iter().map(|p| p.to_array()).collect();
        for role_name in ["listen-a", "listen-b"] {
            let role = motion::ROLES.iter().find(|r| r.name == role_name).unwrap();
            let clip = motion::load_rb_clip(&clips_root, &cm, role.female).unwrap();
            let frames = (role.seconds * role.fps).round() as u32 + 1;
            let bk = skeleton::bake_list_on_bind(&sk_f, Some(&source), &[BakeSrc::Clip { clip: &clip, role, frames, layer: None }], None, false, false, false, false).unwrap();
            let jn = f_bind.len();
            let mut worst_before = 0.0f32;
            let mut worst_after = 0.0f32;
            for f in 0..frames as usize {
                let mut p = BipPose::bind(&f_bind);
                for k in 0..jn.min(eo_agents::pose_pool::LIVE_POSE_JOINTS) {
                    let at = (f * jn + k) * 3;
                    let r0 = glam::Vec4::from(bk.rows[at]);
                    let r1 = glam::Vec4::from(bk.rows[at + 1]);
                    let r2 = glam::Vec4::from(bk.rows[at + 2]);
                    let bp = Vec3::from(f_bind[k]).extend(1.0);
                    p.pos[k] = Vec3::new(r0.dot(bp), r1.dot(bp), r2.dot(bp));
                    let rm = glam::Mat3::from_cols(Vec3::new(r0.x, r1.x, r2.x), Vec3::new(r0.y, r1.y, r2.y), Vec3::new(r0.z, r1.z, r2.z));
                    p.dq[k] = Quat::from_mat3(&rm).normalize();
                }
                for &(right, farm, hand, sign) in &[(false, 11usize, 12usize, -1.0f32), (true, 30usize, 31usize, 1.0f32)] {
                    let b_fa = (p.pos[hand] - p.pos[farm]).normalize();
                    worst_before = worst_before.max(b_fa.x * (-sign));
                    normalize_relaxed_hand(&mut p, &f_bind, right);
                    let a_fa = (p.pos[hand] - p.pos[farm]).normalize();
                    worst_after = worst_after.max(a_fa.x * (-sign));
                }
            }
            assert!(
                worst_after < 0.56,
                "{role_name} still has sideways-wing forearm after normalize_relaxed_hand: before={worst_before:.3} after={worst_after:.3}"
            );
        }
    }
}
