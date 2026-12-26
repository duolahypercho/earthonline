//! The crowd's own cast struck through the game's own path (feed, physics, live bones), checked
//! against the physics and drawn on the processor. It cooks the cast, so it runs only on request:
//! `EO_STRUCK_SHEET=FOLDER`, and the pictures land there.
use super::*;
use crate::agents::{Ground, apply_walker_poses, patch_hero_with_physical_walkers, walker_target};
use eo_agents::feed::Feeder;
use eo_agents::library::{CookOptions, PeopleSource};
use eo_player::people_contact::WalkingBodies;
use eo_player::vehicle::{Cabin, VehicleConfig, VehicleModel};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE, NpcRichState};
use glam::DVec3;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

struct Shot {
    /// Seconds since the blow.
    at: f32,
    agents: Vec<GpuAgent>,
    hero: HeroFrameOutput,
    car: (Vec3, Quat),
    middle: Vec3,
    resumed: f32,
}

const PANEL: [usize; 2] = [420, 330];
const PX_PER_M: f32 = 125.0;

/// One panel, seen level from the walker's left side of the road.
struct Panel<'a> {
    image: &'a mut [u8],
    width: usize,
    corner: [usize; 2],
    middle: Vec3,
    depth: Vec<f32>,
}

impl Panel<'_> {
    fn triangle(&mut self, p: [Vec3; 3], colour: [f32; 3]) {
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let light = 0.35 + 0.65 * normal.dot(Vec3::new(-0.45, 0.8, -0.4).normalize()).abs();
        let at = p.map(|p| [(p.z - self.middle.z) * PX_PER_M + 0.5 * PANEL[0] as f32, PANEL[1] as f32 - 30.0 - p.y * PX_PER_M, p.x]);
        let area = (at[1][0] - at[0][0]) * (at[2][1] - at[0][1]) - (at[2][0] - at[0][0]) * (at[1][1] - at[0][1]);
        if area.abs() < 1e-6 {
            return;
        }
        let span = |k: usize, most: usize| {
            let low = at.iter().fold(f32::MAX, |m, a| m.min(a[k])).max(0.0) as usize;
            low..(at.iter().fold(f32::MIN, |m, a| m.max(a[k])).max(-1.0) + 1.0).min(most as f32) as usize
        };
        for y in span(1, PANEL[1]) {
            for x in span(0, PANEL[0]) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let edge = |a: [f32; 3], b: [f32; 3]| ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / area;
                let w = [edge(at[1], at[2]), edge(at[2], at[0]), edge(at[0], at[1])];
                if w.iter().any(|w| *w < 0.0) {
                    continue;
                }
                let depth = w[0] * at[0][2] + w[1] * at[1][2] + w[2] * at[2][2];
                let near = &mut self.depth[y * PANEL[0] + x];
                // Seen from -x.
                if depth >= *near {
                    continue;
                }
                *near = depth;
                let to = ((self.corner[1] + y) * self.width + self.corner[0] + x) * 4;
                for k in 0..3 {
                    self.image[to + k] = (colour[k] * light * 255.0).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    fn model(&mut self, lib: &Library, agent: &GpuAgent, bones: Option<&[[f32; 4]]>, tint: Option<[f32; 3]>) {
        let mesh = lib.meshes[lib.models[agent.model as usize].meshes[0] as usize];
        let base = mesh.base_vertex as usize;
        let turn = Quat::from_array(agent.rot);
        let place = |v: &eo_agents::AgentVertex| {
            let mut p = Vec3::from(v.pos);
            if let Some(bones) = bones {
                let (from, total) = (p.extend(1.0), v.weights.iter().map(|w| f32::from(*w)).sum::<f32>());
                p = v.joints.iter().zip(v.weights).fold(Vec3::ZERO, |sum, (j, w)| {
                    let row = |k: usize| glam::Vec4::from(bones[*j as usize * 3 + k]).dot(from);
                    sum + Vec3::new(row(0), row(1), row(2)) * (f32::from(w) / total)
                });
            }
            Vec3::from(agent.pos) + turn * p * agent.scale
        };
        for tri in lib.indices[mesh.first_index as usize..][..mesh.index_count as usize].chunks_exact(3) {
            let v = [0, 1, 2].map(|k| &lib.vertices[base + tri[k] as usize]);
            let row = (v[0].tag & 0xffff) as f32;
            let muted = |k: f32| 0.45 + 0.35 * (row * 2.4 + k).sin().abs();
            self.triangle(v.map(place), tint.unwrap_or([muted(0.0), muted(1.1), muted(2.0)]));
        }
    }
}

fn draw(lib: &Library, shots: &[&Shot], file: &std::path::Path) {
    let columns = 6;
    let (w, h) = (columns * (PANEL[0] + 4), shots.len().div_ceil(columns) * (PANEL[1] + 4));
    let mut image = vec![255u8; w * h * 4];
    for (k, shot) in shots.iter().enumerate() {
        let corner = [(k % columns) * (PANEL[0] + 4), (k / columns) * (PANEL[1] + 4)];
        for y in 0..PANEL[1] {
            for x in 0..PANEL[0] {
                let to = ((corner[1] + y) * w + corner[0] + x) * 4;
                let shade = if y >= PANEL[1] - 30 { [150, 146, 138] } else { [226, 232, 238] };
                image[to..to + 3].copy_from_slice(&shade);
            }
        }
        let mut panel = Panel { image: &mut image, width: w, corner, middle: shot.middle, depth: vec![f32::MAX; PANEL[0] * PANEL[1]] };
        let sedan = GpuAgent { model: lib.meta.vehicle_models["sedan"], pos: shot.car.0.to_array(), rot: shot.car.1.to_array(), scale: 1.0, ..Default::default() };
        panel.model(lib, &sedan, None, Some([0.42, 0.52, 0.66]));
        for (i, agent) in shot.agents.iter().enumerate() {
            let live = hero_of(&shot.hero, i).map(|k| &shot.hero.live_bones[rows(&shot.hero.instances[k])]);
            let person = lib.models[agent.model as usize].class == eo_agents::CLASS_PERSON;
            assert!(live.is_some() || !person, "the struck person has a live slot");
            panel.model(lib, agent, live, None);
        }
    }
    crate::bench::write_png(file, w as u32, h as u32, &image).unwrap();
}

#[test]
fn the_crowds_cast_falls_as_the_physics_has_it() {
    let Some(out) = std::env::var_os("EO_STRUCK_SHEET").map(std::path::PathBuf::from) else {
        eprintln!("skipped: EO_STRUCK_SHEET=FOLDER strikes the crowd's cast and draws it");
        return;
    };
    let people = PeopleSource::from_env();
    assert!(people != PeopleSource::Off, "no people folder");
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let cook = CookOptions { handheld_props: true, carry_grip: true, steady_heads: true, ..Default::default() };
    let lib = Arc::new(Library::load_opts(&repo, Some(&eo_assets::default_cache_dir()), &people, cook).unwrap());
    for (id, kmh, heading, speed, held) in [
        (1u32, 20.0f32, 1.57f32, 0.0f32, HeldPropKind::None),
        (2, 40.0, 1.57, 1.2, HeldPropKind::GroceryBag),
        (3, 40.0, std::f32::consts::PI, 0.0, HeldPropKind::CoffeeCup),
        (4, 60.0, -1.57, 1.2, HeldPropKind::None),
    ] {
        let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
        feed.hero.live_pose = true;
        feed.life.handheld_props = true;
        feed.context.cam_pos = [-5.0, 1.6, 6.0];
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 90.0);
        world.walking_bodies.joints = Some(true);
        let mut player = Player::new(DVec3::new(-5.0, 0.0, 0.0), 0.0);
        let car = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::ZERO, 0.0);
        player.enter_vehicle(car);
        player.vehicles[car].fit_cabin(&mut world, Cabin { foot_y: 1.0, roof_y: 1.44, foot: [-2.1, 0.95, 0.815], roof: [-1.0, 0.44, 0.625], nose_y: 0.72 });
        for _ in 0..60 {
            player.fixed_step(&mut world, &StepInput::default());
        }
        let ahead = Vec3::new(heading.sin(), 0.0, heading.cos());
        let mut at = Vec3::new(0.0, 0.0, 9.0) - ahead * speed * (6.5 / (kmh / 3.6));
        let mut struck = StruckPeople::default();
        let mut frame = eo_sim::world::Frame::default();
        let mut shots: Vec<Shot> = Vec::new();
        let (mut blow, mut off) = (None, (0.0f32, 0));
        for step in 0..60 * 16 {
            frame.time += 1.0 / 60.0;
            if blow.is_none() {
                at += ahead * speed / 60.0;
            }
            let walks = if blow.is_none() { speed } else { 0.0 };
            let walker = AgentInstance { id, kind: KIND_WALKER_BASE, pos: at.to_array(), heading, speed: walks, anim: at.x * 0.8, ..Default::default() };
            frame.regions = vec![AgentBuffer {
                walkers: vec![walker],
                npc_rich: vec![NpcRichState { walker_id: id, citizen_id: id, held_prop: held, ..Default::default() }],
                ..Default::default()
            }];
            feed.context.struck = struck.poses.keys().copied().collect();
            let mut fed = Vec::new();
            feed.build(&frame, &mut fed);
            let (fed, hero) = (Arc::new(fed), Arc::new(feed.hero_output.clone()));
            if step == 30 {
                world.physics.bodies[player.vehicles[car].body].set_linvel([0.0, 0.0, kmh / 3.6].into(), true);
            }
            world.walking_bodies.drawn = Some(drawn(fed.clone(), Some(hero.clone()), lib.clone()));
            WalkingBodies::sync(&mut world, feed.walker_slots.iter().map(|s| walker_target(s, &fed[s.index])));
            player.fixed_step(&mut world, &StepInput { brake: if blow.is_some() { 1.0 } else { 0.0 }, ..Default::default() });
            let bodies: HashMap<_, _> = world.walking_bodies.poses(&world.physics).collect();
            struck.poses = world.walking_bodies.jointed(&world.physics).collect();
            let mut agents = fed.to_vec();
            apply_walker_poses(&mut agents, &feed.walker_slots, &feed.bag_slots, &bodies, Some(&lib));
            let posed = struck.pose(&hero, &mut agents, &fed, &feed.walker_slots, &bodies, &lib);
            let hero = patch_hero_with_physical_walkers(&posed, &agents);
            let slot = feed.walker_slots[0];
            let body = agents[slot.index];
            let Some(pose) = struck.poses.values().next() else {
                if blow.is_some() {
                    break;
                }
                continue;
            };
            let from = *blow.get_or_insert(step);
            // The drawn joints are where the physics has them.
            let bind = live_bind(&lib, body.model).unwrap();
            let (joint, end) = struck::figure(bind, body.scale);
            let places = figure(joint, end).places(&pose.stance).map(|p| Vec3::from(p.to_array()));
            let (pelvis, held) = pose.stance.to_arrays();
            let seen = live_pose(&hero, &hero.instances[hero_of(&hero, slot.index).expect("a live slot")], bind).unwrap();
            let (_, turns) = struck::stance(&seen, body.scale);
            if pose.resumed == 0.0 {
                let world = |k: usize| Vec3::from(body.pos) + Quat::from_array(body.rot) * seen.pos[k] * body.scale;
                use eo_agents::pose_pool as j;
                for (part, k) in [(4, j::J_L_FARM), (6, j::J_R_FARM), (7, j::J_L_THIGH), (8, j::J_L_CALF), (9, j::J_L_FOOT), (10, j::J_R_THIGH), (11, j::J_R_CALF), (12, j::J_R_FOOT)] {
                    let apart = (world(k) - places[part]).length();
                    if apart > off.0 {
                        off = (apart, part);
                    }
                }
                for (part, turn) in turns.iter().enumerate() {
                    let apart = (Quat::from_array(body.rot) * *turn).angle_between(Quat::from_array(held[part]));
                    assert!(apart < 0.02, "part {part} is drawn {apart} rad off");
                }
            }
            let vehicle = &player.vehicles[car];
            shots.push(Shot { at: (step - from) as f32 / 60.0, agents, hero, car: (vehicle.datum(&world).as_vec3(), vehicle.pose(&world).1.as_quat()), middle: pelvis.into(), resumed: pose.resumed });
        }
        let end = shots.last().unwrap().at;
        let name = lib.meta.model_names[shots[0].agents[feed.walker_slots[0].index].model as usize].clone();
        println!("walker {id} ({name}) at {kmh} km/h: down for {end:.1} s, a drawn joint at most {:.3} m from the physics' (part {})", off.0, off.1);
        let times = [0.0, 0.07, 0.15, 0.25, 0.4, 0.6, 0.85, 1.2, 1.8].into_iter().chain((0..9).map(|k| end - 2.8 + 0.35 * k as f32));
        let picks: Vec<&Shot> = times.map(|t| shots.iter().min_by(|a, b| (a.at - t).abs().total_cmp(&(b.at - t).abs())).unwrap()).collect();
        draw(&lib, &picks, &out.join(format!("cast-{id}-{kmh}kmh.png")));
        // The physics bends the trunk at one joint, the drawing over three: that much apart at most.
        assert!(off.0 < 0.08 && shots.last().unwrap().resumed > 0.95);
    }
}
