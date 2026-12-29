// SPDX-License-Identifier: Apache-2.0
//! A fixed camera and one native pose pool for all the fitted walkers.
//! Route marks describe realized travel in metres on the flat review floor.
use super::super::{
    Library, LiveCitizenSpeechCue, LiveHeroRequest, LivePosePool, LocomotionState, Performance,
    Renderer, Session, label, player_body_loco, stage,
};
use super::{Camera, GpuAgent, GpuContext, HeroFrameOutput, JOINTS, Vec3, layer, lod, trace};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

#[path = "studio_encounter.rs"]
pub(super) mod encounter;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Group {
    focus: [f32; 3],
    elevation: f32,
    #[serde(default = "default_preroll")]
    preroll: i32,
    #[serde(default)]
    finish_step: bool,
    #[serde(default)]
    biomechanics: bool,
    #[serde(default)]
    planned_walk: bool,
    #[serde(default)]
    greet_partner: bool,
    /// Only this cast slot uses Player motion matching. The other
    /// members retain their independent live Resident controllers.
    player_slot: Option<usize>,
    // Scripted input to one existing controller. No recorded or baked pose overrides.
    player_route: Option<super::level::Route>,
    routes: Vec<Route>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Route {
    id: String,
    /// First tick and period of a continuous, translated walk cycle.
    loop_ticks: Option<[u32; 2]>,
    #[serde(default)]
    stride_only: bool,
    /// Named, registered free walk for this participant only.
    walk_style: Option<String>,
    /// Local to this citizen. Omission leaves the original pose request untouched.
    posture: Option<eo_agents::pose_pool::biomechanics::WalkPosture>,
    /// One held phone. Absolute 60 Hz ticks for raise, full, return and level.
    read_screen: Option<[u32; 4]>,
    performance: Performance,
    /// Signed change at peak free-arm reach. Positive widens the swing.
    #[serde(default)]
    free_arm_deg: f32,
    start_xz: [f64; 2],
    heading: f64,
    pace: f64,
    start: i32,
    ramp: u32,
    stop: Option<[u32; 2]>,
    resume: Option<u32>,
    upper: Option<layer::Layer>,
    /// Zero-based partner slot and inclusive listening interval, in ticks.
    listen: Option<[u32; 3]>,
    /// Actual controller observations. No curve planning or route changes.
    observed: Option<encounter::Encounter>,
    /// A scheduled input for the native reaction layer, independent of gait.
    cue: Option<encounter::Cue>,
}

// Reordering the routes or retiming a passer must not move the
// other actors' idle and gaze clocks.
fn default_preroll() -> i32 {
    95
}

impl Route {
    fn posture_request(
        &self, tick: i32,
    ) -> Option<(eo_agents::pose_pool::biomechanics::WalkPosture, Option<f32>)> {
        if self.posture.is_none() && self.read_screen.is_none() {
            return None;
        }
        // Some(0) retains the phone throughout preroll, walking and recovery.
        // Only None means an empty hand. The route's locomotion clock is independent.
        let reading = self.read_screen.map(|[first, full, back, level]| {
            let t = i64::from(tick);
            let [first, full, back, level] = [first, full, back, level].map(i64::from);
            let u = if t <= first || t >= level {
                0.
            } else if t < full {
                (t - first) as f32 / (full - first) as f32
            } else if t > back {
                (level - t) as f32 / (level - back) as f32
            } else {
                1.
            };
            u * u * (3. - 2. * u)
        });
        Some((self.posture.unwrap_or_default(), reading))
    }

    // Integrate each smoothstep analytically. A hold has zero displacement,
    // independent of how many intervening frames the camera requests.
    fn mark(&self, tick: i32) -> ([f64; 3], f64) {
        let transition = |start: i32, span: u32| {
            let t = f64::from(tick - start);
            // A Player may be in motion for the entire preroll. The
            // first sample is already travelling at cruise speed.
            if span == 0 {
                return (t.max(0.), if t >= 0. { 1. } else { 0. });
            }
            let n = f64::from(span);
            let u = (t / n).clamp(0., 1.);
            (
                n * u.powi(3) * (1. - 0.5 * u) + (t - n).max(0.),
                u * u * (3. - 2. * u),
            )
        };
        let (mut distance, mut speed) = transition(self.start, self.ramp);
        if let Some([start, span]) = self.stop {
            let (x, v) = transition(start as i32, span);
            distance -= x;
            speed -= v;
        }
        if let Some(start) = self.resume {
            let (x, v) = transition(start as i32, self.ramp);
            distance += x;
            speed += v;
        }
        let (s, c) = self.heading.to_radians().sin_cos();
        let [x, z] = self.start_xz;
        (
            [
                x + s * distance * self.pace / 60.,
                0.,
                z + c * distance * self.pace / 60.,
            ],
            speed * self.pace,
        )
    }
}

impl Group {
    pub(crate) fn needs_handset(&self) -> bool {
        self.routes.iter().any(|route| route.read_screen.is_some())
    }

    fn validate_postures(&self, last_tick: u32) -> Result<()> {
        for (i, r) in self.routes.iter().enumerate() {
            if r.posture.is_none() && r.read_screen.is_none() {
                continue;
            }
            ensure!(self.biomechanics, "posture and screen reading require biomechanics in slot {i}");
            ensure!(r.posture.unwrap_or_default().valid(), "invalid walk posture in slot {i}");
            let Some([first, full, back, level]) = r.read_screen else { continue };
            // Each route owns its hand and gaze. Other people may look
            // at the reader or carry independent instances of the phone.
            ensure!(r.cue.is_none() && r.upper.is_none() && r.listen.is_none()
                    && r.observed.is_none() && !r.stride_only && r.loop_ticks.is_none(),
                "reading needs a scheduled slot without a cue, upper layer, partner gaze or loop: {i}");
            // Group::play evaluates all ticks through the last shot, inclusive.
            // The length of a sparse shot list is not its duration.
            ensure!(full.saturating_sub(first) >= 15 && back > full
                    && level.saturating_sub(back) >= 15 && level <= last_tick,
                "invalid read_screen for slot {i}: use at least 15/1/15 ticks through {last_tick}");
        }
        Ok(())
    }

    pub(crate) fn validate(&self, spec: &Session) -> Result<()> {
        let n = self.routes.len();
        ensure!(
            (2..=8).contains(&n)
                && self.player_slot.is_none_or(|slot| slot < n && self.biomechanics
                    && spec.live_motion && !spec.hero_locomotion)
                && (60..=600).contains(&self.preroll)
                && spec.subjects.len() == 1
                && spec.subjects[0].hair == "source"
                && spec.studio_transitions
                && spec.studio_recordings.is_empty()
                && self.focus.iter().all(|v| v.is_finite())
                && (0.0..=55.).contains(&self.elevation),
            "expected one indexed cast on the review floor"
        );
        if let Some(path) = self.player_route {
            ensure!(matches!(path,super::level::Route::Left | super::level::Route::Right)
                    && self.player_slot.is_some()
                    && spec.shots.first().is_some_and(|s|s.tick==0)
                    && spec.shots.last().is_some_and(|s|s.tick==540),
                    "expected an entire standing turn on a mixed Player route");
        }
        let shot = &spec.shots[0];
        ensure!(
            spec.shots.windows(2).all(|w| w[0].tick < w[1].tick)
                && spec.shots.iter().all(|s| s.take.is_none()
                    && s.partner.is_none()
                    && s.speech.is_none()
                    && s.diagnostic_weights.is_none()
                    && s.speech_path.is_none()
                    && s.speed == 0.
                    && s.heading_deg == 0.
                    && s.street_lamp_m.is_none()
                    && s.response_probes.is_empty()
                    && s.fov_deg == shot.fov_deg
                    && s.side_deg == shot.side_deg
                    && s.distance_m == shot.distance_m
                    && s.game_camera == shot.game_camera
                    && s.hour == shot.hour
                    && s.overcast == shot.overcast),
            "group needs one camera and increasing ticks"
        );
        self.validate_postures(spec.shots.last().context("missing last group shot")?.tick)?;
        let mut names = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for (i, r) in self.routes.iter().enumerate() {
            let player = self.player_slot == Some(i);
            r.performance.validate(player)?;
            if let Some(name) = &r.walk_style {
                ensure!(!player && self.biomechanics && r.observed.is_none()
                    && !r.stride_only && r.loop_ticks.is_none() && !name.is_empty()
                    && name.len() <= 64 && r.pace > 0.,
                    "a cast walk needs a scheduled, moving Resident");
            }
            if player {
                ensure!(
                    r.observed.is_none() && r.listen.is_none() && r.upper.is_none() && !r.stride_only
                        && r.loop_ticks.is_none() && r.performance.start_tick == 0
                        && r.free_arm_deg == 0.
                        && (1.0..=1.55).contains(&r.pace)
                        && (if self.player_route.is_some() {
                            r.start == 0 && r.ramp == 45 && r.stop == Some([120,60])
                                && r.resume == Some(360) && r.heading == 0.
                        } else {
                            r.stop.is_none() && r.resume.is_none()
                                && r.start == -self.preroll && r.ramp == 0
                        }),
                    "invalid Player schedule in slot {i}"
                );
            } else {
                ensure!((60 - self.preroll..=900).contains(&r.start)
                    && (1..=180).contains(&r.ramp), "invalid route ramp for slot {i}");
            }
            ensure!(
                (-2.0..=2.0).contains(&r.free_arm_deg)
                    && (r.free_arm_deg == 0. || self.biomechanics),
                "free_arm_deg needs biomechanics and must be in [-2, 2] degrees for slot {i}"
            );
            ensure!(
                label(&r.id)
                    && names.insert(&r.id)
                    && (!r.stride_only || (self.biomechanics && r.loop_ticks.is_some()
                        && r.upper.is_none() && r.listen.is_none() && r.stop.is_none()))
                    && r.loop_ticks.is_none_or(|[a, n]| {
                        n >= 5 && a.checked_add(n).is_some_and(|end| end <= spec.shots.last().unwrap().tick)
                    })
                    && keys.insert(r.performance.citizen_key)
                    && (0.0..=1.6).contains(&r.pace)
                    && (-180.0..=180.).contains(&r.heading)
                    && r.start_xz.iter().all(|v| v.is_finite())
                    && r.listen.is_none_or(|[p, a, b]| (p as usize) < n
                        && p as usize != i
                        && a < b
                        && b <= 900),
                "invalid route, identity or partner for slot {i}"
            );
            if let Some([t, d]) = r.stop {
                ensure!(
                    t <= 900
                        && t as i32 >= r.start + r.ramp as i32
                        && (1..=180).contains(&d)
                        && r.resume.is_none_or(|u| u >= t + d && u <= 900),
                    "overlapping ramps"
                );
            } else {
                ensure!(r.resume.is_none(), "resume without stop");
            }
            if let Some(cue) = &r.cue {
                ensure!(
                    self.biomechanics && spec.live_motion && !player
                        && r.observed.is_none() && r.upper.is_none() && r.listen.is_none()
                        && r.loop_ticks.is_none() && !r.stride_only
                        && u32::try_from(r.performance.citizen_key).is_ok(),
                    "a reaction needs an unoccupied native Resident slot {i}"
                );
                cue.validate(i, n, spec.shots.last().unwrap().tick)?;
            }
            if let Some(record) = &r.observed {
                ensure!(r.stop.is_none() && r.resume.is_none() && r.listen.is_none()
                    && r.loop_ticks.is_none() && !r.stride_only, "mixed route sources");
                record.validate(i,n,spec.shots.last().unwrap().tick)?;
            }
            if let Some(layer) = &r.upper {
                layer.validate()?;
            }
        }
        Ok(())
    }

    fn camera(&self, spec: &Session) -> Camera {
        let shot = &spec.shots[0];
        let (s, c) = shot.side_deg.to_radians().sin_cos();
        let (h, k) = self.elevation.to_radians().sin_cos();
        let dir = -Vec3::new(s * k, h, c * k);
        let eye = Vec3::from(self.focus) - dir * shot.distance_m;
        let mut cam = Camera::new(
            eye,
            dir.x.atan2(-dir.z),
            dir.y.asin(),
            spec.width as f32 / spec.height as f32,
        );
        cam.fov_y_deg = shot.fov_deg;
        cam.near = 0.035;
        cam.far = 100.;
        cam
    }

    fn play(
        &self,
        spec: &Session,
        lib: &Library,
        cam: &Camera,
        mut visit: impl FnMut(u32, &[GpuAgent], &HeroFrameOutput, &[Value]) -> Result<()>,
    ) -> Result<()> {
        let cast = lib.meta.metahuman_actor.as_ref().context("no cast")?;
        let n = self.routes.len();
        let handsets = self.routes.iter().filter(|r| r.read_screen.is_some()).count();
        ensure!(
            cast.models.len() == n && cast.models.iter().collect::<BTreeSet<_>>().len() == n,
            "one route per unique fitted model required"
        );
        let binds = cast.models.iter().map(|&model| {
            let bind = cast.actor_bind(model).context("missing cast bind")?;
            Ok(eo_assets::glb::sha256_hex(bytemuck::cast_slice(bind)))
        }).collect::<Result<Vec<_>>>()?;
        let mut player = self.player_slot.map(|i| {
            super::super::player::CastPlayer::for_model(lib, cast.models[i])
        }).transpose()?;
        let mut pool = LivePosePool::new(n);
        let mut gaits: Vec<_> = self
            .routes
            .iter()
            .map(|r| {
                let mut gait = LocomotionState::default();
                gait.seed_phase(r.performance.stride_phase);
                gait
            })
            .collect();
        let m = &lib.meta.motion;
        let mut walks = vec![None; n];
        for (i, route) in self.routes.iter().enumerate() {
            let Some(name) = &route.walk_style else { continue };
            let style = gaits[i].seed_resident_walk(m, name)
                .with_context(|| format!("not a registered free walk: {name}"))?;
            let pace = m.walk_of(0, style)[1];
            let source = super::super::baked_source(lib, 0, m.walk_anim(style, 0.))?;
            ensure!(pace.is_finite() && pace > 0. && source["loop"] == name.as_str()
                && source["sha256"].as_str().is_some_and(|s| s.len() == 64),
                "invalid walk source for {name}");
            walks[i] = Some((style, pace, source));
        }
        let first = -self.preroll;
        let shot = &spec.shots[0];
        let ev100 = if !(6.0..18.).contains(&shot.hour) {
            3.
        } else if shot.overcast {
            10.
        } else {
            14.
        };
        // Evaluate everyone before carrying fitted eye positions into
        // the next native step. This keeps results independent of order.
        let track_eyes = self.routes.iter().any(|r| r.observed.is_some() || r.cue.is_some());
        let mut eyes: Vec<Option<[f32; 3]>> = vec![None; n];
        for tick in first..=spec.shots.last().unwrap().tick as i32 {
            let t = f64::from(tick - first) / 60.;
            let marks: Vec<_> = self.routes.iter().enumerate().map(|(i,r)| {
                if let Some(path) = self.player_route.filter(|_| self.player_slot == Some(i)) {
                    let step=path.sample(i64::from(tick),r.pace);
                    let [x,y,z]=step.position_m;
                    ([x+r.start_xz[0],y,z+r.start_xz[1]],step.speed_m_s,step.heading_rad)
                } else if let Some(track)=&r.observed {
                    track.mark(tick)
                } else {
                    let (pos,speed)=r.mark(tick);
                    (pos,speed,r.heading.to_radians())
                }
            }).collect();
            let mut rich = Vec::with_capacity(n);
            for (i, r) in self.routes.iter().enumerate() {
                let sample = if let Some(cue) = &r.cue {
                    Some(cue.drive(tick, i, r.performance.citizen_key as u32, &eyes)?)
                } else {
                    r.observed.as_ref().and_then(|track| track.response(tick, i))
                };
                rich.push(sample);
            }
            let mut matched_pose = None;
            let mut agents = Vec::with_capacity(n + handsets);
            let mut meta = Vec::with_capacity(n);
            let mut cues = std::collections::HashMap::new();
            for (i, r) in self.routes.iter().enumerate() {
                let (feet, speed, yaw) = marks[i];
                let key = r.performance.citizen_key;
                let is_player = self.player_slot == Some(i);
                if self.finish_step && !is_player {
                    pool.finish_level_step(key);
                }
                let gait = &mut gaits[i];
                let mut agent = player_body_loco(
                    lib,
                    gait,
                    feet,
                    yaw,
                    speed,
                    false,
                    false,
                    t + f64::from(r.performance.start_tick) / 60.,
                    1. / 60.,
                )
                .context("no fitted locomotion")?;
                agent.flags = 0;
                agent.model = cast.models[i];
                agent.scale = lib.meta.model_scale(agent.model) as f32;
                let mut proof = json!({"id":r.id,"model":agent.model,"key":key,"origin":feet,
                    "heading":r.heading,"speed":speed,"phase":gait.phase,"weight":agent.steer-1.,
                    "idle":agent.clip,"walk_anim":agent.anim});
                if let Some((style, pace, template)) = &walks[i] {
                    let frame = agent.anim.fract() * m.slot_frames[0] as f32;
                    ensure!(agent.anim == m.walk_anim(*style, gait.phase)
                        && frame as usize / (m.walk_frames as usize + 1) == *style,
                        "walk changed during the performance at {tick}");
                    let mut source = template.clone();
                    source["phase"] = json!(agent.anim);
                    source["frame"] = json!(frame);
                    proof["walk_source"] = json!({"name":r.walk_style,"index":style,
                        "source":source,"stride_m":gait.active_stride_m,"natural_pace":pace,
                        "style_count":m.styles.len()});
                }
                if let Some(track)=&r.observed {
                    proof["heading"]=json!(yaw.to_degrees());
                    proof["observed"]=track.proof(tick);
                    let engagement=track.gaze(tick);
                    if engagement>0. {
                        let target = eyes[track.partner].context("missing previous peer sample")?;
                        proof["observed"]["target"] = json!(target);
                        proof["observed"]["target_tick"] = json!(tick-1);
                        cues.insert(key,LiveCitizenSpeechCue{
                            conversation_partner_world:Some(target),
                            listening_engagement:engagement,
                            ..Default::default()
                        });
                        if self.biomechanics {
                            let gain = track.attention(tick);
                            pool.set_partner_attention(key, gain);
                            proof["partner_attention"] = json!(gain);
                        }
                        proof["partner"]=json!(self.routes[track.partner].id);
                    }
                }
                if is_player {
                    let member = player.as_mut().context("no fitted Player")?;
                    // Only standing turns are allowed. During the turn both
                    // velocities are zero. The restart accelerates on the new heading.
                    let acceleration=self.player_route.map_or([0.;2], |path| {
                        let prev=path.sample(i64::from(tick)-1,r.pace);
                        let (s,c)=yaw.sin_cos();
                        let (ps,pc)=prev.heading_rad.sin_cos();
                        [((speed*s-prev.speed_m_s*ps)*60.) as f32,
                         ((speed*c-prev.speed_m_s*pc)*60.) as f32]
                    });
                    let step = super::super::player::Step {
                        time: t, heading: yaw, speed, accel: 0., ground_y: feet[1],
                        // As on a stair pause, carry shoe fitting across both ramps and the hold.
                        // The diagnostic regime still comes directly from the Hero controller.
                        fit_walk: true, flat: true, braking: self.player_route.is_some() && speed<r.pace,
                    };
                    let (pose, fit, mut source) = step.solve_xz(
                        lib, &member.db, member.bind, &mut member.controller, &agent,
                        |_, _| 0., tick >= 0, acceleration,
                    )?;
                    if let Some(path) = self.player_route {
                        if tick >= 0 {
                            source["route"]=json!(path.sample(i64::from(tick),r.pace));
                            source["accel_xz"]=json!(acceleration);
                            source["fitted"]=json!(fit);
                        }
                    } else {
                        ensure!(tick < 0 || fit, "Player lost Walk at tick {tick}");
                    }
                    if fit {
                        pool.fit_player_walk(key);
                        // Only the opt-in mixed Player route has a grounded
                        // start, stop, standing pivot and restart on flat ground.
                        if self.player_route.is_some() {
                            if agent.speed <= 0.15 {
                                pool.ground_player_route(key);
                            }
                            // Keep the existing stance until this controller
                            // actually leaves the standing speed range.
                            if agent.speed < 0.05 || gait.accel_fwd < -0.1 {
                                pool.finish_player_step(key, agent.speed, gait.phase);
                            }
                        }
                    }
                    pool.roll_walk_foot(key);
                    matched_pose = Some(pose);
                    proof = json!({"id":r.id, "model":agent.model, "key":key, "origin":feet,
                        "heading":(if self.player_route.is_some() {yaw.to_degrees()} else {r.heading}),
                        "speed":speed, "phase":gait.phase, "player":source});
                }
                if self.biomechanics {
                    let params = eo_agents::pose_pool::biomechanics::Gait::for_motion(
                        gait, speed, 0., None, false,
                    );
                    pool.set_gait(key, params);
                    if let Some((posture, reading)) = r.posture_request(tick) {
                        ensure!(pool.set_walking_posture(key, posture, reading),
                            "walking posture rejected at tick {tick}, slot {i}");
                        proof["posture"] = json!(posture);
                        proof["read_screen"] = json!(r.read_screen);
                        proof["read_mix"] = json!(reading);
                    }
                    if r.free_arm_deg != 0. {
                        pool.set_free_arm_swing(key, r.free_arm_deg);
                        proof["requested_free_arm_deg"] = json!(r.free_arm_deg);
                    }
                    if r.observed.is_some() || (!self.planned_walk && self.finish_step
                            && !is_player && !r.stride_only && r.loop_ticks.is_none()) {
                        // A walking rehearsal without a schedule receives the
                        // same measured support as a recorded controller.
                        // Only a scheduled route supplies a future start.
                        pool.plan_level_walk(key,speed as f32,gait.phase,None);
                    } else if self.planned_walk && !is_player && !r.stride_only {
                        let start = r.resume.filter(|_| r.stop.is_some_and(|[t, _]| tick >= t as i32))
                            .map_or(r.start, |t| t as i32);
                        let until = (start - tick) as f32 / 60.;
                        pool.plan_level_walk(key, speed as f32, gait.phase, Some(until));
                    }
                    if r.stride_only {
                        pool.stride_loop(key);
                    }
                    proof["gait"] = json!(params);
                }
                if let Some(layer) = &r.upper {
                    layer.update(&mut pool, lib, key, i64::from(tick), Some(&mut proof))?;
                    if self.greet_partner {
                        if let Some(record) = &r.observed {
                            pool.greet_partner_weighted(key, record.greeting_weight(tick));
                        } else if r.listen.is_some() {
                            pool.greet_partner(key);
                        }
                    }
                }
                if let Some([p, a, b]) = r.listen
                    && (a as i32..=b as i32).contains(&tick)
                {
                    let [x, _, z] = marks[p as usize].0;
                    let edge = (tick - a as i32).min(b as i32 - tick);
                    let fraction = (edge as f32 / 24.).min(1.);
                    let engagement = fraction * 0.65;
                    if self.biomechanics {
                        pool.set_partner_attention(key, fraction);
                        proof["partner_attention"] = json!(fraction);
                    }
                    cues.insert(
                        key,
                        LiveCitizenSpeechCue {
                            conversation_partner_world: Some([x as f32, 1.58, z as f32]),
                            listening_engagement: engagement,
                            ..Default::default()
                        },
                    );
                    proof["partner"] = json!(self.routes[p as usize].id);
                }
                if let (Some(cue), Some(sample)) = (&r.cue, &rich[i]) {
                    proof["scripted_reaction"] = cue.proof(tick, sample);
                }
                proof["bind_sha256"] = json!(binds[i]);
                meta.push(proof);
                agents.push(agent);
            }
            pool.set_live_cues(cues);
            let requests: Vec<_> = agents
                .iter()
                .enumerate()
                .map(|(i, agent)| LiveHeroRequest {
                    citizen_key: self.routes[i].performance.citizen_key,
                    agent_index: i as u32,
                    agent,
                    rich: rich[i].as_ref(),
                    region_origin: [0.; 2],
                    dist_to_cam: cam.eye.distance(Vec3::from_slice(&agent.pos)),
                    seated_wheel_local: None,
                    seated_steer_rad: 0.,
                    ev100,
                    cold_fog: 0.,
                    rain_wetness: 0.,
                    wind_world: Vec3::ZERO,
                    emit_strands: true,
                    pose_override: if self.player_slot == Some(i) {
                        matched_pose.as_ref()
                    } else {
                        None
                    },
                })
                .collect();
            let (frame, evaluated) = pool.evaluate(lib, &requests, t, |_, _| 0.);
            ensure!(
                frame.instances.len() == n
                    && frame.live_bones.len() == n * 3 * eo_agents::HERO_MAX_JOINTS,
                "incomplete group at {tick}"
            );
            if track_eyes {
                use eo_agents::pose_pool::{J_LEYE, J_REYE};
                for (i, agent) in agents.iter().enumerate() {
                    let one = pose(&frame, i)?;
                    let inst = &one.instances[0];
                    let bind = cast.actor_bind(agent.model).context("no fitted eyes")?;
                    let midpoint = (super::local(bind, &one, J_LEYE)
                        + super::local(bind, &one, J_REYE)) * 0.5;
                    let target = Vec3::from_slice(&inst.pos_scale)
                        + super::Quat::from_array(inst.rot) * (midpoint * inst.pos_scale[3]);
                    ensure!(target.is_finite(), "invalid eye for partner {i}");
                    eyes[i] = Some(target.to_array());
                }
            }
            if handsets > 0 {
                for (i, route) in self.routes.iter().enumerate() {
                    if route.read_screen.is_none() { continue; }
                    let applied = pool.last_screen_read(route.performance.citizen_key)
                        .with_context(|| format!("no fitted phone grip or gaze at tick {tick}, slot {i}"))?;
                    ensure!(route.posture_request(tick).and_then(|(_,w)| w)==Some(applied),
                        "stale phone pose at tick {tick}, slot {i}");
                }
            }
            if tick < 0 {
                continue;
            }
            for (i, r) in self.routes.iter().enumerate() {
                if self.player_slot != Some(i) {
                    let tel = pool
                        .last_live_motion_telemetry(r.performance.citizen_key)
                        .context("missing NPC solve")?;
                    meta[i]["telemetry"] = json!(tel);
                }
                meta[i]["recovery"] = json!(pool.last_recovery(r.performance.citizen_key));
                meta[i]["walk_transfer"] = json!(pool.last_walk_transfer(r.performance.citizen_key));
            }
            if handsets != 0 {
                use eo_agents::pose_pool::{J_LEYE, J_REYE};
                use eo_agents::props::{LiveHands, emit_handheld_prop};
                use eo_sim::output::HeldPropKind;
                // Keep every body at its original agent index. Camera sorting
                // can change the order of evaluated heroes and palette slots.
                for (i, route) in self.routes.iter().enumerate() {
                    if route.read_screen.is_none() { continue; }
                    let actor = &agents[i];
                    let owner = evaluated.iter().find(|e| e.instance.mesh_slice[3] as usize == i)
                        .context("missing live phone owner")?;
                    let hands = owner.live_hands();
                    // The native Phone selector normally chooses the higher wrist.
                    // Offer only the actual right socket to both alternatives so
                    // a passing left arm cannot cause an unplanned hand exchange.
                    let socket = LiveHands { left: hands.right, right: hands.right };
                    let item = emit_handheld_prop(lib, actor, HeldPropKind::Phone,
                        Some(&socket), actor.pos[1]).context("live handset emission failed")?;
                    let rot = super::Quat::from_array(item.rot);
                    let position = Vec3::from_array(item.pos);
                    let normal = rot * Vec3::Z;
                    // Front face of the registered phone-display-active surface.
                    let screen = position + normal * (0.00432 * item.scale);
                    let one = pose(&frame, i)?;
                    let inst = &one.instances[0];
                    let bind = cast.actor_bind(actor.model).context("no fitted phone owner")?;
                    let world = super::Quat::from_array(inst.rot);
                    let eyes = Vec3::from_slice(&inst.pos_scale) + world * (
                        (super::local(bind, &one, J_LEYE) + super::local(bind, &one, J_REYE))
                        * (0.5 * inst.pos_scale[3]));
                    // Same post-IK +Z binocular axis as the native eye shader.
                    let axis = |j: usize| {
                        let r = &one.live_bones[3 * j..];
                        Vec3::new(r[0][2], r[1][2], r[2][2])
                    };
                    let optical = (world * (axis(J_LEYE) + axis(J_REYE))).try_normalize()
                        .context("invalid final eye axes")?;
                    let ray = (screen - eyes).try_normalize().context("invalid eye to screen ray")?;
                    let camera = (cam.eye - screen).try_normalize().context("invalid camera ray")?;
                    ensure!(Some(item.model) == lib.meta.phone_model && item.model != eo_agents::NO_MESH
                        && item.scale.is_finite() && item.scale > 0. && position.is_finite()
                        && rot.is_normalized() && eyes.is_finite() && hands.left.wrist.is_finite()
                        && hands.right.wrist.is_finite() && hands.right.palm_normal.is_finite()
                        && hands.right.fingers.is_finite() && hands.right.lateral.is_finite(),
                        "invalid phone, eye or socket transform at {tick} actor {i}");
                    meta[i]["handset"] = json!({
                        "agent_index":agents.len(), "owner_index":i, "hand":"right",
                        "model":item.model, "pos_m":item.pos, "rot_xyzw":item.rot, "scale":item.scale,
                        "wrists_m":[hands.left.wrist.to_array(), hands.right.wrist.to_array()],
                        "eyes_m":eyes.to_array(), "optical_axis":optical.to_array(),
                        "screen_m":screen.to_array(), "screen_normal":normal.to_array(),
                        "distance_m":eyes.distance(screen), "facing_cos":normal.dot(-ray).clamp(-1., 1.),
                        "aim_cos":optical.dot(ray).clamp(-1., 1.),
                        "camera_cos":normal.dot(camera).clamp(-1., 1.),
                        "gpu_agent_sha256":eo_assets::glb::sha256_hex(bytemuck::bytes_of(&item)),
                    });
                    agents.push(item);
                }
            }
            visit(tick as u32, &agents, &frame, &meta)?;
        }
        Ok(())
    }
}

// Draw order depends on distance. Only the agent index identifies a route.
// Extract a read-only copy for the existing single-pose measurement code.
fn pose(frame: &HeroFrameOutput, i: usize) -> Result<HeroFrameOutput> {
    let mut inst = *frame
        .instances
        .iter()
        .find(|v| v.mesh_slice[3] as usize == i)
        .context("missing actor")?;
    let len = 3 * eo_agents::HERO_MAX_JOINTS;
    let base = inst.rig_info[0] as usize * len;
    let bones = frame
        .live_bones
        .get(base..base + len)
        .context("invalid palette")?;
    ensure!(
        inst.rig_info[1] == 55 && bones.iter().flatten().all(|v| v.is_finite()),
        "invalid joint"
    );
    inst.rig_info[0] = 0;
    Ok(HeroFrameOutput {
        instances: vec![inst],
        live_bones: bones.to_vec(),
        ..Default::default()
    })
}

fn hash(frame: &HeroFrameOutput) -> String {
    eo_assets::glb::sha256_hex(bytemuck::cast_slice(&frame.live_bones[..3 * JOINTS.len()]))
}

pub(crate) fn export(spec: &Session, group: &Group, out: &Path) -> Result<()> {
    let lib = spec.subjects[0].library(spec)?;
    let cast = lib.meta.metahuman_actor.as_ref().context("missing cast")?;
    let cam = group.camera(spec);
    let mut file = BufWriter::new(File::create_new(out.join("ensemble.json"))?);
    let mut header = serde_json::to_string(&json!({"hz":60,"manifest":cast.manifest_sha256,"attention_envelopes":true,
        "models":&cast.models,"fit":cast.fit_sha256,"parents":super::JOINT_PARENT.to_vec(),"names":JOINTS.iter().map(|(_,name)|name).collect::<Vec<_>>()}))?;
    header.pop();
    write!(file, "{header},\"frames\":[")?;
    group.play(spec, &lib, &cam, |tick, agents, frame, meta| {
        let mut people = meta.to_vec();
        for (i, person) in people.iter_mut().enumerate() {
            let model = agents[i].model;
            let one = pose(frame, i)?;
            let bind = cast.actor_bind(model).context("missing fitted bind")?;
            let joints = trace(bind, &one, &cam, None, 0.);
            let rows = joints.as_array().unwrap();
            for k in ["xyz", "uv", "stretch"] {
                person[k] = Value::Array(rows.iter().map(|j| j[k].clone()).collect());
            }
            person["soles"] = lod::measure(&lib, model, bind, &one, None, 0.)?;
            let pose = super::transitions::Pose::read(bind, &one)?;
            person["local_xyzw"] = json!(pose.relative.map(|q| q.to_array()).to_vec());
            person["bone_sha256"] = json!(hash(&one));
            person["position_scale"] = json!(one.instances[0].pos_scale);
            person["rotation"] = json!(one.instances[0].rot);
        }
        if tick > 0 {
            file.write_all(b",")?;
        }
        serde_json::to_writer(&mut file, &json!({"tick":tick,"people":people}))?;
        Ok(())
    })?;
    file.write_all(b"]}")?;
    file.flush()?;
    Ok(())
}

pub(crate) fn film(
    spec: &Session,
    group: &Group,
    out: &Path,
    ctx: &GpuContext,
    renderer: &mut Renderer,
    target: &stage::Target,
) -> Result<()> {
    let lib = spec.subjects[0].library(spec)?;
    renderer.attach_agents(ctx, &lib)?;
    let gpu = renderer.agents.get().context("missing people pass")?;
    let live = gpu.hero().context("missing hero pipeline")?;
    let cam = group.camera(spec);
    let shot = &spec.shots[0];
    renderer.look.set_time_of_day(shot.hour);
    let mut sky = shot.sky(renderer.look.sky.options());
    sky.contact = true;
    renderer.look.set_sky_options(sky);
    let mut next = 0;
    group.play(spec, &lib, &cam, |tick, agents, frame, meta| {
        let shot = &spec.shots[next];
        if tick != shot.tick {
            return Ok(());
        }
        let n = meta.len();
        ensure!(agents.len() == n + group.routes.iter().filter(|r| r.read_screen.is_some()).count(),
            "group actor and handset count mismatch");
        for pass in 0..=if next == 0 { 4 } else { 0 } {
            renderer.look.sky.set_clock(0., 0.);
            renderer.look.sky.lab_recut_shots();
            renderer.look.invalidate();
            renderer
                .look
                .align_frame_phase(eo_render::CAPTURE_PHASE_PERIOD);
            live.set_portrait_view(&cam, None);
            let counts = gpu.upload_hero_output(&ctx.queue, agents, frame);
            ensure!(counts == (agents.len(), n), "incomplete upload {counts:?}");
            renderer.probe.reset();
            renderer.hero_probe().context("missing hero probe")?.reset();
            let (pixels, calls) = target.render(ctx, renderer, &cam, true)?;
            if next == 0 && pass < 4 {
                continue;
            }
            let mut drawn =
                live.color_agent_indices(calls.context("missing camera draw counters")?);
            drawn.sort_unstable();
            ensure!(
                drawn.iter().copied().eq(0..n),
                "missing camera draws at {tick}: {drawn:?}"
            );
            let mut draws = live.portrait_draws();
            let rows = draws.as_array_mut().context("missing draws")?;
            ensure!(rows.len() == n, "missing draw records");
            for (i, agent) in agents[..n].iter().enumerate() {
                let row = rows
                    .iter_mut()
                    .find(|d| d["agent_index"] == i)
                    .context("no draw for actor")?;
                let one = pose(frame, i)?;
                let inst = &one.instances[0];
                let (slot, actual) = live
                    .uploaded_portrait(agent.model, inst.mesh_slice[0])
                    .context("fitted walker missing after LOD selection")?;
                ensure!(
                    actual.rot == inst.rot
                        && actual.pos_scale == inst.pos_scale
                        && row["slot"] == slot
                        && actual.mesh_slice[3] as usize == i,
                    "mismatched transform at {tick} actor {i}"
                );
                row["rotation"] = json!(actual.rot);
                ensure!(
                    row["model"] == agent.model
                        && row["pose_status"] == "complete"
                        && row["pose_upload"]["bone_sha256"] == hash(&one)
                        && row["encoded"]["morph_skin"] == true
                        && row["encoded"]["skin_cloth_indices"].as_u64().unwrap_or(0) > 0,
                    "mismatched camera pose at {tick} actor {i}: {row}"
                );
            }
            let mut receipt = json!({"tick":tick,"agents":meta,"draws":draws,"drawn":drawn,
                "exposure":renderer.look.frame().exposure});
            if agents.len() > n {
                // Hero counters cover bodies only. Join the actual opaque and
                // glass camera commands to the renderer's retained scatter list.
                // Submission cannot establish depth visibility of screen pixels.
                let commands = gpu.commands_readback(ctx)?;
                let scatter = gpu.camera_scatter_readback(ctx)?
                    .context("phone camera evidence requires --clip")?;
                let model = lib.meta.phone_model.context("missing handset model")?;
                let ids = &lib.models[model as usize].meshes;
                let mesh = ids[0] as usize;
                let gpu_mesh = &lib.meshes[mesh];
                let mut prop_draws = Vec::new();
                let mut prop_drawn = BTreeSet::new();
                let mut instance_counts = [0usize; 2];
                for (pass, (indices, first)) in [
                    (gpu_mesh.index_count, gpu_mesh.first_index),
                    (gpu_mesh.glass_count, gpu_mesh.glass_first),
                ].into_iter().enumerate() {
                    if indices == 0 { continue; }
                    let cmd = commands.get(pass * gpu.mesh_count as usize + mesh)
                        .context("missing handset command")?;
                    ensure!(cmd[0] == indices && cmd[2] == first && cmd[3] == gpu_mesh.base_vertex as u32,
                        "camera command differs from handset mesh");
                    let end = cmd[4].checked_add(cmd[1]).context("phone camera command overflow")?;
                    let entries = scatter.get(cmd[4] as usize..end as usize)
                        .context("handset camera scatter out of range")?;
                    let mut seen = BTreeSet::new();
                    for &entry in entries {
                        let index = (entry & 0x0fff_ffff) as usize;
                        let lod = (entry >> 28) as usize;
                        let item = agents.get(index).context("phone outside upload")?;
                        ensure!(index >= n && item.model == model && ids.get(lod) == Some(&(mesh as u32))
                            && seen.insert(index), "wrong or repeated camera handset {index}");
                        if pass == 0 {
                            let (owner, record) = meta.iter().enumerate()
                                .find(|(_, person)| person["handset"]["agent_index"] == index)
                                .context("camera handset has no owner")?;
                            let digest = eo_assets::glb::sha256_hex(bytemuck::bytes_of(item));
                            let h = &record["handset"];
                            ensure!(h["owner_index"] == owner && h["gpu_agent_sha256"] == digest
                                && h["model"] == model, "handset identity mismatch");
                            prop_draws.push(json!({"agent_index":index, "owner_index":owner,
                                "model":model, "mesh":mesh, "lod":lod,
                                "pos_m":item.pos, "rot_xyzw":item.rot, "scale":item.scale,
                                "gpu_agent_sha256":digest, "opaque_indices":gpu_mesh.index_count,
                                "glass_indices":gpu_mesh.glass_count}));
                        }
                    }
                    ensure!(seen.iter().copied().eq(n..agents.len()),
                        "missing camera handset at {tick} pass {pass}: {seen:?}");
                    instance_counts[pass] = seen.len();
                    prop_drawn.extend(seen);
                }
                prop_draws.sort_unstable_by_key(|v| v["agent_index"].as_u64());
                receipt["prop_drawn"] = json!(prop_drawn);
                receipt["prop_draws"] = json!(prop_draws);
                receipt["prop_counts"] = json!({"uploaded_agents":counts.0, "uploaded_heroes":counts.1,
                    "submitted_props":prop_drawn.len(), "opaque_instances":instance_counts[0],
                    "glass_instances":instance_counts[1]});
            }
            target.write(&out.join(format!("{}.png", shot.name)), &pixels)?;
            serde_json::to_writer(
                File::create_new(out.join(format!("{}.json", shot.name)))?,
                &receipt,
            )?;
            eprintln!("group tick {tick} checked {n} draws");
        }
        next += 1;
        Ok(())
    })?;
    ensure!(next == spec.shots.len(), "missing group frames");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reading_cast() -> Group {
        let route = |id: &str, key: u64| json!({
            "id":id, "performance":{"citizen_key":key,"stride_phase":0.2},
            "start_xz":[0.,0.], "heading":0., "pace":1.3, "start":0, "ramp":30
        });
        serde_json::from_value(json!({
            "focus":[0.,1.,0.], "elevation":0., "biomechanics":true,
            "routes":[route("a",1),route("b",2)]
        })).unwrap()
    }

    #[test]
    fn screen_clock_keeps_the_phone_and_leaves_the_other_slot_alone() {
        let mut cast = reading_cast();
        cast.routes[0].read_screen = Some([3, 23, 24, 44]);
        cast.validate_postures(44).unwrap();
        assert!(cast.routes[1].posture_request(23).is_none());
        let r = &cast.routes[0];
        for (t, expected) in [(-103, 0.), (0, 0.), (3, 0.), (8, 0.15625), (13, 0.5),
                              (23, 1.), (24, 1.), (34, 0.5), (39, 0.15625), (44, 0.), (71, 0.)] {
            let (posture, reading) = r.posture_request(t).unwrap();
            assert_eq!(reading, Some(expected));
            assert!(posture.valid());
        }
        cast.routes[1].posture = Some(serde_json::from_value(json!({
            "bearing":"Firm", "mix":0.5, "spine_deg":-4., "neck_deg":8.
        })).unwrap());
        cast.validate_postures(44).unwrap();
        let (pose, reading) = cast.routes[1].posture_request(-103).unwrap();
        assert_eq!(json!(pose)["bearing"], "Firm");
        assert_eq!(reading, None);
    }

    #[test]
    fn screen_clock_and_slot_conflicts_are_rejected() {
        let mut cast = reading_cast();
        for clock in [[0,14,16,31], [0,15,15,31], [0,15,17,31], [0,15,16,32],
                      [u32::MAX,15,16,31], [0,15,u32::MAX,31]] {
            cast.routes[0].read_screen = Some(clock);
            assert!(cast.validate_postures(31).is_err());
        }
        cast.routes[0].read_screen = Some([0,15,16,31]);
        cast.validate_postures(31).unwrap();
        cast.biomechanics = false;
        assert!(cast.validate_postures(31).is_err());
        cast.biomechanics = true;
        cast.routes[1].read_screen = Some([0,15,16,31]);
        cast.validate_postures(31).unwrap();
        cast.routes[1].listen = Some([0,1,31]);
        assert!(cast.validate_postures(31).is_err());
        cast.routes[1].read_screen = None;
        cast.validate_postures(31).unwrap();
        cast.routes[1].listen = None;
        cast.routes[0].loop_ticks = Some([0,30]);
        assert!(cast.validate_postures(31).is_err());
    }

    #[test]
    fn simultaneous_readers_keep_their_own_clock_and_slot() {
        let mut cast = reading_cast();
        cast.routes[0].read_screen = Some([0, 15, 60, 90]);
        cast.routes[1].read_screen = Some([45, 75, 90, 105]);
        cast.validate_postures(105).unwrap();
        for (tick, first, second) in [(15,1.,0.), (60,1.,0.5), (75,0.5,1.), (90,0.,1.)] {
            assert_eq!(cast.routes[0].posture_request(tick).unwrap().1, Some(first));
            assert_eq!(cast.routes[1].posture_request(tick).unwrap().1, Some(second));
        }
        cast.routes[0].listen = Some([1,0,20]);
        assert!(cast.validate_postures(105).is_err());
        cast.routes[0].read_screen = None;
        cast.validate_postures(105).unwrap();
        assert!(cast.routes[0].posture_request(15).is_none());
    }

    #[test]
    fn continuous_braking_and_late_restart() {
        let r = Route {
            id: String::from("cross"),
            performance: Performance::default(),
            free_arm_deg: 0.,
            start_xz: [1., 2.],
            heading: 90.,
            pace: 1.3,
            start: 0,
            ramp: 30,
            stop: Some([120, 60]),
            resume: Some(245),
            upper: None,
            listen: None,
            observed: None,
            cue: None,
            loop_ticks: None,
            stride_only: false,
            walk_style: None,
            posture: None,
            read_screen: None,
        };
        assert_eq!(r.mark(-1), r.mark(0));
        assert_eq!(r.mark(180), r.mark(245));
        assert!((r.mark(180).0[0] - 3.925).abs() < 1e-9);
        assert_eq!(r.mark(180).1, 0.);
        for t in 0..310 {
            let d = (r.mark(t + 1).0[0] - r.mark(t - 1).0[0]) * 30.;
            assert!((d - r.mark(t).1).abs() < 0.0015);
        }
    }
}
