// SPDX-License-Identifier: Apache-2.0
//! A single verified walking inspection subject, using the game's packed motion
//! sources. Never replace the player or wardrobe in the caller's library.
use super::*;
use anyhow::ensure;

/// Build an isolated motion study with a one-based actor slot. A missing
/// walk, cast, bind or correction table fails the requested study.
/// Use the same packed gait and standing slots as the fitted studio study.
pub fn cook_fitted_sample(repo: &Path, actor: &Path, fit: &Path, slot: usize) -> Result<Library> {
    sample(repo, actor, fit, slot, false, false)
}

/// The same verified input with authored ankle displacement and a single
/// material-point contact solve. This is an isolated free-walker study.
pub fn cook_measured_walk(repo: &Path, actor: &Path, fit: &Path, slot: usize) -> Result<Library> {
    sample(repo, actor, fit, slot, true, false)
}

/// Match the group cut to the same explicitly styled individual without
/// changing the free-walker study's reference groom or the resident pool.
pub fn cook_lob_sample(repo: &Path, actor: &Path, fit: &Path, slot: usize) -> Result<Library> {
    sample(repo, actor, fit, slot, false, true)
}

fn sample(repo: &Path, actor: &Path, fit: &Path, slot: usize, measured_walk: bool, lob: bool) -> Result<Library> {
    let lib = Library::cook_generated_sample(repo)?;
    let lib = lib.with_fitted_actor_style(actor, fit, slot, measured_walk, lob)?;
    let registered = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("unregistered fitted actor")?;
    let model = registered.portrait_model().context("no inspection model")?;
    registered.stature_m.context("no fitted height")?;
    ensure!(
        registered.actor_bind(model).is_some(),
        "study needs a measured skeleton"
    );
    // The studio uses the base player's gait and assigns its portrait only
    // after sampling. The fitted subject is not a crowd family.
    Ok(lib)
}

impl Library {
    /// Cook the shared generated cast and its verified walking and standing
    /// palette without installing a portrait or loading unrelated vehicles.
    pub fn cook_generated_sample(repo: &Path) -> Result<Self> {
        generated_sample(repo, false)
    }

    /// The same generated cast with the vehicle posture tail in clip 3 and
    /// the verified commuter, without cooking the rest of the traffic fleet.
    pub fn cook_cycle_sample(repo: &Path) -> Result<Self> {
        let mut b = Builder { lib: generated_sample(repo, true)?, mat_ids: HashMap::new() };
        let source = crate::bicycle::Manifest::compiled();
        let lamps = LampColours::from_js(&AgentsJs::load()?);
        let rig = &source.anchors;
        let pivot = glam::Vec3::from(rig.steer_lower);
        let axis = (glam::Vec3::from(rig.steer_upper) - pivot).normalize();
        let mut meshes = [NO_MESH; LODS];
        let mut min = glam::Vec3::splat(f32::INFINITY);
        let mut max = glam::Vec3::splat(f32::NEG_INFINITY);
        for (i, file) in source.verified(repo)?.iter().enumerate() {
            let body = crate::vehicles::cook_bicycle(file, &lamps, false)?;
            let mesh = b.body(&body);
            b.lib.meshes[mesh as usize].pad = axis.to_array().map(f32::to_bits);
            meshes[i] = mesh;
            min = min.min(body.min.into());
            max = max.max(body.max.into());
        }
        meshes[3] = meshes[2];
        let mut wheel = [rig.front_axle, rig.crank, rig.rear_axle, rig.pedal_left]
            .map(|p| [p[0], p[1], p[2], 0.]);
        for (entry, value) in wheel.iter_mut().zip(rig.saddle) { entry[3] = value; }
        let index = b.lib.models.len() as u32;
        b.lib.models.push(GpuModel {
            meshes, wheel, center: ((min + max) * 0.5).to_array(), radius: min.distance(max) * 0.5,
            driver_door: pivot.extend(0.).to_array(), class: CLASS_VEHICLE, ..Default::default()
        });
        b.lib.meta.model_names.push(crate::bicycle::MODEL_NAME.into());
        b.lib.meta.bicycle = Some(crate::bicycle::Model {
            index, anchors: rig.clone(), palette: source.palette.clone(), wheel_radius: source.wheel_radius_m,
        });
        Ok(b.lib)
    }
}

fn generated_sample(repo: &Path, vehicle_poses: bool) -> Result<Library> {
    let mut b = Builder {
        lib: Library::default(),
        mat_ids: HashMap::new(),
    };
    let opts = CookOptions {
        human_body: crate::humans::BodyStyle::Fitted,
        steady_heads: true,
        more_idles: true,
        realistic_gait: true,
        vehicle_poses,
        ..Default::default()
    };
    let roots = MotionRoots::from_env();
    cook_original(&mut b, opts, repo, &roots)?;
    b.lib.generator = Some(crate::wardrobe::Generator::new(42));
    let mut motion = crate::motion::MotionMeta::default();
    let mut sources = motion_sources(
        &roots,
        &mut motion,
        opts.more_idles,
        opts.rich_motions,
        opts.lounge_motions,
        opts.vehicle_poses,
        opts.realistic_gait,
        opts.corridor_life,
        opts.npc_hero_gait,
    )?;
    // The target has pivots but no clip nodes. The motion manifest pins
    // the source hierarchy used to retarget the standing takes.
    let clips = roots.clips.as_ref().context("missing motion clips")?;
    let source = crate::motion::Manifest::clips()?
        .read(clips, &crate::motion::clip_file("f-idle-neutral-01"))?;
    sources.standing_source = Some(rocketbox::fitted::motion_bind(&source)?);
    let target = crate::humans::refit::generated_bind(opts.human_body);
    let mut missing = Vec::new();
    let (segments, mut tables) = bake_groups(
        &[&target],
        &[false],
        &sources,
        &mut motion,
        &mut missing,
        opts.steady_heads,
        opts.rich_motions,
        opts.realistic_gait,
        opts.corridor_life,
    );
    let mut rows = tables
        .remove(0)
        .with_context(|| format!("baking the fitted motion palette: {}", missing.join(", ")))?;
    ensure!(
        motion.styled()
            && motion.realistic_gait
            && motion.loops[1..].iter().all(|l| !l.is_empty())
            && motion.fallback.is_empty()
            && motion.style_index("Neutral").is_some()
            && !motion.notes.iter().any(|s| s.contains("using fallback")),
        "the study requires verified style cycles and standing clips"
    );
    rocketbox::fitted::add_carry_gaits(&target, &mut motion, &mut rows)?;
    motion.standing = "clips".into();
    // The generated cast shares one reference rig starting at frame zero.
    let meta = &mut b.lib.meta;
    ensure!(
        meta.people_models
            .iter()
            .all(|&i| b.lib.models[i as usize].skeleton == 0),
        "unexpected generated skeleton offset"
    );
    motion.person_group = vec![0; meta.people_models.len()];
    meta.people_groups = 1;
    meta.vehicle_poses = vehicle_poses;
    meta.skeletons = 1;
    meta.people_bone_bytes = (rows.len() * 16) as u64;
    let mut base = 0;
    for k in 0..CLIPS {
        meta.clip_base[k] = base;
        meta.clip_frames[k] = if k == 0 {
            motion.styles.len() as u32 * (motion.walk_frames + 1)
        } else {
            segments
                .iter()
                .filter(|s| s.slot == k)
                .map(|s| s.frames)
                .sum()
        };
        base += meta.clip_frames[k];
        meta.clip_seconds[k] = if motion.looped(k) {
            motion.loops[k].iter().map(|l| l.seconds).sum()
        } else {
            1.0
        };
        motion.player_seconds[k] = motion.loops[k].first().map_or(1.0, |l| l.seconds);
    }
    ensure!(
        meta.clip_frames[0] == 792 && rows.len() == base as usize * rocketbox::JOINTS.len() * 3,
        "expected 24 packed walk styles and a complete motion table"
    );
    motion.slot_frames = meta.clip_frames;
    meta.motion = motion;
    b.lib.bones = rows;
    Ok(b.lib)
}
