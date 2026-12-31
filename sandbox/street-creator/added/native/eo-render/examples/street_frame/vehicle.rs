//! Static, measured vehicle placements for the sandbox inspection camera.
//! Keep the native fleet cooker, rig, glass and agent passes on the draw path.
#[path = "vehicle_driver.rs"]
mod driver;
#[path = "vehicle_assets.rs"]
mod imports;
#[path = "vehicle_motion.rs"]
mod motion;
use super::*;
use eo_agents::{AgentVertex, GpuAgent, GpuModel, library::Library, vehicles};
use glam::{DMat3, DQuat, DVec2, DVec3, Vec3Swizzles};

pub(super) struct Check {
    pub frame: usize,
    pub camera: Camera,
    pub report: Value,
    motion: Option<motion::Motion>,
    library: Library,
    instances: Vec<GpuAgent>,
}

fn enu([east, north, height]: [f64; 3]) -> DVec3 {
    DVec3::new(east, height, -north)
}

fn orientation(heading: DVec2, grade: DVec2) -> DQuat {
    let up = enu([-grade.x, -grade.y, 1.]).normalize();
    let nose = enu([heading.x, heading.y, heading.dot(grade)]).normalize();
    DQuat::from_mat3(&DMat3::from_cols(up.cross(nose), up, nose))
}

fn camera(spec: &Value, origin: DVec3) -> Result<Camera> {
    let eye = origin + enu(serde_json::from_value(spec["eye_xyz"].clone())?);
    let direction = enu(serde_json::from_value(spec["forward_xyz"].clone())?).normalize();
    let lens = spec["lens_mm"].as_f64().context("vehicle lens")?;
    ensure!(
        eye.is_finite() && direction.is_finite() && (10.0..=120.0).contains(&lens),
        "invalid vehicle camera"
    );
    let mut cam = Camera::new(
        eye.as_vec3(),
        direction.x.atan2(-direction.z) as f32,
        direction.y.asin() as f32,
        WIDTH as f32 / HEIGHT as f32,
    );
    cam.fov_y_deg = (2. * (18. / (lens as f32 * cam.aspect)).atan()).to_degrees();
    Ok(cam)
}

fn pivot(model: &GpuModel, wheel: usize) -> DVec3 {
    let [x, y, z, _] = model.wheel[wheel];
    DVec3::new(x.into(), y.into(), z.into())
}

fn part(vertex: &AgentVertex) -> Option<usize> {
    let id = (vertex.tag >> 16) & 255;
    (1..=8).contains(&id).then(|| ((id - 1) % 4) as usize)
}

fn road(geometry: &Geometry, center: DVec3, radius: f64) -> Vec<[[f64; 3]; 3]> {
    use street::sem_kind as sk;
    let mut triangles = Vec::new();
    for object in geometry.playable_objects() {
        if object.kind != ObjectKind::Street as u32 {
            continue;
        }
        let start = object.first_index as usize;
        let end = start + object.index_count as usize;
        for tri in geometry.indices[start..end].chunks_exact(3) {
            let ids = [0, 1, 2].map(|i| tri[i] as usize + object.base_vertex as usize);
            let surface = geometry.semantics[ids[0]].surface_kind;
            if !matches!(surface, sk::ASPHALT | sk::JUNCTION_PAD | sk::GUTTER) {
                continue;
            }
            let points = ids.map(|i| DVec3::from_array(geometry.vertices[i].pos.map(f64::from)));
            let [a, b, c] = points;
            let closest = center.clamp(a.min(b).min(c), a.max(b).max(c));
            if closest.xz().distance(center.xz()) < radius {
                triangles.push(points.map(|p| [p.x, p.z, p.y]));
            }
        }
    }
    triangles
}

// Test the visible tyre band against the exact resident street triangles, at
// the precision of the instance and vertex buffers. Paint is a separate pass.
fn contacts(
    geometry: &Geometry,
    lib: &Library,
    vertices: &[AgentVertex],
    agent: &GpuAgent,
    radius: f64,
    band: f64,
) -> Result<[f64; 4]> {
    let pos = DVec3::from_array(agent.pos.map(f64::from));
    let rotation = DQuat::from_array(agent.rot.map(f64::from));
    let paving = road(geometry, pos, radius + 1.);
    let mut lowest = [f64::INFINITY; 4];
    let mut tyres = Vec::new();
    for v in vertices {
        let Some(i) = part(v) else { continue };
        if vehicles::role_of_flags(lib.materials[(v.tag & 65535) as usize].flags)
            != vehicles::ROLE_TYRE
        {
            continue;
        }
        let p = DVec3::from_array(v.pos.map(f64::from));
        lowest[i] = lowest[i].min(p.y);
        tyres.push((i, p));
    }
    let mut gaps = [f64::INFINITY; 4];
    for (i, p) in tyres {
        if p.y > lowest[i] + band {
            continue;
        }
        let world = pos + rotation * p;
        let h = facades::walk_height(&paving, world.xz().to_array())
            .with_context(|| format!("wheel {i} leaves the road at {world}"))?;
        gaps[i] = gaps[i].min(world.y - h);
    }
    ensure!(
        gaps.iter().all(|g| g.abs() < 0.005),
        "native tread gaps (m) {gaps:?}"
    );
    Ok(gaps)
}

// The workshop has a rigid rear axle and independent front steering angles.
// Keep complete wheel packs together, including the local pivot, calipers and
// normals. The source suspension translation is a world vertical displacement.
fn seat_wheels(
    vertices: &mut [AgentVertex],
    model: &mut GpuModel,
    rot: DQuat,
    travel: [f64; 4],
    steer: f64,
    roll: f64,
    wheelbase: f64,
) {
    let rear = (pivot(model, 2) + pivot(model, 3)) * 0.5;
    let turns = [0, 1, 2, 3].map(|i| {
        if i < 2 {
            let curve = steer.tan() / wheelbase;
            let yaw = (wheelbase * curve).atan2(1. - pivot(model, i).x * curve);
            (pivot(model, i), DQuat::from_rotation_y(yaw))
        } else {
            // Blender local +Y is the negative body Z axis.
            (rear, DQuat::from_rotation_z(-roll))
        }
    });
    let offsets = travel.map(|t| rot.inverse() * DVec3::Y * t);
    let transform = |i: usize, p: DVec3| {
        let (center, q) = turns[i];
        center + q * (p - center) + offsets[i]
    };
    for vertex in vertices {
        let Some(i) = part(vertex) else { continue };
        let p = DVec3::from_array(vertex.pos.map(f64::from));
        vertex.pos = transform(i, p).as_vec3().to_array();
        if turns[i].1 != DQuat::IDENTITY {
            let n = vehicles::unpack_normal_fine(vertex.normal);
            vertex.normal = vehicles::pack_normal_fine(turns[i].1.as_quat() * n);
        }
    }
    for i in 0..4 {
        let at = transform(i, pivot(model, i)).as_vec3();
        model.wheel[i][..3].copy_from_slice(&at.to_array());
    }
}

impl Check {
    pub(super) fn load(
        path: &Path,
        root: &Path,
        cache: &Path,
        origin: [f64; 3],
        geometry: &Geometry,
    ) -> Result<Self> {
        let spec: Value = serde_json::from_slice(&fs::read(path)?)?;
        let recorded: [f64; 3] = serde_json::from_value(spec["origin"].clone())?;
        ensure!(
            spec["version"] == 1
                && DVec3::from_array(recorded).distance(DVec3::from_array(origin)) < 0.001,
            "vehicle proof belongs to a different street patch"
        );
        let origin = DVec3::from_array(origin);
        let frame = spec["frame"]
            .as_u64()
            .filter(|&n| n < 1800)
            .context("vehicle frame")? as usize;
        let camera = camera(&spec, origin)?;
        let body = spec["body"].as_str().context("body")?;
        let poses = spec["poses"].as_array().context("vehicle poses")?;
        ensure!(
            (1..=2).contains(&poses.len()),
            "expected one or two static vehicles"
        );
        let mut library = imports::load(root, cache, &spec)?;
        let id = library
            .model(body)
            .context("vehicle missing from native library")? as usize;
        let model = library.models[id];
        ensure!(
            model.class == eo_agents::CLASS_VEHICLE,
            "expected a vehicle"
        );
        let rear = (pivot(&model, 2) + pivot(&model, 3)) * 0.5;
        let front = (pivot(&model, 0) + pivot(&model, 1)) * 0.5;
        let wheelbase = rear.distance(front);
        ensure!(
            (wheelbase - spec["wheelbase_m"].as_f64().context("wheelbase")?).abs() < 0.0001,
            "native wheelbase mismatch: {wheelbase}"
        );
        let mesh = library.meshes[model.meshes[0] as usize];
        let referenced =
            |first: u32, count: u32| &library.indices[first as usize..(first + count) as usize];
        let count = referenced(mesh.first_index, mesh.index_count)
            .iter()
            .chain(referenced(mesh.glass_first, mesh.glass_count))
            .copied()
            .max()
            .context("empty vehicle mesh")? as usize
            + 1;
        let start = mesh.base_vertex as usize;
        let source = library.vertices[start..start + count].to_vec();
        let mut instances = Vec::new();
        let mut measurements = Vec::new();
        let mut transverse = Vec::new();
        let heading: [f64; 2] = serde_json::from_value(poses[0]["forward_xy"].clone())?;
        let lateral = enu([-heading[1], heading[0], 0.]);
        let (min, max) = source.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), v| {
                let pos = Vec3::from_array(v.pos);
                (lo.min(pos), hi.max(pos))
            },
        );
        let dimensions = max - min;
        for (n, pose) in poses.iter().enumerate() {
            let heading = DVec2::from_array(serde_json::from_value(pose["forward_xy"].clone())?);
            let grade = DVec2::from_array(serde_json::from_value(pose["grade_xy"].clone())?);
            let axle = origin + enu(serde_json::from_value(pose["rear_axle_xyz"].clone())?);
            let rot = orientation(heading, grade);
            let travel: [f64; 4] = serde_json::from_value(pose["suspension_m"].clone())?;
            let steer = pose["steering_deg"]
                .as_f64()
                .context("steering")?
                .to_radians();
            let roll = pose["rear_roll_deg"]
                .as_f64()
                .context("rear roll")?
                .to_radians();
            ensure!(
                (heading.length() - 1.).abs() < 1e-6
                    && grade.length() < 0.4
                    && axle.is_finite()
                    && rot.is_finite()
                    && steer.abs() < 0.7
                    && roll.abs() < 0.1
                    && travel.iter().all(|t| t.abs() < 0.025),
                "invalid measured vehicle pose"
            );
            let mut posed = model;
            let mut vertices = source.clone();
            seat_wheels(
                &mut vertices,
                &mut posed,
                rot,
                travel,
                steer,
                roll,
                wheelbase,
            );
            // Keep the certified LOD0 for every camera distance. Each actor
            // shares the original indices and materials but has its own suspension.
            let mut agent = eo_agents::feed::player_car(
                &library,
                body,
                (axle - rot * rear).to_array(),
                rot.to_array(),
                0.,
                0.,
                0.,
                false,
                if body == "cityBus" {
                    "#a6adb0"
                } else {
                    "#293548"
                },
            )
            .context("missing registered vehicle")?;
            agent.flags = 0;
            agent.scale = 1.;
            let band = if body == "cityBus" { 0.06 } else { 0.075 };
            let gaps = contacts(
                geometry,
                &library,
                &vertices,
                &agent,
                model.radius.into(),
                band,
            )?;
            // Measure the real submitted geometry, including mirror overhang.
            // The accepted cameras keep the complete silhouette in frame.
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            let mut ndc = Vec3::ZERO;
            let rotation = DQuat::from_array(agent.rot.map(f64::from));
            let datum = DVec3::from_array(agent.pos.map(f64::from));
            let projection = camera.view_proj_rel();
            for vertex in &vertices {
                let world = datum + rotation * DVec3::from_array(vertex.pos.map(f64::from));
                let extent = (world - origin).dot(lateral);
                low = low.min(extent);
                high = high.max(extent);
                let clip = projection * (world - camera.eye.as_dvec3()).as_vec3().extend(1.);
                ensure!(clip.w > 0., "vehicle behind inspection camera");
                ndc = ndc.max((clip.truncate() / clip.w).abs());
            }
            ensure!(
                ndc.x < 1. && ndc.y < 1.,
                "inspection camera clips the vehicle: {ndc}"
            );
            transverse.push((low, high));
            if n == 0 {
                library.vertices[start..start + count].copy_from_slice(&vertices);
                posed.meshes.fill(model.meshes[0]);
                library.models[id] = posed;
            } else {
                let index = library.meshes.len() as u32;
                library.meshes.push(eo_agents::GpuMesh {
                    base_vertex: i32::try_from(library.vertices.len())?,
                    ..mesh
                });
                library.vertices.extend(vertices);
                library
                    .meta
                    .mesh_triangles
                    .push((mesh.index_count + mesh.glass_count) / 3);
                posed.meshes.fill(index);
                agent.model = library.models.len() as u32;
                library.models.push(posed);
                library.meta.model_names.push(format!("{body} proof {n}"));
            }
            instances.push(agent);
            measurements.push(json!({"rear_axle_xyz":pose["rear_axle_xyz"],
                                     "world_datum":agent.pos,"wheel_gap_m":gaps}));
        }
        let mut report = json!({"asset":spec["asset"],"sha256":spec["sha256"],
            "dimensions_xyz_m":dimensions.to_array(),
            "body":body,"frame":frame,"lens_mm":spec["lens_mm"],"wheelbase_m":wheelbase,
            "lod0_triangles":(mesh.index_count+mesh.glass_count)/3,"instances":measurements});
        if let Some(expected) = spec["transverse_extent_gap_m"].as_f64() {
            ensure!(
                transverse.len() == 2,
                "expected a pair for the clearance check"
            );
            transverse.sort_by(|a, b| a.0.total_cmp(&b.0));
            let gap = transverse[1].0 - transverse[0].1;
            ensure!(
                gap > 0. && (gap - expected).abs() < 0.002,
                "transverse clearance mismatch: {gap}"
            );
            report["transverse_extent_gap_m"] = json!(gap);
        }
        let motion = if let Some(record) = spec.get("motion") {
            ensure!(
                (body == "sedan" && instances.len() == 2 && record.get("format").is_none())
                    || (body == "cityBus"
                        && instances.len() == 1
                        && record["format"] == "cityBus-v1"),
                "invalid moving vehicle proof"
            );
            let mut motion = motion::Motion::load(
                record,
                origin,
                geometry,
                &mut library,
                model,
                &source,
                &mut report,
            )?;
            if let Some(key) = record.get("driver_set") {
                ensure!(key == "registered-v1", "unrecognized cabin set");
                motion.seat_drivers(
                    body,
                    &mut library,
                    root,
                    &path.parent().context("vehicle sidecar")?.join("drivers"),
                    &mut report,
                )?;
            }
            Some(motion)
        } else {
            None
        };
        println!("vehicle-check {report}");
        Ok(Self {
            frame,
            camera,
            report,
            motion,
            library,
            instances,
        })
    }

    pub(super) fn is_bus(&self) -> bool {
        self.report["body"] == "cityBus"
    }

    pub(super) fn motion_length(&self) -> Option<(usize, f64)> {
        self.motion.as_ref().map(|m| (m.len(), m.fps))
    }

    pub(super) fn capture_frames(
        &self,
        requested: &[usize],
        explicit: bool,
    ) -> Result<Vec<(usize, Camera)>> {
        let Some(motion) = &self.motion else {
            return Ok(vec![(self.frame, self.camera)]);
        };
        let defaults = [0, motion.len() / 2, motion.len() - 1];
        let frames = if explicit { requested } else { &defaults };
        frames
            .iter()
            .map(|&frame| {
                let camera = if frame == self.frame {
                    self.camera
                } else {
                    motion.camera(frame).with_context(|| {
                        format!("motion frame {frame} outside 0–{}", motion.len() - 1)
                    })?
                };
                Ok((frame, camera))
            })
            .collect()
    }

    pub(super) fn motion_camera(&self, frame: usize) -> Option<Camera> {
        self.motion.as_ref()?.camera(frame)
    }

    pub(super) fn upload(
        &self,
        ctx: &GpuContext,
        renderer: &Renderer,
        frame: Option<usize>,
    ) -> Result<()> {
        let agents = if let Some(frame) = frame {
            self.motion
                .as_ref()
                .and_then(|m| m.agents(frame))
                .context("missing vehicle frame")?
        } else {
            &self.instances
        };
        let gpu = renderer
            .agents
            .get()
            .context("agent renderer not attached")?;
        ensure!(
            gpu.upload(&ctx.queue, agents) == agents.len(),
            "missing vehicle upload"
        );
        Ok(())
    }

    pub(super) fn attach(&self, ctx: &GpuContext, renderer: &mut Renderer) -> Result<()> {
        let mut look = renderer.look.options;
        look.car_materials = 1;
        look.car_reflections = 1;
        look.pbr = eo_render::brdf::PbrFeatures(eo_render::brdf::PbrFeatures::GLTF);
        renderer.look.set_options(&ctx.device, look);
        renderer.attach_agents(ctx, &self.library)?;
        self.upload(ctx, renderer, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_axes_and_grade_keep_wheels_on_the_measured_plane() {
        let heading = DVec2::new(-0.6, 0.8);
        let grade = DVec2::new(0.07, -0.02);
        let q = orientation(heading, grade);
        let nose = q * DVec3::Z;
        assert!(nose.distance(enu([-0.6, 0.8, heading.dot(grade)]).normalize()) < 1e-10);
        let up = q * DVec3::Y;
        assert!(up.distance(enu([-0.07, 0.02, 1.]).normalize()) < 1e-10);
        assert!((q * DVec3::X).distance(up.cross(nose)) < 1e-10);
    }
}
