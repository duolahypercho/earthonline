//! Opt-in two-car proof. Each frame uses the native agent rig, with
//! a finite set of shared wheel travel variants fitted to the road.
use super::*;
#[path = "vehicle_bus_motion.rs"]
mod bus;
use std::collections::HashMap;

const STEP_M: f64 = 0.002;
const MAX_TRAVEL: i32 = 6;
const DIAGONAL: [f64; 4] = [1., -1., -1., 1.];

struct Frame {
    camera: Camera,
    agents: Vec<GpuAgent>,
}

pub(super) struct Motion {
    frames: Vec<Frame>,
    pub fps: f64,
}

type Paving = [[f64; 3]; 3];

fn cell(x: f64, z: f64) -> (i32, i32) {
    (x.floor() as i32, z.floor() as i32)
}

struct Road(HashMap<(i32, i32), Vec<Paving>>);

impl Road {
    fn new(geometry: &Geometry, center: DVec3, radius: f64) -> Self {
        let mut cells = HashMap::<_, Vec<Paving>>::new();
        for triangle in road(geometry, center, radius) {
            let lo = |k: usize| triangle.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
            let hi = |k: usize| {
                triangle
                    .iter()
                    .map(|p| p[k])
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let first = cell(lo(0), lo(1));
            let last = cell(hi(0), hi(1));
            for x in first.0..=last.0 {
                for z in first.1..=last.1 {
                    cells.entry((x, z)).or_default().push(triangle);
                }
            }
        }
        Self(cells)
    }

    fn height(&self, p: DVec3) -> Option<f64> {
        let triangles = self.0.get(&cell(p.x, p.z))?;
        facades::walk_height(triangles, [p.x, p.z])
    }
}

// The shader spins a tyre around local X before rotating the front
// assembly about Y. Recheck its actual submitted band on resident paving.
fn check_treads(
    paving: &Road,
    model: &GpuModel,
    tyres: &[Vec<DVec3>; 4],
    agent: &GpuAgent,
) -> Result<f64> {
    let body = DQuat::from_array(agent.rot.map(f64::from));
    let datum = DVec3::from_array(agent.pos.map(f64::from));
    let spin = DQuat::from_rotation_x(agent.anim.into());
    let mut worst = 0f64;
    for (i, points) in tyres.iter().enumerate() {
        let center = pivot(model, i);
        let rot = if i < 2 {
            DQuat::from_rotation_y(agent.steer.into()) * spin
        } else {
            spin
        };
        let mut gap = f64::INFINITY;
        for &point in points {
            let v = rot * point;
            if v.y > -0.24 {
                continue;
            }
            let p = datum + body * (center + v);
            let h = paving
                .height(p)
                .with_context(|| format!("wheel {i} leaves the road at {p}"))?;
            gap = gap.min(p.y - h);
        }
        ensure!(gap.abs() < 0.005, "moving wheel {i} clearance {gap} m");
        worst = worst.max(gap.abs());
    }
    Ok(worst)
}

fn variant(
    library: &mut Library,
    model: GpuModel,
    source: &[AgentVertex],
    ticks: i32,
) -> Result<u32> {
    let mut posed = model;
    let mut vertices = source.to_vec();
    let travel = DIAGONAL.map(|d| d * STEP_M * f64::from(ticks));
    let wheelbase = pivot(&model, 0).z - pivot(&model, 2).z;
    seat_wheels(
        &mut vertices,
        &mut posed,
        DQuat::IDENTITY,
        travel,
        0.,
        0.,
        wheelbase,
    );
    let mesh = library.meshes[model.meshes[0] as usize];
    posed.meshes.fill(library.meshes.len() as u32);
    library.meshes.push(eo_agents::GpuMesh {
        base_vertex: i32::try_from(library.vertices.len())?,
        ..mesh
    });
    library.vertices.extend(vertices);
    library
        .meta
        .mesh_triangles
        .push((mesh.index_count + mesh.glass_count) / 3);
    let id = library.models.len() as u32;
    library.models.push(posed);
    library
        .meta
        .model_names
        .push(format!("proof suspension {ticks}"));
    Ok(id)
}

impl Motion {
    pub(super) fn load(
        record: &Value,
        origin: DVec3,
        geometry: &Geometry,
        library: &mut Library,
        model: GpuModel,
        source: &[AgentVertex],
        report: &mut Value,
    ) -> Result<Self> {
        if record["format"] == "cityBus-v1" {
            return bus::load(record, origin, geometry, library, model, source, report);
        }
        let fps = record["fps"].as_f64().context("motion fps")?;
        let samples = record["frames"].as_array().context("motion frames")?;
        let lens = record["lens_mm"].as_f64().context("motion lens")?;
        ensure!(
            fps == 30. && (2..=1800).contains(&samples.len()),
            "invalid motion timeline"
        );
        let rear = (pivot(&model, 2) + pivot(&model, 3)) * 0.5;
        let mut tyres: [Vec<DVec3>; 4] = Default::default();
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for vertex in source {
            let p = DVec3::from_array(vertex.pos.map(f64::from));
            min = min.min(p);
            max = max.max(p);
            if let Some(i) = part(vertex) {
                if vehicles::role_of_flags(library.materials[(vertex.tag & 65535) as usize].flags)
                    == vehicles::ROLE_TYRE
                {
                    tyres[i].push(p - pivot(&model, i));
                }
            }
        }
        let mut variants = BTreeMap::new();
        let mut frames = Vec::with_capacity(samples.len());
        let mut worst = 0f64;
        let mut previous: Option<[DVec3; 2]> = None;
        let mut length = [0f64; 2];
        let actor: [f64; 10] = serde_json::from_value(samples[0][6][0].clone())?;
        let first = [actor[0], actor[1], actor[2]];
        let paving = Road::new(geometry, origin + enu(first), 60.);
        for (number, sample) in samples.iter().enumerate() {
            let values = sample
                .as_array()
                .filter(|v| v.len() == 7)
                .context("invalid camera sample")?;
            let camera = camera(
                &json!({"eye_xyz":&values[..3],"forward_xyz":&values[3..6],"lens_mm":lens}),
                origin,
            )?;
            let actors = values[6]
                .as_array()
                .filter(|v| v.len() == 2)
                .context("expected two moving cars")?;
            let mut agents = [GpuAgent::default(); 2];
            let mut axles = [DVec3::ZERO; 2];
            let mut heading = DVec2::ZERO;
            for (i, actor) in actors.iter().enumerate() {
                let [x, y, z, dx, dy, gx, gy, spin, steer, travel]: [f64; 10] =
                    serde_json::from_value(actor.clone())?;
                let direction = DVec2::new(dx, dy);
                let grade = DVec2::new(gx, gy);
                let axle = origin + enu([x, y, z]);
                let ticks = travel as i32;
                ensure!(
                    (direction.length() - 1.).abs() < 1e-5
                        && grade.length() < 0.4
                        && axle.is_finite()
                        && steer.abs() < 0.5
                        && travel.abs() <= f64::from(MAX_TRAVEL)
                        && travel == ticks as f64,
                    "invalid moving pose at frame {number}"
                );
                if i == 0 {
                    heading = direction;
                }
                ensure!(
                    heading.distance(direction) < 1e-5,
                    "mismatched pair heading"
                );
                let rot = orientation(direction, grade);
                let mut agent = eo_agents::feed::player_car(
                    library,
                    "sedan",
                    (axle - rot * rear).to_array(),
                    rot.to_array(),
                    spin,
                    steer,
                    3.4,
                    false,
                    if i == 0 { "#293548" } else { "#8c4232" },
                )
                .context("missing motion sedan")?;
                agent.flags = 0;
                agent.scale = 1.;
                agent.model = if let Some(&id) = variants.get(&ticks) {
                    id
                } else {
                    let id = variant(library, model, source, ticks)?;
                    variants.insert(ticks, id);
                    id
                };
                let rig = &library.models[agent.model as usize];
                worst = worst.max(
                    check_treads(&paving, rig, &tyres, &agent)
                        .with_context(|| format!("frame {number}, actor {i}"))?,
                );
                let projection = camera.view_proj_rel();
                for k in 0..8 {
                    let corner = DVec3::new(
                        if k & 1 == 0 { min.x } else { max.x },
                        if k & 2 == 0 { min.y } else { max.y },
                        if k & 4 == 0 { min.z } else { max.z },
                    );
                    let p = axle + rot * (corner - rear);
                    let clip = projection * (p - camera.eye.as_dvec3()).as_vec3().extend(1.);
                    ensure!(
                        clip.w > 0.5 && clip.x.abs() < clip.w && clip.y.abs() < clip.w,
                        "vehicle clipped at frame {number}"
                    );
                }
                agents[i] = agent;
                axles[i] = axle;
            }
            let lateral = enu([-heading.y, heading.x, 0.]);
            ensure!(
                (axles[1] - axles[0]).dot(lateral).abs() > max.x - min.x,
                "overlapping mirror envelopes at frame {number}"
            );
            if let Some(prior) = previous {
                for i in 0..2 {
                    let step = axles[i].distance(prior[i]);
                    ensure!(step < 0.5, "discontinuous motion at frame {number}");
                    length[i] += step;
                }
            }
            previous = Some(axles);
            frames.push(Frame {
                camera,
                agents: agents.to_vec(),
            });
        }
        let expected: [f64; 2] = serde_json::from_value(record["distance_m"].clone())?;
        ensure!(
            (0..2).all(|i| (length[i] - expected[i]).abs() < 0.05),
            "motion path length mismatch"
        );
        report["motion"] = json!({
            "frames":frames.len(), "fps":fps, "path_length_m":length, "max_native_tread_error_m":worst,
            "suspension_variants":variants.len(), "lens_mm":lens,
            "sweep_body_clearance_m":record["clearance_m"], "sweep_pair_clearance_m":record["between_cars_m"],
            "source_sha256":record["source_sha256"]
        });
        Ok(Self { frames, fps })
    }

    pub(super) fn seat_drivers(
        &mut self,
        body: &str,
        lib: &mut Library,
        root: &Path,
        pose_dir: &Path,
        report: &mut Value,
    ) -> Result<()> {
        // Each motion has a fixed actor order. Only the bus body receives
        // a driver. Its wheel instances use a separate rolling transform.
        let names: &[&str] = match body {
            "cityBus" => &driver::BUS,
            "sedan" => &driver::SEDANS,
            _ => anyhow::bail!("no registered seats for {body}"),
        };
        ensure!(
            lib.meta.clip_base[3] == 0,
            "driver requires a library without competing motion clips"
        );
        let drivers = driver::install(lib, root, pose_dir, body).map_err(anyhow::Error::msg)?;
        if drivers.is_empty() {
            report["motion"]["driver_status"] = json!("optional people pack absent");
            return Ok(());
        }
        ensure!(drivers.len() == names.len(), "incomplete driver set");
        for frame in &mut self.frames {
            ensure!(frame.agents.len() >= drivers.len(), "missing vehicle");
            for (i, d) in drivers.iter().enumerate() {
                let seated = d.agent(&frame.agents[i]);
                ensure!(seated.pos.iter().all(|n| n.is_finite()), "bad seat");
                frame.agents.push(seated);
            }
        }
        report["motion"]["drivers"] = json!(names);
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        self.frames.len()
    }
    pub(super) fn camera(&self, frame: usize) -> Option<Camera> {
        self.frames.get(frame).map(|f| f.camera)
    }
    pub(super) fn agents(&self, frame: usize) -> Option<&[GpuAgent]> {
        self.frames.get(frame).map(|f| f.agents.as_slice())
    }
}
