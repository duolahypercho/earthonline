//! One vehicle, five native rigid draw groups. The wheel assemblies share
//! the original vertex buffer and atlas. Only their index ranges are split,
//! so independent spin, Ackermann steering and axle roll need no LOD copies.
use super::*;

fn parts(library: &mut Library, model: GpuModel, source: &[AgentVertex]) -> Result<[u32; 5]> {
    let mesh = library.meshes[model.meshes[0] as usize];
    let mut groups: [[Vec<u32>; 2]; 5] = Default::default();
    for (pass, (start, count)) in [
        (mesh.first_index, mesh.index_count),
        (mesh.glass_first, mesh.glass_count),
    ]
    .into_iter()
    .enumerate()
    {
        let indices = &library.indices[start as usize..(start + count) as usize];
        ensure!(indices.len() % 3 == 0, "incomplete bus triangles");
        for tri in indices.chunks_exact(3) {
            let group = |index: u32| part(&source[index as usize]).map_or(0, |k| k + 1);
            let id = group(tri[0]);
            ensure!(
                tri.iter().all(|&i| group(i) == id),
                "bus triangle straddles axle groups"
            );
            groups[id][pass].extend_from_slice(tri);
        }
    }
    let mut ids = [0; 5];
    for (i, [body, glass]) in groups.into_iter().enumerate() {
        ensure!(!body.is_empty(), "empty bus part {i}");
        let mut piece = model;
        piece.meshes.fill(library.meshes.len() as u32);
        let mut selection = mesh;
        selection.first_index = u32::try_from(library.indices.len())?;
        selection.index_count = u32::try_from(body.len())?;
        library.indices.extend(body);
        selection.glass_first = u32::try_from(library.indices.len())?;
        selection.glass_count = u32::try_from(glass.len())?;
        library.indices.extend(glass);
        library.meshes.push(selection);
        library
            .meta
            .mesh_triangles
            .push((selection.index_count + selection.glass_count) / 3);
        ids[i] = u32::try_from(library.models.len())?;
        library.models.push(piece);
        library
            .meta
            .model_names
            .push(format!("cityBus inspection part {i}"));
    }
    Ok(ids)
}

fn wheel_agent(
    mut agent: GpuAgent,
    group: u32,
    k: usize,
    rot: DQuat,
    rear: DVec3,
    axle: DVec3,
    travel: f64,
    spin: f64,
    steer: f64,
    roll: f64,
    model: &GpuModel,
) -> GpuAgent {
    let (orientation, yaw) = if k < 2 {
        let base = pivot(model, 0).z - rear.z;
        let curve = steer.tan() / base;
        (rot, (base * curve).atan2(1. - pivot(model, k).x * curve))
    } else {
        (rot * DQuat::from_rotation_z(-roll), 0.)
    };
    let datum = axle - orientation * rear + DVec3::Y * travel;
    agent.rot = orientation.as_quat().to_array();
    agent.pos = datum.as_vec3().to_array();
    agent.anim = spin.rem_euclid(std::f64::consts::TAU) as f32;
    agent.steer = yaw as f32;
    agent.model = group;
    agent
}

fn clearance(paving: &Road, points: &[DVec3], center: DVec3, agent: GpuAgent) -> Result<f64> {
    let rotation = DQuat::from_array(agent.rot.map(f64::from));
    let datum = DVec3::from_array(agent.pos.map(f64::from));
    let spin = DQuat::from_rotation_x(agent.anim.into());
    let steer = DQuat::from_rotation_y(agent.steer.into());
    let mut low = f64::INFINITY;
    for &point in points {
        let local = spin * point;
        if local.y > -0.42 {
            continue;
        }
        let world = datum + rotation * (center + steer * local);
        let floor = paving.height(world).or_else(|| {
            // The resident tiles and the agent datum are f32 in absolute
            // world coordinates. Check the surrounding sub-millimetre
            // quantization cell when the ray lands on a split triangle edge.
            [DVec3::X, -DVec3::X, DVec3::Z, -DVec3::Z].into_iter()
                .find_map(|direction| paving.height(world + direction * 0.0005))
        }).with_context(|| format!("bus wheel off road at {world}"))?;
        low = low.min(world.y - floor);
    }
    ensure!(low.is_finite(), "empty bus tread");
    Ok(low)
}

pub(super) fn load(
    record: &Value,
    origin: DVec3,
    geometry: &Geometry,
    library: &mut Library,
    model: GpuModel,
    source: &[AgentVertex],
    report: &mut Value,
) -> Result<Motion> {
    let samples = record["frames"].as_array().context("bus timeline")?;
    let lens = record["lens_mm"].as_f64().context("bus lens")?;
    ensure!(
        record["fps"] == 30 && samples.len() == 450,
        "invalid bus playback duration"
    );
    let groups = parts(library, model, source)?;
    let rear = (pivot(&model, 2) + pivot(&model, 3)) * 0.5;
    let mut tyres: [Vec<DVec3>; 4] = Default::default();
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for vertex in source {
        let p = DVec3::from_array(vertex.pos.map(f64::from));
        lo = lo.min(p);
        hi = hi.max(p);
        if let Some(i) = part(vertex) {
            let material = library.materials[(vertex.tag & 65535) as usize];
            if vehicles::role_of_flags(material.flags) == vehicles::ROLE_TYRE {
                tyres[i].push(p - pivot(&model, i));
            }
        }
    }
    let first: [f64; 23] = serde_json::from_value(samples[0].clone())?;
    let paving = Road::new(geometry, origin + enu([first[6], first[7], first[8]]), 110.);
    let mut previous: Option<DVec3> = None;
    let mut frames = Vec::with_capacity(samples.len());
    let mut distance = 0.;
    let mut worst = 0f64;
    let mut peak_steer = 0f64;
    let mut max_ndc = 0f32;
    for (i, sample) in samples.iter().enumerate() {
        let v: [f64; 23] = serde_json::from_value(sample.clone())?;
        ensure!(v.iter().all(|x| x.is_finite()), "non-finite bus pose {i}");
        let camera = camera(
            &json!({"eye_xyz":&v[..3],"forward_xyz":&v[3..6],"lens_mm":lens}),
            origin,
        )?;
        let axle = origin + enu([v[6], v[7], v[8]]);
        let heading = DVec2::new(v[9], v[10]);
        let grade = DVec2::new(v[11], v[12]);
        let (steer, roll) = (v[13], v[14]);
        ensure!(
            (heading.length() - 1.).abs() < 1e-5
                && grade.length() < 0.4
                && steer.abs() < 0.7
                && roll.abs() < 0.1
                && v[15..19].iter().all(|x| x.abs() < 0.075)
                && (v[17] - v[18]).abs() < 1e-5,
            "invalid bus pose {i}"
        );
        peak_steer = peak_steer.max(steer.abs());
        if let Some(prior) = previous {
            let step = prior.xz().distance(axle.xz());
            ensure!((0.1..0.3).contains(&step), "discontinuous bus frame {i}");
            distance += step;
        }
        previous = Some(axle);
        let rot = orientation(heading, grade);
        let mut body = eo_agents::feed::player_car(
            library,
            "cityBus",
            (axle - rot * rear).to_array(),
            rot.to_array(),
            0.,
            0.,
            6.,
            false,
            "#a6adb0",
        )
        .context("missing registered bus")?;
        body.model = groups[0];
        body.flags = 0;
        body.scale = 1.;
        let mut agents = vec![body];
        for k in 0..4 {
            let wheel = wheel_agent(
                body,
                groups[k + 1],
                k,
                rot,
                rear,
                axle,
                v[15 + k],
                v[19 + k],
                steer,
                roll,
                &model,
            );
            let gap = clearance(&paving, &tyres[k], pivot(&model, k), wheel)
                .with_context(|| format!("bus frame {i}, wheel {k}"))?;
            ensure!(gap.abs() < 0.005, "bus frame {i}, wheel {k} gap {gap} m");
            worst = worst.max(gap.abs());
            agents.push(wheel);
        }
        let projection = camera.view_proj_rel();
        for k in 0..8 {
            let corner = DVec3::new(
                if k & 1 == 0 { lo.x } else { hi.x },
                if k & 2 == 0 { lo.y } else { hi.y },
                if k & 4 == 0 { lo.z } else { hi.z },
            );
            let world = axle + rot * (corner - rear);
            let clip = projection * (world - camera.eye.as_dvec3()).as_vec3().extend(1.);
            ensure!(clip.w > 0.5, "bus behind camera at frame {i}");
            max_ndc = max_ndc.max(clip.x.abs().max(clip.y.abs()) / clip.w);
        }
        ensure!(max_ndc < 1., "bus clipped at frame {i}");
        frames.push(Frame { camera, agents });
    }
    let expected = record["distance_m"].as_f64().context("bus distance")?;
    ensure!(
        (distance - expected).abs() < 0.05,
        "bus distance mismatch {distance}"
    );
    report["motion"] = json!({
        "frames":frames.len(), "fps":30, "path_length_m":distance, "max_native_tread_error_m":worst,
        "peak_steering_deg":peak_steer.to_degrees(), "max_ndc":max_ndc, "draw_groups":groups.len(),
        "lens_mm":lens, "sweep_body_clearance_m":record["clearance_m"],
        "source_sha256":record["source_sha256"], "street_sha256":record["street_sha256"]
    });
    Ok(Motion { frames, fps: 30. })
}
