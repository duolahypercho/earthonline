//! Near-window rider reflections. Only split the five moving glass meshes
//! while the camera is inside a car. The ordinary agent pipelines are valid
//! with no RT device, an incomplete TLAS, or no installed train models.
use super::{AgentPipes, GpuAgent, Library};
use crate::look::ShaderFeatures;
use glam::Vec3;
use std::{
    collections::BTreeSet,
    ops::Range,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32},
    },
};

pub(super) struct Windows {
    pub meshes: Range<u32>,
    pub traced: bool,
    pub uniform: AtomicU32,
    pub submitted: AtomicBool,
    models: Range<u32>,
    cars: Mutex<Vec<GpuAgent>>,
    bore_ids: Vec<(u32, bool)>,
    bores: Mutex<Vec<(GpuAgent, bool)>>,
    layouts: [wgpu::BindGroupLayout; 3],
    materials: ShaderFeatures,
    profile: ShaderFeatures,
    generated: bool,
    pub pipeline: OnceLock<Option<wgpu::RenderPipeline>>,
}

fn inside(car: &GpuAgent, eye: Vec3) -> bool {
    crate::rail_interior::Cabin::of(car).contains(eye)
}

impl super::AgentsGpu {
    /// Count submitted passengers in the camera car before visibility
    /// culling. Test the torso, since the seated rig can put a root below
    /// the floor and a pitched train has different deck heights at each end.
    pub fn camera_car_population(&self, eye: Vec3, feet: impl Iterator<Item = [f32; 3]>) -> Option<usize> {
        let cars = self.rail_windows.as_ref()?.cars.lock().unwrap();
        let car = cars.iter().find(|car| inside(car, eye))?;
        let volume = crate::rail_interior::Cabin::of(car);
        Some(feet.filter(|p| volume.contains(Vec3::from(*p) + Vec3::Y * 0.9)).count())
    }

    /// Capture only. Read the transparent draw list after the cull and
    /// report the submitted state separately from launch requests.
    pub fn rail_glass_report(
        &self,
        ctx: &crate::GpuContext,
        eye: Vec3,
    ) -> anyhow::Result<serde_json::Value> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(w) = &self.rail_windows else {
            return Ok(serde_json::Value::Null);
        };
        let commands = self.commands_readback(ctx)?;
        let instances: u32 = w
            .meshes
            .clone()
            .map(|mesh| &commands[(self.mesh_count + mesh) as usize])
            .filter(|c| c[0] > 0)
            .map(|c| c[1])
            .sum();
        let input = w
            .cars
            .lock()
            .unwrap()
            .iter()
            .find(|car| inside(car, eye))
            .map_or(0, |car| car.clip);
        let uniform = w.uniform.load(Relaxed);
        Ok(serde_json::json!({
            "instances":instances,
            "camera_car_has_cabin":input & eo_agents::rail::CABIN_LIGHT != 0,
            "camera_car_has_glazing":input & (1 << 20) != 0,
            "uniform_lighting":uniform & (1 << 7) != 0,
            "uniform_finish":uniform & (1 << 8) != 0,
            "uniform_cinema":uniform & (1 << 16) != 0,
            "uniform_rays":uniform & (1 << 17) != 0,
            "submitted_traced_glass":w.submitted.load(Relaxed) && instances > 0,
        }))
    }
}

impl Windows {
    pub fn new(
        lib: &Library,
        layouts: [wgpu::BindGroupLayout; 3],
        traced: bool,
        materials: ShaderFeatures,
        profile: ShaderFeatures,
        generated: bool,
    ) -> Option<Self> {
        // rail::cook appends the vehicles together before any static
        // structures. Verify membership rather than relying on a fixed offset.
        let mut models = BTreeSet::new();
        let mut meshes = BTreeSet::new();
        for (id, name) in lib.meta.model_names.iter().enumerate() {
            if !matches!(
                name.as_str(),
                "rail-bart"
                    | "rail-bart_coach"
                    | "rail-muni"
                    | "rail-caltrain"
                    | "rail-caltrain_coach"
            ) {
                continue;
            }
            let m = lib.models.get(id)?;
            if m.skeleton != eo_agents::rail::RAIL {
                return None;
            }
            models.insert(id as u32);
            for &mesh in &m.meshes {
                if lib.meshes.get(mesh as usize)?.glass_count > 0 {
                    meshes.insert(mesh);
                }
            }
        }
        let span = |ids: &BTreeSet<u32>| {
            let range = *ids.first()?..*ids.last()? + 1;
            (range.len() == ids.len()).then_some(range)
        };
        Some(Self {
            models: span(&models)?,
            meshes: span(&meshes)?,
            traced,
            uniform: AtomicU32::new(0),
            submitted: AtomicBool::new(false),
            layouts,
            materials,
            profile,
            generated,
            cars: Mutex::new(Vec::new()),
            bore_ids: lib
                .meta
                .model_names
                .iter()
                .enumerate()
                .filter_map(|(id, name)| {
                    matches!(
                        name.as_str(),
                        "rail-bart-bore" | "rail-muni-bore" | "rail-caltrain-bore"
                    )
                    .then_some((id as u32, name == "rail-caltrain-bore"))
                })
                .collect(),
            bores: Mutex::new(Vec::new()),
            pipeline: OnceLock::new(),
        })
    }

    pub fn observe(&self, agents: &[GpuAgent]) {
        let mut cars = self.cars.lock().unwrap();
        cars.clear();
        let mut bores = self.bores.lock().unwrap();
        bores.clear();
        for a in agents {
            match a.clip & 255 {
                eo_agents::rail::CAR if self.models.contains(&a.model) => cars.push(*a),
                eo_agents::rail::MODULE if a.anim == 1. && a.steer > 0. => {
                    if let Some(&(_, tall)) = self.bore_ids.iter().find(|(id, _)| *id == a.model) {
                        bores.push((*a, tall));
                    }
                }
                _ => {}
            }
        }
    }

    pub fn nearest(
        &self,
        eye: Vec3,
        rooms: &mut crate::rail_interior::Rooms,
    ) -> Option<crate::rail_interior::Cabin> {
        rooms.collect_bores(eye, &self.bores.lock().unwrap());
        crate::rail_interior::Cabin::nearest(&self.cars.lock().unwrap(), eye)
    }

    pub fn visible(&self, eye: Vec3) -> bool {
        self.cars.lock().unwrap().iter().any(|a| inside(a, eye))
    }

    pub fn build(
        &self,
        pipes: &AgentPipes,
        scene: &wgpu::BindGroupLayout,
        scoped: bool,
    ) -> Option<wgpu::RenderPipeline> {
        let src = source(self.materials, self.profile, self.generated)?;
        let d = &pipes.device;
        let scopes = scoped.then(|| {
            (
                d.push_error_scope(wgpu::ErrorFilter::Validation),
                d.push_error_scope(wgpu::ErrorFilter::Internal),
            )
        });
        let module = crate::pipeline_threads::module(d, Some("rail-window-rt"), &src);
        let [draw, light, data] = &self.layouts;
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rail-window-rt-layout"),
            bind_group_layouts: &[Some(draw), Some(light), Some(data), Some(scene)],
            immediate_size: 0,
        });
        let pipe = pipes.make_with_layout(&layout, &module, "rail-window-rt", "agent_fs", true);
        if let Some((validation, internal)) = scopes {
            let errors = [
                pollster::block_on(internal.pop()),
                pollster::block_on(validation.pop()),
            ];
            if let Some(e) = errors.iter().flatten().next() {
                eprintln!("rail: window rays unavailable, keeping standard glass: {e}");
                return None;
            }
        }
        eprintln!(
            "rail: passenger glass tracing ready for {:?} using the dynamic person scene",
            self.meshes
        );
        Some(pipe)
    }
}

// Keep the existing laminated pane, dose of surface grime, lamp ghost and
// Fresnel response. A hit replaces only the environment behind the lights.
// Clip to the facing wall so platform pedestrians cannot appear on both
// sides of the glass. A nearer solid hit blocks the passenger's reflection.
fn source(materials: ShaderFeatures, profile: ShaderFeatures, generated: bool) -> Option<String> {
    const AT: &str = "// RAIL_RIDER_REFLECTION";
    const TRACE: &str = r#"
            if (cinema && cabinGlass && (ag.misc.z & 131072u)!=0u && rough<.23 &&
                distance(world,frame.cam_pos.xyz)<8.) {
                let ray = reflect(-g.v,g.s.n);
                let h = rt_hit(world+ray*.016, ray, .012, 6.8);
                if (h.hit) {
                    // The moving body and each leaf are in the same TLAS
                    // as the riders. A real seat, handrail or reveal can
                    // hide a rider or cut the reflected luminous strip.
                    let d = h.t+.016;
                    let point = local + r*d;
                    let pane = (h.flags & RT_F_GLASS)!=0u;
                    // Fixed panes sit 9 mm inside the shell. A sliding
                    // leaf plugs outward another 64 mm. Neither lies
                    // inside the smaller passenger clearance envelope.
                    let halfBody = select(select(1.6002,1.325,fleet==1u),1.4985,fleet==2u);
                    // The BART body leans in by 101 mm above the sill.
                    // Match build_trains.py's rake at the height of the hit.
                    let rake = select(0.,.101*max(0.,point.y-1.728)/(3.3476-1.728),fleet==0u);
                    let skin = abs(point.x)+rake-halfBody;
                    let opposite = pane && local.x*point.x<0. && skin>=-.021 && skin<=.078 &&
                        ag_rail_deck(fleet,point.y)==ag_rail_deck(fleet,local.y) &&
                        ag_rail_inside(a,vec3f(0.,point.yz));
                    if (opposite || ag_rail_inside(a,point-r*.028)) {
                        let person = (h.flags & RT_HF_PERSON)!=0u;
                        let normal = ag_rotate(inv,h.n);
                        let energy = ag_saloon_diffuse(point,normal,bankX,stripY);
                        let contact = smoothstep(.0,.36,point.y-ag_rail_deck(fleet,point.y));
                        let direct = h.albedo*energy*mix(.44,1.,contact)*.703;
                        // The second pane reflects only a fraction of the
                        // saloon back. Leave the far side transmissive.
                        let beyond = select(hall,smoothstep(-.05,.20,look.sun.y),a.anim<=0.);
                        let throughPane = mix(vec3f(.019,.021,.023),localEnv,beyond*.74);
                        let lit = select(direct+h.emissive,throughPane,pane);
                        let coneWidth = d*rough*rough;
                        let weight = (1.-smoothstep(.082,.23,rough))*
                            mix(select(.91,1.,person),.34,smoothstep(.028,.16,coneWidth));
                        scene = mix(scene,lit*exposure,weight);
                        if (r.y>.035) {
                            lampVisibility = 1.-weight*smoothstep(.055,.16,dist-d);
                        }
                    }
                }
            }
    "#;
    // Use the existing agent module and the existing binding layout. Only
    // this pipeline needs group 3 or the experimental ray query feature.
    crate::look::with_shader_features(profile, || {
        let src = super::people_rail_source(materials, generated, true);
        if src.matches(AT).count() != 1 {
            return None;
        }
        let src = src.replacen(AT, TRACE, 1);
        let scene = crate::rt_scene::blend_trace_wgsl(3);
        Some(format!(
            "enable wgpu_ray_query;\n{src}\nconst RT_PASS_GI: bool = false;\n{scene}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn rail_window_rays_follow_the_car_and_exclude_the_platform() {
        for (fleet, eye_y) in [(0, 2.67), (1, 2.5), (2, 2.04), (2, 4.21)] {
            let rot = Quat::from_rotation_y(2.1) * Quat::from_rotation_x(0.01);
            let pos = Vec3::new(1498., -19., 324.);
            let agent = GpuAgent {
                clip: 1 | (fleet << 10),
                rot: rot.to_array(),
                pos: pos.to_array(),
                ..Default::default()
            };
            assert!(inside(&agent, pos + rot * Vec3::new(0.40, eye_y, 4.)));
            assert!(!inside(&agent, pos + rot * Vec3::new(2., eye_y, 4.)));
            assert!(!inside(&agent, pos + rot * Vec3::new(0.40, eye_y, 13.)));
        }
    }

    #[test]
    fn rail_window_rays_validate_against_the_shared_scene() {
        let features = ShaderFeatures {
            interior_volumes: true,
            soft_shadows: true,
            occluder_light: true,
            rail_rt: true,
            ..ShaderFeatures::NONE
        };
        let src = source(features, features, false).expect("rail window shader");
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
