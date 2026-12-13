//! A material turntable in the free-flight city. All samples use the ordinary model draw.
use crate::{World, bench};
use eo_render::{
    authored::{F_BLEND, GpuMaterial, MaterialTable},
    camera::Camera,
    scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex},
    sky::WeatherMode,
};
use eo_sky::lights::{LampKind, LampLight};
use glam::Vec3;
use winit::keyboard::KeyCode;

pub fn center() -> Vec3 {
    let [x, z] = bench::spawn();
    Vec3::new(x, 120., z)
}

pub fn lamps(at: Vec3) -> [LampLight; 2] {
    [
        ([-2., 2., 2.], [1.6, 0.75, 0.28]),
        ([2., 1., -1.], [0.25, 0.75, 1.8]),
    ]
    .map(|(offset, color)| LampLight {
        pos: (at + Vec3::from_array(offset)).as_dvec3().to_array(),
        color,
        candela: 65.,
        range: 8.,
        kind: LampKind::Point,
        ..Default::default()
    })
}

pub fn append(scene: &mut Scene, table: &mut MaterialTable, at: Vec3) {
    let material = |base, rough, metal, flags| GpuMaterial {
        base,
        params: [rough, metal, 0., 0.],
        flags,
        ..GpuMaterial::vertex_colour()
    };
    let base = material([0.07, 0.08, 0.10, 1.], 0.36, 0.65, 0);
    let mut ring = material([1.; 4], 0.3, 0., 0);
    ring.emissive = [3., 1.4, 0.45, 0.];
    let matte = material([0.52, 0.55, 0.59, 1.], 0.86, 0., 0);
    let metal = material([0.95, 0.48, 0.19, 1.], 0.19, 1., 0);
    let glass = material([0.25, 0.65, 0.78, 0.38], 0.08, 0., F_BLEND);
    for (name, mat, offset, scale) in [
        (
            "plinth",
            base,
            Vec3::NEG_Y * 0.84,
            Vec3::new(2.5, 0.2, 1.25),
        ),
        ("rim", ring, Vec3::NEG_Y * 0.86, Vec3::new(2.52, 0.04, 1.26)),
        (
            "matte",
            matte,
            Vec3::new(-1.38, -0.11, 0.),
            Vec3::splat(0.56),
        ),
        ("copper", metal, Vec3::ZERO, Vec3::splat(0.65)),
        (
            "glass",
            glass,
            Vec3::new(1.38, -0.11, 0.),
            Vec3::splat(0.56),
        ),
    ] {
        let id = table.named(&format!("shader-lab-{name}"), mat);
        let c = at + offset;
        let first = scene.indices.len() as u32;
        let start = scene.vertices.len() as i32;
        const N: u32 = 64;
        for j in 0..=N / 2 {
            let (s, y) = (std::f32::consts::TAU * j as f32 / N as f32).sin_cos();
            for i in 0..N {
                let (x, z) = (std::f32::consts::TAU * i as f32 / N as f32).sin_cos();
                let p = Vec3::new(x * s, y, z * s);
                let [nx, ny, nz] = (p / scale)
                    .normalize()
                    .to_array()
                    .map(|v| (v * 127.).round() as i8 as u8);
                scene.vertices.push(Vertex {
                    pos: (c + p * scale).to_array(),
                    normal: u32::from_le_bytes([nx, ny, nz, 0]),
                    color: u32::MAX,
                });
                if j > 0 {
                    let a = (j - 1) * N + i;
                    let b = (j - 1) * N + (i + 1) % N;
                    if j > 1 {
                        scene.indices.extend([a, a + N, b]);
                    }
                    if j < N / 2 {
                        scene.indices.extend([b, a + N, b + N]);
                    }
                }
            }
        }
        let count = scene.indices.len() as u32 - first;
        let mut obj = GpuObject::new(
            ObjectKind::Model,
            (c - scale).to_array(),
            (c + scale).to_array(),
            first,
            count,
            start,
        );
        obj.material = id;
        if mat.is_blend() {
            obj.kind |= BLEND_BIT;
        }
        scene.objects.push(obj);
        scene.world_min = Vec3::from_array(scene.world_min).min(c - scale).to_array();
        scene.world_max = Vec3::from_array(scene.world_max).max(c + scale).to_array();
        scene.stats.triangles += (count / 3) as u64;
    }
    scene.stats.objects = scene.objects.len();
    scene.stats.vertices = scene.vertices.len();
    scene.stats.indices = scene.indices.len();
}

#[derive(Default)]
struct Samples {
    // Opaque and transparent draws must keep their respective pipeline.
    slots: [(u32, u32); 2],
    finishes: Vec<(String, u32, usize)>,
    selected: usize,
}

impl Samples {
    fn new(world: &World) -> Self {
        let table = &world.authored.materials;
        let slots = ["shader-lab-copper", "shader-lab-glass"].map(|name| {
            let material = table.by_name(name).expect("lab material");
            let object = world
                .scene
                .objects
                .iter()
                .position(|o| o.material == material)
                .expect("lab mesh");
            (object as u32, material)
        });
        let mut finishes = vec![("Copper".into(), slots[0].1, 0)];
        if let Some(kit) = &world.kit {
            for (i, name) in kit.palette.iter().enumerate() {
                let id = kit.palette_base + i as u32;
                let slot = usize::from(table.gpu[id as usize].is_blend());
                finishes.push((name.clone(), id, slot));
            }
        }
        Self {
            slots,
            finishes,
            selected: 0,
        }
    }

    fn cycle(
        &mut self,
        back: bool,
        renderer: &eo_render::Renderer,
        queue: &eo_render::wgpu::Queue,
    ) {
        let n = self.finishes.len();
        self.selected = (self.selected + if back { n - 1 } else { 1 }) % n;
        let (_, id, slot) = self.finishes[self.selected];
        for (i, (obj, base)) in self.slots.iter().copied().enumerate() {
            renderer.debug_set_object_material(queue, obj, if i == slot { id } else { base });
        }
    }
}

pub struct Lab {
    samples: Samples,
    views: Vec<(String, Camera)>,
    index: usize,
    pub pivot: Vec3,
    distance: f32,
    pub orbit: bool,
    pub smoke: usize,
    pub seconds: f32,
    pub paused: bool,
}

impl Lab {
    pub fn new(world: &World, cam: &mut Camera, far: f32) -> Self {
        let aspect = cam.aspect;
        let pivot = center();
        *cam = Camera {
            far,
            ..Camera::new(pivot, 0., -0.23, aspect)
        };
        cam.eye -= cam.forward() * 4.;
        let mut views = vec![("Matte / Copper / Glass".into(), *cam)];
        let mut add = |(name, c, _)| views.push((name, c));
        bench::street_bench::s4_cameras(world, aspect, far)
            .into_iter()
            .for_each(&mut add);
        bench::fix3_shots::cameras(world, aspect, far)
            .into_iter()
            .for_each(&mut add);
        for (name, c, _) in bench::water_bench::capture_cameras(world, aspect, far)
            .into_iter()
            .chain(bench::landmarks_bench::capture_cameras(world, aspect, far))
        {
            views.push((name.into(), c));
        }
        Self {
            samples: Samples::new(world),
            views,
            index: 0,
            pivot,
            distance: 4.,
            orbit: true,
            smoke: 0,
            seconds: 0.,
            paused: false,
        }
    }

    pub fn zoom(&mut self, cam: &mut Camera, steps: f32) {
        if self.orbit {
            self.distance = (self.distance * (-0.13 * steps).exp()).clamp(1.25, 400.);
            cam.eye = self.pivot - cam.forward() * self.distance;
        } else {
            cam.fov_y_deg = (cam.fov_y_deg - steps * 3.).clamp(12., 100.);
        }
    }

    pub fn key(
        &mut self,
        cam: &mut Camera,
        key: KeyCode,
        shift: bool,
        renderer: &eo_render::Renderer,
        queue: &eo_render::wgpu::Queue,
    ) {
        let look = &renderer.look;
        use KeyCode::*;
        match key {
            Tab | KeyR | Home => {
                let n = self.views.len();
                if key == Tab {
                    self.index = (self.index + if shift { n - 1 } else { 1 }) % n;
                }
                if key == Home {
                    self.index = 0;
                }
                *cam = Camera {
                    aspect: cam.aspect,
                    ..self.views[self.index].1
                };
                self.distance = 4.;
                self.pivot = cam.eye + cam.forward() * self.distance;
                self.orbit = self.index == 0;
            }
            Comma | Period => {
                self.samples.cycle(key == Comma, renderer, queue);
                if self.index != 0 {
                    self.key(cam, Home, false, renderer, queue);
                }
            }
            KeyO => {
                self.orbit = !self.orbit;
                if self.orbit {
                    self.pivot = cam.eye + cam.forward() * self.distance;
                }
            }
            KeyM => {
                self.smoke = (self.smoke + 1) % 3;
                if !self.orbit && self.smoke == 1 {
                    self.pivot = cam.eye + cam.forward() * 4.;
                }
            }
            Space => self.paused = !self.paused,
            Digit1 | Digit2 | Digit3 | BracketLeft | BracketRight => {
                let hour = match key {
                    Digit1 => 13.,
                    Digit2 => 18.,
                    Digit3 => 23.,
                    _ => (look.time_of_day() + if key == BracketLeft { -0.5 } else { 0.5 })
                        .rem_euclid(24.),
                };
                look.set_time_of_day(hour);
            }
            KeyK => {
                use eo_sky::Kind::*;
                let mut sky = look.sky.options();
                sky.weather = WeatherMode::Preset(match sky.weather {
                    WeatherMode::Preset(Clear) => Fog,
                    WeatherMode::Preset(Fog) => Rain,
                    WeatherMode::Preset(Rain) => Overcast,
                    _ => Clear,
                });
                look.set_sky_options(sky);
            }
            _ => {}
        }
    }

    pub fn title(&self, look: &eo_render::look::LookGpu) -> String {
        let (name, _, slot) = &self.samples.finishes[self.samples.selected];
        let label = if self.index == 0 {
            format!(
                ", .  {name} ({})",
                if *slot == 0 { "centre" } else { "right" }
            )
        } else {
            self.views[self.index].0.clone()
        };
        format!(
            "{} · {}  Tab views  O {}  1 Sun  2 Dusk  3 Night  [{:04.1}h]  K {:?}  M smoke {}{}",
            self.index + 1,
            label,
            if self.orbit { "Orbit" } else { "Fly" },
            look.time_of_day(),
            look.sky.options().weather,
            ["off", "light", "dense"][self.smoke],
            if self.paused { " (paused)" } else { "" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_lab_switches_are_opt_in() {
        let parse = |v: &[&str]| {
            crate::parse_args_from(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
        };
        assert!(!parse(&[]).shader_lab);
        let args = parse(&["--shader-lab", "--lab-smoke"]);
        assert!(args.shader_lab && args.lab_smoke);
        let off = parse(&[
            "--shader-lab",
            "--no-shader-lab",
            "--lab-smoke",
            "--no-lab-smoke",
        ]);
        assert!(!off.shader_lab && !off.lab_smoke);
    }

    #[test]
    fn shader_lab_orbit_holds_the_subject_and_limits_zoom() {
        let pivot = Vec3::new(10., 30., -50.);
        let mut cam = Camera::new(pivot, 0., 0., 1.5);
        let mut lab = Lab {
            samples: Samples::default(),
            views: vec![],
            index: 0,
            pivot,
            distance: 4.,
            orbit: true,
            smoke: 0,
            seconds: 0.,
            paused: false,
        };
        for (yaw, pitch, steps) in [(1.2, 0.4, 2.), (-2., -1.3, 120.), (3., 1.5, -120.)] {
            cam.yaw = yaw;
            cam.pitch = pitch;
            lab.zoom(&mut cam, steps);
            assert!((cam.eye + cam.forward() * lab.distance).distance(pivot) < 0.0001);
            assert!((1.25..=400.).contains(&lab.distance));
        }
    }

    #[test]
    fn shader_lab_samples_have_valid_meshes_and_distinct_surfaces() {
        let mut scene = Scene {
            vertices: vec![],
            indices: vec![],
            objects: vec![],
            stats: Default::default(),
            world_min: [0.; 3],
            world_max: [0.; 3],
        };
        let mut table = MaterialTable::new();
        append(&mut scene, &mut table, Vec3::ZERO);
        assert_eq!(scene.objects.len(), 5);
        for object in &scene.objects {
            let start = object.first_index as usize;
            for &index in &scene.indices[start..start + object.index_count as usize] {
                let p = scene.vertices[object.base_vertex as usize + index as usize].pos;
                assert!((0..3).all(|i| (object.min[i]..=object.max[i]).contains(&p[i])));
            }
        }
        let sample = |i: usize| table.gpu[scene.objects[i].material as usize];
        assert!(sample(1).emissive[0] > 0.);
        assert!(sample(2).params[0] > sample(3).params[0]);
        assert_eq!(sample(3).params[1], 1.);
        assert!(sample(4).is_blend());
    }
}
