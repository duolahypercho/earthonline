//! `--hero-bounce-light` / `--no-hero-bounce-light` (off): the near people take their indirect
//! diffuse light from the radiance cache.
//!
//! The crowd and every surface are lit by the traced gather. The near heroes are drawn after it,
//! and had the rig's indirect alone: in a station a floor of about 0.006 beside the crowd's 0.2.
//! With the switch a compute pass reads the cache at three heights of each near person and along
//! six axes (`people_hero_bounce_light.wgsl`), and the hero shaders take that in place of the
//! rig's indirect, sky included, wherever a probe answers. The screen's ambient occlusion stays
//! on it. It lacks what the gather's own rays have: the body's and the ground's occlusion at a
//! contact, and anything finer than the probes' spacing.
//!
//! Lab toggle `hero_bounce_light`: in a game launched with the switch, 0 leaves the rig's
//! light; without the switch it does nothing.

use std::sync::{Arc, Mutex, OnceLock, atomic::{AtomicBool, Ordering}};

pub const SWITCHES: [&str; 2] = ["--hero-bounce-light", "--no-hero-bounce-light"];
/// (off; with `--hero-bounce-light` and the cells' reading, `--one-light-cache` bit 8) the
/// same 64 rays, each bounded as the gather's, over 16 sets of directions in turn and kept with
/// the person (`people_hero_bounce_light_even.wgsl`). Lab toggle `hero_bounce_even`.
pub const EVEN: [&str; 2] = ["--hero-bounce-even", "--no-hero-bounce-even"];
/// The people's records: 64 of a head, 16 turns of 18 answers and the 18 shown.
const RECORDS: u64 = super::HERO_MAX_INSTANCES as u64 * (1 + 17 * HEIGHTS * DIRECTIONS) * 16;

/// The hero group's binding of the buffer.
pub(crate) const BINDING: u32 = 32;
/// Heights a person, directions a height, bytes a direction.
const HEIGHTS: u64 = 3;
const DIRECTIONS: u64 = 6;
const BYTES: u64 = super::HERO_MAX_INSTANCES as u64 * HEIGHTS * DIRECTIONS * 16;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg) || EVEN.contains(&arg)
}

fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::args().filter(|a| SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == SWITCHES[0]))
}

#[cfg(test)]
thread_local! {
    static TEST_BUILT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the hero shaders, their layout and the buffer carry the light: the switch, for the
/// whole process. Never the toggle: the layout is made once, and a toggle set in a game launched
/// without the switch must change nothing.
pub(crate) fn built() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_BUILT.get() {
        return v;
    }
    asked()
}

/// Whether the cache pass runs this frame where it is built: the lab toggle `hero_bounce_light`.
fn running() -> bool {
    crate::lab::toggle_bool("hero_bounce_light", true)
}

/// Whether the even pass can be built: its switch on the command line.
fn even_built() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::args().filter(|a| EVEN.contains(&a.as_str())).last().is_some_and(|a| a == EVEN[0]))
}

/// Whether this frame takes it: the switch, the cells' reading, the lab toggle.
fn even_running() -> bool {
    even_built() && cells() && crate::lab::toggle_bool("hero_bounce_even", true)
}

/// A hero shader with the switch on; as it was with it off.
pub(crate) fn apply(source: String) -> String {
    if !built() {
        return source;
    }
    let once = |source: String, old: &str, new: &str| {
        assert_eq!(source.matches(old).count(), 1, "hero bounce light: {old}");
        source.replacen(old, new, 1)
    };
    let mut s = once(source, "fn hero_indirect_irradiance_iv(", "fn hero_rig_irradiance_iv(");
    s = once(s, "fn hero_slot(hero_aux: u32) -> u32 { return hero_aux & 0xffffu; }",
        "fn hero_slot(hero_aux: u32) -> u32 { hb_slot = hero_aux & 0xffffu; return hb_slot; }");
    // (the line `--hero-light-field-receivers` carries over too)
    s = once(s, "+ hero_ssgi_bounce(ao_s.rgb) * out_w;",
        "+ hero_ssgi_bounce(ao_s.rgb) * out_w; hb_ao = mix(1.0, clamp(ao_s.a, 0.65, 1.0), mix(0.24, 0.52, sky_seal));");
    // Screen taps and the character probe both cover ground return.
    // Cache coverage displaces the same fraction of either estimate.
    if s.contains("fn hskin_ground_bounce(") {
        s = once(s, "fn hskin_rig_share() -> f32 { return 1.0; }",
            "fn hskin_rig_share() -> f32 { return 1.0 - hb_share; }");
    }
    // the fur's and the strands' fragments must know their person before they ask
    if s.contains("fn hero_fur_eval(in: HeroFurVertOut) -> vec4<f32> {") {
        s = once(s, "fn hero_fur_eval(in: HeroFurVertOut) -> vec4<f32> {",
            "fn hero_fur_eval(in: HeroFurVertOut) -> vec4<f32> {\n    hb_slot = hero_slot(in.hero_aux);");
    }
    if s.contains("let slot = in.smeta.x;") {
        s = once(s, "let slot = in.smeta.x;", "let slot = in.smeta.x; hb_slot = slot;");
    }
    s.push('\n');
    s.push_str(crate::wgsl!("../people_hero_bounce_light_use.wgsl"));
    s
}

/// The compute module: the scene, the cache's sampling at group 1, the pass.
pub(crate) fn compute_source() -> String {
    let body = format!("{}\n{}", crate::radiance_cache::sample_wgsl_at(1), crate::wgsl!("../people_hero_bounce_light.wgsl"));
    let mut s = crate::rt_scene::module_source(&body);
    if cells() {
        crate::rt_waves::swap(&mut s, "hb_lane[lane] = hb_point_ray(p, lane);", "if ((br_bits() & 8u) != 0u) { hb_lane[lane] = hb_cells_ray(p, lane); } else { hb_lane[lane] = hb_point_ray(p, lane); }");
        crate::rt_waves::swap(&mut s, "        hb_point(p, (slot * 3u + height) * 6u);\n", "        if ((br_bits() & 8u) != 0u) {
            hb_cells((slot * 3u + height) * 6u);
        } else {
            hb_point(p, (slot * 3u + height) * 6u);
        }
");
        crate::rt_gi::lumen::hit_cache::hits_read_cells(&mut s, "rc.frame_rot.xyz");
        s.push_str(crate::wgsl!("../people_hero_bounce_light_cells.wgsl"));
    }
    s
}

/// The compute module with `--hero-bounce-even`: `compute_source` with the cells' rays bounded,
/// turned and kept.
pub(crate) fn even_source() -> String {
    let mut s = compute_source();
    let swap = crate::rt_waves::swap;
    // 1024 directions, a sixteenth a frame
    swap(&mut s, "let y = 1. - (2. * f32(i) + 1.) / f32(HB_RAYS);", "let j = i * HB_TURNS + hb_turn;\n    let y = 1. - (2. * f32(j) + 1.) / f32(HB_RAYS * HB_TURNS);");
    swap(&mut s, "let phi = f32(i) * 2.3999632;", "let phi = f32(j) * 2.3999632;");
    // a ray out of a room finds what the gather's own find there
    if s.contains("fn rt_escape(") {
        swap(&mut s, "return rt_sky_radiance(vec3f(d.x, abs(d.y), d.z));", "let escape = rt_escape(p);\n        return escape.rgb + rt_sky_radiance(vec3f(d.x, abs(d.y), d.z)) * escape.a;");
    }
    swap(&mut s, "fn hb_cells_ray(p: vec3f, i: u32) -> vec3f {", "fn hb_cells_ray(p: vec3f, i: u32) -> vec3f {\n    let light = hb_cells_ray_whole(p, i);\n    return light * min(1., max(6., lk_luma(look.key.xyz)) / max(lk_luma(light), 1e-5));\n}\n\nfn hb_cells_ray_whole(p: vec3f, i: u32) -> vec3f {");
    // the person's record is found, and its turn known, before any thread traces
    swap(&mut s, "    if (held) {\n", "    if (held && lane == 0u) { hb_found = hb_find(hb_instances[slot].pos_scale.xyz); }\n    let found = workgroupUniformLoad(&hb_found);\n    hb_turn = found.y % HB_TURNS;\n    if (held) {\n");
    swap(&mut s, "            hb_cells((slot * 3u + height) * 6u);\n", "            hb_cells((slot * 3u + height) * 6u);\n            hb_keep(slot, height, hb_instances[slot].pos_scale.xyz, found);\n");
    s.push_str(crate::wgsl!("../people_hero_bounce_light_even.wgsl"));
    s
}

/// (`--one-light-cache` bit 8) the pass may read the hit cache's cells.
fn cells() -> bool {
    crate::one_light_cache::launched()
}

struct Built {
    pipe: wgpu::ComputePipeline,
    own: wgpu::BindGroupLayout,
    group: Mutex<(Cells, wgpu::BindGroup)>,
}

/// The hit cache's buffers that a group binds. The traced passes are built anew when a setting
/// or a shader changes, with a new cache: a group that kept the first one's buffers would light
/// the near people from cells that nothing fills any more.
type Cells = Option<(wgpu::Buffer, wgpu::Buffer)>;

enum Count {
    /// Frames until the next count.
    Idle(u32),
    /// Copied this many frames ago, for this many people.
    Copied(u32, u32),
    /// Waiting for the map.
    Mapping(u32, Arc<AtomicBool>),
}

pub(crate) struct BounceLight {
    pub(crate) buffer: wgpu::Buffer,
    staging: wgpu::Buffer,
    built: OnceLock<Built>,
    /// (`--hero-bounce-even`) its pass, and the records of this frame and of the one before
    even: OnceLock<(Built, wgpu::Buffer, wgpu::Buffer)>,
    count: Mutex<(Count, Option<f32>, u32)>,
}

/// The floor's share over the first `people`: one less the cache's share, over every height and
/// direction.
fn floor_share(values: &[f32], people: u32) -> f32 {
    let taken = &values[..(people as usize * (HEIGHTS * DIRECTIONS) as usize * 4).min(values.len())];
    let (sum, n) = taken.chunks_exact(4).fold((0f32, 0u32), |(sum, n), v| (sum + (1. - v[3].clamp(0., 1.)), n + 1));
    if n == 0 { 0. } else { sum / n as f32 }
}

impl BounceLight {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: BYTES, usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        Self {
            buffer: buffer("hero-bounce-light", U::STORAGE | U::COPY_DST | U::COPY_SRC),
            staging: buffer("hero-bounce-light-count", U::MAP_READ | U::COPY_DST),
            built: OnceLock::new(),
            even: OnceLock::new(),
            count: Mutex::new((Count::Idle(0), None, 0)),
        }
    }

    pub(crate) fn pipeline(
        device: &wgpu::Device, scene: &wgpu::BindGroupLayout, cache: &wgpu::BindGroupLayout, even: bool,
    ) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        };
        let mut entries = vec![
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
        ];
        if cells() {
            entries.extend([31, 32].map(crate::rt_gi::lumen::hit_cache::lookup_entry));
        }
        if even {
            entries.push(entry(3, wgpu::BufferBindingType::Storage { read_only: true }));
            entries.push(entry(4, wgpu::BufferBindingType::Storage { read_only: false }));
        }
        let own = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-bounce-light"),
            entries: &entries,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_bounce_light.wgsl"),
            source: wgpu::ShaderSource::Wgsl(if even { even_source() } else { compute_source() }.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hero-bounce-light"),
            bind_group_layouts: &[Some(scene), Some(cache), Some(&own)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hero-bounce-light"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("hero_bounce_cs"),
            compilation_options: Default::default(),
            cache: None,
        });
        (pipe, own)
    }

    /// Fill the buffer for `people` (the frame cleared it: without this it gives the rig).
    /// `counts` and `instances` are the hero frame's own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, scene: (&wgpu::BindGroupLayout, &wgpu::BindGroup),
        cache_layout: &wgpu::BindGroupLayout, cache: &wgpu::BindGroup, counts: &wgpu::Buffer, instances: &wgpu::Buffer,
        people: u32, lookup: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) {
        self.collect();
        // (`--one-light-cache`) the pipeline holds the cells' bindings: without them, no light
        if people == 0 || !running() || (cells() && lookup.is_none()) {
            return;
        }
        let cells: Cells = lookup.filter(|_| cells()).map(|(held, tags)| (held.clone(), tags.clone()));
        let even = even_running();
        let bound = |own: &wgpu::BindGroupLayout, records: Option<(&wgpu::Buffer, &wgpu::Buffer)>| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instances.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.buffer.as_entire_binding() },
            ];
            if let Some((held, tags)) = &cells {
                entries.push(wgpu::BindGroupEntry { binding: 31, resource: held.as_entire_binding() });
                entries.push(wgpu::BindGroupEntry { binding: 32, resource: tags.as_entire_binding() });
            }
            if let Some((was, now)) = records {
                entries.push(wgpu::BindGroupEntry { binding: 3, resource: was.as_entire_binding() });
                entries.push(wgpu::BindGroupEntry { binding: 4, resource: now.as_entire_binding() });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hero-bounce-light"), layout: own, entries: &entries })
        };
        let (built, records) = if even {
            let (built, was, now) = self.even.get_or_init(|| {
                let records = |label| device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label), size: RECORDS, mapped_at_creation: false,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                });
                let (was, now) = (records("hero-bounce-was"), records("hero-bounce-now"));
                let (pipe, own) = Self::pipeline(device, scene.0, cache_layout, true);
                let group = Mutex::new((cells.clone(), bound(&own, Some((&was, &now)))));
                (Built { pipe, own, group }, was, now)
            });
            // no record of a person who left
            enc.clear_buffer(now, 0, None);
            (built, Some((was, now)))
        } else {
            let built = self.built.get_or_init(|| {
                let (pipe, own) = Self::pipeline(device, scene.0, cache_layout, false);
                let group = Mutex::new((cells.clone(), bound(&own, None)));
                Built { pipe, own, group }
            });
            (built, None)
        };
        let mut group = built.group.lock().unwrap();
        if group.0 != cells {
            *group = (cells.clone(), bound(&built.own, records));
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hero-bounce-light"), timestamp_writes: crate::pass_stamps::stamp("hero-bounce-light").compute() });
            pass.set_pipeline(&built.pipe);
            pass.set_bind_group(0, scene.1, &[]);
            pass.set_bind_group(1, cache, &[]);
            pass.set_bind_group(2, &group.1, &[]);
            pass.dispatch_workgroups(people * HEIGHTS as u32, 1, 1); // a workgroup a height, a thread a ray
        }
        if let Some((was, now)) = records {
            enc.copy_buffer_to_buffer(now, 0, was, 0, RECORDS);
        }
        let mut count = self.count.lock().unwrap();
        if matches!(count.0, Count::Idle(0)) {
            enc.copy_buffer_to_buffer(&self.buffer, 0, &self.staging, 0, BYTES);
            count.0 = Count::Copied(0, people);
        }
    }

    /// The count of the floor's share, a step a frame: the copy is mapped some frames after its
    /// encoder was submitted.
    fn collect(&self) {
        let mut count = self.count.lock().unwrap();
        let (state, share, told) = &mut *count;
        match state {
            Count::Idle(wait) => *wait = wait.saturating_sub(1),
            Count::Copied(age, people) if *age < 4 => *age += 1,
            Count::Copied(_, people) => {
                let ready = Arc::new(AtomicBool::new(false));
                let flag = ready.clone();
                self.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| flag.store(r.is_ok(), Ordering::Release));
                *state = Count::Mapping(*people, ready);
            }
            Count::Mapping(people, ready) => {
                if ready.load(Ordering::Acquire) {
                    let now = {
                        let Ok(mapped) = self.staging.slice(..).get_mapped_range() else {
                            *state = Count::Idle(120);
                            return;
                        };
                        floor_share(&bytemuck::pod_collect_to_vec::<u8, f32>(&mapped), *people)
                    };
                    self.staging.unmap();
                    *share = Some(now);
                    if *told % 10 == 0 {
                        eprintln!("hero-bounce-light: {people} near people, the floor's share {:.0} %", now * 100.);
                    }
                    *told += 1;
                    *state = Count::Idle(120);
                }
            }
        }
    }

    pub(crate) fn share(&self) -> Option<f32> {
        self.count.lock().unwrap().1
    }
}

#[cfg(test)]
mod tests;
