//! Stable card residency for the first visibility query. Shading, shadow
//! queries and radiosity always run against the current frame.
use super::{Instance, MESHES, Owner, PAGES, RES, SLOTS};
use std::collections::BTreeMap;

pub(super) const BYTES: u64 =
    PAGES as u64 * RES as u64 * RES as u64 * crate::rt_waves::RECORD_BYTES;

pub(super) fn supported() -> bool {
    let f = crate::look::shader_features();
    // An alpha cutout can change visibility without a geometry publication.
    crate::rt_waves::storable() && !(f.trace_authored && f.park_aaa)
}

// Slot, signed direction, center and extent. The complete input snapshot
// below also covers every occluder, including unselected instances.
type Projection = [u32; 8];
const REUSED: u32 = 1 << 8;
const _: () = assert!(MESHES < REUSED);

#[derive(Default)]
pub(super) struct History {
    scene: Vec<Instance>,
    slots: BTreeMap<Projection, u32>,
    filled: bool,
    retained: u32,
    pub(super) persistent: u32,
    pub(super) fallback: Option<&'static str>,
    pub(super) reused: u32,
    pub(super) captured: u32,
    pub(super) total_reused: u64,
    pub(super) retained_after_sync: u64,
    synced: bool,
    pub(super) total_captured: u64,
    pub(super) evicted: u64,
}

impl History {
    pub(super) fn invalidate(&mut self) {
        self.evicted += self.slots.len() as u64;
        self.scene.clear();
        self.slots.clear();
        self.filled = false;
        self.retained = 0;
        self.persistent = 0;
        self.fallback = Some("awaiting a new static set");
        self.synced = false;
        self.reused = 0;
        self.captured = 0;
    }

    pub(super) fn sync(&mut self, objects: &[Instance], submitted: usize, supported: bool) {
        // These are the complete static prefix, including off-atlas blockers.
        // A rigid object with unchanged bounds can still rotate in place.
        let fallback = if !supported {
            Some("visibility storage unavailable or static transforms can change in place")
        } else if objects.len() != submitted
            || objects
                .iter()
                .enumerate()
                .any(|(i, m)| m.slot as usize != i || !matches!(m.owner, Owner::Static(_)))
        {
            Some("incomplete static ownership")
        } else if objects.is_empty() {
            Some("no submitted static geometry")
        } else {
            None
        };
        if fallback.is_some() || self.scene != objects {
            self.invalidate();
            if fallback.is_none() {
                self.scene.extend_from_slice(objects);
            }
        }
        self.fallback = fallback;
        self.synced = true;
    }

    /// Keep existing physical page numbers when the nearest mesh set changes.
    /// Rebuild every link into the compact dispatch range before publishing it.
    pub(super) fn place(&mut self, meshes: &[Instance], pages: u32, words: &mut [u32]) {
        if self.scene.is_empty() {
            return;
        }
        let heads = (4 + SLOTS + MESHES * 12) as usize;
        let atlas = heads + PAGES as usize;
        let count = pages as usize;
        let mut records: Vec<Projection> = words[atlas..atlas + 8 * count]
            .chunks_exact(8)
            .map(|w| w.try_into().unwrap())
            .collect();
        let mut remap = [0; PAGES as usize + 1];
        let mut occupied = [false; PAGES as usize];
        let mut keys = Vec::with_capacity(count);
        self.retained = 0;
        self.persistent = 0;
        for (i, page) in records.iter_mut().enumerate() {
            let owner = &meshes[(page[3] & 0xffff) as usize];
            if !matches!(owner.owner, Owner::Static(_)) {
                keys.push(None);
                continue;
            }
            self.persistent += 1;
            let mut key = *page;
            key[7] = owner.slot;
            key[3] >>= 16;
            keys.push(Some(key));
            if self.filled
                && let Some(&slot) = self.slots.get(&key)
                && slot < pages
                && !occupied[slot as usize]
            {
                remap[i + 1] = slot + 1;
                occupied[slot as usize] = true;
                page[3] |= REUSED;
                self.retained += 1;
            }
        }
        self.evicted += self.slots.len() as u64 - u64::from(self.retained);
        self.slots.clear();
        let mut free = (0..pages).filter(|&p| !occupied[p as usize]);
        for (key, slot) in keys.into_iter().zip(&mut remap[1..]) {
            if *slot == 0 {
                *slot = free.next().unwrap() + 1;
            }
            if let Some(key) = key {
                self.slots.insert(key, *slot - 1);
            }
        }
        for head in &mut words[heads..atlas] {
            *head = remap[*head as usize];
        }
        for (mut page, &slot) in records.into_iter().zip(&remap[1..]) {
            page[7] = remap[page[7] as usize];
            let start = atlas + 8 * (slot as usize - 1);
            words[start..start + 8].copy_from_slice(&page);
        }
        // Two camera moves without an intervening capture cannot promote
        // a slot that has only been reserved.
        self.filled = false;
    }

    /// 0 always traces, 1 retains marked pages, 2 retains every static page.
    pub(super) fn capture(&mut self, pages: u32) -> u32 {
        self.reused = if self.filled {
            self.persistent
        } else {
            self.retained
        };
        self.captured = pages - self.reused;
        if self.synced {
            self.retained_after_sync += u64::from(self.reused);
            self.synced = false;
        }
        self.total_reused += u64::from(self.reused);
        self.total_captured += u64::from(self.captured);
        let mode = if self.scene.is_empty() {
            0
        } else if self.filled {
            2
        } else {
            1
        };
        self.filled = mode != 0;
        mode
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Resident, SIDES};
    use super::*;
    use crate::rt_scene::RtKey;
    use glam::Vec3;

    fn tile(slot: u32) -> Instance {
        Instance {
            slot,
            custom: slot + 100,
            min: Vec3::X * slot as f32,
            max: Vec3::X * slot as f32 + Vec3::ONE,
            owner: Owner::Static(RtKey::Model(slot)),
        }
    }

    fn sync(state: &mut Resident, objects: &[Instance], eye: Vec3) -> Vec<u32> {
        state.visibility.sync(objects, objects.len(), true);
        state.submitted = objects.len() as u32;
        state.pending = false;
        state.candidates = objects.to_vec();
        state.directory(eye)
    }

    fn face(words: &[u32], slot: u32, side: u32) -> (u32, bool) {
        let heads = 4 + SLOTS + MESHES * 12;
        let owner = words[4 + slot as usize] - 1;
        let physical = words[(heads + owner * SIDES + side) as usize] - 1;
        let record = (heads + PAGES + 8 * physical) as usize;
        let packed = words[record + 3];
        assert_eq!(packed & 255, owner);
        assert_eq!(packed >> 16, side);
        (physical, packed & REUSED != 0)
    }

    #[test]
    fn lumen_surface_cache_motion_keeps_only_matching_pages_after_build() {
        let mut s = Resident::default();
        let objects: Vec<_> = (0..=MESHES).map(tile).collect();
        let before = sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!((s.visibility.reused, s.visibility.captured), (0, PAGES));
        assert_eq!(s.visibility.capture(s.pages), 2);
        assert_eq!((s.visibility.reused, s.visibility.captured), (PAGES, 0));

        let far = Vec3::X * 100.;
        assert!(s.camera_changed_selection(far));
        let after = s.directory(far);
        for side in 0..SIDES {
            for slot in 1..MESHES {
                assert_eq!(
                    face(&after, slot, side),
                    (face(&before, slot, side).0, true)
                );
            }
            assert_eq!(
                face(&after, MESHES, side),
                (face(&before, 0, side).0, false)
            );
        }
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(
            (s.visibility.reused, s.visibility.captured),
            (PAGES - SIDES, SIDES)
        );
        assert_eq!(s.visibility.evicted, SIDES as u64);
        sync(&mut s, &objects, far);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(s.visibility.retained_after_sync, PAGES as u64);

        // Two publications without an intervening capture must not turn
        // a newly assigned physical slot into a cache hit.
        sync(&mut s, &objects, Vec3::ZERO);
        sync(&mut s, &objects, Vec3::ZERO);
        s.visibility.capture(s.pages);
        assert_eq!(s.visibility.reused, 0);
    }

    #[test]
    fn lumen_surface_cache_rejects_edit_rebase_occluder_and_rigid_reuse() {
        let mut s = Resident::default();
        let mut objects = [tile(0), tile(1)];
        let capture = |s: &mut Resident, objects: &[Instance]| {
            sync(s, objects, Vec3::ZERO);
            s.visibility.capture(s.pages);
            (s.visibility.reused, s.visibility.captured)
        };
        let all = SIDES * 2;
        assert_eq!(capture(&mut s, &objects), (0, all));
        assert_eq!(capture(&mut s, &objects), (all, 0));
        // The first owner did not change, but the second can occlude it.
        objects[1].min.y += 0.25;
        assert_eq!(capture(&mut s, &objects), (0, all));
        objects[1].owner = Owner::Static(RtKey::Street(7));
        assert_eq!(capture(&mut s, &objects), (0, all));
        objects[1].custom += 1;
        assert_eq!(capture(&mut s, &objects), (0, all));
        // Source edits and frame rebases revoke even bit-identical entries.
        for _ in 0..2 {
            assert_eq!(capture(&mut s, &objects), (all, 0));
            assert!(s.invalidate());
            assert_eq!(capture(&mut s, &objects), (0, all));
        }
        s.visibility.sync(&objects, objects.len() + 1, true);
        assert_eq!(s.visibility.capture(all), 0, "unrepresented occluder");
        objects[1].owner = Owner::Rigid { kind: 1, model: 1 };
        assert_eq!(capture(&mut s, &objects), (0, all));
        assert_eq!(capture(&mut s, &objects), (0, all));
    }
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_relights_reused_texels_and_retraces_edits() {
    exercise_capture(false, false, false);
}

#[cfg(test)]
#[test]
fn lumen_surface_cache_gpu_tracks_moving_offscreen_lamps() {
    exercise_capture(true, false, false);
}

#[test]
fn lumen_surface_cache_gpu_shares_card_tile_lists_and_falls_back_across_grid_edges() {
    exercise_capture(true, false, true);
}

#[test]
fn lumen_surface_cache_gpu_reuses_static_pages_around_moving_vehicles() {
    exercise_capture(false, true, false);
}

#[test]
fn lumen_surface_cache_gpu_queries_each_direct_term_once_per_texel() {
    // Instrument the same two calls the scene makes on every endpoint.
    // Keep an output parameter to catch losing the local specular term.
    let pass = crate::wgsl!("scene_capture.wgsl");
    let calls = &pass
        [pass.find("var<private> lc_sunlight").unwrap()..pass.find("fn lc_lighting(").unwrap()];
    let shader = String::from(
        r#"
struct RtHit { t: f32 }
var<private> sun_count: f32;
var<private> local_count: f32;
fn rt_sun_visible(o: vec3f, d: vec3f, reach: f32) -> f32 {
    sun_count += 1.;
    return .75;
}
fn rt_eval_local_lights(p: vec3f, n: vec3f, h: RtHit, v: vec3f, spec: ptr<function,vec3f>) -> vec4f {
    local_count += 1.;
    *spec = vec3f(.5);
    return vec4f(1.,.25,0.,1.);
}
"#,
    ) + calls
        + r#"
@group(0) @binding(0) var<storage,read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let p = vec3f(1.);
    var a: vec3f;
    var b: vec3f;
    let s = lc_sun(0.,p,p,1.);
    let q = lc_local(0.,p,p,RtHit(1.),p,&a);
    let t = lc_sun(1.,p,p,1.);
    let r = lc_local(1.,p,p,RtHit(1.),p,&b);
    result[0] = vec4f(s,t,a.x,b.x);
    result[1] = vec4f(sun_count,local_count,q.y,r.y);
}
"#;
    if let Some(out) = crate::metal_energy_tests::read_grid(shader, 1, 1) {
        assert_eq!(out[0], [0.75, 0.75, 0.5, 0.5, 1., 1., 0.25, 0.25]);
    }
}

#[cfg(test)]
fn exercise_capture(lamps: bool, traffic: bool, binned: bool) {
    use crate::look::{self, ShaderFeatures};
    use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
    use crate::rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit};
    use crate::scene::{ObjectKind, Vertex};
    use glam::Vec3;
    use wgpu::BufferUsages as B;
    use wgpu::util::DeviceExt;
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let features = ShaderFeatures {
        rt_gi: true,
        surface_lighting: true,
        dynamic_lighting: lamps,
        ..ShaderFeatures::NONE
    };
    look::with_shader_features(features, || {
        super::with_lumen_surface_cache(true, || {
            super::radiosity::with_lumen_radiosity(false, || {
                assert!(supported());
                let (d, q) = (&ctx.device, &ctx.queue);
                let upload = |contents: &[u8], usage| {
                    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents,
                        usage,
                    })
                };
                let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
                uniform[2] = 1.;
                if lamps {
                    uniform[3] = 1.; // trace the sun
                    uniform[20 * 4 + 2] = -1.; // camera looks down -Z
                }
                uniform[4..8].copy_from_slice(&[1., 1.5, 2., 1.]);
                let lighting = upload(bytemuck::cast_slice(&uniform), B::UNIFORM | B::COPY_DST);
                let vertices = [
                    [-2., -2., -2.],
                    [2., -2., -2.],
                    [0., 2., -2.],
                    [-2., -2., -3.],
                    [2., -2., -3.],
                    [0., 2., -3.],
                ]
                .map(|pos| Vertex {
                    pos,
                    normal: 0x7f0000,
                    color: 0xffffff,
                });
                let vb = upload(bytemuck::cast_slice(&vertices), B::STORAGE | B::BLAS_INPUT);
                let ib = upload(
                    bytemuck::cast_slice(&[0u32, 1, 2]),
                    B::STORAGE | B::BLAS_INPUT,
                );
                let mut material = [0f32; 64];
                material[..4].fill(0.8);
                let mat = upload(bytemuck::cast_slice(&material), B::STORAGE);
                let mut scene = RtScene::new(
                    d,
                    q,
                    RtSceneInit {
                        vertex_buf: &vb,
                        index_buf: &ib,
                        material_buf: &mat,
                        look_buf: &lighting,
                        kit_albedo_view: None,
                        kit_orm_view: None,
                        kit_normal_view: None,
                        kit_layers: 1,
                    },
                );
                let lamp = |x: f32| {
                    [
                        x,
                        0.,
                        0.75,
                        150.,
                        1.,
                        0.25,
                        0.25,
                        12.,
                        0.,
                        0.,
                        -1.,
                        -1.,
                        0.,
                        f32::from_bits(3),
                        0.,
                        0.,
                    ]
                };
                let mut far = lamp(640.);
                far[2] = 640.;
                let sources = vec![far; if binned { 65 } else { 1 }];
                let lights = upload(bytemuck::cast_slice(&sources), B::STORAGE | B::COPY_DST);
                let count = upload(bytemuck::cast_slice(&[0u32; 4]), B::STORAGE | B::COPY_DST);
                // Exercise the same GPU-built grid as the merged gameplay list.
                let grid = binned
                    .then(|| crate::rt_dynamic_lights::RtDynamicLightsGpu::new(d, &lights, &count));
                if let Some(grid) = &grid {
                    scene.bind_local_lights(&grid.merged_lights, &grid.merged_count, true);
                } else if lamps {
                    scene.bind_local_lights(&lights, &count, true);
                }
                let register = |base_vertex| {
                    scene.add(
                        RtKey::Cell(0, 0),
                        vec![RtGeom {
                            base_vertex,
                            first_index: 0,
                            vertex_count: 3,
                            index_count: 3,
                            material: 0,
                            kind: ObjectKind::Terrain as u32,
                        }],
                        // Shift the tile boundary so a single tile has valid
                        // hits in both bins adjacent to X=0.
                        Vec3::new(if binned { -3. } else { -2. }, -2., -3.),
                        Vec3::new(2., 2., -2.),
                    );
                };

                // Read through the actual scene binding so the same test covers
                // the production buffer layout and the visibility reset on edits.
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("card readback"),
                    source: wgpu::ShaderSource::Wgsl(
                        (super::capture_source()
                            + r#"
@group(1) @binding(0) var<storage,read_write> saved: array<LcTexel>;
@compute @workgroup_size(64)
fn read_cards(@builtin(global_invocation_id) id: vec3u) {
    saved[id.x] = lc.texels[id.x];
}
"#)
                        .into(),
                    ),
                });
                let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        ..super::SurfaceCache::layout_entry()
                    }],
                });
                let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&layout)],
                    immediate_size: 0,
                });
                let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("read_cards"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                // Also dispatch the original two evaluations, after clearing
                // visibility history. Compare every word, including invalid texels.
                let reference = lamps.then(|| {
                    let original = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("card reference"),
                        source: wgpu::ShaderSource::Wgsl(
                            super::capture_source_with_sharing(false).into(),
                        ),
                    });
                    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: None,
                        layout: Some(&pl),
                        module: &original,
                        entry_point: Some("lc_capture"),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                });
                let texels = super::SIDES * RES * RES;
                let buffer = d.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: u64::from(texels) * super::TEXEL_BYTES,
                    usage: B::COPY_SRC | B::STORAGE,
                    mapped_at_creation: false,
                });
                let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                if traffic {
                    use crate::rt_scene::{
                        RT_DYN_PART_OPAQUE, RtAgentInstance, RtDynLibrary, RtDynModel,
                    };
                    register(3);
                    scene.set_dyn_tlas_min_gap(1);
                    scene.set_agent_library(RtDynLibrary {
                        models: vec![RtDynModel {
                            model_id: 1,
                            vertices: vertices[..3]
                                .iter()
                                .copied()
                                .map(|mut v| {
                                    v.pos[2] = 0.;
                                    v
                                })
                                .collect(),
                            parts: vec![(vec![0, 1, 2], RT_DYN_PART_OPAQUE)],
                            radius: 3.,
                        }],
                    });
                    let counts = d.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: super::COUNTER_BYTES,
                        usage: B::COPY_SRC | B::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let frame = |x: Option<f32>, warm: bool| {
                        let eye = Vec3::X * 0.2;
                        let agents = x.map(|x| RtAgentInstance {
                            pos: [x, 0., -2.5],
                            rot: [0., 0., 0., 1.],
                            model: 1,
                            scale: 0.75,
                            color: 0xffffff,
                            flags: 0,
                        });
                        scene.sync_agents(eye, agents.as_slice());
                        let mut enc = d.create_command_encoder(&Default::default());
                        scene.update(&mut enc, eye);
                        scene.observe_lumen_surface_cache(&mut enc);
                        assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&pipe);
                            pass.set_bind_group(0, scene.bind_group(), &[]);
                            pass.set_bind_group(1, &bg, &[]);
                            // Slot zero holds the static receiver, with the vehicle after it.
                            pass.dispatch_workgroups(texels / 64, 1, 1);
                        }
                        q.submit([enc.finish()]);
                        let report =
                            scene.lumen_surface_cache_report(Some(&read_buffer(&ctx, &counts)));
                        let pages = &report["lifecycle"]["visibility"];
                        let trace = &report["counters"]["visibility"];
                        let n = u32::from(agents.is_some());
                        let retained = u32::from(warm) * super::SIDES;
                        assert_eq!(pages["moving_instances"], n);
                        assert_eq!(pages["moving_checks"], n == 1);
                        assert_eq!(pages["reused_pages"], retained);
                        assert_eq!(pages["recaptured_pages"], (1 + n) * super::SIDES - retained);
                        assert_eq!(trace["moving_queries"], n * texels);
                        let used = trace["reused_texels"].as_u64().unwrap();
                        let fresh = trace["retraced_texels"].as_u64().unwrap();
                        let overlaps = trace["moving_overlaps"].as_u64().unwrap();
                        assert_eq!(used + fresh, u64::from((1 + n) * texels));
                        assert_eq!(used > 0, warm);
                        assert_eq!(overlaps > 0, x == Some(0.));
                        eprintln!(
                            "card traffic x={x:?} warm={warm} reused={used} traced={fresh} overlaps={overlaps}"
                        );
                        bytemuck::pod_collect_to_vec::<u8, [u32; 16]>(&read_buffer(&ctx, &buffer))
                    };
                    let clear = frame(None, false);
                    assert!(clear.iter().any(|t| f32::from_bits(t[3]) >= 0.));
                    // Include a cold capture while the mover covers the static
                    // owner. Its departure must fill the previously hidden hits.
                    for x in [Some(6.), Some(0.), Some(6.), Some(0.), None] {
                        let now = frame(x, true);
                        assert_eq!(now != clear, x == Some(0.));
                        scene.invalidate_lumen_surface_cache();
                        assert_eq!(now, frame(x, false), "stale card texel at x={x:?}");
                    }
                    return;
                }
                let run = |eye, reused, original: bool| {
                    let mut enc = d.create_command_encoder(&Default::default());
                    scene.update(&mut enc, eye);
                    scene.refresh_lumen_surface_cache(&mut enc, None);
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        if original {
                            pass.set_pipeline(reference.as_ref().unwrap());
                            pass.set_bind_group(0, scene.bind_group(), &[]);
                            pass.set_bind_group(1, &bg, &[]);
                            pass.dispatch_workgroups(
                                RES.div_ceil(8),
                                RES.div_ceil(8),
                                super::SIDES,
                            );
                        }
                        pass.set_pipeline(&pipe);
                        pass.set_bind_group(0, scene.bind_group(), &[]);
                        pass.set_bind_group(1, &bg, &[]);
                        pass.dispatch_workgroups(texels / 64, 1, 1);
                    }
                    q.submit([enc.finish()]);
                    let stats = scene.lumen_surface_cache_stats();
                    let counters = &stats["lifecycle"]["visibility"];
                    assert_eq!(counters["reused_pages"], reused);
                    assert_eq!(counters["recaptured_pages"], super::SIDES - reused);
                    bytemuck::pod_collect_to_vec::<u8, [u32; 16]>(&read_buffer(&ctx, &buffer))
                };
                let capture = |eye, reused| run(eye, reused, false);
                register(0);
                let cold = capture(Vec3::ZERO, 0);
                let moved = Vec3::X * 0.2;
                assert_eq!(cold, capture(moved, super::SIDES));
                if lamps {
                    let mut previous = cold.clone();
                    let counts = d.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: super::COUNTER_BYTES,
                        usage: B::COPY_SRC | B::COPY_DST,
                        mapped_at_creation: false,
                    });
                    for (x, n) in [(-1., 1u32), (1., 1), (18., 1), (64., 1), (0., 1), (0., 0)] {
                        q.write_buffer(&lights, 0, bytemuck::cast_slice(&lamp(x)));
                        let n = n * sources.len() as u32;
                        q.write_buffer(&count, 0, bytemuck::bytes_of(&n));
                        if let Some(grid) = &grid {
                            let mut enc = d.create_command_encoder(&Default::default());
                            grid.encode(q, &mut enc, &[], None);
                            q.submit([enc.finish()]);
                        }
                        let now = capture(moved, super::SIDES);
                        // Compare the unobserved frame to the point reference
                        // below so even a diagnostic recovery cannot mask drift.
                        let mut enc = d.create_command_encoder(&Default::default());
                        scene.observe_lumen_surface_cache(&mut enc);
                        assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
                        q.submit([enc.finish()]);
                        let report =
                            scene.lumen_surface_cache_report(Some(&read_buffer(&ctx, &counts)));
                        let tiles = &report["counters"]["direct_lighting"];
                        eprintln!("lamp x={x} n={n} card tiles={tiles}");
                        let active = binned && n > 0;
                        let total = 4 * super::SIDES;
                        assert_eq!(tiles["binned_tiles"], if active { total } else { 0 });
                        assert_eq!(tiles["unbinned_tiles"], if active { 0 } else { total });
                        assert_eq!(tiles["stale_words"], 0);
                        if active && x.abs() <= 1. {
                            assert!(tiles["shared_word_reads"].as_u64().unwrap() > 0);
                            assert!(tiles["point_word_reads"].as_u64().unwrap() > 0);
                            assert!(tiles["prepared_words"].as_u64().unwrap() > 0);
                        } else if !active || x == 64. {
                            assert_eq!(tiles["prepared_words"], 0);
                            assert_eq!(tiles["shared_word_reads"], 0);
                        }
                        scene.invalidate_lumen_surface_cache();
                        let baseline = run(moved, 0, true);
                        let stale = now
                            .chunks_exact(RES as usize * RES as usize)
                            .zip(baseline.chunks_exact(RES as usize * RES as usize))
                            .filter(|(a, b)| a != b)
                            .count();
                        assert_eq!(stale, 0, "lamp x={x}, count={n}");
                        let increased = now
                            .iter()
                            .zip(&cold)
                            .filter(|(a, b)| f32::from_bits(a[0]) > f32::from_bits(b[0]))
                            .count();
                        eprintln!(
                            "offscreen lamp x={x}, count={n}, {increased} lit texels, {stale} stale pages"
                        );
                        if n == 0 || x > 12. {
                            assert!(now == cold);
                        } else {
                            assert!(increased > 0 && now != previous);
                        }
                        previous = now;
                    }
                    return;
                }
                q.write_buffer(&lighting, 16, bytemuck::bytes_of(&4f32));
                let relit = capture(moved, super::SIDES);
                assert!(
                    cold.iter()
                        .zip(&relit)
                        .any(|(a, b)| f32::from_bits(a[0]) < f32::from_bits(b[0]))
                );
                scene.invalidate_lumen_surface_cache();
                assert_eq!(
                    relit,
                    capture(moved, 0),
                    "new lighting must match a fresh capture"
                );
                register(3);
                assert_eq!(scene.lumen_surface_cache_stats()["ready"], false);
                let changed = capture(moved, 0);
                assert!(
                    changed.iter().zip(&relit).any(|(a, b)| a[3] != b[3]),
                    "edit must change captured depth"
                );
                assert_eq!(changed, capture(moved, super::SIDES));
            })
        })
    });
}
