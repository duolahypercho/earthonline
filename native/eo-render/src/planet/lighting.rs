//! One bounded trace input in the resident cut's tangent frame. Neither the
//! SF object table nor its dynamic lights are meaningful in this frame.
use super::{Scene, Vertex};
use crate::{
    GpuContext, Renderer,
    rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit},
    scene::{ObjectKind, Vertex as TraceVertex},
};
use eo_data::planet::INTERVALS;
use glam::Vec3;
use wgpu::util::DeviceExt;

const SIDE: usize = INTERVALS + 1;
const PATCH_VERTICES: usize = SIDE * SIDE;
const PATCH_INDICES: usize = INTERVALS * INTERVALS * 6;
const REACH_M: f32 = super::LIGHTING_REACH_M;
const MAX_INPUT_BYTES: usize = 64 << 20;

struct Source {
    key: RtKey,
    geometry: RtGeom,
    min: Vec3,
    max: Vec3,
}

#[derive(Default)]
pub(super) struct Lighting {
    vertices: Vec<TraceVertex>,
    indices: Vec<u32>,
    sources: Vec<Source>,
    terrain_triangles: usize,
    nearest_surface: Option<Vec3>,
    cards: crate::rt_gi::lumen::scene::source::RegionalPlans,
}

fn intersects(lo: Vec3, hi: Vec3) -> bool {
    let near = Vec3::ZERO.clamp(lo, hi);
    near.x * near.x + near.z * near.z <= REACH_M * REACH_M && hi.y > -1000.
}

// Trace material zero only has sRGB vertex paint. Approximate the normalized
// scan at its linear mean. Fade around the cut's tangent origin so the proxy
// is stable during camera movement. Raster uses exact per-fragment distance.
fn terrain_paint(v: &Vertex, height: f32, [soil, gravel]: super::ground::Means) -> u32 {
    fn smooth(x: f32) -> f32 {
        let t = x.clamp(0., 1.);
        t * t * (3. - 2. * t)
    }
    let [x, _, z] = v.pos;
    let weight = smooth(height / super::ground::DRY_M)
        * (1. - smooth(((x * x + z * z).sqrt() - 512.) / 1024.));
    let mineral = 1. - smooth((v.normal[1] - 0.72) / (0.94 - 0.72));
    let target = Vec3::from_array(soil).lerp(Vec3::from_array(gravel), mineral).min(Vec3::splat(0.85));
    let rgb = Vec3::from_array(v.albedo).lerp(target, weight);
    let [r, g, b] = rgb.to_array().map(|c| (c.clamp(0., 1.).powf(1. / 2.2) * 255.).round() as u8);
    u32::from_le_bytes([r, g, b, 255])
}

impl Lighting {
    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.vertices.as_slice())
            + std::mem::size_of_val(self.indices.as_slice())
            + std::mem::size_of_val(self.sources.as_slice())
            + self.cards.bytes()
    }

    fn fits(&self, vertices: usize, indices: usize) -> bool {
        self.bytes()
            + std::mem::size_of::<Source>()
            + vertices * std::mem::size_of::<TraceVertex>()
            + indices * 4
            <= MAX_INPUT_BYTES
    }

    // Failure on a required placement rejects the trace input. A refusal
    // on the optional suffix instead returns the end of the admitted prefix.
    fn admit(
        &self,
        group: usize,
        required: usize,
        vertices: usize,
        indices: usize,
    ) -> Option<bool> {
        if self.sources.len() < crate::rt_scene::MAX_INSTANCES as usize
            && self.fits(vertices, indices)
        {
            Some(true)
        } else {
            (group >= required).then_some(false)
        }
    }

    fn patch(&mut self, id: usize, vertices: &[Vertex], indices: &[u32]) -> Option<()> {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for v in vertices {
            let p = Vec3::from_array(v.pos);
            min = min.min(p);
            max = max.max(p);
        }
        if !intersects(min, max) {
            return Some(());
        }
        if !self.fits(vertices.len(), indices.len()) {
            return None;
        }
        let start = self.vertices.len() as u32;
        let first = self.indices.len() as u32;
        for v in vertices {
            let p = Vec3::from(v.pos);
            let xz2 = |p: Vec3| p.x * p.x + p.z * p.z;
            if self.nearest_surface.is_none_or(|old| xz2(p) < xz2(old)) {
                self.nearest_surface = Some(p);
            }
            // Material zero is the renderer's vertex-colour material. The
            // tracer decodes the stored paint with pow(rgb, 2.2).
            let [r, g, b] = v
                .albedo
                .map(|c| (c.clamp(0., 1.).powf(1. / 2.2) * 255.).round() as u8);
            self.vertices.push(TraceVertex {
                pos: v.pos,
                normal: eo_assets::glb::pack_normal(Vec3::from_array(v.normal)),
                color: u32::from_le_bytes([r, g, b, 255]),
            });
        }
        let base = (id * PATCH_VERTICES) as u32;
        for &index in indices {
            let local = index.checked_sub(base)?;
            if local >= vertices.len() as u32 {
                return None;
            }
            self.indices.push(local);
        }
        self.sources.push(Source {
            key: RtKey::Cell(id as i32, 0),
            geometry: RtGeom {
                base_vertex: start,
                vertex_count: vertices.len() as u32,
                first_index: first,
                index_count: indices.len() as u32,
                kind: ObjectKind::Terrain as u32,
                material: 0,
            },
            min,
            max,
        });
        self.terrain_triangles += indices.len() / 3;
        Some(())
    }

    fn from_cut(scene: &Scene, required: usize) -> Option<(Self, usize)> {
        let kit = &scene.buildings;
        let mut admitted = scene.objects.len();
        // A legacy base-colour preview can append unrelated triangles to
        // the terrain. Never interpret that stream as registered geometry.
        if scene.objects.len() != kit.appearances.len()
            || scene.vertices.len() % PATCH_VERTICES != 0
            || scene.indices.len() != scene.vertices.len() / PATCH_VERTICES * PATCH_INDICES
        {
            return None;
        }
        let mut result = Self::default();
        for (id, (v, i)) in scene
            .vertices
            .chunks_exact(PATCH_VERTICES)
            .zip(scene.indices.chunks_exact(PATCH_INDICES))
            .enumerate()
        {
            result.patch(id, v, i)?;
        }
        if result.terrain_triangles == 0 {
            return None;
        }
        // One BLAS per registered placement. Parts use local indices and
        // carry the exact resolved kit slot in the high byte of each colour.
        for parts in kit.objects.chunk_by(|a, b| a.lod_group == b.lod_group) {
            let first = parts.first()?;
            let mut min = Vec3::from(first.min);
            let mut max = Vec3::from(first.max);
            let mut count = 0;
            for p in parts {
                if p.base_vertex != first.base_vertex
                    || p.material != first.material
                    || p.first_index != first.first_index + count
                {
                    return None;
                }
                min = min.min(Vec3::from(p.min));
                max = max.max(Vec3::from(p.max));
                count += p.index_count;
            }
            if !intersects(min, max) {
                continue;
            }
            let indices = kit
                .indices
                .get(first.first_index as usize..)?
                .get(..count as usize)?;
            let len = *indices.iter().max()? as usize + 1;
            let vertices = kit.vertices.get(first.base_vertex as usize..)?.get(..len)?;
            let group = first.lod_group as usize;
            if !result.admit(group, required, vertices.len(), indices.len())? {
                admitted = group;
                break;
            }
            result.sources.push(Source {
                key: RtKey::StaticModel(first.lod_group),
                geometry: RtGeom {
                    base_vertex: result.vertices.len() as u32,
                    first_index: result.indices.len() as u32,
                    index_count: count,
                    vertex_count: len as u32,
                    kind: ObjectKind::Kit as u32,
                    material: first.material,
                },
                min,
                max,
            });
            result.vertices.extend_from_slice(vertices);
            result.indices.extend_from_slice(indices);
        }
        if result.sources.len() > crate::rt_scene::MAX_INSTANCES as usize {
            return None;
        }
        // Charge the retained allocation, including any unused Vec slots.
        result.vertices.shrink_to_fit();
        result.indices.shrink_to_fit();
        result.sources.shrink_to_fit();
        let remaining = MAX_INPUT_BYTES.checked_sub(result.reserved_bytes())?;
        result.cards = crate::rt_gi::lumen::scene::source::RegionalPlans::prepare(
            crate::rt_gi::lumen::scene::source::Source {
                vertices: &result.vertices,
                indices: &result.indices,
                vertex_at: 0,
                index_at: 0,
            },
            result
                .sources
                .iter()
                .map(|s| (s.key, s.geometry, s.min, s.max)),
            remaining,
        );
        Some((result, admitted))
    }

    fn reserved_bytes(&self) -> usize {
        self.vertices.capacity() * size_of::<TraceVertex>()
            + self.indices.capacity() * size_of::<u32>()
            + self.sources.capacity() * size_of::<Source>()
            + self.cards.bytes()
    }

    // Terrain occupies the prefix before the first kit source. Pack into
    // one queue-owned staging range. Positions and indices never change.
    pub(super) fn write_terrain(
        &self, queue: &wgpu::Queue, buffer: &wgpu::Buffer, scene: &Scene,
        means: Option<super::ground::Means>,
    ) -> bool {
        let patches = self.sources.iter()
            .take_while(|s| s.geometry.kind == ObjectKind::Terrain as u32);
        let count = patches.clone().count() * PATCH_VERTICES;
        let original = &self.vertices[..count];
        let Some(surface) = scene.surface.as_ref() else { return false };
        let size = size_of::<TraceVertex>();
        let Some(bytes) = wgpu::BufferSize::new((count * size) as u64) else { return false };
        if buffer.size() < bytes.get() { return false; }
        let Some(mut staging) = queue.write_buffer_with(buffer, 0, bytes) else { return false };
        let Some(means) = means else {
            staging.slice(..).copy_from_slice(bytemuck::cast_slice(original));
            return true;
        };
        let mask = &surface.mask;
        for patch in patches {
            let RtKey::Cell(id, 0) = patch.key else { unreachable!() };
            let start = id as usize * PATCH_VERTICES;
            for i in 0..PATCH_VERTICES {
                let dst = patch.geometry.base_vertex as usize + i;
                let mut vertex = original[dst];
                vertex.color = terrain_paint(&scene.vertices[start + i], mask[start + i], means);
                staging.slice(dst * size..(dst + 1) * size).copy_from_slice(bytemuck::bytes_of(&vertex));
            }
        }
        true
    }

    // Follow the admitted terrain prefix's sparse cut patch IDs, rather
    // than assuming a compact vertex index also addresses the raster mask.
    fn trace_finish_tail(&self, scene: &Scene, limits: &wgpu::Limits) -> Option<super::ground::TraceFinishTail> {
        let surface = scene.surface.as_ref()?;
        let mut heights = Vec::new();
        let mut vertex_at = 0usize;
        for src in self.sources.iter().take_while(|s| s.geometry.kind == ObjectKind::Terrain as u32) {
            let RtKey::Cell(id, 0) = src.key else { return None };
            if src.geometry.base_vertex as usize != vertex_at || src.geometry.vertex_count as usize != PATCH_VERTICES {
                return None;
            }
            let start = usize::try_from(id).ok()?.checked_mul(PATCH_VERTICES)?;
            let end = start.checked_add(PATCH_VERTICES)?;
            heights.push(surface.mask.get(start..end)?);
            vertex_at = vertex_at.checked_add(PATCH_VERTICES)?;
        }
        if vertex_at == 0 || vertex_at > self.vertices.len() { return None; }
        let remaining = MAX_INPUT_BYTES.checked_sub(self.reserved_bytes())?;
        let max_binding = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
        surface.trace_finish_tail(self.indices.len(), &heights, remaining, max_binding)
    }

    pub(super) fn upload(
        &self, renderer: &Renderer, ctx: &GpuContext, city: &RtScene,
        surface: Option<&super::ground::Draw>, scene: &Scene,
    ) -> RtScene {
        let d = &ctx.device;
        let measured = surface.filter(|_| renderer.look.compiled_features().planet_ground_albedo);
        let upload = |name, contents, extra| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT | extra,
            })
        };
        let vertices = upload(
            "regional trace vertices",
            bytemuck::cast_slice(&self.vertices),
            if measured.is_some() { wgpu::BufferUsages::COPY_DST } else { wgpu::BufferUsages::empty() },
        );
        if let Some(surface) = measured {
            assert!(surface.trace_ground.set((ctx.queue.clone(), vertices.clone())).is_ok());
        }
        let packed = surface.filter(|surface| {
            renderer.look.compiled_features().planet_trace_finishes && surface.paths.is_some()
        }).and_then(|surface| {
            let mut receipt = surface.trace_finishes.lock().unwrap();
            *receipt = None;
            let tail = self.trace_finish_tail(scene, &d.limits())?;
            let (indices, binding) = tail.upload(ctx, &self.indices)?;
            let extra = binding.bytes();
            *receipt = Some(binding);
            Some((indices, extra))
        });
        let (indices, finish_bytes) = packed.unwrap_or_else(|| (upload(
            "regional trace indices",
            bytemuck::cast_slice(&self.indices),
            wgpu::BufferUsages::empty(),
        ), 0));
        let textures = renderer.kit_textures.each_ref().map(crate::array_view);
        let mut rt = city.new_static_region(
            d,
            &ctx.queue,
            RtSceneInit {
                vertex_buf: &vertices,
                index_buf: &indices,
                material_buf: &renderer._material_buf,
                look_buf: renderer.look.look_buffer(),
                kit_albedo_view: Some(&textures[0]),
                kit_normal_view: Some(&textures[1]),
                kit_orm_view: Some(&textures[2]),
                kit_layers: renderer.texture_layers,
            },
            renderer.look.sky.cloud_refl_view(),
            &self.cards,
        );
        rt.lumen_attached = true;
        rt.bytes += finish_bytes;
        for src in &self.sources {
            rt.add_region_source(src.key, src.geometry, src.min, src.max, &self.cards);
        }
        rt
    }
}

fn regional_camera(eye: Vec3, ground: Vec3) -> bool {
    let offset = eye - ground;
    let limit = crate::rt_scene::RT_OVERVIEW_SKIP_ALT_M;
    // Cook admission is centred on the exact tangent origin. The nearest
    // sampled vertex can lie several metres to one side of that origin.
    offset.y.abs() <= limit
        && eye.x.hypot(eye.z) <= REACH_M - limit
        && offset.x.hypot(offset.z) <= REACH_M - limit
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Submissions {
    probes: u64,
    visibility: u64,
    trace: u64,
    reflect: u64,
    specular_trace: u64,
    cache: u64,
    shadow: u64,
}

impl Submissions {
    pub(super) fn snapshot(renderer: &Renderer) -> Self {
        let gi = renderer.rt_gi().map(|g| g.stats());
        let refl = renderer.rt_reflect().map(|p| p.stats());
        Self {
            probes: gi.as_ref().map_or(0, |g| g.screen_probe_frames),
            visibility: gi.as_ref().map_or(0, |g| g.probe_visibility_frames),
            trace: gi.as_ref().map_or(0, |g| g.screen_trace_frames),
            reflect: refl.as_ref().map_or(0, |p| p.lumen_reflection_frames),
            specular_trace: refl.as_ref().map_or(0, |p| p.lumen_screen_trace_frames),
            cache: renderer
                .radiance_cache()
                .map_or(0, |c| c.lumen_radiance_cache_frames()),
            shadow: renderer.rt_shadow().map_or(0, |s| s.stats().traced_frames),
        }
    }

    // Only passes capable of evaluating incident material lighting, never
    // count a visibility-only or opaque G-buffer submission as secondary.
    pub(super) fn material_frames(self) -> u64 {
        self.probes.saturating_add(self.reflect).saturating_add(self.cache)
    }

    fn since(self, start: Self) -> Self {
        Self {
            probes: self.probes.saturating_sub(start.probes),
            visibility: self.visibility.saturating_sub(start.visibility),
            trace: self.trace.saturating_sub(start.trace),
            reflect: self.reflect.saturating_sub(start.reflect),
            specular_trace: self.specular_trace.saturating_sub(start.specular_trace),
            cache: self.cache.saturating_sub(start.cache),
            shadow: self.shadow.saturating_sub(start.shadow),
        }
    }

    fn report(self) -> serde_json::Value {
        serde_json::json!({
            "screen_probes":self.probes, "probe_visibility":self.visibility,
            "screen_trace_gi":self.trace, "reflections":self.reflect,
            "screen_trace_reflections":self.specular_trace,
            "radiance_cache":self.cache, "sun_shadow":self.shadow
        })
    }
}

#[test]
fn regional_range_follows_the_tangent_surface_and_rejects_overviews() {
    let ground = Vec3::new(4., 812., -3.);
    assert!(regional_camera(ground + Vec3::Y * 95., ground));
    assert!(!regional_camera(ground + Vec3::Y * 421., ground));
    assert!(!regional_camera(ground - Vec3::X * 350., ground));
    assert!(!regional_camera(ground + Vec3::X * 346., ground));
    assert!(regional_camera(Vec3::new(347., ground.y, 0.), ground));
    assert!(!regional_camera(Vec3::splat(f32::NAN), ground));
}

impl Scene {
    /// Prepare on the regional worker. A cut is either completely registered
    /// inside the trace radius or remains on the existing forward path.
    pub fn with_regional_lighting(self) -> Self {
        let required = self.objects.len();
        self.with_optional_exteriors(required)
    }

    /// Prepare regional lighting, dropping only lower-priority registered
    /// exteriors after the mandatory prefix if the trace pool is full.
    /// The worker must publish collision for the returned prefix only.
    pub fn with_optional_exteriors(mut self, required: usize) -> Self {
        assert!(required <= self.objects.len());
        if required < self.objects.len() && self.objects.len() != self.buildings.appearances.len() {
            // Legacy previews share the terrain buffers, not the kit tail.
            return self.with_regional_lighting();
        }
        self.lighting_requested = true;
        if let Some((input, admitted)) = Lighting::from_cut(&self, required) {
            self.keep_exteriors(admitted);
            self.lighting = Some(input);
        } else if required < self.objects.len() {
            // An incomplete cut or an allocation with excess capacity must
            // not make a previously traceable mandatory scene fall back.
            self.keep_exteriors(required);
            self.lighting = Lighting::from_cut(&self, required).map(|(input, _)| input);
        } else {
            self.lighting = None;
        }
        self
    }

    fn keep_exteriors(&mut self, count: usize) {
        if count == self.objects.len() {
            return;
        }
        // A plan made before trimming cannot own the new cut.
        if self.cluster_request.is_some() {
            self.cluster_request = Some(Err("exterior prefix changed after selection"));
        }
        let kit = &mut self.buildings;
        // Buildings::push emits one contiguous group per placement, with
        // all of its materials sharing the same signed vertex offset.
        let part = kit
            .objects
            .partition_point(|o| (o.lod_group as usize) < count);
        let first = &kit.objects[part];
        kit.vertices.truncate(first.base_vertex as usize);
        kit.uv0.truncate(first.base_vertex as usize);
        kit.indices.truncate(first.first_index as usize);
        kit.objects.truncate(part);
        kit.primitives.truncate(part);
        kit.appearances.truncate(count);
        kit.producer_revisions.truncate(count);
        self.objects.truncate(count);
    }

    /// Worker-side registration only. Rendering still needs an attached
    /// device scene and an in-range camera.
    pub fn regional_trace_exteriors(&self) -> Option<usize> {
        Some(
            self.lighting
                .as_ref()?
                .sources
                .iter()
                .filter(|s| matches!(s.key, RtKey::StaticModel(_)))
                .count(),
        )
    }
}

/// Keep the boundary that chose the current atlas, even when the inspector
/// opens after many warm draws. Do not retain an old scene or a GPU buffer.
pub(super) struct CardCut {
    reason: &'static str,
    previous: Option<u64>,
}

impl CardCut {
    pub(super) fn enter(old: Option<&super::Draw>, scene: &Scene) -> Self {
        let Some(old) = old else {
            return Self { reason: "entered region", previous: None };
        };
        // This comparison only labels a replacement. A matching local
        // frame does not prove the terrain, buildings or occluders match.
        let rebased = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            .into_iter()
            .any(|p| old._scene.frame.world(p).0 != scene.frame.world(p).0);
        Self {
            reason: if rebased { "tangent frame changed" } else { "resident cut replaced" },
            previous: old.trace.as_deref().and_then(RtScene::card_ownership).map(|o| o[0]),
        }
    }

    fn report(&self, trace: Option<&RtScene>, reason: Option<&str>) -> serde_json::Value {
        let mut report = trace.and_then(RtScene::card_residency).unwrap_or_else(|| {
            serde_json::json!({"ready":false,"fallback":"surface cache disabled"})
        });
        if let Some(reason) = reason {
            report["fallback"] = reason.into();
        }
        report["cut"] = self.reason.into();
        report["previous_atlas"] = self.previous.into();
        report
    }
}

impl Renderer {
    /// The city scene stays parked, so model streaming still updates it.
    /// All ray dispatches use just the scene that owns the current view.
    pub fn view_rt_scene(&self) -> Option<&RtScene> {
        match &self.planet {
            Some(draw) => draw.trace.as_deref(),
            None => self.rt_scene.as_ref(),
        }
    }

    /// The regular city altitude limit is relative to sea level. A
    /// mountainous region instead tests against the nearest cooked surface.
    pub fn trace_camera_supported(&self) -> bool {
        let Some((_, eye, _, _)) = self.look.current_camera() else {
            return false;
        };
        match &self.planet {
            None => eye.y <= crate::rt_scene::RT_OVERVIEW_SKIP_ALT_M,
            Some(draw) if draw.surface.as_ref().is_some_and(|s| s.stale_trace_paint()) => false,
            Some(draw) => draw
                ._scene
                .lighting
                .as_ref()
                .and_then(|l| l.nearest_surface)
                .is_some_and(|ground| regional_camera(eye, ground)),
        }
    }

    pub fn planet_lighting_status(&self) -> Option<serde_json::Value> {
        let draw = self.planet.as_ref()?;
        let input = draw._scene.lighting.as_ref();
        let stats = draw.trace.as_deref().map(RtScene::stats);
        let in_range = self.trace_camera_supported();
        let live = in_range && draw.trace.as_deref().is_some_and(RtScene::live);
        let reason = if draw.space {
            Some("orbital view")
        } else if !draw._scene.lighting_requested {
            Some("lighting disabled or outside the detail cut")
        } else if input.is_none() {
            if draw._scene.objects.len() != draw._scene.buildings.appearances.len() {
                Some("unregistered or mixed exterior geometry")
            } else {
                Some("incomplete trace input or cut over the registration limit")
            }
        } else if self.debug_ids || self.sample_count != 1 {
            Some("requires a single-sample colour target")
        } else if self.rt_path_trace.is_some()
            || self.rt_restir_di.is_some()
            || self.rt_sharc.is_some()
        {
            Some("incompatible city light transport")
        } else if draw.trace.is_none() {
            Some("requires ray queries, Lumen screen probes and an opaque composite")
        } else if self.look.current_camera().is_none() {
            Some("waiting for the regional camera")
        } else if draw.surface.as_ref().is_some_and(|s| s.stale_trace_paint()) {
            Some("terrain trace rollback could not be staged")
        } else if !in_range {
            Some("camera outside the supported regional surface range")
        } else if !live {
            Some("waiting for resident geometry")
        } else {
            None
        };
        let totals = Submissions::snapshot(self);
        let submitted = totals.since(draw.trace_start);
        let requested = self.look.compiled_features().planet_trace_finishes;
        let traced = draw.trace_frames.load(std::sync::atomic::Ordering::Relaxed);
        let mut finishes = draw.surface.as_ref().and_then(|surface| {
            surface.trace_finishes.lock().unwrap().as_ref().map(|upload| upload.status(live, traced, totals.material_frames()))
        }).unwrap_or_else(|| serde_json::json!({
            "attached":false, "active":false, "bytes":0,
            "fallback_reason": if requested { Some("no bounded surveyed trace tail on this draw") } else { None },
        }));
        finishes["requested"] = serde_json::json!(requested);
        let primary = self
            .rt_shadow()
            .filter(|_| live && self.look.sun_shadow_active());
        Some(serde_json::json!({
            "requested_for_cut":draw._scene.lighting_requested,
            "attached": draw.trace.is_some(), "in_range": in_range,
            "live": live, "fallback_reason":reason,
            "submissions_since_attach":submitted.report(),
            "sun_shadow":{
                "selected":self.rt_shadow().is_some(), "active":primary.is_some() && submitted.shadow > 0,
                "needs":"Enable shadows and use --rt-shadows with an active daylight key",
                "configuration":primary.map(|s|s.config.for_view(true).json())
            },
            "input_bytes": input.map(Lighting::bytes),
            "input_reserved_bytes": input.map(Lighting::reserved_bytes),
            "input_limit_bytes": MAX_INPUT_BYTES,
            "worker_cards": input.map(|l| l.cards.describe()),
            "card_history": draw.card_cut.report(draw.trace.as_deref(), reason),
            "trace_finishes": finishes,
            "memory_scope": "Trace input and owned scene buffers. Excludes acceleration structures, parked city, raster targets and retiring cuts.",
            "scene_bytes": draw.trace.as_ref().map(|s| s.bytes),
            "ground_triangles": input.map(|l| l.terrain_triangles),
            "building_triangles": input.map(|l| l.indices.len()/3-l.terrain_triangles),
            "tlas_instances": stats.as_ref().map(|s|s.instances),
            "tlas_triangles": stats.as_ref().map(|s|s.instance_triangles),
            "updates": stats.as_ref().map(|s|s.updates),
            "opaque_submissions": draw.trace_frames.load(std::sync::atomic::Ordering::Relaxed),
        }))
    }
}

pub(super) fn shader_source() -> String {
    let mut shader = crate::farshore::shader_source();
    shader.push_str(&crate::look::sf_select(
        &crate::rt_composite::receiver_wgsl("PlanetV", "planet_receiver(in)"),
    ));
    shader.push_str(crate::wgsl!("lighting.wgsl"));
    crate::rt_composite::finish_receiver(shader)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn regional_receiver_matches_the_shared_opaque_targets() {
        for (reflect, shadows, precision) in [
            (false, false, false),
            (true, false, false),
            (true, true, true),
        ] {
            let f = ShaderFeatures {
                rt_gi: true,
                rt_reflect: reflect,
                rt_shadows: shadows,
                cache_precision: precision,
                physical_materials: true,
                radiance_cache: true,
                ..ShaderFeatures::NONE
            };
            with_shader_features(f, || {
                let src = shader_source();
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let entry = module
                    .entry_points
                    .iter()
                    .find(|ep| ep.name == "fs_rtg")
                    .unwrap();
                let ty = &module.types[entry.function.result.as_ref().unwrap().ty].inner;
                let naga::TypeInner::Struct { members, .. } = ty else {
                    panic!("expected MRT output")
                };
                let targets = crate::rt_composite::receiver_targets();
                assert_eq!(members.len(), targets.len());
                for (i, m) in members.iter().enumerate() {
                    assert!(
                        matches!(m.binding,Some(naga::Binding::Location{location,..}) if location==i as u32)
                    );
                }
            });
        }
    }

    #[test]
    fn regional_receiver_leaves_no_page_request() {
        use crate::{pbr_pipeline as p, virtual_texture::visible};
        let f = ShaderFeatures {
            rt_gi: true, rt_reflect: true, rt_shadows: true, physical_materials: true, radiance_cache: true,
            ..ShaderFeatures::NONE
        };
        p::with_mask(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY, || {
            with_shader_features(f, || visible::with(true, || visible::check(&shader_source(), &["fs_rtg"], false)));
        });
    }

    // Exercise CPU cut admission and the production queue rewrite against
    // actual GPU storage. No RT pipeline or player launch is required here.
    #[test]
    fn regional_albedo_gpu_trace_prefix_transition_and_retirement() -> anyhow::Result<()> {
        use crate::scene::GpuObject;
        use bytemuck::Zeroable;
        use eo_data::planet::{
            Bounds, CellId, DETAIL_LEVEL, GeoPos, LocalFrame, ObjectId, Placement, Relief,
            Resource, Stream, Terrain, TileStore,
        };
        use wgpu::BufferUsages as Usage;

        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP regional trace buffer readback: {e}");
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        // The relief fixture has confirmed dry ground here. Use real patch
        // vertices, stitched masks and sparse patch IDs, including the
        // world geometry omitted by regional trace admission.
        let relief = Relief::load(&eo_data::DataPaths::discover()?)?;
        let eye = GeoPos::new(30., 85., 0.).unwrap();
        assert!(relief.height_msl(eye) > 3000.);
        let terrain = Terrain::new(relief, 0.)?.with_sea_surface();
        let mut stream = Stream::globe(TileStore::new(terrain, None))?;
        let focus = CellId::at(eye, DETAIL_LEVEL).unwrap();
        assert!(stream.pump(eye, focus, 1280)?.settled);
        let frame = LocalFrame::at(eye);
        let mut scene = Scene::new(&stream, frame, None, &[], None)?.with_surface_detail(&stream);

        // A test-only kit triangle with a distinct packed material byte.
        // Feed it through the same mixed-source admission as a regional cut.
        let kit = &mut scene.buildings;
        let positions = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        kit.vertices.extend(positions.map(|pos| TraceVertex {
            pos, normal: eo_assets::glb::pack_normal(Vec3::Z),
            color: u32::from_le_bytes([17, 101, 211, 7]),
        }));
        kit.indices.extend([0, 1, 2]);
        kit.objects.push(GpuObject {
            min: [0.; 3], max: [1., 1., 0.], index_count: 3,
            kind: ObjectKind::Kit as u32, material: 17, ..GpuObject::zeroed()
        });
        kit.appearances.push([0.; 4]);
        scene.objects.push((Placement {
            object: ObjectId { source: "test/trace-suffix".into(), key: 1 },
            resource: Resource { family: "test triangle".into(), revision: [1; 32] },
            survey: None, anchor: eye,
            basis: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            local_bounds: Bounds { min: [0.; 3], max: [1., 1., 0.] },
        }, 0..3));
        let scene = scene.with_regional_lighting();
        let input = scene.lighting.as_ref().expect("mixed trace input");
        let surface = scene.surface.as_ref().unwrap();
        let kit_start = input.sources.last().unwrap().geometry.base_vertex as usize;
        assert!(matches!(input.sources.last().unwrap().key, RtKey::StaticModel(0)));
        assert!(kit_start > 0 && kit_start < scene.vertices.len());
        assert_eq!(&input.vertices[kit_start..], scene.buildings.vertices.as_slice());

        // Only this fixture needs COPY_SRC. The queue and vertex handles
        // belong to the draw, even when a later draw reuses the CPU cut.
        let upload = || {
            let draw = surface.upload(&ctx.device);
            let mut usage = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
            if ctx.ray_query { usage |= Usage::BLAS_INPUT; }
            let vertices = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("regional trace transition"), usage,
                contents: bytemuck::cast_slice(&input.vertices),
            });
            assert!(draw.trace_ground.set((ctx.queue.clone(), vertices)).is_ok());
            draw
        };
        let read = |buffer: &wgpu::Buffer| -> anyhow::Result<Vec<TraceVertex>> {
            let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("regional trace readback"), size: buffer.size(),
                usage: Usage::COPY_DST | Usage::MAP_READ, mapped_at_creation: false,
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(buffer, 0, &dst, 0, buffer.size());
            ctx.queue.submit([enc.finish()]);
            Ok(bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &dst)?))
        };
        let check = |got: &[TraceVertex], mean: [f32; 3]| {
            assert_eq!(got.len(), input.vertices.len());
            assert_eq!(&got[kit_start..], scene.buildings.vertices.as_slice());
            let mut near = 0;
            for src in &input.sources[..input.sources.len() - 1] {
                let RtKey::Cell(id, 0) = src.key else { panic!("unexpected trace source") };
                for i in 0..PATCH_VERTICES {
                    let dst = src.geometry.base_vertex as usize + i;
                    let idx = id as usize * PATCH_VERTICES + i;
                    let old = input.vertices[dst];
                    let now = got[dst];
                    assert_eq!(now.pos, old.pos);
                    assert_eq!(now.normal, old.normal);
                    assert_eq!(now.pos, scene.vertices[idx].pos);
                    let [x, _, z] = now.pos;
                    if x.hypot(z) <= 512. && surface.mask[idx] >= 0.01 {
                        let [r, g, b, a] = now.color.to_le_bytes();
                        let actual = [r, g, b].map(|c| (c as f32 / 255.).powf(2.2));
                        assert!(Vec3::from_array(actual).abs_diff_eq(Vec3::from_array(mean), 0.005));
                        assert_eq!(a, 255);
                        assert_ne!(now.color, old.color);
                        near += 1;
                    }
                }
            }
            assert!(near > 0, "no dry vertices inside the full-weight radius");
        };

        let first = upload();
        let (q, buffer) = first.trace_ground.get().unwrap();
        // At least one submission before the late pair becomes available.
        assert!(read(buffer)? == input.vertices, "unpublished cut differs from its CPU vertices");
        let red = [0.59, 0.10, 0.08];
        {
            // A real, too-small destination fails before allocating staging.
            // Retry with a valid target while the request is unchanged. The
            // latch must avoid further queue work until that request clears.
            let short = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("short regional trace prefix"),
                size: 4, usage: Usage::COPY_DST, mapped_at_creation: false,
            });
            let attempts = std::cell::Cell::new(0);
            let resets = std::cell::Cell::new(0);
            let sync = |paint, dest: &wgpu::Buffer| {
                first.sync_trace_paint(paint, true, |means| {
                    attempts.set(attempts.get() + 1);
                    input.write_terrain(q, dest, &scene, means)
                }, || resets.set(resets.get() + 1))
            };
            let on = Some([red; 2]);
            assert!(!sync(on, &short));
            assert!(!first.stale_trace_paint(), "failed activation keeps the coarse trace");
            for _ in 0..3 { assert!(!sync(on, buffer)); }
            assert_eq!((attempts.get(), resets.get()), (1, 0));
            assert_eq!(read(buffer)?, input.vertices);
            assert!(!sync(None, buffer));
            assert!(sync(on, buffer));
            assert!(sync(on, buffer));
            assert_eq!(attempts.get(), 2);
            check(&read(buffer)?, red);

            // No bound render pass in this test. Only entering and leaving
            // stale trace suppression invalidate history on this cold draw.
            assert!(!sync(None, &short));
            assert!(first.stale_trace_paint(), "failed rollback must withhold the trace");
            for _ in 0..3 { assert!(!sync(None, buffer)); }
            assert!(first.stale_trace_paint());
            assert_eq!((attempts.get(), resets.get()), (3, 1));
            check(&read(buffer)?, red);
            assert!(sync(on, buffer));
            assert!(!first.stale_trace_paint());
            assert_eq!((attempts.get(), resets.get()), (3, 2));
            assert!(!sync(None, buffer));
            assert!(!first.stale_trace_paint());
            assert_eq!((attempts.get(), resets.get()), (4, 2));
            assert_eq!(read(buffer)?, input.vertices);
        }
        assert!(input.write_terrain(q, buffer, &scene, Some([red; 2])));
        check(&read(buffer)?, red);
        assert!(input.write_terrain(q, buffer, &scene, None));
        assert!(read(buffer)? == input.vertices, "rollback did not restore the original vertices");

        // Retire the first draw before the next submit. Its last enqueued
        // write must not alias the replacement's buffer or vice versa.
        assert!(input.write_terrain(q, buffer, &scene, Some([red; 2])));
        let retired = buffer.clone();
        drop(first);
        let next = upload();
        let (q, current) = next.trace_ground.get().unwrap();
        let blue = [0.07, 0.16, 0.57];
        assert!(input.write_terrain(q, current, &scene, Some([blue; 2])));
        check(&read(current)?, blue);
        check(&read(&retired)?, red);
        assert!(input.write_terrain(q, current, &scene, None));
        assert!(read(current)? == input.vertices, "replacement did not roll back");
        check(&read(&retired)?, red);
        Ok(())
    }

    #[test]
    fn regional_albedo_trace_respects_wet_mask_grade_and_cut_distance() {
        let coarse = [0.115, 0.151, 0.081];
        let means = [[0.20, 0.12, 0.08], [0.40, 0.38, 0.35]];
        let sample = |x, up, height| {
            let v = Vertex { pos: [x, 10., 0.], normal: [0., up, 0.], albedo: coarse };
            let [r, g, b, a] = terrain_paint(&v, height, means).to_le_bytes();
            assert_eq!(a, 255);
            Vec3::from_array([r, g, b].map(|c| (c as f32 / 255.).powf(2.2)))
        };
        let [soil, gravel] = means.map(Vec3::from_array);
        let old = Vec3::from_array(coarse);
        let close = |observed: Vec3, expected| assert!(observed.abs_diff_eq(expected, 0.004));
        close(sample(0., 1., 12.), soil);
        close(sample(512., 0.7, 12.), gravel);
        close(sample(0., 0.83, 12.), soil.lerp(gravel, 0.5));
        close(sample(0., 1., 0.), old);
        close(sample(0., 1., -1.), old);
        close(sample(0., 1., 0.005), old.lerp(soil, 0.5));
        close(sample(1024., 1., 12.), old.lerp(soil, 0.5));
        close(sample(1536., 1., 12.), old);
    }

    #[test]
    fn regional_trace_keeps_required_geometry_when_optional_placements_overflow() {
        let mut input = Lighting::default();
        let patch = [Vertex {
            pos: [0.; 3],
            normal: [0., 1., 0.],
            albedo: [1.; 3],
        }; 3];
        input.patch(0, &patch, &[0, 2, 1]).unwrap();
        let free =
            MAX_INPUT_BYTES - input.bytes() - size_of::<Source>() - 3 * size_of::<TraceVertex>();
        let last = free / size_of::<u32>();
        assert_eq!(input.admit(0, 1, 3, last), Some(true));
        assert_eq!(input.admit(1, 1, 3, last + 1), Some(false));
        assert_eq!(input.admit(0, 1, 3, last + 1), None);
        assert_eq!(input.terrain_triangles, 1);
    }

    #[test]
    fn regional_patches_rebase_indices_and_skip_the_far_hemisphere() {
        let v = |x, y, z| Vertex {
            pos: [x, y, z],
            normal: [0., 1., 0.],
            albedo: [0.25, 0.5, 0.],
        };
        let mut data = Lighting::default();
        let patch = [v(0., 550., 0.), v(1., 550., 0.), v(0., 550., 1.)];
        let first = PATCH_VERTICES as u32;
        data.patch(0, &patch, &[0, 2, 1]).unwrap();
        data.patch(1, &patch, &[first, first + 2, first + 1])
            .unwrap();
        assert_eq!(data.terrain_triangles, 2);
        assert_eq!(data.indices, [0, 2, 1, 0, 2, 1]);
        let g = data.sources[1].geometry;
        assert_eq!((g.base_vertex, g.first_index, g.index_count), (3, 3, 3));
        let color = data.vertices[3].color.to_le_bytes();
        assert!(((color[1] as f32 / 255.).powf(2.2) - 0.5).abs() < 0.005);
        data.patch(2, &[v(0., -12_000_000., 0.); 3], &[0, 2, 1])
            .unwrap();
        data.patch(3, &[v(REACH_M + 1., 550., 0.); 3], &[0, 2, 1])
            .unwrap();
        assert_eq!(data.sources.len(), 2);
        assert!(!data.fits(MAX_INPUT_BYTES, 1));
        assert!(data.patch(4, &patch, &[0, 2, 1]).is_none());
    }
}
