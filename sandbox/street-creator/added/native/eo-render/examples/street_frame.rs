//! Offscreen street-patch diagnostic. Runs the native city renderer against
//! one resident patch at a time. Frame numbers are zero-based export indices.
//! © OpenStreetMap contributors https://www.openstreetmap.org/copyright

#[path = "street_frame/facades.rs"]
mod facades;
#[path = "street_frame/foot.rs"]
mod foot;
#[path = "street_frame/furniture.rs"]
mod furniture;
#[path = "street_frame/horizon.rs"]
mod horizon;
#[path = "street_frame/replay.rs"]
mod replay;
#[path = "street_frame/vehicle.rs"]
mod vehicle;
#[path = "street_frame/wheel_stops.rs"]
mod wheel_stops;

use anyhow::{Context, Result, bail, ensure};
use eo_assets::{cc0 as assets, street_maps};
use eo_render::{
    GpuContext, GpuOptions, IDS_FORMAT, Renderer, RendererInit, Targets,
    authored::{GpuLodGroup, MaterialTable},
    camera::Camera,
    cc0, look, pbr_pipeline, read_mapped,
    scene::{GpuObject, LOD_STREET_NEAR, ObjectKind, Vertex},
    street::{self, StreetArena, StreetPalette, StreetVertexSemantics},
    wgpu,
};
use eo_street::sandbox::Patch;
use glam::Vec3;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const CREDIT: &str =
    "© OpenStreetMap contributors · ODbL 1.0 · https://www.openstreetmap.org/copyright";
const USAGE: &str = "street_frame --out DIR [--cache DIR] [--frames 0,450,900,1350,1799] [--street-root REPO] [--cc0-root DIR] [--ground] [--no-horizon] [--furniture] [--sign-art-root DIR] [--signals] [--trees] [--facades] [--check-only] [--play] [--play-look] [--vehicle-check FILE] PATCH...";

struct Options {
    out: PathBuf,
    cache: Option<PathBuf>,
    frames: Vec<usize>,
    explicit_frames: bool,
    street_root: Option<PathBuf>,
    cc0_root: Option<PathBuf>,
    ground: bool,
    horizon: bool,
    furniture: bool,
    signals: bool,
    trees: bool,
    sign_art_root: Option<PathBuf>,
    facades: bool,
    check_only: bool,
    play: bool,
    play_look: bool,
    vehicle: Option<PathBuf>,
    paths: Vec<PathBuf>,
}

impl Options {
    fn parse() -> Result<Self> {
        Self::parse_args(std::env::args().skip(1))
    }

    fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut out = None;
        let mut cache = None;
        let mut frames = vec![0, 450, 900, 1350, 1799];
        let mut explicit_frames = false;
        let mut street_root = None;
        let mut cc0_root = None;
        let mut ground = false;
        let mut horizon = true;
        let mut furniture = false;
        let mut signals = false;
        let mut trees = false;
        let mut sign_art_root = None;
        let mut facades = false;
        let mut play = false;
        let mut play_look = false;
        let mut vehicle = None;
        let mut check_only = false;
        let mut paths = Vec::new();
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("missing value after {arg}"))
            };
            match arg.as_str() {
                "--out" => out = Some(PathBuf::from(value()?)),
                "--cache" => cache = Some(PathBuf::from(value()?)),
                "--frames" => {
                    explicit_frames = true;
                    frames = value()?
                        .split(",")
                        .map(str::parse)
                        .collect::<Result<_, _>>()?;
                }
                "--street-root" => street_root = Some(PathBuf::from(value()?)),
                "--cc0-root" => cc0_root = Some(PathBuf::from(value()?)),
                "--ground" => ground = true,
                "--no-horizon" => horizon = false,
                "--furniture" => furniture = true,
                "--signals" => signals = true,
                "--trees" => trees = true,
                "--sign-art-root" => sign_art_root = Some(PathBuf::from(value()?)),
                "--facades" => facades = true,
                "--check-only" => check_only = true,
                "--play" => play = true,
                "--play-look" => play_look = true,
                "--vehicle-check" => vehicle = Some(PathBuf::from(value()?)),
                "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                _ if arg.starts_with("-") => bail!("unexpected option {arg}"),
                _ => paths.push(PathBuf::from(arg)),
            }
        }
        ensure!(!paths.is_empty(), "{USAGE}");
        ensure!(
            !play || paths.len() == 1,
            "Replay needs one patch per window."
        );
        ensure!(
            !frames.is_empty()
                && frames.len() <= 60
                && frames.iter().all(|&f| f < 1800)
                && frames.iter().collect::<BTreeSet<_>>().len() == frames.len(),
            "select 1–60 distinct frame numbers from 0 through 1799"
        );
        ensure!(
            cc0_root.is_none() || street_root.is_some(),
            "4K scans also need --street-root for the street crack mask"
        );
        ensure!(
            vehicle.is_none() || (paths.len() == 1 && street_root.is_some()),
            "--vehicle-check needs one patch and --street-root"
        );
        if play {
            frames = (0..1800).collect();
        }
        Ok(Self {
            play,
            play_look,
            vehicle,
            out: out.context(USAGE)?,
            cache,
            frames,
            explicit_frames,
            street_root,
            cc0_root,
            ground,
            horizon,
            furniture: furniture || signals,
            signals,
            trees,
            sign_art_root,
            facades,
            check_only,
            paths,
        })
    }

    fn cache_dir(&self) -> &Path {
        self.cache.as_deref().unwrap_or(&self.out)
    }
}

fn camera(patch: &Patch, index: usize) -> Result<Camera> {
    let [x, y, z, dx, dy, dz] = patch.camera[index];
    let mut camera = Camera::new(
        Vec3::new(x, y, z),
        dx.atan2(-dz),
        dy.atan2(dx.hypot(dz)),
        WIDTH as f32 / HEIGHT as f32,
    );
    // The export uses a 28 mm lens on a 36 mm horizontal sensor.
    camera.fov_y_deg = (2.0 * (36.0 / (2.0 * 28.0 * camera.aspect)).atan()).to_degrees();
    ensure!(
        camera.forward().distance(Vec3::new(dx, dy, dz)) < 0.001,
        "camera {index} direction mismatch"
    );
    Ok(camera)
}

#[derive(Default)]
struct Geometry {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    objects: Vec<GpuObject>,
    groups: Vec<GpuLodGroup>,
    semantics: Vec<StreetVertexSemantics>,
    sidewalk_materials: BTreeMap<&'static str, usize>,
    solid_furniture: BTreeSet<u32>,
    walk: Option<foot::Scene>,
    context_start: Option<usize>,
    lots: Vec<facades::public_walk::Lot>,
}

impl Geometry {
    fn protect_public_walk(&mut self) {
        let lots = std::mem::take(&mut self.lots);
        facades::public_walk::adjust(self, lots);
    }

    fn playable_objects(&self) -> &[GpuObject] {
        &self.objects[..self.context_start.unwrap_or(self.objects.len())]
    }

    fn add(
        &mut self,
        key: (i32, i32),
        mesh: &eo_street::TileMesh,
        palette: StreetPalette,
    ) -> Result<()> {
        let sem = street::tile_semantics(key, mesh).context("missing native semantics")?;
        let (mut vertices, surface, paint, ground, sideband) =
            street::to_gpu_with_semantics(mesh, Some(&sem), Some(&palette));
        let sideband = sideband.context("missing packed sideband")?;
        ensure!(
            sideband.len() == vertices.len(),
            "sideband count mismatch at {key:?}"
        );
        ensure!(
            surface.len() + paint.len() + ground.len() == mesh.indices.len(),
            "index loss at {key:?}"
        );
        ensure!(
            surface
                .iter()
                .chain(&paint)
                .chain(&ground)
                .all(|&i| (i as usize) < vertices.len()),
            "bad index at {key:?}"
        );

        // A standalone patch has no city land-cover sampler. Preserve
        // explicit grass semantics on ground only, including the skirt.
        for &i in &ground {
            let i = i as usize;
            if self.context_start.is_none() && sideband[i].surface_kind == street::sem_kind::GRASS {
                vertices[i].color = eo_render::scene::rgba(120, 140, 82);
            }
        }

        for (triangle, layer) in mesh.indices.chunks_exact(3).zip(&mesh.layers) {
            if *layer != eo_street::Layer::Sidewalk {
                continue;
            }
            let material = eo_street::special_paving::unpack_material_id(
                sem[triangle[0] as usize].material_id,
            )
            .map(|(paving, _)| paving.as_token())
            .unwrap_or("legacy");
            *self.sidewalk_materials.entry(material).or_default() += 1;
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in &vertices {
            let p = Vec3::from_array(vertex.pos);
            min = min.min(p);
            max = max.max(p);
        }
        let base = i32::try_from(self.vertices.len())?;
        let group = u32::try_from(self.groups.len())?;
        self.groups.push(GpuLodGroup {
            center: ((min + max) * 0.5).to_array(),
            radius: (max - min).length() * 0.5,
            ready: 1,
            detailed: 0,
            kind: street::GROUP_KIND_STREET,
            level: 0,
        });
        for (kind, part) in [
            (ObjectKind::Street, surface),
            (ObjectKind::StreetPaint, paint),
            (ObjectKind::Terrain, ground),
        ] {
            if part.is_empty() {
                continue;
            }
            let mut object = GpuObject::new(
                kind,
                min.to_array(),
                max.to_array(),
                u32::try_from(self.indices.len())?,
                u32::try_from(part.len())?,
                base,
            );
            object.lod_group = group;
            object.lod_role = LOD_STREET_NEAR;
            if kind == ObjectKind::Street {
                object.material = palette.base;
            }
            self.objects.push(object);
            self.indices.extend(part);
        }
        self.vertices.extend(vertices);
        self.semantics.extend(sideband);
        Ok(())
    }

    fn renderer(
        &self,
        ctx: &GpuContext,
        materials: &MaterialTable,
        color_format: wgpu::TextureFormat,
        debug_ids: bool,
    ) -> Result<Renderer> {
        let mut renderer = Renderer::from_init(
            ctx,
            &RendererInit {
                vertices: &self.vertices,
                indices: &self.indices,
                objects: &self.objects,
                extra_vertices: 0,
                extra_indices: 0,
                materials: &materials.gpu,
                groups: &self.groups,
                hlod_enter_m: 0.,
                hlod_exit_m: 0.,
                kit_layers: materials.layers.len().max(1) as u32,
                kit_res: if materials.layers.is_empty() {
                    1
                } else {
                    eo_assets::kit::HIGH_RES as u32
                },
                color_format,
                sample_count: 1,
                multiplier: 1,
                debug_ids,
                blend_first_object: u32::try_from(self.objects.len())?,
            },
        )?;
        // Every loaded tile has a resident near pack and no alternate far
        // pack. Keep it available to the normal frustum and occlusion tests.
        renderer.street_radii = [f32::MAX; 4];
        let bytes = renderer.attach_street_semantics(
            ctx,
            StreetArena {
                vertex_capacity: u32::try_from(self.vertices.len())?,
                index_capacity: u32::try_from(self.indices.len())?,
                object_capacity: u32::try_from(self.objects.len())?,
                ..Default::default()
            },
        );
        let stride = std::mem::size_of::<StreetVertexSemantics>();
        ensure!(
            bytes == ((self.semantics.len() + 1) * stride) as u64,
            "missing street sideband"
        );
        renderer.street_sem.write(
            &ctx.queue,
            stride as u64,
            bytemuck::cast_slice(&self.semantics),
        );
        renderer.look.set_time_of_day(14.0);
        Ok(renderer)
    }
}

fn street_scans(root: &Path, cache: &Path) -> Result<street_maps::StreetMaps> {
    let sets = &eo_street::material::StreetMaterial::get().pbr_sets;
    let a = &sets.carriageway;
    let c = &sets.concrete;
    let source = [
        (
            a.id.as_str(),
            a.provenance.as_str(),
            a.diffuse.as_str(),
            a.nra.as_str(),
        ),
        (
            c.id.as_str(),
            c.provenance.as_str(),
            c.diffuse.as_str(),
            c.nra.as_str(),
        ),
    ];
    let cracks = eo_render::street_render::scan_crack_mask(a.tile_metres);
    let (maps, cached) = street_maps::load_cached(root, &source, Some(cache), cracks)?;
    println!(
        "native street maps: {} px, {:.1} ms, cache {}",
        maps.res, maps.load_ms, cached
    );
    Ok(maps)
}

#[derive(Default)]
struct UsedMaterials {
    scans: BTreeSet<&'static str>,
    kit: BTreeSet<usize>,
}

impl UsedMaterials {
    fn inspect(&mut self, geometry: &Geometry, materials: &MaterialTable) -> Result<()> {
        use eo_render::authored::{F_GLASS, F_TEXTURED};
        for obj in &geometry.objects {
            let kind = obj.kind & 255;
            if kind != ObjectKind::Street as u32 && kind != ObjectKind::Kit as u32 {
                continue;
            }
            let start = obj.first_index as usize;
            let indices = &geometry.indices[start..start + obj.index_count as usize];
            for &i in indices {
                let v = obj.base_vertex as usize + i as usize;
                let class = (geometry.vertices[v].color >> 24) as u8;
                if kind == ObjectKind::Kit as u32 {
                    let index = obj.material as usize + class as usize;
                    if !self.kit.insert(index) {
                        continue;
                    }
                    let mat = materials.gpu.get(index).context("missing kit material")?;
                    if mat.flags & F_TEXTURED != 0 && mat.flags & F_GLASS == 0 && mat.layer >= 0 {
                        if let Some(c) = cc0::kit_class(&materials.names[index]) {
                            self.scans.insert(c.a);
                            self.scans.extend(c.b);
                        }
                    }
                    continue;
                }
                if class >= street::class::SURVEY_SCAN {
                    let layer = (class - street::class::SURVEY_SCAN) as usize;
                    self.scans.insert(
                        assets::MATERIAL_SETS
                            .get(layer)
                            .context("invalid survey scan")?
                            .id,
                    );
                }
                if let Some((paving, curb)) =
                    eo_street::special_paving::unpack_material_id(geometry.semantics[v].material_id)
                {
                    self.scans.insert(paving.cc0_asset_id());
                    if matches!(class, street::class::KERB_TOP | street::class::KERB_FACE) {
                        self.scans.insert(curb.cc0_asset_id());
                    }
                }
            }
        }
        Ok(())
    }

    fn include_shared(&mut self, ground: bool) {
        // Shader choices for untagged roads, kerbs and plazas. Plaza
        // patterns are selected by tint, so they are not in the sideband.
        self.scans.extend([
            "asphalt_04",
            "dirty_concrete",
            "concrete_floor_worn_001",
            "herringbone_pavement",
            "patterned_concrete_pavers",
            "cobblestone_floor_08",
            "gravel_floor_03",
        ]);
        if ground {
            // Ground samples are selected from interpolated albedo. Keep
            // the turf, scrub, dry grass, soil and hard-yard transitions.
            self.scans.extend([
                "Grass004",
                "leafy_grass",
                "withered_grass",
                // The sandbox grass and built-ground colours are both
                // above the understorey luminance threshold in cc0_ground_sets.
                "park_dirt",
            ]);
        }
    }

    fn compact_kit(&self, materials: &mut MaterialTable) -> Result<()> {
        let mut indices = BTreeSet::new();
        for &i in &self.kit {
            let layer = materials.gpu[i].layer;
            if layer >= 0 {
                indices.insert(layer as usize);
            }
        }
        let mut compact = Vec::new();
        let mut mapping = BTreeMap::new();
        for i in indices {
            mapping.insert(i, compact.len() as i32);
            compact.push(materials.layers.get(i).context("missing kit map")?.clone());
        }
        // Palette indices on vertices stay stable. Only the texture array
        // layers change after all patches have registered their materials.
        for (i, mat) in materials.gpu.iter_mut().enumerate() {
            if mat.layer < 0 {
                continue;
            }
            if self.kit.contains(&i) {
                mat.layer = mapping[&(mat.layer as usize)];
            } else {
                mat.layer = -1;
                mat.flags &= !eo_render::authored::F_TEXTURED;
            }
        }
        println!(
            "native kit: {} used finishes, {}/{} map layers",
            self.kit.len(),
            compact.len(),
            materials.layers.len()
        );
        materials.layers = compact;
        Ok(())
    }
}
fn kit_means(kit: &eo_render::KitUpload) -> Result<Vec<[f32; 3]>> {
    kit.layers
        .iter()
        .map(|maps| {
            let mip = maps[0].last().context("missing kit mean mip")?;
            ensure!(mip.len() >= 3, "short albedo mip");
            Ok(std::array::from_fn(|i| {
                let c = mip[i] as f32 / 255.;
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            }))
        })
        .collect()
}

struct Scans {
    maps: Option<street_maps::StreetMaps>,
    layers: Vec<(u32, assets::SetDef)>,
    root: Option<PathBuf>,
    cache: PathBuf,
    kit_means: Vec<[f32; 3]>,
}

impl Scans {
    fn plan(options: &Options, mut usage: UsedMaterials) -> Result<Self> {
        let mut layers = Vec::new();
        if options.cc0_root.is_some() {
            cc0::set_set_a(cc0::SET_A_ASPHALT_CRACKS);
            pbr_pipeline::set_mask(pbr_pipeline::mask() | pbr_pipeline::BIT_TEXTURE_STREAM);
            usage.include_shared(options.ground);
            let sets = cc0::all_sets();
            for id in usage.scans {
                let (_, layer, def) = sets
                    .iter()
                    .find(|(kind, _, def)| *kind == assets::SetKind::Material && def.id == id)
                    .with_context(|| format!("unregistered scan {id}"))?;
                layers.push((*layer, *def));
            }
            let bytes = 3 * cc0::array_bytes(
                assets::MATERIAL_RES_4K,
                layers.len() + cc0::stream_tail_slices(),
            );
            pbr_pipeline::set_texture_pool_mb(u32::try_from(bytes.div_ceil(1_000_000))?);
            ensure!(
                cc0::stream_pool_slots() >= layers.len(),
                "4K pool too small"
            );
            println!(
                "native 4K plan: {} sets, {} MiB with tails, {:?}",
                layers.len(),
                bytes.div_ceil(1024 * 1024),
                layers.iter().map(|(_, d)| d.id).collect::<Vec<_>>()
            );
        }
        Ok(Self {
            maps: None,
            layers,
            root: options.cc0_root.clone(),
            cache: options.cache_dir().to_path_buf(),
            kit_means: vec![],
        })
    }
    fn load(&mut self, options: &Options, kit: Option<&eo_render::KitUpload>) -> Result<()> {
        self.maps = options
            .street_root
            .as_deref()
            .map(|p| street_scans(p, &self.cache))
            .transpose()?;
        if !self.layers.is_empty() {
            self.kit_means = kit.map(kit_means).transpose()?.unwrap_or_default();
        }
        Ok(())
    }
    fn bind(&self, ctx: &GpuContext, renderer: &Renderer, materials: &MaterialTable) -> Result<()> {
        if let Some(maps) = &self.maps {
            ensure!(
                renderer.upload_street_maps(ctx, maps) > 0,
                "street map upload failed"
            );
        }
        let Some(root) = &self.root else {
            return Ok(());
        };
        let count = cc0::material_layers();
        let mut slots =
            cc0::StreamResidency::new(count, cc0::stream_tail_slices(), cc0::stream_pool_slots());
        let mut info = vec![
            cc0::LayerInfo {
                mean_rgb: [0.; 3],
                mean_rough: 0.,
                mean_ao: 0.,
                mean_height: 0.,
                size_m: [0.; 2]
            };
            count
        ];
        let mut status = vec![cc0::LayerStatus::default(); count];
        let walls = if self.kit_means.is_empty() {
            0
        } else {
            cc0::RUN_WALLS
        };
        renderer
            .cc0
            .set_options(cc0::RUN_STREET | cc0::RUN_GROUND | cc0::RUN_POM | walls);
        ensure!(renderer.attach_cc0(ctx) > 0, "CC0 needs BC compression");
        for (i, (layer, def)) in self.layers.iter().enumerate() {
            let index = *layer as usize;
            let slot = slots
                .request(index, cc0::stream_layer_priority(index))
                .context("no resident slot")?;
            let mut source = assets::load_cached(root, def, Some(&self.cache))
                .with_context(|| format!("cooking {}", def.id))?;
            ensure!(
                source.res == assets::MATERIAL_RES_4K,
                "{} is not 4K",
                def.id
            );
            println!(
                "{} {} px, {} ms, cache {}",
                def.id,
                source.res,
                source.ms.round(),
                source.from_cache
            );
            info[index] = cc0::LayerInfo::from_set(&source);
            renderer.cc0_write_stream_tail(&ctx.queue, index, &source);
            status[index] = cc0::LayerStatus::full(source.res);
            for write in cc0::set_writes(assets::SetKind::Material, slot as u32, &mut source) {
                renderer
                    .cc0
                    .write(&ctx.queue, write.target, write.offset, write.data.bytes());
            }
            // Submit every layer to avoid retaining a whole patch in
            // wgpu's staging queue. Bound outstanding writes to four sets.
            let ticket = ctx.queue.submit([]);
            if i % 4 == 3 {
                ctx.device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(ticket),
                        timeout: None,
                    })
                    .map_err(|err| anyhow::anyhow!("CC0 upload: {err}"))?;
            }
        }
        ensure!(
            slots.resident_4k_count() == self.layers.len(),
            "4K layer evicted"
        );
        let (mats, mapped) = cc0::material_table(materials, &self.kit_means, &info);
        for row in mats.chunks_exact(cc0::MAT_VEC4) {
            for &id in &row[0][..2] {
                if id >= 0. {
                    ensure!(
                        slots.slot_of[id as usize].is_some(),
                        "kit references missing 4K layer {id}"
                    );
                }
            }
        }
        ensure!(
            mats.iter().flatten().all(|v| v.is_finite()),
            "nonfinite CC0 material data"
        );
        println!("native 4K kit mappings: {mapped}");
        let table = cc0::layer_table_with_residency(&info, &[], Some(&slots));
        renderer.cc0_finish(&ctx.queue, &mats, &table);
        renderer.cc0.publish_material_layer_status(status);
        ensure!(renderer.cc0.is_on(), "CC0 disabled");
        Ok(())
    }
}

struct Readback {
    color: wgpu::Texture,
    ids: wgpu::Texture,
    targets: Targets,
    buffer: wgpu::Buffer,
}

impl Readback {
    fn new(device: &wgpu::Device) -> Self {
        let texture = |format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("street diagnostic"),
                size: wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        Self {
            color: texture(FORMAT),
            ids: texture(IDS_FORMAT),
            targets: Targets::new(device, WIDTH, HEIGHT, FORMAT, 1),
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("street diagnostic readback"),
                size: u64::from(WIDTH * HEIGHT * 12),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }
    }

    fn draw(&self, ctx: &GpuContext, renderer: &Renderer, camera: &Camera) -> Result<Vec<u8>> {
        let color = self.color.create_view(&Default::default());
        let ids = self.ids.create_view(&Default::default());
        for sample in 0..3 {
            renderer.update(&ctx.queue, camera);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            renderer.encode_with_ids(
                &mut encoder,
                &color,
                None,
                &self.targets.depth,
                Some(&ids),
                None,
            );
            if sample == 2 {
                for (texture, offset, bytes) in [
                    (&self.color, 0, 4),
                    (&self.ids, u64::from(WIDTH * HEIGHT * 4), 8),
                ] {
                    encoder.copy_texture_to_buffer(
                        texture.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &self.buffer,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset,
                                bytes_per_row: Some(WIDTH * bytes),
                                rows_per_image: Some(HEIGHT),
                            },
                        },
                        texture.size(),
                    );
                }
            }
            ctx.queue.submit([encoder.finish()]);
        }
        read_mapped(ctx, &self.buffer)
    }
}

fn visibility(objects: &[GpuObject], ids: &[u8], vehicle: bool) -> Result<Value> {
    ensure!(ids.len().is_multiple_of(8), "incomplete object identifiers");
    let mut surface = 0;
    let mut paint = 0;
    let mut ground = 0;
    let mut background = 0;
    let mut prop_pixels = 0;
    let mut vehicle_pixels = 0;
    let mut facade_pixels = 0;
    let mut visible = BTreeSet::new();
    for pixel in ids.chunks_exact(8) {
        let id = u32::from_le_bytes(pixel[..4].try_into()?);
        if id == u32::MAX {
            background += 1;
            continue;
        }
        // agents_draw.wgsl and props_draw.wgsl use their own object IDs.
        if id == 0xffff_fffe && vehicle {
            vehicle_pixels += 1;
            continue;
        }
        if id == 0xffff_fffd {
            prop_pixels += 1;
            continue;
        }
        let object = objects.get(id as usize).context("unknown draw object")?;
        if object.kind == ObjectKind::Kit as u32 {
            facade_pixels += 1;
            visible.insert(id);
            continue;
        }
        let material = u32::from_le_bytes(pixel[4..].try_into()?);
        ensure!(
            material == object.material,
            "material {material} on object {id}, expected {}",
            object.material
        );
        visible.insert(id);
        match object.kind {
            kind if kind == ObjectKind::Street as u32 => surface += 1,
            kind if kind == ObjectKind::StreetPaint as u32 => paint += 1,
            kind if kind == ObjectKind::Terrain as u32 => ground += 1,
            // Horizon shells use a fixed material, unlike the per-vertex Kit palette.
            kind if kind == ObjectKind::Building as u32 => facade_pixels += 1,
            _ => bail!("unexpected object kind {}", object.kind),
        }
    }
    ensure!(surface > 0, "no visible street pixels");
    ensure!(!vehicle || vehicle_pixels > 0, "no visible vehicle pixels");
    let mut result = json!({
        "street_pixels": surface, "paint_and_bank_pixels": paint,
        "terrain_pixels": ground, "background_pixels": background,
        "prop_pixels": prop_pixels, "facade_pixels": facade_pixels,
        "visible_objects": visible.len(),
    });
    if vehicle {
        result["vehicle_pixels"] = json!(vehicle_pixels);
    }
    Ok(result)
}

fn save(path: &Path, objects: &[GpuObject], bytes: &[u8], vehicle: bool) -> Result<Value> {
    ensure!(
        bytes.len() == (WIDTH * HEIGHT * 12) as usize,
        "short GPU readback"
    );
    let (rgba, ids) = bytes.split_at((WIDTH * HEIGHT * 4) as usize);
    let visibility =
        visibility(objects, ids, vehicle).with_context(|| path.display().to_string())?;
    ensure!(
        rgba.chunks_exact(4).any(|pixel| pixel[..3] != rgba[..3]),
        "constant color in {}",
        path.display()
    );
    let mut png = png::Encoder::new(fs::File::create(path)?, WIDTH, HEIGHT);
    png.set_color(png::ColorType::Rgba);
    png.add_text_chunk(
        "Source".into(),
        "OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright".into(),
    )?;
    png.write_header()?.write_image_data(rgba)?;
    Ok(visibility)
}

fn ground(path: &Path) -> Result<eo_street::sandbox::Ground> {
    let bytes = eo_street::sandbox::terrain_bytes(path)?;
    let (model, uv) = eo_assets::glb::cook_glb_with_uv0(&bytes)?;
    ensure!(
        model.primitives == 1 && model.parts.len() == 1,
        "expected a single terrain skirt"
    );
    Ok(eo_street::sandbox::Ground {
        positions: model.positions,
        uv,
        indices: model.indices,
    })
}

fn main() -> Result<()> {
    let options = Options::parse()?;
    println!("{CREDIT}");
    let mut materials = MaterialTable::new();
    let palette = StreetPalette {
        base: if options.street_root.is_some() {
            materials.street()
        } else {
            0
        },
    };
    let mut names = BTreeSet::new();
    let mut patches = Vec::new();
    let art = options
        .sign_art_root
        .clone()
        .or_else(|| {
            options
                .street_root
                .as_ref()
                .map(|root| root.join("external/sign-art"))
                .filter(|p| p.is_dir())
        })
        .or_else(|| eo_props::sign_atlas::art::root().filter(|path| path.is_dir()));
    let mut library = (options.furniture || options.trees)
        .then(|| {
            furniture::Library::new(
                art.as_deref(),
                options.signals,
                options.trees,
                options.cache_dir(),
            )
        })
        .transpose()?;
    let mut vehicle = None;
    street::set_streetscape_look(true);
    for path in &options.paths {
        let name = if path.is_dir() {
            path.as_path()
        } else {
            path.parent().context("patch parent")?
        };
        let folder = name.to_path_buf();
        let mut context = None;
        let contract = options.signals.then(|| name.join("contract.json"));
        let trees = options.trees.then(|| name.to_path_buf());
        let name = name
            .file_name()
            .context("patch name")?
            .to_string_lossy()
            .into_owned();
        ensure!(names.insert(name.clone()), "duplicate patch name {name}");
        let mut geometry = Geometry::default();
        let mut cameras = Vec::new();
        let mut signs = None;
        let mut origin = None;
        let mut inspect = |file: &Path, patch: &Patch, key, mesh: &eo_street::TileMesh| {
            if cameras.is_empty() {
                origin = Some(patch.origin);
                if options.ground && options.horizon {
                    context = eo_street::sandbox::Horizon::load(&folder, patch.origin)?
                        .map(|h| (h, patch.origin));
                }
                if options.play {
                    geometry.walk = Some(foot::Scene::new(
                        patch,
                        if file.is_dir() {
                            file
                        } else {
                            file.parent().context("patch parent")?
                        },
                        options.furniture,
                        options.signals,
                        options.trees,
                    )?);
                }
                if options.facades {
                    facades::add(&mut geometry, &mut materials, patch)?;
                }
                if options.furniture {
                    wheel_stops::add(&mut geometry, &patch.furniture, patch.origin, palette)?;
                }
                if let Some(library) = &mut library {
                    signs = Some(furniture::Signs::collect(
                        patch,
                        library,
                        contract.as_deref(),
                        options.furniture,
                        trees.as_deref(),
                    )?);
                }
                for &index in &options.frames {
                    cameras.push((index, camera(patch, index)?));
                }
            }
            geometry.add(key, mesh, palette)
        };
        if options.ground && options.play && std::env::var_os("EO_STREET_NO_ROAD_CACHE").is_none() {
            eo_street::sandbox::run_playback_cached(
                path.clone(), options.cache_dir(), ground, &mut inspect,
            )?;
        } else if options.ground {
            eo_street::sandbox::run_with_ground(vec![path.clone()], ground, &mut inspect)?;
        } else {
            eo_street::sandbox::run(vec![path.clone()], &mut inspect)?;
        }
        geometry.protect_public_walk();
        ensure!(
            geometry
                .objects
                .iter()
                .any(|o| o.kind == ObjectKind::Street as u32),
            "{name} has no street geometry"
        );
        let ground = geometry
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Terrain as u32)
            .map(|o| o.index_count / 3)
            .sum::<u32>();
        ensure!(!options.ground || ground > 0, "missing terrain for {name}");
        if let Some((sky, origin)) = context {
            horizon::add(&mut geometry, &sky, origin, palette, options.facades)?;
            if options.trees {
                signs.as_mut().context("missing canopy feed")?.add_canopy(
                    library.as_mut().context("missing tree library")?,
                    origin,
                    &sky.trees,
                    &sky.hillside,
                )?;
            }
        }
        println!(
            "{name} {} vertices {} triangles {ground} terrain triangles {} cameras",
            geometry.vertices.len(),
            geometry.indices.len() / 3,
            cameras.len()
        );
        println!(
            "{name} sidewalk triangles by native material {:?}",
            geometry.sidewalk_materials
        );
        if let Some(path) = &options.vehicle {
            let check = vehicle::Check::load(
                path,
                options
                    .street_root
                    .as_deref()
                    .context("vehicle asset root")?,
                options.cache_dir(),
                origin.context("missing patch origin")?,
                &geometry,
            )?;
            if !options.play {
                cameras = check.capture_frames(&options.frames, options.explicit_frames)?;
            }
            vehicle = Some(check);
        }
        patches.push((name, geometry, cameras, signs));
    }
    if let Some(library) = &mut library {
        library.finish()?;
    }
    let mut usage = UsedMaterials::default();
    for (_, geometry, _, _) in &patches {
        usage.inspect(geometry, &materials)?;
    }
    if options.facades {
        usage.compact_kit(&mut materials)?;
    }
    let mut scans = Scans::plan(&options, usage)?;
    if options.check_only {
        return Ok(());
    }
    fs::create_dir_all(&options.out)?;
    let kit = if options.facades {
        let kit = eo_assets::kit::KitLibrary::load()?;
        let maps = eo_assets::kit::bake_all(
            &kit,
            &materials.layers,
            eo_assets::kit::HIGH_RES,
            Some(options.cache_dir()),
        )?;
        Some(eo_render::KitUpload::build(&maps))
    } else {
        None
    };
    scans.load(&options, kit.as_ref())?;
    let mut features = look::ShaderFeatures::NONE;
    features.street_pbr = scans.maps.is_some();
    features.street = look::STREETSCAPE_LOOK | look::REAL_PAVING;
    if vehicle.is_some() {
        features.car_materials = true;
        features.car_reflections = true;
        features.physical_materials = true;
        features.pbr = eo_render::brdf::PbrFeatures(eo_render::brdf::PbrFeatures::GLTF);
    }
    look::set_shader_features(features);
    if options.signals {
        // The native channel path handles additional model slots for the
        // four-section head, arrow and countdown. The optional photometric
        // vertex path only recognizes the stock three-lens and ped IDs.
        eo_render::props::set_signal_light(false);
    }
    if options.play {
        let (name, geometry, cameras, signs) = patches.pop().context("No walk")?;
        return replay::play(replay::Walk {
            name,
            geometry,
            cameras,
            signs,
            library,
            kit,
            vehicle,
            scans,
            materials,
        });
    }
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    let readback = Readback::new(&ctx.device);
    for (name, geometry, cameras, signs) in patches {
        let out = options.out.join(&name);
        fs::create_dir_all(&out)?;
        let mut renderer = geometry.renderer(&ctx, &materials, FORMAT, true)?;
        if options.play_look {
            replay::guide_light(&renderer);
        }
        if let Some(kit) = &kit {
            renderer.upload_kit(&ctx.queue, kit)?;
        }
        if let (Some(signs), Some(library)) = (&signs, &library) {
            signs.attach(&ctx, &renderer, library)?;
        }
        if let Some(check) = &vehicle {
            check.attach(&ctx, &mut renderer)?;
        }
        scans.bind(&ctx, &renderer, &materials)?;
        let mut frames = Vec::new();
        for (index, cam) in cameras {
            let filename = format!("frame_{index:04}.png");
            if let Some(check) = &vehicle
                && check.motion_length().is_some()
            {
                check.upload(&ctx, &renderer, (index != check.frame).then_some(index))?;
            }
            let signal_frame = vehicle.as_ref().map_or(index, |check| check.frame);
            let aspects = if let (Some(signs), Some(library)) = (&signs, &library) {
                signs.update(&ctx, &renderer, library, signal_frame)?
            } else {
                Value::Null
            };
            let bytes = readback.draw(&ctx, &renderer, &cam)?;
            let visibility = save(
                &out.join(&filename),
                &geometry.objects,
                &bytes,
                vehicle.is_some(),
            )?;
            println!("{name} {filename} {visibility}");
            frames.push(json!({
                "frame": index, "filename": filename, "signals": aspects,
                "eye_game_xyz": cam.eye.to_array(), "forward_game_xyz": cam.forward().to_array(),
                "fov_y_deg": cam.fov_y_deg, "visibility": visibility,
            }));
        }
        let mut report = json!({
            "source": CREDIT,
            "scene": "Street, StreetPaint and Terrain",
            "signs": signs.as_ref().map(furniture::Signs::report),
            "facades": options.facades,
            "terrain_source": options.ground.then_some("terrain_skirt.glb"),
            "renderer": "eo-render Renderer::from_init + encode_with_ids",
            "backend": format!("{:?}", ctx.info.backend), "adapter": ctx.info.name,
            "width": WIDTH, "height": HEIGHT, "hour": renderer.look.time_of_day(),
            "day_of_year": eo_look::sun::day_of_year(), "play_look": options.play_look,
            "street_material": if scans.maps.is_some() { "street-surface" } else { "vertex-colour fallback" },
            "street_scan_px": scans.maps.as_ref().map(|maps| maps.res),
            "cc0_4k": scans.layers.iter().map(|(_, set)| set.id).collect::<Vec<_>>(),
            "kit_base_px": kit.as_ref().map(|kit|kit.res),
            "kit_base_layers": materials.layers.len(),
            "tiles": geometry.groups.len(),
            "sidewalk_triangles_by_material": geometry.sidewalk_materials,
            "triangles": geometry.indices.len() / 3, "sideband_vertices": geometry.semantics.len(),
            "frames": frames,
        });
        if let Some(check) = &vehicle {
            report["vehicle_check"] = check.report.clone();
        }
        fs::write(
            out.join("nativeframe.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod scan_tests {
    use super::*;

    #[test]
    fn horizon_building_readback_preserves_material_and_object_ownership() -> Result<()> {
        let mut objects = [ObjectKind::Street, ObjectKind::Building, ObjectKind::Kit]
            .map(|kind| GpuObject::new(kind, [0.; 3], [1.; 3], 0, 3, 0));
        objects[0].material = 4;
        objects[2].material = 9;
        let pixels = [
            [0u32, 4],
            [1, objects[1].material],
            [1, objects[1].material],
            [2, objects[2].material + 2],
            [u32::MAX, u32::MAX],
        ];
        let ids = bytemuck::cast_slice(&pixels);
        let result = visibility(&objects, ids, false)?;
        assert_eq!(result["facade_pixels"], 3);
        assert_eq!(result["street_pixels"], 1);
        assert_eq!(result["background_pixels"], 1);
        assert_eq!(result["visible_objects"], 3);

        let mut mismatch = pixels;
        mismatch[1][1] += 1;
        assert!(visibility(&objects, bytemuck::cast_slice(&mismatch), false).is_err());
        assert!(visibility(&objects, &ids[8..], false).is_err());
        assert!(visibility(&objects[..1], ids, false).is_err());
        objects[1].kind = 99;
        assert!(visibility(&objects, ids, false).is_err());
        Ok(())
    }

    #[test]
    fn vehicle_readback_requires_visible_agents_and_distinguishes_props() -> Result<()> {
        let objects = [GpuObject::new(
            ObjectKind::Street,
            [0.; 3],
            [1.; 3],
            0,
            3,
            0,
        )];
        let normal = [0u32, objects[0].material, 0xffff_fffd, 4, u32::MAX, 0];
        let ids = bytemuck::cast_slice(&normal);
        assert!(visibility(&objects, ids, true).is_err());
        assert!(
            visibility(&objects, ids, false)?
                .get("vehicle_pixels")
                .is_none()
        );
        let proof = [normal.as_slice(), &[0xffff_fffe, 11, 0xffff_fffe, 12]].concat();
        let ids = bytemuck::cast_slice(&proof);
        let result = visibility(&objects, ids, true)?;
        assert_eq!(result["vehicle_pixels"], 2);
        assert_eq!(result["prop_pixels"], 1);
        assert_eq!(result["street_pixels"], 1);
        assert!(visibility(&objects, ids, false).is_err());
        Ok(())
    }

    #[test]
    fn vehicle_proof_requires_explicit_single_patch_and_asset_root() -> Result<()> {
        let args = ["--out", "frames", "--vehicle-check", "check.json", "patch"];
        assert!(Options::parse_args(args.into_iter().map(str::to_owned)).is_err());
        let args = [
            "--out",
            "frames",
            "--street-root",
            "repo",
            "--vehicle-check",
            "check.json",
            "patch",
            "another",
        ];
        assert!(Options::parse_args(args.into_iter().map(str::to_owned)).is_err());
        let args = [
            "--out",
            "frames",
            "--street-root",
            "repo",
            "--vehicle-check",
            "check.json",
            "patch",
        ];
        let options = Options::parse_args(args.into_iter().map(str::to_owned))?;
        assert_eq!(options.vehicle.as_deref(), Some(Path::new("check.json")));
        Ok(())
    }

    #[test]
    fn cache_directory_is_independent_of_capture_output() -> Result<()> {
        let args = [
            "--out",
            "frames",
            "--cache",
            "shared",
            "--play-look",
            "patch",
        ];
        let capture = Options::parse_args(args.into_iter().map(str::to_owned))?;
        assert_eq!(capture.out, Path::new("frames"));
        assert_eq!(capture.cache_dir(), Path::new("shared"));
        assert!(capture.play_look && !capture.play);
        let args = ["--out", "local", "--play", "patch"];
        let play = Options::parse_args(args.into_iter().map(str::to_owned))?;
        assert_eq!(play.cache_dir(), Path::new("local"));
        assert_eq!(play.frames.len(), 1800);
        Ok(())
    }
    #[test]
    fn selected_facade_keeps_its_source_and_scan() -> Result<()> {
        let library = eo_assets::kit::KitLibrary::load()?;
        let mut materials = MaterialTable::new();
        let (base, names) = materials.register_kit_palette(&library);
        let finish = names
            .iter()
            .position(|n| n == "painted-clapboard")
            .context("missing clapboard")?;
        let vertex = Vertex {
            pos: [0.; 3],
            normal: 0,
            color: (finish as u32) << 24,
        };
        let mut geometry = Geometry::default();
        geometry.vertices.push(vertex);
        geometry.indices.extend([0, 0, 0]);
        let mut object = GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], 0, 3, 0);
        object.material = base;
        geometry.objects.push(object);
        let mut usage = UsedMaterials::default();
        usage.inspect(&geometry, &materials)?;
        assert!(usage.scans.contains("WoodSiding009") && usage.scans.contains("Planks010"));
        let id = base as usize + finish;
        let original = materials.layers[materials.gpu[id].layer as usize].clone();
        usage.compact_kit(&mut materials)?;
        assert_eq!(materials.layers, [original]);
        assert_eq!(materials.gpu[id].layer, 0);
        let info = vec![
            cc0::LayerInfo {
                mean_rgb: [0.4; 3],
                mean_rough: 0.75,
                mean_ao: 0.9,
                mean_height: 0.5,
                size_m: [1.; 2]
            };
            cc0::material_layers()
        ];
        let (rows, count) = cc0::material_table(&materials, &[[0.5; 3]], &info);
        assert_eq!(count, 1);
        assert_eq!(
            rows[id * cc0::MAT_VEC4][0],
            cc0::layer_of("WoodSiding009").unwrap() as f32
        );
        assert_eq!(
            rows[id * cc0::MAT_VEC4][1],
            cc0::layer_of("Planks010").unwrap() as f32
        );
        Ok(())
    }
    #[test]
    fn registered_and_packed_surfaces_keep_distinct_scans() -> Result<()> {
        use eo_street::special_paving::{CurbMaterial, PavingMaterial, pack_material_id};
        let mut geometry = Geometry::default();
        let scan = assets::MATERIAL_SETS
            .iter()
            .position(|m| m.id == "Planks010")
            .unwrap() as u8;
        for class in [street::class::SURVEY_SCAN + scan, street::class::KERB_TOP] {
            geometry.vertices.push(Vertex {
                pos: [0.; 3],
                normal: 0,
                color: (class as u32) << 24,
            });
            geometry.semantics.push(StreetVertexSemantics {
                material_id: pack_material_id(
                    PavingMaterial::BrickRunningBond,
                    CurbMaterial::GraniteCurb,
                ),
                ..Default::default()
            });
        }
        geometry.indices.extend([0, 1, 1]);
        geometry.objects.push(GpuObject::new(
            ObjectKind::Street,
            [0.; 3],
            [1.; 3],
            0,
            3,
            0,
        ));
        let mut usage = UsedMaterials::default();
        usage.inspect(&geometry, &MaterialTable::new())?;
        assert_eq!(
            usage.scans,
            BTreeSet::from(["Planks010", "granite_wall", "red_bricks_04"])
        );
        Ok(())
    }
}
