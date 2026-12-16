//! Content-addressed preview-only meshes and maps. No writes to the asset
//! store, production caches, material arrays, or the original object buffers.
use super::*;
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

pub struct ModelInput {
    pub glb: Option<Arc<Vec<u8>>>,
    pub maps: [Option<Arc<Vec<u8>>>; 3],
    pub position: [f32; 3],
    pub yaw: f32,
    pub scale: f32,
}

pub(super) fn layout(d: &wgpu::Device) -> BindGroupLayout {
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(80),
        },
        count: None,
    }];
    for binding in 1..=4 {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            count: None,
            ty: if binding == 4 {
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
            } else {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            },
        });
    }
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("preview material"),
        entries: &entries,
    })
}

pub(super) fn pipelines(c: &Compiler) -> Result<[Pipe; 2]> {
    let src = super::fixed_layout(|| {
        // Use the same fixed-layout, raster lighting variant as compact agents.
        let mut src = look::with_shader_features(look::ShaderFeatures::NONE, || {
            look::city_shader_source_variant_probes(
                crate::ambient::ShaderLevels::Plane,
                look::ShadowLevels::Near,
                false,
            )
        });
        src.push('\n');
        src.push_str(&super::model_source());
        src
    })?;
    let attrs = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4];
    let buffers = [wgpu::VertexBufferLayout {
        array_stride: 48,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &attrs,
    }];
    let make = |blend| {
        c.pipeline(
            "model",
            &src,
            &[&c.city[0], &c.city[1], &c.material],
            "preview_vs",
            "preview_fs",
            &buffers,
            blend,
        )
    };
    Ok([make(false)?, make(true)?])
}

pub(super) struct Assets {
    pub queue: wgpu::Queue,
    geometry: HashMap<Key, Weak<Geometry>>,
    textures: HashMap<(bool, Key), Weak<Image>>,
    sampler: Option<wgpu::Sampler>,
}

struct Image {
    view: TextureView,
    bytes: usize,
}
struct Geometry {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    parts: Vec<Part>,
}
struct Part {
    range: std::ops::Range<u32>,
    base: [f32; 4],
    properties: [f32; 4],
    emission: [f32; 4],
    blend: bool,
    maps: [Option<Arc<Image>>; 3],
}
pub(super) struct Model {
    mesh: Arc<Geometry>,
    bindings: Vec<wgpu::BindGroup>,
    bound: Vec<Arc<Image>>,
    transform: [f32; 5],
}

/// Logical buffer and bound texel sizes, excluding backend padding, uniforms
/// and unbound material overrides. Shared inputs only count once per set.
#[derive(Default, Clone, Debug)]
pub struct Inventory {
    pub vertices: u64,
    pub triangles: u64,
    pub draws: u64,
    pub blended_draws: u64,
    pub masked_draws: u64,
    pub geometry_bytes: u64,
    pub textures: usize,
    pub texture_bytes: usize,
}

impl Version {
    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    pub fn inventory(&self, indices: &[usize]) -> Result<Inventory> {
        let mut out = Inventory::default();
        let mut meshes = std::collections::HashSet::new();
        let mut images = std::collections::HashSet::new();
        for &i in indices {
            let m = self
                .models
                .get(i)
                .context("model index outside watched models")?;
            let g = &m.mesh;
            out.triangles += m.triangles();
            out.vertices += g.vertices.size() / 48;
            out.draws += g.parts.len() as u64;
            out.blended_draws += g.parts.iter().filter(|p| p.blend).count() as u64;
            out.masked_draws += g.parts.iter().filter(|p| p.properties[3] > 0.).count() as u64;
            if meshes.insert(Arc::as_ptr(g)) {
                out.geometry_bytes += g.vertices.size() + g.indices.size();
            }
            for img in &m.bound {
                if images.insert(Arc::as_ptr(img)) {
                    out.textures += 1;
                    out.texture_bytes += img.bytes;
                }
            }
        }
        Ok(out)
    }

    pub fn transform(&self, i: usize) -> Option<[f32; 5]> {
        self.models.get(i).map(|m| m.transform)
    }
}

impl Model {
    pub fn triangles(&self) -> u64 {
        self.mesh.indices.size() / 12
    }
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, blend: bool) {
        pass.set_vertex_buffer(0, self.mesh.vertices.slice(..));
        pass.set_index_buffer(self.mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (part, bg) in self.mesh.parts.iter().zip(&self.bindings) {
            if part.blend == blend {
                pass.set_bind_group(2, bg, &[]);
                pass.draw_indexed(part.range.clone(), 0, 0..1);
            }
        }
    }
}

fn decode(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.starts_with(&[255, 216]) {
        let (w, h, rgb) = eo_assets::jpeg::decode_rgb_limited(bytes, 4096)?;
        let rgba = rgb
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect();
        return Ok((w as u32, h as u32, rgba));
    }
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .context("expected PNG or baseline JPEG")?;
    let (w, h) = (reader.info().width, reader.info().height);
    ensure!(w <= 4096 && h <= 4096, "map exceeds 4096 pixels per edge");
    let mut pixels = vec![0; reader.output_buffer_size().context("map too large")?];
    let f = reader.next_frame(&mut pixels)?;
    ensure!(
        f.width == w && f.height == h && f.bit_depth == png::BitDepth::Eight,
        "unsupported image frame"
    );
    let channels = f.color_type.samples();
    let data = pixels[..f.buffer_size()]
        .chunks_exact(channels)
        .flat_map(|p| match p {
            [y] => [*y, *y, *y, 255],
            [y, a] => [*y, *y, *y, *a],
            [r, g, b] => [*r, *g, *b, 255],
            [r, g, b, a] => [*r, *g, *b, *a],
            _ => unreachable!(),
        })
        .collect();
    Ok((w, h, data))
}

impl Assets {
    pub(super) fn new(queue: wgpu::Queue) -> Self {
        Self {
            queue,
            geometry: HashMap::new(),
            textures: HashMap::new(),
            sampler: None,
        }
    }
    pub(super) fn prune(&mut self) {
        self.geometry.retain(|_, v| v.strong_count() > 0);
        self.textures.retain(|_, v| v.strong_count() > 0);
    }

    fn reserve(&self, n: usize) -> Result<()> {
        let maps: usize = self
            .textures
            .values()
            .filter_map(Weak::upgrade)
            .map(|i| i.bytes)
            .sum();
        let meshes: usize = self
            .geometry
            .values()
            .filter_map(Weak::upgrade)
            .map(|g| (g.vertices.size() + g.indices.size()) as usize)
            .sum();
        ensure!(
            maps + meshes + n <= 1024 * 1024 * 1024,
            "shared 1 GiB preview asset budget reached, unwatch unused previews"
        );
        Ok(())
    }

    fn image(
        &mut self,
        d: &wgpu::Device,
        bytes: Option<&[u8]>,
        slot: usize,
        rebuilt: &mut Vec<&'static str>,
    ) -> Result<Arc<Image>> {
        let default = if slot == 1 {
            [128u8, 128, 255, 255]
        } else {
            [255; 4]
        };
        let key = (slot == 0, Sha256::digest(bytes.unwrap_or(&default)).into());
        if let Some(t) = self.textures.get(&key).and_then(Weak::upgrade) {
            return Ok(t);
        }
        let (width, height, rgba) = match bytes {
            Some(b) => {
                rebuilt.push(["albedo", "normal", "orm"][slot]);
                decode(b)?
            }
            None => (1, 1, default.to_vec()),
        };
        self.reserve(rgba.len())?;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview map"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if slot == 0 {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            texture.as_image_copy(),
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let image = Arc::new(Image {
            view: texture.create_view(&Default::default()),
            bytes: rgba.len(),
        });
        self.textures.insert(key, Arc::downgrade(&image));
        Ok(image)
    }

    pub(super) fn upload(
        &mut self,
        d: &wgpu::Device,
        layout: &BindGroupLayout,
        input: &ModelInput,
        rebuilt: &mut Vec<&'static str>,
    ) -> Result<Model> {
        let key: Key =
            Sha256::digest(input.glb.as_deref().map(Vec::as_slice).unwrap_or_default()).into();
        let mesh = if let Some(g) = self.geometry.get(&key).and_then(Weak::upgrade) {
            g
        } else {
            let mesh = Arc::new(self.mesh(d, input.glb.as_deref().map(Vec::as_slice), rebuilt)?);
            self.geometry.insert(key, Arc::downgrade(&mesh));
            rebuilt.push("geometry");
            mesh
        };
        let mut map =
            |i: usize| self.image(d, input.maps[i].as_deref().map(Vec::as_slice), i, rebuilt);
        let maps = [map(0)?, map(1)?, map(2)?];
        let sampler = self.sampler.get_or_insert_with(|| {
            d.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("preview sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                min_filter: wgpu::FilterMode::Linear,
                mag_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        });
        let mut bindings = vec![];
        let mut bound = HashMap::new();
        let [x, y, z] = input.position;
        let (s, c) = input.yaw.to_radians().sin_cos();
        for part in &mesh.parts {
            let mut base = part.base;
            if input.maps[0].is_some() {
                base[..3].fill(1.0);
            }
            let mut properties = part.properties;
            if input.maps[2].is_some() {
                properties[0] = 1.;
                properties[1] = 1.;
            }
            let data = [
                [x, y, z, input.scale],
                [c, s, part.blend as u8 as f32, 0.],
                base,
                properties,
                part.emission,
            ];
            let params = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("preview transform"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            }];
            for i in 0..3 {
                let map = if input.maps[i].is_some() {
                    &maps[i]
                } else {
                    part.maps[i].as_ref().unwrap_or(&maps[i])
                };
                bound.entry(Arc::as_ptr(map)).or_insert_with(|| map.clone());
                entries.push(wgpu::BindGroupEntry {
                    binding: i as u32 + 1,
                    resource: wgpu::BindingResource::TextureView(&map.view),
                });
            }
            entries.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
            bindings.push(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("preview primitive"),
                layout,
                entries: &entries,
            }));
        }
        Ok(Model {
            mesh,
            bindings,
            bound: bound.into_values().collect(),
            transform: [x, y, z, input.yaw, input.scale],
        })
    }

    fn mesh(
        &mut self,
        d: &wgpu::Device,
        bytes: Option<&[u8]>,
        rebuilt: &mut Vec<&'static str>,
    ) -> Result<Geometry> {
        let mut vertices: Vec<[f32; 12]> = Vec::new();
        let mut indices = vec![];
        let mut parts = vec![];
        if let Some(bytes) = bytes {
            let glb = gltf::Gltf::from_slice(bytes).context("invalid GLB")?;
            let bin = glb
                .blob
                .as_deref()
                .context("GLB requires embedded binary data")?;
            ensure!(
                glb.buffers().count() == 1
                    && glb
                        .buffers()
                        .all(|b| matches!(b.source(), gltf::buffer::Source::Bin)),
                "external buffers are unsupported"
            );
            let scene = glb
                .default_scene()
                .or_else(|| glb.scenes().next())
                .context("GLB has no scene")?;
            let mut stack: Vec<_> = scene
                .nodes()
                .map(|node| (node, Mat4::IDENTITY, 0))
                .collect();
            let mut visits = 0;
            while let Some((node, parent, depth)) = stack.pop() {
                visits += 1;
                ensure!(
                    visits <= 8192 && depth < 64,
                    "too many GLB nodes or cyclic hierarchy"
                );
                ensure!(node.skin().is_none(), "preview requires a static mesh");
                let matrix = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
                let normals = matrix.inverse().transpose();
                ensure!(normals.is_finite(), "invalid node transform");
                stack.extend(node.children().map(|c| (c, matrix, depth + 1)));
                let Some(mesh) = node.mesh() else { continue };
                for p in mesh.primitives() {
                    ensure!(
                        parts.len() < 1024 && p.mode() == gltf::mesh::Mode::Triangles,
                        "expected up to 1024 triangle primitives"
                    );
                    let reader = p.reader(|_| Some(bin));
                    let positions = reader.read_positions().context("missing positions")?;
                    ensure!(
                        positions.len() > 0 && positions.len() <= 1_500_000 - vertices.len(),
                        "preview exceeds vertex budget"
                    );
                    let mut ns = reader.read_normals().context("missing NORMAL")?;
                    let mut uv = reader.read_tex_coords(0).map(|uv| uv.into_f32());
                    let mut colors = reader.read_colors(0).map(|cs| cs.into_rgba_f32());
                    let first = vertices.len() as u32;
                    for point in positions {
                        let [x, y, z] = matrix.transform_point3(Vec3::from(point)).to_array();
                        let [nx, ny, nz] = normals
                            .transform_vector3(ns.next().context("short NORMAL")?.into())
                            .try_normalize()
                            .context("zero normal")?
                            .to_array();
                        let [u, v] = match &mut uv {
                            Some(it) => it.next().context("short UV")?,
                            None => [0., 0.],
                        };
                        let [r, g, b, a] = match &mut colors {
                            Some(it) => it.next().context("short vertex color")?,
                            None => [1.; 4],
                        };
                        let vertex = [x, y, z, nx, ny, nz, u, v, r, g, b, a];
                        ensure!(
                            vertex.iter().all(|n| n.is_finite()),
                            "non-finite GLB vertex"
                        );
                        vertices.push(vertex);
                    }
                    let count = vertices.len() as u32 - first;
                    let start = indices.len() as u32;
                    if let Some(list) = reader.read_indices() {
                        for i in list.into_u32() {
                            ensure!(
                                i < count && indices.len() < 6_000_000,
                                "invalid or oversized index buffer"
                            );
                            indices.push(first + i);
                        }
                    } else {
                        indices.extend(first..first + count);
                    }
                    let end = indices.len() as u32;
                    ensure!(
                        end > start && (end - start) % 3 == 0,
                        "incomplete triangle list"
                    );
                    let mat = p.material();
                    let pbr = mat.pbr_metallic_roughness();
                    let mut maps = std::array::from_fn(|_| None);
                    let normal = mat.normal_texture();
                    let channels = [
                        pbr.base_color_texture().map(|i| i.texture()),
                        normal.as_ref().map(|i| i.texture()),
                        pbr.metallic_roughness_texture().map(|i| i.texture()),
                    ];
                    for (i, tex) in channels.into_iter().enumerate() {
                        if let Some(tex) = tex {
                            ensure!(uv.is_some(), "texture requires TEXCOORD_0");
                            let gltf::image::Source::View { view, .. } = tex.source().source()
                            else {
                                bail!("use embedded GLB images or explicit PNG/JPEG overrides")
                            };
                            let data = bin
                                .get(view.offset()..view.offset() + view.length())
                                .context("image outside GLB")?;
                            maps[i] = Some(self.image(d, Some(data), i, rebuilt)?);
                        }
                    }
                    let [r, g, b] = mat.emissive_factor();
                    let blend = mat.alpha_mode() == gltf::material::AlphaMode::Blend;
                    let glass = blend
                        || mat
                            .name()
                            .unwrap_or_default()
                            .to_lowercase()
                            .contains("glass");
                    let cutoff = if mat.alpha_mode() == gltf::material::AlphaMode::Mask {
                        mat.alpha_cutoff().unwrap_or(0.5)
                    } else {
                        0.
                    };
                    parts.push(Part {
                        range: start..end,
                        base: pbr.base_color_factor(),
                        properties: [
                            pbr.roughness_factor(),
                            pbr.metallic_factor(),
                            normal.map_or(1., |n| n.scale()),
                            cutoff,
                        ],
                        emission: [r, g, b, glass as u8 as f32],
                        blend,
                        maps,
                    });
                }
            }
        } else {
            // A two-sided inspection card for standalone texture edits.
            for (u, v) in [(0., 0.), (1., 0.), (1., 1.), (0., 1.)] {
                vertices.push([u - 0.5, 0.5 - v, 0., 0., 0., 1., u, v, 1., 1., 1., 1.]);
            }
            indices.extend([0, 2, 1, 0, 3, 2]);
            parts.push(Part {
                range: 0..6,
                base: [1.; 4],
                properties: [0.8, 0., 1., 0.],
                emission: [0.; 4],
                blend: false,
                maps: [None, None, None],
            });
        }
        ensure!(!parts.is_empty(), "GLB contains no drawable triangles");
        self.reserve(vertices.len() * 48 + indices.len() * 4)?;
        let buffer = |contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("preview geometry"),
                contents,
                usage,
            })
        };
        Ok(Geometry {
            vertices: buffer(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
            indices: buffer(bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            parts,
        })
    }
}
