//! Offscreen diagnostic using the normal kit tile cook and wgpu draw.
//! cargo run --release -p eo-render --example pcg_buildings -- --city-pcg
//! Use --no-city-pcg for the original SF planner. --berlin FILE also reads
//! the bounded OSM API JSON extract described in native/README.md.
//! © OpenStreetMap contributors https://www.openstreetmap.org/copyright

use eo_assets::kit::{self, KitLibrary};
use eo_data::{
    geo, lidar_buildings,
    osm_buildings::{self, Footprint},
};
use eo_kit::{
    city::KitCity,
    pcg,
    pipeline::{self, KitWorld},
    street::{OcclusionIndex, StreetIndex},
};
use eo_render::{
    GpuContext, GpuOptions, IDS_FORMAT, KitUpload, Renderer, RendererInit, Targets,
    authored::MaterialTable,
    camera::Camera,
    kit::{CookContext, KitSet, KitTile, Pack, cook_tile},
    read_mapped,
    scene::{GpuObject, ObjectKind},
    wgpu,
};
use glam::Vec3;
use std::{collections::HashSet, path::Path, sync::Arc, time::Instant};

const W: u32 = 1024;
const H: u32 = 768;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const KEYS: [&str; 3] = ["261416417", "268137823", "268147199"];

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let enabled =
        args.iter().any(|s| s == "--city-pcg") && !args.iter().any(|s| s == "--no-city-pcg");
    let out = Path::new("target/pcg-frames");
    std::fs::create_dir_all(out).unwrap();
    let paths = eo_data::DataPaths::discover().unwrap();
    let grid = eo_data::ElevationGrid::load(&paths).unwrap();
    let (city, mut kc) = KitCity::load(&paths.repo_root).unwrap();
    let lib = KitLibrary::load().unwrap();
    let mut materials = MaterialTable::new();
    let mut set = KitSet::prepare(&city, &grid, &HashSet::new(), 0, &mut materials, &lib);
    let placement = eo_assets::placement::PlacementConstants::load().unwrap();
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
    let cache = eo_assets::default_cache_dir();
    let maps = kit::bake_all(&lib, &materials.layers, kit::HIGH_RES, Some(&cache)).unwrap();
    let upload = KitUpload::build(&maps);
    drop(maps);
    let mode = if enabled { "pcg" } else { "original" };
    eo_data::roof_colours::install(&paths.repo_root);
    if enabled {
        lidar_buildings::install(&paths.repo_root, Some(&cache));
    }
    println!("© OpenStreetMap contributors https://www.openstreetmap.org/copyright");
    let mut indices = vec![];
    let mut poses = vec![];
    for key in KEYS {
        let i = city.buildings.iter().position(|b| b.id == key).unwrap();
        assert!(!kc.excluded.contains(&i));
        let b = &city.buildings[i];
        let baseline =
            pipeline::plan_building(&kc.records[i], &kc.world, i as u32, set.base_y[i] as f64)
                .unwrap();
        let polygon: Vec<_> = baseline
            .frame
            .polygon
            .iter()
            .map(|p| glam::DVec2::new(p.x, p.z))
            .collect();
        set.base_y[i] = eo_assets::placement::front_ground(
            &polygon,
            baseline.frame.front_edge_index,
            &placement.front_grade,
            &|x, z| grid.sample(x, z),
        )
        .unwrap() as f32;
        poses.push((baseline.frame, b.height as f64));
        let f = Footprint::from_city(b).unwrap();
        let (low, high) = f
            .outer
            .iter()
            .map(|[x, z]| grid.ground(*x, *z))
            .fold((f64::MAX, f64::MIN), |(a, b), h| (a.min(h), b.max(h)));
        println!(
            "SF {key} source={:.2} ground={low:.3}..{high:.3} ring={}",
            b.height,
            f.outer.len()
        );
        if enabled {
            kc.records[i] = pcg::record(
                f,
                pcg::SAN_FRANCISCO,
                Some(&kc.records[i]),
                lidar_buildings::get(key),
            )
            .unwrap();
        }
        indices.push(i as u32);
    }
    let proof = Proof {
        out,
        ctx: &ctx,
        materials: &materials,
        upload: &upload,
    };
    let mut set = proof.run(kc, set, indices, mode, &poses);
    if enabled && let Some(file) = args.windows(2).find(|a| a[0] == "--berlin").map(|a| &a[1]) {
        // Project only the offline fixture. Live cells supply their own basis.
        let o = geo::ecef(52.52, 13.4055, 0.);
        let [east, north, _] = geo::enu_basis(52.52, 13.4055);
        let features = osm_buildings::read(&std::fs::read(file).unwrap(), |lat, lon| {
            let v = geo::ecef(lat, lon, 0.);
            let dot = |d: [f64; 3]| (0..3).map(|i| (v[i] - o[i]) * d[i]).sum::<f64>();
            [dot(east), -dot(north)]
        })
        .unwrap();
        assert_eq!(features.len(), 3);
        assert!(
            features
                .iter()
                .all(|b| b.parent.as_ref().is_some_and(|(_, k)| *k == 23853131))
        );
        let records: Vec<_> = features
            .into_iter()
            .map(|f| pcg::record(f, pcg::BERLIN, None, None).unwrap())
            .collect();
        let world = KitWorld {
            streets: StreetIndex::build([]),
            occlusion: OcclusionIndex::build(
                records
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i as u32, r.polygon.clone(), r.height)),
            ),
        };
        let indices = (0..records.len() as u32).collect();
        set.base_y = vec![0.; records.len()];
        set.building_group = vec![u32::MAX; records.len()];
        set.groups.clear();
        proof.run(
            KitCity {
                world,
                records,
                excluded: HashSet::new(),
                build_ms: 0.,
            },
            set,
            indices,
            "berlin",
            &[],
        );
    }
}

struct Proof<'a> {
    out: &'a Path,
    ctx: &'a GpuContext,
    materials: &'a MaterialTable,
    upload: &'a KitUpload,
}

impl Proof<'_> {
    fn run(
        &self,
        kc: KitCity,
        mut set: KitSet,
        indices: Vec<u32>,
        mode: &str,
        poses: &[(eo_kit::frame::Frame, f64)],
    ) -> KitSet {
        let mut cameras = vec![];
        for &i in &indices {
            let r = &kc.records[i as usize];
            let base = set.base_y[i as usize] as f64;
            let plan =
                || pipeline::plan_building(r, &kc.world, i, base).expect("eligible building");
            let t = Instant::now();
            let p = plan();
            let (frame, height) = poses
                .get(cameras.len())
                .map_or((&p.frame, r.height), |(f, h)| (f, *h));
            let front = &frame.edges[frame.front_edge_index];
            let target = Vec3::new(
                frame.centroid.x as f32,
                (base + height * 0.48) as f32,
                frame.centroid.z as f32,
            );
            let normal = Vec3::new(front.n.x as f32, 0., front.n.z as f32);
            let scale = height.max(frame.width * 0.8).max(frame.depth * 0.8) as f32;
            let eye =
                target + scale * (normal * 1.84 + Vec3::Y * 0.77 + normal.cross(Vec3::Y) * 0.72);
            let d = (target - eye).normalize();
            let mut cam = Camera::new(eye, d.x.atan2(-d.z), d.y.asin(), W as f32 / H as f32);
            cam.fov_y_deg = 52.;
            cam.far = scale * 5.;
            cameras.push((i, cam));
            if r.pcg.is_some() {
                let key = r.key.parse().unwrap();
                let g = pcg::cook("osm/way", key, &p).unwrap();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let again = pcg::cook("osm/way", key, &plan()).unwrap();
                assert_eq!(g.revision, again.revision);
                assert_eq!(g.parts, again.parts);
                assert_eq!(
                    g.mesh.triangles(),
                    pipeline::build_rung_with(&p, 0, 0).triangles()
                );
                assert!(
                    (g.local_bounds[1][1] - r.height).abs() < 0.025,
                    "height {:?} vs {}",
                    g.local_bounds,
                    r.height
                );
                assert!((p.frame.area - pipeline::polygon_area(&r.polygon)).abs() < 1e-4);
                assert!(g.collision().count() > 0);
                for e in &p.plan.edges {
                    for b in &e.bays {
                        assert!(b.s0 >= 0. && b.s1 <= e.length + 1e-6 && b.width > 0.);
                    }
                    for pair in e.bays.windows(2) {
                        assert!(pair[0].s1 <= pair[1].s0 + 1e-7);
                    }
                }
                println!(
                    "{key} {:.2}ms area={:.2} height={:.3} {} {} levels={} openings={} collision={} groups={} bounds={:?} rev={} eye={eye:?} target={target:?}",
                    ms,
                    p.frame.area,
                    r.height,
                    p.classified.height_source,
                    p.plan.extra["pcg"]["form"],
                    p.plan.storeys.len(),
                    p.plan.edges.iter().map(|e| e.openings.len()).sum::<usize>(),
                    g.collision().count(),
                    g.mesh.groups.len(),
                    g.local_bounds,
                    g.revision
                        .iter()
                        .map(|x| format!("{x:02x}"))
                        .collect::<String>()
                );
            }
        }
        // A single offline batch. Keep the original indices in the street
        // and occlusion indexes. No resident game tiles or caches are touched.
        set.tiles = vec![KitTile {
            key: (0, 0),
            buildings: indices,
            group_first: 0,
            min: [0.; 2],
            max: [0.; 2],
        }];
        let cook = CookContext {
            city: Arc::new(kc),
            set: Arc::new(set),
            cache_dir: None,
            inputs_key: String::new(),
        };
        let t = Instant::now();
        let ([pack, mid], stats) = cook_tile(&cook, 0);
        assert_eq!(stats.unplanned, 0);
        assert!(
            stats.unknown_materials.is_empty(),
            "{:?}",
            stats.unknown_materials
        );
        let bytes = pack.encode();
        let cold = t.elapsed();
        let t = Instant::now();
        assert_eq!(Pack::decode(&bytes).unwrap(), pack);
        println!(
            "{mode} near={} mid={} bytes={} cook={cold:?} decode+compare={:?}",
            pack.triangles(),
            mid.triangles(),
            bytes.len(),
            t.elapsed()
        );
        self.render(&cook, &pack, cameras, mode);
        Arc::try_unwrap(cook.set).ok().unwrap()
    }

    fn render(&self, cook: &CookContext, pack: &Pack, cameras: Vec<(u32, Camera)>, mode: &str) {
        let set = &cook.set;
        let objects: Vec<_> = pack
            .buildings
            .iter()
            .map(|b| {
                let mut o = GpuObject::new(
                    ObjectKind::Kit,
                    b.min,
                    b.max,
                    b.index_start,
                    b.index_count,
                    b.vertex_start as i32,
                );
                o.material = set.palette_base;
                o
            })
            .collect();
        let r = Renderer::from_init(
            self.ctx,
            &RendererInit {
                vertices: &pack.vertices,
                indices: &pack.indices,
                objects: &objects,
                extra_vertices: 0,
                extra_indices: 0,
                materials: &self.materials.gpu,
                groups: &[],
                hlod_enter_m: 0.,
                hlod_exit_m: 0.,
                kit_layers: self.materials.layers.len() as u32,
                kit_res: kit::HIGH_RES as u32,
                color_format: FORMAT,
                sample_count: 1,
                multiplier: 1,
                debug_ids: true,
                blend_first_object: objects.len() as u32,
            },
        )
        .unwrap();
        r.upload_kit(&self.ctx.queue, self.upload).unwrap();
        let device = &self.ctx.device;
        let size = wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        };
        let texture = |format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let color = texture(FORMAT);
        let ids = texture(IDS_FORMAT);
        let targets = Targets::new(device, W, H, FORMAT, 1);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(W * H * 12),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (index, cam) in cameras {
            let key = &cook.city.records[index as usize].key;
            let t = Instant::now();
            for round in 0..3 {
                r.update(&self.ctx.queue, &cam);
                let mut enc = device.create_command_encoder(&Default::default());
                r.encode_with_ids(
                    &mut enc,
                    &color.create_view(&Default::default()),
                    None,
                    &targets.depth,
                    Some(&ids.create_view(&Default::default())),
                    None,
                );
                if round == 2 {
                    for (tex, offset, bpp) in [(&color, 0, 4), (&ids, u64::from(W * H * 4), 8)] {
                        enc.copy_texture_to_buffer(
                            tex.as_image_copy(),
                            wgpu::TexelCopyBufferInfo {
                                buffer: &buffer,
                                layout: wgpu::TexelCopyBufferLayout {
                                    offset,
                                    bytes_per_row: Some(W * bpp),
                                    rows_per_image: Some(H),
                                },
                            },
                            size,
                        );
                    }
                }
                self.ctx.queue.submit([enc.finish()]);
            }
            let bytes = read_mapped(self.ctx, &buffer).unwrap();
            let elapsed = t.elapsed();
            let (rgba, id_bytes) = bytes.split_at((W * H * 4) as usize);
            let mut pixels = 0;
            let mut slots = HashSet::new();
            for p in id_bytes.chunks_exact(8) {
                let object = u32::from_le_bytes(p[..4].try_into().unwrap());
                let material = u32::from_le_bytes(p[4..].try_into().unwrap());
                if let Some(b) = pack.buildings.get(object as usize) {
                    assert!(
                        b.splits
                            .iter()
                            .any(|s| set.palette_base + s.2 as u32 == material),
                        "unmapped pixel {object} {material}"
                    );
                    if b.building == index {
                        pixels += 1;
                        slots.insert(material);
                    }
                }
            }
            println!(
                "{key} pixels={pixels} materials={} three draws+readback={elapsed:?}",
                slots.len()
            );
            let mut png = png::Encoder::new(
                std::fs::File::create(self.out.join(format!("{mode}-{key}.png"))).unwrap(),
                W,
                H,
            );
            png.set_color(png::ColorType::Rgba);
            png.write_header().unwrap().write_image_data(rgba).unwrap();
            assert!(pixels > 500 && slots.len() >= 2);
        }
    }
}
