//! Draw a scene's optional DEM, road continuation and measured distant
//! perimeters using the normal street and far-facade paths. No world load.
use super::*;
use eo_kit::{far_facade, pipeline::SourceRecord};
use eo_render::{far_box, scene::rgba};
use eo_street::sandbox::{Horizon, Shell};

fn walls(geo: &mut Geometry, origin: [f64; 3], records: &[Shell]) -> Result<(usize, usize)> {
    let mut detailed = 0usize;
    let mut count = 0;
    let mut ear = earcut::Earcut::<f64>::new();
    let mut tri = Vec::new();
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for (perimeter, foot, roof, tone, simple) in records {
        let mut ring: Vec<[f32; 2]> = perimeter
            .iter()
            .map(|&[e, n]| [(origin[0] + e) as f32, (origin[2] - n) as f32])
            .collect();
        ring.dedup();
        if ring.first() == ring.last() {
            ring.pop();
        }
        ensure!(ring.len() >= 3, "collapsed horizon building");
        let n = ring.len();
        let base = (origin[1] + foot) as f32;
        let top = (origin[1] + roof) as f32;
        let floor = if *simple { base + 1. } else { base + 13. };
        let height = (top - floor).max(3.) as f64;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &[x, z] in &ring {
            lo = lo.min(Vec3::new(x, base, z));
            hi = hi.max(Vec3::new(x, top, z));
        }
        let key = format!(
            "horizon-{:08x}-{:08x}-{:08x}-{:08x}",
            lo.x.to_bits(),
            lo.z.to_bits(),
            hi.x.to_bits(),
            hi.z.to_bits()
        );
        let points = ring.iter().flatten().map(|&p| p as f64).collect::<Vec<_>>();
        let record = SourceRecord {
            key: &key,
            points: &points,
            building: "yes",
            amenity: "",
            name: "",
            levels: None,
            height_raw: Some(height),
            area_raw: None,
            height,
        };
        let mut words = (0, 0);
        verts.clear();
        indices.clear();
        tri.clear();
        if !*simple && let Some(mut facade) = far_facade::far_facade_in(&record, &[]) {
            facade.wall = tone.map(|v| (f32::from(v) / 255.).powf(2.2));
            let bays = far_facade::edge_bays(&ring, &facade);
            words = far_box::pack(&facade, floor - base);
            let fb = far_box::FarBox {
                facade,
                bays,
                coping: None,
                plant: Vec::new(),
                penthouse: None,
            };
            far_box::mesh(
                &ring,
                base,
                top,
                &fb,
                &mut verts,
                &mut indices,
                &mut ear,
                &mut tri,
            );
            detailed += 1;
        } else {
            for y in [base, top] {
                let [r, g, b] = tone.map(|v| {
                    if y == base {
                        ((v as u16 * 7) / 10) as u8
                    } else {
                        v
                    }
                });
                verts.extend(ring.iter().map(|&[x, z]| Vertex {
                    pos: [x, y, z],
                    normal: 0,
                    color: rgba(r, g, b),
                }));
            }
            for i in 0..n as u32 {
                let j = (i + 1) % n as u32;
                let h = n as u32;
                indices.extend([i, j, j + h, i, j + h, i + h]);
            }
            ear.earcut(
                ring.iter().map(|p| p.map(f64::from)),
                &[] as &[u32],
                &mut tri,
            );
            indices.extend(tri.iter().map(|v| *v + n as u32));
        }
        ensure!(
            !verts.is_empty()
                && indices.len() % 3 == 0
                && indices.iter().all(|&i| (i as usize) < verts.len()),
            "invalid background facade"
        );
        let mut ob = GpuObject::new(
            ObjectKind::Building,
            lo.to_array(),
            hi.to_array(),
            geo.indices.len().try_into()?,
            indices.len().try_into()?,
            geo.vertices.len().try_into()?,
        );
        (ob.far_first_index, ob.far_index_count) = words;
        geo.objects.push(ob);
        geo.vertices.extend_from_slice(&verts);
        geo.indices.extend_from_slice(&indices);
        count += 1;
    }
    geo.semantics.resize(geo.vertices.len(), Default::default());
    Ok((count, detailed))
}

pub(super) fn add(
    geo: &mut Geometry,
    horizon: &Horizon,
    origin: [f64; 3],
    palette: StreetPalette,
    facades: bool,
) -> Result<()> {
    let start = std::time::Instant::now();
    let before = geo.indices.len();
    ensure!(
        geo.context_start.replace(geo.objects.len()).is_none(),
        "context already attached"
    );
    // Apply the measured patch classes only to the exact ground triangles
    // they came from. A road, structure, stair or lot cannot inherit them.
    if !horizon.shore_near.is_empty() {
        let mut matched = 0;
        let n = geo.playable_objects().len();
        for obj in &geo.objects[..n] {
            if obj.kind != ObjectKind::Terrain as u32 {
                continue;
            }
            let start = obj.first_index as usize;
            for tri in geo.indices[start..start + obj.index_count as usize].chunks_exact(3) {
                let ids = [0, 1, 2].map(|i| obj.base_vertex as usize + tri[i] as usize);
                let mut key = ids.map(|i| {
                    [0, 2].map(|k| {
                        ((f64::from(geo.vertices[i].pos[k]) - origin[k]) * 1000. + 0.5).floor()
                            as i32
                    })
                });
                key.sort();
                if let Ok(j) = horizon.shore_near.binary_search_by_key(&key, |row| row.0) {
                    let [r, g, b] = Horizon::shore_color(horizon.shore_near[j].1)
                        .context("missing shore material")?;
                    for id in ids {
                        geo.vertices[id].color = rgba(r, g, b);
                    }
                    matched += 1;
                }
            }
        }
        println!(
            "native coast: {matched}/{} measured faces",
            horizon.shore_near.len()
        );
    }
    let vertices = &geo.vertices;
    let near = geo
        .playable_objects()
        .iter()
        .filter(|obj| {
            obj.kind == ObjectKind::Street as u32 || obj.kind == ObjectKind::Terrain as u32
        })
        .flat_map(|obj| {
            let start = obj.first_index as usize;
            geo.indices[start..start + obj.index_count as usize]
                .chunks_exact(3)
                .map(move |tri| {
                    [0, 1, 2].map(|i| vertices[obj.base_vertex as usize + tri[i] as usize].pos)
                })
        });
    let tiles = horizon.joined_tiles(near)?;
    for (key, mesh) in &tiles {
        let first = geo.vertices.len();
        geo.add(*key, mesh, palette)?;
        // The full city uses its separate land-cover sampler for Ground.
        // This patch already carries measured canopy, rock and marine colors.
        for (layer, indices) in mesh.layers.iter().zip(mesh.indices.chunks_exact(3)) {
            if *layer == eo_street::Layer::Ground {
                for &index in indices {
                    let vertex = index as usize;
                    geo.vertices[first + vertex].color = mesh.colors[vertex];
                }
            }
        }
    }
    let (buildings, detailed) = if facades {
        walls(geo, origin, &horizon.buildings)?
    } else {
        (0, 0)
    };
    println!(
        "native horizon: {} tiles, {} buildings, {} far facades, {} triangles, {:.1} ms",
        tiles.len(),
        buildings,
        detailed,
        (geo.indices.len() - before) / 3,
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measured_horizon_retains_the_packed_marine_colour() -> Result<()> {
        let Some(folder) = std::env::var_os("EO_HORIZON_PACK_TEST_DIR") else {
            return Ok(());
        };
        let mut materials = MaterialTable::new();
        let palette = StreetPalette::new(materials.street());
        for name in ["place_01", "place_06"] {
            let dir = Path::new(&folder).join(name);
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
            let origin: [f64; 3] = serde_json::from_value(meta["origin_game_xyz"].clone())?;
            let sky = Horizon::load(&dir, origin)?.context("missing measured skyline")?;
            let mut geo = Geometry::default();
            add(&mut geo, &sky, origin, palette, false)?;
            let water = eo_render::scene::rgba(78, 116, 134);
            let points = geo.vertices.iter().filter(|v| v.color == water).count();
            let sea = geo
                .vertices
                .iter()
                .filter(|v| v.color == water && v.pos[1].abs() < 0.001)
                .count();
            assert!(sea > 0, "lost the marine tint on {name}");
            println!("{name}: {sea} sea-level vertices, {points} total blue vertices");
            if name == "place_06" {
                assert_eq!(sea, points);
            }
        }
        Ok(())
    }

    #[test]
    fn measured_skirt_and_horizon_overlap() -> Result<()> {
        let Some(folder) = std::env::var_os("EO_WALK_CHECK_DIR") else {
            return Ok(());
        };
        let Some(horizons) = std::env::var_os("EO_HORIZON_CHECK_DIR") else {
            return Ok(());
        };
        let mut materials = MaterialTable::new();
        let palette = StreetPalette::new(materials.street());
        for site in 1..=6 {
            let name = format!("place_{site:02}");
            let dir = Path::new(&folder).join(&name);
            let mut geo = Geometry::default();
            let mut origin = [0.; 3];
            eo_street::sandbox::run_with_ground(
                vec![dir.join("street.eo.json.gz")],
                ground,
                |_, patch, key, mesh| {
                    origin = patch.origin;
                    geo.add(key, mesh, palette)
                },
            )?;
            let sky = Horizon::load(&dir, origin)?
                .or(Horizon::load(&Path::new(&horizons).join(&name), origin)?)
                .context("missing skyline")?;
            let near = geo.objects.len();
            add(&mut geo, &sky, origin, palette, false)?;
            let mut heights = [[f64::NEG_INFINITY; 720]; 2];
            let radius = 204.98;
            let points = (0..720)
                .map(|i| {
                    let a = std::f64::consts::TAU * f64::from(i) / 720.;
                    [origin[0] + radius * a.cos(), origin[2] + radius * a.sin()]
                })
                .collect::<Vec<_>>();
            for (index, obj) in geo.objects.iter().enumerate() {
                if obj.kind != ObjectKind::Street as u32 && obj.kind != ObjectKind::Terrain as u32 {
                    continue;
                }
                let start = obj.first_index as usize;
                let dest = &mut heights[usize::from(index >= near)];
                for tri in geo.indices[start..start + obj.index_count as usize].chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|i| {
                        geo.vertices[obj.base_vertex as usize + tri[i] as usize]
                            .pos
                            .map(f64::from)
                    });
                    let r = [a, b, c].map(|p| (p[0] - origin[0]).hypot(p[2] - origin[2]));
                    if r.iter().all(|v| *v < radius - 2.) || r.iter().all(|v| *v > radius + 2.) {
                        continue;
                    }
                    let (x, z) = (b[0] - a[0], b[2] - a[2]);
                    let (u, v) = (c[0] - a[0], c[2] - a[2]);
                    let det = x * v - z * u;
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    for (i, &[p, q]) in points.iter().enumerate() {
                        let dx = p - a[0];
                        let dz = q - a[2];
                        let s = (dx * v - dz * u) / det;
                        let t = (x * dz - z * dx) / det;
                        if s >= -1e-6 && t >= -1e-6 && s + t <= 1.000001 {
                            dest[i] = dest[i].max(a[1] + s * (b[1] - a[1]) + t * (c[1] - a[1]));
                        }
                    }
                }
            }
            let mut delta = heights[0]
                .iter()
                .zip(heights[1])
                .filter_map(|(a, b)| (a.is_finite() && b.is_finite()).then_some(*a - b))
                .collect::<Vec<_>>();
            delta.sort_by(f64::total_cmp);
            ensure!(
                heights[1].iter().all(|v| v.is_finite()),
                "missing horizon at {site}"
            );
            ensure!(!delta.is_empty(), "empty overlap at {site}");
            println!(
                "seam {site} {}/720 near-overlap min {:.3} median {:.3} max {:.3} above .10m {} below .10m {}",
                delta.len(),
                delta[0],
                delta[delta.len() / 2],
                delta[delta.len() - 1],
                delta.iter().filter(|v| **v < -0.10).count(),
                delta.iter().filter(|v| **v > 0.10).count()
            );
        }
        Ok(())
    }

    #[test]
    fn background_keeps_a_recessed_corner_and_does_not_expand_the_walk() -> Result<()> {
        let ring = vec![
            [20., 10.],
            [30., 10.],
            [30., 14.],
            [27., 14.],
            [27., 19.],
            [20., 19.],
        ];
        let mut g = Geometry {
            context_start: Some(0),
            ..Default::default()
        };
        for simple in [false, true] {
            let (count, _) = walls(
                &mut g,
                [0.; 3],
                &[(ring.clone(), -15., 8., [154, 143, 142], simple)],
            )?;
            assert_eq!(count, 1);
        }
        assert!(g.playable_objects().is_empty());
        assert_eq!(g.objects.len(), 2);
        for p in &g.vertices {
            assert!(p.pos[0] <= 27. || p.pos[2] >= -14.);
        }
        assert_eq!(g.semantics.len(), g.vertices.len());
        Ok(())
    }
}
