//! CPU-only site export for the installed café test. No render device, no
//! second city load and no replacement geometry. The caller owns the native
//! city, selected shop and material table for the duration of this export.
//!
//! site.xyz.f32: nine little-endian f32s per triangle, world X,Y,Z in metres.
//! site.rgb.u8: three sRGB bytes per triangle, in exactly the same order.
//! mesh.json: ranges in triangles (not bytes), plus the live door frame.
//! The opening's walk and barrier surfaces are diagnostic overlays only.

use anyhow::{Context, Result, ensure};
use eo_kit::{city::KitCity, pipeline};
use eo_render::{
    authored::{F_GLASS, MaterialTable},
    enterable::{BasisBox, FloorMaterial, KitEntry, triangulate_ring},
    kit, shopfront_door,
};
use eo_street::StreetWorld;
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, BTreeSet}, fs::{self, File}, io::{BufWriter, Write}, path::Path};

const RADIUS: f32 = 50.;
const SIDES: usize = 64;
type Rgb = [u8; 3];

fn paint(rgb: u32) -> Rgb {
    [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8]
}

fn srgb(value: f32) -> u8 {
    let x = value.clamp(0., 1.);
    let y = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1. / 2.4) - 0.055 };
    (y * 255.).round() as u8
}

fn xz(p: Vec3) -> Vec2 { Vec2::new(p.x, p.z) }

// HouseItems frees the source pixels after its atlas cook. A site survey
// has only a shared reference to the live library. Verify and re-read each
// used GLB once, keeping just the native-size base-color maps for this pass.
struct Finish {
    factor: Rgb,
    linear: [f32; 3],
    image: Option<eo_assets::park_models::DecodedImage>,
    quarter: Option<usize>,
    attribution: Value,
}

fn channel(v: u8) -> f32 {
    let x = f32::from(v) / 255.;
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

impl Finish {
    fn color(&self, uv_words: [u32; 3]) -> Result<Rgb> {
        let Some(image) = &self.image else { return Ok(self.factor); };
        let unpack = eo_render::ambient_bake::f16_value;
        let mut uv = uv_words.into_iter().fold(Vec2::ZERO, |sum, word| {
            sum + Vec2::new(unpack(word as u16), unpack((word >> 16) as u16))
        }) / 3.;
        ensure!(uv.is_finite(), "invalid packed fixture UV");
        if let Some(q) = self.quarter {
            // Undo the measured native atlas transform, including gutters.
            let lo = Vec2::from_array(eo_render::authored::quarter_uv(q, [0.; 2]));
            let hi = Vec2::from_array(eo_render::authored::quarter_uv(q, [1.; 2]));
            uv = ((uv-lo)/(hi-lo)).clamp(Vec2::ZERO, Vec2::ONE);
        }
        // Approximate a face's base color by sampling its UV centroid,
        // interpolating texels in linear light, before the material factor.
        let coord = |v:f32, n:u32| {
            let x = v.rem_euclid(1.) * n as f32 - 0.5;
            let i = x.floor() as i32;
            (i.rem_euclid(n as i32) as usize, (i+1).rem_euclid(n as i32) as usize, x-i as f32)
        };
        let (a, b, u) = coord(uv.x, image.width);
        let (c, d, v) = coord(uv.y, image.height);
        let pixel = |x:usize, y:usize, k:usize| channel(image.rgba[4*(y * image.width as usize + x) + k]);
        Ok(std::array::from_fn(|k| {
            let p = pixel(a,c,k)*(1.-u) + pixel(b,c,k)*u;
            let q = pixel(a,d,k)*(1.-u) + pixel(b,d,k)*u;
            srgb(self.linear[k] * (p*(1.-v)+q*v))
        }))
    }
}

/// Match the installed packed UVs to the original material's referenced
/// vertices. A shared layer name does not by itself identify a quarter.
fn placement(
    original: &eo_assets::park_models::ParkAssetMesh,
    installed: &eo_assets::park_models::ParkAssetMesh,
    slot: usize,
) -> Result<Option<usize>> {
    let mut candidates = [true; 5]; // 0 = whole layer, 1..=4 = quarters.
    for part in original.parts.iter().filter(|p| p.material as usize == slot) {
        let start = part.first_index as usize;
        let end = start.checked_add(part.index_count as usize).context("fixture part overflow")?;
        for &index in original.indices.get(start..end).context("fixture part range")? {
            let src = *original.uvs.get(index as usize).context("missing source UV")?;
            let uv = *installed.uvs.get(index as usize).context("missing installed UV")?;
            candidates[0] &= src == uv;
            for q in 0..4 {
                candidates[q+1] &= eo_render::authored::quarter_uv(q,src) == uv;
            }
        }
    }
    ensure!(candidates.iter().filter(|&&ok| ok).count() == 1,
        "unmatched or ambiguous UV layout for material {slot}");
    Ok(candidates.iter().position(|&ok| ok).and_then(|i| i.checked_sub(1)))
}

fn finishes(
    items: &crate::house_items::HouseItems,
    plan: &eo_kit::house_plans::HousePlan,
    materials: &MaterialTable,
    mesh: &crate::house_items::HouseMesh,
) -> Result<BTreeMap<u32, Finish>> {
    let root = eo_data::DataPaths::discover()?.repo_root;
    let used: BTreeSet<u32> = mesh.objects.iter().map(|obj| obj.material).collect();
    let keys: BTreeSet<_> = plan.placements.iter()
        .filter(|p| p.state != "waiting")
        .map(|p| p.asset.strip_prefix("items/").unwrap_or(&p.asset)).collect();
    let mut out = BTreeMap::new();
    for key in keys {
        let Some(asset) = items.lib.get(key) else { continue; };
        if !asset.materials.iter().any(|id| used.contains(id)) { continue; }
        let manifest = format!("public/assets/items/{key}/{key}.provenance.json");
        let source: Value = serde_json::from_slice(&fs::read(root.join(&manifest))?)?;
        let file = &source["assets"][key];
        let path = file["path"].as_str().context("missing item path")?;
        let hash = file["sha256"].as_str().context("missing item digest")?;
        let length = file["bytes"].as_u64().context("missing item length")?;
        let path_on_disk = eo_data::external::HOUSEHOLD_ITEMS.file(&root,path)
            .context("missing installed household items root")?;
        let original = eo_assets::park_models::load_glb_verified(&path_on_disk,length,hash)?;
        ensure!(original.positions == asset.mesh.positions && original.indices == asset.mesh.indices
            && original.materials.len() == asset.materials.len(), "changed installed mesh {key}");
        for (slot, &id) in asset.materials.iter().enumerate().filter(|(_,id)|used.contains(id)) {
            let mat = &original.materials[slot];
            let gpu = &materials.gpu[id as usize];
            let factor = [mat.base_color[0],mat.base_color[1],mat.base_color[2]];
            ensure!(gpu.base[..3] == factor && mat.name == asset.mesh.materials[slot].name,
                    "changed base color or material name {key}:{slot}");
            let mut quarter = None;
            let image = if let Some(albedo) = &mat.albedo {
                ensure!(gpu.flags & eo_render::authored::F_UV0_MAPS != 0,
                        "unmapped base texture {key}:{slot}");
                quarter = placement(&original,&asset.mesh,slot)?;
                let mut rgba = albedo.resize_rgba(eo_assets::kit::HIGH_RES as u32);
                if gpu.flags & eo_render::authored::F_ALPHA_MASK != 0
                    && rgba.rgba.chunks_exact(4).any(|p| p[3] < 128) {
                    rgba.dilate_alpha_rgb(4);
                }
                Some(rgba)
            } else { None };
            let attribution = json!({
                "material_id":id, "asset":key, "glb":path, "sha256":hash, "bytes":length,
                "manifest":manifest,"author":source["author"],"licence":source["licence"],
                "page":source["page"],"sources":source["sources"],
                "slot":slot, "name":mat.name, "base_factor":factor,
                "base_map_size":mat.albedo.as_ref().map(|m|[m.width,m.height]),"quarter":quarter
            });
            ensure!(out.insert(id,Finish {
                factor:factor.map(srgb),linear:factor,image,quarter,attribution
            }).is_none(), "multiple café material owners for {id}");
        }
    }
    ensure!(out.len()==used.len(),"unresolved installed furniture materials");
    Ok(out)
}

#[test]
fn fixture_base_color_uses_the_installed_uv_quarter_and_linear_factor() {
    let mut finish = Finish {
        factor: [0,0,0],
        linear: [0.25, 1., 1.],
        image: Some(eo_assets::park_models::DecodedImage {
            width: 2, height: 2,
            rgba: vec![255,0,0,255, 0,255,0,255, 0,0,255,255, 255,255,255,255],
        }),
        quarter: None,
        attribution: Value::Null,
    };
    for quarter in 0..4 {
        finish.quarter = Some(quarter);
        let uv = eo_render::authored::quarter_uv(quarter,[0.25,0.25]);
        let word = eo_render::authored::pack_uv0_f16(uv);
        assert_eq!(finish.color([word; 3]).unwrap(), [srgb(0.25),0,0]);
    }
    finish.image = None;
    assert_eq!(finish.color([u32::MAX; 3]).unwrap(), [0,0,0]);
}

// A threshold is a semantic kit part. One material group can also contain
// masonry, sills and steps, so the full material name alone is insufficient.
struct Cap {
    material: String,
    basis: eo_kit::frame::Basis,
    s: [f64; 2],
    w: [f64; 2],
    y: f64,
}

impl Cap {
    fn matching(&self, material: &str, vertices: [[f64; 3]; 3]) -> bool {
        const EPS: f64 = 1e-6;
        self.material == material && vertices.iter().all(|p| {
            let x = p[0]-self.basis.origin[0];
            let z = p[2]-self.basis.origin[1];
            let s = x*self.basis.u[0]+z*self.basis.u[1];
            let w = x*self.basis.n[0]+z*self.basis.n[1];
            (p[1]-self.y).abs()<=EPS && s>=self.s[0]-EPS && s<=self.s[1]+EPS
                && w>=self.w[0]-EPS && w<=self.w[1]+EPS
        })
    }
}

fn thresholds(planned: &pipeline::Planned, entry: &KitEntry) -> Vec<Cap> {
    let door = &entry.door;
    let midpoint = (door.s0 + door.s1) * 0.5;
    let drawn = pipeline::drawn_materials(planned, 0);
    let fallback = drawn.materials.get("wall").map(String::as_str).unwrap_or("brick-running-bond");
    pipeline::rung_parts(planned, 0).into_iter().filter_map(|p| {
        let landing = p.kind == "threshold" || p.meta["part"] == "entry-vestibule-floor";
        if !landing || !p.is_box() || p.edge != door.edge || p.basis != door.basis
            || p.s0 >= midpoint || p.s1 <= midpoint || p.w0 >= p.w1
            || !(0. ..=0.035).contains(&(p.y1-entry.floor)) {
            return None;
        }
        let material = drawn.materials.get(&p.slot).filter(|v| !v.is_empty())
            .map(String::as_str).unwrap_or(fallback).to_owned();
        Some(Cap { material, basis:p.basis, s:[p.s0,p.s1], w:[p.w0,p.w1], y:p.y1 })
    }).collect()
}

#[test]
fn threshold_requires_the_exact_top_and_bounds() {
    let cap = Cap {
        material:"cast-stone".into(),
        basis:eo_kit::frame::Basis { origin:[9.,2.], u:[0.,-1.], n:[1.,0.] },
        s:[-1.,1.], w:[-0.5,0.], y:4.02,
    };
    let face = [[9.,4.02,1.],[8.5,4.02,1.],[8.5,4.02,3.]];
    assert!(cap.matching("cast-stone",face));
    assert!(!cap.matching("other",face));
    assert!(!cap.matching("cast-stone",face.map(|[x,_,z]| [x,4.,z])));
    assert!(!cap.matching("cast-stone",face.map(|[x,y,z]| [x+0.6,y,z])));
}

struct Export {
    center: Vec2,
    // An inscribed polygon keeps the cut within 50 m even at corners.
    planes: [Vec2; SIDES],
    xyz: BufWriter<File>,
    rgb: BufWriter<File>,
    ranges: Vec<Value>,
    // Zero-based triangle IDs in both binary streams, after clipping.
    foot_surfaces: Vec<u32>,
    faces: usize,
}

impl Export {
    fn new(dir: &Path, center: Vec2) -> Result<Self> {
        let planes = std::array::from_fn(|i| {
            let angle = (i as f32 + 0.5) * std::f32::consts::TAU / SIDES as f32;
            Vec2::new(angle.cos(), angle.sin())
        });
        Ok(Self {
            center, planes, faces: 0, ranges: Vec::new(), foot_surfaces: Vec::new(),
            xyz: BufWriter::new(File::create(dir.join("site.xyz.f32"))?),
            rgb: BufWriter::new(File::create(dir.join("site.rgb.u8"))?),
        })
    }

    fn face(&mut self, points: [Vec3; 3], rgb: Rgb) -> Result<()> {
        let [a, b, c] = points;
        if (b - a).cross(c - a).length_squared() == 0. { return Ok(()); }
        for p in points {
            for v in p.to_array() { self.xyz.write_all(&v.to_le_bytes())?; }
        }
        self.rgb.write_all(&rgb)?;
        self.faces += 1;
        Ok(())
    }

    fn triangle(&mut self, points: [Vec3; 3], rgb: Rgb) -> Result<()> {
        ensure!(points.iter().all(|v| v.is_finite()), "non-finite site triangle");
        let half = RADIUS * (std::f32::consts::PI / SIDES as f32).cos();
        let local = points.map(|p| xz(p) - self.center);
        if local.iter().all(|p| p.length_squared() <= half * half) {
            return self.face(points, rgb);
        }
        let lo = local[0].min(local[1]).min(local[2]);
        let hi = local[0].max(local[1]).max(local[2]);
        if lo.max(-hi).max(Vec2::ZERO).length_squared() > RADIUS * RADIUS { return Ok(()); }

        // Clip only boundary faces. Interpolate their true XYZ edges rather
        // than dropping long road or building faces by centroid.
        let mut polygon = points.to_vec();
        let mut next = Vec::with_capacity(8);
        for n in self.planes {
            let distance = |p: Vec3| half - n.dot(xz(p) - self.center);
            next.clear();
            let mut from = *polygon.last().unwrap();
            let mut d = distance(from);
            for &to in &polygon {
                let e = distance(to);
                if (d >= 0.) != (e >= 0.) { next.push(from.lerp(to, d / (d - e))); }
                if e >= 0. { next.push(to); }
                from = to;
                d = e;
            }
            if next.len() < 3 { return Ok(()); }
            std::mem::swap(&mut polygon, &mut next);
        }
        for i in 2..polygon.len() { self.face([polygon[0], polygon[i-1], polygon[i]], rgb)?; }
        Ok(())
    }

    fn mark_floor(&mut self, first: usize) -> Result<()> {
        self.foot_surfaces.extend(u32::try_from(first)?..u32::try_from(self.faces)?);
        Ok(())
    }

    fn range(&mut self, start: usize, role: &str, building: Option<&str>, material: Option<&str>) {
        if self.faces != start {
            self.ranges.push(json!({"first":start, "count":self.faces-start,
                "role":role, "building":building, "material":material}));
        }
    }

    fn street(&mut self, street: &StreetWorld) -> Result<()> {
        let min = eo_street::tile_key(f64::from(self.center.x - RADIUS), f64::from(self.center.y - RADIUS));
        let max = eo_street::tile_key(f64::from(self.center.x + RADIUS), f64::from(self.center.y + RADIUS));
        for x in min.0..=max.0 {
            for z in min.1..=max.1 {
                if !street.tiles.contains_key(&(x,z)) { continue; }
                let tile = street.cached_mesh((x,z));
                ensure!(tile.positions.len() == tile.colors.len()
                    && tile.indices.len() == tile.layers.len() * 3, "invalid street tile");
                let start = self.faces;
                for ids in tile.indices.chunks_exact(3) {
                    let ids = [ids[0], ids[1], ids[2]].map(|v| v as usize);
                    ensure!(ids.iter().all(|&i| i < tile.positions.len()), "street index outside tile");
                    let points = ids.map(|i| Vec3::from(tile.positions[i]));
                    let colors = ids.map(|i| tile.colors[i].to_le_bytes());
                    let rgb = std::array::from_fn(|k| {
                        ((colors.iter().map(|c| u16::from(c[k])).sum::<u16>() + 1) / 3) as u8
                    });
                    self.triangle(points, rgb)?;
                }
                self.range(start, "street", None, None);
            }
        }
        ensure!(self.faces > 0, "no street mesh at café");
        Ok(())
    }

    fn rung(&mut self, mesh: &pipeline::RungMesh, role: &str, building: &str,
            palette: &MaterialTable, ceiling: Option<f32>, caps: &[Cap]) -> Result<()> {
        for (name, tint, sink) in &mesh.groups {
            let base = pipeline::base_material_name(name);
            let material = palette.by_name(base).or_else(|| palette.by_name("painted-stucco"))
                .context("missing kit palette")?;
            let factor = palette.gpu[material as usize].base;
            let tint = paint(tint.or_else(|| pipeline::material_tint(name)).unwrap_or(0xffffff));
            let color = std::array::from_fn(|i| {
                let x = f32::from(tint[i]) / 255.;
                let linear = if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
                srgb(linear * factor[i])
            });
            ensure!(sink.indices.len() % 3 == 0, "malformed kit mesh");
            let mut start = self.faces;
            let mut current = role;
            for ids in sink.indices.chunks_exact(3) {
                let ids = [ids[0], ids[1], ids[2]].map(|i| i as usize);
                ensure!(ids.iter().all(|&i| i < sink.positions.len()), "kit index outside mesh");
                let points = ids.map(|i| Vec3::from(sink.positions[i].map(|v| v as f32)));
                let kind = if ceiling.is_some_and(|y| points.iter().all(|p| p.y >= y - 0.001)) {
                    "upper_shell"
                } else if role == "shell" && palette.gpu[material as usize].flags & F_GLASS != 0 {
                    "glass"
                } else { role };
                if kind != current {
                    self.range(start, current, Some(building), Some(name));
                    current = kind;
                    start = self.faces;
                }
                let first = self.faces;
                self.triangle(points, color)?;
                if kind == "shell" && !caps.is_empty()
                    && ids.iter().all(|&i| sink.normals.get(i).is_some_and(|n| n[1] > 0.99))
                    && caps.iter().any(|cap| cap.matching(name, ids.map(|i| sink.positions[i]))) {
                    self.mark_floor(first)?;
                }
            }
            self.range(start, current, Some(building), Some(name));
        }
        Ok(())
    }

    fn buildings(&mut self, street: &StreetWorld, city: &KitCity, entry: &KitEntry,
                 ceiling: f32) -> Result<Vec<String>> {
        let mut palette = MaterialTable::new();
        palette.register_kit_palette(&eo_assets::kit::KitLibrary::load()?);
        let mut omitted = Vec::new();
        for (index, record) in city.records.iter().enumerate() {
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = -lo;
            for p in &record.polygon {
                let q = Vec2::new(p.x as f32, p.z as f32) - self.center;
                lo = lo.min(q);
                hi = hi.max(q);
            }
            if lo.max(-hi).max(Vec2::ZERO).length() > RADIUS { continue; }
            if record.polygon.len() < 3 || city.excluded.contains(&index) {
                omitted.push(record.id.clone());
                continue;
            }
            let b = index as u32;
            let (floor, _, _) = kit::kit_floor(city, street, b);
            let Some(planned) = kit::plan_kit_building(city, Some(street), b, floor.y) else {
                omitted.push(record.id.clone());
                continue;
            };
            let base_y = if planned.plan.base_y.is_nan() { floor.y } else { planned.plan.base_y };
            let planned = if kit::enterable_houses() {
                eo_render::enterable_plans::with_back_windows(city, b, base_y, planned)
            } else { planned };
            let mut planned = eo_render::front_fit::with_foot_steps(planned, street, b, base_y);
            shopfront_door::letter_sign(&mut planned);
            if eo_street::grounding::front_walk_floor() {
                let ring: Vec<_> = record.polygon.iter().map(|p| [p.x, p.z]).collect();
                if let Some(slab) = kit::footprint_slab(&ring) {
                    let ground = eo_render::ground_level::on();
                    let below = if ground { eo_render::ground_level::SLAB_BELOW_FLOOR_M } else { 0.03 };
                    let name = if ground { "cast-stone" } else { "concrete-precast" };
                    let m = palette.by_name(name).or_else(|| palette.by_name("concrete-precast"))
                        .or_else(|| palette.by_name("painted-stucco")).context("missing slab palette")?;
                    let rgb = std::array::from_fn(|i| srgb(palette.gpu[m as usize].base[i]));
                    let start = self.faces;
                    self.flat(&slab, floor.y - below, rgb)?;
                    self.range(start, "foundation", Some(&record.id), Some(name));
                }
            }
            if b == entry.building {
                ensure!(record.id == entry.id && (floor.y - entry.floor).abs() < 1e-6,
                    "changed café record or floor");
                let door = shopfront_door::street_door(&planned).context("missing street door")?;
                let (x,z) = door.leaf_centre_xz();
                ensure!((x-entry.leaf_mid[0]).hypot(z-entry.leaf_mid[1]) < 1e-5,
                    "changed café opening");
                if (door.hinge_s - entry.door.hinge_s).abs() > 1e-5 {
                    eo_kit::doors::hang_from_other_side(&mut planned.plan, &door,
                        |p| shopfront_door::swings_with(&door, p));
                }
                let (shell, leaf) = pipeline::build_rung_split(&planned, 0, eo_kit::clutter::level(),
                    &|p| shopfront_door::swings_with(&entry.door, p));
                ensure!(shell.triangles() > 0 && leaf.triangles() > 0, "empty installed façade or door");
                let caps = thresholds(&planned, entry);
                self.rung(&shell, "shell", &record.id, &palette, Some(ceiling), &caps)?;
                self.rung(&leaf, "door", &record.id, &palette, None, &[])?;
            } else {
                self.rung(&pipeline::build_rung(&planned, 0), "neighbor", &record.id, &palette, None, &[])?;
            }
        }
        ensure!(self.ranges.iter().any(|r| r["role"] == "door"), "missing installed café leaf");
        Ok(omitted)
    }

    fn fixtures(&mut self, entry: &KitEntry, items: &crate::house_items::HouseItems,
                materials: &MaterialTable) -> Result<Vec<Value>> {
        let plan = items.plan("cafe-01").context("café items not loaded")?;
        let pose = entry.interior.plan_pose.as_ref().context("missing fitted plan pose")?;
        let mesh = items.build(plan, &entry.id, pose, materials);
        ensure!(!mesh.objects.is_empty(), "empty installed furnishings");
        let finishes = finishes(items, plan, materials, &mesh)?;
        for obj in &mesh.objects {
            let finish = finishes.get(&obj.material).context("missing fixture material")?;
            let oak = finish.attribution["asset"] == "cafe_floor_oak";
            let name = materials.names.get(obj.material as usize).context("unnamed fixture material")?;
            let first = obj.first_index as usize;
            let ids = mesh.indices.get(first..first + obj.index_count as usize)
                .context("fixture range outside mesh")?;
            ensure!(ids.len() % 3 == 0, "incomplete fixture triangles");
            let start = self.faces;
            for tri in ids.chunks_exact(3) {
                let mut points = [Vec3::ZERO; 3];
                let mut uv_words = [0; 3];
                let mut upward = true;
                for (j, &i) in tri.iter().enumerate() {
                    let index = usize::try_from(i64::from(i) + i64::from(obj.base_vertex))?;
                    let vertex = mesh.vertices.get(index).context("bad fixture index")?;
                    points[j] = Vec3::from(vertex.pos);
                    uv_words[j] = vertex.color;
                    if oak { upward &= eo_assets::glb::unpack_normal(vertex.normal).y > 0.99; }
                }
                let first = self.faces;
                self.triangle(points, finish.color(uv_words)?)?;
                if oak && upward && points.iter().all(|p| (p.y as f64-entry.floor).abs()<=0.035)
                    && points.iter().all(|p| p.y==points[0].y) {
                    self.mark_floor(first)?;
                }
            }
            self.range(start, "furniture", Some(&entry.id), Some(name));
            if self.faces != start {
                self.ranges.last_mut().unwrap()["material_id"] = json!(obj.material);
            }
        }
        Ok(finishes.into_values().map(|finish| finish.attribution).collect())
    }

    fn flat(&mut self, ring: &[[f64; 2]], y: f64, rgb: Rgb) -> Result<()> {
        for ids in triangulate_ring(ring).chunks_exact(3) {
            let points = [ids[0], ids[1], ids[2]].map(|i| {
                let [x,z] = ring[i as usize];
                Vec3::new(x as f32, y as f32, z as f32)
            });
            self.triangle(points, rgb)?;
        }
        Ok(())
    }

    // Use the same door-basis corners as kit::box_faces, including the
    // fitted openings, rather than approximating partitions by world AABBs.
    fn room_box(&mut self, bx: &BasisBox, rgb: u32) -> Result<()> {
        let corner = |s, w, y| {
            let (x,z) = bx.basis.at(s,w);
            Vec3::new(x as f32, y as f32, z as f32)
        };
        let ring = |y| [
            corner(bx.s0, bx.w0, y), corner(bx.s1, bx.w0, y),
            corner(bx.s1, bx.w1, y), corner(bx.s0, bx.w1, y),
        ];
        let lo = ring(bx.y0);
        let hi = ring(bx.y1);
        let mut quad = |a,b,c,d| -> Result<()> {
            self.triangle([a,b,c], paint(rgb))?;
            self.triangle([a,c,d], paint(rgb))
        };
        quad(lo[0],lo[1],lo[2],lo[3])?;
        quad(hi[0],hi[3],hi[2],hi[1])?;
        for i in 0..4 {
            let j = (i+1) % 4;
            quad(lo[i],hi[i],hi[j],lo[j])?;
        }
        Ok(())
    }

    fn interior(&mut self, entry: &KitEntry) -> Result<()> {
        let room = &entry.interior;
        // Preserve the native per-room floor finish and render lift. The
        // underlying foundation is already in the building mesh.
        if eo_render::enterable::house_interior_detail() {
            let start = self.faces;
            for r in &room.rooms {
                let [s0,s1,w0,w1] = r.rect;
                if r.kind == "stair" || s1-s0 < 0.1 || w1-w0 < 0.1 { continue; }
                let rgb = paint(match r.floor_mat {
                    FloorMaterial::OakHardwood => 0xd4ae82,
                    FloorMaterial::FirHardwood => 0xc9a074,
                    FloorMaterial::CeramicTile => 0xe4e0d4,
                    FloorMaterial::KitchenTile => 0xddd5c5,
                    FloorMaterial::QuarryTile => 0xb87e60,
                    FloorMaterial::SealedConcrete => 0xbcb8b0,
                });
                let y = r.floor_y + if r.storey == 0 { 0.004 } else { 0.003 };
                let p = |s,w| {
                    let (x,z) = entry.door.basis.at(s,w);
                    Vec3::new(x as f32, y as f32, z as f32)
                };
                let (a,b,c,d) = (p(s0,w0), p(s1,w0), p(s1,w1), p(s0,w1));
                let first = self.faces;
                self.triangle([a,b,c], rgb)?;
                self.triangle([a,c,d], rgb)?;
                if r.storey == 0 && (y-entry.floor).abs() <= 0.035 {
                    self.mark_floor(first)?;
                }
            }
            self.range(start, "room_floor", Some(&entry.id), None);
        }
        let start = self.faces;
        for bx in &room.walls { self.room_box(bx, room.wall_rgb)?; }
        for bx in &room.leaves { self.room_box(bx, 0xf4eee2)?; }
        for b in room.trim_boxes.iter().chain(&room.wood_trim).chain(&room.brass_boxes) {
            self.room_box(&b.bx, b.rgb)?;
        }
        self.range(start, "partition", Some(&entry.id), None);
        for (y, color, rings) in &entry.interior.ceilings {
            let start = self.faces;
            for ring in rings {
                self.flat(ring, *y, paint(*color))?;
            }
            self.range(start, "ceiling", Some(&entry.id), None);
        }
        // These triangles are the exact player support and wall surfaces.
        // They deliberately remain separable from the visible draw meshes.
        for (role, tris) in [("walk_support", &entry.walk), ("barrier", &entry.barrier)] {
            let start = self.faces;
            for tri in tris {
                self.triangle(tri.map(|p| Vec3::from(p.map(|v| v as f32))), paint(entry.interior.wall_rgb))?;
            }
            self.range(start, role, Some(&entry.id), None);
        }
        Ok(())
    }
}

pub(super) fn export(dir: &Path, street: &StreetWorld, kit: &KitCity, entry: &KitEntry,
                     items: &crate::house_items::HouseItems, materials: &MaterialTable) -> Result<()> {
    ensure!(entry.interior.template == Some("cafe-01"), "expected fitted café");
    let plan = items.plan("cafe-01").context("missing café plan")?;
    let level = plan.levels.first().context("missing room level")?;
    let layout = crate::shops::venue(entry).context("missing actual café layout")?;
    let center = Vec3::from(layout.door_center.map(|v| v as f32));
    ensure!(center.is_finite() && layout.floor_y.is_finite(), "invalid café origin");
    fs::create_dir_all(dir)?;
    let mut out = Export::new(dir, xz(center))?;
    out.street(street)?;
    let omitted = out.buildings(street, kit, entry, (entry.floor + level.height_m) as f32)?;
    let before_furniture = out.faces;
    let furniture_materials = out.fixtures(entry, items, materials)?;
    ensure!(out.faces > before_furniture, "no fitted furniture inside the site boundary");
    out.interior(entry)?;
    out.xyz.flush()?;
    out.rgb.flush()?;
    let metadata = json!({
        "version":1, "building":entry.id, "building_index":entry.building, "plan":plan.id,
        "space":"world_xyz_metres", "up":"Y", "radius_m":RADIUS, "clip_sides":SIDES,
        "triangles":out.faces, "xyz":"site.xyz.f32", "rgb":"site.rgb.u8",
        "xyz_stride_bytes":36, "rgb_stride_bytes":3, "ranges":out.ranges,
        "foot_surfaces":out.foot_surfaces,
        "door":{"center":layout.door_center,"outside":layout.entrance_outside,
            "inside":layout.entrance_inside,"normal_xz":entry.normal,"tangent_xz":entry.door.basis.u,
            "mouth_xz":entry.mouth,"sill_y":entry.sill,"floor_y":layout.floor_y,
            "building_floor_y":entry.floor,
            "hinge":entry.hinge,"swing":entry.swing,"leaf_center":entry.leaf_centre,
            "leaf_half":entry.leaf_half,"leaf_yaw":entry.leaf_yaw},
        "cutaway_hide":["shell","glass","door","upper_shell","partition","ceiling"],
        "diagnostic_only":["walk_support","barrier"],
        "omitted_buildings":omitted,"furniture_materials":furniture_materials,
        "sources":{"street":"cached near tile triangles, vertex RGB averaged",
            "buildings":"kit rung 0, material factors and paint, before tile postprocessing",
            "furniture":"installed HouseItems draw triangles, verified GLB base factors and linear bilinear UV0 centroid sample of native-size albedo",
            "room":"native floor finishes, partitions, trim, ceiling polygons and collision surfaces",
            "foot_surfaces":"Zero-based exported triangle IDs. First-storey room finishes, upward cafe_floor_oak faces and matching threshold or vestibule tops at the selected opening only. Visual alignment, not collision support."},
        "limits":["No street props, authored landmark replacements or per-pixel shader effects.",
            "One sRGB triplet per furniture triangle. Alpha, normal maps and lighting are not encoded.",
            "Closed door mesh. Rotate its range about hinge using the recorded leaf angle.",
            "The native landing and walk surfaces are diagnostic overlays, separate from the kit draw mesh.",
            "The reconstructed kit mesh precedes threshold and exit cuts, tile skirts and window-depth postprocessing."]
    });
    fs::write(dir.join("mesh.json"), serde_json::to_vec_pretty(&metadata)?)?;
    Ok(())
}
