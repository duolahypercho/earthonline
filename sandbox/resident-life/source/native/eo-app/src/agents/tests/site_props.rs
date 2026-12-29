//! Physical site audit. Only obstacles are static blockers. Door and chair
//! poses are snapshots, and visual part bounds are for inspection only.
use crate::{
    house_items::{self, HouseItems},
    solids::PropSolids,
};
use anyhow::{Context, Result, ensure};
use eo_player::{
    solids::{SolidBox, SolidSource},
    world::TileKey,
};
use eo_props::{Model, Prop, PropsWorld};
use eo_render::props_lib::PropVertex;
use eo_render::{
    enterable::KitEntry, props::GpuPropInstance, props_lib::PropLibrary, props_lib2 as slots,
};
use eo_street::StreetWorld;
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::{fs, path::Path, sync::Arc};

const RADIUS: f64 = 60.;

fn xz([x, _, z]: [f64; 3]) -> [f64; 2] {
    [x, z]
}

fn footprint(b: &SolidBox) -> [[f64; 2]; 4] {
    let (s, c) = b.yaw.sin_cos();
    let [x, _, z] = b.center;
    let [w, _, d] = b.half;
    [[-w, -d], [w, -d], [w, d], [-w, d]].map(|[u, v]| [x + c * u + s * v, z - s * u + c * v])
}

// Keep whole shapes, even if only an edge intersects the survey. The
// projected AABB is a broad phase only, never a replacement for the shape.
fn nearby(center: [f64; 2], points: &[[f64; 2]]) -> bool {
    let distance = |axis: usize| {
        let lo = points.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
        let hi = points
            .iter()
            .map(|p| p[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        center[axis] - center[axis].clamp(lo, hi)
    };
    distance(0).hypot(distance(1)) <= RADIUS
}

fn solid(id: &str, source: &str, kind: &str, b: &SolidBox) -> Result<Value> {
    ensure!(
        b.center.iter().all(|v| v.is_finite())
            && b.yaw.is_finite()
            && b.half.iter().all(|v| v.is_finite() && *v >= 0.),
        "invalid solid {id}"
    );
    Ok(json!({
        "id":id, "source":source, "kind":kind, "shape":"box",
        "center":b.center, "half":b.half, "yaw":b.yaw, "support":b.support,
        "footprint":footprint(b), "y":[b.center[1]-b.half[1], b.center[1]+b.half[1]]
    }))
}

fn wall(id: &str, source: &str, v: [[f64; 3]; 3]) -> Result<Value> {
    ensure!(
        v.iter().flatten().all(|p| p.is_finite()),
        "invalid triangle {id}"
    );
    let mut y = v.map(|p| p[1]);
    y.sort_by(f64::total_cmp);
    Ok(json!({
        "id":id, "source":source, "kind":"wall", "shape":"triangle",
        "vertices":v, "footprint":v.map(xz), "y":[y[0],y[2]], "support":false
    }))
}

#[derive(Default)]
struct Survey {
    obstacles: Vec<Value>,
    moving: Vec<Value>,
    parts: Vec<Value>,
    street_placements: Vec<Value>,
}

impl Survey {
    fn furniture(&mut self, entry: &KitEntry, items: &HouseItems) -> Result<()> {
        let plan = entry
            .interior
            .template
            .and_then(|id| items.plan(id))
            .context("missing plan for physical site")?;
        let pose = entry
            .interior
            .plan_pose
            .as_ref()
            .context("missing fitted pose")?;
        let walking = items.walking_colliders(plan, &entry.id, pose);
        let all = items.colliders(plan, &entry.id, pose);
        // The production accessor also appends yard boxes. Run it once
        // per placement for provenance, removing that shared suffix.
        let yard = crate::yards::plan_solids(&entry.id);
        let mut one = plan.clone();
        one.placements.clear();
        let mut static_boxes = Vec::new();
        let mut full_boxes = Vec::new();
        for p in &plan.placements {
            one.placements.clear();
            one.placements.push(p.clone());
            let mut boxes = items.colliders(&one, &entry.id, pose);
            ensure!(boxes.ends_with(&yard), "changed yard collision on {}", p.id);
            boxes.truncate(boxes.len() - yard.len());
            full_boxes.extend_from_slice(&boxes);
            let moving = items.chair_bounds(p).is_some();
            if !moving {
                static_boxes.extend_from_slice(&boxes);
            }
            for (i, b) in boxes.iter().enumerate() {
                let id = format!("item:{}/{}:{i}", entry.id, p.id);
                let source = if moving {
                    "house_items.colliders"
                } else {
                    "house_items.walking_colliders"
                };
                let mut value = solid(&id, source, "furniture", b)?;
                value["placement"] = json!(p.id);
                value["category"] = json!(p.asset);
                if moving {
                    self.moving.push(value);
                } else {
                    self.obstacles.push(value);
                }
            }

            // The static café parts have no driven nodes or yard offsets.
            // Preserve actual material ranges and transformed bounds without
            // treating decorative geometry as a collision volume.
            if p.state == "waiting"
                || plan.areas.iter().any(|a| a.id == p.room)
                || plan
                    .parts
                    .iter()
                    .any(|a| a.placement.as_deref() == Some(p.id.as_str()))
            {
                continue;
            }
            let state = house_items::resolve(
                &house_items::thing_name(&entry.id, &p.id),
                house_items::Thing::Item(p),
            );
            if !state.visible {
                continue;
            }
            let name = p.asset.strip_prefix("items/").unwrap_or(&p.asset);
            let Some(asset) = items.lib.get(name) else {
                continue;
            };
            let (linear, at) = house_items::item_transform(&state, p, pose);
            for (i, part) in asset.mesh.parts.iter().enumerate() {
                let offset = part.first_index as usize;
                let end = offset
                    .checked_add(part.index_count as usize)
                    .context("part overflow")?;
                let indices = asset
                    .mesh
                    .indices
                    .get(offset..end)
                    .context("invalid part range")?;
                if indices.is_empty() {
                    continue;
                }
                let mut lo = Vec3::MAX;
                let mut hi = Vec3::MIN;
                for &index in indices {
                    let vertex = asset
                        .mesh
                        .positions
                        .get(index as usize)
                        .context("invalid part index")?;
                    let v = at + linear * Vec3::from_array(*vertex);
                    ensure!(v.is_finite(), "nonfinite asset vertex on {}", p.id);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                self.parts.push(json!({
                    "id":format!("part:{}/{}:{i}",entry.id,p.id), "placement":p.id,
                    "asset":p.asset, "material":part.material, "moving":moving,
                    "first_index":offset, "index_count":indices.len(),
                    "origin":at.to_array(), "axes":linear.to_cols_array_2d(),
                    "min":lo.to_array(), "max":hi.to_array(),
                    "footprint":[[lo.x,lo.z],[hi.x,lo.z],[hi.x,hi.z],[lo.x,hi.z]],
                    "y":[lo.y,hi.y]
                }));
            }
        }
        static_boxes.extend_from_slice(&yard);
        full_boxes.extend_from_slice(&yard);
        ensure!(
            walking == static_boxes && all == full_boxes,
            "furniture collider coverage mismatch"
        );
        ensure!(!walking.is_empty(), "no installed walking colliders");
        for (i, b) in yard.iter().enumerate() {
            self.obstacles.push(solid(
                &format!("yard:{}:{i}", entry.id),
                "yards.plan_solids",
                "yard",
                b,
            )?);
        }
        Ok(())
    }

    fn tile(
        &mut self,
        center: [f64; 2],
        key: TileKey,
        source: &PropSolids,
        labels: &[(String, String)],
    ) -> Result<()> {
        let tile = source.tile(key, &[]);
        ensure!(
            !tile.incomplete,
            "unpublished prop tile {},{}",
            key.x,
            key.z
        );
        for (i, b) in tile.boxes.iter().enumerate() {
            let id = format!("prop:{},{}:{i}", key.x, key.z);
            let mut value = solid(&id, "street.prop_solids", "prop", b)?;
            if !nearby(center, &footprint(b)) {
                continue;
            }
            if let Some((placement, category)) = labels.get(i) {
                value["placement"] = json!(placement);
                value["category"] = json!(category);
            }
            if let Some(object) = tile
                .breakables
                .iter()
                .find(|o| o.boxes.contains(&(i as u32)))
            {
                let table = eo_player::breakaway::table();
                let kind = table
                    .kinds
                    .get(object.kind as usize)
                    .context("unmatched breakaway kind")?;
                value["category"] = json!(kind.name);
                value["breakaway"] = json!(object.index);
            }
            self.obstacles.push(value);
        }
        for (i, &v) in tile.triangles.iter().enumerate() {
            if nearby(center, &v.map(xz)) {
                let id = format!("prop_face:{},{}:{i}", key.x, key.z);
                self.obstacles.push(wall(&id, "street.prop_solids", v)?);
            }
        }
        Ok(())
    }
}

// Use only the stock model table, including the native aliases. The
// optional high-resolution catalogue, signal substitutions and live traffic
// belong to the full runtime. Never reinterpret a hero index as a tree slot.
fn stock(p: &Prop, lib: &PropLibrary) -> Option<GpuPropInstance> {
    let loaded = |slot: u32| {
        lib.models
            .get(slot as usize)
            .is_some_and(|m| m.meshes[0] != eo_render::props_lib::NONE)
    };
    let mut scale = p.scale;
    let model = match p.model {
        Model::Tree => {
            let species = eo_props::arbor::untag_variant(p.variant).0 as usize;
            if !lib.tree_species.is_empty() {
                slots::TREE_BASE + (species % lib.tree_species.len()) as u32
            } else {
                // The stock card uses these same default tree dimensions
                // when the optional species library is absent (props.rs).
                let [height, half] = lib
                    .tree_dims
                    .get(species % lib.tree_dims.len().max(1))
                    .copied()
                    .unwrap_or([9., 3.]);
                let crown = 2. * half * p.scale[0];
                scale = [crown, height * p.scale[1], crown];
                Model::Tree as u32
            }
        }
        Model::WallMeter
            if p.variant == eo_props::wall_meter::VARIANT_RECESSED
                && loaded(slots::WALL_METER_RECESSED) =>
        {
            slots::WALL_METER_RECESSED
        }
        Model::LampHistoric if p.variant == eo_props::GRANT_LAMP_VARIANT => slots::GRANT_LAMP,
        Model::LampEmbarcadero if loaded(slots::LAMP_EMBARCADERO) => slots::LAMP_EMBARCADERO,
        Model::LampEmbarcadero => Model::LampHistoric as u32,
        Model::SfAwssHydrant if loaded(slots::SF_AWSS_HYDRANT) => slots::SF_AWSS_HYDRANT,
        Model::SfAwssHydrant => Model::Hydrant as u32,
        Model::SfBigbellyBin if loaded(slots::SF_BIGBELLY_BIN) => slots::SF_BIGBELLY_BIN,
        Model::SfBigbellyBin => Model::WasteBin as u32,
        Model::EmbarcaderoTreeGrate => slots::EMBARCADERO_TREE_GRATE,
        Model::RecologyCartCluster => slots::RECOLOGY_CART_CLUSTER,
        Model::SfGamewellBox => slots::SF_GAMEWELL_BOX,
        Model::SfKioskJCDecaux => slots::SF_KIOSK_JCDECAUX,
        Model::SfCafeParklet => slots::SF_CAFE_PARKLET,
        Model::FerryCafePatio if p.variant == 0 => slots::FERRY_CAFE_PATIO,
        Model::FerryCafePatio => return None,
        m => m as u32,
    };
    loaded(model).then_some(GpuPropInstance {
        pos: p.pos.map(|v| v as f32),
        yaw: p.yaw as f32,
        scale,
        model,
        variant: match p.model {
            Model::SignPost => 0,
            Model::Tree => eo_props::arbor::untag_variant(p.variant).0 as u32,
            _ => p.variant as u32,
        },
        lamp: 0,
        slope: match p.model {
            Model::TactilePad => (p.variant as f32 - 1000.) / 1000.,
            Model::TreeBasin => eo_props::basins::slope_of(p.variant) as f32,
            _ => 0.,
        },
        pad: if p.model == Model::SignPost && p.variant != 0 {
            crate::props::vegetation::pack_grad(eo_props::signs::unpack_post_lean_variant(
                p.variant,
            ))
        } else {
            0
        },
    })
}

// The same stock LOD0 faces as PropSolids, with vertex colors and
// base materials. Stream only triangles, never a second city mesh.
const VISUAL_RADIUS: f32 = 34.;
const SIDES: usize = 64;
type Rgb = [u8; 3];

struct Visual {
    xyz: BufWriter<File>,
    rgb: BufWriter<File>,
    center: Vec2,
    planes: [Vec2; SIDES],
    faces: usize,
    ranges: Vec<Value>,
}

fn placed(i: &GpuPropInstance, p: [f32; 3]) -> Vec3 {
    // props_instance.wgsl pr_local / pr_world, static model at rest:
    // scale, pad grade, yaw, then the sign-post shear in world axes.
    let [x, mut y, z] = (Vec3::from_array(p) * Vec3::from_array(i.scale)).to_array();
    if i.model == Model::TactilePad as u32 || i.model == Model::TreeBasin as u32 {
        y += z * i.slope;
    }
    let (s, c) = i.yaw.sin_cos();
    let mut r = Vec3::new(c * x + s * z, y, -s * x + c * z);
    if i.model == Model::SignPost as u32 {
        let unpack = |v: u32| ((v as i16 as f32) / 32767.).max(-1.) * 4.;
        r.x += y * unpack(i.pad);
        r.z += y * unpack(i.pad >> 16);
    }
    Vec3::from_array(i.pos) + r
}

fn color(lib: &PropLibrary, v: [PropVertex; 3]) -> Result<Rgb> {
    use eo_render::props_lib::{ALBEDO_RES, BIG_RES, P_BIG, P_TEX};
    let m = lib
        .materials
        .get(v[0].material as usize)
        .context("invalid prop material")?;
    let linear = |byte: u8| {
        let c = byte as f32 / 255.;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    // A single albedo sample at the triangle's UV centroid. No lighting,
    // animated signals or weather colors are baked into the playback.
    let mut texel = [255; 3];
    if m.flags & P_TEX != 0 && m.layer >= 0 {
        let layer = m.layer as usize;
        let (rgba, n) = if m.flags & P_BIG != 0 {
            (lib.big_layers.get(layer), BIG_RES as usize)
        } else {
            (
                lib.layers.get(layer).map(|image| &image[0]),
                ALBEDO_RES as usize,
            )
        };
        if let Some(rgba) = rgba {
            let tex = |a: usize| {
                let sum = v.iter().map(|vert| vert.uv[a] as usize).sum::<usize>();
                (sum * n / (3 * 65535)).min(n - 1)
            };
            let index = 4 * (tex(1) * n + tex(0));
            if let Some(rgb) = rgba.get(index..index + 3) {
                texel.copy_from_slice(rgb);
            }
        }
    }
    Ok(std::array::from_fn(|a| {
        let tint = v.iter().map(|vert| linear(vert.color[a])).sum::<f32>() / 3.;
        let x = (tint * m.base[a] * linear(texel[a])).clamp(0., 1.);
        let s = if x <= 0.0031308 {
            x * 12.92
        } else {
            1.055 * x.powf(1. / 2.4) - 0.055
        };
        (s * 255.).round() as u8
    }))
}

impl Visual {
    fn new(dir: &Path, center: [f64; 2]) -> Result<Self> {
        Ok(Self {
            xyz: BufWriter::new(File::create(dir.join("props.xyz.f32"))?),
            rgb: BufWriter::new(File::create(dir.join("props.rgb.u8"))?),
            center: Vec2::new(center[0] as f32, center[1] as f32),
            planes: std::array::from_fn(|i| {
                let angle = (i as f32 + 0.5) * std::f32::consts::TAU / SIDES as f32;
                Vec2::new(angle.cos(), angle.sin())
            }),
            faces: 0,
            ranges: Vec::new(),
        })
    }

    fn face(&mut self, points: [Vec3; 3], rgb: Rgb) -> Result<()> {
        let [a, b, c] = points;
        if (b - a).cross(c - a).length_squared() == 0. {
            return Ok(());
        }
        for point in points {
            for component in point.to_array() {
                self.xyz.write_all(&component.to_le_bytes())?;
            }
        }
        self.rgb.write_all(&rgb)?;
        self.faces += 1;
        Ok(())
    }

    fn triangle(&mut self, points: [Vec3; 3], rgb: Rgb) -> Result<()> {
        ensure!(points.iter().all(|p| p.is_finite()), "invalid prop vertex");
        let half = VISUAL_RADIUS * (std::f32::consts::PI / SIDES as f32).cos();
        let local = points.map(|p| Vec2::new(p.x, p.z) - self.center);
        if local.iter().all(|p| p.length_squared() <= half * half) {
            return self.face(points, rgb);
        }
        let lo = local[0].min(local[1]).min(local[2]);
        let hi = local[0].max(local[1]).max(local[2]);
        if lo.max(-hi).max(Vec2::ZERO).length_squared() > VISUAL_RADIUS * VISUAL_RADIUS {
            return Ok(());
        }
        // Match site_mesh's inscribed clipping, keeping long faces that
        // reach the camera from outside the requested radius.
        let mut polygon = points.to_vec();
        let mut next = Vec::with_capacity(8);
        for normal in self.planes {
            let distance = |p: Vec3| half - normal.dot(Vec2::new(p.x, p.z) - self.center);
            next.clear();
            let mut a = *polygon.last().unwrap();
            let mut da = distance(a);
            for &b in &polygon {
                let db = distance(b);
                if (da >= 0.) != (db >= 0.) {
                    next.push(a.lerp(b, da / (da - db)));
                }
                if db >= 0. {
                    next.push(b);
                }
                a = b;
                da = db;
            }
            if next.len() < 3 {
                return Ok(());
            }
            std::mem::swap(&mut polygon, &mut next);
        }
        for j in 2..polygon.len() {
            self.face([polygon[0], polygon[j - 1], polygon[j]], rgb)?;
        }
        Ok(())
    }

    fn prop(
        &mut self,
        lib: &PropLibrary,
        i: &GpuPropInstance,
        placement: &str,
        category: &str,
        collision: &[String],
    ) -> Result<()> {
        let model = &lib.models[i.model as usize];
        let mesh_id = model.meshes[0];
        let mesh = lib
            .meshes
            .get(mesh_id as usize)
            .context("invalid prop mesh")?;
        let center = placed(i, model.center);
        let reach = model.radius
            * Vec3::from_array(i.scale).abs().max_element()
            * (1.
                + i.slope.abs()
                + if i.model == Model::SignPost as u32 {
                    0.04
                } else {
                    0.
                });
        if (Vec2::new(center.x, center.z) - self.center).length() > VISUAL_RADIUS + reach {
            return Ok(());
        }
        let first = self.faces;
        for (offset, count) in [(mesh.first, mesh.count), (mesh.cut_first, mesh.glass_count)] {
            let start = offset as usize;
            let end = start
                .checked_add(count as usize)
                .context("prop index range overflow")?;
            let indices = lib
                .indices
                .get(start..end)
                .context("invalid prop index range")?;
            ensure!(indices.len() % 3 == 0, "partial prop triangle");
            for tri in indices.chunks_exact(3) {
                let mut v = [PropVertex::default(); 3];
                for (j, &index) in tri.iter().enumerate() {
                    let n = usize::try_from(i64::from(mesh.base_vertex) + i64::from(index))?;
                    v[j] = *lib.vertices.get(n).context("invalid prop vertex index")?;
                }
                self.triangle(v.map(|p| placed(i, p.pos)), color(lib, v)?)?;
            }
        }
        if self.faces > first {
            self.ranges.push(json!({
                "first":first,"count":self.faces-first,"role":"prop","building":null,
                "material":category,"category":category,"placement":placement,"collision_ids":collision,
                "model_slot":i.model,"mesh":mesh_id,"origin":i.pos,"scale":i.scale,"yaw":i.yaw,
                "slope":i.slope,"pad":i.pad,"variant":i.variant
            }));
        }
        Ok(())
    }

    fn finish(mut self, dir: &Path, entry: &KitEntry) -> Result<()> {
        self.xyz.flush()?;
        self.rgb.flush()?;
        let data = json!({
            "version":1,"building":entry.id,"building_index":entry.building,
            "plan":entry.interior.template,"space":"world_xyz_metres","up":"Y",
            "radius_m":VISUAL_RADIUS,"clip_sides":SIDES,"triangles":self.faces,
            "xyz":"props.xyz.f32","rgb":"props.rgb.u8","xyz_stride_bytes":36,"rgb_stride_bytes":3,
            "ranges":self.ranges,"cutaway_hide":[],"diagnostic_only":[],"omitted_buildings":[],
            "sources":{"prop":"stock LOD0 opaque and glass triangles, material base, vertex tint and centroid texture"},
            "limits":["No alpha-tested foliage, live signals, vehicle bodies, weather or optional street overlays.",
                      "Collision links name walking boxes, not replacement meshes. Empty links include overhead and non-solid parts."]
        });
        fs::write(dir.join("props.json"), serde_json::to_vec_pretty(&data)?)?;
        Ok(())
    }
}

fn street_props(
    dir: &Path,
    entry: &KitEntry,
    out: &mut Survey,
    paths: &eo_data::DataPaths,
    street: &Arc<StreetWorld>,
    center: [f64; 2],
) -> Result<Value> {
    let min = TileKey::of(center[0] - RADIUS, center[1] - RADIUS);
    let max = TileKey::of(center[0] + RADIUS, center[1] + RADIUS);
    let keys: Vec<_> = (min.x..=max.x)
        .flat_map(|x| (min.z..=max.z).map(move |z| TileKey { x, z }))
        .collect();
    let tiles: Vec<_> = keys.iter().map(|k| [k.x, k.z]).collect();
    if let Some(live) = crate::solids::prop_solids().get() {
        for key in keys {
            out.tile(center, key, live, &[])?;
        }
        return Ok(json!({"mode":"published","tiles":tiles}));
    }
    if std::env::var("EO_SPATIAL_STREET_PROPS").as_deref() != Ok("1") {
        return Ok(json!({"mode":"disabled","tiles":[],"requested_tiles":tiles}));
    }
    let ca = eo_data::CaStandards::load(paths)?;
    let standards = eo_props::Standards::load(&ca)?;
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces")?;
    let world = PropsWorld::new(
        street.clone(),
        Arc::new(eo_props::JsProps::load()?),
        standards,
    );
    let lib = PropLibrary::cook(&paths.repo_root, &world.js, lens)?;
    let solids = PropSolids::new(&lib);
    let mut visual = Visual::new(dir, center)?;
    let mut skipped = std::collections::BTreeMap::new();
    for key in keys {
        let id = (key.x, key.z);
        let plan = world.plan_tile(id);
        let mut instances = Vec::new();
        let mut labels = Vec::new();
        let mut singular = Vec::new();
        let ground = |x, z| world.ground(x, z);
        for (i, p) in plan.props.iter().enumerate() {
            let instance = stock(p, &lib);
            let category = format!("{:?}", p.model);
            let placement = format!("placement:{},{}:{i}", key.x, key.z);
            let mut relevant = nearby(center, &[xz(p.pos)]);
            if let Some(instance) = instance {
                instances.push(instance);
                let mut collision = Vec::new();
                // Isolate the same published profiles for provenance, never
                // to replace the aggregate tile. Breakaway groups can merge
                // plates with posts, in which case only group IDs are sound.
                if !eo_player::breakaway::breakaway_props() {
                    solids.publish(id, &[instance], std::iter::empty(), ground);
                    let individual = solids.tile(key, &[]);
                    for (offset, b) in individual.boxes.iter().enumerate() {
                        if nearby(center, &footprint(b)) {
                            collision.push(format!(
                                "prop:{},{}:{}",
                                key.x,
                                key.z,
                                singular.len() + offset
                            ));
                        }
                    }
                    relevant |= individual
                        .boxes
                        .iter()
                        .any(|b| nearby(center, &footprint(b)));
                    labels.extend(
                        individual
                            .boxes
                            .iter()
                            .map(|_| (placement.clone(), category.clone())),
                    );
                    singular.extend(individual.boxes);
                }
                visual.prop(&lib, &instance, &placement, &category, &collision)?;
            }
            if relevant {
                if instance.is_none() {
                    *skipped.entry(category.clone()).or_insert(0usize) += 1;
                }
                out.street_placements.push(json!({
                    "id":placement,
                    "category":category,"origin":p.pos,"yaw":p.yaw,"scale":p.scale,
                    "variant":p.variant,"model_slot":instance.map(|m| m.model)
                }));
            }
        }
        let scale = eo_data::groundscale::vehicles();
        let cars = plan.parked.iter().filter_map(|car| {
            let spec = world.js.spec(&car.spec)?;
            let (front, rear, track) = crate::props::parked_wheel_footprint(Some(spec), scale);
            let [x, y, z] = car.pos;
            let (ground, _) =
                crate::props::parked_car_pose(x, y, z, car.yaw, front, rear, track, |x, z, h| {
                    world.street.carriageway_near(x, z, h)
                });
            Some((
                car.pos,
                ground as f32 as f64,
                car.yaw,
                [spec.length * scale, spec.width * scale, spec.height * scale],
            ))
        });
        solids.publish(id, &instances, cars, ground);
        let combined = solids.tile(key, &[]);
        ensure!(
            combined.boxes.starts_with(&singular),
            "unmatched prop profile order"
        );
        out.tile(center, key, &solids, &labels)?;
    }
    visual.finish(dir, entry)?;
    Ok(json!({
        "mode":"base_cpu", "tiles":tiles, "skipped_nearby":skipped,
        "visual":"props.json",
        "missing_assets":lib.missing,"parked_boxes":crate::solids::parked_car_boxes(),
        "scope":"stock model profiles on plan_tile placements; no live traffic, optional overlays or runtime filtering"
    }))
}

pub(super) fn export(
    dir: &Path,
    paths: &eo_data::DataPaths,
    street: &Arc<StreetWorld>,
    entry: &KitEntry,
    items: &HouseItems,
) -> Result<()> {
    let layout = crate::shops::venue(entry).context("missing shop layout")?;
    let center = xz(layout.door_center);
    ensure!(
        center.iter().all(|v| v.is_finite())
            && entry.floor.is_finite()
            && layout.building_id == entry.id
            && (layout.floor_y - entry.floor).abs() < 1e-6,
        "unmatched building or floor"
    );
    let mut out = Survey::default();
    for (i, &face) in entry.barrier.iter().enumerate() {
        out.obstacles.push(wall(
            &format!("barrier:{}:{i}", entry.id),
            "entry.barrier",
            face,
        )?);
    }
    out.furniture(entry, items)?;
    let mut leaf = solid(
        &format!("leaf:{}", entry.id),
        "entry.leaf",
        "door",
        &SolidBox {
            center: entry.leaf_centre,
            half: entry.leaf_half,
            yaw: entry.leaf_yaw,
            support: false,
        },
    )?;
    leaf["hinge"] = json!(entry.hinge);
    leaf["swing"] = json!(entry.swing);
    out.moving.push(leaf);
    fs::create_dir_all(dir)?;
    let coverage = street_props(dir, entry, &mut out, paths, street, center)?;
    let data = json!({
        "schema":1, "building":entry.id, "building_index":entry.building,
        "center":center,"floor_y":entry.floor,"radius_m":RADIUS,"space":"world_xyz_metres",
        "obstacles":out.obstacles,"moving":out.moving,"parts":out.parts,
        "street_placements":out.street_placements,"coverage":{"street_props":coverage},
        "limits":[
            "All shop barriers and walking boxes. Street radius is an AABB broad phase over intersecting tiles.",
            "Moving is the closed leaf and authored chair positions, not permanent blockers.",
            "Parts are visual bounds for visible unsplit indoor assets only. Street placements are provenance, not collision.",
            "No neighbouring building prisms, other shops, walk support, pedestrians or live vehicles."
        ]
    });
    fs::write(dir.join("obstacles.json"), serde_json::to_vec(&data)?)?;
    Ok(())
}

#[test]
fn projected_boxes_and_vertical_faces_keep_the_native_axes() {
    let b = SolidBox {
        center: [5., 2., 10.],
        half: [1., 2., 3.],
        yaw: std::f64::consts::FRAC_PI_2,
        support: false,
    };
    let corners = footprint(&b);
    assert!((corners[0][0] - 2.).abs() < 1e-12 && (corners[0][1] - 11.).abs() < 1e-12);
    assert!(nearby([67.9, 10.], &corners));
    assert!(!nearby([68.1, 10.], &corners));
    let wall = wall(
        "a",
        "entry.barrier",
        [[1., 2., 3.], [1., 4., 3.], [5., 2., 3.]],
    )
    .unwrap();
    assert_eq!(wall["y"], json!([2., 4.]));
    assert_eq!(wall["footprint"], json!([[1., 3.], [1., 3.], [5., 3.]]));
}
