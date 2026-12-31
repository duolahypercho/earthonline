//! Plant only the accepted street-tree records. Coordinates in the sidecar
//! and prop inventory are local east, north, up; native world is east, up, south.
use anyhow::{Context, Result, ensure};
use eo_props::{StreetRandom, eztree};
use eo_render::{
    props::GpuPropInstance,
    props_lib::{NONE, PropLibrary},
    props_lib2::{OH_BASE, TREE_BASE},
};
use eo_street::sandbox::Patch;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub struct Forms {
    items: Vec<Form>,
}
struct Form {
    top: f64,
    root: f64,
    foliage: f64,
    raised: u32,
}
const LIFT: f64 = 0.61;
// Keep the full native meshes, material IDs, UVs and wind weights. Stretch
// stem height below the first leaves and compress the crown above it. The
// lowest foliage moves while the root and total planted height stay fixed.
fn raise(lib: &mut PropLibrary, source: u32, target: u32, top: f64, first_leaf: f64) -> Result<()> {
    ensure!(
        target < OH_BASE && lib.models[target as usize].meshes[0] == NONE,
        "no spare native tree slot"
    );
    let mut model = lib.models[source as usize];
    let new_line = (top * LIFT).max(first_leaf);
    let high = (top - new_line) / (top - first_leaf);
    ensure!(high > 0., "invalid crown profile");
    for slot in &mut model.meshes[..3] {
        let mut mesh = lib.meshes[*slot as usize];
        let range = mesh.first as usize..(mesh.cut_first + mesh.cut_count) as usize;
        let count = lib.indices[range]
            .iter()
            .copied()
            .max()
            .context("empty tree")? as usize
            + 1;
        let base = mesh.base_vertex as usize;
        let mut vertices = lib.vertices[base..base + count].to_vec();
        let stem = mesh.first as usize..(mesh.first + mesh.count) as usize;
        let root = lib.indices[stem.clone()]
            .iter()
            .map(|&i| vertices[i as usize].pos[1])
            .reduce(f32::min)
            .unwrap_or(0.);
        let low = (new_line - f64::from(root)) / (first_leaf - f64::from(root));
        ensure!(low.is_finite() && low > 0., "invalid native stem");
        for vertex in &mut vertices {
            let y = f64::from(vertex.pos[1]);
            let scale = if y < first_leaf { low } else { high };
            vertex.pos[1] = if y < first_leaf {
                (f64::from(root) + (y - f64::from(root)) * low) as f32
            } else {
                (new_line + (y - first_leaf) * high) as f32
            };
            let mut normal = [0.; 3];
            for (n, s) in normal.iter_mut().zip(vertex.normal) {
                *n = f64::from(s);
            }
            normal[1] /= scale;
            let len = normal.iter().map(|n| n * n).sum::<f64>().sqrt();
            if len > 0. {
                for (n, s) in normal.iter().zip(vertex.normal.iter_mut()) {
                    *s = (127. * n / len).round() as i8;
                }
            }
        }
        let cut = mesh.cut_first as usize..(mesh.cut_first + mesh.cut_count) as usize;
        let leaf_min = lib.indices[cut]
            .iter()
            .map(|&i| vertices[i as usize].pos[1])
            .reduce(f32::min)
            .context("missing leaf cards")?;
        ensure!(
            f64::from(leaf_min) + 1e-5 >= new_line,
            "raised foliage missed the clearance plane"
        );
        if let Some(y) = lib.indices[stem]
            .iter()
            .map(|&i| vertices[i as usize].pos[1])
            .reduce(f32::min)
        {
            ensure!((y - root).abs() < 1e-5, "raised stem moved");
        }
        mesh.base_vertex = lib.vertices.len() as i32;
        lib.vertices.extend(vertices);
        *slot = lib.meshes.len() as u32;
        lib.meshes.push(mesh);
    }
    lib.models[target as usize] = model;
    Ok(())
}
impl Forms {
    pub fn cook(lib: &mut PropLibrary, ez: &eztree::EzLibrary) -> Result<Self> {
        ensure!(
            !lib.tree_species.is_empty() && lib.tree_species.len() == lib.tree_dims.len(),
            "missing tree library"
        );
        let mut items = Vec::new();
        let species_names = lib.tree_species.clone();
        for (i, species) in species_names.iter().enumerate() {
            let mode = eztree::StreetTreeMode::default();
            let model = lib.models[(TREE_BASE + i as u32) as usize];
            let mut top = 0f64;
            let mut foliage = f64::INFINITY;
            for (lod, mesh) in model.meshes[..3].iter().enumerate() {
                ensure!(*mesh != NONE, "missing {species} tier {lod}");
                let mesh = lib.meshes[*mesh as usize];
                ensure!(
                    mesh.count + mesh.cut_count > 0 && (lod == 2 || mesh.count > 0),
                    "missing native geometry on {species} lod {lod}"
                );
                let src = ez.street_tree(i, lod != 0, lod == 2, mode)?;
                let m = &src.mesh;
                for &v in &m.indices {
                    let y = f64::from(m.positions[v as usize][1]);
                    if lod == 0 {
                        top = top.max(y);
                    }
                    if m.part[v as usize] != 0 {
                        foliage = foliage.min(y);
                    }
                }
            }
            let root = ez.street_tree_trunk_radius(i, 0, mode)?;
            ensure!(
                top > 0. && root > 0. && foliage > 0.,
                "invalid {species} bounds"
            );
            let source = TREE_BASE + i as u32;
            let raised = source + species_names.len() as u32;
            raise(lib, source, raised, top, foliage)?;
            items.push(Form {
                top,
                root,
                foliage,
                raised,
            });
            println!(
                "native tree {species}: {top:.2} m, root {root:.3} m, lowest foliage {foliage:.2} m"
            );
        }
        Ok(Self { items })
    }
}

fn sightline(props: &[Value], x: f64, y: f64) -> Result<(bool, f64)> {
    let mut trim = 0.;
    for post in props {
        let sign = post["kind"] == "sign";
        let signal = post["kind"] == "signal_mast_arm" || post["kind"] == "signal_pole";
        if !sign && !signal {
            continue;
        }
        let [a, b, _]: [f64; 3] = serde_json::from_value(post["pos_xyz"].clone())?;
        let (dx, dy) = (x - a, y - b);
        let d = dx.hypot(dy);
        if signal && d < 1.7 {
            return Ok((true, 3.8));
        }
        if !sign || d > 12. {
            continue;
        }
        for plate in post["plates"].as_array().context("missing plate")? {
            let [nx, ny]: [f64; 2] = serde_json::from_value(plate["face"].clone())?;
            let [w, h]: [f64; 2] = serde_json::from_value(plate["size"].clone())?;
            let front = nx * dx + ny * dy;
            let side = (ny * dx - nx * dy).abs();
            let safety = matches!(
                plate["category"].as_str(),
                Some("STOP" | "ALL WAY" | "YIELD")
            );
            let (clear, reach, buffer) = if safety {
                (2.45, 11., 0.93)
            } else {
                (1.32, 5.5, 0.47)
            };
            if d < clear || (front > 0. && front < reach && side < w * 0.5 + buffer) {
                return Ok((true, 3.8));
            }
            if d < 3.4 {
                let top = plate["center_m"].as_f64().context("plate center")? + h * 0.5 + 0.38;
                trim = f64::max(trim, top);
            }
        }
    }
    Ok((false, trim))
}

pub fn add(
    instances: &mut Vec<GpuPropInstance>,
    patch: &Patch,
    lib: &PropLibrary,
    forms: &Forms,
    folder: &Path,
) -> Result<Value> {
    let path = folder.join("placed_trees.json");
    let selected = path.try_exists()?;
    let mut accepted = BTreeMap::<String, Value>::new();
    if selected {
        let data: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        for row in data["trees"].as_array().context("missing tree selection")? {
            let id = row["id"].as_str().context("missing tree ID")?;
            ensure!(
                accepted.insert(id.to_owned(), row.clone()).is_none(),
                "duplicate tree {id}"
            );
        }
    }
    let props = patch.furniture["props"]
        .as_array()
        .context("missing prop records")?;
    let mut planted: Vec<[f64; 2]> = vec![];
    let mut species = BTreeMap::new();
    let mut skipped = 0;
    let mut surveyed = 0;
    let mut blocked = 0;
    let mut raised = 0;
    let mut height_adjusted = 0;
    let mut min_walk = f64::INFINITY;
    let mut min_foliage = f64::INFINITY;
    for source in props.iter().filter(|p| p["kind"] == "tree") {
        let id = source["id"].as_str().context("tree ID")?;
        let record = if selected {
            let Some(item) = accepted.remove(id) else {
                skipped += 1;
                continue;
            };
            item
        } else {
            source.clone()
        };
        let [e, n, h]: [f64; 3] = serde_json::from_value(record["pos_xyz"].clone())?;
        let height = record["height_m"].as_f64().context("tree height")?;
        let radius = source["radius_m"].as_f64().context("tree radius")?;
        let [sx, sy, _]: [f64; 3] = serde_json::from_value(source["pos_xyz"].clone())?;
        ensure!(
            (sx - e).hypot(sy - n) < 0.001,
            "tree {id} has moved from the surveyed seat"
        );
        ensure!(
            height.is_finite() && height > 0. && radius > 0.,
            "invalid size for {id}"
        );
        let [x, y, z] = [
            patch.origin[0] + e,
            patch.origin[1] + h,
            patch.origin[2] - n,
        ];
        let walk = patch
            .camera
            .iter()
            .map(|c| (x - f64::from(c[0])).hypot(z - f64::from(c[2])))
            .reduce(f64::min)
            .context("missing walking path")?;
        let spaced = planted
            .iter()
            .all(|q| (e - q[0]).hypot(n - q[1]) >= 2.8 - 0.001);
        let (blocks, clearance) = sightline(props, e, n)?;
        let subtype = source["subtype"].as_str().context("tree type")?;
        let generated = subtype == "rulebook_street_tree";
        if !selected && (walk < 1.85 || !spaced || (generated && blocks)) {
            skipped += 1;
            continue;
        }
        ensure!(
            !generated || !blocks,
            "selected generator tree {id} blocks a sign or signal"
        );
        let mut draw = StreetRandom::new(id);
        let genus = subtype.split_whitespace().next().unwrap_or_default();
        let variant =
            match eztree::species_tree_variant(genus, Some(subtype), forms.items.len(), None) {
                Some(i) => i,
                None => eztree::street_tree_variant_for(
                    draw.next(),
                    forms.items.len(),
                    None,
                    None,
                    None,
                )?,
            };
        let form = &forms.items[variant];
        ensure!(
            form.foliage.is_finite(),
            "no foliage on {} for {id}",
            lib.tree_species[variant]
        );
        let clearance = clearance.max(2.62);
        // The source packet records the original tree size. When an
        // unselected short planting would obstruct a panel, follow the
        // reference dressing's minimum tree height. Accepted heights win.
        let height = if !selected && height * LIFT - 0.06 < clearance {
            height_adjusted += 1;
            height.max(7.4)
        } else {
            height
        };
        let sy = height / form.top;
        let sx = (radius / form.root).clamp(sy * 0.65, sy * 1.15);
        let yaw = source["yaw_rad"].as_f64().unwrap_or(0.) + draw.next() * std::f64::consts::TAU;
        let lift = form.foliage * sy - 0.06 < clearance;
        let lowest = if lift {
            raised += 1;
            height * LIFT - 0.06
        } else {
            form.foliage * sy - 0.06
        };
        min_foliage = min_foliage.min(lowest);
        if lowest + 0.001 < clearance {
            blocked += 1;
        }
        let instance = GpuPropInstance {
            model: if lift {
                form.raised
            } else {
                TREE_BASE + variant as u32
            },
            pos: [x as f32, (y - 0.06) as f32, z as f32],
            scale: [sx as f32, sy as f32, sx as f32],
            yaw: yaw as f32,
            variant: variant as u32,
            ..Default::default()
        };
        ensure!(
            (f64::from(instance.pos[1]) + f64::from(instance.scale[1]) * form.top + 0.06
                - y
                - height)
                .abs()
                < 0.001,
            "tree height mismatch {id}"
        );
        min_walk = min_walk.min(walk);
        planted.push([e, n]);
        if !generated {
            surveyed += 1;
        }
        *species
            .entry(lib.tree_species[variant].clone())
            .or_insert(0usize) += 1;
        instances.push(instance);
    }
    ensure!(
        accepted.is_empty(),
        "unknown tree IDs in {}",
        path.display()
    );
    let result = json!({"selected":selected,"trees":planted.len(),"surveyed":surveyed,"skipped":skipped,
        "min_walk_m":min_walk,"min_foliage_m":min_foliage,"raised_crowns":raised,"clearance_conflicts":blocked,"height_adjusted":height_adjusted,"species":species});
    println!("native street trees: {result}");
    Ok(result)
}

/// Far canopy anchors are already selected by the land-cover cook and
/// cleared against distant roads and lots. Use the normal vegetation LODs.
pub(super) fn canopy(
    instances: &mut Vec<GpuPropInstance>,
    forms: &Forms,
    origin: [f64; 3],
    samples: &[[i32; 4]],
) -> Result<()> {
    ensure!(!forms.items.is_empty(), "empty native tree forms");
    for &[e, n, up, height] in samples {
        let seed = (e as u32).wrapping_mul(2654435761) ^ (n as u32).rotate_left(15);
        let variant = seed as usize % forms.items.len();
        let size = height as f32 * 0.001 / forms.items[variant].top as f32;
        ensure!(size.is_finite() && size > 0., "invalid canopy scale");
        instances.push(GpuPropInstance {
            model: TREE_BASE + variant as u32,
            variant: variant as u32,
            pos: [
                (origin[0] + e as f64 * 0.001) as f32,
                (origin[1] + up as f64 * 0.001) as f32,
                (origin[2] - n as f64 * 0.001) as f32,
            ],
            scale: [size; 3],
            yaw: seed as f32 / u32::MAX as f32 * std::f32::consts::TAU,
            ..Default::default()
        });
    }
    Ok(())
}
