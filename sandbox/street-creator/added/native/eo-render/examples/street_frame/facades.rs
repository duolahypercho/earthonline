//! Opt-in patch facades. Cook through the city's kit pipeline, then attach
//! one resident rung per building to the example's existing static buffers.
#[path = "facades/public_walk.rs"]
pub(super) mod public_walk;
#[path = "facades/clearance.rs"]
mod clearance;
#[path = "facades/openings.rs"]
mod openings;
#[path = "facades/regions.rs"]
mod regions;
use super::Geometry;
use anyhow::{Context, Result, ensure};
use eo_assets::KitLibrary;
use eo_kit::{
    city::KitCity,
    pipeline::{KitWorld, SourceRecord, loaded_record},
    street::{OcclusionIndex, StreetIndex},
};
use eo_render::{
    authored::{F_GLASS, GpuLodGroup, MaterialTable},
    kit::{self, CookContext, KitSet, KitTile},
    scene::{GpuObject, ObjectKind, skirt_quads_cut},
};
use eo_street::sandbox::Patch;
use glam::Vec3;
use serde_json::Value;
use std::sync::Arc;

// Invert the export's east/north axes only once, at the patch boundary.
fn game_xz(origin: [f64; 3], [east, north]: [f64; 2]) -> [f64; 2] {
    [origin[0] + east, origin[2] - north]
}

pub(super) fn walk_height(triangles: &[[[f64; 3]; 3]], point: [f64; 2]) -> Option<f64> {
    let mut result = None;
    for [a, b, c] in triangles {
        let [x, y] = point;
        let dx = x - a[0];
        let dy = y - a[1];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let ac = [c[0] - a[0], c[1] - a[1]];
        let det = ab[0] * ac[1] - ab[1] * ac[0];
        if det.abs() < 1e-10 {
            continue;
        }
        let u = (dx * ac[1] - dy * ac[0]) / det;
        let v = (dy * ab[0] - dx * ab[1]) / det;
        if u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 {
            let h = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
            result = Some(result.map_or(h, |old: f64| old.max(h)));
        }
    }
    result
}

fn street_index(patch: &Patch) -> Result<StreetIndex> {
    // Patch keeps its source private, but its serialized snapshot is the
    // same payload that the street adapter consumes. Only index its ways.
    let snapshot = serde_json::to_value(patch)?;
    let ways = snapshot["source"]["ways"]
        .as_array()
        .context("missing source ways")?;
    let ways = ways
        .iter()
        .map(|way| {
            let highway = way["highway"].as_str().context("missing highway")?;
            let points: Vec<[f64; 2]> = serde_json::from_value(way["points"].clone())?;
            Ok((highway, points))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(StreetIndex::build(
        ways.iter().map(|(kind, points)| (*kind, points.as_slice())),
    ))
}

fn palette(materials: &mut MaterialTable) -> Result<(u32, Vec<String>)> {
    let library = KitLibrary::load()?;
    if materials.layers.is_empty() {
        return Ok(materials.register_kit_palette(&library));
    }
    let mut names = library.specs.keys().cloned().collect::<Vec<_>>();
    names.sort();
    let base = materials
        .by_name(&names[0])
        .context("missing registered kit palette")?;
    ensure!(
        materials
            .names
            .get(base as usize..base as usize + names.len())
            == Some(names.as_slice()),
        "kit palette is not contiguous"
    );
    Ok((base, names))
}

fn record(patch: &Patch, row: &Value) -> Result<eo_kit::pipeline::LoadedRecord> {
    let key = row["id"].as_str().context("missing building id")?;
    let local: Vec<[f64; 2]> = serde_json::from_value(row["footprint_xy"].clone())?;
    ensure!(local.len() >= 3, "short footprint {key}");
    let points = local
        .iter()
        .flat_map(|p| game_xz(patch.origin, *p))
        .collect::<Vec<_>>();
    let height = row["height_m"]
        .as_f64()
        .context("missing building height")?;
    ensure!(
        height.is_finite() && height > 0.0,
        "invalid height on {key}"
    );
    let building = match row["use_type"].as_str() {
        Some("parking-garage") => "parking",
        Some("mixed-use") => "commercial",
        Some("unknown") | None => "yes",
        Some(tag) => tag,
    };
    let src = SourceRecord {
        key,
        points: &points,
        building,
        amenity: "",
        name: "",
        levels: row["floors"].as_f64(),
        height_raw: Some(height),
        area_raw: None,
        height,
    };
    Ok(loaded_record(&src, Vec::new()))
}

fn install_frontage(patch: &Patch) {
    let approaches = patch.frontage.entrances.clone();
    let origin = patch.origin;
    let picker: eo_kit::pipeline::FrontPick = Arc::new(move |input| {
        let entries = approaches.get(&input.rec.key)?;
        let mut best = None;
        for entry in entries {
            if entry.kind == "garage" {
                continue;
            }
            let [x, z] = game_xz(origin, entry.at);
            for edge in &input.frame.edges {
                if edge.length < 1.5 {
                    continue;
                }
                let facing = edge.n.x * entry.out[0] - edge.n.z * entry.out[1];
                if facing < 0.8 {
                    continue;
                }
                let dx = x - edge.start.x;
                let dz = z - edge.start.z;
                let along = dx * edge.u.x + dz * edge.u.z;
                if along < -0.25 || along > edge.length + 0.25 {
                    continue;
                }
                let distance = (dx * edge.n.x + dz * edge.n.z).abs();
                if distance > 1.0 {
                    continue;
                }
                let score = distance + (1.0 - facing) + 0.15 / edge.length;
                if best.is_none_or(|(prior, _)| score < prior) {
                    best = Some((score, edge.index));
                }
            }
        }
        best.map(|(_, index)| eo_kit::street::FrontChoice {
            index,
            source: "street",
            distance: input.front.distance,
            occluded: input.front.occluded,
        })
    });
    eo_kit::pipeline::set_front_pick(picker, "patch-frontage".into());
}

fn entry_height(patch: &Patch, at: [f64; 2], out: [f64; 2]) -> Option<f64> {
    [0.0, 0.05, 0.15].into_iter().find_map(|reach| {
        let point = [at[0] + reach * out[0], at[1] + reach * out[1]];
        walk_height(&patch.frontage.triangles, point)
    })
}

fn patch_entries(
    patch: &Patch,
) -> std::collections::BTreeMap<String, Vec<eo_kit::patch_entries::Entry>> {
    let mut entries = std::collections::BTreeMap::new();
    for row in patch.footprints["buildings"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let Some(id) = row["id"].as_str() else {
            continue;
        };
        let mut anchors = Vec::new();
        if let Some(approaches) = patch.frontage.entrances.get(id) {
            for entry in approaches {
                if let Some(grade) = entry_height(patch, entry.at, entry.out) {
                    anchors.push(eo_kit::patch_entries::Entry {
                        at: game_xz(patch.origin, entry.at),
                        outward: [entry.out[0], -entry.out[1]],
                        width: entry.width,
                        grade: patch.origin[1] + grade,
                        shop: entry.kind == "store_door",
                        garage: entry.kind == "garage",
                    });
                }
            }
        }
        entries.insert(id.to_string(), anchors);
    }
    entries
}

fn base_height(patch: &Patch, row: &Value, id: &str) -> Result<(f32, bool)> {
    let fallback = row["base_z_m"].as_f64().context("missing building base")?;
    let grades = patch
        .frontage
        .entrances
        .get(id)
        .into_iter()
        .flatten()
        .filter(|entry| entry.kind != "garage")
        .filter_map(|entry| entry_height(patch, entry.at, entry.out))
        .collect::<Vec<_>>();
    // Keep the primary entrance on its original storey. A small downhill
    // difference can be absorbed by the ground band on a sloping block.
    let chosen = grades
        .iter()
        .copied()
        .min_by(|a, b| (a - fallback).abs().total_cmp(&(b - fallback).abs()))
        .map(|reference| {
            grades
                .iter()
                .copied()
                .filter(|grade| *grade >= reference - 0.45)
                .fold(reference, f64::min)
        });
    let y = patch.origin[1] + chosen.unwrap_or(fallback);
    ensure!(y.is_finite(), "invalid floor on {id}");
    Ok((y as f32, chosen.is_some()))
}

pub(super) fn add(
    geometry: &mut Geometry,
    materials: &mut MaterialTable,
    patch: &Patch,
) -> Result<()> {
    let rows = patch.footprints["buildings"]
        .as_array()
        .context("missing buildings")?;
    if rows.is_empty() {
        return Ok(());
    }
    let records = rows
        .iter()
        .map(|row| record(patch, row))
        .collect::<Result<Vec<_>>>()?;
    let heights = rows
        .iter()
        .zip(&records)
        .map(|(row, rec)| base_height(patch, row, &rec.key))
        .collect::<Result<Vec<_>>>()?;
    let floors = heights.iter().map(|&(y, _)| y).collect::<Vec<_>>();
    let world = KitWorld {
        streets: street_index(patch)?,
        occlusion: OcclusionIndex::build(
            records
                .iter()
                .enumerate()
                .map(|(i, rec)| (i as u32, rec.polygon.clone(), rec.height)),
        ),
    };
    let count = records.len();
    let city = KitCity {
        world,
        records,
        excluded: Default::default(),
        build_ms: 0.0,
    };
    let (base, palette) = palette(materials)?;
    let palette_index = palette
        .iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), i as u8))
        .collect();
    let palette_glass = materials.gpu[base as usize..base as usize + palette.len()]
        .iter()
        .map(|m| m.flags & F_GLASS != 0)
        .collect();
    // There is one resident tile in this example. No city-wide cache,
    // worker, asset fallback or distance hysteresis is needed.
    let group_base = u32::try_from(geometry.groups.len())?;
    let tile = KitTile {
        key: (0, 0),
        buildings: (0..u32::try_from(count)?).collect(),
        group_first: 0,
        min: [0.0; 2],
        max: [0.0; 2],
    };
    let set = KitSet {
        tiles: vec![tile],
        tile_of_key: [((0, 0), 0)].into(),
        building_group: (0..count as u32).map(|i| group_base + i).collect(),
        group_base,
        groups: Vec::new(),
        base_y: floors,
        palette_base: base,
        palette,
        palette_index,
        palette_glass,
        buildings: count,
        excluded: 0,
        streets: None,
    };
    let ctx = CookContext {
        city: Arc::new(city),
        set: Arc::new(set),
        cache_dir: None,
        inputs_key: String::new(),
    };
    // The optional example runs the native front-selection hook only while
    // cooking this patch, using the actual approach directions.
    install_frontage(patch);
    let was_on = eo_kit::pipeline::low_frontage_floor();
    eo_kit::pipeline::set_low_frontage_floor(true);
    let entries = patch_entries(patch);
    let ((packs, stats), cuts) =
        eo_kit::patch_entries::with_entries(entries.clone(), || kit::cook_tile(&ctx, 0));
    eo_kit::pipeline::set_low_frontage_floor(was_on);
    ensure!(
        stats.unplanned == 0 && stats.buildings == count,
        "kit omitted {} patch buildings",
        stats.unplanned
    );
    ensure!(
        packs[0].buildings.len() == count && packs[1].buildings.len() == count,
        "empty kit building"
    );
    let start = geometry.indices.len();
    let concrete = *ctx
        .set
        .palette_index
        .get("concrete-precast")
        .context("missing kit foundation")?;
    let clearance = clearance::Clearance::new(patch, &ctx.city.records)?;
    let regions = regions::Regions::new(patch, &ctx.city.records)?;
    for (near, mid) in packs[0].buildings.iter().zip(&packs[1].buildings) {
        ensure!(near.building == mid.building, "kit rung order mismatch");
        let i = near.building as usize;
        let rec = &ctx.city.records[i];
        let close = patch.camera.iter().step_by(30).any(|cam| {
            let x = cam[0].clamp(near.min[0], near.max[0]);
            let z = cam[2].clamp(near.min[2], near.max[2]);
            (cam[0] - x).hypot(cam[2] - z) <= 24.0
        });
        let (pack, part) = if close {
            (&packs[0], near)
        } else {
            (&packs[1], mid)
        };
        let v0 = part.vertex_start as usize;
        let i0 = part.index_start as usize;
        let mut vertices = pack.vertices[v0..v0 + part.vertex_count as usize].to_vec();
        let mut indices = pack.indices[i0..i0 + part.index_count as usize].to_vec();
        ensure!(
            indices.iter().all(|&k| k < part.vertex_count),
            "invalid kit indices on {}",
            rec.key
        );
        clearance.trim(i as u32, &rec.polygon, &mut vertices, &mut indices);
        // Without a whole-city StreetWorld, make the standard kit skirt
        // reach the exported foundation base and stay under the floor.
        let ring = rec
            .polygon
            .iter()
            .map(|p| [p.x as f32, p.z as f32])
            .collect::<Vec<_>>();
        let y = ctx.set.base_y[i];
        let bottom = (patch.origin[1] + rows[i]["base_z_m"].as_f64().unwrap()) as f32;
        let cuts = cuts.get(&rec.key).map(Vec::as_slice).unwrap_or_default();
        let bottom = cuts.iter().fold(bottom.min(y), |base, cut| base.min(cut.2));
        skirt_quads_cut(
            &ring,
            y,
            bottom - 0.3,
            cuts,
            0xffffff | ((concrete as u32) << 24),
            &mut vertices,
            &mut indices,
        );
        let input = [(rec.key.clone(), entries[&rec.key].clone())].into();
        let plan = eo_kit::patch_entries::with_entries(input, || {
            eo_kit::pipeline::plan_building(rec, &ctx.city.world, i as u32, f64::from(y))
        })
        .0
        .context("missing planned facade")?;
        openings::clear(&plan, &mut vertices, &mut indices);
        regions.clip(i, &mut vertices, &mut indices);
        let min = Vec3::from_array(part.min).min(Vec3::new(part.min[0], bottom - 0.3, part.min[2]));
        let max = Vec3::from_array(part.max);
        let group = u32::try_from(geometry.groups.len())?;
        geometry.groups.push(GpuLodGroup {
            center: ((min + max) * 0.5).to_array(),
            radius: (max - min).length() * 0.5,
            ready: if close { 1 } else { 2 },
            detailed: if close { 0 } else { 1 },
            kind: kit::GROUP_KIND_KIT,
            level: if close { 0 } else { 1 },
        });
        ensure!(
            vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())
                && ((v.color >> 24) as usize) < ctx.set.palette.len()),
            "invalid kit vertex on {}",
            rec.key
        );
        let mut object = GpuObject::new(
            ObjectKind::Kit,
            min.to_array(),
            max.to_array(),
            u32::try_from(geometry.indices.len())?,
            u32::try_from(indices.len())?,
            i32::try_from(geometry.vertices.len())?,
        );
        object.material = base;
        object.lod_group = group;
        geometry.lots.push(public_walk::Lot {
            object: geometry.objects.len(),
            ring: rec.polygon.clone(),
        });
        geometry.objects.push(object);
        geometry.vertices.extend(vertices);
        geometry.indices.extend(indices);
    }
    geometry
        .semantics
        .resize(geometry.vertices.len(), Default::default());
    println!(
        "kit facades={} sidewalk-sampled floors={} triangles={} unmapped finishes={:?}",
        count,
        heights.iter().filter(|v| v.1).count(),
        (geometry.indices.len() - start) / 3,
        stats.unknown_materials
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Optional CPU audit. Read back native triangles without staging a renderer,
    // GLB or other building representation.
    fn audit_mesh(dir: &std::path::Path, geometry: &Geometry) -> Result<()> {
        let Some(output) = std::env::var_os("EO_FACADE_AUDIT") else {
            return Ok(());
        };
        let mut output = std::path::PathBuf::from(output);
        output.push(format!(
            "network-facades-{}.bin",
            dir.file_name().unwrap().to_string_lossy()
        ));
        use std::io::Write;
        let mut file = std::io::BufWriter::new(std::fs::File::create(output)?);
        for object in &geometry.objects {
            let start = object.first_index as usize;
            let part = &geometry.indices[start..start + object.index_count as usize];
            file.write_all(&object.index_count.to_le_bytes())?;
            for &index in part {
                let vertex = geometry.vertices[object.base_vertex as usize + index as usize];
                file.write_all(bytemuck::bytes_of(&vertex))?;
            }
        }
        Ok(())
    }

    fn inspect_openings(
        patch: &Patch,
        geometry: &Geometry,
        materials: &MaterialTable,
    ) -> Result<()> {
        let rows = patch.footprints["buildings"]
            .as_array()
            .context("buildings")?;
        let records = rows
            .iter()
            .map(|row| record(patch, row))
            .collect::<Result<Vec<_>>>()?;
        let world = KitWorld {
            streets: street_index(patch)?,
            occlusion: OcclusionIndex::build(
                records
                    .iter()
                    .enumerate()
                    .map(|(i, rec)| (i as u32, rec.polygon.clone(), rec.height)),
            ),
        };
        let mut served = 0;
        let mut picked = 0;
        let mut doors = 0;
        let mut garages = 0;
        let mut unmatched = Vec::new();
        let mut no_contact = Vec::new();
        let mut detached = Vec::new();
        let mut unsupported = Vec::new();
        for (i, (row, rec)) in rows.iter().zip(&records).enumerate() {
            let (floor, _) = base_height(patch, row, &rec.key)?;
            let planned = eo_kit::pipeline::plan_building(rec, &world, i as u32, floor as f64)
                .context("building not planned")?;
            let entries = patch.frontage.entrances.get(&rec.key);
            let mut has_contact = false;
            let mut matched = Vec::new();
            let mut has_pick = false;
            let mut rendered = false;
            for edge in &planned.plan.edges {
                let Some(frame) = planned.frame.edges.iter().find(|e| e.index == edge.index) else {
                    continue;
                };
                let anchors = entries
                    .into_iter()
                    .flatten()
                    .filter(|entry| entry.kind != "garage");
                has_pick |= edge.index == planned.frame.front_edge_index
                    && anchors.clone().any(|entry| {
                        let [x, z] = game_xz(patch.origin, entry.at);
                        let dx = x - frame.start.x;
                        let dz = z - frame.start.z;
                        let along = frame.u.x * dx + frame.u.z * dz;
                        (frame.n.x * entry.out[0] - frame.n.z * entry.out[1]) > 0.8
                            && (frame.n.x * dx + frame.n.z * dz).abs() < 0.25
                            && along >= 0.0
                            && along <= frame.length
                    });
                for opening in &edge.openings {
                    if opening.storey == 0 && opening.type_ == "roller" {
                        let (x, z) = frame.basis.at((opening.s0 + opening.s1) * 0.5, 0.0);
                        let local = [x - patch.origin[0], patch.origin[2] - z];
                        if let Some(entry) = entries.into_iter().flatten().find(|a| {
                            a.kind == "garage"
                                && (a.at[0] - local[0]).hypot(a.at[1] - local[1]) <= 0.25
                        }) {
                            let grade = entry_height(patch, entry.at, entry.out)
                                .context("garage approach")?;
                            ensure!(
                                (grade + patch.origin[1] - opening.y0).abs() < 1e-5,
                                "garage grade"
                            );
                            let object = &geometry.objects[i];
                            let idx = object.first_index as usize;
                            let finish = eo_kit::pipeline::base_material_name(
                                &planned.plan.materials["roller"],
                            );
                            let vertices = geometry.indices[idx..idx + object.index_count as usize]
                                .iter()
                                .map(|&v| {
                                    &geometry.vertices[object.base_vertex as usize + v as usize]
                                });
                            ensure!(
                                vertices
                                    .filter(|v| {
                                        let mat =
                                            object.material as usize + (v.color >> 24) as usize;
                                        let x0 = v.pos[0] as f64 - x;
                                        let z0 = v.pos[2] as f64 - z;
                                        let s = x0 * frame.u.x + z0 * frame.u.z;
                                        let w = x0 * frame.n.x + z0 * frame.n.z;
                                        materials.names[mat] == finish
                                            && s.abs() <= (opening.s1 - opening.s0) * 0.5 + 0.02
                                            && w.abs() < 0.25
                                            && v.pos[1] as f64 > opening.y0
                                            && (v.pos[1] as f64) < opening.y1
                                    })
                                    .count()
                                    >= 4,
                                "missing roller geometry on {}",
                                rec.key
                            );
                            garages += 1;
                            matched.push(entry.at);
                        }
                    }
                    if opening.type_ != "entrance" {
                        continue;
                    }
                    assert!(
                        opening.id.starts_with("patch-entry:"),
                        "unplanned door on {}",
                        rec.key
                    );
                    let (x, z) = frame.basis.at((opening.s0 + opening.s1) * 0.5, 0.0);
                    let local = [x - patch.origin[0], patch.origin[2] - z];
                    let anchor = anchors
                        .clone()
                        .find(|a| (a.at[0] - local[0]).hypot(a.at[1] - local[1]) <= 0.25)
                        .context("entrance outside source approach")?;
                    let grade =
                        entry_height(patch, anchor.at, anchor.out).context("missing walkway")?;
                    assert!((grade + patch.origin[1] - opening.y0).abs() < 1e-5);
                    let Some(leaf) = planned.plan.parts.iter().find(|p| {
                        p.kind == "door-leaf" && p.meta["aperture"].as_str() == Some(&opening.id)
                    }) else {
                        unsupported.push(rec.key.clone());
                        continue;
                    };
                    let object = &geometry.objects[i];
                    let rung = geometry.groups[object.lod_group as usize].level * 2;
                    let drawn = eo_kit::pipeline::drawn_materials(&planned, rung);
                    let finish = eo_kit::pipeline::base_material_name(&drawn.materials[&leaf.slot]);
                    let idx = object.first_index as usize;
                    let vertices = geometry.indices[idx..idx + object.index_count as usize]
                        .iter()
                        .map(|&v| &geometry.vertices[object.base_vertex as usize + v as usize]);
                    let mut corners = [false; 4];
                    for vertex in vertices {
                        let mat = object.material as usize + (vertex.color >> 24) as usize;
                        let layer = materials.gpu[mat].layer;
                        assert!(layer < 0 || (layer as usize) < materials.layers.len());
                        if materials.names[mat] != finish {
                            continue;
                        }
                        let pos = vertex.pos.map(f64::from);
                        let w = (pos[0] - x) * frame.n.x + (pos[2] - z) * frame.n.z;
                        let s = (pos[0] - x) * frame.u.x + (pos[2] - z) * frame.u.z;
                        if !(leaf.w0 - 0.025..=leaf.w1 + 0.025).contains(&w)
                            || s.abs() > (opening.s1 - opening.s0) / 2.0
                        {
                            continue;
                        }
                        let side = usize::from(s > 0.0);
                        if (pos[1] - leaf.y0).abs() < 0.03 {
                            corners[side] = true;
                        }
                        if (pos[1] - leaf.y1).abs() < 0.03 {
                            corners[side + 2] = true;
                        }
                    }
                    ensure!(
                        corners.into_iter().all(|hit| hit),
                        "missing emitted door corners on {} ({finish}, rung {rung})",
                        rec.key
                    );
                    rendered = true;
                    matched.push(anchor.at);
                    doors += 1;
                    let contact = entry_height(patch, local, anchor.out);
                    if contact.is_some_and(|g| (g - grade).abs() < 0.05) {
                        has_contact = true;
                    } else {
                        detached.push(rec.key.clone());
                    }
                }
            }
            for entry in entries.into_iter().flatten() {
                if !matched.contains(&entry.at) {
                    unmatched.push((rec.key.clone(), entry.kind.clone()));
                }
            }
            if has_contact {
                served += 1;
            }
            if has_pick {
                picked += 1;
            }
            if !rendered {
                no_contact.push(rec.key.clone());
            }
        }
        println!("garages={garages} unmatched={unmatched:?}");
        println!(
            "kit front picks={picked} same approach leaves={doors} served={served} detached={detached:?} missing leaves={unsupported:?} no entrance={no_contact:?}"
        );
        Ok(())
    }

    #[test]
    fn exported_patch_kit() -> Result<()> {
        let Some(dir) = std::env::var_os("EO_FACADE_CHECK_DIR") else {
            return Ok(());
        };
        let mut materials = MaterialTable::new();
        for i in 1..=6 {
            let dir = std::path::Path::new(&dir).join(format!("place_{i:02}"));
            let read = |name: &str| -> Result<Value> {
                Ok(serde_json::from_slice(&std::fs::read(
                    dir.join(format!("{name}.json")),
                )?)?)
            };
            let meta = read("metadata")?;
            let origin: [f64; 3] = serde_json::from_value(meta["origin_game_xyz"].clone())?;
            let camera = read("camera_path")?["frames"]
                .as_array()
                .context("frames")?
                .iter()
                .map(|frame| -> Result<[f64; 6]> {
                    let eye: [f64; 3] = serde_json::from_value(frame["eye_xyz"].clone())?;
                    let dir: [f64; 3] = serde_json::from_value(frame["look_dir"].clone())?;
                    Ok([
                        origin[0] + eye[0],
                        origin[1] + eye[2],
                        origin[2] - eye[1],
                        dir[0],
                        dir[2],
                        -dir[1],
                    ])
                })
                .collect::<Result<Vec<_>>>()?;
            let patch: Patch = serde_json::from_value(serde_json::json!({
                "version": "eo-street-patch-1", "origin": origin, "camera": camera,
                "furniture": read("props")?, "footprints": read("buildings")?,
                "source": read("source")?, "frontage": read("frontage")?,
                "elevation": read("elevation")?, "center": [origin[0], origin[2]],
                "radius": meta["radius_m"],
            }))?;
            let mut geometry = Geometry::default();
            println!("patch {i}");
            add(&mut geometry, &mut materials, &patch)?;
            audit_mesh(&dir, &geometry)?;
            eo_kit::pipeline::set_low_frontage_floor(true);
            eo_kit::patch_entries::with_entries(patch_entries(&patch), || {
                inspect_openings(&patch, &geometry, &materials)
            })
            .0?;
            eo_kit::pipeline::set_low_frontage_floor(false);
            assert_eq!(geometry.vertices.len(), geometry.semantics.len());
            assert_eq!(
                geometry.objects.len(),
                patch.footprints["buildings"].as_array().unwrap().len()
            );
            assert!(
                geometry
                    .objects
                    .iter()
                    .all(|o| o.kind == ObjectKind::Kit as u32
                        && o.material < materials.gpu.len() as u32
                        && o.index_count > 0)
            );
        }
        Ok(())
    }

    #[test]
    fn patch_axes_and_sloped_walk_match_native_space() {
        assert_eq!(game_xz([102.0, 20.0, -305.0], [-4.0, 9.0]), [98.0, -314.0]);
        let tri = [[[0., 0., 0.], [2., 0., 1.], [0., 2., 2.]]];
        assert_eq!(walk_height(&tri, [0.5, 0.5]), Some(0.75));
        assert_eq!(walk_height(&tri, [2., 2.]), None);
        assert_eq!(walk_height(&[[tri[0][0]; 3]], [0., 0.]), None);
    }
}
