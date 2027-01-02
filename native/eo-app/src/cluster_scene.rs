//! Bounded selection of initial static building meshes. Dynamic model and
//! street arenas retain their existing streaming and never share index pages.
use crate::{Args, World};
use eo_render::{
    cluster_geometry::{self, Cooked},
    scene::{self, ObjectKind},
};
use serde_json::{Value, json};

mod animated;
pub(crate) mod coverage;

/// One camera geometry path per renderer. Explicit index-only selection
/// stays available when the play look would otherwise enable vertex pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Geometry {
    #[default]
    Ordinary,
    Clustered,
    Virtual,
}

impl Geometry {
    pub(crate) fn from_args(raw: &[String], default_virtual: bool) -> Self {
        let clustered = crate::last_switch_in(raw, "cluster-geometry") == Some(true);
        match crate::last_switch_in(raw, "virtual-geometry") {
            Some(true) => Self::Virtual,
            _ if clustered => Self::Clustered,
            None if default_virtual => Self::Virtual,
            None if crate::last_switch_in(raw, "nanite-pages") == Some(true)
                && crate::last_switch_in(raw, "shared-geometry") != Some(false) =>
            {
                Self::Virtual
            }
            _ => Self::Ordinary,
        }
    }
}

pub(crate) fn foliage_requested(args: &Args, raw: &[String]) -> bool {
    args.multiply == 1
        && args.geometry == Geometry::Virtual
        && crate::last_switch_in(raw, "nanite-foliage") == Some(true)
        && crate::last_switch_in(raw, "nanite-pages") == Some(true)
        && crate::last_switch_in(raw, "nanite-lod") == Some(true)
        && crate::last_switch_in(raw, "shared-geometry") != Some(false)
        && crate::last_switch_in(raw, "virtual-geometry") != Some(false)
}

const MAX_PARENTS: usize = 128;
const MAX_INDICES: usize = 1_200_000;
const CELL_M: f32 = 256.0;

/// An explicit opt-out keeps the original mesh and material. An opt-in still
/// needs the same camera and UV0 support as an unmodified launch.
pub(crate) fn displacement_requested(args: &Args, raw: &[String]) -> bool {
    crate::last_switch_in(raw, "nanite-displacement") != Some(false)
        && args.multiply == 1 && args.geometry == Geometry::Virtual && crate::uv0_maps_enabled_in(raw)
        && ["nanite-pages", "nanite-lod", "nanite-city"].iter().all(|k| crate::last_switch_in(raw, k) == Some(true))
        && crate::last_switch_in(raw, "shared-geometry") != Some(false)
        && crate::last_switch_in(raw, "virtual-geometry") != Some(false)
}

/// Match static camera ownership and keep the existing triangle reservation
/// per selected parent. Untagged charts and ordinary views retain parallax.
pub(crate) fn configure_height_charts(
    args: &Args, raw: &[String], materials: &mut eo_render::authored::MaterialTable,
) {
    if crate::last_switch_in(raw, "cluster-view") == Some(true) {
        materials.enable_displacement_evidence();
    }
    if displacement_requested(args, raw) {
        materials.enable_height_charts((MAX_INDICES / MAX_PARENTS / 3) as u32, (MAX_INDICES / 3) as u32);
        if args.park_aaa_assets {
            materials.enable_projected_height();
        }
    }
}

fn cell_center(eye: [f32; 2]) -> [f32; 2] {
    eye.map(|v| ((v / CELL_M).floor() + 0.5) * CELL_M)
}

// The controller resolves saved positions, named starts and explicit spawns
// before the first city cook. An explicit shot supplies its own opening frame.
fn startup_eye(shot: Option<[f32; 2]>, player: Option<[f32; 2]>, city: bool) -> [f32; 2] {
    shot.or_else(|| player.filter(|p| city && p.iter().all(|x| x.is_finite())))
        .unwrap_or_else(crate::bench::spawn)
}

fn candidates(objects: &[scene::GpuObject], eye: [f32; 2]) -> Vec<u32> {
    rank_where(objects, eye, MAX_INDICES, |_, _| true)
}

fn loader_rigid(
    landmarks: Option<&eo_render::landmarks::LandmarkStatic>, id: usize, o: &scene::GpuObject,
) -> bool {
    o.object_kind() != ObjectKind::Landmark as u32
        || landmarks.is_some_and(|l| l.rigid_row(id))
}

fn camera_cutout(o: &scene::GpuObject, rows: &[eo_render::authored::GpuMaterial]) -> bool {
    cluster_geometry::submission::camera_cutout(o, rows) && eo_render::look::shader_features().park_aaa
}

// Diagnostics stop before inspecting vertex data.
fn city_candidate(world: &World, id: usize, o: &scene::GpuObject) -> bool {
    (opaque_candidate(o, &world.authored.materials.gpu) || camera_cutout(o, &world.authored.materials.gpu))
        && loader_rigid(world.landmarks.as_deref(), id, o)
}

#[cfg(test)]
pub(crate) fn static_candidates(
    s: &scene::Scene,
    eye: [f32; 2],
    city_limit: Option<usize>,
    opaque: Option<&[eo_render::authored::GpuMaterial]>,
    landmarks: Option<&eo_render::landmarks::LandmarkStatic>,
    moving: &[std::ops::Range<u32>],
) -> Vec<u32> {
    camera_candidates(s, eye, city_limit, opaque, landmarks, moving, &mut Default::default())
}

// Reject unknown motion before charging a parent slot. Only exact cutouts
// owned by a registered hinge have a conservative replacement for rest bounds.
pub(crate) fn camera_candidates(
    s: &scene::Scene,
    eye: [f32; 2],
    city_limit: Option<usize>,
    opaque: Option<&[eo_render::authored::GpuMaterial]>,
    landmarks: Option<&eo_render::landmarks::LandmarkStatic>,
    moving: &[std::ops::Range<u32>],
    hinged: &mut cluster_geometry::submission::animated::Cutouts<'_>,
) -> Vec<u32> {
    rank_checked(
        &s.objects, eye, city_limit.unwrap_or(MAX_INDICES),
        if city_limit.is_some() { MAX_PARENTS * CITY_RESERVE } else { MAX_PARENTS },
        |id, o| {
            let eligible = if o.index_count == 6 || o.lod_role == scene::LOD_PARK_AAA {
                city_limit.is_some() && opaque.is_some_and(|rows| camera_cutout(o, rows))
            } else {
                opaque.is_none_or(|rows| {
                    opaque_candidate(o, rows) || (city_limit.is_some() && camera_cutout(o, rows))
                })
            };
            eligible && loader_rigid(landmarks, id, o)
        },
        |id, o| {
            let rigid = if o.index_count == 6 {
                opaque.is_some_and(|rows| cluster_geometry::rigid_cutout_quad(&s.vertices, &s.indices, o, rows, moving))
            } else {
                cluster_geometry::rigid_source_excluding(&s.vertices, &s.indices, o, moving)
                    && (opaque.is_none_or(|rows| !camera_cutout(o, rows))
                        || cluster_geometry::submission::exact_cutout_source(o, &s.vertices, &s.indices))
            };
            rigid || (city_limit.is_some() && opaque.is_some_and(|rows| {
                camera_cutout(o, rows) && hinged.admit(id, s, rows, moving)
            }))
        },
    )
}

fn rank_where(
    objects: &[scene::GpuObject], eye: [f32; 2], index_limit: usize,
    mut accept: impl FnMut(usize, &scene::GpuObject) -> bool,
) -> Vec<u32> {
    rank_checked(objects, eye, index_limit, MAX_PARENTS, |id, o| {
        o.lod_role != scene::LOD_PARK_AAA && o.index_count >= 12 && accept(id, o)
    }, |_, _| true)
}

// Limit both heap size and vertex work when all near models have moving
// vertices. A rejected candidate never consumes the final cook budget.
const CITY_RESERVE: usize = 4;
fn rank_checked(
    objects: &[scene::GpuObject], eye: [f32; 2], index_limit: usize, shortlist: usize,
    mut accept: impl FnMut(usize, &scene::GpuObject) -> bool,
    mut supported: impl FnMut(u32, &scene::GpuObject) -> bool,
) -> Vec<u32> {
    let center = cell_center(eye);
    let mut ranked = std::collections::BinaryHeap::new();
    for (id, o) in objects.iter().enumerate() {
        if o.copy != 0
            || eo_render::rigid_vegetation::grove::is_source(o)
            || o.kind & scene::BLEND_BIT != 0
            || (o.index_count < 12 && o.index_count != 6)
            || o.index_count as usize > MAX_INDICES
            || !matches!(
                o.lod_role,
                scene::LOD_ALWAYS | scene::LOD_NEAR | scene::LOD_LANDMARK_NEAR | scene::LOD_PARK_AAA
            )
        {
            continue;
        }
        let kind = o.object_kind();
        let detailed = kind == ObjectKind::Landmark as u32 || kind == ObjectKind::Model as u32;
        if !detailed && kind != ObjectKind::Building as u32 {
            continue;
        }
        let axis = |i: usize, x: f32| (o.min[i] - x).max(x - o.max[i]).max(0.0);
        // The short-range loader encodes its draw radius instead of an
        // alternate index range. A cell centre can lie beyond that radius
        // even while the camera is inside the placement.
        let distance = if o.lod_role == scene::LOD_PARK_AAA {
            let d = axis(0, eye[0]).hypot(axis(2, eye[1]));
            if o.far_first_index != 0 && d > o.far_first_index as f32 {
                continue;
            }
            d
        } else {
            axis(0, center[0]).max(axis(2, center[1]))
        };
        if distance > CELL_M * 2.0 || !distance.is_finite() {
            continue;
        }
        if !accept(id, o) || o.index_count as usize > index_limit {
            continue;
        }
        // Prefer detailed static geometry. Reuse one cook throughout a cell.
        ranked.push((
            !detailed,
            distance.to_bits(),
            std::cmp::Reverse(o.index_count),
            id as u32,
        ));
        if ranked.len() > shortlist {
            ranked.pop();
        }
    }
    let mut left = index_limit;
    let mut scan = MAX_INDICES * CITY_RESERVE;
    ranked
        .into_sorted_vec()
        .into_iter()
        .filter_map(|(_, _, size, id)| {
            let next = left.checked_sub(size.0 as usize)?;
            scan = scan.checked_sub(size.0 as usize)?;
            if !supported(id, &objects[id as usize]) {
                return None;
            }
            left = next;
            Some(id)
        })
        .take(MAX_PARENTS)
        .collect()
}

fn opaque_uv0(materials: &eo_render::authored::MaterialTable, id: usize) -> bool {
    use eo_render::authored::{F_ALPHA_MASK, F_BLEND, F_GLASS, F_UV0_MAPS};
    materials.gpu.get(id).is_some_and(|m| {
        m.flags & (F_ALPHA_MASK | F_BLEND | F_GLASS) == 0
            && (m.flags & F_UV0_MAPS != 0
                || (materials.gltf_materials && materials.uses_gltf_uv0(id)))
    })
}

fn opaque_candidate(o: &scene::GpuObject, rows: &[eo_render::authored::GpuMaterial]) -> bool {
    o.kind == o.object_kind()
        && cluster_geometry::submission::opaque_material(rows, o.material as usize).unwrap_or(false)
}

/// Cluster occlusion alone can require the same cooked geometry as a request
/// for clustered draws. Multiplying a scene still disables both paths.
pub(crate) fn cook_requested(args: &Args, hzb: bool) -> bool {
    args.multiply == 1 && (args.geometry != Geometry::Ordinary || hzb)
}

pub(crate) fn prepare(
    world: &World,
    args: &Args,
    ctx: &eo_render::GpuContext,
    extra_indices: u32,
    city_start: Option<[f32; 2]>,
    moving: &[std::ops::Range<u32>],
    startup_coverage: Option<&mut Option<coverage::Startup>>,
) -> anyhow::Result<Option<Cooked>> {
    // A standalone cluster-HZB request still opts an ordinary camera into
    // clustered draws. Never override an explicit disable or multiply a page set.
    let hzb = eo_render::pbr_pipeline::cluster_hzb()
        && crate::last_switch("cluster-geometry") != Some(false);
    let nanite_pages = crate::last_switch("nanite-pages") == Some(true);
    let nanite_lod = crate::last_switch("nanite-lod") == Some(true);
    if nanite_lod && !nanite_pages {
        eprintln!("startup: --nanite-lod requires --nanite-pages");
    }
    if !cook_requested(args, hzb) {
        if nanite_pages {
            eprintln!("startup: --nanite-pages skipped, shared static geometry unavailable");
        }
        return Ok(None);
    }
    let virtual_geometry = args.geometry == Geometry::Virtual;
    let start = std::time::Instant::now();
    let shared_requested = virtual_geometry && crate::last_switch("shared-geometry") != Some(false);
    let static_pages = shared_requested && nanite_pages;
    let city = static_pages && nanite_lod && crate::last_switch("nanite-city") == Some(true);
    let eye = startup_eye(
        crate::bench::shots::first_camera(world, args, 1.0)?.map(|c| [c.eye.x, c.eye.z]),
        city_start,
        city,
    );
    let s = &world.scene;
    let limits = ctx.device.limits();
    let city_indices = s.indices.len() as u64 + u64::from(extra_indices);
    let city_limit = city.then(|| eo_render::cluster_draw::city_index_capacity(&limits, city_indices))
        .flatten().map(|n| n.min(MAX_INDICES as u64) as usize);
    let mut hinged = cluster_geometry::submission::animated::Cutouts::default();
    let mut ids = if static_pages {
        // Only the initial static cook needs the extra authored spans.
        // Streamed kit doors keep their own registration and motion route.
        let mut edits = std::borrow::Cow::Borrowed(moving);
        if let Some(house) = &world.house {
            let leaves = crate::house::Door::vertex_ranges(house, world.house_vertex_base);
            edits.to_mut().extend(leaves.map(|(_, range)| range));
        }
        if let Some(interior) = &world.stucco_house_dynamic {
            interior.extend_motion_ranges(edits.to_mut());
            if city_limit.is_some() {
                hinged = animated::hinges(interior);
            }
        }
        if city_limit.is_some() {
            hinged.hinges.extend(world.imported_plants.iter().map(|p| p.hinge()));
        }
        camera_candidates(
            s, eye, city_limit,
            nanite_lod.then_some(world.authored.materials.gpu.as_slice()),
            world.landmarks.as_deref(), &edits, &mut hinged,
        )
    } else {
        candidates(&s.objects, eye)
    };
    // Keep the unfiltered shortlist as a diagnostic baseline. With a
    // city budget, the real ranking can reach past every member of it.
    let shortlist = startup_coverage.as_ref().map(|_| {
        if static_pages { candidates(&s.objects, eye) } else { ids.clone() }
    });
    let dir = crate::cache_dir(args)
        .filter(|_| crate::last_switch("cluster-cache") != Some(false))
        .map(|p| p.join("geometry"));
    let shared = shared_requested && eo_render::cluster_draw::can_share_indices(
        &limits,
        city_indices,
        ids.iter().map(|&id| u64::from(s.objects[id as usize].index_count)).sum(),
    );
    if !shared {
        ids.retain(|id| !hinged.owns(*id));
    }
    let mut cooked = if nanite_pages && shared {
        let materials = &world.authored.materials;
        let mapped: Vec<_> = ids
            .iter()
            .copied()
            .filter(|&id| {
                let material = s.objects[id as usize].material as usize;
                opaque_uv0(materials, material)
                    || (city && camera_cutout(&s.objects[id as usize], &materials.gpu))
            })
            .collect();
        let cook = |ids: &[u32]| cluster_geometry::cook_camera_scene(
            &s.vertices, &s.indices, &s.objects, ids, dir.as_deref(), &mapped, nanite_lod,
            materials, city,
        );
        let mut mesh = cook(&ids)?;
        if !hinged.install(&mut mesh) {
            // A changed layout must not advertise an approximate or stale pose.
            ids.retain(|id| !hinged.owns(*id));
            mesh = cook(&ids)?;
        }
        for p in world.imported_plants.iter() {
            p.record_selection(|id| hinged.owns(id) && mesh.object_ids.contains(&id));
            p.record_leaves(&mesh);
        }
        if !hinged.hinges.is_empty() && crate::last_switch("cluster-view") == Some(true) {
            let owners = mesh.object_ids.iter().filter(|&&id| hinged.owns(id)).count();
            eprintln!("startup: Nanite hinged cutouts {owners} exact camera candidates");
        }
        mesh
    } else {
        let cook = if shared {
            cluster_geometry::cook_shared_cached
        } else if virtual_geometry {
            cluster_geometry::cook_virtual_cached
        } else {
            cluster_geometry::cook_cached
        };
        cook(&s.vertices, &s.indices, &s.objects, &ids, dir.as_deref())?
    };
    if nanite_pages {
        if !shared {
            cooked.page_report = cluster_geometry::PageReport::skipped(
                &cooked,
                "shared geometry disabled or unsupported",
            );
        }
        cooked.page_report.nanite_lod = nanite_lod && cooked.page_report.applied;
        eprintln!(
            "startup: --nanite-pages {:?}, effective pages {}",
            cooked.page_report,
            cooked.pages.len()
        );
    }
    eprintln!(
        "startup: cluster geometry {:.2} ms, cache hit {}, {} objects, {} clusters, {} pages, eye {:?}, virtual {virtual_geometry}, shared {shared}, {} groups",
        start.elapsed().as_secs_f64() * 1e3,
        cooked.cache_hit,
        cooked.object_ids.len(),
        cooked.clusters.len(),
        cooked.pages.len(),
        eye,
        cooked.clusters.iter().filter(|c| c.children != 0).count()
    );
    if let (Some(out), Some(shortlist)) = (startup_coverage, shortlist) {
        *out = Some(coverage::Startup {
            eye,
            shortlist,
            city_limit,
            camera_preparation: match (city, shared) {
                (false, _) => "disabled",
                (true, false) => "shared_binding_unavailable",
                (true, true) => "shared",
            },
            material_filter_applied: nanite_pages && shared && nanite_lod,
            post_filter: ids,
            cooked_parents: cooked.object_ids.clone(),
        });
    }
    // The full per-object record is useful once, before upload. Keep only
    // the aggregate with the frame statistics. Never fault fine pages in.
    if nanite_pages && shared && crate::last_switch("cluster-view") == Some(true)
        && let Some(audit) = cooked.audit_boundaries(&s.vertices, &s.indices, &s.objects)
    {
        eprintln!("startup: cluster cut boundaries {audit}");
    }
    let active = cooked.page_report.nanite_lod && shared;
    if crate::last_switch("cluster-view") == Some(true) {
        if let Some(audit) = world.authored.materials.displacement_evidence(s, &cooked) {
            eprintln!("startup: cluster displacement sources {audit}");
        }
        for pane in world.window_screens.iter() {
            if let Some(row) = pane.row {
                let admitted = active && city && cooked.object_ids.contains(&(row as u32));
                eprintln!("startup: window screen {} row={row} camera_candidate={admitted}", pane.object);
            }
        }
    }
    cooked.displacement = world.authored.materials.displacement_stats(
        &s.objects, if active { &cooked.object_ids } else { &[] },
    );
    cooked.stream_kit = Some(cluster_geometry::KitConfig {
        // Preserve the request through adapter selection. ClusterDraw
        // records any fallback before publishing the effective cook config.
        camera: city,
        cache_dir: dir.map(|p| p.join("kit")),
        storage: if shared {
            cluster_geometry::Storage::Shared
        } else if virtual_geometry {
            cluster_geometry::Storage::Packets
        } else {
            cluster_geometry::Storage::Indices
        },
    });
    Ok(Some(cooked))
}

pub(crate) fn page_status(s: &eo_render::cluster_draw::ClusterStats) -> Value {
    let p = s.page_report;
    let d = s.displacement;
    let displacement = if !d.requested { "disabled" }
        else if d.tagged_assets == 0 { "no_height_charts" }
        else if d.diced_assets == 0 && d.projected_missing != 0 { "height_scan_unavailable" }
        else if d.diced_assets == 0 { "unsupported_or_over_budget" }
        else if d.placed == 0 { "no_static_placement" }
        else if d.clustered == 0 { "ordinary_draw" }
        else if d.adaptive_charts != 0 { "adaptive_patches" }
        else { "shared_hierarchy" };
    json!({
        "displacement": {
            "state": displacement, "tagged_assets": d.tagged_assets, "diced_assets": d.diced_assets,
            "placed": d.placed, "triangles": d.placed_triangles, "clustered": d.clustered,
            "adaptive_charts": d.adaptive_charts, "adaptive_patches": d.adaptive_patches,
            "projected_charts": d.projected_charts, "projected_missing": d.projected_missing,
        },
        "nanite_lod": p.nanite_lod, "nanite_groups":p.nanite_groups, "requested": p.requested, "applied": p.applied, "fallback": p.fallback,
        "original_pages": if p.requested { p.original_pages } else { s.pages as usize },
        "effective_pages": s.pages, "shared_pool_slots": s.slots,
        "slot_bytes": cluster_geometry::PAGE_INDICES * 4,
        "static_payload_bytes": p.requested.then_some(p.payload_bytes),
        "largest_static_page_bytes": p.requested.then_some(p.peak_payload_bytes),
        "layout_cache_hit": s.cache_hit, "runtime": s.nanite_runtime(),
        "pool_payload_bytes_streamed": s.uploaded_bytes,
    })
}

fn snapshot(draw: &eo_render::cluster_draw::ClusterDraw) -> (eo_render::cluster_draw::ClusterStats, Value) {
    let (stats, coverage) = draw.gameplay_coverage();
    let mut pages = page_status(&stats);
    pages["coverage"] = coverage;
    (stats, pages)
}

pub(crate) fn gameplay_pages(draw: &eo_render::cluster_draw::ClusterDraw) -> Value {
    snapshot(draw).1
}

pub fn stats(r: &eo_render::Renderer) -> Option<Value> {
    // The parked city can retain a roster and counters from its last frame.
    if r.planet_scene().is_some() { return None; }
    let c = r.cluster_draw.as_ref()?;
    let (s, pages) = snapshot(c);
    let mut result = json!({
        "submitted_serial":s.submitted_serial, "consumed_serial":s.consumed_serial,
        "missed_copies":s.missed_copies,
        "objects":s.objects, "clusters":s.clusters, "pages":s.pages, "slots":s.slots,
        "resident_pages":s.resident_pages, "peak_resident_pages":s.peak_resident_pages,
        "pinned_index_bytes":s.pinned_index_bytes, "gpu_buffer_bytes":s.buffer_bytes, "requested_pages":s.requested_pages,
        "missing_pages":s.missing_pages, "uploaded_pages":s.uploaded_pages,
        "bytes_streamed":s.uploaded_bytes, "slot_bytes":cluster_geometry::PAGE_INDICES * 4,
        "visible":s.visible, "fine":s.fine, "coarse":s.coarse, "fallback":s.fallback,
        "triangles":s.triangles, "max_error_px":s.max_error_millipx as f64 * 0.001,
        "groups_drawn":s.groups_drawn, "groups_refined":s.groups_refined,
        "source_triangles":s.source_triangles,
        "cache_hit":s.cache_hit,
        "kit_objects":s.kit_objects, "kit_tiles":s.kit_tiles, "kit_switches":s.kit_switches,
        "kit_visible":s.kit_visible, "kit_fine":s.kit_fine, "kit_triangles":s.kit_triangles,
        "kit_parent_triangles":s.kit_parent_triangles,
        "kit_source_triangles":s.kit_source_triangles, "kit_coarse_bytes":s.kit_coarse_bytes,
        "kit_cache_hits":s.kit_cache_hits, "evicted_pages":s.evicted_pages,
    });
    result["nanite_pages"] = pages;
    result["nanite_pages"]["displacement"]["projected_binding"] = r.projected_height_binding();
    // These agent counters come from a separate, delayed ring. Keep their
    // sample age and pose together, outside the current static camera cut.
    result["posed_page_cull"] = r.posed_page_cull_status();
    if s.assembled_index_bytes > 0 {
        result["shared_geometry"] = json!(s.shared_geometry);
        result["city_vertex_bytes"] = json!(r.bytes.vertex);
        result["city_index_bytes"] = json!(r.bytes.index);
        result["renderer_bytes"] = json!(r.bytes.total());
        result["vertex_capacity_bytes"] = json!(s.vertex_capacity_bytes);
        result["pinned_vertex_bytes"] = json!(s.pinned_vertex_bytes);
        result["vertex_bytes_streamed"] = json!(s.vertex_bytes_streamed);
        result["assembled_index_bytes"] = json!(s.assembled_index_bytes);
    }
    result["roster"] = c.roster();
    result["parent_rejection_causes"] = json!(c.parent_rejection_causes());
    let rejected = c.rejected_candidates();
    if !rejected.is_empty() {
        result["rejected_samples"] = Value::Array(rejected.iter().map(|s| {
            json!({"id":s.cluster_id, "object":s.object_id, "reason":s.reason,
                   "min":s.min, "max":s.max, "parent_reason":s.parent_reason})
        }).collect());
    }
    let samples = c.snapshot();
    if !samples.is_empty() {
        result["visible_samples"] = Value::Array(
            samples
                .iter()
                .map(|s| {
                    json!({
                        "id": s.cluster_id, "object": s.object_id, "min": s.min, "max": s.max,
                        "level": s.selected, "error_px": s.error_px,
                    })
                })
                .collect(),
        );
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scene::GpuObject;

    #[test]
    fn nanite_displacement_respects_camera_and_uv0_owner_gates() {
        let status = |flags: &[&str]| {
            let raw: Vec<_> = flags.iter().map(|s| s.to_string()).collect();
            let mut table = eo_render::authored::MaterialTable::new();
            configure_height_charts(&crate::parse_args_from(&raw).unwrap(), &raw, &mut table);
            let mut stats = eo_render::cluster_draw::ClusterStats::default();
            stats.displacement = table.displacement_stats(&[], &[]);
            page_status(&stats)["displacement"]["state"].clone()
        };
        let mut raw = vec!["--bench", "--nanite-pages", "--nanite-lod", "--nanite-city"];
        assert_eq!(status(&raw), "no_height_charts");
        for flag in ["--no-nanite-city", "--no-nanite-pages", "--no-nanite-lod", "--no-shared-geometry",
            "--no-virtual-geometry", "--cluster-geometry", "--no-uv0-maps"] {
            raw.push(flag);
            assert_eq!(status(&raw), "disabled", "{flag}");
            raw.push("--nanite-displacement");
            assert_eq!(status(&raw), "disabled", "override bypassed {flag}");
            raw.pop();
            raw.pop();
        }
        raw.push("--no-nanite-displacement");
        assert_eq!(status(&raw), "disabled");
        raw.push("--nanite-displacement");
        assert_eq!(status(&raw), "no_height_charts");
        let args: Vec<_> = raw.iter().map(|s| s.to_string()).collect();
        let mut multiplied = crate::parse_args_from(&args).unwrap();
        multiplied.multiply = 2;
        assert!(!displacement_requested(&multiplied, &args));
        raw.push("--no-nanite-displacement");
        assert_eq!(status(&raw), "disabled");
    }

    #[test]
    fn nanite_foliage_respects_all_launch_gates() {
        let requested = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
            let parsed = crate::parse_args_from(&args).unwrap();
            super::foliage_requested(&parsed, &args)
        };
        let mut on = vec!["--bench", "--nanite-pages", "--nanite-lod", "--nanite-foliage"];
        assert!(requested(&on));
        for gate in ["--no-nanite-pages", "--no-nanite-lod", "--no-nanite-foliage",
            "--no-shared-geometry", "--no-virtual-geometry", "--cluster-geometry"] {
            on.push(gate);
            assert!(!requested(&on), "{gate}");
            on.pop();
        }
        on.pop();
        assert!(!requested(&on));
    }

    #[test]
    fn grove_voxels_require_the_grove_owner_and_preserve_defaults() {
        let mut flags = vec!["--play-look", "--nanite-pages", "--nanite-lod",
            "--nanite-foliage", "--grove-trees", "--nanite-groves"];
        let active = |flags: &[&str]| {
            let raw: Vec<_> = flags.iter().map(|s| s.to_string()).collect();
            crate::grove_voxels_requested(&crate::parse_args_from(&raw).unwrap(), &raw)
        };
        assert!(!active(&flags));
        flags.push("--grove-voxels");
        assert!(active(&flags));
        for off in ["--no-grove-voxels", "--no-nanite-groves", "--no-grove-trees",
            "--no-nanite-foliage", "--no-nanite-pages", "--no-nanite-lod"] {
            flags.push(off);
            assert!(!active(&flags), "{off}");
            flags.pop();
        }
        flags.extend(["--no-grove-voxels", "--grove-voxels", "--no-fig-assembly"]);
        assert!(active(&flags));
    }

    #[test]
    fn grove_ovate_requires_native_owners_and_last_switch_wins() {
        let mut flags = vec!["--bench", "--nanite-pages", "--nanite-lod",
            "--nanite-foliage", "--grove-trees", "--nanite-groves"];
        let active = |flags: &[&str]| {
            let raw: Vec<_> = flags.iter().map(|s| s.to_string()).collect();
            crate::grove_ovate_requested(&crate::parse_args_from(&raw).unwrap(), &raw)
        };
        assert!(!active(&flags));
        flags.push("--grove-ovate");
        assert!(active(&flags));
        for off in ["--no-grove-ovate", "--no-nanite-groves", "--no-grove-trees",
            "--no-nanite-foliage", "--no-nanite-pages", "--no-nanite-lod"] {
            flags.push(off);
            assert!(!active(&flags), "{off}");
            flags.pop();
        }
        flags.extend(["--no-grove-ovate", "--grove-ovate"]);
        assert!(active(&flags));
    }

    #[test]
    fn grove_transmission_needs_both_gates_and_explicit_opt_in() {
        let mut flags = vec!["--bench", "--nanite-pages", "--nanite-lod", "--nanite-foliage",
            "--grove-trees", "--nanite-groves", "--foliage-light"];
        let active = |flags: &[&str]| {
            let raw: Vec<_> = flags.iter().map(|s| s.to_string()).collect();
            crate::grove_transmission_requested(&crate::parse_args_from(&raw).unwrap(), &raw)
        };
        assert!(!active(&flags));
        flags.push("--grove-transmission");
        assert!(active(&flags));
        for off in ["--no-grove-transmission", "--no-foliage-light", "--no-nanite-groves",
            "--no-grove-trees", "--no-nanite-foliage", "--no-nanite-pages", "--no-nanite-lod"] {
            flags.push(off);
            assert!(!active(&flags), "{off}");
            flags.pop();
        }
        flags.extend(["--no-grove-transmission", "--grove-transmission"]);
        assert!(active(&flags));
    }

    #[test]
    fn connected_grove_light_follows_explicit_rollback() {
        let mut raw: Vec<_> = [
            "--connect", "local", "--nanite-pages", "--nanite-lod", "--nanite-foliage",
            "--grove-trees", "--nanite-groves", "--grove-transmission",
        ].into_iter().map(String::from).collect();
        for (switch, enabled) in [("--foliage-light", true), ("--no-foliage-light", false),
            ("--foliage-light", true), ("--no-nanite-groves", false)] {
            raw.push(switch.into());
            let args = crate::net::parse_args_for_test(&raw).unwrap();
            assert_eq!(crate::grove_transmission_requested(&args, &raw), enabled, "{switch}");
            let detail = if switch == "--no-foliage-light" { 0 } else { eo_render::look::NATURE_ALL };
            assert_eq!(args.look.nature, detail, "{switch}");
        }
    }

    #[test]
    fn virtual_geometry_switches_are_available_for_all_camera_modes() {
        for flag in [
            "--virtual-geometry",
            "--no-virtual-geometry",
            "--shared-geometry",
            "--no-shared-geometry",
            "--nanite-pages",
            "--no-nanite-pages",
            "--nanite-lod",
            "--no-nanite-lod",
            "--nanite-city",
            "--no-nanite-city",
            "--nanite-displacement",
            "--no-nanite-displacement",
            "--nanite-foliage",
            "--no-nanite-foliage",
            "--grove-trees",
            "--no-grove-trees",
            "--nanite-groves",
            "--no-nanite-groves",
            "--grove-transmission",
            "--no-grove-transmission",
            "--grove-ovate",
            "--no-grove-ovate",
            "--grove-voxels",
            "--no-grove-voxels",
        ] {
            crate::parse_args_from(&["--bench".into(), flag.into()]).unwrap();
            crate::parse_args_from(&["--play-look".into(), flag.into()]).unwrap();
            crate::ui::parse_args(&["--ui".into(), flag.into()]).unwrap();
            crate::play::parse_full_for_test(&["--play".into(), flag.into()]).unwrap();
            crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), flag.into()])
                .unwrap();
        }
    }

    #[test]
    fn nanite_uv0_routing_requires_opaque_texture_coordinates() {
        use eo_render::authored::{F_ALPHA_MASK, F_BLEND, F_GLASS, F_UV0_MAPS, MaterialTable};
        let mut table = MaterialTable::new();
        assert!(!opaque_uv0(&table, 0));
        assert!(!opaque_uv0(&table, 1));
        table.gpu[0].flags = F_UV0_MAPS;
        assert!(opaque_uv0(&table, 0));
        for flags in [F_ALPHA_MASK, F_BLEND, F_GLASS] {
            table.gpu[0].flags = flags | F_UV0_MAPS;
            assert!(!opaque_uv0(&table, 0));
        }
    }

    #[test]
    fn nanite_pages_respect_explicit_geometry_and_the_last_switch() {
        let pairs = crate::switch_census::play_switch_pairs();
        assert!(pairs.contains(&("--nanite-lod".into(), "--no-nanite-lod".into())));
        assert!(pairs.contains(&("--nanite-pages".into(), "--no-nanite-pages".into())));
        let mode = |args: &[&str]| {
            let raw = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            Geometry::from_args(&raw, false)
        };
        assert_eq!(mode(&["--nanite-pages"]), Geometry::Virtual);
        assert_eq!(
            mode(&["--nanite-pages", "--no-nanite-pages"]),
            Geometry::Ordinary
        );
        assert_eq!(
            mode(&["--no-nanite-pages", "--nanite-pages"]),
            Geometry::Virtual
        );
        assert_eq!(
            mode(&["--nanite-pages", "--no-virtual-geometry"]),
            Geometry::Ordinary
        );
        assert_eq!(
            mode(&["--nanite-pages", "--no-shared-geometry"]),
            Geometry::Ordinary
        );
        assert_eq!(
            mode(&["--nanite-pages", "--cluster-geometry"]),
            Geometry::Clustered
        );
    }

    #[test]
    fn virtual_geometry_follows_play_and_respects_explicit_modes() {
        use Geometry::*;
        for (flags, expected) in [
            (&[][..], Virtual),
            (&["--no-virtual-geometry"], Ordinary),
            (&["--cluster-geometry"], Clustered),
            (&["--cluster-geometry", "--no-virtual-geometry"], Clustered),
            (&["--cluster-geometry", "--virtual-geometry"], Virtual),
            (&["--virtual-geometry", "--no-virtual-geometry"], Ordinary),
            (&["--no-virtual-geometry", "--virtual-geometry"], Virtual),
        ] {
            let args = |prefix: &[&str]| {
                prefix
                    .iter()
                    .chain(flags)
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
            };
            let line = args(&["--play"]);
            let mut play = crate::play::parse_play_for_test(&line).unwrap();
            assert_eq!(play.geometry, expected, "{line:?}");
            let mut saved = eo_ui::settings::Settings::default();
            saved.apply_feature_preset("medium");
            crate::ui::apply_play_settings(&saved, &line, &mut play);
            assert_eq!(play.geometry, expected, "saved settings {line:?}");
            let look = crate::parse_args_from(&args(&["--play-look"])).unwrap();
            assert_eq!(look.geometry, expected, "capture {flags:?}");
            let net = crate::net::parse_args_for_test(&args(&["--connect", "local"])).unwrap();
            assert_eq!(net.geometry, expected, "multiplayer {flags:?}");
        }
        assert!(
            crate::play::play_look_default_table()
                .iter()
                .any(|(on, off, enabled)| on == "--virtual-geometry"
                    && off == "--no-virtual-geometry"
                    && *enabled)
        );
    }

    #[test]
    fn plain_tiers_and_benchmarks_do_not_inherit_the_play_default() {
        use Geometry::*;
        for tier in ["low", "medium", "high", "hyper"] {
            let raw = ["--quality".into(), tier.into()];
            assert_eq!(crate::parse_args_from(&raw).unwrap().geometry, Ordinary);
            let mut line = vec!["--play".into()];
            line.extend(raw);
            assert_eq!(
                crate::play::parse_play_for_test(&line).unwrap().geometry,
                Virtual
            );
        }
        let mut line = vec!["--play".into(), "--bench".into()];
        assert_eq!(
            crate::play::parse_play_for_test(&line).unwrap().geometry,
            Ordinary
        );
        line.push("--play-look".into());
        assert_eq!(
            crate::play::parse_play_for_test(&line).unwrap().geometry,
            Virtual
        );
        assert_eq!(
            crate::net::parse_args_for_test(&[
                "--connect".into(),
                "local".into(),
                "--net-bench".into()
            ])
            .unwrap()
            .geometry,
            Ordinary
        );
        assert_eq!(
            crate::parse_args_from(&["--bench".into(), "--virtual-geometry".into()])
                .unwrap()
                .geometry,
            Virtual
        );
    }

    #[test]
    fn city_startup_cooks_the_player_cell_and_keeps_shot_and_rollback_selection() {
        let downtown = crate::bench::spawn();
        let park = [downtown[0] - 5000., downtown[1] + 1500.];
        let landmark = |[x, z]: [f32; 2]| {
            GpuObject::new(ObjectKind::Landmark, [x, 0., z], [x + 5., 8., z + 7.], 0, 600, 0)
        };
        let objects = [landmark(downtown), landmark(park)];
        let visible = |shot, player, city| candidates(&objects, startup_eye(shot, player, city));
        assert_eq!(visible(None, Some(park), true), [1]);
        assert_eq!(visible(Some(park), Some(downtown), true), [1]);
        assert_eq!(visible(None, Some(park), false), [0]);
        assert_eq!(visible(None, Some([f32::NAN; 2]), true), [0]);
        assert_eq!(visible(None, None, true), [0]);
    }

    #[test]
    fn city_ranking_spends_both_limits_only_on_admissible_parents() {
        // Moving rows fill the old shortlist. Behind them, one rigid
        // landmark is wider than a camera bank and another fits exactly.
        let row = GpuObject::new(ObjectKind::Landmark, [120.; 3], [130.; 3], 0, 60, 0);
        let mut entries = vec![row; MAX_PARENTS];
        for (x, count) in [(148., 49_155), (188., 60), (208., 12)] {
            entries.push(GpuObject::new(ObjectKind::Landmark, [x; 3], [x + 3.; 3], 0, count, 0));
        }
        let n = MAX_PARENTS as u32;
        let eye = [128.; 2];
        let ranked = |words| rank_where(&entries, eye, words, |id, _| id >= MAX_PARENTS);
        assert!(candidates(&entries, eye).iter().all(|id| *id < n));
        assert_eq!(ranked(49_155 + 60), [n, n + 1]);
        assert_eq!(ranked(49_155 + 12), [n, n + 2]);
        assert_eq!(ranked(60), [n + 1]);
        assert_eq!(ranked(12), [n + 2]);
        assert!(ranked(0).is_empty());
    }

    #[test]
    fn city_ranking_backfills_shader_motion_and_bad_ranges_before_cooking() {
        let plain = scene::Vertex { pos: [0.; 3], normal: 0, color: 0 };
        let vertices = [
            scene::Vertex { normal: 26 << 24, ..plain },
            scene::Vertex { pos: [144., 144., 144.], ..plain },
            scene::Vertex { pos: [145., 144., 144.], ..plain },
            scene::Vertex { pos: [144., 145., 144.], ..plain },
            scene::Vertex { pos: [144., 144., 145.], ..plain },
        ];
        let indices = [0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2];
        let row = GpuObject::new(ObjectKind::Model, [128.; 3], [129.; 3], 0, 12, 0);
        let mut entries = vec![row; MAX_PARENTS + 1];
        entries.push(GpuObject { first_index: u32::MAX, ..row });
        entries.push(GpuObject { base_vertex: -1, ..row });
        let id = entries.len() as u32;
        entries.push(GpuObject { min: [144.; 3], max: [145.; 3], base_vertex: 1, ..row });
        let selected = rank_checked(
            &entries, [128.; 2], 12, MAX_PARENTS * CITY_RESERVE,
            |_, _| true, |_, o| cluster_geometry::rigid_source_supported(&vertices, &indices, o),
        );
        assert_eq!(selected, [id]);
        let cooked = cluster_geometry::cook_nanite_cached(
            &vertices, &indices, &entries, &selected, None, &[],
        ).unwrap();
        assert_eq!(cooked.object_ids, selected);
    }

    #[test]
    fn nanite_cutout_camera_only_preserves_open_quads_and_rejects_motion() {
        use eo_render::authored::{F_ALPHA_MASK, F_BLEND, F_UV0_MAPS, GpuMaterial, pack_uv0_f16};
        let mut s = scene::Scene {
            vertices: Vec::new(), indices: Vec::new(), objects: Vec::new(),
            stats: Default::default(), world_min: [128.; 3], world_max: [132.; 3],
        };
        for z in [128., 130.] {
            let first = s.vertices.len() as u32;
            for [u, v] in [[0.,0.], [1.,0.], [1.,1.], [0.,1.]] {
                s.vertices.push(scene::Vertex {
                    pos: [128. + u, 128. + v, z], normal: 0, color: pack_uv0_f16([u,v]),
                });
            }
            s.indices.extend([0,1,2,0,2,3].map(|i| first + i));
        }
        s.objects.push(GpuObject::new(ObjectKind::Model, [128.; 3], [132.; 3], 0, 12, 0));
        let mut m = GpuMaterial::vertex_colour();
        m.flags = F_UV0_MAPS | F_ALPHA_MASK;
        m.base[3] = 0.5;
        m.layer = 0;
        let select = |s: &scene::Scene, material, enabled, limit, moving: &[std::ops::Range<u32>]| {
            let mut features = eo_render::look::shader_features();
            features.park_aaa = enabled;
            eo_render::look::with_shader_features(features, || {
                static_candidates(s, [128.; 2], limit, Some(&[material]), None, moving)
            })
        };
        let selected = select(&s, m, true, Some(12), &[]);
        assert_eq!(selected, [0]);
        let cook = cluster_geometry::cook_camera_pages(
            &s.vertices, &s.indices, &s.objects, &selected, None, &selected, true,
        ).unwrap();
        assert_eq!(cook.clusters.len(), 1);
        assert!(cook.pages.is_empty());
        let replayed: Vec<u32> = cook.coarse_indices.iter()
            .flat_map(|&at| s.indices[at as usize..][..3].iter().copied()).collect();
        assert_eq!(replayed, s.indices);
        assert!(select(&s, m, false, Some(12), &[]).is_empty());
        assert!(select(&s, m, true, None, &[]).is_empty());
        assert!(select(&s, m, true, Some(12), &[4..5]).is_empty());
        let blend = GpuMaterial { flags: m.flags | F_BLEND, ..m };
        assert!(select(&s, blend, true, Some(12), &[]).is_empty());
        s.vertices[4].normal = 26 << 24;
        assert!(select(&s, m, true, Some(12), &[]).is_empty());
        s.vertices[4].normal = 0;
        s.vertices[4].color = 0x7c00; // non-finite UV
        assert!(select(&s, m, true, Some(12), &[]).is_empty());
        s.vertices[4] = s.vertices[0]; // weld across the two cards
        assert!(select(&s, m, true, Some(12), &[]).is_empty());

        s.objects[0].index_count = 6;
        s.indices.truncate(6);
        s.vertices.truncate(4);
        let single = select(&s, m, true, Some(6), &[]);
        assert_eq!(single, [0]);
        assert!(select(&s, m, true, Some(5), &[]).is_empty());
        assert!(select(&s, m, false, Some(6), &[]).is_empty());
        assert!(select(&s, m, true, Some(6), &[3..4]).is_empty());
        assert!(select(&s, m, true, None, &[]).is_empty());
        assert!(select(&s, GpuMaterial::vertex_colour(), true, Some(6), &[]).is_empty());
        assert!(candidates(&s.objects, [128.; 2]).is_empty());
        let cook = |rows: &[GpuMaterial]| cluster_geometry::cook_camera_material_pages(
            &s.vertices, &s.indices, &s.objects, &single, None, &single, true, rows,
        ).unwrap();
        let quad = cook(&[m]);
        assert_eq!(quad.object_ids, single);
        assert_eq!(quad.coarse_indices, [0, 3]);
        assert!(quad.pages.is_empty());
        assert!(cook(&[GpuMaterial::vertex_colour()]).object_ids.is_empty());
        assert!(cook(&[]).object_ids.is_empty());
        s.indices[3..].copy_from_slice(&[0, 1, 2]);
        assert!(select(&s, m, true, Some(6), &[]).is_empty());
    }

    #[test]
    fn nanite_static_and_city_cooks_leave_rewritten_parts_on_ordinary_draws() {
        let vertex = |pos| scene::Vertex { pos, normal: 0, color: 0 };
        let mut s = scene::Scene {
            vertices: [[128., 128., 128.], [129., 128., 128.], [128., 129., 128.],
                       [128., 128., 129.], [127., 129., 128.]].map(vertex).to_vec(),
            indices: Vec::new(),
            objects: Vec::new(),
            stats: Default::default(),
            world_min: [127.; 3],
            world_max: [129.; 3],
        };
        // The two models share a negative base. Vertex 2 is rewritten,
        // but the second part never references it despite spanning it.
        for (kind, fourth) in [(ObjectKind::Model, 2u32), (ObjectKind::Model, 4),
                               (ObjectKind::Landmark, 4)] {
            s.objects.push(GpuObject::new(
                kind, [127.; 3], [129.; 3], s.indices.len() as u32, 12, -10,
            ));
            s.indices.extend([0, 1, 3, 0, 3, fourth, 0, fourth, 1, 1, fourth, 3].map(|i| i + 10));
        }
        let rows = [eo_render::authored::GpuMaterial::vertex_colour()];
        let landmarks = eo_render::landmarks::LandmarkStatic::default();
        let choose = |s: &scene::Scene, limit, moving: &[std::ops::Range<u32>]| {
            static_candidates(s, [128.; 2], limit, Some(&rows), Some(&landmarks), moving)
        };
        assert_eq!(choose(&s, None, &[]), [0, 1]);
        assert_eq!(choose(&s, Some(12), &[]), [0]);
        let moving = [5..8, 1..1, 2..3];
        use crate::house_furnishings::{DynamicFrontDoorLiner, DynamicVertSpan, StuccoHouseDynamic};
        let interior = StuccoHouseDynamic {
            front_door: Some(DynamicFrontDoorLiner {
                hinge: [0.; 3], handle_world: [0.; 3], pick_min: [0.; 3], pick_max: [0.; 3],
                spans: vec![DynamicVertSpan { vertex_at: 2, rest: vec![s.vertices[2]] }],
            }),
            ..Default::default()
        };
        let mut house_ranges = vec![5..8];
        interior.extend_motion_ranges(&mut house_ranges);
        assert_eq!(house_ranges, [5..8, 2..3]);
        for x in [128., 928.] {
            s.vertices[2].pos[0] = x;
            for limit in [None, Some(12)] {
                let ids = choose(&s, limit, &moving);
                assert_eq!(ids, [1]);
                assert_eq!(choose(&s, limit, &house_ranges), [1]);
                let cooked = cluster_geometry::cook_nanite_cached(
                    &s.vertices, &s.indices, &s.objects, &ids, None, &[],
                ).unwrap();
                assert_eq!(cooked.object_ids, [1]);
                assert!(!cooked.clusters.is_empty());
                assert!(cooked.clusters.iter().all(|c| c.object_id == 1));
            }
        }
    }

    #[test]
    fn cluster_candidates_stay_on_static_near_geometry_and_ignore_blends() {
        let object = GpuObject::new(ObjectKind::Landmark, [0.; 3], [8.; 3], 0, 600, 0);
        let mut blend = object;
        blend.kind |= scene::BLEND_BIT;
        let mut distant = object;
        distant.min[0] = 5000.;
        distant.max[0] = 5010.;
        let mut far = object;
        far.lod_role = scene::LOD_LANDMARK_FAR;
        let entries = [object, blend, distant, far];
        assert_eq!(candidates(&entries, [8., 9.]), vec![0]);
        assert_eq!(candidates(&entries, [5000., 9.]), vec![2]);
        assert_eq!(
            candidates(&[object; MAX_PARENTS * 2], [0.; 2]).len(),
            MAX_PARENTS
        );
    }
}
