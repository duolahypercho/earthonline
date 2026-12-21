//! Diagnostic static selection and object namespaces.
use super::{cell_center, city_candidate, opaque_candidate, rank_where};
use crate::World;
use eo_render::{Renderer, scene::GpuObject};
use glam::Vec3;
use serde_json::{Value, json};

pub(crate) struct Startup {
    pub(super) eye: [f32; 2],
    pub(super) shortlist: Vec<u32>,
    pub(super) city_limit: Option<usize>,
    pub(super) camera_preparation: &'static str,
    pub(super) material_filter_applied: bool,
    pub(super) post_filter: Vec<u32>,
    pub(super) cooked_parents: Vec<u32>,
}

impl Startup {
    fn report(&self, objects: &[GpuObject]) -> Value {
        json!({
            "eye_xz_m": self.eye,
            "cell_center_xz_m": cell_center(self.eye),
            "source_shortlist": describe(objects, &self.shortlist),
            "filter_before_ranking": self.city_limit.is_some(),
            "city_index_limit": self.city_limit,
            "camera_preparation": self.camera_preparation,
            "material_filter_applied": self.material_filter_applied,
            "post_filter": describe(objects, &self.post_filter),
            "cooked_parents": describe(objects, &self.cooked_parents),
        })
    }
}

/// Exclusive end offsets in the renderer input object array. Empty arenas
/// have equal start and end, including when the default arena stores base 0.
pub(crate) struct Coverage {
    startup: Option<Startup>,
    ends: [usize; 5],
}

impl Coverage {
    pub(crate) fn new(startup: Option<Startup>, ends: [usize; 5], world: &World) -> Self {
        let coverage = Self { startup, ends };
        eprintln!(
            "city coverage startup: {}",
            json!({
                "namespace": "sf",
                "static_source_objects": world.scene.objects.len(),
                "static_material_rows": world.authored.materials.gpu.len(),
                "arena_ranges_half_open": coverage.ranges(),
                "static_selection": coverage.startup.as_ref().map(|s| s.report(&world.scene.objects)),
            })
        );
        coverage
    }

    fn ranges(&self) -> Value {
        let [source, models, kit, street, structures] = self.ends;
        json!({
            "static_source": [0, source],
            "models": [source, models],
            "kit": [models, kit],
            "street": [kit, street],
            "structures": [street, structures],
            "renderer_input_objects": structures,
        })
    }

    pub(crate) fn frame(&self, world: &World, renderer: &Renderer, eye: Vec3, frame_id: u64) {
        if let Some(scene) = renderer.planet_scene() {
            let local = eye.as_dvec3().to_array();
            eprintln!(
                "city coverage frame: {}",
                json!({
                    "frame_id": frame_id,
                    "namespace": "regional",
                    "sf_early_probe": "skipped_regional_namespace",
                    "eye_local_m": local,
                    "eye_ecef_m": scene.frame.world(local).0,
                    "origin_ecef_m": scene.frame.world([0.; 3]).0,
                    "registered_objects": scene.objects.len(),
                    "building_draw_objects": scene.buildings.objects.len(),
                    "registered_building_primitives": scene.buildings.primitives.len(),
                    "triangles": scene.triangles(),
                    "geometry_bytes": scene.bytes(),
                })
            );
            return;
        }
        let objects = &world.scene.objects;
        let xz = [eye.x, eye.z];
        // A diagnostic shortlist only. Never offer it back to the renderer.
        let around_eye = xz.iter().all(|v| v.is_finite()).then(|| {
            // This is only a bounds/kind/parent estimate. Ranking still
            // applies the real parent and index budgets before opacity.
            let mut nearby = std::collections::BTreeMap::<u32, [u64; 4]>::new();
            let shortlist = rank_where(objects, xz, super::MAX_INDICES, |_, o| {
                let bin = nearby.entry(o.object_kind()).or_default();
                let n = u64::from(o.index_count / 3);
                bin[0] += 1;
                bin[1] += n;
                if opaque_candidate(o, &world.authored.materials.gpu) {
                    bin[2] += 1;
                    bin[3] += n;
                }
                true
            });
            let opaque: Vec<_> = shortlist
                .iter()
                .copied()
                .filter(|&id| {
                    opaque_candidate(&objects[id as usize], &world.authored.materials.gpu)
                })
                .collect();
            let installed = self
                .startup
                .as_ref()
                .map(|s| s.cooked_parents.as_slice())
                .unwrap_or_default();
            let city_limit = self.startup.as_ref().and_then(|s| s.city_limit);
            let ranked = city_limit.map(|n| {
                rank_where(objects, xz, n, |id, o| city_candidate(world, id, o))
            });
            let overlap: Vec<_> = opaque
                .iter()
                .copied()
                .filter(|id| installed.contains(id))
                .collect();
            json!({
                "cell_center_xz_m": cell_center(xz),
                "before_ranking_by_kind": nearby,
                "before_ranking_columns": ["parents","triangles","opaque_parents","opaque_triangles"],
                "parent_limit": super::MAX_PARENTS,
                "index_limit": super::MAX_INDICES,
                "source_shortlist": describe(objects, &shortlist),
                "opaque_pre_vertex_eligibility": describe(objects, &opaque),
                "opaque_already_cooked": describe(objects, &overlap),
                "city_index_limit": city_limit,
                "city_pre_vertex_ranking": ranked.as_ref().map(|ids| describe(objects, ids)),
            })
        });
        let cluster = super::stats(renderer).map(|mut stats| {
            // Retain serial-associated state without the optional visible samples.
            if let Some(map) = stats.as_object_mut() {
                map.remove("visible_samples");
            }
            stats
        });
        eprintln!(
            "city coverage frame: {}",
            json!({
                "frame_id": frame_id,
                "namespace": "sf",
                "eye_m": eye.to_array(),
                "sf_early_probe": "requires_same_frame_renderer_receipt",
                "static_material_rows": world.authored.materials.gpu.len(),
                "static_source_objects": objects.len(),
                "arena_ranges_half_open": self.ranges(),
                "static_selection": self.startup.as_ref().map(|s| s.report(objects)),
                "camera_shortlist": around_eye,
                "cluster_feedback_previous_submissions": cluster,
            })
        );
    }
}

/// Resolve selected source buildings to absolute renderer LOD groups and the
/// real native kit planner inputs. Call once after streaming has settled and
/// keep the resulting report with the shot receipt. Planning here is bounded
/// to selected buildings and serves only as diagnostic provenance.
pub(crate) fn city_building_probe(world: &World, models: &crate::models::ModelRuntime) -> Option<Value> {
    const MAX_BUILDINGS: usize = 16;
    let requested = std::env::var("EO_LAB_CITY_PROBE_BUILDINGS").ok()?;
    let ids: Vec<&str> = requested
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .take(MAX_BUILDINGS + 1)
        .collect();
    if ids.is_empty() || ids.len() > MAX_BUILDINGS {
        return Some(json!({
            "status": "invalid_selection",
            "max_buildings": MAX_BUILDINGS,
        }));
    }

    let (Some(set), Some(runtime)) = (&world.kit, &models.kit) else {
        return Some(json!({"status": "kit_unavailable"}));
    };
    let Some(city) = runtime.kit_city() else {
        return Some(json!({"status": "kit_city_pending"}));
    };
    let rows: Vec<_> = ids
        .iter()
        .map(|id| {
            let key = id.trim_start_matches("sf-building-");
            let Some(i) = city.records.iter().position(|r| r.key == key) else {
                return json!({"requested_id": id, "status": "record_missing"});
            };
            let rec = &city.records[i];
            let Some(source) = world.city.buildings.get(i).filter(|b| b.id == rec.key) else {
                return json!({"requested_id": id, "status": "source_index_mismatch"});
            };
            let group = set.building_group.get(i).copied().filter(|&g| g != eo_render::scene::NO_GROUP);
            let claimed = world.landmark_claims.contains(&rec.key);
            let group_kind = group
                .and_then(|g| g.checked_sub(set.group_base))
                .and_then(|g| set.groups.get(g as usize))
                .map(|g| g.kind);
            let tile_index = group.and_then(|g| {
                let local = g.checked_sub(set.group_base)?;
                set.tiles.iter().position(|t| {
                    local >= t.group_first
                        && t.buildings.get((local - t.group_first) as usize) == Some(&(i as u32))
                })
            });
            let mut row = json!({
                "status": if group.is_some() && tile_index.is_some() { "mapped" } else { "no_kit_group_or_tile" },
                "requested_id": id,
                "id": rec.id,
                "source_id": source.id,
                "building_index": i,
                "lod_group": group,
                "kit_group_kind": group_kind,
                "tile_index": tile_index,
                "tile_key": tile_index.map(|t| set.tiles[t].key),
                "claimed": claimed || group_kind == Some(eo_render::kit::GROUP_KIND_CLAIMED),
                "planner_excluded": city.excluded.contains(&i),
            });
            if group.is_some() && tile_index.is_some() {
                if let Some(&fallback_y) = set.base_y.get(i) {
                    row["plan"] = city_probe_plan(&city, set.streets.as_deref(), i, f64::from(fallback_y));
                }
            }
            row
        })
        .collect();
    Some(json!({
        "status": "ready",
        "namespace": "sf",
        "pcg_city_infill_enabled": eo_kit::pcg::city_infill_enabled(),
        "pcg_opening_trim_enabled": eo_kit::pcg::pcg_opening_trim_enabled(),
        "rows": rows,
    }))
}

fn city_probe_plan(
    city: &eo_kit::city::KitCity,
    streets: Option<&eo_street::StreetWorld>,
    i: usize,
    fallback_y: f64,
) -> Value {
    let floor = streets.map(|sw| eo_render::kit::kit_floor(city, sw, i as u32).0);
    let base_y = floor.map(|f| f.y).unwrap_or(fallback_y);
    let Some(planned) = eo_render::kit::plan_kit_building(city, streets, i as u32, base_y) else {
        return json!({"status": "unplanned", "base_y_m": base_y});
    };
    let plan = &planned.plan;
    let coverage = eo_kit::pcg::city_infill_coverage(plan);
    // Use the cook's final floor. This is a fresh plan, not proof that
    // this group was resident, selected or shaded in the captured frame.
    let floor_y = if plan.base_y.is_nan() { base_y } else { plan.base_y };
    let age = eo_kit::appearance::planned_appearance(&city.records[i], &planned, floor_y);
    let stamped = eo_kit::pcg::stamped_trim_levels(age);
    let eligible = match &stamped {
        Some(levels) => levels.clone(),
        None if eo_kit::pcg::pcg_opening_trim_enabled() => Vec::new(),
        None => eo_kit::pcg::opening_trim_levels(plan, age),
    };
    let mode = match &stamped {
        Some(levels) if levels.is_empty() => "suppress-only",
        Some(_) => "courses",
        None => "untagged",
    };
    let pcg = plan.extra.get("pcgCityInfill");
    let selected: Vec<_> = pcg
        .and_then(|v| v["edges"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_u64())
        .collect();
    let edges: Vec<_> = planned
        .frame
        .edges
        .iter()
        .filter(|edge| selected.contains(&(edge.index as u64)))
        .filter_map(|edge| {
            let record = plan.edges.iter().find(|e| e.index == edge.index)?;
            let openings: Vec<_> = record
                .openings
                .iter()
                .filter(|o| o.storey > 0 && o.type_ == "punched")
                .collect();
            if openings.is_empty() {
                return None;
            }
            // Opening records already use world y. Use the real edge basis for
            // candidate camera poses, including a close pose inside the
            // infill rule's minimum clear depth.
            let y0 = openings.iter().map(|o| o.y0).fold(f64::INFINITY, f64::min);
            let y1 = openings.iter().map(|o| o.y1).fold(f64::NEG_INFINITY, f64::max);
            let (x, z) = edge.basis.at(edge.length * 0.5, 0.);
            let target_y = (y0 + y1) * 0.5;
            // A wall midpoint often hits a pier or a floor slab. Aim both
            // close views through a punched opening near the wall centre.
            let aperture = openings.iter().copied().min_by(|a, b| {
                let d = |s: f64, y: f64| (s - edge.length).hypot(y - 2. * target_y);
                d(a.s0 + a.s1, a.y0 + a.y1).total_cmp(&d(b.s0 + b.s1, b.y0 + b.y1))
            })?;
            let s = (aperture.s0 + aperture.s1) * 0.5;
            let y = (aperture.y0 + aperture.y1) * 0.5;
            let (ax, az) = edge.basis.at(s, 0.);
            let close_camera = |offset: f64| {
                let (ex, ez) = edge.basis.at((s + offset).clamp(0., edge.length), 3.2);
                json!({"eye": [ex, y + 0.3, ez], "look_at": [ax, y, az]})
            };
            let (ux, uz) = edge.basis.at(edge.length * 0.5, (edge.length * 0.85).clamp(8., 24.));
            Some(json!({
                "edge_index": edge.index,
                "role": edge.role,
                "length_m": edge.length,
                "midpoint_xz_m": [x, z],
                "outward_xz": edge.basis.n,
                "opening_count": openings.len(),
                "opening_y_range_m": [y0, y1],
                "upper_camera": {"eye": [ux, y1 + 2., uz], "look_at": [x, target_y, z]},
                "opening": {"id": aperture.id, "s": [aperture.s0, aperture.s1], "y": [aperture.y0, aperture.y1]},
                "close_camera": close_camera(0.),
                "oblique_camera": close_camera(if s < edge.length * 0.5 { 2. } else { -2. }),
            }))
        })
        .collect();
    json!({
        "status": "planned",
        "plan_id": plan.id,
        "archetype": planned.classified.archetype,
        "centroid_xz_m": [planned.frame.centroid.x, planned.frame.centroid.z],
        "kit_floor": floor.map(|f| json!({"y_m": f.y, "from_front": f.from_front, "clamped": f.clamped})),
        "base_y_m": plan.base_y,
        "roof_y_m": plan.base_y + plan.envelope.roof_top,
        "pcg_city_infill": pcg,
        "eligible_trim_y_m": eligible,
        "trim_stamp": mode,
        "stamped_trim_y_m": stamped,
        "trim_age_w_bits": age[3].to_bits(),
        "city_infill_coverage": {
            "edges": coverage.edges,
            "openings": coverage.openings,
            "glass_parts": coverage.glass_parts,
        },
        "edges": edges,
    })
}

/// Lists are bounded by the static selection cap. IDs are scene-array indices,
/// materials are parent GPU rows, triangles are complete source index triples
/// before vertex validation, hierarchy or visibility.
fn describe(objects: &[GpuObject], ids: &[u32]) -> Value {
    let mut indices = 0u64;
    let mut triangles = 0u64;
    let mut by_id = Vec::with_capacity(ids.len());
    for &id in ids {
        let Some(object) = objects.get(id as usize) else {
            return json!({"invalid_object_id": id});
        };
        indices += u64::from(object.index_count);
        triangles += u64::from(object.index_count / 3);
        by_id.push([
            id,
            object.material,
            object.kind,
            object.lod_role,
            object.index_count,
        ]);
    }
    json!({
        "objects": ids.len(),
        "source_indices": indices,
        "source_complete_triangles": triangles,
        "row_fields": ["object_id", "material_id", "kind_bits", "lod_role", "source_indices"],
        "rows": by_id,
    })
}

#[cfg(test)]
mod tests {
    use super::super::candidates;
    use super::*;
    use eo_render::{
        authored::{F_ALPHA_MASK, GpuMaterial},
        scene::{self, ObjectKind},
    };

    #[test]
    fn cells_follow_negative_and_exact_boundaries() {
        assert_eq!(cell_center([-0.1, -256.]), [-128., -128.]);
        assert_eq!(cell_center([-256.1, 0.]), [-384., 128.]);
        assert_eq!(cell_center([256., 255.9]), [384., 128.]);
    }

    #[test]
    fn shortlist_includes_distance_boundary_and_excludes_beyond() {
        let edge = GpuObject::new(
            ObjectKind::Landmark,
            [640., 0., 0.],
            [641., 2., 2.],
            0,
            12,
            0,
        );
        let beyond = GpuObject::new(
            ObjectKind::Landmark,
            [640.25, 0., 0.],
            [641., 2., 2.],
            0,
            12,
            0,
        );
        assert_eq!(candidates(&[edge, beyond], [0., 0.]), vec![0]);
    }

    #[test]
    fn source_census_observes_eligible_overflow_without_changing_selection() {
        let edge = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 12, 0);
        let objects = vec![edge; super::super::MAX_PARENTS + 5];
        let mut n = 0;
        let picked = rank_where(&objects, [0., 0.], super::super::MAX_INDICES, |_, _| {
            n += 1;
            true
        });
        assert_eq!(n, objects.len());
        assert_eq!(picked.len(), super::super::MAX_PARENTS);
        assert_eq!(picked, candidates(&objects, [0., 0.]));
    }

    #[test]
    fn parent_opaque_filter_matches_production() {
        let material = GpuMaterial::vertex_colour();
        let mut masked = material;
        masked.flags |= F_ALPHA_MASK;
        let mut partial = material;
        partial.base[3] = 0.5;
        let rows = [material, masked, partial];
        let mut object = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 12, 0);
        object.material = 0;
        assert!(opaque_candidate(&object, &rows));
        for id in [1, 2, 3] {
            object.material = id;
            assert!(!opaque_candidate(&object, &rows));
        }
        object.material = 0;
        object.kind |= scene::BLEND_BIT;
        assert!(!opaque_candidate(&object, &rows));
    }

    #[test]
    fn source_summary_keeps_ids_and_counts_complete_triples() {
        let a = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 14, 0);
        let b = GpuObject::new(ObjectKind::Building, [0.; 3], [1.; 3], 0, 8, 0);
        let report = describe(&[a, b], &[1, 0]);
        assert_eq!(report["source_indices"], 22);
        assert_eq!(report["source_complete_triangles"], 6);
        assert_eq!(report["rows"][0][0], 1);
        assert_eq!(report["rows"][1][0], 0);
        assert_eq!(describe(&[a], &[1])["invalid_object_id"], 1);
    }

    #[test]
    fn city_building_probe_selected_sf_camera_hints() {
        let root = eo_kit::repo_root().unwrap();
        let paths = eo_data::DataPaths { repo_root: root.clone() };
        let (source, city) = eo_kit::city::KitCity::load(&root).unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        for key in ["256062979", "262740297", "286451082"] {
            let i = city.records.iter().position(|r| r.key == key).unwrap();
            assert_eq!(source.buildings[i].id, key);
            let ground_y = source.buildings[i]
                .ring
                .iter()
                .map(|p| elevation.ground(f64::from(p[0]), f64::from(p[1])))
                .fold(f64::INFINITY, f64::min);
            // The street-front floor is available in the shot's runtime.
            // Here the kit's normal no-streets floor supplies a first pose.
            let detailed = eo_kit::pcg::with_city_infill(true, || city_probe_plan(&city, None, i, ground_y));
            let stock = eo_kit::pcg::with_city_infill(false, || city_probe_plan(&city, None, i, ground_y));
            eprintln!("city building camera hints (no-streets floor): {detailed}");
            assert_eq!(detailed["status"], "planned");
            assert_eq!(detailed["plan_id"], stock["plan_id"]);
            assert_eq!(detailed["base_y_m"], stock["base_y_m"]);
            assert!(stock["eligible_trim_y_m"].as_array().unwrap().is_empty());
            assert_eq!(stock["trim_stamp"], "untagged");
            assert!(stock["stamped_trim_y_m"].is_null());
            if key == "262740297" {
                let courses = detailed["eligible_trim_y_m"].as_array().unwrap();
                assert!(!courses.is_empty(), "selected block lost all fitted trim: {detailed}");
                for y in courses {
                    let y = y.as_f64().unwrap();
                    assert!(y > ground_y && y < detailed["roof_y_m"].as_f64().unwrap());
                }
            }
            assert_eq!(stock["city_infill_coverage"]["openings"], 0);
            assert!(detailed["city_infill_coverage"]["openings"].as_u64().unwrap() > 0, "{key}");
            let edges = detailed["edges"].as_array().unwrap();
            assert_eq!(edges.len() as u64, detailed["city_infill_coverage"]["edges"].as_u64().unwrap());
            for edge in edges {
                let point = |field: &str, coordinate: usize| edge["close_camera"][field][coordinate].as_f64().unwrap();
                let y = &edge["opening"]["y"];
                assert!(y[0].as_f64().unwrap() < point("look_at", 1) && point("look_at", 1) < y[1].as_f64().unwrap());
                assert_eq!(edge["close_camera"]["look_at"], edge["oblique_camera"]["look_at"]);
                assert_ne!(edge["close_camera"]["eye"], edge["oblique_camera"]["eye"]);
                let dx = point("eye", 0) - point("look_at", 0);
                let dz = point("eye", 2) - point("look_at", 2);
                assert!((dx.hypot(dz) - 3.2).abs() < 1e-6);
                let normal = edge["outward_xz"].as_array().unwrap();
                assert!(dx * normal[0].as_f64().unwrap() + dz * normal[1].as_f64().unwrap() > 0.0);
            }
        }
    }
}
