//! One controller for live renderer flags (the runtime-safe option booleans the live
//! editor, the MCP scene and the command line all share).
//!
//! `SPECS` is generated from the renderer options and includes the runtime-safe
//! options. LOOK_OPTIONS and SHADER_OPTIONS also inventory startup and compiled
//! booleans automatically for rendering diagnostics. Every surface (editor sync/send, MCP
//! `earth_features`/`earth_apply`, the Flags panel rows, the command line and
//! its controller) reads it, so a new live bool added to `SkyOptions` is picked
//! up automatically. The controller can set every matching flag on or off, or
//! toggle every matching flag, and it accepts a name-prefix filter as well as
//! the actual command-line parameter forms (`--fog` / `--no-fog`, ...).
use anyhow::{Context, Result, bail, ensure};
use eo_render::look::LookOptions;
use serde_json::Value;

/// Process switches read directly by the renderer before the first frame.
/// The launch report records requests. Adapter and OS support still apply.
pub(crate) const RENDERER_KILLS: &[&str] = &[
    eo_render::counted::MotionBounds::SWITCH, eo_render::counted::CutWindow::SWITCH,
    eo_render::counted::TurnMemory::SWITCH, eo_render::counted::OverflowWindow::SWITCH,
    eo_render::probe::ProbeFaceCounts::SWITCH, eo_render::look::RecoveryCascades::SWITCH,
    eo_render::alloc::VmBlocks::SWITCH, "--no-lamp-spread", "--no-far-street-light",
];

pub(crate) fn renderer_override(flag: &str, look: &mut LookOptions) -> bool {
    match flag {
        "--no-atlas2" => look.facade &= !eo_render::facade::RUN_ATLAS2,
        "--no-probe" => look.facade &= !eo_render::facade::RUN_PROBE,
        "--no-probe-defer" => look.facade &= !eo_render::facade::RUN_PROBE_DEFER,
        _ => return RENDERER_KILLS.contains(&flag),
    }
    true
}

/// One live boolean flag: its live-editor field name, its CLI parameter base
/// (`--<cli>` / `--no-<cli>`), and its `LookOptions` accessors.
pub struct FlagSpec {
    pub name: &'static str,
    pub cli: &'static str,
    pub get: fn(&LookOptions) -> bool,
    pub set: fn(&mut LookOptions, bool),
}

/// One live boolean flag backed by a runtime renderer switch outside
/// `LookOptions` (e.g., `eo_render::agents::set_npc_realism`), controllable
/// live via the F2 Flags panel and `earth_apply`.
pub struct RuntimeFlagSpec {
    pub name: &'static str,
    pub cli: &'static str,
    pub get: fn() -> bool,
    pub set: fn(bool),
}

/// Runtime-backed live boolean flags exposed alongside `SPECS` in the F2
/// Flags panel and `earth_apply` / `earth_features`.
pub const RUNTIME_SPECS: &[RuntimeFlagSpec] = &[RuntimeFlagSpec {
    name: "npc_realism",
    cli: "npc-realism",
    get: eo_render::agents::npc_realism,
    set: eo_render::agents::set_npc_realism,
}];

// Built by eo-app/build.rs from the renderer option structs.
include!(concat!(env!("OUT_DIR"), "/sky_flags_generated.rs"));

pub(crate) fn launch_options(look: &LookOptions) -> std::collections::BTreeMap<String, bool> {
    let mut values = std::collections::BTreeMap::new();
    for (name, read) in LOOK_OPTIONS {
        if let Some(value) = read(look) {
            values.insert(name.rsplit('.').next().unwrap().replace('_', "-"), value);
        }
    }
    // Launch profiles record whether a feature runs. The live report retains its
    // numeric level (for example, the number of shadowed lights).
    for (name, read) in LEVEL_OPTIONS {
        values.insert(name.rsplit('.').next().unwrap().replace('_', "-"), read(look) != 0);
    }
    for spec in SPECS {
        values.insert(spec.cli.to_string(), (spec.get)(look));
    }
    values
}

pub(crate) mod lumen;

/// Launch prerequisites only. A cut can have buildings without a single
/// visible upward face using this finish.
pub(crate) fn planet_roof_laps_active(renderer: &eo_render::Renderer) -> bool {
    renderer.look.compiled_features().planet_roof_laps
        && renderer.cc0.run_bits() & eo_render::cc0::RUN_WALLS != 0
        && renderer.planet_scene().is_some_and(|s| !s.buildings.objects.is_empty())
}

/// The traced scene may register an idle proxy, a skin source, or neither.
/// A registration or upload alone is not evidence of a hit or a visible pixel.
fn portrait_status(renderer: &eo_render::Renderer, agents: &eo_render::agents::AgentsGpu) -> Option<Value> {
    use serde_json::json;
    let p = agents.portrait()?;
    let hero = agents.hero();
    // The regional renderer parks SF models and can retain the last city upload.
    let current = hero.filter(|_| renderer.planet_scene().is_none() && agents.enabled());
    let draws = current.map(|h| h.portrait_draws());
    let uploaded = |p: &eo_render::agents::PortraitRegistration| {
        let h = current?;
        let (slot, inst) = h.uploaded_portrait(p.model, p.base_vertex)?;
        let [pose_slot, joints, layers, flags] = inst.rig_info;
        let head = layers & 0xffff;
        let body = (layers >> 16).checked_sub(1).unwrap_or(head);
        let (heads, bodies) = h.hd_layer_counts();
        let row = draws.as_ref()?.as_array()?.iter()
            .find(|d| d["slot"] == slot && d["model"] == p.model)?;
        Some(json!({
            "slot":slot, "pose_slot":pose_slot, "agent_index":inst.mesh_slice[3],
            "position_scale":inst.pos_scale, "joints":joints, "vertices":inst.mesh_slice[1],
            "morphs": flags & eo_agents::HERO_FLAG_MORPHS != 0,
            "hd_head": flags & eo_agents::HERO_FLAG_HD_HEAD != 0 && head < heads,
            "hd_body": flags & eo_agents::HERO_FLAG_HAS_HD_BODY != 0 && body < bodies,
            "inset_caster":row["inset_selected"],
            "scheduled_strands":row["scheduled_strands"]
        }))
    };
    let members = agents.portraits().iter().map(|actor| json!({
        "name":actor.name, "model":actor.model, "hair":actor.hair.map(|cut| cut.as_str()),
        "stature_m":actor.stature_m, "speech_rig":actor.speech_rig, "near_mesh":actor.near_mesh,
        "base_vertex":actor.base_vertex, "vertices":actor.vertices,
        "trace_source_vertices_lod0_lod1":actor.trace_skin_vertices, "uploaded":uploaded(actor)
    })).collect::<Vec<_>>();
    Some(json!({
        "members":members, "hair":p.hair.map(|cut| cut.as_str()),
        "name":p.name, "manifest_sha256":p.manifest_sha256, "model":p.model,
        "fit_sha256": p.fit_sha256, "stature_m": p.stature_m,
        "base_vertex":p.base_vertex, "vertices":p.vertices, "agents_enabled":agents.enabled(),
        "idle_proxy_registered":renderer.rt_scene().is_some_and(|s| agents.model_ray_tracing(s, p.model)),
        "trace_source_vertices_lod0_lod1":p.trace_skin_vertices,
        "trace_slot_vertex_limit":eo_render::rt_match::SKIN_MAX_VERTS,
        "trace_pose_requested": eo_render::pbr_pipeline::metahuman_trace_pose(),
        "trace_skin_dispatch":renderer.view_rt_scene()
            .filter(|_| renderer.planet_scene().is_none() && renderer.trace_camera_supported())
            .and_then(|scene| scene.selected_skin(p.model))
            .map(|pick| json!({
                "agent_index":pick.agent, "slot":pick.slot, "lod":pick.lod, "vertices":pick.key.vcount,
                "live_vertices":pick.live_vertex_count(),
                "pose_source":if pick.live_vertex_count() > 0 { "live_hero" } else { "baked_clip" }
            })),
        "hero_feature_bits":hero.map(|h| h.features().to_bits()),
        "hero_resource_bytes":hero.map(|h| h.bytes),
        "in_city_view":renderer.planet_scene().is_none(),
        "portrait_draws":draws,
        "uploaded":uploaded(p)
    }))
}

/// Shaders on screen and whether each has its settled build.
fn settled_rows(rows: Option<Vec<eo_render::settled_uniforms::Bin>>) -> Option<Vec<serde_json::Value>> {
    Some(rows?.into_iter().map(|b| serde_json::json!({
        "bin":b.label,"pixels":b.pixels,"estimated":b.estimated,"settled":b.settled,"for_s":b.for_s,
    })).collect())
}

/// Actual attached passes and agent pipeline, inexpensive enough for status.
pub fn rendering_status(renderer: &eo_render::Renderer) -> Value {
    use serde_json::json;
    let agents = renderer.agents.get().map(|agents| json!({
        "pipeline": if agents.compact_pipeline_reason().is_some() {"compact"} else {"full"},
        "fallback_reason": agents.compact_pipeline_reason(),
        "rt_wardrobe_upload": agents.rt_wardrobe_upload(),
        "people_wardrobe_upload": agents.hero().and_then(|h| h.wardrobe_upload()),
        "hero_light_field_receivers": agents.hero().map(|h| {
            let [skin, eyes] = h.light_field_receivers_ready();
            json!({ "skin_and_cloth": skin, "opaque_eyes": eyes })
        }),
        "rail_reflection_shader": agents.rail_reflection_shader(),
        "car_receiver_ready": agents.car_receiver_ready(),
        "people_receiver_ready": agents.people_receiver_ready(),
        "people_receiver_slots": agents.people_receiver_slots(),
        "npc_realism": eo_render::agents::npc_realism(),
        "npc_planning": crate::agents::planning::status(),
        "npc_live_motion": eo_agents::npc_live_motion::enabled(),
        "receivers_by_kind": agents.receivers_by_kind(),
        "player_trace_sample": (renderer.planet_scene().is_none() && agents.enabled() && renderer.trace_camera_supported())
            .then(|| agents.player_trace_sample()).flatten(),
        "metahuman_actor": portrait_status(renderer, agents),
        "metahuman_crowd": agents.residents().first().map(|head| json!({
            "manifest_sha256": head.manifest_sha256,
            "members": agents.residents().iter().map(|person| json!({
                "name": person.name, "model": person.model,
                "hair": person.hair.map(|h| h.as_str()), "stature_m": person.stature_m,
                "vertices": person.vertices,
                "live_slot": agents.hero().filter(|_| agents.enabled() && renderer.planet_scene().is_none())
                    .and_then(|gpu| gpu.uploaded_portrait(person.model, person.base_vertex))
                    .map(|(slot, _)| slot)
            })).collect::<Vec<_>>()
        }))
    }));
    let lumen = lumen::state(renderer);
    let probes = renderer.reflection_probe_status();
    let view_trace = renderer.view_rt_scene().is_some() && renderer.trace_camera_supported();
    let mut status = json!({
        "lumen":lumen,
        "virtual_shadow_maps":renderer.virtual_shadow_stats(),
        // Cumulative on this pipeline. A night frame can enter the pass
        // without tracing. A delayed readback is not itself a skipped trace.
        "rt_shadow_counters":renderer.rt_shadow().map(|shadow| {
            let stats = shadow.stats();
            json!({
                "frames":stats.frames,
                "traced_frames":stats.traced_frames,
                "sun_active":renderer.look.sun_shadow_active()
            })
        }),
        "wind_leaf_shadows":renderer.view_rt_scene().filter(|_| view_trace).and_then(|s| s.wind_leaf_stats()),
        "virtual_texturing":renderer.cc0.virtual_report(),
        "vt_split_feedback":renderer.vt_split_status(),
        "vt_visible_feedback":renderer.vt_visible_status(),
        "city_depth_first_passes":renderer.city_solid_draws(),
        "city_bins":renderer.city_bins_status(),
        "local_ray_structures":renderer.view_rt_scene().map(|s| s.local_status()),
        "ray_body_refits":renderer.view_rt_scene().map(|_| eo_render::rt_scene::refit::status()),
        "trusted_loops":eo_render::pipeline_threads::trusted_loops(),
        "settled_uniforms":eo_render::settled_uniforms::status(),
        "fast_ray_structures":eo_render::pipeline_threads::fast_ray_structures(),
        "planet": renderer.planet_scene().map(|scene| json!({
            "objects":scene.objects.len(), "triangles":scene.triangles(), "geometry_bytes":scene.bytes(),
            "lighting":renderer.planet_lighting_status(),
            "clusters":renderer.planet_cluster_status(),
            "surface":renderer.planet_surface_status(),
            "trees":renderer.planet_plant_status()
        })),
        "gpu_passes": {
            "ray_queries":renderer.gpu_device().features().contains(eo_render::wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            "traced_scene":view_trace,
            "tlas_live": view_trace && renderer.view_rt_scene().is_some_and(|s|s.live()),
            "rt_gi":view_trace && renderer.rt_gi().is_some(),
            "restir_di":view_trace && renderer.restir_di_active(),
            "restir_final_visibility":view_trace && renderer.restir_final_visibility(),
            "restir_ordered_proposals":view_trace && renderer.restir_ordered_proposals(),
            "restir_split_direct":view_trace && renderer.restir_split_direct(),
            "lumen_screen_probes":lumen["screen_probes"]["active"],
            "lumen_probe_visibility":lumen["probe_visibility"]["active"],
            "lumen_screen_trace":lumen["screen_trace"]["active"],
            "lumen_surface_cache":lumen["surface_cache"]["active"],
            "lumen_radiosity":lumen["radiosity"]["active"],
            "lumen_radiance_cache":lumen["radiance_cache"]["active"],
            "lumen_reflections":lumen["reflections"]["active"],
            "lumen_reflection_hemisphere":view_trace && renderer.rt_reflect().is_some_and(|r| r.lumen_hemisphere_active()),
            "rt_reflect":view_trace && renderer.rt_reflect().is_some(),
            "rt_shadow":view_trace && renderer.rt_shadow().is_some(),
            "rt_contact":view_trace && renderer.rt_contact().is_some(),
            "radiance_cache":view_trace && renderer.radiance_cache().is_some(),
            "sharc":view_trace && renderer.rt_sharc().is_some(),
            "path_trace":view_trace && renderer.rt_path_trace().is_some(),
            "cc0_materials":renderer.cc0.is_on(),
            "reflection_probes":probes["active"],
            "registered_interior_volumes":renderer.look.interior_volume_count()
        },
        "furnished_rooms":eo_render::furnished_rooms::status(),
        "agents":agents,
        "surface_optics":eo_render::surface_optics::enabled(),
        "mirrored_windows_requested":eo_render::mirrored_windows::on(),
        "glass_by_material":renderer.glass_runs_status(),
        "light_by_cause":eo_render::light_by_cause::status(),
        "light_field_link_history":renderer.light_field_link_history(),
        "nanite_pages":renderer.cluster_draw.as_ref().filter(|_| renderer.planet_scene().is_none())
            .map(|draw| crate::cluster_scene::gameplay_pages(draw))
    });
    // (the macro above is as long as it can be)
    status["reflection_probes"] = probes;
    status["gpu_passes"]["restir_receivers"] = renderer.restir_receiver_report();
    status["gpu_passes"]["local_shadow_receivers"] = renderer.local_shadow_receiver_report();
    if renderer.planet_scene().is_none() && let Some(props) = renderer.props.get() {
        status["nanite_foliage"] = json!(props.foliage_diagnostics());
        status["fig_assembly"] = props.fig_diagnostics();
    }
    if eo_render::rigid_vegetation::grove::voxels_requested()
        && status["nanite_foliage"]["groves"]["voxels"].is_null()
    {
        let foliage = &status["nanite_foliage"];
        let reason = if renderer.planet_scene().is_some() {
            "City groves are parked during regional flight"
        } else {
            foliage["groves"]["fallback"].as_str()
                .or_else(|| foliage["fallback"].as_str())
                .unwrap_or("Requires an active grove with resident wood and blade geometry")
        };
        let fallback = json!({
            "requested": true, "prepared": 0, "camera_draws": 0, "c0_draws": 0,
            "velocity_draws": 0, "fallback": reason
        });
        status["nanite_foliage"]["groves"]["voxels"] = fallback;
    }
    status["frame_order"] = eo_render::frame_order::status();
    status["settled_bins"] = json!(settled_rows(eo_render::settled_uniforms::bins()));
    status["settled_waiting"] = json!(settled_rows(eo_render::settled_uniforms::waiting()));
    // added here: one more row in the literal passes `json!`'s recursion limit
    status["shadow_draw_bounds"] = renderer.shadow_draw_bounds_status();
    status["sun_cutout_shadows"] = renderer.look.sun_cutout_status();
    // added only when asked for (and one more key is past what `json!` expands)
    // (`--idle-lamp-maps-rest`) why the lamp and headlight depth passes did or did not rest
    status["lamp_maps_rest"] = serde_json::json!(renderer.light_shadow.stats().rest_why);
    status["gpu_passes"]["software_vehicles"] = renderer.ambient.software_status(renderer);
    status["gpu_passes"]["terrain_visibility"] = renderer.ambient.terrain_status(renderer);
    status["gpu_passes"]["lumen_hair"] = renderer.lumen_hair_status();
    status["gpu_passes"]["glass_history"] = renderer.glass_history_status();
    status["gpu_passes"]["lumen_denoiser"] = renderer.reflection_filter_status();
    // the traced copies' room: a model left out of a full pool is missing from every ray
    status["rt_scene"] = serde_json::json!(renderer.view_rt_scene().filter(|s| view_trace && s.live()).map(|s| s.stats().room()));
    if renderer.view_rt_scene().is_some() {
        status["indoor_lamp_table"] = eo_render::rt_scene::lamp_table::status();
    }
    if let Some(counts) = renderer.city_counts_status() {
        status["city_counts"] = counts;
    }
    if let Some(clusters) = renderer.city_clusters_status() {
        status["city_clusters"] = clusters;
    }
    if let Some(lods) = renderer.model_lods_status() {
        status["model_lods"] = lods;
    }
    // (apart: json! above is at its recursion limit)
    status["lazy_command_buffers"] = json!(eo_render::pipeline_threads::lazy_command_buffers());
    status["keep_sun_pages"] = status["virtual_shadow_maps"]["retention"].clone();
    status["bounce_by_ray"] = eo_render::bounce_by_ray::status();
    status["probe_aim"] = eo_render::rt_gi::probe_aim_status();
    status["one_light_cache"] = eo_render::one_light_cache::status();
    status["lumen_haze"] = eo_render::lumen_haze::status(&renderer.lit_fog);
    status["sky_visibility"] = eo_render::sky_visibility::status();
    status["thin_edges_keep_light"] = eo_render::thin_edges::status();
    status["plain_stucco"] = json!(eo_render::plain_stucco::on());
    status["fence_boards_vary"] = eo_render::fence_boards::on().into();
    status["drop_replaced_light"] = renderer.drop_replaced_light_status();
    status["posed_page_cull"] = renderer.posed_page_cull_status();
    status["keep_residency_set"] = json!(eo_render::pipeline_threads::keep_residency_set());
    // shaders Apple's compiler refuses as they are: a time measured on them is not an ordinary build's
    status["built_for_size"] = json!(eo_render::pipeline_threads::built_for_size());
    status["own_shader_archives"] = eo_render::pipeline_threads::own_archives_status();
    status["merge_command_buffers"] = json!(eo_render::pipeline_threads::merge_command_buffers());
    status["quiet_probe_faces"] = json!(eo_render::quiet_probe_faces::active());
    status["far_shade_by_ray"] = json!(eo_render::far_shade_by_ray::on());
    status["room_diffuse"] = json!(eo_render::bounce_by_ray::room_diffuse());
    status["agx"] = json!({"requested": eo_render::agx::requested(), "active": eo_render::agx::enabled(),
        "view": "AgX", "display": "sRGB", "look": "None", "reference_table": eo_render::agx::reference_table()});
    if eo_render::agx::reference_table() {
        status["agx"]["grid"] = json!(57);
        status["agx"]["interpolation"] = json!("tetrahedral");
    }
    status["interior_daylight"] = json!(eo_render::sun_rule::interior_daylight());
    status["calibrated_night"] = json!(eo_render::natural_sky::calibrated_night());
    status["neutral_agx"] = json!(eo_render::natural_sky::neutral_agx());
    status["canopy_bounce"] = json!(eo_render::natural_sky::canopy_bounce());
    status["night_adaptation"] = json!(eo_render::natural_sky::night_adaptation());
    status["shade_transport"] = json!(eo_render::natural_sky::shade_transport());
    status["motion_coverage"] = json!(eo_render::temporal_stability::motion_coverage());
    status["edge_coverage"] = json!(eo_render::temporal_stability::coverage());
    status["stable_edges"] = json!(eo_render::temporal_stability::edges());
    status["stable_indirect"] = json!(eo_render::temporal_stability::indirect());
    status["sun_footprint"] = json!(eo_render::sun_rule::footprint_on());
    status["sun_clipmap"] = json!(eo_render::sun_rule::clipmap_on());
    status["sun_one_answer"] = json!(eo_render::sun_rule::one_answer_on());
    status["rays_leave_stand_ins"] = json!(eo_render::rays_leave_stand_ins::on());
    status["probe_share_rest"] = json!(eo_render::probe_rest::mode());
    status["rooms_reflect_rooms"] = json!(eo_render::rooms_reflect_rooms::active());
    status["interior_light"] = json!(eo_render::room_base::asked());
    status["rooms_by_traced_light"] = json!(eo_render::rooms_traced_light::bits());
    status["room_bounce_mean"] = json!(eo_render::room_bounce_mean::sizes());
    status["room_light_frames"] = json!(eo_render::room_light_frames::frames());
    status["room_smooth"] = json!(eo_render::room_smooth::step());
    status["room_edge_light"] = json!(eo_render::room_edge_light::on());
    status["room_lamp_limit"] = json!(eo_render::room_lamp_limit::cap());
    status["room_lamp_body"] = json!(eo_render::room_lamp_body::on());
    status["room_cell_blend"] = json!(eo_render::room_cell_blend::on());
    status["ray_true_albedo"] = json!(eo_render::ray_true_albedo::on());
    status["room_cell_memory"] = json!(eo_render::room_cell_memory::on());
    status["room_sun_patch"] = json!(eo_render::room_sun_patch::on());
    status["bulb_light"] = json!(eo_render::bulb_light::on());
    let integrated = view_trace && renderer.gi_contact_active();
    status["gi_contact"] = json!(integrated);
    status["room_contact_shade"] = json!(if integrated { 0 } else { eo_render::room_contact_shade::percent() });
    status["thin_cloth_light"] = json!(eo_render::thin_cloth::percent());
    status["room_shared_weights"] = json!(eo_render::room_shared_weights::on());
    status["room_window_rays"] = json!(eo_render::room_window_rays::on());
    status["room_air"] = json!(eo_render::room_air::on());
    status["coat_ledger"] = json!(eo_render::coat_ledger::on());
    status["ray_turf_tone"] = json!(eo_render::ray_turf::on());
    status["indoor_reach"] = json!(eo_render::indoor_meter::reach_on());
    // totals since the process began, by cache and cause, with the frames they cover
    status["cache_resets"] = eo_render::cache_log::status();
    if let Some(scene) = renderer.view_rt_scene() {
        status["moved_ray_structures"] = scene.moved_status();
    }
    status
}

// These are draw bindings, not coverage or fine-page residency. Use the
// same receipt as the planet section, including which finishes were linear.
fn survey_active(surface: &Value, family: &str) -> bool {
    let paths = &surface["surveyed_paths"];
    surface["paths_bound"] == true && surface["survey_enabled"] == true
        && surface["last_bound_scans"] == true
        && paths[family].as_array().is_some_and(|ids| !ids.is_empty())
        && paths["scans"].as_array().is_some_and(|rows| rows.iter().any(|row| {
            row["last_bound"] == true && row["backing"]["ready"] == true && match family {
                "ways" => row["linear"] == true,
                "asphalt_areas" | "asphalt_parking" => row["name"] == "clean_asphalt",
                _ => false,
            }
        }))
}

// These switches describe the same camera cut as the planet section.
// A regional draw can use terrain clusters without any Kit objects, and
// screen probes can run without the optional surface cache or ground scans.
fn regional_controls(status: &mut Value, args: &[String]) {
    use serde_json::json;
    status["launch_switches"]["planet-clusters"] = json!({
        "control":"launch", "switches":["--planet-clusters","--no-planet-clusters"],
        "requested":crate::last_switch_in(args, "planet-clusters").unwrap_or(false),
        "requires":["--planet","surface-level cut","stitched terrain or indexed opaque kit geometry",
            "compute shaders","indirect execution","indirect first instance","sufficient device buffer limits"],
        "active":status["planet"]["clusters"]["active"]==true,
    });
    let lighting = &status["planet"]["lighting"];
    let submitted = lighting["live"] == true && lighting["opaque_submissions"].as_u64().unwrap_or(0) > 0;
    status["launch_switches"]["planet-lumen"] = json!({
        "control":"launch", "switches":["--planet-lumen","--no-planet-lumen"],
        "requested":crate::last_switch_in(args, "planet-lumen").unwrap_or(false),
        "requires":["--planet","--rt-gi","--lumen-screen-probes","ray queries","opaque composite",
            "single-sample colour target","registered detail cut in camera range",
            "path tracing, ReSTIR DI and SHARC inactive"],
        "screen_probe_group":"--lumen", "primary_sun":"--rt-shadows",
        "active":submitted
    });
}

fn world_controls(status: &mut Value, compiled: &eo_render::look::ShaderFeatures, args: &[String]) {
    use serde_json::json;
    for &(name, parents) in crate::measured::WORLD {
        let configured = match name {
            "natural-grass" => compiled.natural_grass && compiled.nature & eo_render::look::NATURE_TURF != 0,
            "water-waves" => compiled.water_waves,
            "wave-optics" => compiled.wave_optics,
            "tree-tone" => compiled.tree_tone,
            "palm-leaf-albedo" => eo_landmarks::features::palm_leaf_albedo(),
            _ => continue,
        };
        status["launch_switches"][name] = json!({
            "control":"launch", "switches":[format!("--{name}"),format!("--no-{name}")],
            "default":true, "unit":"on/off", "range":[0,1], "restart_required":true,
            "requested":crate::last_switch_in(args, name).unwrap_or(configured),
            "configured":configured, "default_depends_on":parents
        });
    }
}

/// Configured options, selected shader specialization and asset coverage.
pub fn rendering(renderer: &eo_render::Renderer, catalog: &std::collections::BTreeMap<String, u32>) -> Value {
    use serde_json::json;
    let mut look = renderer.look.options;
    look.sky = renderer.look.sky.options();
    let compiled = renderer.look.compiled_features();
    let mut registered = crate::switch_census::play_switch_pairs();
    registered.insert(("--tree-volume".into(), "--no-tree-volume".into()));
    registered.insert(("--street-asphalt-detail".into(), "--no-street-asphalt-detail".into()));
    registered.insert(("--clear-starter-parking".into(), "--no-clear-starter-parking".into()));
    registered.insert(("--grove-voxels".into(), "--no-grove-voxels".into()));
    registered.insert(("--grove-ovate".into(), "--no-grove-ovate".into()));
    registered.insert(("--grove-transmission".into(), "--no-grove-transmission".into()));
    registered.insert(("--nanite-city".into(), "--no-nanite-city".into()));
    registered.insert(("--nanite-displacement".into(), "--no-nanite-displacement".into()));
    registered.insert(("--nanite-groves".into(), "--no-nanite-groves".into()));
    registered.insert(("--rt-player-lod".into(), "--no-rt-player-lod".into()));
    registered.insert(("--metahumans".into(), "--no-metahumans".into()));
    registered.insert(("--metahuman-actor".into(), "--no-metahuman-actor".into()));
    registered.insert(("--metahuman-fit".into(), "--no-metahuman-fit".into()));
    registered.insert(("--metahuman-crowd".into(), "--no-metahuman-crowd".into()));
    registered.insert(("--people-portrait".into(), "--no-people-portrait".into()));
    registered.insert(("--portrait-hair".into(), "--no-portrait-hair".into()));
    registered.insert(("--portrait-hair-all".into(), "--no-portrait-hair-all".into()));
    registered.insert(("--portrait-sculpt".into(), "--no-portrait-sculpt".into()));
    registered.insert(("--portrait-tint".into(), "--no-portrait-tint".into()));
    registered.insert(("--people-motions".into(), "--no-people-motions".into()));
    registered.insert(("--resident-variants".into(), "--no-resident-variants".into()));
    registered.insert(("--human-proportions".into(), "--no-human-proportions".into()));
    registered.insert(("--npc-carry-grip".into(), "--no-npc-carry-grip".into()));
    registered.insert(("--npc-living".into(), "--no-npc-living".into()));
    registered.insert(("--npc-behavior".into(), "--no-npc-behavior".into()));
    registered.insert(("--npc-llm-mind".into(), "--no-npc-llm-mind".into()));
    registered.insert(("--npc-live-motion".into(), "--no-npc-live-motion".into()));
    registered.insert(("--npc-voice".into(), "--no-npc-voice".into()));
    registered.insert(("--npc-realism".into(), "--no-npc-realism".into()));
    registered.insert(("--npc-stories".into(), "--no-npc-stories".into()));
    registered.insert(("--npc-raw-dialogue".into(), "--no-npc-raw-dialogue".into()));
    registered.insert(("--rt-wardrobe".into(), "--no-rt-wardrobe".into()));
    registered.insert(("--people-wardrobe".into(), "--no-people-wardrobe".into()));
    registered.insert(("--metahuman-trace-pose".into(), "--no-metahuman-trace-pose".into()));
    registered.insert(("--rt-interior-emitters".into(), "--no-rt-interior-emitters".into()));
    registered.insert(("--kit-wall-datum".into(), "--no-kit-wall-datum".into()));
    registered.insert(("--virtual-texturing".into(), "--no-virtual-texturing".into()));
    registered.insert(("--virtual-texturing-city".into(), "--no-virtual-texturing-city".into()));
    registered.insert(("--vt-expanded-sources".into(), "--no-vt-expanded-sources".into()));
    registered.insert(("--vt-split-feedback".into(), "--no-vt-split-feedback".into()));
    registered.insert(("--vt-paving-feedback".into(), "--no-vt-paving-feedback".into()));
    registered.insert(("--vt-visible-feedback".into(), "--no-vt-visible-feedback".into()));
    registered.insert(("--vt-resolved-table".into(), "--no-vt-resolved-table".into()));
    registered.insert(("--lawn-depth-first".into(), "--no-lawn-depth-first".into()));
    registered.insert(("--rest-far-last".into(), "--no-rest-far-last".into()));
    registered.insert(("--city-depth-first".into(), "--no-city-depth-first".into()));
    registered.insert(("--city-bins".into(), "--no-city-bins".into()));
    registered.insert(("--city-counts".into(), "--no-city-counts".into()));
    registered.insert(("--city-clusters".into(), "--no-city-clusters".into()));
    registered.insert(("--cluster-models".into(), "--no-cluster-models".into()));
    registered.insert(("--model-lods".into(), "--no-model-lods".into()));
    registered.insert(("--lens-detail".into(), "--no-lens-detail".into()));
    registered.insert(("--crown-gaps".into(), "--no-crown-gaps".into()));
    registered.insert(("--crown-form".into(), "--no-crown-form".into()));
    registered.insert(("--crown-rim".into(), "--no-crown-rim".into()));
    registered.insert(("--leaf-size".into(), "--no-leaf-size".into()));
    registered.insert(("--leaf-glow".into(), "--no-leaf-glow".into()));
    registered.insert(("--lawn-patches".into(), "--no-lawn-patches".into()));
    registered.insert(("--lamp-leaves".into(), "--no-lamp-leaves".into()));
    registered.insert(("--twig-groups".into(), "--no-twig-groups".into()));
    registered.insert(("--wild-slopes".into(), "--no-wild-slopes".into()));
    registered.insert(("--tree-individual".into(), "--no-tree-individual".into()));
    registered.insert(("--crown-shade".into(), "--no-crown-shade".into()));
    registered.insert(("--bluff-relief".into(), "--no-bluff-relief".into()));
    registered.insert(("--bluff-plants".into(), "--no-bluff-plants".into()));
    registered.insert(("--park-soil-tone".into(), "--no-park-soil-tone".into()));
    registered.insert(("--tree-stature".into(), "--no-tree-stature".into()));
    registered.insert(("--scattered-undersides".into(), "--no-scattered-undersides".into()));
    registered.insert(("--still-water".into(), "--no-still-water".into()));
    registered.insert(("--wave-reflections".into(), "--no-wave-reflections".into()));
    registered.insert(("--bay-colour".into(), "--no-bay-colour".into()));
    registered.insert(("--sea-patches".into(), "--no-sea-patches".into()));
    registered.insert(("--foam-lace".into(), "--no-foam-lace".into()));
    registered.insert(("--break-peel".into(), "--no-break-peel".into()));
    registered.insert(("--water-line".into(), "--no-water-line".into()));
    registered.insert(("--surf-strip".into(), "--no-surf-strip".into()));
    registered.insert(("--lit-rain".into(), "--no-lit-rain".into()));
    registered.insert(("--long-reflections".into(), "--no-long-reflections".into()));
    registered.insert(("--wind-slopes".into(), "--no-wind-slopes".into()));
    registered.insert(("--true-wet-streaks".into(), "--no-true-wet-streaks".into()));
    registered.insert(("--rain-beads".into(), "--no-rain-beads".into()));
    registered.insert(("--deck-wear".into(), "--no-deck-wear".into()));
    registered.insert(("--steel-plates".into(), "--no-steel-plates".into()));
    registered.insert(("--bridge-chamfers".into(), "--no-bridge-chamfers".into()));
    registered.insert(("--station-wear".into(), "--no-station-wear".into()));
    registered.insert(("--pave-wear".into(), "--no-pave-wear".into()));
    registered.insert(("--road-age".into(), "--no-road-age".into()));
    registered.insert(("--zip-barrier".into(), "--no-zip-barrier".into()));
    registered.insert(("--garage-aprons".into(), "--no-garage-aprons".into()));
    registered.insert(("--kerb-marks".into(), "--no-kerb-marks".into()));
    registered.insert(("--true-roofs".into(), "--no-true-roofs".into()));
    registered.insert(("--side-walls".into(), "--no-side-walls".into()));
    registered.insert(("--far-shore-lights".into(), "--no-far-shore-lights".into()));
    registered.insert(("--beach-marks".into(), "--no-beach-marks".into()));
    registered.insert(("--iron-covers".into(), "--no-iron-covers".into()));
    registered.insert(("--paint-weather".into(), "--no-paint-weather".into()));
    registered.insert(("--stucco-age".into(), "--no-stucco-age".into()));
    registered.insert(("--palace-tones".into(), "--no-palace-tones".into()));
    registered.insert(("--dry-ground".into(), "--no-dry-ground".into()));
    registered.insert(("--ground-banks".into(), "--no-ground-banks".into()));
    registered.insert(("--film-shutter".into(), "--no-film-shutter".into()));
    registered.insert(("--true-shutter".into(), "--no-true-shutter".into()));
    registered.insert(("--blur-even".into(), "--no-blur-even".into()));
    registered.insert(("--far-roofs".into(), "--no-far-roofs".into()));
    registered.insert(("--far-walls".into(), "--no-far-walls".into()));
    registered.insert(("--window-rule".into(), "--no-window-rule".into()));
    registered.insert(("--night-tenants".into(), "--no-night-tenants".into()));
    registered.insert(("--night-occupancy".into(), "--no-night-occupancy".into()));
    registered.insert(("--night-steady".into(), "--no-night-steady".into()));
    registered.insert(("--true-crowns".into(), "--no-true-crowns".into()));
    registered.insert(("--true-layers".into(), "--no-true-layers".into()));
    registered.insert(("--thin-fade".into(), "--no-thin-fade".into()));
    registered.insert(("--ground-floors".into(), "--no-ground-floors".into()));
    registered.insert(("--office-panes".into(), "--no-office-panes".into()));
    registered.insert(("--home-evenings".into(), "--no-home-evenings".into()));
    registered.insert(("--one-window-rule".into(), "--no-one-window-rule".into()));
    registered.insert(("--porch-lamps".into(), "--no-porch-lamps".into()));
    registered.insert(("--filtered-joints".into(), "--no-filtered-joints".into()));
    registered.insert(("--eave-lamps".into(), "--no-eave-lamps".into()));
    registered.insert(("--wall-weather".into(), "--no-wall-weather".into()));
    registered.insert(("--shop-interiors".into(), "--no-shop-interiors".into()));
    registered.insert(("--wavy-glass".into(), "--no-wavy-glass".into()));
    registered.insert(("--ferry-dark-doors".into(), "--no-ferry-dark-doors".into()));
    registered.insert(("--real-crowns".into(), "--no-real-crowns".into()));
    registered.insert(("--house-paints".into(), "--no-house-paints".into()));
    registered.insert(("--evening-shops".into(), "--no-evening-shops".into()));
    registered.insert(("--shop-signs-lit".into(), "--no-shop-signs-lit".into()));
    registered.insert(("--victorian-fronts".into(), "--no-victorian-fronts".into()));
    registered.insert(("--tower-variety".into(), "--no-tower-variety".into()));
    registered.insert(("--cable-fittings".into(), "--no-cable-fittings".into()));
    registered.insert(("--night-balance".into(), "--no-night-balance".into()));
    registered.insert(("--facade-orders".into(), "--no-facade-orders".into()));
    registered.insert(("--shed-walls".into(), "--no-shed-walls".into()));
    registered.insert(("--tower-records".into(), "--no-tower-records".into()));
    registered.insert(("--tower-heights".into(), "--no-tower-heights".into()));
    registered.insert(("--open-crown".into(), "--no-open-crown".into()));
    registered.insert(("--wall-variance".into(), "--no-wall-variance".into()));
    registered.insert(("--true-glass".into(), "--no-true-glass".into()));
    registered.insert(("--city-lights".into(), "--no-city-lights".into()));
    registered.insert(("--stable-light-list".into(), "--no-stable-light-list".into()));
    registered.insert(("--true-sources".into(), "--no-true-sources".into()));
    registered.insert(("--true-floods".into(), "--no-true-floods".into()));
    registered.insert(("--far-lamp-light".into(), "--no-far-lamp-light".into()));
    registered.insert(("--deep-fins".into(), "--no-deep-fins".into()));
    registered.insert(("--tower-roofs".into(), "--no-tower-roofs".into()));
    registered.insert(("--victorian-detail".into(), "--no-victorian-detail".into()));
    registered.insert(("--people-loose".into(), "--no-people-loose".into()));
    registered.insert(("--bridge-flow".into(), "--no-bridge-flow".into()));
    for name in ["hair-break", "people-city-light", "wheel-travel", "skid-marks", "tyre-smoke", "road-dust", "impact-sparks", "glass-pieces"] {
        registered.insert((format!("--{name}"), format!("--no-{name}")));
    }
    registered.insert(("--car-street-mix".into(), "--no-car-street-mix".into()));
    registered.insert(("--headland-scrub".into(), "--no-headland-scrub".into()));
    registered.insert(("--bed-variety".into(), "--no-bed-variety".into()));
    registered.insert(("--far-car-lights".into(), "--no-far-car-lights".into()));
    registered.insert(("--plate-blur".into(), "--no-plate-blur".into()));
    registered.insert(("--animal-coats".into(), "--no-animal-coats".into()));
    registered.insert(("--people-surface".into(), "--no-people-surface".into()));
    registered.insert(("--people-alive".into(), "--no-people-alive".into()));
    registered.insert(("--train-boarding".into(), "--no-train-boarding".into()));
    registered.insert(("--camera-stops-cars".into(), "--no-camera-stops-cars".into()));
    registered.insert(("--umbrella-hold".into(), "--no-umbrella-hold".into()));
    registered.insert(("--busy-streets".into(), "--no-busy-streets".into()));
    registered.insert(("--people-variety".into(), "--no-people-variety".into()));
    registered.insert(("--platform-riders".into(), "--no-platform-riders".into()));
    registered.insert(("--car-light-trails".into(), "--no-car-light-trails".into()));
    registered.insert(("--glass-by-material".into(), "--no-glass-by-material".into()));
    registered.insert(("--light-by-cause".into(), "--no-light-by-cause".into()));
    registered.insert(("--bounce-by-ray".into(), "--no-bounce-by-ray".into()));
    registered.insert(("--one-light-cache".into(), "--no-one-light-cache".into()));
    registered.insert(("--listed-lamps-once".into(), "--no-listed-lamps-once".into()));
    registered.insert(("--lamps-stay-on-their-storey".into(), "--no-lamps-stay-on-their-storey".into()));
    registered.insert(("--seamless-detail".into(), "--no-seamless-detail".into()));
    registered.insert(("--own-detail".into(), "--no-own-detail".into()));
    registered.insert(("--probe-handover".into(), "--no-probe-handover".into()));
    registered.insert(("--thin-edges-keep-light".into(), "--no-thin-edges-keep-light".into()));
    registered.insert(("--fence-boards-vary".into(), "--no-fence-boards-vary".into()));
    registered.insert(("--one-exposure-meter".into(), "--no-one-exposure-meter".into()));
    registered.insert(("--trim-on-masonry".into(), "--no-trim-on-masonry".into()));
    registered.insert(("--one-foot-dirt".into(), "--no-one-foot-dirt".into()));
    registered.insert(("--runs-from-sills".into(), "--no-runs-from-sills".into()));
    registered.insert(("--plain-front-paths".into(), "--no-plain-front-paths".into()));
    registered.insert(("--fit-front-to-slope".into(), "--no-fit-front-to-slope".into()));
    registered.insert(("--frontage-walk-tone".into(), "--no-frontage-walk-tone".into()));
    registered.insert(("--lens-streaks".into(), "--no-lens-streaks".into()));
    registered.insert(("--anamorphic".into(), "--no-anamorphic".into()));
    registered.insert(("--anamorphic-lens".into(), "--no-anamorphic-lens".into()));
    registered.insert(("--indoor-finish".into(), "--no-indoor-finish".into()));
    registered.insert(("--local-light-updates".into(), "--no-local-light-updates".into()));
    registered.insert(("--lamp-kinds".into(), "--no-lamp-kinds".into()));
    registered.insert(("--natural-twilight".into(), "--no-natural-twilight".into()));
    registered.insert(("--fog-billows".into(), "--no-fog-billows".into()));
    registered.insert(("--fog-sea".into(), "--no-fog-sea".into()));
    registered.insert(("--dusk-clouds".into(), "--no-dusk-clouds".into()));
    registered.insert(("--edge-history".into(), "--no-edge-history".into()));
    registered.insert(("--history-sharp".into(), "--no-history-sharp".into()));
    registered.insert(("--carried-history".into(), "--no-carried-history".into()));
    registered.insert(("--true-lamp-air".into(), "--no-true-lamp-air".into()));
    registered.insert(("--cloud-form".into(), "--no-cloud-form".into()));
    registered.insert(("--low-sun-balance".into(), "--no-low-sun-balance".into()));
    registered.insert(("--station-rider-light".into(), "--no-station-rider-light".into()));
    registered.insert(("--lamp-pool-gaps".into(), "--no-lamp-pool-gaps".into()));
    registered.insert(("--real-low-beam".into(), "--no-real-low-beam".into()));
    registered.insert(("--lamp-lens-spill".into(), "--no-lamp-lens-spill".into()));
    registered.insert(("--lamp-optics".into(), "--no-lamp-optics".into()));
    registered.insert(("--lamps-come-on".into(), "--no-lamps-come-on".into()));
    registered.insert(("--night-colors".into(), "--no-night-colors".into()));
    registered.insert(("--sun-exposure".into(), "--no-sun-exposure".into()));
    registered.insert(("--true-sunset".into(), "--no-true-sunset".into()));
    registered.insert(("--night-exposure".into(), "--no-night-exposure".into()));
    registered.insert(("--far-sun-shade".into(), "--no-far-sun-shade".into()));
    registered.insert(("--room-diffuse".into(), "--no-room-diffuse".into()));
    registered.insert(("--agx".into(), "--no-agx".into()));
    registered.insert(("--calibrated-night".into(), "--no-calibrated-night".into()));
    registered.insert(("--gi-contact".into(), "--no-gi-contact".into()));
    registered.insert(("--neutral-agx".into(), "--no-neutral-agx".into()));
    registered.insert(("--canopy-bounce".into(), "--no-canopy-bounce".into()));
    registered.insert(("--night-adaptation".into(), "--no-night-adaptation".into()));
    registered.insert(("--shade-transport".into(), "--no-shade-transport".into()));
    registered.insert(("--motion-coverage".into(), "--no-motion-coverage".into()));
    registered.insert(("--edge-coverage".into(), "--no-edge-coverage".into()));
    registered.insert(("--stable-edges".into(), "--no-stable-edges".into()));
    registered.insert(("--stable-indirect".into(), "--no-stable-indirect".into()));
    registered.insert(("--interior-daylight".into(), "--no-interior-daylight".into()));
    registered.insert(("--sun-footprint".into(), "--no-sun-footprint".into()));
    registered.insert(("--sun-clipmap".into(), "--no-sun-clipmap".into()));
    registered.insert(("--sun-one-answer".into(), "--no-sun-one-answer".into()));
    registered.insert(("--room-exposure".into(), "--no-room-exposure".into()));
    registered.insert(("--room-local-exposure".into(), "--no-room-local-exposure".into()));
    registered.insert(("--dusk-contrast".into(), "--no-dusk-contrast".into()));
    registered.insert(("--true-sky-level".into(), "--no-true-sky-level".into()));
    registered.insert(("--lamp-white-balance".into(), "--no-lamp-white-balance".into()));
    registered.insert(("--sealed-rooms".into(), "--no-sealed-rooms".into()));
    registered.insert(("--quiet-probe-faces".into(), "--no-quiet-probe-faces".into()));
    registered.insert(("--far-shade-by-ray".into(), "--no-far-shade-by-ray".into()));
    registered.insert(("--rays-leave-stand-ins".into(), "--no-rays-leave-stand-ins".into()));
    registered.insert(("--probe-share-rest".into(), "--no-probe-share-rest".into()));
    registered.insert(("--rooms-reflect-rooms".into(), "--no-rooms-reflect-rooms".into()));
    registered.insert(("--drop-replaced-light".into(), "--no-drop-replaced-light".into()));
    registered.insert(("--city-surface-shaders".into(), "--no-city-surface-shaders".into()));
    registered.insert(("--hex-weight-skip".into(), "--no-hex-weight-skip".into()));
    registered.insert(("--one-joint-pattern".into(), "--no-one-joint-pattern".into()));
    registered.insert(("--shared-kit-room".into(), "--no-shared-kit-room".into()));
    registered.insert(("--weld-kit-vertices".into(), "--no-weld-kit-vertices".into()));
    registered.insert(("--agent-shaders-by-kind".into(), "--no-agent-shaders-by-kind".into()));
    registered.insert(("--receivers-first".into(), "--no-receivers-first".into()));
    registered.insert(("--agents-depth-first".into(), "--no-agents-depth-first".into()));
    registered.insert(("--shadow-draw-bounds".into(), "--no-shadow-draw-bounds".into()));
    registered.insert(("--keep-sun-pages".into(), "--no-keep-sun-pages".into()));
    registered.insert(("--posed-page-cull".into(), "--no-posed-page-cull".into()));
    registered.insert(("--local-shadow-updates".into(), "--no-local-shadow-updates".into()));
    registered.insert(("--reflect-read-only".into(), "--no-reflect-read-only".into()));
    registered.insert(("--drawn-ground-plane".into(), "--no-drawn-ground-plane".into()));
    registered.insert(("--tile-release-steps".into(), "--no-tile-release-steps".into()));
    registered.insert(("--mirror-shell-late".into(), "--no-mirror-shell-late".into()));
    registered.insert(("--leaf-query-cards-only".into(), "--no-leaf-query-cards-only".into()));
    registered.insert(("--sea-near-fine".into(), "--no-sea-near-fine".into()));
    registered.insert(("--light-field-link-history".into(), "--no-light-field-link-history".into()));
    registered.insert(("--local-ray-structures".into(), "--no-local-ray-structures".into()));
    registered.insert(("--refit-ray-bodies".into(), "--no-refit-ray-bodies".into()));
    registered.insert(("--refit-moved-ray-vertices".into(), "--no-refit-moved-ray-vertices".into()));
    registered.insert(("--order-ray-structures".into(), "--no-order-ray-structures".into()));
    registered.insert(("--rays-in-turn".into(), "--no-rays-in-turn".into()));
    registered.insert(("--parallel-ray-builds".into(), "--no-parallel-ray-builds".into()));
    registered.insert(("--refit-ray-scene".into(), "--no-refit-ray-scene".into()));
    registered.insert(("--indoor-lamp-table".into(), "--no-indoor-lamp-table".into()));
    registered.insert(("--merge-caster-passes".into(), "--no-merge-caster-passes".into()));
    registered.insert(("--settled-uniforms".into(), "--no-settled-uniforms".into()));
    registered.insert(("--frame-order".into(), "--no-frame-order".into()));
    registered.insert(("--own-shader-archives".into(), "--no-own-shader-archives".into()));
    registered.insert(("--indirect-validation".into(), "--no-indirect-validation".into()));
    registered.insert(("--ao-chain".into(), "--no-ao-chain".into()));
    registered.insert(("--post-mrt".into(), "--no-post-mrt".into()));
    registered.insert(("--glass-early-tests".into(), "--no-glass-early-tests".into()));
    registered.insert(("--small-tiles".into(), "--no-small-tiles".into()));
    registered.insert(("--hero-station-lamps".into(), "--no-hero-station-lamps".into()));
    registered.insert(("--hero-bounce-light".into(), "--no-hero-bounce-light".into()));
    registered.insert(("--hero-bounce-even".into(), "--no-hero-bounce-even".into()));
    registered.insert(("--lumen-haze".into(), "--no-lumen-haze".into()));
    registered.insert(("--steady-rooms".into(), "--no-steady-rooms".into()));
    registered.insert(("--cutout-early-tests".into(), "--no-cutout-early-tests".into()));
    registered.insert(("--strand-core-skip".into(), "--no-strand-core-skip".into()));
    registered.insert(("--strand-stacks".into(), "--no-strand-stacks".into()));
    registered.insert(("--strand-record-early".into(), "--no-strand-record-early".into()));
    registered.insert(("--strand-spread".into(), "--no-strand-spread".into()));
    registered.insert(("--virtual-texturing-cache".into(), "--no-virtual-texturing-cache".into()));
    registered.insert(("--lazy-command-buffers".into(), "--no-lazy-command-buffers".into()));
    registered.insert(("--keep-residency-set".into(), "--no-keep-residency-set".into()));
    registered.insert(("--merge-command-buffers".into(), "--no-merge-command-buffers".into()));
    for [on, off] in [eo_render::icb_draws::SWITCHES, eo_render::icb_draws::RAY_SWITCHES, eo_render::icb_draws::COLOUR_SWITCHES] {
        registered.insert((on.into(), off.into()));
    }
    registered.extend(lumen::pairs().map(|[on, off]| (on.to_owned(), off.to_owned())));
    let mut options = serde_json::Map::new();
    let booleans = LOOK_OPTIONS.iter().map(|(name, get)| (*name, get(&look), None));
    let levels = LEVEL_OPTIONS.iter().map(|(name, get)| {
        let level = get(&look);
        (*name, Some(level != 0), Some(level))
    });
    for (name, configured, level) in booleans.chain(levels) {
        let field = name.rsplit('.').next().unwrap();
        let cli = field.replace('_', "-");
        let on = format!("--{cli}");
        let off = format!("--no-{cli}");
        let live = !name.contains('.') && is_live(name);
        let mut entry = json!({"configured":configured, "control":if live {"live"} else {"derived"}});
        if let Some(level) = level {
            entry["level"] = json!(level);
        }
        if registered.contains(&(on.clone(), off.clone())) {
            entry["switches"] = json!([on, off]);
            if !live {
                entry["control"] = json!("launch");
            }
        }
        options.insert(name.into(), entry);
    }
    for spec in SPECS {
        options.entry(spec.name.to_owned()).or_insert_with(|| json!({
            "configured":(spec.get)(&look),"control":"live",
            "switches":[format!("--{}",spec.cli),format!("--no-{}",spec.cli)]
        }));
    }
    for spec in RUNTIME_SPECS {
        options.entry(spec.name.to_owned()).or_insert_with(|| json!({
            "configured":(spec.get)(),"control":"live",
            "switches":[format!("--{}",spec.cli),format!("--no-{}",spec.cli)]
        }));
    }
    let shaders: serde_json::Map<String, Value> = SHADER_OPTIONS.iter()
        .map(|(name, get)| ((*name).into(), json!(get(&compiled))))
        .collect();
    // Scene-specific toggles (for example rail-cabin and station-textures)
    // live in application state rather than LookOptions. They still have
    // validated launch controls. Report the explicitly requested argument
    // separately from options whose resolved state we can read.
    let represented: std::collections::BTreeSet<_> = options.values()
        .filter_map(|entry| entry["switches"][0].as_str())
        .collect();
    let args: Vec<_> = std::env::args().collect();
    let lumen_request = lumen::Request::parse(&args);
    let launch_switches: serde_json::Map<String, Value> = registered.into_iter()
        .filter(|(on, _)| !represented.contains(on.as_str()))
        .map(|(on, off)| {
            let requested = args.iter().rev().find(|arg| **arg == on || **arg == off)
                .map(|arg| *arg == on);
            let mut entry = json!({
                "control":"launch", "switches":[on,off], "requested":requested
            });
            lumen_request.record_launch(&on, requested, &mut entry);
            (on[2..].to_owned(), entry)
        }).collect();
    let mut status = rendering_status(renderer);
    status["options"] = json!(options);
    status["launch_switches"] = json!(launch_switches);
    let relief = &mut status["launch_switches"]["nanite-displacement"];
    relief["restart_required"] = json!(true);
    relief["unit"] = json!("on/off");
    relief["range"] = json!([0, 1]);
    relief["default"] = json!(true);
    relief["default_depends_on"] = json!(["nanite-city", "uv0-maps"]);
    relief["requires"] = json!(["--nanite-city", "--uv0-maps", "one world copy", "eligible height charts"]);
    relief["effect"] = json!("Use geometric relief on eligible Nanite city charts. Off keeps the original mesh and parallax settings.");
    status["launch_switches"]["room-diffuse"]["requires"] = json!(["interior volumes", "--lumen-hit-cache and --bounce-by-ray"]);
    status["launch_switches"]["room-diffuse"]["restart_required"] = json!(true);
    status["launch_switches"]["room-diffuse"]["default"] = json!(false);
    status["launch_switches"]["agx"]["optional"] = json!("verified AgX_Base_sRGB.cube in external/agx or EO_AGX_ROOT, otherwise native fit");
    status["launch_switches"]["agx"]["restart_required"] = json!(true);
    status["launch_switches"]["agx"]["default"] = json!(true);
    for key in ["anamorphic", "anamorphic-lens"] {
        status["launch_switches"][key]["default"] = json!(false);
        status["launch_switches"][key]["restart_required"] = json!(true);
    }
    for (key, requirements) in [
        ("calibrated-night", "night photometry, automatic camera for gain control"),
        ("neutral-agx", "Hyper camera with AgX enabled"),
        ("canopy-bounce", "leaf lighting on near and distant trees"),
        ("night-adaptation", "calibrated night with night photometry and automatic metering"),
        ("shade-transport", "bulb lighting with fabric shades on physical lamps"),
        ("motion-coverage", "native TSR with stable edges and edge coverage"),
        ("gi-contact", "RT GI with light field, Lumen screen probes and probe spatial filtering"),
        ("edge-coverage", "native TSR with stable edges"),
        ("stable-edges", "native TSR for coverage, RCAS or cinematic camera for sharpening"),
        ("stable-indirect", "traced diffuse lighting and interior volumes"),
    ] {
        status["launch_switches"][key]["requires"] = json!([requirements]);
        status["launch_switches"][key]["restart_required"] = json!(true);
        status["launch_switches"][key]["default"] = json!(false);
    }
    status["launch_switches"]["interior-daylight"]["requires"] = json!([
        "interior volumes", "--rt-shadows and --sun-footprint for shadow edges",
        "--rt-gi for indirect light", "--light-field and --thin-cloth-light for fabric",
        "--room-air, --sun-footprint and god rays for indoor shafts",
        "--room-air, --room-exposure and --hyper-tonemap for indoor AgX",
    ]);
    status["launch_switches"]["interior-daylight"]["restart_required"] = json!(true);
    status["launch_switches"]["interior-daylight"]["default"] = json!(false);
    world_controls(&mut status, &compiled, &args);
    status["launch_switches"]["tree-volume"] = json!({
        "control":"launch", "switches":["--tree-volume","--no-tree-volume"],
        "default":false, "unit":"on/off", "range":[0,1], "restart_required":true,
        "requested":crate::last_switch_in(&args,"tree-volume").unwrap_or(false),
        "configured":eo_render::props_lib2::tree_volume::enabled(),
        "requires":["props","street trees","Arbor or measured leaf sprays for card fitting","far tree list for distant crowns"]
    });
    status["launch_switches"]["vt-paving-feedback"]["requires"] =
        json!(["--virtual-texturing", "a virtual paving scan", "street PBR paving taps"]);
    status["launch_switches"]["vt-paving-feedback"]["configured_for_city_shader"] =
        json!(eo_render::street_render::shader_feature("VT_PAVING_FEEDBACK") == Some(true)
            && status["virtual_texturing"]["active"] == true && compiled.street_pbr);
    status["launch_switches"]["street-asphalt-detail"]["requires"] = json!([
        "near asphalt street", "4K street base", "--asphalt-cracks", "--detail-layer",
        "non-neutral worn_asphalt grain"
    ]);
    status["launch_switches"]["street-asphalt-detail"]["configured_for_city_shader"] = json!(
        eo_render::street_render::shader_feature("STREET_ASPHALT_DETAIL") == Some(true)
            && eo_render::street_render::asphalt_4k()
            && eo_render::cc0::set_a_uses() & eo_render::cc0::SET_A_ASPHALT_CRACKS != 0
            && eo_render::pbr_pipeline::detail_layer()
    );
    status["launch_switches"]["clear-starter-parking"]["requires"] = json!(
        "fresh on-foot city start, props, agents and full vehicle scale. See the spawn decision for the actual placement"
    );
    let crowd = &mut status["launch_switches"]["metahuman-crowd"];
    crowd["requires"] = json!("A verified cast.json in DIR, EO_METAHUMAN_CROWD or external/metahuman-crowd.");
    crowd["default"] = json!("auto");
    crowd["restart_required"] = json!(true);
    crowd["unit"] = json!("boolean");
    crowd["range"] = json!([false, true]);
    for name in ["metahuman-actor", "metahuman-fit", "metahumans"] {
        let feature = &mut status["launch_switches"][name];
        feature["default"] = json!("auto");
        feature["restart_required"] = json!(true);
        feature["unit"] = json!("boolean");
        feature["range"] = json!([false, true]);
    }
    status["launch_switches"]["resident-seed"] = json!({
        "switches": ["--resident-seed"], "control": "launch", "default": 42,
        "requested": args.windows(2).rev().find(|pair| pair[0] == "--resident-seed").and_then(|pair| pair[1].parse::<u64>().ok()), "unit": "u64", "range": [0, u64::MAX],
        "restart_required": true, "requires": "Matching resident packs and seed on every client."
    });
    let portrait = &mut status["launch_switches"]["people-portrait"];
    portrait["requires"] = json!("Live poses, HD heads and hair with local actors. Speech needs authored morphs. Fine fibre detail needs a measured scalp, strand hair, single sample and a visible head.");
    portrait["default"] = json!(false);
    portrait["restart_required"] = json!(true);
    portrait["unit"] = json!("boolean");
    portrait["range"] = json!([false, true]);
    let size = &mut status["launch_switches"]["human-proportions"];
    size["requires"] = json!("Fits adult profiles to the shared bind. With an installed portrait actor, the npc/portrait.actor_* dimensions override its starting profile.");
    size["default"] = json!(false);
    size["restart_required"] = json!(true);
    size["unit"] = json!("boolean");
    size["range"] = json!([false, true]);
    let variants = &mut status["launch_switches"]["resident-variants"];
    variants["requires"] = json!("Fitted crowd pack, portrait rendering and proportions. Cooks up to two silhouettes per head. Clients need matching packs, settings and seed.");
    variants["default"] = json!(false);
    variants["restart_required"] = json!(true);
    variants["unit"] = json!("boolean");
    variants["range"] = json!([false, true]);
    let retarget = &mut status["launch_switches"]["people-motions"];
    retarget["requires"] = json!("Installed movement and idle clips for the shared bind.");
    retarget["default"] = json!(true);
    retarget["restart_required"] = json!(true);
    retarget["unit"] = json!("boolean");
    retarget["range"] = json!([false, true]);
    let tint = &mut status["launch_switches"]["portrait-tint"];
    tint["requires"] = json!("A measured head with --people-portrait and --metahuman-actor. After enabling, adjust npc/portrait.actor_lip_tint live.");
    tint["default"] = json!(false);
    tint["restart_required"] = json!(true);
    tint["unit"] = json!("boolean");
    tint["range"] = json!([false, true]);
    let sculpt = &mut status["launch_switches"]["portrait-sculpt"];
    sculpt["requires"] = json!("A compatible --metahuman-actor with --people-portrait. Uses the npc/portrait.actor_contour and npc/portrait.actor_brow_width settings when loading the mesh.");
    sculpt["default"] = json!(false);
    sculpt["restart_required"] = json!(true);
    sculpt["unit"] = json!("boolean");
    sculpt["range"] = json!([false, true]);
    let mix = &mut status["launch_switches"]["portrait-hair-all"];
    mix["requires"] = json!("Compatible heads. Use every cut unless a scoped selection or --no-portrait-hair overrides the mix.");
    mix["default"] = json!(false);
    mix["restart_required"] = json!(true);
    mix["unit"] = json!("boolean");
    mix["range"] = json!([false, true]);
    let hair = &mut status["launch_switches"]["portrait-hair"];
    hair["requires"] = json!("Select varied styles or use scoped npc/portrait.hair and npc/portrait.actor_hair. A custom cut on an imported head needs a measured scalp and compatible tiers.");
    hair["default"] = json!(false);
    hair["restart_required"] = json!(true);
    hair["unit"] = json!("boolean");
    hair["range"] = json!([false, true]);
    status["launch_switches"]["people-wardrobe"]["requires"] =
        json!("a generated walker accepted for a live pose in the current crowd upload");
    status["launch_switches"]["rt-interior-emitters"]["requires"] =
        json!("source lighting, registered store or service station, local lights, ray queries and a non-PT pipeline. Dedicated fallback needs --interior-pbr");
    status["launch_switches"]["rt-interior-emitters"]["specialized"] =
        json!(compiled.rt_interior_emitters_active());
    status["launch_switches"]["rt-people-receivers"]["requires"] =
        json!("full split agent library with eligible person meshes, physical materials, standalone MegaLights or both opaque ray GI and reflections, single sample, no debug IDs or path tracing");
    status["launch_switches"]["rt-people-receivers"]["specialized"] =
        json!(renderer.agents.get().is_some_and(|a| a.people_receiver_ready()));
    status["launch_switches"]["restir-final-visibility"]["requires"] =
        json!(["--restir-di", "ray queries", "eligible local lights"]);
    status["launch_switches"]["restir-final-visibility"]["specialized"] =
        json!(renderer.restir_final_visibility());
    status["launch_switches"]["restir-ordered-proposals"]["requires"] =
        json!(["--restir-di", "ray queries", "eligible local lights", "rank buffer support"]);
    status["launch_switches"]["restir-ordered-proposals"]["specialized"] =
        json!(renderer.restir_ordered_proposals());
    status["launch_switches"]["restir-split-direct"]["requires"] =
        json!(["--restir-ordered-proposals", "--restir-final-visibility"]);
    status["launch_switches"]["restir-split-direct"]["specialized"] =
        json!(renderer.restir_split_direct());
    status["launch_switches"]["lumen-reflection-hemisphere"]["requires"] =
        json!(["--lumen-reflections", "opaque RT reflection resolve"]);
    status["launch_switches"]["lumen-reflection-hemisphere"]["specialized"] =
        json!(renderer.rt_reflect().is_some_and(|r| r.lumen_hemisphere_active()));
    status["launch_switches"]["light-shadow-lamp-props-capacity"]["requires"] =
        json!(["mapped lamp shadows", "storage for 16384 prop records"]);
    let prop_capacity = renderer.light_shadow.stats().lamp_props_capacity;
    status["launch_switches"]["light-shadow-lamp-props-capacity"]["specialized"] =
        json!(prop_capacity == 16384);
    status["launch_switches"]["light-shadow-lamp-props-capacity"]["installed_records"] =
        json!(prop_capacity);
    status["launch_switches"]["rt-map-hold"]["requires"] =
        json!(["--rt-shadows", "city sun shadow map", "ray queries"]);
    status["launch_switches"]["rt-map-hold"]["specialized"] =
        json!(compiled.rt_map_hold && compiled.rt_shadows && renderer.rt_shadow().is_some());
    status["launch_switches"]["rt-wardrobe"]["requires"] =
        json!("Installed MetaHuman actors and a ray tracing pass on a ray-query adapter");
    status["launch_switches"]["light-field-receivers"]["requires"] =
        json!(["--light-field", "--lumen-radiance-cache", "--radiance-cache", "--rt-gi", "ray queries"]);
    status["launch_switches"]["light-field-receivers"]["specialized"] =
        json!(renderer.light_field_receiver_guard());
    status["launch_switches"]["light-field-posed-receivers"]["requires"] =
        json!(["--light-field-receivers", "--light-field", "--lumen-radiance-cache", "posed RT skin geometry"]);
    status["launch_switches"]["light-field-posed-receivers"]["specialized"] =
        json!(renderer.light_field_posed_receivers());
    status["launch_switches"]["light-field-pose-coverage"]["requires"] =
        json!("--light-field-posed-receivers, two connected probes and an aligned inward posed blocker");
    status["launch_switches"]["light-field-pose-coverage"]["specialized"] =
        json!(renderer.light_field_pose_coverage());
    status["launch_switches"]["hero-light-field-receivers"]["requires"] =
        json!(["--lf-phase-correct", "--gi-visibility", "dedicated hero pipeline", "ordinary non-PT view"]);
    status["launch_switches"]["hero-light-field-receivers"]["specialized"] =
        json!(renderer.agents.get().and_then(|a| a.hero()).is_some_and(|h| h.light_field_receivers_ready()[0]));
    status["launch_switches"]["lf-phase-correct"]["requires"] =
        json!(["--light-field", "--radiance-cache", "--rt-gi", "ray queries"]);
    status["launch_switches"]["lf-phase-correct"]["specialized"] =
        json!(compiled.lf_phase_correct_active());
    status["launch_switches"]["lumen-isolated-gather"]["requires"] =
        json!(["--lumen-screen-probes", "--lumen-probe-visibility", "--rt-gi", "ray queries"]);
    status["launch_switches"]["lumen-isolated-gather"]["specialized"] =
        json!(renderer.rt_gi().is_some_and(|gi| gi.lumen_isolated_gather_active()));
    status["launch_switches"]["lumen-motion-refresh"]["requires"] =
        json!(["--lumen-radiance-cache", "--radiance-cache", "--rt-gi", "ray queries", "motion revalidation", "1024-probe budget"]);
    status["launch_switches"]["lumen-motion-refresh"]["configured"] =
        json!(renderer.radiance_cache().is_some_and(|cache| cache.lumen_motion_refresh_configured()));
    status["launch_switches"]["grove-voxels"]["default"] = json!(false);
    status["launch_switches"]["grove-voxels"]["restart_required"] = json!(true);
    status["launch_switches"]["grove-voxels"]["unit"] = json!("on/off");
    status["launch_switches"]["grove-voxels"]["range"] = json!([0, 1]);
    status["launch_switches"]["grove-voxels"]["requires"] =
        json!(["--nanite-groves", "resident wood and blade pair"]);
    status["launch_switches"]["grove-ovate"]["requires"] =
        json!(["--nanite-groves", "resident understory"]);
    status["launch_switches"]["grove-transmission"]["requires"] =
        json!(["--nanite-groves", "--foliage-light", "resident modeled blades"]);
    status["launch_switches"]["grove-transmission"]["specialized"] =
        json!(renderer.props.get().is_some_and(|p| p.grove_transmission_specialized()));
    status["launch_switches"]["water-ppr"] = json!({
        "control":"launch", "switches":["--water-ppr","--no-water-ppr"],
        "requested":look.water_features & eo_render::water::FEAT_PPR != 0,
        "requires":["Bay water","sea colour and depth copy","sea within fog range"]
    });
    status["launch_switches"]["water-gi"] = json!({
        "control":"launch", "switches":["--water-gi","--no-water-gi"],
        "requested":look.water_features & eo_render::water::FEAT_WATER_GI != 0,
        "requires":["Bay water","--lumen-radiance-cache","--radiance-cache","--rt-gi","ray queries"],
        "active":renderer.planet_scene().is_none() && renderer.water.get().is_some_and(|w| w.water_gi_active())
    });
    // Flight allocates a worker, collision provider and a far-shore pipeline.
    // Expose it even before the next coordinated switch census.
    status["launch_switches"]["pcg-opening-trim"] = json!({
        "control":"launch", "switches":["--pcg-opening-trim","--no-pcg-opening-trim"],
        "requested":crate::last_switch_in(&args, "pcg-opening-trim").unwrap_or(false),
        "requires":["--pcg-city-infill","--trim-sheets","near or mid kit walls","clear bands between fitted openings"]
    });
    status["launch_switches"]["pcg-city-infill"] = json!({
        "control":"launch", "switches":["--pcg-city-infill","--no-pcg-city-infill"],
        "requested":eo_kit::pcg::city_infill_enabled(),
        "requires":["native kit","eligible exposed secondary wall"]
    });
    status["launch_switches"]["planet"] = json!({
        "control":"launch", "switches":["--planet","--no-planet"],
        "requested":args.iter().any(|a| a=="--planet") && !args.iter().any(|a| a=="--no-planet"),
        "requires":["--play","fly-mode"], "active":renderer.planet_scene().is_some()
    });
    regional_controls(&mut status, &args);
    status["launch_switches"]["planet-surface-detail"] = json!({
        "control":"launch", "switches":["--planet-surface-detail","--no-planet-surface-detail"],
        "requested":args.iter().rev().find(|a| matches!(a.as_str(), "--planet-surface-detail"|"--no-planet-surface-detail"))
            .is_some_and(|a| a=="--planet-surface-detail"),
        "requires":["--planet","surface-level cut","CC0 maps for detailed ground"],
        "active":renderer.planet_surface_status().is_some_and(|s|s["active"]==true && s["submissions"].as_u64().unwrap_or(0)>0)
    });
    status["launch_switches"]["planet-trace-finishes"] = json!({
        "control":"launch", "switches":["--planet-trace-finishes","--no-planet-trace-finishes"],
        "requested":crate::last_switch_in(&args, "planet-trace-finishes").unwrap_or(false),
        "requires":["--planet-lumen","--planet-surface-detail","surveyed finishes","CC0 scans","ray queries"],
        "active":renderer.planet_lighting_status().is_some_and(|s| s["trace_finishes"]["active"]==true)
    });
    status["launch_switches"]["planet-roof-laps"] = json!({
        "control":"launch", "switches":eo_render::cc0::PLANET_ROOF_LAP_SWITCHES,
        "requested":crate::last_switch_in(&args, "planet-roof-laps").unwrap_or(false),
        "compiled":renderer.look.compiled_features().planet_roof_laps,
        "requires":["resident regional kit","CC0 walls","upward membrane-roof finish","valid metre UV0 chart"],
        "active":planet_roof_laps_active(renderer),
        "scope":"Raster prerequisites only. Membrane decks qualify. Material and pixel coverage are unmeasured."
    });
    status["launch_switches"]["planet-ground-albedo"] = json!({
        "control":"launch", "switches":["--planet-ground-albedo","--no-planet-ground-albedo"],
        "requested":crate::last_switch_in(&args, "planet-ground-albedo").unwrap_or(false),
        "requires":["--planet-surface-detail","CC0 ground","resident soil and gravel scans"],
        "active":renderer.planet_surface_status().is_some_and(|s| s["ground_ready"]==true
            && s["ground_albedo"]["last_update_measured"]==true && s["submissions"].as_u64().unwrap_or(0)>0)
    });
    status["launch_switches"]["plant-pictures"] = json!({
        "control":"launch", "switches":["--plant-pictures","--no-plant-pictures"],
        "requested":crate::last_switch_in(&args, "plant-pictures").unwrap_or(false),
        "default":false,
        "requires":["--tree-impostors","the far tree list","the props library"],
        "selects":{"name":"drawn size where the mesh ends","unit":"px at 1080 lines","above":eo_render::tree_impostors::plant_pictures::MIN_PIXELS},
        "live_toggle":{"name":"plant_pictures_draw","unit":"on/off","range":[0,1],"default":1},
        "pictures_for":["plants placed by hand"],
        "active":renderer.hlod_trees.get().and_then(|t| t.impostors()).is_some_and(|i| i.plants_ready()),
        "bytes":renderer.hlod_trees.get().and_then(|t| t.impostors()).map_or(0, |i| i.plant_bytes())
    });
    status["launch_switches"]["park-tree-pictures"] = json!({
        "control":"launch", "switches":["--park-tree-pictures","--no-park-tree-pictures"],
        "requested":crate::last_switch_in(&args, "park-tree-pictures").unwrap_or(false),
        "default":false,
        "requires":["--tree-impostors","the far tree list","the props library"],
        "hand_over":{"name":"distance over which the mesh fades out and its picture in","unit":"m","band":eo_render::tree_impostors::park_pictures::band()},
        "own_light":{"name":"a tree's leaf light either way from its species'","unit":"share","value":eo_render::tree_impostors::park_pictures::OWN_LIGHT},
        "active":eo_render::tree_impostors::park_pictures::enabled() && renderer.hlod_trees.get().and_then(|t| t.impostors()).is_some_and(|i| i.ready())
    });
    status["launch_switches"]["planet-trees"] = json!({
        "control":"launch", "switches":["--planet-trees","--no-planet-trees"],
        "requested":crate::last_switch_in(&args, "planet-trees").unwrap_or(false),
        "default":false,
        "requires":["--planet","surface-level cut","resident regional buildings","mapped trees in the package","the props library"],
        "live_toggle":{"name":"planet_trees_draw","unit":"on/off","range":[0,1],"default":1},
        "active":status["planet"]["trees"]["drawn_by_survey_model"].as_u64().unwrap_or(0)
            + status["planet"]["trees"]["drawn_by_street_form"].as_u64().unwrap_or(0)
            + status["planet"]["trees"]["drawn_by_palm"].as_u64().unwrap_or(0) > 0
    });
    status["launch_switches"]["planet-footways"] = json!({
        "control":"launch", "switches":["--planet-footways","--no-planet-footways"],
        "requested":args.iter().rev().find(|a| matches!(a.as_str(), "--planet-footways"|"--no-planet-footways"))
            .is_some_and(|a| a=="--planet-footways"),
        "requires":["--planet-surface-detail","resident regional buildings","measured paths","CC0"],
        "active":survey_active(&status["planet"]["surface"], "ways")
    });
    status["launch_switches"]["planet-cover"] = json!({
        "control":"launch", "switches":["--planet-cover","--no-planet-cover"],
        "requested":args.iter().rev().find(|a| matches!(a.as_str(), "--planet-cover"|"--no-planet-cover"))
            .is_some_and(|a| a=="--planet-cover"),
        "requires":["--planet-surface-detail","resident regional buildings","footway-enabled survey","mapped areas","CC0 asphalt"],
        "active":survey_active(&status["planet"]["surface"], "asphalt_areas")
    });
    status["launch_switches"]["planet-parking"] = json!({
        "control":"launch", "switches":["--planet-parking","--no-planet-parking"],
        "requested":crate::last_switch_in(&args, "planet-parking").unwrap_or(false),
        "requires":["--planet-surface-detail","resident regional buildings","verified parking survey","CC0 asphalt"],
        "active":survey_active(&status["planet"]["surface"], "asphalt_parking")
    });
    status["launch_switches"]["planet-turf"] = json!({
        "control":"launch", "switches":["--planet-turf","--no-planet-turf"],
        "requested":crate::last_switch_in(&args, "planet-turf").unwrap_or(false),
        "requires":["--planet-surface-detail","--planet-footways","--planet-cover","--clump-sward",
            "verified grass survey","shared CC0 scans","--planet-trace-finishes when tracing"],
        "last_bound":status["planet"]["surface"]["turf"]["last_bound"] == true,
        "scope":"Bound receiver, independent of current grass pixel coverage."
    });
    status["launch_switches"]["planet-furniture"] = json!({
        "control":"launch", "switches":["--planet-furniture","--no-planet-furniture"],
        "requested":args.iter().rev().find(|a| matches!(a.as_str(), "--planet-furniture"|"--no-planet-furniture"))
            .is_some_and(|a| a=="--planet-furniture"),
        "requires":["--planet","furniture cook","resident regional buildings","kit palette","supported detail terrain"],
        "resident_benches":renderer.planet_scene().map_or(0, |s| s.objects.iter()
            .filter(|(p,_)| p.object.source.as_ref()=="osm/node" && p.resource.family.as_ref()=="kit:bench-wood-four").count())
    });
    status["launch_switches"]["planet-package"] = json!({
        "control":"launch", "switches":["--planet-package","--no-planet-package"],
        "requested":args.iter().any(|a| a=="--planet-package") && !args.iter().any(|a| a=="--no-planet-package"),
        "requires":["--planet"], "resident_objects":renderer.planet_scene().map_or(0,|s|s.objects.len()),
        "package_count":args.iter().filter(|a| a.as_str()=="--planet-package").count()
    });
    if let Some(entry) = status["launch_switches"].get_mut("mirrored-windows") {
        entry["configured"] = json!(eo_render::mirrored_windows::on());
        entry["compiled"] = json!(eo_render::mirrored_windows::applies(&compiled));
    }
    status["shader_features"] = json!(shaders);
    if let Some(agents) = renderer.agents.get() {
        let ray_models: serde_json::Map<String, Value> = catalog.iter()
            .map(|(name, model)| (name.clone(), json!(renderer.rt_scene().is_some_and(|scene| agents.model_ray_tracing(scene, *model)))))
            .collect();
        status["agents"]["registered_traced_models"] = json!(ray_models);
    }
    status
}

/// Total count of live boolean flags (`SPECS` + `RUNTIME_SPECS`).
pub fn live_count() -> usize {
    SPECS.len() + RUNTIME_SPECS.len()
}

/// Live-editor field name for unified live flag index `index`.
pub fn live_name(index: usize) -> Option<&'static str> {
    if let Some(s) = SPECS.get(index) {
        Some(s.name)
    } else {
        RUNTIME_SPECS.get(index.checked_sub(SPECS.len())?).map(|s| s.name)
    }
}

/// Runtime flag spec for unified live flag index `index` (when not in `SPECS`).
pub fn runtime_spec_at(index: usize) -> Option<&'static RuntimeFlagSpec> {
    RUNTIME_SPECS.get(index.checked_sub(SPECS.len())?)
}

/// The live flags' field names, in `SPECS` then `RUNTIME_SPECS` order. Every
/// surface (the live step, the MCP scene, the editor pages, the CLI controller)
/// derives its list from here, so one new row loads the flag everywhere automatically.
pub fn names() -> impl Iterator<Item = &'static str> {
    SPECS
        .iter()
        .map(|s| s.name)
        .chain(RUNTIME_SPECS.iter().map(|s| s.name))
}

/// The exact live-editor field index, if `name` is one of `SPECS` or `RUNTIME_SPECS`.
pub fn field_index(name: &str) -> Option<usize> {
    SPECS.iter().position(|s| s.name == name).or_else(|| {
        RUNTIME_SPECS
            .iter()
            .position(|s| s.name == name)
            .map(|i| SPECS.len() + i)
    })
}

/// Whether `name` is a live flag's editor field.
pub fn is_live(name: &str) -> bool {
    field_index(name).is_some()
}

/// What the controller does to each selected flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    On,
    Off,
    Toggle,
}

impl Action {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on" | "all-on" | "all_on" => Some(Action::On),
            "off" | "all-off" | "all_off" => Some(Action::Off),
            "toggle" | "all-toggle" | "all_toggle" | "toggle-all" | "toggle_all" => Some(Action::Toggle),
            _ => None,
        }
    }

    pub fn apply(self, current: bool) -> bool {
        match self {
            Action::On => true,
            Action::Off => false,
            Action::Toggle => !current,
        }
    }
}

fn normalize(s: &str) -> String {
    s.trim()
        .trim_start_matches("--")
        .trim_end_matches('*')
        .to_ascii_lowercase()
        .replace('_', "-")
}

/// The flag index for a live-editor field name or a CLI parameter base
/// (`cloud_shadows`, `cloud-shadows`, `contact`, `contact-shadows`, `npc_realism`, ...).
pub fn index_of(name: &str) -> Option<usize> {
    let n = normalize(name);
    // The quality parser accepts both spellings. The final live flag
    // replay must order them together, including the play preset's entry.
    let n = if n == "train-platform-light" { "rail-lighting".to_owned() } else { n };
    if n.is_empty() {
        return None;
    }
    SPECS
        .iter()
        .position(|s| normalize(s.name) == n || s.cli == n)
        .or_else(|| {
            RUNTIME_SPECS
                .iter()
                .position(|s| normalize(s.name) == n || s.cli == n)
                .map(|i| SPECS.len() + i)
        })
}

/// An actual parameter form (`--fog`, `--no-fog`, `--contact-shadows`,
/// `--no-contact-shadows`, ...): the flag index and the state the form sets.
pub fn parse_switch(arg: &str) -> Option<(usize, bool)> {
    if let Some(name) = arg.strip_prefix("--no-") {
        return index_of(name).map(|i| (i, false));
    }
    let name = arg.strip_prefix("--")?;
    index_of(name).map(|i| (i, true))
}

/// `parse_switch` plus whether the form used the negating `--no-` prefix,
/// for callers whose value is a boolean (MCP/editor change maps).
pub fn parse_parameter(arg: &str) -> Option<(usize, bool)> {
    if let Some(name) = arg.strip_prefix("--no-") {
        return index_of(name).map(|i| (i, true));
    }
    let name = arg.strip_prefix("--")?;
    index_of(name).map(|i| (i, false))
}

/// The flags whose live-editor name or CLI parameter starts with `prefix`.
/// An empty prefix, `all` or `*` selects every flag.
pub fn matching(prefix: &str) -> Vec<usize> {
    let n = normalize(prefix);
    if n.is_empty() || n == "all" {
        return (0..live_count()).collect();
    }
    SPECS
        .iter()
        .enumerate()
        .filter(|(_, s)| normalize(s.name).starts_with(&n) || s.cli.starts_with(&n))
        .map(|(i, _)| i)
        .chain(
            RUNTIME_SPECS
                .iter()
                .enumerate()
                .filter(|(_, s)| normalize(s.name).starts_with(&n) || s.cli.starts_with(&n))
                .map(|(i, _)| SPECS.len() + i),
        )
        .collect()
}

/// The distinct first words of the CLI parameter names, for the editor's
/// prefix picker (`cloud`, `lamp`, `npc`, `wet`, ...).
pub fn prefixes() -> Vec<&'static str> {
    let mut words: Vec<&'static str> = SPECS
        .iter()
        .filter_map(|s| s.cli.split('-').next())
        .chain(RUNTIME_SPECS.iter().filter_map(|s| s.cli.split('-').next()))
        .collect();
    words.sort_unstable();
    words.dedup();
    words
}

fn selected(prefix: &str) -> Result<Vec<usize>> {
    let list = matching(prefix);
    ensure!(
        !list.is_empty(),
        "no live flags match prefix {prefix:?}; use earth_features for the flag names"
    );
    Ok(list)
}

/// Apply `action` to every `LookOptions` flag matching `prefix`, returning the edited field names.
#[cfg(test)]
pub fn apply_look(sky: &mut LookOptions, action: Action, prefix: &str) -> Result<Vec<&'static str>> {
    let list: Vec<usize> = selected(prefix)?
        .into_iter()
        .filter(|&i| i < SPECS.len())
        .collect();
    ensure!(
        !list.is_empty(),
        "no LookOptions flags match prefix {prefix:?}"
    );
    Ok(list
        .into_iter()
        .map(|i| {
            let s = &SPECS[i];
            (s.set)(sky, action.apply((s.get)(sky)));
            s.name
        })
        .collect())
}

/// Apply `action` to every flag matching `prefix`, starting from a map of
/// live-editor field values; returns the resulting field/value pairs.
pub fn action_fields(
    values: &std::collections::BTreeMap<String, Value>,
    action: Action,
    prefix: &str,
) -> Result<Vec<(String, bool)>> {
    let list = selected(prefix)?;
    Ok(list
        .into_iter()
        .filter_map(|i| {
            let name = live_name(i)?;
            let current = values.get(name).and_then(Value::as_bool).unwrap_or(false);
            Some((name.to_owned(), action.apply(current)))
        })
        .collect())
}

/// Parse the controller value from MCP/editor changes: `"on"`, `"off"`,
/// `"toggle"`, or `{"action": "...", "prefix": "..."}`.
pub fn request_from_value(v: &Value) -> Result<(Action, String)> {
    match v {
        Value::String(s) => {
            let action = Action::parse(s).with_context(|| {
                format!("flags controller expects on, off or toggle, not {s:?}")
            })?;
            Ok((action, String::new()))
        }
        Value::Object(m) => {
            for key in m.keys() {
                ensure!(
                    key == "action" || key == "prefix",
                    "flags controller takes action and prefix, not {key}"
                );
            }
            let action = m
                .get("action")
                .and_then(Value::as_str)
                .context("flags controller needs an action: on, off or toggle")
                .and_then(|s| {
                    Action::parse(s)
                        .with_context(|| format!("flags controller expects on, off or toggle, not {s:?}"))
                })?;
            let prefix = match m.get("prefix") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(_) => bail!("flags controller prefix must be a string"),
            };
            selected(&prefix)?;
            Ok((action, prefix))
        }
        _ => bail!("flags controller expects on, off or toggle, or {{action, prefix}}"),
    }
}

/// A controller token parsed from the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlKind {
    Action(Action),
    Prefix(String),
}

/// Parse a controller command-line argument (`--flags <on|off|toggle>`,
/// `--no-flags`, `--flags-on`, `--flags-off`, `--flags-toggle`,
/// `--flags-prefix <prefix>`); returns the token's meaning and how many
/// following arguments it consumes.
pub fn parse_control(flag: &str, next: Option<&str>) -> Result<Option<(ControlKind, usize)>> {
    let consume_prefix = |prefix: &str| -> Result<String> {
        selected(prefix)?;
        Ok(prefix.to_owned())
    };
    if let Some(action) = flag.strip_prefix("--flags=") {
        return Ok(Some((
            ControlKind::Action(
                Action::parse(action).with_context(|| {
                    format!("--flags expects on, off or toggle, not {action:?}")
                })?,
            ),
            0,
        )));
    }
    if let Some(prefix) = flag.strip_prefix("--flags-prefix=") {
        return Ok(Some((ControlKind::Prefix(consume_prefix(prefix)?), 0)));
    }
    match flag {
        "--flags" => {
            let action = next.context("--flags needs on, off or toggle")?;
            let action = Action::parse(action).with_context(|| {
                format!("--flags expects on, off or toggle, not {action:?}")
            })?;
            Ok(Some((ControlKind::Action(action), 1)))
        }
        "--no-flags" => Ok(Some((ControlKind::Action(Action::Off), 0))),
        "--flags-on" => Ok(Some((ControlKind::Action(Action::On), 0))),
        "--flags-off" => Ok(Some((ControlKind::Action(Action::Off), 0))),
        "--flags-toggle" => Ok(Some((ControlKind::Action(Action::Toggle), 0))),
        "--flags-prefix" => {
            let prefix = next.context("--flags-prefix needs a prefix (or all)")?;
            if prefix.starts_with("--") {
                bail!("--flags-prefix needs a prefix (or all), not {prefix}");
            }
            Ok(Some((ControlKind::Prefix(consume_prefix(prefix)?), 1)))
        }
        _ => Ok(None),
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Set(bool),
    Act(Action),
}

/// Resolve every controller action and explicit live-flag switch in `raw`
/// over the already-parsed sky options, in command-line order.
pub fn resolve_cli(raw: &[String], sky: &mut LookOptions) {
    let mut ops: Vec<Vec<Op>> = vec![Vec::new(); SPECS.len()];
    let mut prefix = String::new();
    let mut i = 0;
    while i < raw.len() {
        let token = raw[i].as_str();
        let next = raw.get(i + 1).map(String::as_str);
        if let Ok(Some((kind, consumed))) = parse_control(token, next) {
            match kind {
                ControlKind::Prefix(p) => prefix = p,
                ControlKind::Action(action) => {
                    for idx in matching(&prefix) {
                        if idx < SPECS.len() {
                            ops[idx].push(Op::Act(action));
                        }
                    }
                }
            }
            i += 1 + consumed;
            continue;
        }
        if let Some((idx, target)) = parse_switch(token)
            && idx < SPECS.len()
        {
            ops[idx].push(Op::Set(target));
            // Mutual exclusion in quality::Switches: the last of the two wins.
            if target {
                match SPECS[idx].cli {
                    "cmaa2" => {
                        if let Some(i) = index_of("metalfx") {
                            ops[i].push(Op::Set(false));
                        }
                    }
                    "metalfx" => {
                        if let Some(i) = index_of("cmaa2") {
                            ops[i].push(Op::Set(false));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Group switches whose existing parser arms also move live flags.
        match token {
            "--wet-surfaces" | "--no-wet-surfaces" => {
                let on = token == "--wet-surfaces";
                if let Some(i) = index_of("lamp-streaks") {
                    ops[i].push(Op::Set(on));
                }
            }
            "--night-photometry" | "--no-night-photometry" => {
                let on = token == "--night-photometry";
                for name in ["lit-rooms", "room-depth", "lamp-bounce"] {
                    if let Some(i) = index_of(name) {
                        ops[i].push(Op::Set(on));
                    }
                }
            }
            "--volumetric-clouds" => {
                for name in ["clouds", "cloud-shadows"] {
                    if let Some(i) = index_of(name) {
                        ops[i].push(Op::Set(true));
                    }
                }
            }
            "--car-signals" | "--no-car-signals" => {
                let on = token == "--car-signals";
                if let Some(i) = index_of("vehicle-signal-lights") {
                    ops[i].push(Op::Set(on));
                }
            }
            _ => {}
        }
        i += 1;
    }
    for (idx, ops) in ops.into_iter().enumerate() {
        if ops.is_empty() {
            continue;
        }
        let spec = &SPECS[idx];
        let mut v = (spec.get)(sky);
        for op in ops {
            v = match op {
                Op::Set(b) => b,
                Op::Act(action) => action.apply(v),
            };
        }
        (spec.set)(sky, v);
    }
    apply_layer_limits(raw, sky);
}

/// A preset or a detail bit cannot re-enable an explicitly disabled layer.
pub(crate) fn apply_layer_limits(raw: &[String], look: &mut LookOptions) {
    if raw.iter().any(|arg| arg == "--no-cc0") {
        look.cc0 = 0;
    }
    if raw.iter().any(|arg| arg == "--no-sky")
        && raw.iter().any(|s| matches!(s.as_str(), "--play" | "--play-look" | "--connect" | "--ui" | "--capture-ui" | "--ui-bench"))
    {
        // The simulation reads the same weather state for tyre grip, even in
        // a headless route or a capture without the sky passes.
        let s = look.sky;
        look.sky = eo_render::sky::SkyOptions {
            weather: s.weather,
            weather_fx: s.weather_fx,
            continuous_weather: s.continuous_weather,
            seed: s.seed,
            world_time_s: s.world_time_s,
            moon_day: s.moon_day,
            ..eo_render::sky::SkyOptions::off()
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn regional_controls_report_terrain_without_buildings_and_probes_without_cards() {
        use serde_json::json;
        let mut status = json!({"planet":{
            "objects":0, "surface":null,
            "clusters":{"active":true, "kit":{"active":false}, "terrain":{"active":true}},
            "lighting":{"live":true, "opaque_submissions":3, "card_history":{"ready":false}}
        }});
        let args = ["--planet", "--planet-clusters", "--planet-lumen", "--rt-gi",
            "--lumen-screen-probes", "--no-lumen-surface-cache"].map(String::from);
        regional_controls(&mut status, &args);
        let controls = &status["launch_switches"];
        for key in ["planet-clusters", "planet-lumen"] {
            assert_eq!(controls[key]["requested"], true);
            assert_eq!(controls[key]["active"], true);
        }
        let clusters = controls["planet-clusters"]["requires"].as_array().unwrap();
        for input in ["stitched terrain or indexed opaque kit geometry", "compute shaders",
                      "indirect execution", "indirect first instance"] {
            assert!(clusters.contains(&json!(input)), "missing {input}");
        }
        assert!(!clusters.contains(&json!("resident indexed kit buildings")));
        assert_eq!(controls["planet-lumen"]["screen_probe_group"], "--lumen");
        let gi = controls["planet-lumen"]["requires"].as_array().unwrap();
        for input in ["--rt-gi", "--lumen-screen-probes", "ray queries", "single-sample colour target"] {
            assert!(gi.contains(&json!(input)), "missing {input}");
        }
        for optional in ["--lumen", "--lumen-surface-cache", "--planet-surface-detail", "surface detail"] {
            assert!(!gi.contains(&json!(optional)), "optional {optional} marked required");
        }
    }

    #[test]
    fn regional_controls_preserve_requested_switches_during_fallback() {
        use serde_json::json;
        let args = ["--no-planet-clusters", "--planet-clusters", "--planet-lumen"].map(String::from);
        for lighting in [Value::Null, json!({"live":true,"opaque_submissions":0}),
                         json!({"live":false,"opaque_submissions":4})] {
            let mut status = json!({"planet":{"clusters":{"active":false}, "lighting":lighting}});
            regional_controls(&mut status, &args);
            for key in ["planet-clusters", "planet-lumen"] {
                assert_eq!(status["launch_switches"][key]["requested"], true);
                assert_eq!(status["launch_switches"][key]["active"], false);
            }
        }
        let mut status = json!({"planet":null});
        let off = ["--planet-clusters", "--no-planet-clusters", "--planet-lumen", "--no-planet-lumen"];
        regional_controls(&mut status, &off.map(String::from));
        for key in ["planet-clusters", "planet-lumen"] {
            assert_eq!(status["launch_switches"][key]["requested"], false);
            assert_eq!(status["launch_switches"][key]["active"], false);
        }
    }

    #[test]
    fn surveyed_parking_requires_a_bound_scan_of_the_right_family() {
        use serde_json::json;
        let mut s = json!({
            "paths_bound":true, "survey_enabled":true, "last_bound_scans":true,
            "ground_ready":false,
            "surveyed_paths":{"ways":[1], "asphalt_areas":[], "asphalt_parking":[7],
                "scans":[
                    {"name":"clean_asphalt", "linear":false, "last_bound":true, "backing":{"ready":true}},
                    {"name":"concrete_floor_worn_001", "linear":true, "last_bound":false, "backing":{"ready":false}}
                ]}
        });
        // Missing soil does not hide usable asphalt. The lot cannot stand in
        // for the missing path, or count as a road surface without a road.
        assert!(survey_active(&s, "asphalt_parking"));
        assert!(!survey_active(&s, "asphalt_areas"));
        assert!(!survey_active(&s, "ways"));
        s["surveyed_paths"]["scans"][1]["backing"]["ready"] = json!(true);
        assert!(!survey_active(&s, "ways"), "published after the last draw");
        s["surveyed_paths"]["scans"][1]["last_bound"] = json!(true);
        assert!(survey_active(&s, "ways"));
        for field in ["last_bound_scans", "survey_enabled", "paths_bound"] {
            s[field] = json!(false);
            assert!(!survey_active(&s, "ways") && !survey_active(&s, "asphalt_parking"));
            s[field] = json!(true);
        }
    }

    #[test]
    fn portrait_has_a_reversible_launch_control_in_the_play_registry() {
        let pairs = crate::switch_census::play_switch_pairs();
        for name in ["people-portrait", "portrait-hair", "portrait-sculpt", "portrait-tint", "portrait-hair-all", "human-proportions", "people-motions", "resident-variants", "metahumans", "metahuman-actor", "metahuman-fit", "metahuman-crowd"] {
            let pair = (format!("--{name}"), format!("--no-{name}"));
            assert!(pairs.contains(&pair));
            assert!(!is_live(name));
        }
    }

    #[test]
    fn world_controls_report_the_request_and_actual_shader_separately() {
        let mut status = serde_json::json!({});
        world_controls(&mut status, &eo_render::look::ShaderFeatures::NONE, &["--natural-grass".into()]);
        let controls = &status["launch_switches"];
        assert_eq!(controls["natural-grass"]["requested"], true);
        assert_eq!(controls["natural-grass"]["configured"], false);
        for &(name, _) in crate::measured::WORLD {
            assert_eq!(controls[name]["default"], true);
            assert_eq!(controls[name]["restart_required"], true);
            assert_eq!(controls[name]["switches"][1], format!("--no-{name}"));
        }
    }

    #[test]
    fn rendering_inventory_includes_live_rail_and_launch_indirect_lighting() {
        let keys = LOOK_OPTIONS.iter().map(|(key, _)| *key).collect::<Vec<_>>();
        for field in ["rail_lighting", "rail_finish", "interior_volumes", "lighting.rt_gi", "hybrid_reflect", "surface_lighting"] {
            assert!(keys.contains(&field), "missing renderer option {field}");
        }
        assert!(LEVEL_OPTIONS.iter().any(|(key, _)| *key == "lighting.probe_grid"));
        assert!(is_live("rail_lighting") && is_live("rail_finish") && is_live("tree_shadow_detail"));
        assert!(!is_live("interior_volumes"));
        let pairs = crate::switch_census::play_switch_pairs();
        assert!(pairs.contains(&("--rt-gi".into(), "--no-rt-gi".into())));
        assert!(pairs.contains(&("--interior-volumes".into(), "--no-interior-volumes".into())));
        for [on, off] in [
            eo_render::gi_contact::SWITCHES,
            eo_render::agx::SWITCHES,
            ["--anamorphic", "--no-anamorphic"],
            ["--anamorphic-lens", "--no-anamorphic-lens"],
            eo_render::natural_sky::NEUTRAL_AGX,
            eo_render::natural_sky::CANOPY_BOUNCE,
            eo_render::natural_sky::NIGHT_ADAPTATION,
            eo_render::natural_sky::SHADE_TRANSPORT,
            eo_render::temporal_stability::MOTION_COVERAGE,
            eo_render::temporal_stability::EDGES,
            eo_render::temporal_stability::INDIRECT,
        ] {
            assert!(pairs.contains(&(on.into(), off.into())));
        }
        let [on, off] = eo_render::sun_rule::DAYLIGHT_SWITCHES;
        assert!(pairs.contains(&(on.into(), off.into())) && !is_live("interior_daylight"));
        assert!(SHADER_OPTIONS.iter().any(|(key, _)| *key == "rt_gi"));
        assert!(keys.contains(&"sun_cutout_shadows") && !is_live("sun_cutout_shadows"));
        assert!(pairs.contains(&("--sun-cutout-shadows".into(), "--no-sun-cutout-shadows".into())));
        assert!(keys.contains(&"virtual_shadow_maps") && !is_live("virtual_shadow_maps"));
        assert!(pairs.contains(&("--virtual-shadow-maps".into(), "--no-virtual-shadow-maps".into())));
        assert!(SHADER_OPTIONS.iter().any(|(key, _)| *key == "virtual_shadow_maps"));
    }

    #[test]
    fn table_has_every_live_flag_once_and_actual_parameters_map_to_it() {
        let all: Vec<&str> = names().collect();
        assert!(all.len() >= 24, "only {} live flags generated", all.len());
        assert_eq!(all.len(), live_count());
        for (i, spec) in SPECS.iter().enumerate() {
            assert_eq!(spec.name, all[i]);
            assert_eq!(field_index(spec.name), Some(i));
            assert!(is_live(spec.name));
            assert!(!is_live("not-a-live-flag"));
            assert!(parse_switch(&format!("--{}", spec.cli)) == Some((i, true)), "{}", spec.cli);
            assert!(parse_switch(&format!("--no-{}", spec.cli)) == Some((i, false)), "{}", spec.cli);
            assert!(parse_switch(&format!("--{}", spec.name)) == Some((i, true)), "{}", spec.name);
            assert!(parse_parameter(&format!("--no-{}", spec.cli)) == Some((i, true)), "{}", spec.cli);
        }
        for (j, spec) in RUNTIME_SPECS.iter().enumerate() {
            let i = SPECS.len() + j;
            assert_eq!(spec.name, all[i]);
            assert_eq!(live_name(i), Some(spec.name));
            assert_eq!(field_index(spec.name), Some(i));
            assert!(is_live(spec.name));
            assert!(parse_switch(&format!("--{}", spec.cli)) == Some((i, true)), "{}", spec.cli);
            assert!(parse_switch(&format!("--no-{}", spec.cli)) == Some((i, false)), "{}", spec.cli);
            assert!(parse_parameter(&format!("--no-{}", spec.cli)) == Some((i, true)), "{}", spec.cli);
        }
        assert_eq!(parse_switch("--not-a-live-flag"), None);
        let mut uniq = std::collections::BTreeSet::new();
        for name in names() {
            assert!(uniq.insert(name), "duplicate live flag {name}");
        }
    }

    #[test]
    fn prefix_matching_selects_groups_and_all_forms_work() {
        let names = |p: &str| matching(p).into_iter().filter_map(live_name).collect::<Vec<_>>();
        assert_eq!(names("").len(), super::live_count());
        assert_eq!(names("all"), super::names().collect::<Vec<_>>());
        assert_eq!(names("*"), super::names().collect::<Vec<_>>());
        assert!(names("cloud").contains(&"clouds") && names("cloud").contains(&"cloud_shadows"));
        assert_eq!(names("cloud-shadows"), ["cloud_shadows"]);
        assert_eq!(names("cloud_shadows"), ["cloud_shadows"]);
        assert!(names("lamp").contains(&"lamp_streaks") && names("lamp").contains(&"lamp_bounce"));
        assert!(names("wet").contains(&"wet") && names("wet").contains(&"wet_surfaces"));
        assert_eq!(names("npc"), ["npc_realism"]);
        assert_eq!(names("npc-realism"), ["npc_realism"]);
        assert!(prefixes().contains(&"npc"));
        assert_eq!(names("--no-room"), Vec::<&str>::new());
        assert_eq!(names("room"), ["room_depth"]);
    }

    #[test]
    fn actions_set_all_or_toggle_a_prefix() {
        let mut sky = LookOptions::default();
        for s in SPECS {
            (s.set)(&mut sky, false);
        }
        let changed = apply_look(&mut sky, Action::On, "").unwrap();
        assert_eq!(changed.len(), SPECS.len());
        assert!(SPECS.iter().all(|s| (s.get)(&sky)));
        apply_look(&mut sky, Action::Off, "cloud").unwrap();
        assert!(!sky.sky.clouds && !sky.sky.cloud_shadows && sky.sky.fog);
        apply_look(&mut sky, Action::Toggle, "lamp").unwrap();
        assert!(!sky.sky.lamp_streaks && !sky.sky.lamp_bounce && sky.sky.fog);
        apply_look(&mut sky, Action::Toggle, "cloud").unwrap();
        assert!(sky.sky.clouds && sky.sky.cloud_shadows);
        apply_look(&mut sky, Action::Off, "rail").unwrap();
        assert!(!sky.rail_lighting && !sky.rail_finish);
        assert!(sky.sky.clouds);
        apply_look(&mut sky, Action::On, "rail").unwrap();
        assert!(sky.rail_lighting && sky.rail_finish);
        assert!(apply_look(&mut sky, Action::Off, "nothing-matches").is_err());
    }

    #[test]
    fn controller_values_accept_actions_and_prefixes() {
        assert_eq!(request_from_value(&Value::String("toggle".into())).unwrap(), (Action::Toggle, String::new()));
        let v = serde_json::json!({"action":"off","prefix":"cloud"});
        assert_eq!(request_from_value(&v).unwrap(), (Action::Off, "cloud".into()));
        assert!(request_from_value(&serde_json::json!({"action":"on","prefix":"nope"})).is_err());
        assert!(request_from_value(&serde_json::json!({"action":"sideways"})).is_err());
        let mut values = BTreeMap::new();
        for s in SPECS {
            values.insert(s.name.to_owned(), Value::Bool(false));
        }
        let fields: BTreeMap<String, bool> = action_fields(&values, Action::On, "cloud")
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(fields.get("clouds"), Some(&true));
        assert_eq!(fields.get("cloud_shadows"), Some(&true));
        assert!(fields.keys().all(|k| k.starts_with("cloud")));
    }

    #[test]
    fn cli_controller_uses_last_switch_order_and_prefix() {
        let mut sky = LookOptions::default();
        for s in SPECS {
            (s.set)(&mut sky, false);
        }
        let raw = |line: &[&str]| line.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        resolve_cli(&raw(&["--flags-on", "--no-fog", "--flags-prefix", "cloud", "--flags-toggle", "--flags-prefix", "all", "--flags-off"]), &mut sky);
        assert!(SPECS.iter().all(|s| !(s.get)(&sky)));
        resolve_cli(&raw(&["--flags-on", "--no-fog", "--flags-prefix", "cloud", "--flags-toggle"]), &mut sky);
        assert!(!sky.sky.fog && !sky.sky.clouds && !sky.sky.cloud_shadows && sky.sky.taa);
        resolve_cli(&raw(&["--flags", "on", "--no-clouds", "--flags-toggle"]), &mut sky);
        // cloud_flags off by --no-clouds, then toggle flips everything else from on to off and clouds back on
        assert!(sky.sky.clouds && !sky.sky.fog && !sky.sky.taa);
        resolve_cli(&raw(&["--flags-toggle", "--no-fog"]), &mut sky);
        assert!(!sky.sky.clouds && !sky.sky.fog && sky.sky.taa);
    }

    #[test]
    fn cli_parsers_accept_the_controller_and_new_actual_parameters() {
        let parse = |line: &[&str]| {
            let mut raw = vec!["--play-look".to_string()];
            raw.extend(line.iter().map(|s| s.to_string()));
            crate::parse_args_from(&raw).unwrap_or_else(|e| panic!("{line:?}: {e:#}"))
        };
        let all = parse(&["--flags", "on"]);
        assert!(SPECS.iter().all(|s| (s.get)(&all.look)));
        let off = parse(&["--flags", "off"]);
        assert!(SPECS.iter().all(|s| !(s.get)(&off.look)));
        let base = parse(&[]);
        let prefix = parse(&["--flags-prefix", "cloud", "--flags", "off"]);
        assert!(!prefix.look.sky.clouds && !prefix.look.sky.cloud_shadows);
        assert_eq!(prefix.look.sky.marine_fog, base.look.sky.marine_fog);
        let mixed = parse(&["--flags", "on", "--no-fog"]);
        assert!(!mixed.look.sky.fog && mixed.look.sky.clouds && mixed.look.sky.taa);
        let toggled = parse(&["--flags", "on", "--no-fog", "--flags-toggle"]);
        assert!(toggled.look.sky.fog && !toggled.look.sky.clouds);
        let cmaa = parse(&["--metalfx", "--cmaa2"]);
        assert!(cmaa.look.sky.cmaa2 && !cmaa.look.sky.metalfx);
        let mfx = parse(&["--cmaa2", "--metalfx"]);
        assert!(mfx.look.sky.metalfx && !mfx.look.sky.cmaa2);
        let actual = parse(&["--no-clouds", "--no-moon-stars", "--night-shaping", "--flags-prefix", "lamp", "--flags-toggle"]);
        assert!(!actual.look.sky.clouds && !actual.look.sky.moon_stars && actual.look.sky.night_shaping);
        assert!(crate::parse_args_from(&["--flags".into(), "off".into()]).is_ok());
        assert!(crate::parse_args_from(&["--flags".into(), "sideways".into()]).is_err());
        assert!(crate::parse_args_from(&["--flags-prefix".into(), "nope".into()]).is_err());
        assert!(crate::parse_args_from(&["--flags".into()]).is_err());
    }

    /// Every switch this file registers, both forms: the names written out, read from this file's
    /// own text, and the lists it takes from other modules.
    fn registered_by_name() -> Vec<String> {
        let source = include_str!("flags.rs");
        let code = source.split("#[cfg(test)]\nmod ").next().unwrap_or_default();
        let quoted = |line: &str| line.split('"').skip(1).step_by(2).map(str::to_owned).collect::<Vec<_>>();
        let mut names = Vec::new();
        let mut listed: Vec<String> = Vec::new();
        for line in code.lines().map(str::trim) {
            if line.starts_with("for name in [") {
                listed = quoted(line);
            } else if line.starts_with("registered.insert((format!") {
                assert!(line.contains("\"--{name}\"") && !listed.is_empty(), "a registration this test cannot read: {line}");
                names.extend(listed.iter().flat_map(|n| [format!("--{n}"), format!("--no-{n}")]));
            } else if line == "registered.insert((on.into(), off.into()));" {
                // the indirect draws' three pairs, added below
                assert!(code.contains("for [on, off] in [eo_render::icb_draws::SWITCHES, eo_render::icb_draws::RAY_SWITCHES, eo_render::icb_draws::COLOUR_SWITCHES] {"), "a registration this test cannot read: {line}");
            } else if line.starts_with("registered.extend(") {
                assert!(line.starts_with("registered.extend(lumen::pairs()"), "a registration this test cannot read: {line}");
            } else if line.starts_with("registered.insert(") {
                let forms = quoted(line);
                assert!(forms.len() == 2 && forms.iter().all(|f| f.starts_with("--")), "a registration this test cannot read: {line}");
                names.extend(forms);
            }
        }
        let icb = [eo_render::icb_draws::SWITCHES, eo_render::icb_draws::RAY_SWITCHES, eo_render::icb_draws::COLOUR_SWITCHES];
        names.extend(icb.iter().flatten().map(|n| n.to_string()));
        names.extend(super::lumen::pairs().flatten().map(str::to_owned));
        names
    }

    /// Registered switches only `--play` takes: main.rs refuses them on purpose.
    const PLAY_ONLY: &[&str] = &["--clear-starter-parking", "--no-clear-starter-parking"];

    /// A switch registered here and read by no parser makes the game refuse to start
    /// (`--far-lamp-light` did). Parsing only: no window, no graphics card.
    #[test]
    fn every_registered_switch_is_known_to_the_command_line() {
        let _house_flags = crate::house_furnishings::house_plan_guard();
        let names = registered_by_name();
        assert!(names.len() > 400 && names.iter().any(|n| n == "--far-lamp-light"), "{} names read", names.len());
        let unknown = |r: anyhow::Result<()>| r.is_err_and(|e| format!("{e:#}").contains("unknown argument"));
        let mut refused = Vec::new();
        for name in &names {
            let main = |args: &[&str]| crate::census_parse_main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
            if !PLAY_ONLY.contains(&name.as_str()) && unknown(main(&[name])) && unknown(main(&["--play-look", name])) {
                refused.push(format!("{name} (main.rs)"));
            }
            if !crate::switches::PLAY_REFUSES.contains(&name.as_str()) && unknown(crate::play::parse_full_for_test(&["--play".to_string(), name.clone()])) {
                refused.push(format!("{name} (play.rs)"));
            }
        }
        assert!(refused.is_empty(), "registered in flags.rs and unknown to the command line: {refused:#?}");
    }
}
